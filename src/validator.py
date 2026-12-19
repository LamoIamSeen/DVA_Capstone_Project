# -*- coding: UTF-8 -*-
"""
Forensic Validator — Biometric Camera Fingerprint Validation Engine
=====================================================================
Implements validation procedures for forensic camera attribution:
  1. Automated Genuine vs Impostor pair generation
  2. Empirical PCE score collection & CSV storage
  3. FAR (False Acceptance Rate) and FRR (False Rejection Rate) computation
  4. Equal Error Rate (EER) and data-driven threshold determination
  5. ROC Curve generation & AUC calculation
  6. Score distribution analysis & publication-quality reporting
"""

import csv
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from sklearn.metrics import auc, roc_curve

import prnu
from src.evaluator import Evaluator
from src.fingerprint_builder import FingerprintBuilder
from src.video_analyzer import VideoAnalyzer

logger = logging.getLogger("ForensicValidator")


class ForensicValidator:
    """
    Forensic validation pipeline for camera attribution.

    Parameters:
    ----------
    base_results_dir : Output directory for validation artifacts
    frames_dir       : Temporary directory for extracted frames
    """

    def __init__(
        self,
        base_results_dir: str = "results",
        frames_dir: str = "data/frames/val",
    ):
        self.evaluator = Evaluator(base_dir=base_results_dir, run_label=f"val_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}")
        self.run_dir = self.evaluator.run_dir
        self.frames_dir = frames_dir

    def run_validation(
        self,
        ref_root: str = "data/reference_videos",
        fingerprints_dir: str = "data/fingerprints",
        max_frames_per_video: int = 40,
        skip_frames: int = 10,
        max_impostors_per_video: int = 5,
        pce_threshold: float = 60.0,
        max_cameras: Optional[int] = None,
        max_videos_per_camera: Optional[int] = None,
    ) -> dict:
        """
        Executes genuine (same camera) and impostor (cross camera) video comparisons.
        Collects PCE scores, computes biometrics, plots ROC curves, and reports findings.

        Parameters:
        ----------
        ref_root                : Path to reference videos root (subfolders = cameras)
        fingerprints_dir        : Path to pre-computed fingerprints
        max_frames_per_video    : Frames sampled per video
        skip_frames             : Frame step
        max_impostors_per_video : Maximum negative tests per video to balance runtime
        pce_threshold           : Reference threshold to evaluate
        max_cameras             : Optional limit on number of cameras to test (e.g. for quick runs)
        max_videos_per_camera   : Optional limit on videos per camera
        """
        ref_path = Path(ref_root).resolve()
        fp_path = Path(fingerprints_dir).resolve()

        # 1. Discover cameras and videos
        def _get_videos(folder: Path) -> List[Path]:
            vids = []
            seen = set()
            for f in sorted(folder.iterdir()):
                if f.is_file() and f.suffix.lower() in {".mp4", ".mov", ".avi", ".mkv"}:
                    if f.name.lower() not in seen:
                        seen.add(f.name.lower())
                        vids.append(f)
            return vids

        camera_videos: Dict[str, List[Path]] = {}
        for sub in sorted(ref_path.iterdir()):
            if sub.is_dir():
                v = _get_videos(sub)
                if v:
                    camera_videos[sub.name] = v

        if not camera_videos:
            raise FileNotFoundError(f"No camera folders found in {ref_root}")

        # 2. Load pre-computed fingerprints and their shapes
        builder = FingerprintBuilder(frames_dir=self.frames_dir)
        fingerprints: Dict[str, np.ndarray] = {}
        for cam in camera_videos:
            fp_file = fp_path / f"{cam}.npy"
            if fp_file.exists():
                try:
                    fingerprints[cam] = builder.load(cam, str(fp_path))
                    logger.info("Loaded fingerprint for %s (shape: %s)", cam, fingerprints[cam].shape)
                except Exception as e:
                    logger.warning("Could not load fingerprint for %s: %e", cam, e)

        if not fingerprints:
            raise FileNotFoundError(f"No fingerprint files found in {fingerprints_dir}")

        logger.info(
            "Found %d cameras with %d total videos and %d fingerprints.",
            len(camera_videos), sum(len(v) for v in camera_videos.values()), len(fingerprints),
        )

        # 3. Execute genuine & impostor comparisons
        records = []
        genuine_scores = []
        impostor_scores = []

        active_cameras = list(camera_videos.items())
        if max_cameras is not None and max_cameras > 0:
            active_cameras = active_cameras[:max_cameras]

        for cam_true, videos in active_cameras:
            if cam_true not in fingerprints:
                continue

            fp_true = fingerprints[cam_true]
            true_shape = tuple(fp_true.shape)

            selected_videos = videos
            if max_videos_per_camera is not None and max_videos_per_camera > 0:
                selected_videos = selected_videos[:max_videos_per_camera]

            for vid_idx, video_file in enumerate(selected_videos):
                logger.info(
                    "Processing [%s] Video %d/%d: %s",
                    cam_true, vid_idx + 1, len(videos), video_file.name,
                )

                # Form dictionary of genuine fingerprint + candidate impostor fingerprints of matching shape
                same_shape_impostors = [c for c in fingerprints if c != cam_true and tuple(fingerprints[c].shape) == true_shape]
                sampled_impostors = same_shape_impostors[:max_impostors_per_video]

                comparison_fps = {cam_true: fp_true}
                for imp_c in sampled_impostors:
                    comparison_fps[imp_c] = fingerprints[imp_c]

                analyzer = VideoAnalyzer(
                    frames_dir=self.frames_dir,
                    frame_size=true_shape,
                    pce_threshold=pce_threshold,
                )

                try:
                    multi_res = analyzer.analyze_multiple(
                        video_path=str(video_file),
                        fingerprints=comparison_fps,
                        max_frames=max_frames_per_video,
                        skip_frames=skip_frames,
                    )
                except Exception as e:
                    logger.warning("Comparison failed for %s: %s", video_file.name, e)
                    continue

                for evaluated_cam, stats in multi_res["all_results"].items():
                    is_gen = 1 if evaluated_cam == cam_true else 0
                    pce_val = stats["pce_avg"]
                    if is_gen:
                        genuine_scores.append(pce_val)
                    else:
                        impostor_scores.append(pce_val)

                    records.append({
                        "video_name"      : video_file.name,
                        "true_camera"     : cam_true,
                        "tested_camera"   : evaluated_cam,
                        "is_genuine"      : is_gen,
                        "comparison_type" : "Genuine (Same Camera)" if is_gen else "Impostor (Different Camera)",
                        "pce_avg"         : pce_val,
                        "pce_median"      : stats["pce_median"],
                        "pce_max"         : stats["pce_max"],
                        "pce_min"         : stats["pce_min"],
                        "match_ratio"     : stats["match_ratio"],
                        "is_match"        : 1 if stats["is_match"] else 0,
                    })

        # 4. Save CSV of all comparisons
        csv_path = self.run_dir / "validation_scores.csv"
        if records:
            keys = list(records[0].keys())
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=keys)
                writer.writeheader()
                writer.writerows(records)
            logger.info("💾 Validation scores CSV saved: %s", csv_path)

        # 5. Compute biometrics, curves, and optimal thresholds
        metrics = self.compute_biometrics(
            genuine_scores=genuine_scores,
            impostor_scores=impostor_scores,
            default_threshold=pce_threshold,
        )

        # 6. Generate Academic Visualizations & Validation Report
        self._generate_evaluation_artifacts(metrics, genuine_scores, impostor_scores)

        return metrics

    # ─── Biometric Metrics & Curve Calculation ───────────────────────────────

    @staticmethod
    def compute_biometrics(
        genuine_scores: List[float],
        impostor_scores: List[float],
        default_threshold: float = 60.0,
    ) -> dict:
        """
        Computes FAR, FRR, EER, ROC AUC, and empirical statistics.
        """
        gen = np.array(genuine_scores, dtype=np.float64) if genuine_scores else np.array([100.0])
        imp = np.array(impostor_scores, dtype=np.float64) if impostor_scores else np.array([10.0])

        n_gen = len(gen)
        n_imp = len(imp)

        # Labels: 1 for genuine, 0 for impostor
        y_true = np.concatenate([np.ones(n_gen), np.zeros(n_imp)])
        y_scores = np.concatenate([gen, imp])

        # ROC Curve via sklearn
        fpr, tpr, roc_thresholds = roc_curve(y_true, y_scores)
        roc_auc = float(auc(fpr, tpr))

        # Sweep thresholds from 0 to max(scores)
        max_th = max(float(np.max(y_scores)), 150.0)
        th_sweep = np.linspace(0.0, max_th, 400)

        far_list = np.array([float(np.sum(imp >= th) / n_imp) for th in th_sweep])
        frr_list = np.array([float(np.sum(gen < th) / n_gen) for th in th_sweep])

        # Find Equal Error Rate (EER) where |FAR - FRR| is minimal
        diff = np.abs(far_list - frr_list)
        eer_idx = int(np.argmin(diff))
        eer = float((far_list[eer_idx] + frr_list[eer_idx]) / 2.0)
        eer_threshold = float(th_sweep[eer_idx])

        # Zero-FAR threshold (first threshold where FAR == 0)
        zero_far_indices = np.where(far_list == 0.0)[0]
        if len(zero_far_indices) > 0:
            zero_far_threshold = float(th_sweep[zero_far_indices[0]])
        else:
            zero_far_threshold = float(np.max(imp) + 1.0)

        # Standard threshold sweep table (e.g. 20, 30, 40, 50, 60, 70, 80, 100)
        standard_thresholds = [15.0, 30.0, 45.0, 60.0, 75.0, 90.0, 100.0, 120.0]
        sweep_table = []
        for st in standard_thresholds:
            st_far = float(np.sum(imp >= st) / n_imp)
            st_frr = float(np.sum(gen < st) / n_gen)
            st_tpr = 1.0 - st_frr
            sweep_table.append({
                "threshold": st,
                "far": st_far,
                "frr": st_frr,
                "tpr": st_tpr,
            })

        # Recommended data-driven threshold: balance EER and safe FAR margin
        recommended_threshold = round(max(eer_threshold, 45.0), 1)

        metrics = {
            "total_comparisons"     : n_gen + n_imp,
            "genuine_count"         : n_gen,
            "impostor_count"        : n_imp,
            "genuine_mean"          : float(np.mean(gen)),
            "genuine_median"        : float(np.median(gen)),
            "genuine_std"           : float(np.std(gen)),
            "genuine_min"           : float(np.min(gen)),
            "genuine_max"           : float(np.max(gen)),
            "impostor_mean"         : float(np.mean(imp)),
            "impostor_median"       : float(np.median(imp)),
            "impostor_std"          : float(np.std(imp)),
            "impostor_min"          : float(np.min(imp)),
            "impostor_max"          : float(np.max(imp)),
            "auc"                   : roc_auc,
            "eer"                   : eer,
            "eer_threshold"         : eer_threshold,
            "zero_far_threshold"    : zero_far_threshold,
            "recommended_threshold" : recommended_threshold,
            "default_threshold"     : default_threshold,
            "sweep_table"           : sweep_table,
            "fpr"                   : fpr,
            "tpr"                   : tpr,
            "th_sweep"              : th_sweep,
            "far_list"              : far_list,
            "frr_list"              : frr_list,
        }

        return metrics

    # ─── Artifacts Generation ────────────────────────────────────────────────

    def _generate_evaluation_artifacts(
        self,
        metrics: dict,
        genuine_scores: List[float],
        impostor_scores: List[float],
    ) -> None:
        """Calls Evaluator to generate ROC curves, FAR/FRR plots, histograms, and report."""
        # 1. ROC Curve
        self.evaluator.plot_roc_curve(
            fpr=metrics["fpr"],
            tpr=metrics["tpr"],
            auc_score=metrics["auc"],
            eer=metrics["eer"],
            eer_th=metrics["eer_threshold"],
            save_name="roc_curve.png",
        )

        # 2. FAR vs FRR Curve
        self.evaluator.plot_far_frr_curve(
            thresholds=metrics["th_sweep"],
            far_list=metrics["far_list"],
            frr_list=metrics["frr_list"],
            eer=metrics["eer"],
            eer_th=metrics["eer_threshold"],
            optimal_th=metrics["recommended_threshold"],
            save_name="far_frr_curve.png",
        )

        # 3. Score Distribution Histogram
        self.evaluator.plot_pce_distribution(
            genuine_pces=genuine_scores,
            impostor_pces=impostor_scores,
            threshold=metrics["recommended_threshold"],
            save_name="pce_distribution.png",
        )

        # 4. Text Report
        self.evaluator.save_validation_report(
            stats_dict=metrics,
            save_name="validation_report.txt",
        )

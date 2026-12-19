# -*- coding: UTF-8 -*-
"""
main.py — Main entry point for the PRNU Forensic Video Authentication System
=============================================================================
Capstone Project 2 · HTU · 2026
Implements forensic verification methodology:
  1. Relative Ranking & Top Candidate Score Gap
  2. Frame-level Majority Voting & Distribution Metrics
  3. Four-tier Forensic Confidence Levels
  4. Direct Known/Claimed Source Hypothesis Verification
  5. Forensically Sound Attribution Statements

Usage:
    py main.py
"""

import logging
import re
import sys
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

import prnu
from src.fingerprint_builder import FingerprintBuilder, FingerprintError
from src.video_analyzer import VideoAnalyzer, VideoAnalyzerError, consolidate_multi_group_analysis
from src.evaluator import Evaluator

# ─── Logging setup ────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("results/prnu_run.log", encoding="utf-8"),
    ],
)
logger = logging.getLogger("Main")

DEFAULT_PCE_THRESHOLD = 45.0
FRAME_SIZE = (1080, 1920)


def _infer_claimed_camera(video_name: str, candidate_cameras: list) -> Optional[str]:
    """
    Infers the claimed camera model from the video filename (e.g. iPhone_14_Pro_max_7.mov -> iPhone_14_Pro_Max).
    Matches longest normalized substring against available reference cameras.
    """
    clean_vid = re.sub(r"[^a-zA-Z0-9]", "", video_name).lower()
    best_candidate = None
    longest_match = 0

    for cam in candidate_cameras:
        clean_cam = re.sub(r"[^a-zA-Z0-9]", "", cam).lower()
        if clean_cam in clean_vid:
            if len(clean_cam) > longest_match:
                longest_match = len(clean_cam)
                best_candidate = cam

    return best_candidate


def main():
    print("=" * 70)
    print("  PRNU Digital Video Authentication (DVA) System")
    print("  Multi-Metric Forensic Camera Sensor Fingerprint Verification")
    print("=" * 70)

    # ─────────────────────────────────────────────────────────────────────────
    # Step 1: Discover cameras from subfolders in reference_videos/
    # ─────────────────────────────────────────────────────────────────────────
    def _find_videos(folder: Path) -> list:
        seen = set()
        results = []
        if not folder.exists():
            return results
        for f in sorted(folder.iterdir()):
            if f.is_file() and f.suffix.lower() in {".mp4", ".mov", ".avi", ".mkv"}:
                key = f.name.lower()
                if key not in seen:
                    seen.add(key)
                    results.append(f)
        return results

    ref_root = Path("data/reference_videos")
    cameras: dict[str, list[Path]] = {}

    for subfolder in sorted(ref_root.iterdir()):
        if subfolder.is_dir():
            vids = _find_videos(subfolder)
            if vids:
                cameras[subfolder.name] = vids

    root_vids = _find_videos(ref_root)
    if root_vids:
        cameras["MyCamera"] = root_vids

    test_root   = Path("data/test_videos")
    test_videos = _find_videos(test_root)

    if not cameras:
        print("\n[!] No reference videos found in data/reference_videos/")
        return

    if not test_videos:
        print("\n[!] No test videos found in data/test_videos/")
        return

    print(f"\n[+] Reference Cameras Found : {len(cameras)}")
    for cam, vids in cameras.items():
        print(f"    • {cam:<26}: {len(vids)} reference video(s)")
    print(f"[+] Test Videos to Verify   : {len(test_videos)}")

    # ─────────────────────────────────────────────────────────────────────────
    # Step 2: Build / Load Fingerprints for each camera
    # ─────────────────────────────────────────────────────────────────────────
    fingerprints: dict[str, np.ndarray] = {}

    for camera_name, video_paths in cameras.items():
        fingerprint_path = Path(f"data/fingerprints/{camera_name}.npy")

        # Detect native resolution from the first video of this camera
        cap = cv2.VideoCapture(str(video_paths[0]))
        if not cap.isOpened():
            print(f"\n[ERROR] Could not open: {video_paths[0]}")
            continue
        ref_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        ref_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        rotation = int(cap.get(cv2.CAP_PROP_ORIENTATION_META))
        cap.release()

        if rotation not in (0, 90, 180, 270):
            rotation = 0
        if rotation in (90, 270):
            ref_w, ref_h = ref_h, ref_w
        expected_shape = (ref_h, ref_w)

        builder = FingerprintBuilder(
            frames_dir="data/frames/reference",
            frame_size=expected_shape,
        )

        fingerprint = None
        if fingerprint_path.exists():
            try:
                fingerprint = builder.load(camera_name, "data/fingerprints")
                if tuple(fingerprint.shape) != expected_shape:
                    logger.info("Resolution mismatch for %s — rebuilding.", camera_name)
                    fingerprint = None
                else:
                    logger.info("Loaded fingerprint for %s (shape: %s).", camera_name, fingerprint.shape)
            except Exception as e:
                logger.warning("Could not load fingerprint for %s (%s) — rebuilding.", camera_name, e)
                fingerprint = None

        if fingerprint is None:
            print(f"\n[+] Building fingerprint for camera: {camera_name}")
            try:
                fingerprint = builder.build_from_videos(
                    video_paths=[str(p) for p in video_paths],
                    camera_name=camera_name,
                    max_frames_per_video=200,
                    skip_frames=10,
                )
                builder.save(fingerprint, camera_name, "data/fingerprints")
            except FingerprintError as e:
                print(f"\n[ERROR] Failed to build fingerprint for {camera_name}: {e}")
                continue

        fingerprints[camera_name] = fingerprint

    if not fingerprints:
        print("\n[ERROR] No fingerprints available. Verify reference videos.")
        return

    # ─────────────────────────────────────────────────────────────────────────
    # Step 3: Forensic Multi-Metric Evaluation of each Test Video
    # ─────────────────────────────────────────────────────────────────────────
    evaluator = Evaluator(base_dir="results")

    for test_video in test_videos:
        print(f"\n{'='*70}")
        print(f"🎬 Forensic Attributed Analysis: {test_video.name}")
        print(f"{'='*70}")

        # Claimed Source Detection (Suggestion 6)
        claimed_camera = _infer_claimed_camera(test_video.name, list(fingerprints.keys()))
        if claimed_camera:
            print(f"[+] Claimed Source (Inferred from filename): '{claimed_camera}'")
        else:
            print("[+] Claimed Source: Unknown / Unspecified")

        # Group fingerprints by resolution for efficient PRNU residual reuse
        shape_groups: dict[tuple, dict[str, np.ndarray]] = {}
        for camera_name, fingerprint in fingerprints.items():
            shape_groups.setdefault(tuple(fingerprint.shape), {})[camera_name] = fingerprint

        all_video_results = {}

        for shape, camera_group in shape_groups.items():
            logger.info("Correlating against %d camera(s) at resolution %dx%d", len(camera_group), shape[1], shape[0])
            analyzer = VideoAnalyzer(
                frames_dir="data/frames/test",
                frame_size=shape,
                pce_threshold=DEFAULT_PCE_THRESHOLD,
            )

            try:
                group_comparison = analyzer.analyze_multiple(
                    video_path=str(test_video),
                    fingerprints=camera_group,
                    max_frames=200,
                    skip_frames=15,
                    claimed_camera=claimed_camera,
                )
                for cam_name, summary in group_comparison["all_results"].items():
                    res = {
                        "video_path": str(test_video.resolve()),
                        "video_name": test_video.name,
                        **summary,
                    }
                    # Save per-device chart (.png) only; one final report is saved below
                    evaluator.save_result(res, save_txt=False)
                    all_video_results[cam_name] = res

            except VideoAnalyzerError as e:
                logger.error("Analysis failed for shape group %s: %s", shape, e)

        if not all_video_results:
            print(f"[!] No valid comparisons could be computed for {test_video.name}")
            continue

        # ─── Global Consolidation across ALL Resolution Groups ────────────────
        consolidated = consolidate_multi_group_analysis(
            video_name=test_video.name,
            all_camera_results=all_video_results,
            pce_threshold=DEFAULT_PCE_THRESHOLD,
            claimed_camera=claimed_camera,
        )

        # Print single final 0-100% authenticity score (Option A)
        final_score = consolidated["authenticity_score"]
        verdict_label = consolidated["authenticity_verdict"]
        print(f"\n  Final Authenticity Score: {final_score:.2f}% ({verdict_label})")

        # Save multi-candidate ranking report (.txt) and ranking chart (.png)
        evaluator.save_ranking_report(
            video_name=test_video.stem,
            ranking_summary=consolidated,
        )

    print(f"\n[+] All forensic analyses completed successfully.")
    print(f"[+] Comprehensive reports and charts saved in: results/{evaluator.run_dir.name}/")
    print("=" * 70)


if __name__ == "__main__":
    main()

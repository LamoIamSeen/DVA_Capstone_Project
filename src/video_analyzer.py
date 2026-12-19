# -*- coding: UTF-8 -*-
"""
Video Analyzer — Forensic PRNU Video Authentication Engine
============================================================
Analyzes unknown video files against reference camera sensor fingerprints.
Implements multi-metric forensic evaluation:
  1. Relative Ranking & Score Gap (PCE_best - PCE_second) / PCE_best
  2. Frame-level Majority Voting (frames above threshold, match ratio)
  3. Four-tier Forensic Confidence Levels (No Match, Inconclusive, Probable, Strong)
  4. Known / Claimed Source Hypothesis Testing
  5. Forensically Accurate Inconclusive Attribution Verdicts
"""

import logging
import math
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

import prnu
from src.video_processor import VideoProcessor, VideoProcessorError

# ─── Logger setup ────────────────────────────────────────────────────────────
logger = logging.getLogger("VideoAnalyzer")

# ─── Constants ────────────────────────────────────────────────────────────────
DEFAULT_PCE_THRESHOLD = 45.0         # Acceptance threshold for match
DEFAULT_FRAME_SIZE    = (1080, 1920)
DEFAULT_MAJORITY_THRESHOLD = 0.50    # Minimum 50% of frames must exceed threshold
MIN_PCE_THRESHOLD     = 1.0          # Minimum allowed threshold
MAX_PCE_THRESHOLD     = 10_000       # Maximum allowed threshold

# Forensic Confidence Levels
CONF_NO_MATCH     = "No Match"       # PCE < 30
CONF_INCONCLUSIVE = "Inconclusive"   # 30 <= PCE < 60
CONF_PROBABLE     = "Probable Match" # 60 <= PCE < 100
CONF_STRONG       = "Strong Match"   # PCE >= 100


class VideoAnalyzerError(Exception):
    """Raised when video analysis fails."""
    pass


def compute_authenticity_score(
    best_score: float,
    pce_threshold: float = DEFAULT_PCE_THRESHOLD,
    match_ratio: float = 1.0,
    majority_passed: bool = True,
) -> float:
    """
    Maps PRNU correlation (Avg PCE) and frame consistency into a single
    authenticity score from 0.0 to 100.0%.

    Scores >= 50.0% indicate REAL (reference sensor noise verified);
    scores < 50.0% indicate NOT REAL (below threshold or failed majority voting).
    """
    if best_score <= 0.0:
        return 0.0

    steepness = 0.08
    pce_component = 100.0 / (1.0 + math.exp(-steepness * (best_score - pce_threshold)))
    consistency_component = max(0.0, min(1.0, float(match_ratio))) * 100.0
    raw_score = 0.80 * pce_component + 0.20 * consistency_component

    if best_score >= pce_threshold and majority_passed:
        score = max(50.0, raw_score)
    else:
        score = min(49.99, raw_score)

    return round(max(0.0, min(100.0, score)), 2)


def evaluate_option_a_authenticity(
    best_score: float,
    pce_threshold: float = DEFAULT_PCE_THRESHOLD,
    match_ratio: float = 1.0,
    majority_passed: bool = True,
) -> dict:
    """
    Option A (Reference-Based Authenticity): classifies a test video as
    REAL or NOT REAL based on whether its PRNU fingerprint matches a known
    reference camera above the acceptance threshold with majority frame support.
    """
    is_real = bool(best_score >= pce_threshold and majority_passed)
    authenticity_score = compute_authenticity_score(
        best_score=best_score,
        pce_threshold=pce_threshold,
        match_ratio=match_ratio,
        majority_passed=majority_passed,
    )
    return {
        "is_real": is_real,
        "authenticity_verdict": "REAL" if is_real else "NOT REAL",
        "authenticity_score": authenticity_score,
    }


class VideoAnalyzer:
    """
    Forensic video analyzer comparing video noise residuals against camera PRNU fingerprints.

    Parameters:
    ----------
    frames_dir              : Directory for extracted frames cache
    frame_size              : Target frame size (height, width)
    pce_threshold           : PCE decision threshold (default 60.0)
    majority_vote_threshold : Fraction of frames required above threshold (default 0.50)
    confidence_tiers        : Tuple of (no_match_bound, inconclusive_bound, probable_bound)
    """

    def __init__(
        self,
        frames_dir: str = "data/frames/test",
        frame_size: tuple = DEFAULT_FRAME_SIZE,
        pce_threshold: float = DEFAULT_PCE_THRESHOLD,
        majority_vote_threshold: float = DEFAULT_MAJORITY_THRESHOLD,
        confidence_tiers: Optional[Tuple[float, float, float]] = None,
    ):
        self.frame_size = frame_size
        self.pce_threshold = self._validate_threshold(pce_threshold)
        self.majority_vote_threshold = float(majority_vote_threshold)
        if confidence_tiers is None:
            self.confidence_tiers = (30.0, max(30.0, self.pce_threshold), 100.0)
        else:
            self.confidence_tiers = confidence_tiers
        self.processor = VideoProcessor(
            output_dir=frames_dir,
            frame_size=frame_size,
        )

    # ─── Single-Camera Analysis ──────────────────────────────────────────────

    def analyze(
        self,
        video_path: str,
        fingerprint: np.ndarray,
        camera_label: str = "Unknown Camera",
        max_frames: int = 50,
        skip_frames: int = 10,
    ) -> dict:
        """
        Analyzes one video against a single camera fingerprint.

        Parameters:
        ----------
        video_path    : Path to the video file
        fingerprint   : Reference camera PRNU fingerprint
        camera_label  : Name of the reference camera
        max_frames    : Maximum frames to extract
        skip_frames   : Step size between sampled frames

        Returns:
        --------
        Dictionary with complete forensic analysis metrics.
        """
        self._validate_fingerprint(fingerprint)

        logger.info(
            "Starting 1-to-1 analysis: %s | Camera: %s",
            Path(video_path).name, camera_label,
        )

        try:
            frames = self.processor.extract_frames(
                video_path=video_path,
                max_frames=max_frames,
                skip_frames=skip_frames,
            )
        except (VideoProcessorError, FileNotFoundError) as e:
            raise VideoAnalyzerError(f"Failed to extract frames: {e}")

        pce_scores = []
        cc_scores  = []
        frame_logs = []

        logger.info("Analyzing %d extracted frames...", len(frames))

        for i, frame in enumerate(frames):
            frame_result = self._analyze_frame(frame, fingerprint, i)
            pce_scores.append(frame_result["pce"])
            cc_scores.append(frame_result["cc"])
            frame_logs.append(frame_result)

        # ─── Majority Voting & Distribution Statistics ─────────────────────────
        pce_array = np.array(pce_scores, dtype=np.float64) if pce_scores else np.array([0.0])
        avg_pce    = float(np.mean(pce_array))
        max_pce    = float(np.max(pce_array))
        min_pce    = float(np.min(pce_array))
        median_pce = float(np.median(pce_array))
        std_pce    = float(np.std(pce_array))

        frames_analyzed = len(frames)
        frames_above_threshold = int(np.sum(pce_array >= self.pce_threshold))
        match_ratio = float(frames_above_threshold / frames_analyzed) if frames_analyzed > 0 else 0.0
        majority_passed = bool(match_ratio >= self.majority_vote_threshold)

        # Confidence level
        confidence = self._compute_confidence(avg_pce)

        # Forensic Match Decision: requires aggregate PCE >= threshold AND majority voting passed
        is_match = bool(avg_pce >= self.pce_threshold and majority_passed)
        auth_eval = evaluate_option_a_authenticity(
            best_score=avg_pce,
            pce_threshold=self.pce_threshold,
            match_ratio=match_ratio,
            majority_passed=majority_passed,
        )
        verdict  = self._get_single_verdict(
            avg_pce=avg_pce,
            max_pce=max_pce,
            match_ratio=match_ratio,
            frames_above=frames_above_threshold,
            frames_total=frames_analyzed,
            is_match=is_match,
            confidence=confidence,
            camera_label=camera_label,
        )

        result = {
            "video_path"             : str(Path(video_path).resolve()),
            "video_name"             : Path(video_path).name,
            "camera_label"           : camera_label,
            "frames_analyzed"        : frames_analyzed,
            "frames_above_threshold" : frames_above_threshold,
            "match_ratio"            : match_ratio,
            "majority_threshold"     : self.majority_vote_threshold,
            "majority_passed"        : majority_passed,
            "pce_threshold"          : self.pce_threshold,
            "pce_avg"                : avg_pce,
            "pce_median"             : median_pce,
            "pce_max"                : max_pce,
            "pce_min"                : min_pce,
            "pce_std"                : std_pce,
            "pce_scores"             : pce_scores,
            "cc_scores"              : cc_scores,
            "is_match"               : is_match,
            "is_real"                : auth_eval["is_real"],
            "authenticity_verdict"   : auth_eval["authenticity_verdict"],
            "authenticity_score"     : auth_eval["authenticity_score"],
            "confidence"             : confidence,
            "verdict"                : verdict,
            "frame_details"          : frame_logs,
        }

        self._log_result(result)
        return result

    # ─── Multi-Camera Candidate Analysis ─────────────────────────────────────

    def analyze_multiple(
        self,
        video_path: str,
        fingerprints: Dict[str, np.ndarray],
        max_frames: int = 50,
        skip_frames: int = 10,
        claimed_camera: Optional[str] = None,
    ) -> dict:
        """
        Compares a video against multiple candidate camera fingerprints.
        Computes relative ranking, separation margin (Gap), majority voting,
        and forensically sound attribution verdicts.

        Parameters:
        ----------
        video_path     : Path to the video file
        fingerprints   : Dictionary mapping camera_name -> fingerprint array
        max_frames     : Maximum frames to extract
        skip_frames    : Frame sampling interval
        claimed_camera : Optional known/claimed source camera name

        Returns:
        --------
        Dictionary containing relative rankings, score gaps, claimed source test,
        and forensic attribution conclusion.
        """
        if not fingerprints:
            raise VideoAnalyzerError("At least one fingerprint must be provided.")

        logger.info(
            "Multi-candidate comparison: '%s' against %d camera(s)",
            Path(video_path).name, len(fingerprints),
        )

        # Extract video frames once for all candidate comparisons
        try:
            frames = self.processor.extract_frames(
                video_path=video_path,
                max_frames=max_frames,
                skip_frames=skip_frames,
            )
        except (VideoProcessorError, FileNotFoundError) as e:
            raise VideoAnalyzerError(f"Failed to extract frames: {e}")

        # Validate fingerprints
        for camera_name, fp in fingerprints.items():
            self._validate_fingerprint(fp)
            if tuple(fp.shape) != tuple(self.frame_size):
                raise VideoAnalyzerError(
                    f"Fingerprint for {camera_name} has shape {fp.shape}; "
                    f"this analyzer handles {self.frame_size}. Group fingerprints by shape."
                )

        # Compute noise residuals and correlate against each camera
        pce_by_camera = {name: [] for name in fingerprints}
        cc_by_camera  = {name: [] for name in fingerprints}

        for frame_idx, frame in enumerate(frames):
            residual = prnu.extract_single(frame)
            for camera_name, fp in fingerprints.items():
                outcome = self._compare_residual(residual, fp, frame_idx)
                pce_by_camera[camera_name].append(outcome["pce"])
                cc_by_camera[camera_name].append(outcome["cc"])

        # Aggregate metrics per candidate
        results = {}
        for camera_name in fingerprints:
            pce_list = pce_by_camera[camera_name]
            pce_arr  = np.array(pce_list, dtype=np.float64) if pce_list else np.array([0.0])

            avg_pce    = float(np.mean(pce_arr))
            median_pce = float(np.median(pce_arr))
            max_pce    = float(np.max(pce_arr))
            min_pce    = float(np.min(pce_arr))
            std_pce    = float(np.std(pce_arr))

            frames_analyzed = len(frames)
            frames_above = int(np.sum(pce_arr >= self.pce_threshold))
            match_ratio = float(frames_above / frames_analyzed) if frames_analyzed > 0 else 0.0
            majority_passed = bool(match_ratio >= self.majority_vote_threshold)

            confidence = self._compute_confidence(avg_pce)
            is_match = bool(avg_pce >= self.pce_threshold and majority_passed)
            verdict  = self._get_single_verdict(
                avg_pce=avg_pce,
                max_pce=max_pce,
                match_ratio=match_ratio,
                frames_above=frames_above,
                frames_total=frames_analyzed,
                is_match=is_match,
                confidence=confidence,
                camera_label=camera_name,
            )

            results[camera_name] = {
                "camera_label"           : camera_name,
                "pce_avg"                : avg_pce,
                "pce_median"             : median_pce,
                "pce_max"                : max_pce,
                "pce_min"                : min_pce,
                "pce_std"                : std_pce,
                "pce_scores"             : pce_list,
                "cc_scores"              : cc_by_camera[camera_name],
                "frames_analyzed"        : frames_analyzed,
                "frames_above_threshold" : frames_above,
                "match_ratio"            : match_ratio,
                "majority_passed"        : majority_passed,
                "pce_threshold"          : self.pce_threshold,
                "is_match"               : is_match,
                "confidence"             : confidence,
                "verdict"                : verdict,
            }

        # ─── Relative Ranking & Margin Evaluation ──────────────────────────────
        ranked_items = sorted(
            results.items(),
            key=lambda item: item[1]["pce_avg"],
            reverse=True,
        )

        best_match = ranked_items[0][0]
        best_score = ranked_items[0][1]["pce_avg"]
        best_stats = ranked_items[0][1]

        second_match = ranked_items[1][0] if len(ranked_items) > 1 else None
        second_score = ranked_items[1][1]["pce_avg"] if len(ranked_items) > 1 else 0.0

        # Relative Score Gap: (PCE_best - PCE_second) / PCE_best
        if best_score > 0.0 and len(ranked_items) > 1:
            score_gap = float(((best_score - second_score) / best_score) * 100.0)
        else:
            score_gap = 0.0

        # Attach rank and gap_to_best to each candidate
        ranked_results = []
        for rank_idx, (cam, cam_dict) in enumerate(ranked_items, start=1):
            cam_score = cam_dict["pce_avg"]
            gap_to_top = float(((best_score - cam_score) / best_score) * 100.0) if best_score > 0 else 0.0
            cam_dict["rank"] = rank_idx
            cam_dict["gap_to_best"] = gap_to_top
            ranked_results.append((cam, cam_dict))

        # Evidence strength of the gap
        if len(ranked_results) <= 1:
            gap_strength = "N/A (Single Reference)"
        elif score_gap >= 30.0:
            gap_strength = "Strong (>= 30%)"
        elif score_gap >= 15.0:
            gap_strength = "Moderate (15-30%)"
        else:
            gap_strength = "Weak (< 15%)"

        # Forensic Attribution Verdict
        attribution_status, attribution_verdict = self._evaluate_attribution(
            best_match=best_match,
            best_score=best_score,
            best_stats=best_stats,
            second_match=second_match,
            second_score=second_score,
            score_gap=score_gap,
            num_candidates=len(ranked_results),
        )

        # ─── Claimed Source Hypothesis Testing (Suggestion 6) ──────────────────
        claimed_test = None
        if claimed_camera:
            claimed_test = self._evaluate_claimed_source(
                claimed_camera=claimed_camera,
                results=results,
                best_match=best_match,
            )

        auth_eval = evaluate_option_a_authenticity(
            best_score=best_score,
            pce_threshold=self.pce_threshold,
            match_ratio=best_stats.get("match_ratio", 0.0),
            majority_passed=best_stats.get("majority_passed", False),
        )

        summary = {
            "video_name"          : Path(video_path).name,
            "video_path"          : str(Path(video_path).resolve()),
            "best_match"          : best_match,
            "best_score"          : best_score,
            "second_match"        : second_match,
            "second_score"        : second_score,
            "score_gap"           : score_gap,
            "gap_strength"        : gap_strength,
            "attribution_status"  : attribution_status,
            "attribution_verdict" : attribution_verdict,
            "is_authentic"        : (attribution_status == "MATCH"),
            "is_real"             : auth_eval["is_real"],
            "authenticity_verdict": auth_eval["authenticity_verdict"],
            "authenticity_score"  : auth_eval["authenticity_score"],
            "claimed_camera"      : claimed_camera,
            "claimed_test"        : claimed_test,
            "ranked_results"      : ranked_results,
            "all_results"         : results,
            "pce_threshold"       : self.pce_threshold,
        }

        logger.info(
            "Attribution outcome for '%s': %s (Top: %s, PCE=%.2f, Gap=%.1f%%)",
            Path(video_path).name, attribution_status, best_match, best_score, score_gap,
        )

        return summary

    # ─── Forensic Evaluation Helpers ─────────────────────────────────────────

    def _evaluate_attribution(
        self,
        best_match: str,
        best_score: float,
        best_stats: dict,
        second_match: Optional[str],
        second_score: float,
        score_gap: float,
        num_candidates: int,
    ) -> Tuple[str, str]:
        """
        Determines the forensically correct conclusion based on threshold,
        majority voting, and relative candidate separation.
        """
        threshold = self.pce_threshold
        match_ratio = best_stats.get("match_ratio", 0.0)
        majority_passed = best_stats.get("majority_passed", False)
        max_pce = best_stats.get("pce_max", 0.0)

        # Case 1: Below threshold — NEVER attribute to camera!
        if best_score < threshold:
            verdict = (
                f"The closest reference fingerprint was '{best_match}' (Avg PCE = {best_score:.2f}, "
                f"Max PCE = {max_pce:.2f}), but the correlation is below the acceptance threshold ({threshold:.1f}). "
                f"Therefore, the result is INCONCLUSIVE and no reliable camera attribution can be made."
            )
            return ("INCONCLUSIVE", verdict)

        # Case 2: Above threshold, but close rival (Gap < 15%) — Forensic Uncertainty!
        if num_candidates > 1 and score_gap < 15.0:
            verdict = (
                f"Inconclusive / Ambiguous: Highest correlation was '{best_match}' (Avg PCE = {best_score:.2f}), "
                f"but the separation gap from runner-up '{second_match}' (Avg PCE = {second_score:.2f}) "
                f"is only {score_gap:.1f}%. A narrow separation margin indicates camera fingerprint ambiguity."
            )
            return ("AMBIGUOUS", verdict)

        # Case 3: Above threshold, but majority voting failed (e.g. 1 spike frame)
        if not majority_passed:
            verdict = (
                f"Inconclusive (Frame Inconsistency): Closest candidate '{best_match}' achieved Avg PCE = {best_score:.2f}, "
                f"but only {match_ratio:.1%} of frames exceeded threshold {threshold:.1f} "
                f"(failed {self.majority_vote_threshold:.0%} majority voting requirement)."
            )
            return ("INCONCLUSIVE", verdict)

        # Case 4: Positive attribution
        confidence = best_stats.get("confidence", CONF_PROBABLE)
        verdict = (
            f"Positive Attribution: Video is attributed to '{best_match}' (Confidence: {confidence}, "
            f"Avg PCE = {best_score:.2f}, Gap = {score_gap:.1f}%, Frame match ratio = {match_ratio:.1%})."
        )
        return ("MATCH", verdict)

    def _evaluate_claimed_source(
        self,
        claimed_camera: str,
        results: Dict[str, dict],
        best_match: str,
    ) -> dict:
        """
        Evaluates the specific forensic hypothesis:
        H0: Video originated from claimed_camera
        H1: Video originated from a different source
        """
        # Look up claimed camera (case-insensitive / normalized)
        target_key = None
        norm_claimed = re.sub(r"[^a-zA-Z0-9]", "", claimed_camera).lower()
        for cam in results:
            if re.sub(r"[^a-zA-Z0-9]", "", cam).lower() == norm_claimed:
                target_key = cam
                break

        if not target_key:
            return {
                "claimed_camera" : claimed_camera,
                "found_in_set"   : False,
                "status"         : "UNTESTED",
                "summary"        : f"Claimed camera '{claimed_camera}' not present in reference fingerprint library.",
            }

        cam_stats = results[target_key]
        pce_avg = cam_stats["pce_avg"]
        is_match = cam_stats["is_match"]
        is_top = (target_key == best_match)

        if is_match and is_top:
            hypothesis_verdict = "ACCEPTED"
            summary_txt = f"Claimed source '{claimed_camera}' verified: correlation confirmed (Avg PCE = {pce_avg:.2f})."
        elif is_match and not is_top:
            hypothesis_verdict = "CONTESTED"
            summary_txt = (
                f"Claimed source '{claimed_camera}' correlated (Avg PCE = {pce_avg:.2f}), "
                f"but ranked below '{best_match}' (Avg PCE = {results[best_match]['pce_avg']:.2f})."
            )
        elif pce_avg >= self.confidence_tiers[0]:  # 30.0
            hypothesis_verdict = "INCONCLUSIVE"
            summary_txt = (
                f"Claimed source '{claimed_camera}' yielded sub-threshold correlation (Avg PCE = {pce_avg:.2f} < {self.pce_threshold:.1f}). "
                f"Insufficient evidence to verify claimed provenance."
            )
        else:
            hypothesis_verdict = "REJECTED"
            summary_txt = (
                f"Claimed source '{claimed_camera}' rejected: no significant sensor noise correlation "
                f"(Avg PCE = {pce_avg:.2f} < 30.0)."
            )

        return {
            "claimed_camera"     : claimed_camera,
            "matched_key"        : target_key,
            "found_in_set"       : True,
            "pce_avg"            : pce_avg,
            "pce_median"         : cam_stats.get("pce_median", 0.0),
            "pce_max"            : cam_stats.get("pce_max", 0.0),
            "match_ratio"        : cam_stats.get("match_ratio", 0.0),
            "is_top_match"       : is_top,
            "hypothesis_verdict" : hypothesis_verdict,
            "status"             : hypothesis_verdict,
            "summary"            : summary_txt,
        }

    # ─── Frame Processing Helpers ────────────────────────────────────────────

    def _analyze_frame(
        self,
        frame: np.ndarray,
        fingerprint: np.ndarray,
        frame_idx: int = 0,
    ) -> dict:
        """Analyzes one frame and calculates PCE and CC."""
        if frame.shape[:2] != fingerprint.shape:
            raise VideoAnalyzerError(
                f"Frame resolution {frame.shape[1]}x{frame.shape[0]} does not match "
                f"the fingerprint resolution {fingerprint.shape[1]}x{fingerprint.shape[0]}. "
                "Rebuild the fingerprint using reference videos with matching native resolution."
            )

        noise_residual = prnu.extract_single(frame)
        return self._compare_residual(noise_residual, fingerprint, frame_idx)

    @staticmethod
    def _compare_residual(noise_residual: np.ndarray, fingerprint: np.ndarray, frame_idx: int = 0) -> dict:
        """Compare an already-extracted residual with a camera fingerprint."""
        cc_map = prnu.crosscorr_2d(fingerprint.copy(), noise_residual.copy())
        pce_result = prnu.pce(cc_map)

        logger.debug(
            "Frame %d — PCE: %.2f | CC: %.4f",
            frame_idx, pce_result["pce"], pce_result["cc"],
        )

        return {
            "frame_idx": frame_idx,
            "pce"      : float(pce_result["pce"]),
            "cc"       : float(pce_result["cc"]),
            "peak"     : pce_result["peak"],
        }

    def _compute_confidence(self, avg_pce: float) -> str:
        """
        Maps PCE score to four standardized forensic confidence tiers:
          - PCE < 30      : No Match
          - 30 <= PCE < 60 : Inconclusive
          - 60 <= PCE < 100: Probable Match
          - PCE >= 100     : Strong Match
        """
        low, mid, high = self.confidence_tiers
        if avg_pce < low:
            return CONF_NO_MATCH
        elif avg_pce < mid:
            return CONF_INCONCLUSIVE
        elif avg_pce < high:
            return CONF_PROBABLE
        else:
            return CONF_STRONG

    def _get_single_verdict(
        self,
        avg_pce: float,
        max_pce: float,
        match_ratio: float,
        frames_above: int,
        frames_total: int,
        is_match: bool,
        confidence: str,
        camera_label: str,
    ) -> str:
        """Constructs human-readable forensic verdict for a 1-to-1 comparison."""
        if confidence == CONF_NO_MATCH:
            return f"❌ No Match: Video noise does not correlate with camera '{camera_label}' (Avg PCE = {avg_pce:.2f} < 30.0)."
        elif confidence == CONF_INCONCLUSIVE:
            return (
                f"⚠️ Inconclusive: Correlation (Avg PCE = {avg_pce:.2f}, Max = {max_pce:.2f}) "
                f"is below the acceptance threshold ({self.pce_threshold:.1f}). No reliable camera attribution can be made."
            )
        elif not is_match:
            # avg_pce >= threshold but majority vote failed
            return (
                f"⚠️ Inconclusive (Frame Inconsistency): Avg PCE is {avg_pce:.2f}, but only {frames_above}/{frames_total} "
                f"frames ({match_ratio:.1%}) passed threshold (failed majority voting)."
            )
        else:
            return (
                f"✅ Verified Match: Video matches reference camera '{camera_label}' "
                f"({confidence}, {frames_above}/{frames_total} frames [{match_ratio:.1%}] passed, Avg PCE = {avg_pce:.2f})."
            )

    @staticmethod
    def _validate_fingerprint(fingerprint: np.ndarray) -> None:
        """Validates a fingerprint array."""
        if not isinstance(fingerprint, np.ndarray):
            raise VideoAnalyzerError("Fingerprint must be a NumPy array.")
        if fingerprint.ndim != 2:
            raise VideoAnalyzerError(
                f"Fingerprint must be two-dimensional, but it is {fingerprint.ndim}D."
            )
        if fingerprint.size == 0:
            raise VideoAnalyzerError("Fingerprint is empty.")

    @staticmethod
    def _validate_threshold(threshold: float) -> float:
        """Validates that the threshold is within the allowed range."""
        if not isinstance(threshold, (int, float)):
            raise VideoAnalyzerError("Threshold must be a number.")
        if not (MIN_PCE_THRESHOLD <= threshold <= MAX_PCE_THRESHOLD):
            raise VideoAnalyzerError(
                f"Threshold ({threshold}) is outside the allowed range "
                f"[{MIN_PCE_THRESHOLD}, {MAX_PCE_THRESHOLD}]."
            )
        return float(threshold)

    @staticmethod
    def _log_result(result: dict) -> None:
        """Writes a summary of the result to the logger."""
        logger.info("─" * 50)
        logger.info("📋 Analysis result: %s", result["video_name"])
        logger.info("   Reference camera : %s", result["camera_label"])
        logger.info("   Frames analyzed  : %d", result["frames_analyzed"])
        logger.info("   Frames above thr : %d (%.1f%%)", result["frames_above_threshold"], result["match_ratio"] * 100)
        logger.info("   Average PCE      : %.2f", result["pce_avg"])
        logger.info("   Median PCE       : %.2f", result["pce_median"])
        logger.info("   Maximum PCE      : %.2f", result["pce_max"])
        logger.info("   Confidence       : %s", result["confidence"])
        logger.info("   Verdict          : %s", result["verdict"])
        logger.info("─" * 50)


# ─── Multi-Group Consolidation Utility ───────────────────────────────────────

def consolidate_multi_group_analysis(
    video_name: str,
    all_camera_results: Dict[str, dict],
    pce_threshold: float = DEFAULT_PCE_THRESHOLD,
    majority_vote_threshold: float = DEFAULT_MAJORITY_THRESHOLD,
    claimed_camera: Optional[str] = None,
) -> dict:
    """
    Consolidates camera comparison results across different resolution groups
    into a unified global ranking and forensic attribution evaluation.

    Parameters:
    ----------
    video_name              : Video file name
    all_camera_results      : Dictionary mapping camera_name -> result dict
    pce_threshold           : PCE decision threshold
    majority_vote_threshold : Fraction of frames required above threshold
    claimed_camera          : Optional claimed source camera

    Returns:
    --------
    Unified multi-candidate analysis dictionary.
    """
    if not all_camera_results:
        raise VideoAnalyzerError("No camera results available to consolidate.")

    ranked_items = sorted(
        all_camera_results.items(),
        key=lambda item: item[1]["pce_avg"],
        reverse=True,
    )

    best_match = ranked_items[0][0]
    best_score = ranked_items[0][1]["pce_avg"]
    best_stats = ranked_items[0][1]

    second_match = ranked_items[1][0] if len(ranked_items) > 1 else None
    second_score = ranked_items[1][1]["pce_avg"] if len(ranked_items) > 1 else 0.0

    if best_score > 0.0 and len(ranked_items) > 1:
        score_gap = float(((best_score - second_score) / best_score) * 100.0)
    else:
        score_gap = 0.0

    ranked_results = []
    for rank_idx, (cam, cam_dict) in enumerate(ranked_items, start=1):
        cam_score = cam_dict["pce_avg"]
        gap_to_top = float(((best_score - cam_score) / best_score) * 100.0) if best_score > 0 else 0.0
        cam_dict["rank"] = rank_idx
        cam_dict["gap_to_best"] = gap_to_top
        ranked_results.append((cam, cam_dict))

    if len(ranked_results) <= 1:
        gap_strength = "N/A (Single Reference)"
    elif score_gap >= 30.0:
        gap_strength = "Strong (>= 30%)"
    elif score_gap >= 15.0:
        gap_strength = "Moderate (15-30%)"
    else:
        gap_strength = "Weak (< 15%)"

    # Forensic conclusion
    match_ratio = best_stats.get("match_ratio", 0.0)
    majority_passed = best_stats.get("majority_passed", False)
    max_pce = best_stats.get("pce_max", 0.0)

    if best_score < pce_threshold:
        attribution_status = "INCONCLUSIVE"
        attribution_verdict = (
            f"The closest reference fingerprint was '{best_match}' (Avg PCE = {best_score:.2f}, "
            f"Max PCE = {max_pce:.2f}), but the correlation is below the acceptance threshold ({pce_threshold:.1f}). "
            f"Therefore, the result is INCONCLUSIVE and no reliable camera attribution can be made."
        )
    elif len(ranked_results) > 1 and score_gap < 15.0:
        attribution_status = "AMBIGUOUS"
        attribution_verdict = (
            f"Inconclusive / Ambiguous: Highest correlation was '{best_match}' (Avg PCE = {best_score:.2f}), "
            f"but separation gap from runner-up '{second_match}' (Avg PCE = {second_score:.2f}) "
            f"is only {score_gap:.1f}%. A narrow separation margin indicates camera attribution ambiguity."
        )
    elif not majority_passed:
        attribution_status = "INCONCLUSIVE"
        attribution_verdict = (
            f"Inconclusive (Frame Inconsistency): Closest candidate '{best_match}' achieved Avg PCE = {best_score:.2f}, "
            f"but only {match_ratio:.1%} of frames exceeded threshold {pce_threshold:.1f} "
            f"(failed {majority_vote_threshold:.0%} majority voting requirement)."
        )
    else:
        attribution_status = "MATCH"
        confidence = best_stats.get("confidence", CONF_PROBABLE)
        attribution_verdict = (
            f"Positive Attribution: Video is attributed to '{best_match}' (Confidence: {confidence}, "
            f"Avg PCE = {best_score:.2f}, Gap = {score_gap:.1f}%, Frame match ratio = {match_ratio:.1%})."
        )

    # Claimed Camera evaluation
    claimed_test = None
    if claimed_camera:
        norm_claimed = re.sub(r"[^a-zA-Z0-9]", "", claimed_camera).lower()
        target_key = None
        for cam in all_camera_results:
            if re.sub(r"[^a-zA-Z0-9]", "", cam).lower() == norm_claimed:
                target_key = cam
                break

        if target_key:
            c_stats = all_camera_results[target_key]
            c_pce = c_stats["pce_avg"]
            c_match = c_stats["is_match"]
            is_top = (target_key == best_match)

            if c_match and is_top:
                c_verdict = "ACCEPTED"
                c_summary = f"Claimed source '{claimed_camera}' verified: sensor noise confirmed (Avg PCE = {c_pce:.2f})."
            elif c_match and not is_top:
                c_verdict = "CONTESTED"
                c_summary = (
                    f"Claimed source '{claimed_camera}' correlated (Avg PCE = {c_pce:.2f}), "
                    f"but ranked below '{best_match}' (Avg PCE = {best_score:.2f})."
                )
            elif c_pce >= 30.0:
                c_verdict = "INCONCLUSIVE"
                c_summary = (
                    f"Claimed source '{claimed_camera}' yielded sub-threshold correlation (Avg PCE = {c_pce:.2f} < {pce_threshold:.1f}). "
                    f"Insufficient evidence to verify claimed provenance."
                )
            else:
                c_verdict = "REJECTED"
                c_summary = f"Claimed source '{claimed_camera}' rejected: no correlation (Avg PCE = {c_pce:.2f} < 30.0)."

            claimed_test = {
                "claimed_camera"     : claimed_camera,
                "matched_key"        : target_key,
                "found_in_set"       : True,
                "pce_avg"            : c_pce,
                "pce_median"         : c_stats.get("pce_median", 0.0),
                "pce_max"            : c_stats.get("pce_max", 0.0),
                "match_ratio"        : c_stats.get("match_ratio", 0.0),
                "is_top_match"       : is_top,
                "hypothesis_verdict" : c_verdict,
                "status"             : c_verdict,
                "summary"            : c_summary,
            }
        else:
            claimed_test = {
                "claimed_camera" : claimed_camera,
                "found_in_set"   : False,
                "status"         : "UNTESTED",
                "summary"        : f"Claimed camera '{claimed_camera}' not found among evaluated fingerprints.",
            }

    auth_eval = evaluate_option_a_authenticity(
        best_score=best_score,
        pce_threshold=pce_threshold,
        match_ratio=match_ratio,
        majority_passed=majority_passed,
    )

    return {
        "video_name"          : video_name,
        "best_match"          : best_match,
        "best_score"          : best_score,
        "second_match"        : second_match,
        "second_score"        : second_score,
        "score_gap"           : score_gap,
        "gap_strength"        : gap_strength,
        "attribution_status"  : attribution_status,
        "attribution_verdict" : attribution_verdict,
        "is_authentic"        : (attribution_status == "MATCH"),
        "is_real"             : auth_eval["is_real"],
        "authenticity_verdict": auth_eval["authenticity_verdict"],
        "authenticity_score"  : auth_eval["authenticity_score"],
        "claimed_camera"      : claimed_camera,
        "claimed_test"        : claimed_test,
        "ranked_results"      : ranked_results,
        "all_results"         : all_camera_results,
        "pce_threshold"       : pce_threshold,
    }

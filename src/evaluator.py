# -*- coding: UTF-8 -*-
"""
Evaluator — Forensic PRNU Performance Assessment & Publication-Grade Plotting
==============================================================================
Calculates performance metrics and generates academic / forensic artifacts:
  - Per-frame PCE charts with majority voting overlays (.png)
  - Detailed single-comparison reports (.txt)
  - Candidate relative ranking reports and horizontal bar charts (.png, .txt)
  - ROC curves with AUC and operating point annotations (.png)
  - FAR vs FRR trade-off curves with EER intersection (.png)
  - Genuine vs Impostor PCE score distribution histograms (.png)
  - Comprehensive biometric validation reports (.txt)

All outputs for a single run are stored together in one timestamped folder inside results/.
"""

import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend: safe for scripts and headless servers
import matplotlib.pyplot as plt
import numpy as np

# ─── Logger setup ────────────────────────────────────────────────────────────
logger = logging.getLogger("Evaluator")

# ─── Plot Styling ────────────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.dpi"      : 150,
    "font.size"       : 11,
    "axes.titlesize"  : 13,
    "axes.labelsize"  : 11,
    "axes.grid"       : True,
    "grid.alpha"      : 0.3,
    "figure.facecolor": "white",
})

COLORS = {
    "primary"   : "#4361EE",
    "secondary" : "#3F37C9",
    "success"   : "#2DC653",
    "danger"    : "#E63946",
    "warning"   : "#F4A261",
    "neutral"   : "#6C757D",
    "purple"    : "#7209B7",
    "cyan"      : "#4CC9F0",
    "dark"      : "#212529",
}


class EvaluatorError(Exception):
    """Raised when evaluation or plotting fails."""
    pass


class Evaluator:
    """
    Forensic evaluator for PRNU camera verification and biometric validation.

    Parameters:
    ----------
    base_dir  : Root results directory (default: "results")
    run_label : Optional custom label; if None a timestamp is used.
    """

    def __init__(self, base_dir: str = "results", run_label: Optional[str] = None):
        if run_label is None:
            run_label = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self.run_dir = Path(base_dir).resolve() / run_label
        self.run_dir.mkdir(parents=True, exist_ok=True)
        logger.info("Run results directory: %s", self.run_dir)

    # ─── Single-Comparison Artifacts ─────────────────────────────────────────

    def save_result(self, result: dict, save_txt: bool = True) -> None:
        """
        Saves PCE chart (.png) and optionally a detailed text report (.txt)
        for a single video-camera pair.
        """
        video_name = result.get("video_name", "unknown")
        camera     = result.get("camera_label", "N/A")
        stem       = f"{video_name}_vs_{camera}"

        # Save PCE chart
        pce_scores = result.get("pce_scores", [])
        if pce_scores:
            self._save_pce_chart(
                pce_scores   = pce_scores,
                threshold    = result.get("pce_threshold", 45.0),
                video_name   = video_name,
                camera_label = camera,
                stem         = stem,
                match_ratio  = result.get("match_ratio", 0.0),
                confidence   = result.get("confidence", "Unknown"),
            )

        # Save TXT report only if requested
        if save_txt:
            self._save_txt_report(result, stem)

    def _save_pce_chart(
        self,
        pce_scores: list,
        threshold: float,
        video_name: str,
        camera_label: str,
        stem: str,
        match_ratio: float = 0.0,
        confidence: str = "Unknown",
    ) -> None:
        """Generates publication-quality per-frame PCE plot with majority voting overlay."""
        self._validate_scores(pce_scores, "pce_scores")

        fig, ax = plt.subplots(figsize=(12, 5.5))
        x = range(1, len(pce_scores) + 1)

        mean_val = float(np.mean(pce_scores))
        median_val = float(np.median(pce_scores))

        colors = [
            COLORS["success"] if p >= threshold else COLORS["danger"]
            for p in pce_scores
        ]

        ax.plot(x, pce_scores, color=COLORS["primary"], linewidth=1.5, alpha=0.75, label="Frame PCE")
        ax.scatter(x, pce_scores, c=colors, s=36, zorder=3)
        ax.axhline(y=threshold, color=COLORS["warning"], linewidth=2.0, linestyle="--", label=f"Threshold ({threshold:.1f})")
        ax.axhline(y=mean_val, color=COLORS["neutral"], linewidth=1.5, linestyle=":", label=f"Mean PCE ({mean_val:.2f})")
        ax.axhline(y=median_val, color=COLORS["purple"], linewidth=1.2, linestyle="-.", label=f"Median PCE ({median_val:.2f})")

        ax.set_xlabel("Frame Index")
        ax.set_ylabel("Peak-to-Correlation Energy (PCE)")
        ax.set_title(f"PRNU Per-Frame Correlation\n{video_name} vs {camera_label}")

        # Info Box
        info_text = (
            f"Frames Analyzed: {len(pce_scores)}\n"
            f"Frames >= Thresh: {sum(1 for p in pce_scores if p >= threshold)} ({match_ratio:.1%})\n"
            f"Confidence: {confidence}"
        )
        ax.text(
            0.02, 0.95, info_text,
            transform=ax.transAxes,
            verticalalignment="top",
            fontsize=9.5,
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#F8F9FA", edgecolor="#CED4DA", alpha=0.9),
        )

        ax.legend(loc="upper right", framealpha=0.9)

        ax.fill_between(
            x, pce_scores, threshold,
            where=[p >= threshold for p in pce_scores],
            alpha=0.12, color=COLORS["success"],
        )
        ax.fill_between(
            x, pce_scores, threshold,
            where=[p < threshold for p in pce_scores],
            alpha=0.08, color=COLORS["danger"],
        )

        plt.tight_layout()
        path = self.run_dir / f"{stem}.png"
        fig.savefig(str(path), bbox_inches="tight")
        plt.close(fig)
        logger.info("💾 Per-frame chart saved: %s", path)

    def _save_txt_report(self, result: dict, stem: str) -> None:
        """Writes detailed single-comparison forensic analysis report."""
        pce_scores = result.get("pce_scores", [])
        verdict    = result.get("verdict", "Undetermined")
        now        = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        lines = [
            "=" * 70,
            "  PRNU Camera Verification Forensic Report",
            f"  Generated : {now}",
            "=" * 70,
            "",
            f"  Video File        : {result.get('video_name', 'N/A')}",
            f"  Reference Camera  : {result.get('camera_label', 'N/A')}",
            f"  Frames Analyzed   : {result.get('frames_analyzed', 0)}",
            "",
            "  ── Forensic PCE Statistics ──────────────────────────────────────────",
            f"  Average PCE (Mean)       : {result.get('pce_avg', 0):.4f}",
            f"  Median PCE               : {result.get('pce_median', 0):.4f}",
            f"  Maximum PCE              : {result.get('pce_max', 0):.4f}",
            f"  Minimum PCE              : {result.get('pce_min', 0):.4f}",
            f"  Standard Deviation       : {result.get('pce_std', 0):.4f}",
            f"  Decision Threshold       : {result.get('pce_threshold', 60.0):.1f}",
            "",
            "  ── Majority Voting Across Frames ────────────────────────────────────",
            f"  Frames Exceeding Thresh  : {result.get('frames_above_threshold', 0)} / {result.get('frames_analyzed', 0)}",
            f"  Frame Match Ratio        : {result.get('match_ratio', 0):.1%}",
            f"  Majority Vote Threshold  : {result.get('majority_threshold', 0.50):.0%}",
            f"  Majority Vote Passed     : {'Yes' if result.get('majority_passed') else 'No'}",
            "",
            "  ── Forensic Conclusion ──────────────────────────────────────────────",
            f"  Confidence Tier          : {result.get('confidence', 'N/A')}",
            f"  Verification Result      : {'MATCH CONFIRMED' if result.get('is_match') else 'NO MATCH / INCONCLUSIVE'}",
            f"  Forensic Verdict         : {verdict}",
            "",
        ]

        if pce_scores:
            lines.append("  ── Frame-by-Frame Correlation Scores ────────────────────────────────")
            th = result.get("pce_threshold", 60.0)
            for i, score in enumerate(pce_scores, start=1):
                mark = "✅ PASS" if score >= th else "❌ FAIL"
                lines.append(f"  Frame {i:>4} : {score:>10.4f}  [{mark}]")
            lines.append("")

        lines.extend([
            "=" * 70,
            f"  Associated Chart : {stem}.png",
            "=" * 70,
        ])

        txt_path = self.run_dir / f"{stem}.txt"
        txt_path.write_text("\n".join(lines), encoding="utf-8")
        logger.info("💾 Report saved: %s", txt_path)

    # ─── Multi-Candidate Relative Ranking Artifacts ──────────────────────────

    def save_ranking_report(
        self,
        video_name: str,
        ranking_summary: dict,
    ) -> None:
        """
        Saves multi-candidate relative ranking report (.txt) and
        a publication-grade horizontal ranking bar chart (.png).
        """
        stem = f"{video_name}_ranking"

        # 1. Generate text report
        self._save_ranking_txt_report(ranking_summary, stem)

        # 2. Generate ranking plot
        self._save_ranking_plot(ranking_summary, stem)

    def _save_ranking_txt_report(self, summary: dict, stem: str) -> None:
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        vname = summary.get("video_name", "N/A")
        threshold = summary.get("pce_threshold", 45.0)
        score_gap = summary.get("score_gap", 0.0)
        gap_strength = summary.get("gap_strength", "N/A")
        verdict = summary.get("attribution_verdict", "N/A")
        status = summary.get("attribution_status", "N/A")
        auth_score = summary.get("authenticity_score", 0.0)
        auth_verdict = summary.get("authenticity_verdict", "NOT REAL")

        lines = [
            "=" * 80,
            "  PRNU Multi-Candidate Forensic Attribution Report",
            f"  Generated : {now}",
            "=" * 80,
            "",
            f"  Video Under Test      : {vname}",
            f"  Authenticity Score    : {auth_score:.2f}%",
            f"  Authenticity Verdict  : {auth_verdict} (Option A: Reference-Based)",
            f"  Acceptance Threshold  : {threshold:.1f}",
            f"  Attribution Status    : {status}",
            "",
        ]

        # Claimed camera hypothesis test if available
        claimed_test = summary.get("claimed_test")
        if claimed_test and claimed_test.get("found_in_set"):
            lines.extend([
                "  ── Claimed Source Verification (Hypothesis H0) ─────────────────────────",
                f"  Claimed Camera        : {claimed_test.get('claimed_camera')}",
                f"  Hypothesis Outcome    : {claimed_test.get('hypothesis_verdict')}",
                f"  Claimed Avg PCE       : {claimed_test.get('pce_avg', 0.0):.2f}",
                f"  Claimed Frame Match % : {claimed_test.get('match_ratio', 0.0):.1%}",
                f"  Is Top Ranked Match   : {'Yes' if claimed_test.get('is_top_match') else 'No'}",
                f"  Evaluation Details    : {claimed_test.get('summary')}",
                "",
            ])

        # Candidate relative ranking table
        lines.extend([
            "  ── Candidate Camera Relative Ranking ────────────────────────────────────",
            f"  {'Rank':<5} {'Camera Reference':<28} {'Avg PCE':<10} {'Median':<10} {'Max PCE':<10} {'Frames>Th':<10} {'Match%':<8} {'Gap to #1':<10} {'Confidence':<14}",
            "  " + "-" * 105,
        ])

        ranked_results = summary.get("ranked_results", [])
        for rank, (cam, data) in enumerate(ranked_results, start=1):
            avg_p = data.get("pce_avg", 0.0)
            med_p = data.get("pce_median", 0.0)
            max_p = data.get("pce_max", 0.0)
            fr_ab = data.get("frames_above_threshold", 0)
            fr_tot = data.get("frames_analyzed", 0)
            ratio = data.get("match_ratio", 0.0)
            gap = data.get("gap_to_best", 0.0)
            conf = data.get("confidence", "N/A")
            gap_str = f"{gap:.1f}%" if rank > 1 else "-"
            fr_str = f"{fr_ab}/{fr_tot}"

            lines.append(
                f"  {rank:<5} {cam:<28} {avg_p:<10.2f} {med_p:<10.2f} {max_p:<10.2f} {fr_str:<10} {ratio:<8.1%} {gap_str:<10} {conf:<14}"
            )

        lines.extend([
            "  " + "-" * 105,
            "",
            "  ── Separation Margin & Uncertainty Evaluation ───────────────────────────",
            f"  Top Candidate Match   : {summary.get('best_match', 'N/A')} (Avg PCE = {summary.get('best_score', 0.0):.2f})",
            f"  Runner-up Candidate   : {summary.get('second_match', 'None')} (Avg PCE = {summary.get('second_score', 0.0):.2f})",
            f"  Separation Gap        : {score_gap:.2f}%",
            f"  Separation Evidence   : {gap_strength}",
            "",
            "  ── Final Forensic Conclusion ────────────────────────────────────────────",
            f"  {verdict}",
            "",
            "=" * 80,
            f"  Ranking Visualization : {stem}.png",
            "=" * 80,
        ])

        txt_path = self.run_dir / f"{stem}.txt"
        txt_path.write_text("\n".join(lines), encoding="utf-8")
        logger.info("💾 Multi-candidate ranking report saved: %s", txt_path)

    def _save_ranking_plot(self, summary: dict, stem: str) -> None:
        """Horizontal bar chart showing relative candidate ranking with threshold and gap annotations."""
        ranked_results = summary.get("ranked_results", [])
        if not ranked_results:
            return

        threshold = summary.get("pce_threshold", 45.0)
        video_name = summary.get("video_name", "")
        score_gap = summary.get("score_gap", 0.0)

        cameras = [r[0] for r in reversed(ranked_results)]
        scores  = [r[1]["pce_avg"] for r in reversed(ranked_results)]
        ratios  = [r[1].get("match_ratio", 0.0) for r in reversed(ranked_results)]
        confs   = [r[1].get("confidence", "") for r in reversed(ranked_results)]

        bar_colors = []
        for s in scores:
            if s >= threshold:
                bar_colors.append(COLORS["success"])
            elif s >= 30.0:
                bar_colors.append(COLORS["warning"])
            else:
                bar_colors.append(COLORS["danger"])

        fig_h = max(4.5, len(cameras) * 0.55 + 2.0)
        fig, ax = plt.subplots(figsize=(10.5, fig_h))

        bars = ax.barh(range(len(cameras)), scores, color=bar_colors, height=0.6, alpha=0.85, edgecolor="#333333", linewidth=0.8)
        ax.set_yticks(range(len(cameras)))
        ax.set_yticklabels(cameras, fontsize=10)
        ax.axvline(x=threshold, color=COLORS["dark"], linestyle="--", linewidth=1.8, label=f"Threshold = {threshold:.1f}")

        # Label values on bars
        max_val = max(max(scores) if scores else 1.0, threshold * 1.25)
        ax.set_xlim(0, max_val * 1.15)

        for i, (bar, s, r, conf) in enumerate(zip(bars, scores, ratios, confs)):
            w = bar.get_width()
            ax.text(
                w + (max_val * 0.015), bar.get_y() + bar.get_height() / 2,
                f"PCE: {s:.2f} ({r:.0%} pass, {conf})",
                va="center", fontsize=9, fontweight="bold",
            )

        ax.set_xlabel("Average PCE Score", fontsize=11)
        ax.set_title(
            f"Candidate Camera Attribution Ranking\nVideo: {video_name} (Top Gap = {score_gap:.1f}%)",
            fontsize=12, fontweight="bold",
        )
        ax.legend(loc="lower right")

        plt.tight_layout()
        path = self.run_dir / f"{stem}.png"
        fig.savefig(str(path), bbox_inches="tight")
        plt.close(fig)
        logger.info("💾 Ranking chart saved: %s", path)

    # ─── Academic & Biometric Validation Artifacts (ROC, FAR, FRR, EER) ───────

    def plot_roc_curve(
        self,
        fpr: np.ndarray,
        tpr: np.ndarray,
        auc_score: float,
        eer: Optional[float] = None,
        eer_th: Optional[float] = None,
        save_name: str = "roc_curve.png",
    ) -> Path:
        """
        Plots standard Receiver Operating Characteristic (ROC) curve.
        """
        fig, ax = plt.subplots(figsize=(7.5, 6.5))

        ax.plot(fpr, tpr, color=COLORS["primary"], linewidth=2.5, label=f"PRNU System (AUC = {auc_score:.4f})")
        ax.plot([0, 1], [0, 1], color=COLORS["neutral"], linestyle="--", linewidth=1.2, label="Random Guess (AUC = 0.50)")

        if eer is not None:
            ax.scatter([eer], [1 - eer], color=COLORS["danger"], s=70, zorder=5,
                       label=f"EER Operating Point (EER = {eer:.2%}" + (f", Th = {eer_th:.1f})" if eer_th else ")"))

        ax.set_xlim([-0.02, 1.02])
        ax.set_ylim([-0.02, 1.02])
        ax.set_xlabel("False Acceptance Rate (FAR / FPR)")
        ax.set_ylabel("True Positive Rate (TPR / 1 - FRR)")
        ax.set_title("Receiver Operating Characteristic (ROC) Curve\nForensic PRNU Camera Verification")
        ax.legend(loc="lower right", framealpha=0.9)

        plt.tight_layout()
        path = self.run_dir / save_name
        fig.savefig(str(path), bbox_inches="tight")
        plt.close(fig)
        logger.info("💾 ROC curve saved: %s", path)
        return path

    def plot_far_frr_curve(
        self,
        thresholds: np.ndarray,
        far_list: np.ndarray,
        frr_list: np.ndarray,
        eer: Optional[float] = None,
        eer_th: Optional[float] = None,
        optimal_th: Optional[float] = None,
        save_name: str = "far_frr_curve.png",
    ) -> Path:
        """
        Plots False Acceptance Rate (FAR) and False Rejection Rate (FRR) vs Threshold.
        Highlights Equal Error Rate (EER) intersection.
        """
        fig, ax = plt.subplots(figsize=(8.5, 5.5))

        ax.plot(thresholds, far_list * 100, color=COLORS["danger"], linewidth=2.0, label="FAR (False Acceptance Rate)")
        ax.plot(thresholds, frr_list * 100, color=COLORS["primary"], linewidth=2.0, label="FRR (False Rejection Rate)")

        if eer is not None and eer_th is not None:
            ax.scatter([eer_th], [eer * 100], color=COLORS["purple"], s=80, zorder=5)
            ax.axvline(x=eer_th, color=COLORS["purple"], linestyle=":", linewidth=1.5,
                       label=f"EER Intersection = {eer:.2%} (Threshold = {eer_th:.1f})")

        if optimal_th is not None:
            ax.axvline(x=optimal_th, color=COLORS["warning"], linestyle="--", linewidth=1.5,
                       label=f"Default/Recommended Thresh = {optimal_th:.1f}")

        ax.set_xlabel("PCE Decision Threshold")
        ax.set_ylabel("Error Rate (%)")
        ax.set_title("Biometric Error Trade-off Curves: FAR & FRR vs PCE Threshold")
        ax.legend(loc="upper center", framealpha=0.9)

        plt.tight_layout()
        path = self.run_dir / save_name
        fig.savefig(str(path), bbox_inches="tight")
        plt.close(fig)
        logger.info("💾 FAR/FRR curve saved: %s", path)
        return path

    def plot_pce_distribution(
        self,
        genuine_pces: List[float],
        impostor_pces: List[float],
        threshold: float = 60.0,
        save_name: str = "pce_distribution.png",
    ) -> Path:
        """
        Plots dual histogram of Genuine (Same Camera) vs Impostor (Different Camera) PCE distributions.
        """
        fig, ax = plt.subplots(figsize=(9.5, 5.5))

        bins = np.linspace(
            0,
            max(max(genuine_pces) if genuine_pces else 100, max(impostor_pces) if impostor_pces else 100, threshold * 2),
            50,
        )

        ax.hist(impostor_pces, bins=bins, alpha=0.6, color=COLORS["danger"],
                label=f"Impostor / Cross-Camera (N={len(impostor_pces)})", edgecolor="black", linewidth=0.5)
        ax.hist(genuine_pces, bins=bins, alpha=0.6, color=COLORS["success"],
                label=f"Genuine / Same Camera (N={len(genuine_pces)})", edgecolor="black", linewidth=0.5)

        ax.axvline(x=threshold, color=COLORS["dark"], linestyle="--", linewidth=2.0,
                   label=f"Threshold = {threshold:.1f}")

        ax.set_xlabel("PCE Score")
        ax.set_ylabel("Frequency Count")
        ax.set_title("PRNU Sensor Noise PCE Distribution\nGenuine Matches vs Impostor Comparisons")
        ax.legend(loc="upper right", framealpha=0.9)

        plt.tight_layout()
        path = self.run_dir / save_name
        fig.savefig(str(path), bbox_inches="tight")
        plt.close(fig)
        logger.info("💾 PCE distribution histogram saved: %s", path)
        return path

    def save_validation_report(
        self,
        stats_dict: dict,
        save_name: str = "validation_report.txt",
    ) -> Path:
        """
        Generates full academic validation text report.
        """
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        lines = [
            "=" * 75,
            "  PRNU BIOMETRIC SENSOR VERIFICATION — VALIDATION REPORT",
            f"  Generated : {now}",
            "=" * 75,
            "",
            "  ── Dataset & Experiment Statistics ─────────────────────────────────────",
            f"  Total Comparisons Evaluated : {stats_dict.get('total_comparisons', 0)}",
            f"  Genuine Comparisons (Same)  : {stats_dict.get('genuine_count', 0)}",
            f"  Impostor Comparisons (Diff) : {stats_dict.get('impostor_count', 0)}",
            "",
            "  ── Empirical PCE Distribution Summary ──────────────────────────────────",
            f"  Genuine  — Mean: {stats_dict.get('genuine_mean', 0.0):.2f} | Median: {stats_dict.get('genuine_median', 0.0):.2f} | Std: {stats_dict.get('genuine_std', 0.0):.2f} | Min: {stats_dict.get('genuine_min', 0.0):.2f} | Max: {stats_dict.get('genuine_max', 0.0):.2f}",
            f"  Impostor — Mean: {stats_dict.get('impostor_mean', 0.0):.2f} | Median: {stats_dict.get('impostor_median', 0.0):.2f} | Std: {stats_dict.get('impostor_std', 0.0):.2f} | Min: {stats_dict.get('impostor_min', 0.0):.2f} | Max: {stats_dict.get('impostor_max', 0.0):.2f}",
            "",
            "  ── Core Academic Biometric Metrics ─────────────────────────────────────",
            f"  ROC Area Under Curve (AUC)  : {stats_dict.get('auc', 0.0):.4f}",
            f"  Equal Error Rate (EER)      : {stats_dict.get('eer', 0.0):.2%}",
            f"  Optimal EER Threshold       : {stats_dict.get('eer_threshold', 0.0):.2f}",
            f"  Zero-FAR Threshold (FAR=0%) : {stats_dict.get('zero_far_threshold', 0.0):.2f}",
            f"  Recommended System Thresh   : {stats_dict.get('recommended_threshold', 60.0):.1f}",
            "",
            "  ── Error Trade-off Table Across Standard Thresholds ────────────────────",
            f"  {'Threshold':<12} {'FAR (False Match)':<20} {'FRR (Missed)':<18} {'TPR (Accuracy)':<16}",
            "  " + "-" * 70,
        ]

        sweep_table = stats_dict.get("sweep_table", [])
        for row in sweep_table:
            th = row.get("threshold", 0.0)
            far = row.get("far", 0.0)
            frr = row.get("frr", 0.0)
            tpr = row.get("tpr", 0.0)
            lines.append(f"  {th:<12.1f} {far:<20.2%} {frr:<18.2%} {tpr:<16.2%}")

        lines.extend([
            "  " + "-" * 70,
            "",
            "=" * 75,
            "  Artifacts Generated : roc_curve.png, far_frr_curve.png, pce_distribution.png",
            "=" * 75,
        ])

        path = self.run_dir / save_name
        path.write_text("\n".join(lines), encoding="utf-8")
        logger.info("💾 Validation report saved: %s", path)
        return path

    # ─── Console Summary Printing ────────────────────────────────────────────

    def print_summary(self, result: dict) -> None:
        """Prints formatted console summary for a single comparison."""
        sep = "═" * 60
        print(f"\n{sep}")
        print("  📋 PRNU Forensic Comparison Summary")
        print(sep)
        print(f"  Video             : {result.get('video_name', 'N/A')}")
        print(f"  Reference Camera  : {result.get('camera_label', 'N/A')}")
        print(f"  Frames Analyzed   : {result.get('frames_analyzed', 0)}")
        print(f"  Frames > Thresh   : {result.get('frames_above_threshold', 0)} ({result.get('match_ratio', 0.0):.1%})")
        print(f"  Average PCE       : {result.get('pce_avg', 0.0):.2f}")
        print(f"  Median PCE        : {result.get('pce_median', 0.0):.2f}")
        print(f"  Maximum PCE       : {result.get('pce_max', 0.0):.2f}")
        print(f"  PCE Std Dev       : {result.get('pce_std', 0.0):.2f}")
        print(f"  Threshold         : {result.get('pce_threshold', 0.0):.1f}")
        print(f"  Confidence Tier   : {result.get('confidence', 'N/A')}")
        print(f"  Authenticity Score: {result.get('authenticity_score', 0.0):.2f}%")
        print(f"  Option A Verdict  : {result.get('authenticity_verdict', 'NOT REAL')}")
        print(f"\n  Verdict: {result.get('verdict', 'Undetermined')}")
        print(f"{sep}\n")

    def print_forensic_summary(self, summary: dict) -> None:
        """Prints formatted console summary of multi-candidate relative ranking and forensic conclusion."""
        sep = "═" * 78
        vname = summary.get("video_name", "N/A")
        threshold = summary.get("pce_threshold", 45.0)
        best_match = summary.get("best_match", "None")
        best_score = summary.get("best_score", 0.0)
        score_gap = summary.get("score_gap", 0.0)
        gap_strength = summary.get("gap_strength", "N/A")
        status = summary.get("attribution_status", "N/A")
        verdict = summary.get("attribution_verdict", "")

        print(f"\n{sep}")
        print(f"  🔍 PRNU Multi-Candidate Forensic Analysis: {vname}")
        print(sep)

        claimed_test = summary.get("claimed_test")
        if claimed_test and claimed_test.get("found_in_set"):
            print("  ── Claimed Source Verification (Hypothesis H0) ─────────────────────────")
            print(f"  Claimed Camera        : {claimed_test.get('claimed_camera')}")
            print(f"  Hypothesis Result     : {claimed_test.get('hypothesis_verdict')}")
            print(f"  Claimed Camera PCE    : {claimed_test.get('pce_avg', 0.0):.2f} (Frames Pass: {claimed_test.get('match_ratio', 0.0):.1%})")
            print(f"  Hypothesis Details    : {claimed_test.get('summary')}")
            print()

        print("  ── Candidate Relative Ranking Table ────────────────────────────────────")
        print(f"  {'Rank':<5} {'Camera Reference':<25} {'Avg PCE':<10} {'Median':<10} {'Frames>Th':<10} {'Match%':<8} {'Gap':<9} {'Confidence':<14}")
        print("  " + "-" * 75)

        ranked = summary.get("ranked_results", [])
        for rank, (cam, data) in enumerate(ranked, start=1):
            avg_p = data.get("pce_avg", 0.0)
            med_p = data.get("pce_median", 0.0)
            fr_ab = data.get("frames_above_threshold", 0)
            fr_tot = data.get("frames_analyzed", 0)
            ratio = data.get("match_ratio", 0.0)
            gap = data.get("gap_to_best", 0.0)
            conf = data.get("confidence", "N/A")
            gap_str = f"{gap:.1f}%" if rank > 1 else "-"
            fr_str = f"{fr_ab}/{fr_tot}"
            print(f"  {rank:<5} {cam:<25} {avg_p:<10.2f} {med_p:<10.2f} {fr_str:<10} {ratio:<8.1%} {gap_str:<9} {conf:<14}")

        print("  " + "-" * 75)
        print(f"  Top Candidate Separation Margin: Gap = {score_gap:.1f}% ({gap_strength})")
        print(f"  Decision Threshold: {threshold:.1f}")
        print(f"  Authenticity Score (0-100%): {summary.get('authenticity_score', 0.0):.2f}%")
        print(f"  Option A Verdict           : {summary.get('authenticity_verdict', 'NOT REAL')}")
        print(f"\n  ⚖️ Attribution Status : {status}")
        print(f"  📢 Forensic Conclusion: {verdict}")
        print(f"{sep}\n")

    # ─── Heatmap ─────────────────────────────────────────────────────────────

    def plot_comparison_heatmap(
        self,
        pce_matrix: np.ndarray,
        camera_labels: list,
        video_labels: list,
    ) -> None:
        """Plots matrix heatmap comparing multiple cameras and videos."""
        if not isinstance(pce_matrix, np.ndarray) or pce_matrix.ndim != 2:
            raise EvaluatorError("pce_matrix must be a two-dimensional array.")

        fig, ax = plt.subplots(
            figsize=(max(8, len(video_labels) * 1.2), max(4, len(camera_labels) * 0.8))
        )

        im = ax.imshow(pce_matrix, cmap="RdYlGn", aspect="auto")
        plt.colorbar(im, ax=ax, label="PCE Score")

        ax.set_xticks(range(len(video_labels)))
        ax.set_yticks(range(len(camera_labels)))
        ax.set_xticklabels(video_labels, rotation=45, ha="right", fontsize=9)
        ax.set_yticklabels(camera_labels, fontsize=9)
        ax.set_title("PRNU Match Heatmap (PCE)\nGreen = Strong Match | Red = No Match")
        ax.set_xlabel("Test Videos")
        ax.set_ylabel("Reference Cameras")

        for i in range(len(camera_labels)):
            for j in range(len(video_labels)):
                ax.text(j, i, f"{pce_matrix[i, j]:.1f}",
                        ha="center", va="center", color="black", fontsize=8, fontweight="bold")

        plt.tight_layout()
        path = self.run_dir / "comparison_heatmap.png"
        fig.savefig(str(path), bbox_inches="tight")
        plt.close(fig)
        logger.info("💾 Heatmap saved: %s", path)

    # ─── Helper ──────────────────────────────────────────────────────────────

    @staticmethod
    def _validate_scores(scores: list, name: str) -> None:
        if not isinstance(scores, (list, np.ndarray)):
            raise EvaluatorError(f"'{name}' must be a list or NumPy array.")
        if len(scores) == 0:
            raise EvaluatorError(f"'{name}' is empty.")
        if not all(isinstance(s, (int, float, np.floating)) for s in scores):
            raise EvaluatorError(f"'{name}' must contain numbers only.")

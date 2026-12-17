"""Matplotlib visualization, CSV export, and structured report generation.

Produces multi-panel engineering plots of trunk inclination over time,
threshold violation charts, lateral displacement timelines, CSV measurement
exports, and Markdown structural monitoring reports saved in results/.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from change_detector import ChangeReport, ChangeThresholds
from movement_analyzer import MovementSummary
from tree_selector import TreeROI
from video_processor import RESULTS_DIR, VideoMetadata, ensure_directories


def generate_analysis_charts(
    df: pd.DataFrame,
    summary: MovementSummary,
    change_report: ChangeReport,
    thresholds: ChangeThresholds,
    session_uid: str,
    output_dir: Optional[Path] = None,
) -> Tuple[plt.Figure, Path]:
    """Create a 4-panel Matplotlib figure summarizing inclination and structural change.

    Panels:
        1. Trunk inclination angle & smoothed trend vs. time
        2. Inclination change (Delta) with Warning/Critical threshold bands
        3. Lateral trunk top shift (px) vs. time
        4. Angular velocity (deg/s) & detection confidence
    """
    ensure_directories()
    target_dir = Path(output_dir) if output_dir else RESULTS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), dpi=130, constrained_layout=True)
    fig.patch.set_facecolor("#FFFFFF")

    valid_df = df[df["angle_deg"].notna()] if "angle_deg" in df.columns else df
    rel_df = valid_df[valid_df["delta_angle_deg"].notna()] if "delta_angle_deg" in valid_df.columns else valid_df
    t = valid_df["timestamp_sec"].to_numpy()
    angles = valid_df["angle_deg"].to_numpy()
    t_rel = rel_df["timestamp_sec"].to_numpy()
    smoothed = rel_df["smoothed_angle_deg"].to_numpy()
    delta = rel_df["delta_angle_deg"].to_numpy()
    lateral = valid_df["lateral_offset_px"].to_numpy()
    velocity = valid_df["angular_velocity_deg_s"].fillna(0.0).to_numpy()
    conf = df["confidence"].to_numpy()
    t_all = df["timestamp_sec"].to_numpy()

    # Panel 1: Trunk Inclination Angle Over Time
    ax1 = axes[0, 0]
    ax1.plot(t, angles, color="#1F77B4", alpha=0.55, linewidth=1.4, marker="o", markersize=3.5, label="Measured Angle")
    ax1.plot(t_rel, smoothed, color="#0B3C5D", linewidth=2.3, label="Smoothed Trend")
    ax1.axhline(change_report.baseline_angle_deg, color="#2CA02C", linestyle="--", linewidth=1.3, label=f"Baseline ({change_report.baseline_angle_deg:+.2f}°)")
    if len(t) >= 2:
        # Linear regression line
        slope = summary.lean_rate_deg_per_sec
        intercept = float(np.mean(angles) - slope * np.mean(t))
        ax1.plot(t, slope * t + intercept, color="#D62728", linestyle=":", linewidth=1.6, label=f"Linear Slope ({slope:+.3f}°/s)")
    ax1.set_title("Trunk Inclination Angle Over Time", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Inclination Angle (deg)")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="best", fontsize=8)

    # Panel 2: Relative Angular Change (Delta) & Threshold Bands
    ax2 = axes[0, 1]
    max_y = max(
        thresholds.inspection_recommended_deg * 1.25,
        float(np.nanmax(np.abs(delta))) * 1.15 if len(delta) else 4.0,
    )
    ax2.axhspan(-thresholds.change_detected_deg, thresholds.change_detected_deg, color="#E8F8F0", alpha=0.65, label="Stable Zone")
    ax2.axhspan(thresholds.change_detected_deg, thresholds.inspection_recommended_deg, color="#FFF4E0", alpha=0.75)
    ax2.axhspan(-thresholds.inspection_recommended_deg, -thresholds.change_detected_deg, color="#FFF4E0", alpha=0.75, label="Change Detected Zone")
    ax2.axhline(thresholds.change_detected_deg, color="#F39C12", linestyle="--", linewidth=1.1)
    ax2.axhline(-thresholds.change_detected_deg, color="#F39C12", linestyle="--", linewidth=1.1)
    ax2.axhline(thresholds.inspection_recommended_deg, color="#E74C3C", linestyle="--", linewidth=1.2, label=f"Inspection Threshold (±{thresholds.inspection_recommended_deg:.1f}°)")
    ax2.axhline(-thresholds.inspection_recommended_deg, color="#E74C3C", linestyle="--", linewidth=1.2)
    ax2.axhline(0.0, color="#555555", linewidth=0.9)

    ax2.plot(t_rel, delta, color="#8E44AD", linewidth=2.0, marker="o", markersize=3.5, label="Delta Angle (Δθ)")
    ax2.set_ylim(-max_y, max_y)
    ax2.set_title(f"Relative Change from Baseline [{change_report.overall_status}]", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Angular Change Δθ (deg)")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="best", fontsize=8)

    # Panel 3: Lateral Top Displacement (px)
    ax3 = axes[1, 0]
    ax3.fill_between(t, lateral, lateral[0] if len(lateral) else 0.0, color="#16A085", alpha=0.18)
    ax3.plot(t, lateral, color="#117A65", linewidth=2.0, marker="s", markersize=3.0, label="Top Horizontal Offset")
    if len(lateral):
        ax3.axhline(lateral[0], color="#7F8C8D", linestyle="--", linewidth=1.1, label="Initial Offset")
    ax3.set_title("Trunk Top Lateral Offset (Pixels)", fontsize=11, fontweight="bold")
    ax3.set_xlabel("Time (s)")
    ax3.set_ylabel("Lateral Offset (px)")
    ax3.grid(True, linestyle="--", alpha=0.35)
    ax3.legend(loc="best", fontsize=8)

    # Panel 4: Angular Velocity & Detection Confidence
    ax4 = axes[1, 1]
    line_vel = ax4.plot(t, velocity, color="#D35400", linewidth=1.8, label="Angular Velocity (deg/s)")
    ax4.axhline(0.0, color="#7F8C8D", linewidth=0.8)
    ax4.set_title("Angular Velocity & Detection Confidence", fontsize=11, fontweight="bold")
    ax4.set_xlabel("Time (s)")
    ax4.set_ylabel("Angular Velocity (deg/s)", color="#D35400")
    ax4.tick_params(axis="y", labelcolor="#D35400")
    ax4.grid(True, linestyle="--", alpha=0.35)

    ax4_r = ax4.twinx()
    line_conf = ax4_r.plot(t_all, conf, color="#2E86C1", linestyle="-.", linewidth=1.6, label="Confidence (0-1)")
    ax4_r.set_ylabel("Confidence", color="#2E86C1")
    ax4_r.set_ylim(0.0, 1.08)
    ax4_r.tick_params(axis="y", labelcolor="#2E86C1")

    lines = line_vel + line_conf
    labels = [l.get_label() for l in lines]
    ax4.legend(lines, labels, loc="best", fontsize=8)

    chart_path = target_dir / f"{session_uid}_analysis.png"
    fig.savefig(str(chart_path), dpi=130)
    return fig, chart_path


def export_measurements_csv(
    df: pd.DataFrame,
    session_uid: str,
    output_dir: Optional[Path] = None,
) -> Path:
    """Save the frame-by-frame measurements DataFrame to a CSV file in results/."""
    ensure_directories()
    target_dir = Path(output_dir) if output_dir else RESULTS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    csv_path = target_dir / f"{session_uid}_measurements.csv"
    df.to_csv(str(csv_path), index=False)
    return csv_path


def generate_text_report(
    session_uid: str,
    tree_label: str,
    metadata: VideoMetadata,
    roi: TreeROI,
    summary: MovementSummary,
    change_report: ChangeReport,
    thresholds: ChangeThresholds,
    output_dir: Optional[Path] = None,
) -> Tuple[str, Path]:
    """Generate a structured Markdown monitoring report and write it to results/."""
    ensure_directories()
    target_dir = Path(output_dir) if output_dir else RESULTS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    events_lines = (
        "\n".join(
            f"- **[{ev.severity}]** `t={ev.timestamp_sec:.2f}s` (Frame #{ev.frame_index}) — "
            f"{ev.event_type}: {ev.description}"
            for ev in change_report.events
        )
        if change_report.events
        else "- No persistent change or inspection threshold events were triggered."
    )

    report_md = f"""# Single Tree Structural Change Monitoring Report

**Session ID:** `{session_uid}`  
**Tree Identifier:** {tree_label}  
**Generated At:** {generated_at}  
**Monitoring Category:** **{change_report.overall_status}**  
**Inclination Trend:** {change_report.inclination_trend} ({change_report.movement_pattern})

---

## 1. Video & ROI Configuration
| Parameter | Value |
|---|---|
| Video Filename | `{metadata.filename}` |
| Resolution | {metadata.resolution} |
| Frame Rate | {metadata.fps} FPS |
| Video Duration | {metadata.duration_sec:.2f} s ({metadata.total_frames} total frames) |
| Frames Analyzed | {summary.valid_frames_count}/{summary.total_frames_analyzed} valid (spanning {summary.duration_analyzed_sec:.2f} s) |
| Tree ROI (x, y, w, h) | `({roi.x}, {roi.y}, {roi.w}, {roi.h})` ({roi.selection_mode}) |

---

## 2. Trunk Inclination Measurements
| Metric | Value |
|---|---|
| Baseline Angle (t={change_report.baseline_timestamp_sec:.2f}s) | {change_report.baseline_angle_deg:+.3f} deg |
| Current Angle | {change_report.current_angle_deg:+.3f} deg |
| Maximum Measured Angle | {change_report.max_measured_angle_deg:+.3f} deg |
| Difference from Baseline | {change_report.difference_from_baseline_deg:+.3f} deg (Max Smoothed: {change_report.max_difference_from_baseline_deg:.3f} deg) |
| Duration of Observed Change | {change_report.duration_of_observed_change_sec:.2f} s |
| Min / Max Observed Angle | {summary.min_angle_deg:+.3f} deg / {summary.max_angle_deg:+.3f} deg |
| Mean ± Std Dev | {summary.mean_angle_deg:+.3f} ± {summary.std_angle_deg:.3f} deg |
| Linear Lean Rate | {summary.lean_rate_deg_per_sec:+.4f} deg/s (R² = {summary.trend_r_squared:.3f}) |
| Mean Detection Confidence | {summary.mean_confidence:.3f} |

---

## 3. User-Configurable Thresholds & Events
- **Change Detected Threshold:** ±{thresholds.change_detected_deg:.2f} deg
- **Inspection Recommended Threshold:** ±{thresholds.inspection_recommended_deg:.2f} deg
- **Stability Tolerance:** ±{thresholds.stability_tolerance_deg:.2f} deg
- **Minimum Persistent Frames:** {thresholds.min_persistence_frames} consecutive frames
- **Smoothing Window:** {thresholds.smoothing_window} frames

{events_lines}

---

## 4. Assessment & Recommendation
{change_report.recommendation}
"""

    report_path = target_dir / f"{session_uid}_report.md"
    report_path.write_text(report_md, encoding="utf-8")
    return report_md, report_path

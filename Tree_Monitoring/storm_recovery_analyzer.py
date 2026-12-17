"""Storm bending and post-gust recovery analysis module.

Analyses trunk inclination time-series measurements obtained from OpenCV frame
processing during wind/storm events to:
1. Identify the initial trunk position.
2. Calculate maximum observed bending relative to the initial position.
3. Track trunk angle changes over time.
4. Evaluate whether the trunk returns toward its initial position post-peak.
5. Calculate residual inclination after the bending event.
6. Distinguish temporary storm bending from persistent visible displacement.
7. Generate a time-series Matplotlib graph marking Maximum Bending and Final
   Observed Position.

Important domain principle:
    Maximum transient bending during a wind gust is NOT classified as evidence
    of danger on its own. Temporary elastic bending followed by recovery is
    normal biomechanical behavior; analysis focuses on recovery vs. persistent
    residual displacement.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple, Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from inclination_detector import InclinationMeasurement


LIMITATIONS_EXPLANATION = (
    "Measurement Limitations: "
    "(1) Camera movement or tripod vibration introduces apparent trunk-angle shifts "
    "that cannot be separated from true tree motion without static background stabilization; "
    "(2) Foliage, rain, blowing debris, or foreground objects obscuring the trunk can "
    "degrade silhouette/edge extraction and reduce confidence; "
    "(3) Frames where the trunk boundaries cannot be reliably detected are excluded rather "
    "than interpolated, which may shorten the observable peak or recovery window."
)


@dataclass
class StormRecoveryConfig:
    """User-configurable parameters for storm bending and recovery analysis."""

    significant_bending_deg: float = 1.5
    recovery_tolerance_deg: float = 1.0
    min_recovery_fraction: float = 0.65
    partial_recovery_fraction: float = 0.30
    min_confidence: float = 0.35


@dataclass
class StormRecoveryReport:
    """Summary of storm-induced bending, recovery behavior, and residual lean."""

    initial_angle_deg: float
    initial_timestamp_sec: float
    initial_frame_index: int
    max_bending_deg: float
    max_bending_signed_deg: float
    max_bending_angle_deg: float
    max_bending_timestamp_sec: float
    max_bending_frame_index: int
    final_angle_deg: float
    final_timestamp_sec: float
    final_frame_index: int
    residual_inclination_deg: float
    abs_residual_inclination_deg: float
    recovery_amount_deg: float
    recovery_percentage: float
    returned_towards_initial: bool
    displacement_classification: str
    valid_frames_count: int
    ignored_frames_count: int
    time_to_peak_sec: float
    recovery_window_sec: float
    interpretation: str
    limitations_note: str


class StormRecoveryAnalyzer:
    """Evaluates storm bending amplitude, post-event recovery, and residual tilt."""

    @staticmethod
    def _to_dataframe(
        measurements: Union[List[InclinationMeasurement], pd.DataFrame],
    ) -> pd.DataFrame:
        """Normalize InclinationMeasurement list or DataFrame into a sorted DataFrame."""
        if isinstance(measurements, pd.DataFrame):
            df = measurements.copy()
            if "is_valid" not in df.columns:
                df["is_valid"] = df["angle_deg"].notna()
            if "confidence" not in df.columns:
                df["confidence"] = 1.0
            return df.sort_values("frame_index").reset_index(drop=True)

        if not measurements:
            raise ValueError("Cannot analyze storm bending: measurements list is empty.")

        ordered = sorted(measurements, key=lambda m: m.frame_index)
        records = [
            {
                "frame_index": int(m.frame_index),
                "timestamp_sec": float(m.timestamp_sec),
                "angle_deg": float(m.angle_deg) if (m.is_valid and m.angle_deg is not None) else np.nan,
                "confidence": float(m.confidence),
                "is_valid": bool(m.is_valid and m.angle_deg is not None),
                "method_used": m.method_used,
            }
            for m in ordered
        ]
        return pd.DataFrame(records)

    def analyze(
        self,
        measurements: Union[List[InclinationMeasurement], pd.DataFrame],
        config: Optional[StormRecoveryConfig] = None,
    ) -> Tuple[pd.DataFrame, StormRecoveryReport]:
        """Measure initial trunk position, peak storm bending, and recovery.

        Args:
            measurements: List of InclinationMeasurement or DataFrame with
                frame_index, timestamp_sec, angle_deg, confidence, is_valid.
            config: Optional StormRecoveryConfig thresholds.

        Returns:
            Tuple of (time_series_df, StormRecoveryReport).
        """
        cfg = config or StormRecoveryConfig()
        df = self._to_dataframe(measurements)

        valid_mask = df["is_valid"].astype(bool) & df["angle_deg"].notna()
        reliable_mask = valid_mask & (df["confidence"] >= cfg.min_confidence)
        if not bool(reliable_mask.any()):
            reliable_mask = valid_mask

        rel_indices = df.index[reliable_mask].tolist()
        if not rel_indices:
            raise ValueError(
                "No reliable trunk inclination measurements available for storm recovery analysis."
            )

        ignored_count = int((~reliable_mask).sum())
        rel_df = df.loc[rel_indices].copy()

        # 1. Identify initial trunk position (first reliable measurement)
        initial_row = rel_df.iloc[0]
        initial_angle = float(initial_row["angle_deg"])
        initial_ts = float(initial_row["timestamp_sec"])
        initial_frame = int(initial_row["frame_index"])

        # 2. Track change in trunk angle over time relative to initial position
        df["bending_from_initial_deg"] = np.nan
        df["abs_bending_deg"] = np.nan
        df.loc[rel_indices, "bending_from_initial_deg"] = (
            df.loc[rel_indices, "angle_deg"] - initial_angle
        ).round(3)
        df.loc[rel_indices, "abs_bending_deg"] = (
            df.loc[rel_indices, "bending_from_initial_deg"].abs().round(3)
        )

        # 3. Identify maximum observed bending
        abs_bending_series = df.loc[rel_indices, "abs_bending_deg"]
        peak_df_idx = int(abs_bending_series.idxmax())
        peak_row = df.loc[peak_df_idx]

        max_bending_deg = float(peak_row["abs_bending_deg"])
        max_bending_signed = float(peak_row["bending_from_initial_deg"])
        max_bending_angle = float(peak_row["angle_deg"])
        peak_ts = float(peak_row["timestamp_sec"])
        peak_frame = int(peak_row["frame_index"])

        # 4. Identify final observed trunk position & residual inclination
        final_row = df.loc[rel_indices[-1]]
        final_angle = float(final_row["angle_deg"])
        final_ts = float(final_row["timestamp_sec"])
        final_frame = int(final_row["frame_index"])

        residual_deg = round(final_angle - initial_angle, 3)
        abs_residual_deg = round(abs(residual_deg), 3)

        # 5. Analyze post-peak return toward initial position
        time_to_peak = round(max(0.0, peak_ts - initial_ts), 3)
        recovery_window = round(max(0.0, final_ts - peak_ts), 3)

        if max_bending_deg > 1e-6:
            recovery_amount = max(0.0, max_bending_deg - abs_residual_deg)
            recovery_pct = float(np.clip((recovery_amount / max_bending_deg) * 100.0, 0.0, 100.0))
        else:
            recovery_amount = 0.0
            recovery_pct = 100.0

        recovery_frac = recovery_pct / 100.0

        # 6. Distinguish temporary bending from persistent visible displacement
        # Note: large max_bending_deg alone is NEVER classified as danger.
        if max_bending_deg < cfg.significant_bending_deg:
            classification = "No Significant Bending"
            returned_towards_initial = True
        elif (
            abs_residual_deg <= cfg.recovery_tolerance_deg
            or recovery_frac >= cfg.min_recovery_fraction
        ):
            classification = "Temporary Storm Bending (Recovered)"
            returned_towards_initial = True
        elif recovery_frac >= cfg.partial_recovery_fraction and recovery_window > 0.0:
            classification = "Partial Recovery with Residual Displacement"
            returned_towards_initial = True
        else:
            classification = "Persistent Visible Displacement"
            returned_towards_initial = False

        interpretation = self._build_interpretation(
            classification=classification,
            initial_angle=initial_angle,
            max_bending_deg=max_bending_deg,
            max_bending_signed=max_bending_signed,
            residual_deg=residual_deg,
            recovery_pct=recovery_pct,
            recovery_window=recovery_window,
        )

        report = StormRecoveryReport(
            initial_angle_deg=round(initial_angle, 3),
            initial_timestamp_sec=round(initial_ts, 3),
            initial_frame_index=initial_frame,
            max_bending_deg=round(max_bending_deg, 3),
            max_bending_signed_deg=round(max_bending_signed, 3),
            max_bending_angle_deg=round(max_bending_angle, 3),
            max_bending_timestamp_sec=round(peak_ts, 3),
            max_bending_frame_index=peak_frame,
            final_angle_deg=round(final_angle, 3),
            final_timestamp_sec=round(final_ts, 3),
            final_frame_index=final_frame,
            residual_inclination_deg=residual_deg,
            abs_residual_inclination_deg=abs_residual_deg,
            recovery_amount_deg=round(recovery_amount, 3),
            recovery_percentage=round(recovery_pct, 1),
            returned_towards_initial=returned_towards_initial,
            displacement_classification=classification,
            valid_frames_count=len(rel_indices),
            ignored_frames_count=ignored_count,
            time_to_peak_sec=time_to_peak,
            recovery_window_sec=recovery_window,
            interpretation=interpretation,
            limitations_note=LIMITATIONS_EXPLANATION,
        )
        return df, report

    @staticmethod
    def _build_interpretation(
        classification: str,
        initial_angle: float,
        max_bending_deg: float,
        max_bending_signed: float,
        residual_deg: float,
        recovery_pct: float,
        recovery_window: float,
    ) -> str:
        """Summarize recovery behavior without treating peak bending as danger."""
        if classification == "No Significant Bending":
            return (
                f"Trunk remained close to its initial position ({initial_angle:+.2f}°) "
                f"with maximum bending of {max_bending_deg:.2f}° and residual inclination of "
                f"{residual_deg:+.2f}°."
            )
        if classification == "Temporary Storm Bending (Recovered)":
            return (
                f"Tree experienced temporary wind bending up to {max_bending_deg:.2f}° "
                f"({max_bending_signed:+.2f}° from initial) and recovered {recovery_pct:.1f}% "
                f"toward its initial position (residual: {residual_deg:+.2f}°). "
                "Transient peak bending alone is not evidence of structural danger."
            )
        if classification == "Partial Recovery with Residual Displacement":
            return (
                f"After reaching {max_bending_deg:.2f}° peak bending, the trunk recovered "
                f"{recovery_pct:.1f}% over {recovery_window:.2f}s but retained a residual "
                f"inclination of {residual_deg:+.2f}° relative to initial ({initial_angle:+.2f}°). "
                "Peak bending alone does not indicate danger; monitor whether the residual offset settles."
            )
        return (
            f"Trunk shifted to {max_bending_deg:.2f}° from its initial position and did not "
            f"substantially return within the observed window (recovery: {recovery_pct:.1f}%, "
            f"residual inclination: {residual_deg:+.2f}°). Note that peak bending alone is not "
            "proof of danger, and persistent offset may warrant follow-up observation."
        )

    @staticmethod
    def plot_recovery_timeline(
        df: pd.DataFrame,
        report: StormRecoveryReport,
        config: Optional[StormRecoveryConfig] = None,
        output_path: Optional[Union[str, Path]] = None,
    ) -> Tuple[plt.Figure, Optional[Path]]:
        """Plot trunk inclination and bending displacement over time with peak & final markers."""
        cfg = config or StormRecoveryConfig()
        valid_df = df[df["angle_deg"].notna()].copy()

        fig, (ax1, ax2) = plt.subplots(
            2,
            1,
            figsize=(11.5, 7.2),
            dpi=130,
            sharex=True,
            constrained_layout=True,
        )
        fig.patch.set_facecolor("#FFFFFF")

        t = valid_df["timestamp_sec"].to_numpy(dtype=np.float64)
        angles = valid_df["angle_deg"].to_numpy(dtype=np.float64)
        bending = valid_df["bending_from_initial_deg"].to_numpy(dtype=np.float64)

        # Panel 1: Trunk Inclination Angle Over Time
        ax1.axhspan(
            report.initial_angle_deg - cfg.recovery_tolerance_deg,
            report.initial_angle_deg + cfg.recovery_tolerance_deg,
            color="#E8F8F0",
            alpha=0.7,
            label=f"Recovery Zone (±{cfg.recovery_tolerance_deg:.1f}° around initial)",
        )
        if report.recovery_window_sec > 0:
            ax1.axvspan(
                report.max_bending_timestamp_sec,
                report.final_timestamp_sec,
                color="#EBF5FB",
                alpha=0.65,
                label="Post-Peak Recovery Window",
            )

        ax1.axhline(
            report.initial_angle_deg,
            color="#27AE60",
            linestyle="--",
            linewidth=1.4,
            label=f"Initial Position ({report.initial_angle_deg:+.2f}°)",
        )
        ax1.plot(
            t,
            angles,
            color="#1F618D",
            linewidth=2.0,
            marker="o",
            markersize=4.0,
            label="Measured Trunk Angle",
        )

        # Mark Maximum Bending
        ax1.scatter(
            [report.max_bending_timestamp_sec],
            [report.max_bending_angle_deg],
            color="#E67E22",
            edgecolor="#1B2631",
            s=150,
            marker="*",
            zorder=5,
            label=f"Maximum Bending ({report.max_bending_angle_deg:+.2f}°, Δ={report.max_bending_signed_deg:+.2f}°)",
        )
        ax1.annotate(
            f"Max Bending\n{report.max_bending_angle_deg:+.2f}° (t={report.max_bending_timestamp_sec:.2f}s)",
            xy=(report.max_bending_timestamp_sec, report.max_bending_angle_deg),
            xytext=(8, 10),
            textcoords="offset points",
            fontsize=8.5,
            fontweight="bold",
            color="#A04000",
            bbox=dict(boxstyle="round,pad=0.25", fc="#FEF5E7", ec="#E67E22", alpha=0.9),
        )

        # Mark Final Observed Position
        ax1.scatter(
            [report.final_timestamp_sec],
            [report.final_angle_deg],
            color="#8E44AD",
            edgecolor="#1B2631",
            s=95,
            marker="D",
            zorder=5,
            label=f"Final Observed Position ({report.final_angle_deg:+.2f}°, Residual={report.residual_inclination_deg:+.2f}°)",
        )
        ax1.annotate(
            f"Final Position\n{report.final_angle_deg:+.2f}° (Res: {report.residual_inclination_deg:+.2f}°)",
            xy=(report.final_timestamp_sec, report.final_angle_deg),
            xytext=(-125, -26),
            textcoords="offset points",
            fontsize=8.5,
            fontweight="bold",
            color="#5B2C6F",
            bbox=dict(boxstyle="round,pad=0.25", fc="#F5EEF8", ec="#8E44AD", alpha=0.9),
        )

        ax1.set_title(
            f"Storm Bending & Recovery Analysis — {report.displacement_classification}",
            fontsize=12,
            fontweight="bold",
        )
        ax1.set_ylabel("Trunk Inclination Angle (deg)")
        ax1.grid(True, linestyle="--", alpha=0.35)
        ax1.legend(loc="best", fontsize=8)

        # Panel 2: Change in Trunk Angle Relative to Initial Position
        ax2.axhline(0.0, color="#27AE60", linestyle="--", linewidth=1.2, label="Initial Reference (0.00°)")
        ax2.fill_between(t, bending, 0.0, color="#2E86C1", alpha=0.18)
        ax2.plot(
            t,
            bending,
            color="#1B4F72",
            linewidth=2.0,
            marker="o",
            markersize=3.8,
            label="Change from Initial Position (deg)",
        )
        ax2.scatter(
            [report.max_bending_timestamp_sec],
            [report.max_bending_signed_deg],
            color="#E67E22",
            edgecolor="#1B2631",
            s=140,
            marker="*",
            zorder=5,
        )
        ax2.scatter(
            [report.final_timestamp_sec],
            [report.residual_inclination_deg],
            color="#8E44AD",
            edgecolor="#1B2631",
            s=90,
            marker="D",
            zorder=5,
        )

        ax2.set_title("Trunk Angle Change Relative to Initial Position", fontsize=11, fontweight="bold")
        ax2.set_xlabel("Time (s)")
        ax2.set_ylabel("Angle Change Δθ (deg)")
        ax2.grid(True, linestyle="--", alpha=0.35)
        ax2.legend(loc="best", fontsize=8)

        saved_path: Optional[Path] = None
        if output_path is not None:
            saved_path = Path(output_path)
            saved_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(str(saved_path), dpi=130)

        return fig, saved_path

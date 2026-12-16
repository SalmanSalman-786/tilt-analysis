"""Kinematic movement and statistical trend analysis for monitored tree inclination.

Aggregates per-frame inclination angles into a structured Pandas DataFrame,
computes relative change from baseline, angular velocity, smoothed inclination,
lateral displacement, and linear trend statistics with NumPy.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import pandas as pd

from inclination_detector import InclinationMeasurement


@dataclass
class MovementSummary:
    """Summary kinematics and structural trend metrics across a video session."""

    total_frames_analyzed: int
    duration_analyzed_sec: float
    baseline_angle_deg: float
    final_angle_deg: float
    net_change_deg: float
    min_angle_deg: float
    max_angle_deg: float
    max_abs_change_deg: float
    peak_change_frame_index: int
    peak_change_timestamp_sec: float
    mean_angle_deg: float
    std_angle_deg: float
    lean_rate_deg_per_sec: float
    trend_r_squared: float
    max_angular_velocity_deg_s: float
    mean_confidence: float
    dominant_direction: str


class MovementAnalyzer:
    """Computes temporal inclination changes and structural trend metrics."""

    def analyze(
        self,
        measurements: List[InclinationMeasurement],
        baseline_frames: int = 1,
        smoothing_window: int = 3,
    ) -> Tuple[pd.DataFrame, MovementSummary]:
        """Convert frame measurements into a kinematic DataFrame and summary.

        Args:
            measurements: Ordered list of InclinationMeasurement objects.
            baseline_frames: Number of initial frames averaged for baseline angle.
            smoothing_window: Centered rolling window size for jitter reduction.

        Returns:
            Tuple of (measurements_dataframe, MovementSummary).
        """
        if not measurements:
            raise ValueError("Cannot analyze movement: measurements list is empty.")

        ordered = sorted(measurements, key=lambda m: m.frame_index)
        records = [
            {
                "frame_index": m.frame_index,
                "timestamp_sec": float(m.timestamp_sec),
                "angle_deg": float(m.angle_deg),
                "lateral_offset_px": float(m.lateral_offset_px),
                "confidence": float(m.confidence),
                "method_used": m.method_used,
            }
            for m in ordered
        ]
        df = pd.DataFrame(records)

        # Baseline reference computed from the initial N valid frames (or all initial N)
        n_base = max(1, min(baseline_frames, len(df)))
        base_slice = df.iloc[:n_base]
        valid_base = base_slice[base_slice["confidence"] > 0.15]
        if len(valid_base) > 0:
            baseline_angle = float(valid_base["angle_deg"].mean())
            baseline_lateral = float(valid_base["lateral_offset_px"].mean())
        else:
            baseline_angle = float(base_slice["angle_deg"].mean())
            baseline_lateral = float(base_slice["lateral_offset_px"].mean())

        df["delta_angle_deg"] = (df["angle_deg"] - baseline_angle).round(3)
        df["abs_delta_deg"] = df["delta_angle_deg"].abs().round(3)
        df["delta_lateral_px"] = (df["lateral_offset_px"] - baseline_lateral).round(2)

        win = max(1, min(smoothing_window, len(df)))
        df["smoothed_angle_deg"] = (
            df["angle_deg"].rolling(window=win, center=True, min_periods=1).mean().round(3)
        )
        df["smoothed_delta_deg"] = (df["smoothed_angle_deg"] - baseline_angle).round(3)

        # Compute angular velocity (deg/s) using non-uniform timestamps when available
        if len(df) >= 2 and df["timestamp_sec"].nunique() >= 2:
            t_arr = df["timestamp_sec"].to_numpy(dtype=np.float64)
            a_arr = df["angle_deg"].to_numpy(dtype=np.float64)
            # Protect against any duplicate consecutive timestamps
            dt_ok = np.all(np.diff(t_arr) > 1e-6)
            if dt_ok:
                vel = np.gradient(a_arr, t_arr)
            else:
                vel = np.zeros_like(a_arr)
                for idx in range(1, len(a_arr)):
                    dt = t_arr[idx] - t_arr[idx - 1]
                    vel[idx] = (a_arr[idx] - a_arr[idx - 1]) / dt if dt > 1e-6 else 0.0
            df["angular_velocity_deg_s"] = np.round(vel, 3)
        else:
            df["angular_velocity_deg_s"] = 0.0

        # Linear regression trend (lean rate in deg/sec and R^2 goodness of fit)
        lean_rate = 0.0
        r_squared = 0.0
        trend_df = df[df["confidence"] >= 0.15]
        if len(trend_df) < 2:
            trend_df = df

        if len(trend_df) >= 2 and trend_df["timestamp_sec"].nunique() >= 2:
            t_vals = trend_df["timestamp_sec"].to_numpy(dtype=np.float64)
            y_vals = trend_df["angle_deg"].to_numpy(dtype=np.float64)
            slope, intercept = np.polyfit(t_vals, y_vals, 1)
            lean_rate = float(slope)
            y_pred = slope * t_vals + intercept
            ss_res = float(np.sum((y_vals - y_pred) ** 2))
            ss_tot = float(np.sum((y_vals - np.mean(y_vals)) ** 2))
            r_squared = float(max(0.0, 1.0 - ss_res / ss_tot)) if ss_tot > 1e-9 else 0.0

        final_angle = float(df["angle_deg"].iloc[-1])
        net_change = final_angle - baseline_angle

        peak_idx = int(df["abs_delta_deg"].idxmax())
        peak_row = df.loc[peak_idx]

        if net_change > 0.3:
            direction = "Right (+)"
        elif net_change < -0.3:
            direction = "Left (-)"
        else:
            direction = "Stable"

        duration_analyzed = float(df["timestamp_sec"].iloc[-1] - df["timestamp_sec"].iloc[0])

        summary = MovementSummary(
            total_frames_analyzed=len(df),
            duration_analyzed_sec=round(max(0.0, duration_analyzed), 3),
            baseline_angle_deg=round(baseline_angle, 3),
            final_angle_deg=round(final_angle, 3),
            net_change_deg=round(net_change, 3),
            min_angle_deg=round(float(df["angle_deg"].min()), 3),
            max_angle_deg=round(float(df["angle_deg"].max()), 3),
            max_abs_change_deg=round(float(df["abs_delta_deg"].max()), 3),
            peak_change_frame_index=int(peak_row["frame_index"]),
            peak_change_timestamp_sec=round(float(peak_row["timestamp_sec"]), 3),
            mean_angle_deg=round(float(df["angle_deg"].mean()), 3),
            std_angle_deg=round(float(df["angle_deg"].std(ddof=0)), 3),
            lean_rate_deg_per_sec=round(lean_rate, 4),
            trend_r_squared=round(r_squared, 3),
            max_angular_velocity_deg_s=round(float(df["angular_velocity_deg_s"].abs().max()), 3),
            mean_confidence=round(float(df["confidence"].mean()), 3),
            dominant_direction=direction,
        )

        return df, summary

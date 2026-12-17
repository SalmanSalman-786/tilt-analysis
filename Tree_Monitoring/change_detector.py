"""Structural change detection module for single-tree inclination monitoring.

Evaluates reliable trunk inclination measurements relative to the first reliable
baseline observation using noise-reducing smoothing, persistence filtering (so
isolated noisy frames do not trigger false alerts), and user-configurable
thresholds.

Monitoring categories:
    - Stable
    - Change detected
    - Inspection recommended

Note: This module reports observed trunk inclination changes in video against
user-configured thresholds and does NOT predict tree failure.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from movement_analyzer import MovementSummary


@dataclass
class ChangeThresholds:
    """User-configurable monitoring thresholds (not universal danger limits)."""

    change_detected_deg: float = 1.5
    inspection_recommended_deg: float = 3.5
    stability_tolerance_deg: float = 0.5
    smoothing_window: int = 3
    min_persistence_frames: int = 2
    min_confidence: float = 0.35

    @property
    def warning_deg(self) -> float:
        """Backward-compatible alias for change_detected_deg."""
        return self.change_detected_deg

    @property
    def critical_deg(self) -> float:
        """Backward-compatible alias for inspection_recommended_deg."""
        return self.inspection_recommended_deg


@dataclass
class ChangeEvent:
    """Discrete structural change observation along the video timeline."""

    frame_index: int
    timestamp_sec: float
    severity: str
    event_type: str
    delta_angle_deg: float
    smoothed_delta_deg: float
    is_persistent: bool
    description: str


@dataclass
class ChangeReport:
    """Overall monitoring category, summary metrics, and persistent change details."""

    overall_status: str
    inclination_trend: str
    movement_pattern: str
    baseline_angle_deg: float
    baseline_timestamp_sec: float
    baseline_frame_index: int
    current_angle_deg: float
    max_measured_angle_deg: float
    difference_from_baseline_deg: float
    max_difference_from_baseline_deg: float
    duration_of_observed_change_sec: float
    first_change_time_sec: Optional[float]
    first_inspection_time_sec: Optional[float]
    persistent_change_frames: int
    ignored_invalid_frames: int
    events: List[ChangeEvent]
    recommendation: str
    summary_text: str


class ChangeDetector:
    """Detects persistent trunk inclination changes relative to a baseline."""

    @staticmethod
    def _find_persistent_runs(
        timestamps: np.ndarray,
        values: np.ndarray,
        threshold: float,
        min_frames: int,
    ) -> Tuple[List[bool], float, Optional[float]]:
        """Identify indices belonging to consecutive runs >= threshold of length >= min_frames.

        Returns:
            (in_persistent_run_mask, total_duration_sec, first_persistent_timestamp)
        """
        n = len(values)
        mask = [False] * n
        total_duration = 0.0
        first_ts: Optional[float] = None
        req_len = max(1, min(min_frames, n))

        run_start: Optional[int] = None
        for idx in range(n + 1):
            active = idx < n and values[idx] >= threshold
            if active and run_start is None:
                run_start = idx
            elif not active and run_start is not None:
                run_end = idx - 1
                run_len = run_end - run_start + 1
                if run_len >= req_len:
                    for pos in range(run_start, run_end + 1):
                        mask[pos] = True
                    run_dur = max(0.0, float(timestamps[run_end] - timestamps[run_start]))
                    total_duration += run_dur
                    if first_ts is None:
                        first_ts = float(timestamps[run_start])
                run_start = None

        return mask, round(total_duration, 3), first_ts

    def evaluate(
        self,
        df: pd.DataFrame,
        summary: Optional[MovementSummary] = None,
        thresholds: Optional[ChangeThresholds] = None,
    ) -> Tuple[pd.DataFrame, ChangeReport]:
        """Evaluate inclination measurements against baseline and configurable thresholds.

        Args:
            df: Measurement DataFrame containing frame_index, timestamp_sec, angle_deg,
                confidence, and optionally is_valid.
            summary: Optional MovementSummary (used only for supplemental R^2 metadata).
            thresholds: User-configurable ChangeThresholds.

        Returns:
            Tuple of (annotated_df, ChangeReport).
        """
        cfg = thresholds or ChangeThresholds()
        annotated_df = df.sort_values("frame_index").reset_index(drop=True).copy()

        if "is_valid" not in annotated_df.columns:
            annotated_df["is_valid"] = annotated_df["angle_deg"].notna()

        valid_mask = annotated_df["is_valid"].astype(bool) & annotated_df["angle_deg"].notna()
        reliable_mask = valid_mask & (annotated_df["confidence"] >= cfg.min_confidence)

        # If no valid frame reaches min_confidence, still operate on valid frames
        if not bool(reliable_mask.any()):
            reliable_mask = valid_mask

        reliable_indices = annotated_df.index[reliable_mask].tolist()
        if not reliable_indices:
            raise ValueError(
                "Cannot evaluate structural change: no valid trunk inclination measurements found."
            )

        ignored_invalid_frames = int((~reliable_mask).sum())

        # 1. Establish the first reliable observation as baseline
        base_idx = reliable_indices[0]
        baseline_angle = float(annotated_df.loc[base_idx, "angle_deg"])
        baseline_ts = float(annotated_df.loc[base_idx, "timestamp_sec"])
        baseline_frame = int(annotated_df.loc[base_idx, "frame_index"])

        # 2. Compare reliable measurements against baseline
        annotated_df["delta_angle_deg"] = np.nan
        annotated_df["abs_delta_deg"] = np.nan
        annotated_df.loc[reliable_indices, "delta_angle_deg"] = (
            annotated_df.loc[reliable_indices, "angle_deg"] - baseline_angle
        ).round(3)
        annotated_df.loc[reliable_indices, "abs_delta_deg"] = (
            annotated_df.loc[reliable_indices, "delta_angle_deg"].abs().round(3)
        )

        # 3. Apply smoothing strictly across reliable observations to suppress single-frame noise
        rel_angles = annotated_df.loc[reliable_indices, "angle_deg"]
        win = max(1, min(int(cfg.smoothing_window), len(rel_angles)))
        if win >= 3:
            smoothed_vals = rel_angles.rolling(window=win, center=True, min_periods=1).median()
        else:
            smoothed_vals = rel_angles.rolling(window=win, center=True, min_periods=1).mean()

        annotated_df["smoothed_angle_deg"] = np.nan
        annotated_df.loc[reliable_indices, "smoothed_angle_deg"] = smoothed_vals.round(3)
        annotated_df["smoothed_delta_deg"] = np.nan
        annotated_df.loc[reliable_indices, "smoothed_delta_deg"] = (
            annotated_df.loc[reliable_indices, "smoothed_angle_deg"] - baseline_angle
        ).round(3)

        rel_timestamps = annotated_df.loc[reliable_indices, "timestamp_sec"].to_numpy(dtype=np.float64)
        rel_smoothed_abs_delta = (
            annotated_df.loc[reliable_indices, "smoothed_delta_deg"].abs().to_numpy(dtype=np.float64)
        )
        rel_raw_abs_delta = (
            annotated_df.loc[reliable_indices, "abs_delta_deg"].to_numpy(dtype=np.float64)
        )

        # 4. Identify persistent changes (consecutive reliable observations >= threshold)
        change_mask, duration_change_sec, first_change_ts = self._find_persistent_runs(
            timestamps=rel_timestamps,
            values=rel_smoothed_abs_delta,
            threshold=cfg.change_detected_deg,
            min_frames=cfg.min_persistence_frames,
        )
        inspect_mask, _, first_inspect_ts = self._find_persistent_runs(
            timestamps=rel_timestamps,
            values=rel_smoothed_abs_delta,
            threshold=cfg.inspection_recommended_deg,
            min_frames=cfg.min_persistence_frames,
        )

        alert_levels = ["UNRELIABLE"] * len(annotated_df)
        events: List[ChangeEvent] = []
        logged_change = False
        logged_inspect = False

        for rel_pos, df_idx in enumerate(reliable_indices):
            fidx = int(annotated_df.loc[df_idx, "frame_index"])
            ts = float(annotated_df.loc[df_idx, "timestamp_sec"])
            delta = float(annotated_df.loc[df_idx, "delta_angle_deg"])
            s_delta = float(annotated_df.loc[df_idx, "smoothed_delta_deg"])
            raw_abs = float(rel_raw_abs_delta[rel_pos])

            if inspect_mask[rel_pos]:
                level = "Inspection recommended"
                if not logged_inspect:
                    logged_inspect = True
                    events.append(
                        ChangeEvent(
                            frame_index=fidx,
                            timestamp_sec=ts,
                            severity="Inspection recommended",
                            event_type="Persistent Change Exceeded Inspection Threshold",
                            delta_angle_deg=delta,
                            smoothed_delta_deg=s_delta,
                            is_persistent=True,
                            description=(
                                f"Persistent smoothed shift reached {s_delta:+.2f} deg "
                                f"(configured inspection threshold: ±{cfg.inspection_recommended_deg:.2f} deg)."
                            ),
                        )
                    )
            elif change_mask[rel_pos]:
                level = "Change detected"
                if not logged_change:
                    logged_change = True
                    events.append(
                        ChangeEvent(
                            frame_index=fidx,
                            timestamp_sec=ts,
                            severity="Change detected",
                            event_type="Persistent Inclination Change Detected",
                            delta_angle_deg=delta,
                            smoothed_delta_deg=s_delta,
                            is_persistent=True,
                            description=(
                                f"Persistent smoothed shift reached {s_delta:+.2f} deg "
                                f"(configured change threshold: ±{cfg.change_detected_deg:.2f} deg)."
                            ),
                        )
                    )
            else:
                level = "Stable"
                if raw_abs >= cfg.change_detected_deg:
                    events.append(
                        ChangeEvent(
                            frame_index=fidx,
                            timestamp_sec=ts,
                            severity="Stable (Transient Spike Ignored)",
                            event_type="Non-Persistent Single-Frame Spike",
                            delta_angle_deg=delta,
                            smoothed_delta_deg=s_delta,
                            is_persistent=False,
                            description=(
                                f"Isolated frame delta ({delta:+.2f} deg) did not persist "
                                f"for {cfg.min_persistence_frames} consecutive frames (smoothed: {s_delta:+.2f} deg)."
                            ),
                        )
                    )

            alert_levels[df_idx] = level

        annotated_df["alert_level"] = alert_levels

        # 5. Determine overall monitoring category
        if any(inspect_mask):
            overall_status = "Inspection recommended"
        elif any(change_mask):
            overall_status = "Change detected"
        else:
            overall_status = "Stable"

        # 6. Compute required display metrics from reliable measurements
        rel_df = annotated_df.loc[reliable_indices]
        current_angle = float(rel_df["angle_deg"].iloc[-1])
        current_smoothed = float(rel_df["smoothed_angle_deg"].iloc[-1])

        max_mag_idx = int(rel_df["angle_deg"].abs().idxmax())
        max_measured_angle = float(rel_df.loc[max_mag_idx, "angle_deg"])
        diff_from_baseline = round(current_angle - baseline_angle, 3)
        max_diff_from_baseline = round(float(rel_smoothed_abs_delta.max()), 3)

        inclination_trend = self._classify_inclination_trend(
            baseline_angle=baseline_angle,
            current_smoothed_angle=current_smoothed,
            max_smoothed_abs_delta=max_diff_from_baseline,
            tolerance_deg=cfg.stability_tolerance_deg,
        )
        pattern = self._classify_movement_pattern(
            rel_df=rel_df,
            summary=summary,
            cfg=cfg,
        )
        recommendation = self._build_recommendation(
            status=overall_status,
            trend=inclination_trend,
            diff_deg=diff_from_baseline,
            duration_sec=duration_change_sec,
        )
        summary_text = (
            f"Category: {overall_status} | Trend: {inclination_trend} | "
            f"Baseline: {baseline_angle:+.2f}° -> Current: {current_angle:+.2f}° "
            f"(Diff: {diff_from_baseline:+.2f}°, Max Measured: {max_measured_angle:+.2f}°, "
            f"Change Duration: {duration_change_sec:.2f}s)."
        )

        report = ChangeReport(
            overall_status=overall_status,
            inclination_trend=inclination_trend,
            movement_pattern=pattern,
            baseline_angle_deg=round(baseline_angle, 3),
            baseline_timestamp_sec=round(baseline_ts, 3),
            baseline_frame_index=baseline_frame,
            current_angle_deg=round(current_angle, 3),
            max_measured_angle_deg=round(max_measured_angle, 3),
            difference_from_baseline_deg=diff_from_baseline,
            max_difference_from_baseline_deg=max_diff_from_baseline,
            duration_of_observed_change_sec=duration_change_sec,
            first_change_time_sec=first_change_ts,
            first_inspection_time_sec=first_inspect_ts,
            persistent_change_frames=int(sum(change_mask)),
            ignored_invalid_frames=ignored_invalid_frames,
            events=events,
            recommendation=recommendation,
            summary_text=summary_text,
        )
        return annotated_df, report

    @staticmethod
    def _classify_inclination_trend(
        baseline_angle: float,
        current_smoothed_angle: float,
        max_smoothed_abs_delta: float,
        tolerance_deg: float,
    ) -> str:
        """Classify whether trunk inclination is Increasing, Decreasing, or Relatively stable."""
        if max_smoothed_abs_delta < tolerance_deg and abs(current_smoothed_angle - baseline_angle) < tolerance_deg:
            return "Relatively stable"

        mag_delta = abs(current_smoothed_angle) - abs(baseline_angle)
        signed_delta = current_smoothed_angle - baseline_angle

        if mag_delta >= tolerance_deg * 0.5:
            return "Increasing"
        if mag_delta <= -tolerance_deg * 0.5:
            return "Decreasing"
        if abs(signed_delta) >= tolerance_deg:
            return "Increasing"
        return "Relatively stable"

    @staticmethod
    def _classify_movement_pattern(
        rel_df: pd.DataFrame,
        summary: Optional[MovementSummary],
        cfg: ChangeThresholds,
    ) -> str:
        """Summarize temporal behavior of reliable smoothed inclination."""
        s_deltas = rel_df["smoothed_delta_deg"].to_numpy(dtype=np.float64)
        max_dev = float(np.max(np.abs(s_deltas))) if len(s_deltas) else 0.0
        net_abs = abs(float(s_deltas[-1])) if len(s_deltas) else 0.0
        std_val = float(np.std(s_deltas)) if len(s_deltas) else 0.0

        if max_dev < max(cfg.stability_tolerance_deg, cfg.change_detected_deg * 0.5):
            return "Stable"

        r_sq = summary.trend_r_squared if summary is not None else 0.5
        if net_abs >= 0.55 * max_dev and r_sq >= 0.40:
            return "Progressive Shift"

        if std_val >= 0.28 * max_dev and net_abs < 0.45 * max_dev:
            return "Oscillatory Sway"

        return "Sustained Shift"

    @staticmethod
    def _build_recommendation(
        status: str,
        trend: str,
        diff_deg: float,
        duration_sec: float,
    ) -> str:
        """Build a factual monitoring note without predicting tree failure."""
        disclaimer = (
            "Note: This system measures visible trunk inclination changes in video "
            "against user-configured thresholds and does not predict tree failure."
        )
        if status == "Inspection recommended":
            return (
                f"Persistent inclination change observed (trend: {trend.lower()}, "
                f"difference from baseline: {diff_deg:+.2f}°, duration: {duration_sec:.2f}s) "
                f"exceeded the configured inspection threshold. On-site visual inspection is recommended. {disclaimer}"
            )
        if status == "Change detected":
            return (
                f"Persistent inclination change detected (trend: {trend.lower()}, "
                f"difference from baseline: {diff_deg:+.2f}°, duration: {duration_sec:.2f}s) "
                f"exceeded the configured change threshold. Continue targeted monitoring. {disclaimer}"
            )
        return (
            f"Trunk inclination remains within the configured stability threshold "
            f"(trend: {trend.lower()}, difference from baseline: {diff_deg:+.2f}°). {disclaimer}"
        )

"""Structural change classification and threshold alert engine.

Evaluates frame-by-frame inclination shifts against configurable warning and
critical angular thresholds, detects anomalous events, classifies movement
patterns (Stable, Progressive Lean, Oscillatory Sway), and builds actionable notes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import pandas as pd

from movement_analyzer import MovementSummary


@dataclass
class ChangeThresholds:
    """Configurable thresholds for trunk inclination structural alerts."""

    warning_deg: float = 1.5
    critical_deg: float = 3.5
    rapid_velocity_deg_s: float = 1.5
    min_confidence: float = 0.25


@dataclass
class ChangeEvent:
    """Discrete structural change event detected along the video timeline."""

    frame_index: int
    timestamp_sec: float
    severity: str
    event_type: str
    delta_angle_deg: float
    description: str


@dataclass
class ChangeReport:
    """Overall structural assessment and timeline alerts for a monitoring run."""

    overall_status: str
    movement_pattern: str
    first_warning_time_sec: Optional[float]
    first_critical_time_sec: Optional[float]
    events: List[ChangeEvent]
    recommendation: str
    summary_text: str


class ChangeDetector:
    """Evaluates inclination measurements to detect structural tree changes."""

    def evaluate(
        self,
        df: pd.DataFrame,
        summary: MovementSummary,
        thresholds: Optional[ChangeThresholds] = None,
    ) -> Tuple[pd.DataFrame, ChangeReport]:
        """Classify each frame and produce an overall structural change report.

        Args:
            df: Measurement DataFrame returned by MovementAnalyzer.
            summary: MovementSummary computed for the session.
            thresholds: Alert thresholds (defaults used if None).

        Returns:
            Tuple of (annotated_df_with_alert_level, ChangeReport).
        """
        cfg = thresholds or ChangeThresholds()
        annotated_df = df.copy()

        has_high_conf = bool((annotated_df["confidence"] >= cfg.min_confidence).any())

        alert_levels: List[str] = []
        events: List[ChangeEvent] = []
        first_warning_t: Optional[float] = None
        first_critical_t: Optional[float] = None
        logged_velocity_spike = False

        for _, row in annotated_df.iterrows():
            conf = float(row["confidence"])
            abs_delta = float(row["abs_delta_deg"])
            delta = float(row["delta_angle_deg"])
            vel = abs(float(row["angular_velocity_deg_s"]))
            ts = float(row["timestamp_sec"])
            fidx = int(row["frame_index"])

            # Ignore low-confidence detections if other frames have reliable detections
            reliable = (conf >= cfg.min_confidence) or (not has_high_conf)

            if reliable and abs_delta >= cfg.critical_deg:
                level = "CRITICAL"
                if first_critical_t is None:
                    first_critical_t = ts
                    events.append(
                        ChangeEvent(
                            frame_index=fidx,
                            timestamp_sec=ts,
                            severity="CRITICAL",
                            event_type="Critical Inclination Threshold Exceeded",
                            delta_angle_deg=delta,
                            description=(
                                f"Trunk inclination shifted by {delta:+.2f} deg "
                                f"(exceeding critical limit ±{cfg.critical_deg:.2f} deg)."
                            ),
                        )
                    )
            elif reliable and abs_delta >= cfg.warning_deg:
                level = "WARNING"
                if first_warning_t is None:
                    first_warning_t = ts
                    events.append(
                        ChangeEvent(
                            frame_index=fidx,
                            timestamp_sec=ts,
                            severity="WARNING",
                            event_type="Warning Inclination Threshold Exceeded",
                            delta_angle_deg=delta,
                            description=(
                                f"Trunk inclination shifted by {delta:+.2f} deg "
                                f"(exceeding warning limit ±{cfg.warning_deg:.2f} deg)."
                            ),
                        )
                    )
            else:
                level = "NORMAL"

            if reliable and vel >= cfg.rapid_velocity_deg_s and not logged_velocity_spike:
                logged_velocity_spike = True
                events.append(
                    ChangeEvent(
                        frame_index=fidx,
                        timestamp_sec=ts,
                        severity="WARNING" if level == "NORMAL" else level,
                        event_type="Rapid Angular Shift",
                        delta_angle_deg=delta,
                        description=(
                            f"Peak angular velocity reached {vel:.2f} deg/s "
                            f"(limit {cfg.rapid_velocity_deg_s:.2f} deg/s)."
                        ),
                    )
                )

            alert_levels.append(level)

        annotated_df["alert_level"] = alert_levels

        if "CRITICAL" in alert_levels:
            overall_status = "CRITICAL"
        elif "WARNING" in alert_levels:
            overall_status = "WARNING"
        else:
            overall_status = "NORMAL"

        pattern = self._classify_movement_pattern(summary, cfg)
        recommendation = self._build_recommendation(overall_status, pattern, summary)
        summary_text = (
            f"Status: {overall_status} | Pattern: {pattern} | "
            f"Baseline: {summary.baseline_angle_deg:+.2f} deg -> "
            f"Final: {summary.final_angle_deg:+.2f} deg "
            f"(Net: {summary.net_change_deg:+.2f} deg, "
            f"Max Deviation: {summary.max_abs_change_deg:.2f} deg)."
        )

        report = ChangeReport(
            overall_status=overall_status,
            movement_pattern=pattern,
            first_warning_time_sec=first_warning_t,
            first_critical_time_sec=first_critical_t,
            events=events,
            recommendation=recommendation,
            summary_text=summary_text,
        )
        return annotated_df, report

    @staticmethod
    def _classify_movement_pattern(
        summary: MovementSummary,
        cfg: ChangeThresholds,
    ) -> str:
        """Categorize observed inclination behavior into a structural pattern."""
        max_dev = summary.max_abs_change_deg
        net_abs = abs(summary.net_change_deg)

        if max_dev < max(0.5, cfg.warning_deg * 0.55):
            return "Stable"

        if net_abs >= 0.55 * max_dev and summary.trend_r_squared >= 0.40:
            return "Progressive Lean"

        if summary.std_angle_deg >= 0.28 * max_dev and net_abs < 0.45 * max_dev:
            return "Oscillatory Sway"

        return "Transient Structural Shift"

    @staticmethod
    def _build_recommendation(
        status: str,
        pattern: str,
        summary: MovementSummary,
    ) -> str:
        """Return an actionable arboricultural / structural monitoring recommendation."""
        if status == "CRITICAL":
            return (
                f"Immediate arborist inspection recommended. Detected a {pattern.lower()} "
                f"with peak deviation of {summary.max_abs_change_deg:.2f} deg "
                f"(net change {summary.net_change_deg:+.2f} deg toward {summary.dominant_direction}). "
                "Verify root plate stability, soil heaving, and trunk cracks."
            )
        if status == "WARNING":
            return (
                f"Elevated structural movement ({pattern.lower()}) observed "
                f"(max deviation {summary.max_abs_change_deg:.2f} deg). "
                "Schedule follow-up video monitoring under comparable wind/lighting conditions."
            )
        return (
            f"Tree trunk remains structurally {pattern.lower()} within normal tolerances "
            f"(max deviation {summary.max_abs_change_deg:.2f} deg). Continue routine monitoring."
        )

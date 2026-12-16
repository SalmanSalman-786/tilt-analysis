"""Trunk inclination detection using OpenCV silhouette & edge-axis analysis.

Measures the structural inclination angle (degrees from true vertical) of a
monitored tree trunk within its ROI across video frames, along with trunk
centerline endpoints, lateral top displacement, and measurement confidence.

Angle convention:
    0.0 deg  -> perfectly vertical trunk
    +angle   -> trunk top leans right relative to trunk base
    -angle   -> trunk top leans left relative to trunk base
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

from tree_selector import TreeROI, crop_tree_roi


@dataclass
class InclinationMeasurement:
    """Result of trunk inclination estimation for a single frame."""

    frame_index: int
    timestamp_sec: float
    angle_deg: float
    lateral_offset_px: float
    confidence: float
    top_point: Tuple[int, int]
    bottom_point: Tuple[int, int]
    method_used: str


class InclinationDetector:
    """Detects tree trunk axis and computes inclination angle from vertical."""

    def __init__(self, method: str = "auto") -> None:
        """Initialize detector.

        Args:
            method: One of 'auto', 'silhouette', or 'hough'.
        """
        valid_methods = {"auto", "silhouette", "hough"}
        if method not in valid_methods:
            raise ValueError(f"Unsupported method '{method}'. Choose from {valid_methods}.")
        self.method = method

    @staticmethod
    def _compute_angle_deg(
        top_pt: Tuple[float, float],
        bottom_pt: Tuple[float, float],
    ) -> float:
        """Compute signed inclination angle in degrees from vertical."""
        dx = float(top_pt[0] - bottom_pt[0])
        dy = float(bottom_pt[1] - top_pt[1])
        if dy <= 1e-6:
            return 0.0
        return float(np.degrees(np.arctan2(dx, dy)))

    def _preprocess_roi(self, roi_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Normalize ROI lighting with CLAHE and compute horizontal gradient magnitude."""
        gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        smoothed = cv2.GaussianBlur(enhanced, (5, 5), 0)
        sobel_x = np.abs(cv2.Sobel(smoothed, cv2.CV_32F, 1, 0, ksize=3))
        return smoothed, sobel_x

    def _extract_best_trunk_component(
        self,
        smoothed: np.ndarray,
        sobel_x: np.ndarray,
    ) -> Tuple[Optional[np.ndarray], float]:
        """Segment candidate trunk masks (both polarities) and select best trunk blob."""
        roi_h, roi_w = smoothed.shape[:2]

        # Test both dark-trunk-on-light-bg and light-trunk-on-dark-bg hypotheses
        _, mask_dark = cv2.threshold(smoothed, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        _, mask_light = cv2.threshold(smoothed, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        open_k = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        close_k = cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (5, max(9, min(21, roi_h // 10))),
        )

        best_mask: Optional[np.ndarray] = None
        best_score = -1.0

        for raw_mask in (mask_dark, mask_light):
            cleaned = cv2.morphologyEx(raw_mask, cv2.MORPH_OPEN, open_k)
            cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, close_k)

            num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(cleaned)
            for label_id in range(1, num_labels):
                x, y, w, h, area = stats[label_id]
                if h < roi_h * 0.32 or area < roi_h * 4:
                    continue

                # Compute median horizontal width to distinguish a trunk from wide background
                comp_mask = labels == label_id
                row_widths = comp_mask.sum(axis=1)
                active_widths = row_widths[row_widths > 0]
                if len(active_widths) < max(8, int(roi_h * 0.25)):
                    continue

                median_w = float(np.median(active_widths))
                width_frac = median_w / float(max(1, roi_w))
                if width_frac < 0.02 or width_frac > 0.78:
                    continue

                # Score vertical span, central alignment, solidity, and edge support
                span_frac = h / float(roi_h)
                cx = float(centroids[label_id][0])
                center_score = 1.0 - abs(cx - roi_w / 2.0) / max(1.0, roi_w / 2.0)

                # Edge alignment on left/right borders of the component
                comp_u8 = comp_mask.astype(np.uint8) * 255
                border = cv2.morphologyEx(
                    comp_u8,
                    cv2.MORPH_GRADIENT,
                    cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
                )
                edge_vals = sobel_x[border > 0]
                edge_support = min(1.0, float(edge_vals.mean()) / 45.0) if len(edge_vals) else 0.0

                # Prefer consistent trunk width (low coefficient of variation across rows)
                width_cv = float(np.std(active_widths) / max(1.0, median_w))
                consistency = max(0.0, 1.0 - min(1.0, width_cv))

                score = (
                    2.5 * span_frac
                    + 1.3 * center_score
                    + 1.0 * edge_support
                    + 0.8 * consistency
                )

                if score > best_score:
                    best_score = score
                    best_mask = comp_u8

        return best_mask, best_score

    def _fit_axis_from_mask(
        self,
        trunk_mask: np.ndarray,
    ) -> Optional[Tuple[Tuple[float, float], Tuple[float, float], float]]:
        """Fit a robust centerline through row-wise trunk midpoints.

        Rejects unusually wide rows (such as side branches or root flares) so the
        axis tracks the main structural trunk cleanly.
        """
        ys_all = np.where(trunk_mask.sum(axis=1) > 0)[0]
        if len(ys_all) < 10:
            return None

        row_widths = []
        row_records = []
        for y in ys_all:
            xs = np.where(trunk_mask[y] > 0)[0]
            if len(xs) == 0:
                continue
            width = int(xs[-1] - xs[0] + 1)
            mid_x = 0.5 * (float(xs[0]) + float(xs[-1]))
            row_widths.append(width)
            row_records.append((float(y), mid_x, width))

        if len(row_records) < 10:
            return None

        median_w = float(np.median(row_widths))
        # Keep rows whose width is consistent with the main trunk stem
        filtered = [
            (y, mx)
            for (y, mx, w) in row_records
            if 0.35 * median_w <= w <= 1.75 * median_w
        ]
        if len(filtered) < 8:
            filtered = [(y, mx) for (y, mx, _) in row_records]

        pts = np.array([(mx, y) for (y, mx) in filtered], dtype=np.float32)
        vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_HUBER, 0, 0.01, 0.01).flatten()

        if abs(float(vy)) < 1e-5:
            return None

        y_top = float(pts[:, 1].min())
        y_bot = float(pts[:, 1].max())
        if y_bot - y_top < 8.0:
            return None

        x_top = float(x0 + (y_top - y0) * (vx / vy))
        x_bot = float(x0 + (y_bot - y0) * (vx / vy))

        # Compute R^2 / residual-based confidence
        predicted_x = x0 + (pts[:, 1] - y0) * (vx / vy)
        residuals = np.abs(pts[:, 0] - predicted_x)
        mean_residual = float(np.mean(residuals))
        span_frac = (y_bot - y_top) / float(max(1, trunk_mask.shape[0]))
        fit_quality = max(0.0, 1.0 - mean_residual / max(4.0, median_w * 0.6))
        confidence = float(np.clip(0.55 * span_frac + 0.45 * fit_quality, 0.0, 1.0))

        return (x_top, y_top), (x_bot, y_bot), confidence

    def _detect_via_hough(
        self,
        smoothed: np.ndarray,
    ) -> Optional[Tuple[Tuple[float, float], Tuple[float, float], float]]:
        """Estimate trunk axis using probabilistic Hough lines on vertical edges."""
        roi_h, roi_w = smoothed.shape[:2]
        edges = cv2.Canny(smoothed, 40, 120)

        min_len = max(15, int(roi_h * 0.18))
        lines = cv2.HoughLinesP(
            edges,
            rho=1,
            theta=np.pi / 180.0,
            threshold=max(20, int(roi_h * 0.12)),
            minLineLength=min_len,
            maxLineGap=max(8, int(roi_h * 0.06)),
        )
        if lines is None or len(lines) == 0:
            return None

        angles = []
        weights = []
        centers = []

        for line in lines[:, 0, :]:
            x1, y1, x2, y2 = map(float, line)
            # Ensure top_pt has smaller y
            if y1 <= y2:
                top_pt, bot_pt = (x1, y1), (x2, y2)
            else:
                top_pt, bot_pt = (x2, y2), (x1, y1)

            dy = bot_pt[1] - top_pt[1]
            if dy < 8.0:
                continue
            angle = self._compute_angle_deg(top_pt, bot_pt)
            if abs(angle) > 45.0:
                continue

            length = float(np.hypot(bot_pt[0] - top_pt[0], dy))
            cx = 0.5 * (top_pt[0] + bot_pt[0])
            cy = 0.5 * (top_pt[1] + bot_pt[1])
            center_weight = 1.0 - 0.6 * abs(cx - roi_w / 2.0) / max(1.0, roi_w / 2.0)
            w = length * max(0.2, center_weight)

            angles.append(angle)
            weights.append(w)
            centers.append((cx, cy))

        if not angles:
            return None

        angles_arr = np.array(angles, dtype=np.float64)
        weights_arr = np.array(weights, dtype=np.float64)
        mean_angle = float(np.average(angles_arr, weights=weights_arr))

        centers_arr = np.array(centers, dtype=np.float64)
        mean_cx = float(np.average(centers_arr[:, 0], weights=weights_arr))
        mean_cy = float(np.average(centers_arr[:, 1], weights=weights_arr))

        y_top = float(roi_h * 0.10)
        y_bot = float(roi_h * 0.90)
        tan_a = float(np.tan(np.deg2rad(mean_angle)))
        x_top = mean_cx - (mean_cy - y_top) * tan_a
        x_bot = mean_cx + (y_bot - mean_cy) * tan_a

        spread = float(np.std(angles_arr)) if len(angles_arr) > 1 else 0.0
        confidence = float(np.clip(0.85 - spread / 15.0, 0.15, 0.92))
        return (x_top, y_top), (x_bot, y_bot), confidence

    def detect_frame(
        self,
        frame_bgr: np.ndarray,
        roi: TreeROI,
        frame_index: int = 0,
        timestamp_sec: float = 0.0,
    ) -> InclinationMeasurement:
        """Detect trunk inclination in a single video frame within the given ROI."""
        roi_bgr, clamped = crop_tree_roi(frame_bgr, roi)
        smoothed, sobel_x = self._preprocess_roi(roi_bgr)

        result: Optional[Tuple[Tuple[float, float], Tuple[float, float], float]] = None
        method_used = self.method

        if self.method in ("auto", "silhouette"):
            trunk_mask, _ = self._extract_best_trunk_component(smoothed, sobel_x)
            if trunk_mask is not None:
                result = self._fit_axis_from_mask(trunk_mask)
                method_used = "silhouette"

        if (result is None or (self.method == "auto" and result[2] < 0.35)) and self.method in (
            "auto",
            "hough",
        ):
            hough_res = self._detect_via_hough(smoothed)
            if hough_res is not None and (result is None or hough_res[2] > result[2]):
                result = hough_res
                method_used = "hough"

        if result is None:
            # Safe fallback at ROI vertical centerline with low confidence
            cx = clamped.x + clamped.w // 2
            top_pt = (cx, clamped.y + int(clamped.h * 0.1))
            bot_pt = (cx, clamped.y + int(clamped.h * 0.9))
            return InclinationMeasurement(
                frame_index=frame_index,
                timestamp_sec=timestamp_sec,
                angle_deg=0.0,
                lateral_offset_px=0.0,
                confidence=0.0,
                top_point=top_pt,
                bottom_point=bot_pt,
                method_used="fallback",
            )

        (lx_top, ly_top), (lx_bot, ly_bot), confidence = result
        abs_top = (
            int(np.clip(round(clamped.x + lx_top), 0, frame_bgr.shape[1] - 1)),
            int(np.clip(round(clamped.y + ly_top), 0, frame_bgr.shape[0] - 1)),
        )
        abs_bot = (
            int(np.clip(round(clamped.x + lx_bot), 0, frame_bgr.shape[1] - 1)),
            int(np.clip(round(clamped.y + ly_bot), 0, frame_bgr.shape[0] - 1)),
        )

        angle_deg = round(self._compute_angle_deg(abs_top, abs_bot), 3)
        lateral_offset_px = round(float(abs_top[0] - abs_bot[0]), 2)

        return InclinationMeasurement(
            frame_index=frame_index,
            timestamp_sec=round(timestamp_sec, 3),
            angle_deg=angle_deg,
            lateral_offset_px=lateral_offset_px,
            confidence=round(confidence, 3),
            top_point=abs_top,
            bottom_point=abs_bot,
            method_used=method_used,
        )

    @staticmethod
    def annotate_frame(
        frame_bgr: np.ndarray,
        roi: TreeROI,
        measurement: InclinationMeasurement,
        delta_angle_deg: float = 0.0,
        alert_level: str = "NORMAL",
    ) -> np.ndarray:
        """Draw ROI box, vertical plumb reference, trunk axis, and telemetry HUD."""
        clamped = roi.clamp_to_frame(frame_bgr.shape)
        canvas = frame_bgr.copy()

        # Alert color palette in BGR
        status_colors = {
            "NORMAL": (80, 220, 120),
            "WARNING": (40, 185, 255),
            "CRITICAL": (65, 70, 245),
        }
        axis_color = status_colors.get(alert_level.upper(), (80, 220, 120))

        # Subtle ROI outline
        cv2.rectangle(
            canvas,
            (clamped.x, clamped.y),
            (clamped.x + clamped.w, clamped.y + clamped.h),
            (180, 195, 210),
            1,
            cv2.LINE_AA,
        )

        bx, by = measurement.bottom_point
        tx, ty = measurement.top_point

        # Dashed vertical reference plumb line anchored at trunk base
        for dash_y in range(min(ty, by), max(ty, by), 12):
            cv2.line(
                canvas,
                (bx, dash_y),
                (bx, min(by, dash_y + 6)),
                (235, 235, 235),
                2,
                cv2.LINE_AA,
            )

        # Detected trunk centerline
        cv2.line(canvas, (bx, by), (tx, ty), axis_color, 3, cv2.LINE_AA)
        cv2.circle(canvas, (bx, by), 6, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(canvas, (bx, by), 6, (30, 30, 30), 2, cv2.LINE_AA)
        cv2.circle(canvas, (tx, ty), 6, axis_color, -1, cv2.LINE_AA)
        cv2.circle(canvas, (tx, ty), 6, (255, 255, 255), 1, cv2.LINE_AA)

        # Top-left semi-transparent telemetry banner
        hud_lines = [
            f"Time: {measurement.timestamp_sec:0.2f}s | Frame #{measurement.frame_index}",
            f"Inclination: {measurement.angle_deg:+.2f} deg (Delta: {delta_angle_deg:+.2f} deg)",
            f"Top Shift: {measurement.lateral_offset_px:+.1f} px | Conf: {measurement.confidence:.2f} | {alert_level}",
        ]
        overlay = canvas.copy()
        cv2.rectangle(overlay, (12, 12), (430, 92), (20, 26, 32), -1)
        cv2.addWeighted(overlay, 0.72, canvas, 0.28, 0, canvas)
        cv2.rectangle(canvas, (12, 12), (430, 92), axis_color, 1, cv2.LINE_AA)

        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(canvas, hud_lines[0], (22, 34), font, 0.50, (220, 230, 240), 1, cv2.LINE_AA)
        cv2.putText(canvas, hud_lines[1], (22, 58), font, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(canvas, hud_lines[2], (22, 81), font, 0.48, axis_color, 1, cv2.LINE_AA)

        return canvas

"""Trunk inclination measurement using OpenCV silhouette & Hough line analysis.

Measures the structural inclination angle (degrees from true vertical) of a
monitored single tree trunk within its selected/tracked ROI across frames.

Coordinate & angle convention:
    Image origin (0, 0) is top-left; X increases right, Y increases downward.
    Given bottom trunk anchor (x_b, y_b) and top trunk point (x_t, y_t) with y_t < y_b:
        dx = x_t - x_b
        dy = y_b - y_t   (positive upward vertical span)
        angle_deg = degrees(atan2(dx, dy))

    0.0 deg  -> perfectly vertical trunk
    +angle   -> trunk top leans right relative to trunk base
    -angle   -> trunk top leans left relative to trunk base

Quality & reliability guarantees:
    - Never invents an angle when trunk boundaries are unclear or confidence is low.
    - Focuses on the main anchored trunk while suppressing lateral branch outliers.
    - Locks a consistent measurement method across all frames of a video batch.
    - Supports manual two-point trunk axis correction when automatic detection fails.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from tree_selector import TreeROI, crop_tree_roi


@dataclass
class InclinationMeasurement:
    """Result of trunk inclination estimation for a single frame."""

    frame_index: int
    timestamp_sec: float
    angle_deg: Optional[float]
    lateral_offset_px: Optional[float]
    confidence: float
    top_point: Optional[Tuple[int, int]]
    bottom_point: Optional[Tuple[int, int]]
    method_used: str
    is_valid: bool = True
    is_manual: bool = False
    failure_reason: Optional[str] = None


class InclinationDetector:
    """Detects main tree trunk axis and computes inclination angle from vertical."""

    def __init__(
        self,
        method: str = "auto",
        min_confidence: float = 0.35,
    ) -> None:
        """Initialize detector.

        Args:
            method: One of 'auto', 'silhouette', or 'hough'.
                In 'auto' batch mode, the best method on the reference frame is
                locked and applied consistently across all frames.
            min_confidence: Minimum quality score in [0, 1] required to accept a
                measurement as valid instead of returning angle_deg=None.
        """
        valid_methods = {"auto", "silhouette", "hough"}
        if method not in valid_methods:
            raise ValueError(f"Unsupported method '{method}'. Choose from {valid_methods}.")
        self.method = method
        self.min_confidence = float(np.clip(min_confidence, 0.05, 0.95))

    @staticmethod
    def compute_angle_deg(
        top_pt: Tuple[float, float],
        bottom_pt: Tuple[float, float],
    ) -> float:
        """Compute signed inclination angle in degrees from vertical using atan2.

        Raises:
            ValueError: If top_pt is not strictly above bottom_pt (dy <= 0).
        """
        dx = float(top_pt[0] - bottom_pt[0])
        dy = float(bottom_pt[1] - top_pt[1])
        if dy <= 1e-6:
            raise ValueError("top_point must be strictly above bottom_point (bottom_y > top_y).")
        return float(np.degrees(np.arctan2(dx, dy)))

    @classmethod
    def create_manual_measurement(
        cls,
        frame_index: int,
        timestamp_sec: float,
        top_point: Tuple[int, int],
        bottom_point: Tuple[int, int],
    ) -> InclinationMeasurement:
        """Construct a validated manual trunk measurement from two frame points."""
        tx, ty = int(top_point[0]), int(top_point[1])
        bx, by = int(bottom_point[0]), int(bottom_point[1])
        if by <= ty:
            # Ensure top_point is the upper point and bottom_point is the lower point
            tx, ty, bx, by = bx, by, tx, ty
        if by - ty < 4:
            raise ValueError("Manual trunk axis requires at least 4 pixels of vertical separation.")

        angle = round(cls.compute_angle_deg((tx, ty), (bx, by)), 3)
        offset = round(float(tx - bx), 2)
        return InclinationMeasurement(
            frame_index=frame_index,
            timestamp_sec=round(float(timestamp_sec), 3),
            angle_deg=angle,
            lateral_offset_px=offset,
            confidence=1.0,
            top_point=(tx, ty),
            bottom_point=(bx, by),
            method_used="manual",
            is_valid=True,
            is_manual=True,
            failure_reason=None,
        )

    def _preprocess_roi(self, roi_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
        """Normalize ROI lighting with CLAHE and compute horizontal gradient & contrast."""
        gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
        contrast_std = float(np.std(gray))
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        smoothed = cv2.GaussianBlur(enhanced, (5, 5), 0)
        sobel_x = np.abs(cv2.Sobel(smoothed, cv2.CV_32F, 1, 0, ksize=3))
        return smoothed, sobel_x, contrast_std

    def _extract_best_trunk_component(
        self,
        smoothed: np.ndarray,
        sobel_x: np.ndarray,
    ) -> Tuple[Optional[np.ndarray], float]:
        """Segment candidate trunk masks (both polarities) and select the main trunk.

        Favors components anchored in the lower structural portion of the ROI with
        consistent stem width, suppressing upper lateral branch clusters.
        """
        roi_h, roi_w = smoothed.shape[:2]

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
                if h < roi_h * 0.35 or area < roi_h * 4:
                    continue

                # Main trunk must extend into the lower half of the ROI (unlike upper canopy branches)
                if (y + h) < roi_h * 0.55:
                    continue

                comp_mask = labels == label_id
                row_widths = comp_mask.sum(axis=1)
                active_widths = row_widths[row_widths > 0]
                if len(active_widths) < max(8, int(roi_h * 0.25)):
                    continue

                median_w = float(np.median(active_widths))
                width_frac = median_w / float(max(1, roi_w))
                if width_frac < 0.02 or width_frac > 0.78:
                    continue

                span_frac = h / float(roi_h)
                cx = float(centroids[label_id][0])
                center_score = 1.0 - abs(cx - roi_w / 2.0) / max(1.0, roi_w / 2.0)
                base_anchor_score = min(1.0, (y + h) / float(max(1, roi_h)))

                comp_u8 = comp_mask.astype(np.uint8) * 255
                border = cv2.morphologyEx(
                    comp_u8,
                    cv2.MORPH_GRADIENT,
                    cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
                )
                edge_vals = sobel_x[border > 0]
                edge_support = min(1.0, float(edge_vals.mean()) / 45.0) if len(edge_vals) else 0.0

                width_cv = float(np.std(active_widths) / max(1.0, median_w))
                consistency = max(0.0, 1.0 - min(1.0, width_cv))

                score = (
                    2.3 * span_frac
                    + 1.3 * center_score
                    + 1.0 * edge_support
                    + 0.8 * consistency
                    + 0.7 * base_anchor_score
                )

                if score > best_score:
                    best_score = score
                    best_mask = comp_u8

        return best_mask, best_score

    def _fit_axis_from_mask(
        self,
        trunk_mask: np.ndarray,
    ) -> Optional[Tuple[Tuple[float, float], Tuple[float, float], float]]:
        """Fit a robust Huber centerline through row-wise trunk midpoints.

        Filters out rows widened or laterally pulled by side branches or root
        flares so the fitted axis tracks the main structural trunk.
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
        # Reject branch-protrusion rows that inflate width
        stem_rows = [
            (y, mx, w)
            for (y, mx, w) in row_records
            if 0.40 * median_w <= w <= 1.65 * median_w
        ]
        if len(stem_rows) < 8:
            stem_rows = row_records

        # Second pass: reject sudden horizontal midpoint jumps caused by asymmetric branches
        mid_xs = np.array([mx for (_, mx, _) in stem_rows], dtype=np.float64)
        ys_arr = np.array([y for (y, _, _) in stem_rows], dtype=np.float64)
        if len(stem_rows) >= 12:
            # Fit preliminary robust line and trim gross midpoint outliers
            pre_pts = np.column_stack([mid_xs, ys_arr]).astype(np.float32)
            pvx, pvy, px0, py0 = cv2.fitLine(pre_pts, cv2.DIST_HUBER, 0, 0.01, 0.01).flatten()
            if abs(float(pvy)) > 1e-5:
                expected_x = px0 + (ys_arr - py0) * (pvx / pvy)
                dev = np.abs(mid_xs - expected_x)
                tol = max(5.0, 0.55 * median_w)
                inliers = dev <= tol
                if int(inliers.sum()) >= 8:
                    mid_xs = mid_xs[inliers]
                    ys_arr = ys_arr[inliers]

        pts = np.column_stack([mid_xs, ys_arr]).astype(np.float32)
        if len(pts) < 8:
            return None

        vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_HUBER, 0, 0.01, 0.01).flatten()
        if abs(float(vy)) < 1e-5:
            return None

        y_top = float(pts[:, 1].min())
        y_bot = float(pts[:, 1].max())
        if y_bot - y_top < 8.0:
            return None

        x_top = float(x0 + (y_top - y0) * (vx / vy))
        x_bot = float(x0 + (y_bot - y0) * (vx / vy))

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
        """Estimate main trunk axis using probabilistic Hough lines on trunk edges."""
        roi_h, roi_w = smoothed.shape[:2]
        edges = cv2.Canny(smoothed, 45, 130)

        min_len = max(18, int(roi_h * 0.20))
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
            if y1 <= y2:
                top_pt, bot_pt = (x1, y1), (x2, y2)
            else:
                top_pt, bot_pt = (x2, y2), (x1, y1)

            dy = bot_pt[1] - top_pt[1]
            if dy < 10.0:
                continue
            angle = self.compute_angle_deg(top_pt, bot_pt)
            # Exclude horizontal/shallow branches (> 35 deg from vertical)
            if abs(angle) > 35.0:
                continue

            cx = 0.5 * (top_pt[0] + bot_pt[0])
            cy = 0.5 * (top_pt[1] + bot_pt[1])
            # Restrict to central trunk corridor to avoid outer branch edges
            if abs(cx - roi_w / 2.0) > roi_w * 0.40:
                continue

            length = float(np.hypot(bot_pt[0] - top_pt[0], dy))
            center_weight = 1.0 - 0.65 * abs(cx - roi_w / 2.0) / max(1.0, roi_w / 2.0)
            w = (length ** 1.4) * max(0.2, center_weight)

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
        x_top = mean_cx + (mean_cy - y_top) * tan_a
        x_bot = mean_cx - (y_bot - mean_cy) * tan_a

        spread = float(np.std(angles_arr)) if len(angles_arr) > 1 else 0.0
        segment_support = min(1.0, len(angles) / 4.0)
        confidence = float(np.clip((0.88 - spread / 12.0) * (0.65 + 0.35 * segment_support), 0.10, 0.92))
        return (x_top, y_top), (x_bot, y_bot), confidence

    def _run_method(
        self,
        method_name: str,
        smoothed: np.ndarray,
        sobel_x: np.ndarray,
    ) -> Optional[Tuple[Tuple[float, float], Tuple[float, float], float]]:
        """Execute a single concrete detection method ('silhouette' or 'hough')."""
        if method_name == "silhouette":
            trunk_mask, _ = self._extract_best_trunk_component(smoothed, sobel_x)
            if trunk_mask is None:
                return None
            return self._fit_axis_from_mask(trunk_mask)
        if method_name == "hough":
            return self._detect_via_hough(smoothed)
        raise ValueError(f"Unknown concrete method '{method_name}'.")

    def resolve_consistent_method(
        self,
        frame_bgr: np.ndarray,
        roi: TreeROI,
    ) -> str:
        """Lock a single measurement method to apply consistently across all frames."""
        if self.method in ("silhouette", "hough"):
            return self.method

        roi_bgr, _ = crop_tree_roi(frame_bgr, roi)
        smoothed, sobel_x, contrast_std = self._preprocess_roi(roi_bgr)
        if contrast_std < 4.0:
            return "silhouette"

        sil_res = self._run_method("silhouette", smoothed, sobel_x)
        if sil_res is not None and sil_res[2] >= self.min_confidence:
            return "silhouette"

        hough_res = self._run_method("hough", smoothed, sobel_x)
        if hough_res is not None and (sil_res is None or hough_res[2] > sil_res[2]):
            return "hough"
        return "silhouette"

    def detect_frame(
        self,
        frame_bgr: np.ndarray,
        roi: TreeROI,
        frame_index: int = 0,
        timestamp_sec: float = 0.0,
        locked_method: Optional[str] = None,
    ) -> InclinationMeasurement:
        """Detect trunk inclination in a single frame inside the selected/tracked ROI.

        Does NOT invent an angle value if trunk boundaries are unclear or if
        detection confidence falls below self.min_confidence.
        """
        roi_bgr, clamped = crop_tree_roi(frame_bgr, roi)
        if roi_bgr.shape[0] < 24 or roi_bgr.shape[1] < 24:
            return InclinationMeasurement(
                frame_index=frame_index,
                timestamp_sec=round(float(timestamp_sec), 3),
                angle_deg=None,
                lateral_offset_px=None,
                confidence=0.0,
                top_point=None,
                bottom_point=None,
                method_used=locked_method or self.method,
                is_valid=False,
                failure_reason="Selected ROI is too small for trunk analysis.",
            )

        smoothed, sobel_x, contrast_std = self._preprocess_roi(roi_bgr)
        if contrast_std < 4.0:
            return InclinationMeasurement(
                frame_index=frame_index,
                timestamp_sec=round(float(timestamp_sec), 3),
                angle_deg=None,
                lateral_offset_px=None,
                confidence=0.0,
                top_point=None,
                bottom_point=None,
                method_used=locked_method or self.method,
                is_valid=False,
                failure_reason="ROI contrast is too low (blank, occluded, or washed-out frame).",
            )

        active_method = locked_method or (
            self.resolve_consistent_method(frame_bgr, clamped)
            if self.method == "auto"
            else self.method
        )
        result = self._run_method(active_method, smoothed, sobel_x)

        if result is None:
            return InclinationMeasurement(
                frame_index=frame_index,
                timestamp_sec=round(float(timestamp_sec), 3),
                angle_deg=None,
                lateral_offset_px=None,
                confidence=0.0,
                top_point=None,
                bottom_point=None,
                method_used=active_method,
                is_valid=False,
                failure_reason="Could not isolate clear main trunk boundaries in ROI.",
            )

        (lx_top, ly_top), (lx_bot, ly_bot), confidence = result
        if confidence < self.min_confidence:
            return InclinationMeasurement(
                frame_index=frame_index,
                timestamp_sec=round(float(timestamp_sec), 3),
                angle_deg=None,
                lateral_offset_px=None,
                confidence=round(float(confidence), 3),
                top_point=None,
                bottom_point=None,
                method_used=active_method,
                is_valid=False,
                failure_reason=(
                    f"Low measurement confidence ({confidence:.2f} < {self.min_confidence:.2f})."
                ),
            )

        abs_top = (
            int(np.clip(round(clamped.x + lx_top), 0, frame_bgr.shape[1] - 1)),
            int(np.clip(round(clamped.y + ly_top), 0, frame_bgr.shape[0] - 1)),
        )
        abs_bot = (
            int(np.clip(round(clamped.x + lx_bot), 0, frame_bgr.shape[1] - 1)),
            int(np.clip(round(clamped.y + ly_bot), 0, frame_bgr.shape[0] - 1)),
        )

        if abs_bot[1] - abs_top[1] < 8:
            return InclinationMeasurement(
                frame_index=frame_index,
                timestamp_sec=round(float(timestamp_sec), 3),
                angle_deg=None,
                lateral_offset_px=None,
                confidence=round(float(confidence), 3),
                top_point=None,
                bottom_point=None,
                method_used=active_method,
                is_valid=False,
                failure_reason="Detected vertical trunk span is too short.",
            )

        angle_deg = round(self.compute_angle_deg(abs_top, abs_bot), 3)
        lateral_offset_px = round(float(abs_top[0] - abs_bot[0]), 2)

        return InclinationMeasurement(
            frame_index=frame_index,
            timestamp_sec=round(float(timestamp_sec), 3),
            angle_deg=angle_deg,
            lateral_offset_px=lateral_offset_px,
            confidence=round(float(confidence), 3),
            top_point=abs_top,
            bottom_point=abs_bot,
            method_used=active_method,
            is_valid=True,
            is_manual=False,
            failure_reason=None,
        )

    def detect_batch(
        self,
        frames: Sequence[object],
        rois: Sequence[TreeROI],
    ) -> List[InclinationMeasurement]:
        """Measure trunk inclination consistently across all extracted frames.

        Locks a single detection method on the first frame so every frame in the
        video is evaluated with the exact same algorithm.
        """
        if not frames:
            return []
        if len(frames) != len(rois):
            raise ValueError("frames and rois sequences must have equal length.")

        locked = self.resolve_consistent_method(frames[0].frame_bgr, rois[0])
        return [
            self.detect_frame(
                frame_bgr=ef.frame_bgr,
                roi=roi,
                frame_index=ef.frame_index,
                timestamp_sec=ef.timestamp_sec,
                locked_method=locked,
            )
            for ef, roi in zip(frames, rois)
        ]

    @staticmethod
    def annotate_frame(
        frame_bgr: np.ndarray,
        roi: TreeROI,
        measurement: InclinationMeasurement,
        delta_angle_deg: Optional[float] = 0.0,
        alert_level: str = "NORMAL",
    ) -> np.ndarray:
        """Draw ROI box, vertical reference plumb line, detected trunk line, and angle HUD."""
        clamped = roi.clamp_to_frame(frame_bgr.shape)
        canvas = frame_bgr.copy()

        status_colors = {
            "NORMAL": (80, 220, 120),
            "STABLE": (80, 220, 120),
            "WARNING": (40, 185, 255),
            "CHANGE DETECTED": (40, 185, 255),
            "CRITICAL": (65, 70, 245),
            "INSPECTION RECOMMENDED": (65, 70, 245),
            "UNRELIABLE": (40, 185, 255),
        }
        axis_color = status_colors.get(alert_level.upper(), (80, 220, 120))

        # Visible ROI outline
        cv2.rectangle(
            canvas,
            (clamped.x, clamped.y),
            (clamped.x + clamped.w, clamped.y + clamped.h),
            (180, 195, 210) if measurement.is_valid else (40, 185, 255),
            2 if not measurement.is_valid else 1,
            cv2.LINE_AA,
        )

        font = cv2.FONT_HERSHEY_SIMPLEX
        overlay = canvas.copy()
        cv2.rectangle(overlay, (12, 12), (470, 96), (20, 26, 32), -1)
        cv2.addWeighted(overlay, 0.74, canvas, 0.26, 0, canvas)
        cv2.rectangle(canvas, (12, 12), (470, 96), axis_color, 1, cv2.LINE_AA)

        if not measurement.is_valid or measurement.top_point is None or measurement.bottom_point is None:
            hud_1 = f"Time: {measurement.timestamp_sec:0.2f}s | Frame #{measurement.frame_index}"
            hud_2 = "Inclination: N/A (Trunk boundaries unclear)"
            hud_3 = f"Conf: {measurement.confidence:.2f} | Use Manual Correction"
            cv2.putText(canvas, hud_1, (22, 34), font, 0.50, (220, 230, 240), 1, cv2.LINE_AA)
            cv2.putText(canvas, hud_2, (22, 58), font, 0.50, (80, 200, 255), 1, cv2.LINE_AA)
            cv2.putText(canvas, hud_3, (22, 82), font, 0.47, (120, 220, 255), 1, cv2.LINE_AA)
            return canvas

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

        delta_str = f"{delta_angle_deg:+.2f} deg" if delta_angle_deg is not None else "N/A"
        mode_tag = "MANUAL" if measurement.is_manual else measurement.method_used.upper()
        hud_1 = f"Time: {measurement.timestamp_sec:0.2f}s | Frame #{measurement.frame_index} [{mode_tag}]"
        hud_2 = f"Inclination: {measurement.angle_deg:+.2f} deg (Delta: {delta_str})"
        hud_3 = (
            f"Top Shift: {measurement.lateral_offset_px:+.1f} px | "
            f"Conf: {measurement.confidence:.2f} | {alert_level}"
        )

        cv2.putText(canvas, hud_1, (22, 34), font, 0.49, (220, 230, 240), 1, cv2.LINE_AA)
        cv2.putText(canvas, hud_2, (22, 58), font, 0.51, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(canvas, hud_3, (22, 82), font, 0.47, axis_color, 1, cv2.LINE_AA)

        return canvas

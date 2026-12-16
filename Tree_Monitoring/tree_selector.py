"""Single-tree Region of Interest (ROI) selection and reference utilities.

Supports both manual bounding-box specification and automated vertical trunk
detection on the reference video frame, plus ROI cropping and visualization.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np

from video_processor import REFERENCE_IMAGES_DIR, ensure_directories


@dataclass
class TreeROI:
    """Bounding box defining the monitored tree trunk region in pixel coordinates."""

    x: int
    y: int
    w: int
    h: int
    selection_mode: str = "manual"

    def clamp_to_frame(self, frame_shape: Tuple[int, ...]) -> "TreeROI":
        """Clamp ROI coordinates so they stay safely inside frame dimensions."""
        img_h, img_w = frame_shape[:2]
        min_size = 24

        x = max(0, min(int(self.x), max(0, img_w - min_size)))
        y = max(0, min(int(self.y), max(0, img_h - min_size)))
        w = max(min_size, min(int(self.w), img_w - x))
        h = max(min_size, min(int(self.h), img_h - y))

        return TreeROI(x=x, y=y, w=w, h=h, selection_mode=self.selection_mode)

    def as_tuple(self) -> Tuple[int, int, int, int]:
        """Return (x, y, w, h) tuple."""
        return (self.x, self.y, self.w, self.h)


def get_default_roi(frame_shape: Tuple[int, ...]) -> TreeROI:
    """Return a centered fallback ROI covering the middle of the frame."""
    img_h, img_w = frame_shape[:2]
    w = max(40, int(round(img_w * 0.36)))
    h = max(40, int(round(img_h * 0.65)))
    x = max(0, (img_w - w) // 2)
    y = max(0, int(round(img_h * 0.22)))
    return TreeROI(x=x, y=y, w=w, h=h, selection_mode="default").clamp_to_frame(frame_shape)


def auto_detect_tree_roi(frame_bgr: np.ndarray) -> TreeROI:
    """Automatically propose a bounding box around the primary vertical tree trunk.

    Uses horizontal gradient (Sobel-X) energy smoothed vertically to emphasize
    persistent vertical trunk edges over scattered canopy foliage, then pads the
    detected trunk width horizontally to accommodate potential leaning.
    """
    img_h, img_w = frame_bgr.shape[:2]
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # Emphasize vertical boundaries (left/right edges of trunk)
    sobel_x = np.abs(cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3))
    sobel_y = np.abs(cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3))
    vertical_edge_score = np.clip(sobel_x - 0.35 * sobel_y, 0.0, None)

    # Vertically elongated smoothing connects trunk bark edges into a solid column
    k_w = max(9, int(img_w * 0.02) | 1)
    k_h = max(25, int(img_h * 0.07) | 1)
    energy = cv2.blur(vertical_edge_score, (k_w, k_h))

    if float(energy.max()) <= 1e-6:
        return get_default_roi(frame_bgr.shape)

    norm_energy = cv2.normalize(energy, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, thresh = cv2.threshold(norm_energy, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, max(15, int(img_h * 0.05))))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, close_kernel)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return get_default_roi(frame_bgr.shape)

    best_score = -1.0
    best_box: Tuple[int, int, int, int] | None = None

    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if h < img_h * 0.20 or w < 8:
            continue
        # Ignore overly wide blobs spanning most of the frame
        if w > img_w * 0.65:
            continue

        height_frac = h / float(img_h)
        aspect_ratio = min(5.0, h / float(max(1, w)))
        cx = x + w / 2.0
        center_proximity = 1.0 - abs(cx - img_w / 2.0) / max(1.0, img_w / 2.0)
        mean_energy = float(norm_energy[y : y + h, x : x + w].mean()) / 255.0

        score = (
            2.2 * height_frac
            + 0.45 * aspect_ratio
            + 0.9 * center_proximity
            + 1.0 * mean_energy
        )
        if score > best_score:
            best_score = score
            best_box = (x, y, w, h)

    if best_box is None:
        return get_default_roi(frame_bgr.shape)

    bx, by, bw, bh = best_box
    # Pad horizontally so future lean stays inside the monitored ROI
    pad_x = max(int(bw * 0.85), int(img_w * 0.08))
    pad_y = int(bh * 0.05)

    roi = TreeROI(
        x=bx - pad_x,
        y=by - pad_y,
        w=bw + 2 * pad_x,
        h=bh + 2 * pad_y,
        selection_mode="auto",
    )
    return roi.clamp_to_frame(frame_bgr.shape)


def crop_tree_roi(frame_bgr: np.ndarray, roi: TreeROI) -> Tuple[np.ndarray, TreeROI]:
    """Crop the frame to the clamped ROI and return (cropped_bgr, clamped_roi)."""
    clamped = roi.clamp_to_frame(frame_bgr.shape)
    cropped = frame_bgr[
        clamped.y : clamped.y + clamped.h,
        clamped.x : clamped.x + clamped.w,
    ].copy()
    return cropped, clamped


def draw_roi_overlay(
    frame_bgr: np.ndarray,
    roi: TreeROI,
    label: str = "Monitored Tree ROI",
) -> np.ndarray:
    """Render an annotated copy of the reference frame showing the selected ROI."""
    clamped = roi.clamp_to_frame(frame_bgr.shape)
    annotated = frame_bgr.copy()
    x, y, w, h = clamped.as_tuple()

    # Main ROI bounding box
    cv2.rectangle(annotated, (x, y), (x + w, y + h), (46, 204, 113), 2, cv2.LINE_AA)

    # Vertical reference centerline inside ROI
    center_x = x + w // 2
    for dash_y in range(y + 6, y + h - 6, 14):
        cv2.line(
            annotated,
            (center_x, dash_y),
            (center_x, min(y + h - 4, dash_y + 7)),
            (220, 220, 220),
            1,
            cv2.LINE_AA,
        )

    # Corner accents
    corner_len = max(10, min(24, w // 6, h // 6))
    color_accent = (0, 255, 160)
    thickness = 3
    corners = [
        ((x, y), (x + corner_len, y), (x, y + corner_len)),
        ((x + w, y), (x + w - corner_len, y), (x + w, y + corner_len)),
        ((x, y + h), (x + corner_len, y + h), (x, y + h - corner_len)),
        ((x + w, y + h), (x + w - corner_len, y + h), (x + w, y + h - corner_len)),
    ]
    for p0, p1, p2 in corners:
        cv2.line(annotated, p0, p1, color_accent, thickness, cv2.LINE_AA)
        cv2.line(annotated, p0, p2, color_accent, thickness, cv2.LINE_AA)

    # Label badge above or inside top of ROI
    text = f"{label} ({w}x{h}px)"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.55
    (tw, th), _ = cv2.getTextSize(text, font, font_scale, 1)
    badge_y1 = max(0, y - th - 12)
    badge_y2 = badge_y1 + th + 10
    badge_x2 = min(annotated.shape[1], x + tw + 14)

    cv2.rectangle(annotated, (x, badge_y1), (badge_x2, badge_y2), (30, 45, 38), -1)
    cv2.putText(
        annotated,
        text,
        (x + 6, badge_y2 - 5),
        font,
        font_scale,
        (235, 255, 240),
        1,
        cv2.LINE_AA,
    )
    return annotated


def save_reference_artifacts(
    frame_bgr: np.ndarray,
    roi: TreeROI,
    session_id: str,
) -> Tuple[str, str]:
    """Save the annotated reference frame and cropped trunk ROI to reference_images/."""
    ensure_directories()
    annotated = draw_roi_overlay(frame_bgr, roi)
    cropped, _ = crop_tree_roi(frame_bgr, roi)

    ref_path = REFERENCE_IMAGES_DIR / f"{session_id}_reference.png"
    roi_path = REFERENCE_IMAGES_DIR / f"{session_id}_roi.png"
    cv2.imwrite(str(ref_path), annotated)
    cv2.imwrite(str(roi_path), cropped)
    return str(ref_path), str(roi_path)

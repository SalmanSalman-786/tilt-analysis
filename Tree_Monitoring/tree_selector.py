"""Single-tree Region of Interest (ROI) selection, storage, tracking, and isolation.

Provides lightweight OpenCV-based functionality (no custom ML training required)
to:
1. Propose or manually define a rectangular trunk ROI on a representative frame.
2. Save and load selected ROI configurations to/from disk.
3. Track the selected tree region across extracted video frames via bounded
   normalized cross-correlation template matching (cv2.matchTemplate).
4. Adjust individual or subsequent frame ROIs if tracking becomes inaccurate.
5. Crop and mask outside regions so unrelated objects are ignored.
6. Render visible bounding boxes and tracking confidence overlays.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from video_processor import REFERENCE_IMAGES_DIR, ExtractedFrame, ensure_directories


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

    def to_dict(self) -> Dict[str, Any]:
        """Serialize ROI to a JSON-compatible dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TreeROI":
        """Deserialize ROI from a dictionary."""
        return cls(
            x=int(data["x"]),
            y=int(data["y"]),
            w=int(data["w"]),
            h=int(data["h"]),
            selection_mode=str(data.get("selection_mode", "manual")),
        )


@dataclass
class TrackedFrameROI:
    """Tracked bounding box and confidence for a single extracted video frame."""

    frame_index: int
    timestamp_sec: float
    roi: TreeROI
    tracking_confidence: float
    shift_dx: int = 0
    shift_dy: int = 0
    is_low_confidence: bool = False
    was_manually_adjusted: bool = False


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

    sobel_x = np.abs(cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3))
    sobel_y = np.abs(cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3))
    vertical_edge_score = np.clip(sobel_x - 0.35 * sobel_y, 0.0, None)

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
    best_box: Optional[Tuple[int, int, int, int]] = None

    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if h < img_h * 0.20 or w < 8 or w > img_w * 0.65:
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
    """Crop the frame strictly to the clamped ROI so outside objects are ignored."""
    clamped = roi.clamp_to_frame(frame_bgr.shape)
    cropped = frame_bgr[
        clamped.y : clamped.y + clamped.h,
        clamped.x : clamped.x + clamped.w,
    ].copy()
    return cropped, clamped


def mask_outside_roi(
    frame_bgr: np.ndarray,
    roi: TreeROI,
    dim_alpha: float = 0.25,
) -> Tuple[np.ndarray, TreeROI]:
    """Return a frame copy where regions outside the selected ROI are dimmed or masked.

    Setting dim_alpha=0.0 blacks out unrelated objects completely; a small positive
    alpha (e.g. 0.25) keeps faint visual context while clearly isolating the tree.
    """
    clamped = roi.clamp_to_frame(frame_bgr.shape)
    alpha = float(np.clip(dim_alpha, 0.0, 1.0))
    if alpha <= 0.0:
        masked = np.zeros_like(frame_bgr)
    else:
        masked = (frame_bgr.astype(np.float32) * alpha).astype(np.uint8)

    masked[
        clamped.y : clamped.y + clamped.h,
        clamped.x : clamped.x + clamped.w,
    ] = frame_bgr[
        clamped.y : clamped.y + clamped.h,
        clamped.x : clamped.x + clamped.w,
    ]
    return masked, clamped


def draw_roi_overlay(
    frame_bgr: np.ndarray,
    roi: TreeROI,
    label: str = "Monitored Tree ROI",
    tracking_confidence: Optional[float] = None,
    dim_outside: bool = False,
    box_color: Tuple[int, int, int] = (46, 204, 113),
) -> np.ndarray:
    """Render an annotated frame showing the selected tree region bounding box."""
    if dim_outside:
        annotated, clamped = mask_outside_roi(frame_bgr, roi, dim_alpha=0.30)
    else:
        clamped = roi.clamp_to_frame(frame_bgr.shape)
        annotated = frame_bgr.copy()

    x, y, w, h = clamped.as_tuple()

    # Main rectangular ROI bounding box
    cv2.rectangle(annotated, (x, y), (x + w, y + h), box_color, 2, cv2.LINE_AA)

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
    color_accent = (0, 255, 160) if box_color == (46, 204, 113) else box_color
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
    conf_suffix = f" | Track: {tracking_confidence:.2f}" if tracking_confidence is not None else ""
    text = f"{label} ({w}x{h}px{conf_suffix})"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.52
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


def save_roi_config(
    roi: TreeROI,
    session_id: str,
    extra_meta: Optional[Dict[str, Any]] = None,
) -> Path:
    """Persist selected ROI coordinates and metadata to data/reference_images/."""
    ensure_directories()
    payload: Dict[str, Any] = {"roi": roi.to_dict()}
    if extra_meta:
        payload["metadata"] = extra_meta
    json_path = REFERENCE_IMAGES_DIR / f"{session_id}_roi.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return json_path


def load_roi_config(json_path: str | Path) -> TreeROI:
    """Load a previously saved TreeROI configuration from JSON."""
    payload = json.loads(Path(json_path).read_text(encoding="utf-8"))
    return TreeROI.from_dict(payload["roi"])


def save_reference_artifacts(
    frame_bgr: np.ndarray,
    roi: TreeROI,
    session_id: str,
) -> Tuple[str, str]:
    """Save the annotated reference frame, cropped ROI image, and ROI JSON config."""
    ensure_directories()
    annotated = draw_roi_overlay(frame_bgr, roi)
    cropped, clamped = crop_tree_roi(frame_bgr, roi)

    ref_path = REFERENCE_IMAGES_DIR / f"{session_id}_reference.png"
    roi_path = REFERENCE_IMAGES_DIR / f"{session_id}_roi.png"
    cv2.imwrite(str(ref_path), annotated)
    cv2.imwrite(str(roi_path), cropped)
    save_roi_config(clamped, session_id=session_id)
    return str(ref_path), str(roi_path)


class TreeSelector:
    """Manages single-tree ROI selection, lightweight template tracking, and adjustment."""

    def __init__(
        self,
        min_tracking_confidence: float = 0.50,
        search_margin_x_ratio: float = 0.35,
        search_margin_y_ratio: float = 0.20,
    ) -> None:
        self.min_tracking_confidence = float(min_tracking_confidence)
        self.search_margin_x_ratio = float(search_margin_x_ratio)
        self.search_margin_y_ratio = float(search_margin_y_ratio)

    def propose_roi(self, frame_bgr: np.ndarray) -> TreeROI:
        """Auto-detect a candidate bounding box for the primary tree trunk."""
        return auto_detect_tree_roi(frame_bgr)

    @staticmethod
    def _to_tracking_gray(image_bgr: np.ndarray) -> np.ndarray:
        """Convert BGR image to lightly blurred grayscale for stable matching."""
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        return cv2.GaussianBlur(gray, (3, 3), 0)

    def _match_roi_in_frame(
        self,
        frame_gray: np.ndarray,
        template_gray: np.ndarray,
        prev_roi: TreeROI,
        inset_x: int,
        inset_y: int,
    ) -> Tuple[TreeROI, float]:
        """Search locally around prev_roi using normalized cross-correlation."""
        img_h, img_w = frame_gray.shape[:2]
        tpl_h, tpl_w = template_gray.shape[:2]

        margin_x = max(24, int(round(prev_roi.w * self.search_margin_x_ratio)))
        margin_y = max(16, int(round(prev_roi.h * self.search_margin_y_ratio)))

        sx1 = max(0, prev_roi.x + inset_x - margin_x)
        sy1 = max(0, prev_roi.y + inset_y - margin_y)
        sx2 = min(img_w, prev_roi.x + inset_x + tpl_w + margin_x)
        sy2 = min(img_h, prev_roi.y + inset_y + tpl_h + margin_y)

        search_patch = frame_gray[sy1:sy2, sx1:sx2]
        if search_patch.shape[0] < tpl_h or search_patch.shape[1] < tpl_w:
            return prev_roi, 0.0

        # Downscale large patches slightly for fast laptop CPU performance
        scale = 1.0
        if max(tpl_w, tpl_h) > 220:
            scale = 220.0 / float(max(tpl_w, tpl_h))
            sw = max(16, int(round(search_patch.shape[1] * scale)))
            sh = max(16, int(round(search_patch.shape[0] * scale)))
            tw = max(12, int(round(tpl_w * scale)))
            th = max(12, int(round(tpl_h * scale)))
            if sw >= tw and sh >= th:
                search_in = cv2.resize(search_patch, (sw, sh), interpolation=cv2.INTER_AREA)
                tpl_in = cv2.resize(template_gray, (tw, th), interpolation=cv2.INTER_AREA)
            else:
                scale = 1.0
                search_in = search_patch
                tpl_in = template_gray
        else:
            search_in = search_patch
            tpl_in = template_gray

        res = cv2.matchTemplate(search_in, tpl_in, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        conf = float(np.clip(max_val, 0.0, 1.0))

        if conf < self.min_tracking_confidence:
            return prev_roi, round(conf, 3)

        matched_x = sx1 + int(round(max_loc[0] / scale)) - inset_x
        matched_y = sy1 + int(round(max_loc[1] / scale)) - inset_y

        tracked = TreeROI(
            x=matched_x,
            y=matched_y,
            w=prev_roi.w,
            h=prev_roi.h,
            selection_mode="tracked",
        ).clamp_to_frame(frame_gray.shape)
        return tracked, round(conf, 3)

    def track_across_frames(
        self,
        frames: List[ExtractedFrame],
        initial_roi: TreeROI,
        reference_frame_bgr: Optional[np.ndarray] = None,
        tracking_mode: str = "template",
        start_pos: int = 0,
        existing_tracked: Optional[List[TrackedFrameROI]] = None,
    ) -> List[TrackedFrameROI]:
        """Track the selected tree trunk ROI across extracted frames.

        Args:
            frames: Ordered list of ExtractedFrame objects.
            initial_roi: Selected ROI (or adjusted ROI at start_pos).
            reference_frame_bgr: Optional reference frame from which initial_roi was drawn.
            tracking_mode: 'template' for OpenCV local template tracking, or 'fixed'
                to keep the ROI stationary across all frames.
            start_pos: Index in frames to start/re-anchor tracking from (useful after manual adjustment).
            existing_tracked: Prior TrackedFrameROI list when re-tracking from start_pos > 0.

        Returns:
            List of TrackedFrameROI aligned 1:1 with frames.
        """
        if not frames:
            return []

        start_pos = max(0, min(int(start_pos), len(frames) - 1))
        anchor_frame = (
            reference_frame_bgr
            if (reference_frame_bgr is not None and start_pos == 0)
            else frames[start_pos].frame_bgr
        )
        anchor_roi = initial_roi.clamp_to_frame(anchor_frame.shape)

        results: List[TrackedFrameROI] = []
        if start_pos > 0 and existing_tracked and len(existing_tracked) >= start_pos:
            results.extend(existing_tracked[:start_pos])

        if tracking_mode == "fixed":
            for pos in range(start_pos, len(frames)):
                ef = frames[pos]
                clamped = anchor_roi.clamp_to_frame(ef.frame_bgr.shape)
                results.append(
                    TrackedFrameROI(
                        frame_index=ef.frame_index,
                        timestamp_sec=ef.timestamp_sec,
                        roi=clamped,
                        tracking_confidence=1.0,
                        shift_dx=clamped.x - anchor_roi.x,
                        shift_dy=clamped.y - anchor_roi.y,
                        is_low_confidence=False,
                        was_manually_adjusted=(pos == start_pos and start_pos > 0),
                    )
                )
            return results

        # Extract an inset core template inside the ROI so background edges do not pollute matching
        anchor_gray = self._to_tracking_gray(anchor_frame)
        inset_x = min(max(4, int(anchor_roi.w * 0.12)), max(4, anchor_roi.w // 4))
        inset_y = min(max(4, int(anchor_roi.h * 0.12)), max(4, anchor_roi.h // 4))

        tpl_x1 = anchor_roi.x + inset_x
        tpl_y1 = anchor_roi.y + inset_y
        tpl_x2 = anchor_roi.x + anchor_roi.w - inset_x
        tpl_y2 = anchor_roi.y + anchor_roi.h - inset_y
        if tpl_x2 - tpl_x1 < 12 or tpl_y2 - tpl_y1 < 12:
            inset_x, inset_y = 0, 0
            tpl_x1, tpl_y1 = anchor_roi.x, anchor_roi.y
            tpl_x2, tpl_y2 = anchor_roi.x + anchor_roi.w, anchor_roi.y + anchor_roi.h

        template_gray = anchor_gray[tpl_y1:tpl_y2, tpl_x1:tpl_x2]
        prev_roi = anchor_roi

        for pos in range(start_pos, len(frames)):
            ef = frames[pos]
            frame_gray = self._to_tracking_gray(ef.frame_bgr)

            if pos == start_pos and start_pos > 0:
                tracked_roi = anchor_roi.clamp_to_frame(ef.frame_bgr.shape)
                conf = 1.0
                manual_flag = True
            else:
                tracked_roi, conf = self._match_roi_in_frame(
                    frame_gray=frame_gray,
                    template_gray=template_gray,
                    prev_roi=prev_roi,
                    inset_x=inset_x,
                    inset_y=inset_y,
                )
                manual_flag = False

            prev_roi = tracked_roi
            results.append(
                TrackedFrameROI(
                    frame_index=ef.frame_index,
                    timestamp_sec=ef.timestamp_sec,
                    roi=tracked_roi,
                    tracking_confidence=conf,
                    shift_dx=tracked_roi.x - anchor_roi.x,
                    shift_dy=tracked_roi.y - anchor_roi.y,
                    is_low_confidence=(conf < self.min_tracking_confidence),
                    was_manually_adjusted=manual_flag,
                )
            )

        return results

    @staticmethod
    def adjust_single_frame_roi(
        tracked_list: List[TrackedFrameROI],
        pos: int,
        adjusted_roi: TreeROI,
        frame_shape: Tuple[int, ...],
        anchor_roi: Optional[TreeROI] = None,
    ) -> List[TrackedFrameROI]:
        """Override the tracked ROI for a single frame when manual correction is needed."""
        if not (0 <= pos < len(tracked_list)):
            raise IndexError(f"Frame position {pos} out of range.")

        updated = list(tracked_list)
        clamped = TreeROI(
            x=adjusted_roi.x,
            y=adjusted_roi.y,
            w=adjusted_roi.w,
            h=adjusted_roi.h,
            selection_mode="manual_adjusted",
        ).clamp_to_frame(frame_shape)

        base_roi = anchor_roi or updated[0].roi
        cur = updated[pos]
        updated[pos] = TrackedFrameROI(
            frame_index=cur.frame_index,
            timestamp_sec=cur.timestamp_sec,
            roi=clamped,
            tracking_confidence=1.0,
            shift_dx=clamped.x - base_roi.x,
            shift_dy=clamped.y - base_roi.y,
            is_low_confidence=False,
            was_manually_adjusted=True,
        )
        return updated

"""Video ingestion, validation, metadata inspection, and frame extraction module.

Implements the complete video processing pipeline for the Single Tree
Structural Change Monitoring System:
1. Accepts and validates user-uploaded videos (MP4, AVI, MOV).
2. Reads stream properties (FPS, duration, width, height, total frames, codec).
3. Extracts frames at configurable time intervals (default: every 2.0 seconds).
4. Reports real-time progress via callback for UI progress bars.
5. Preserves original video timestamps for each extracted frame.
6. Resizes oversized frames while preserving aspect ratio.
7. Saves extracted frames to data/processed_frames/<session_id>/ for analysis.
8. Gracefully handles invalid, corrupted, or unsupported video files.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import cv2
import numpy as np

# Resolve paths relative to the Tree_Monitoring project root
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
UPLOADED_VIDEOS_DIR = DATA_DIR / "uploaded_videos"
PROCESSED_FRAMES_DIR = DATA_DIR / "processed_frames"
REFERENCE_IMAGES_DIR = DATA_DIR / "reference_images"
RESULTS_DIR = PROJECT_ROOT / "results"

SUPPORTED_EXTENSIONS = {".mp4", ".avi", ".mov"}
DEFAULT_SAMPLE_INTERVAL_SEC = 2.0
DEFAULT_MAX_DIMENSION = 1280


class VideoProcessingError(ValueError):
    """Base exception for video validation, decoding, and extraction errors."""


class UnsupportedVideoError(VideoProcessingError):
    """Raised when the uploaded file format or extension is not supported."""


class CorruptedVideoError(VideoProcessingError):
    """Raised when a video file is empty, unreadable, or contains no valid frames."""


@dataclass
class VideoMetadata:
    """Structured metadata describing an uploaded or local video file."""

    filename: str
    filepath: str
    extension: str
    width: int
    height: int
    fps: float
    total_frames: int
    duration_sec: float
    file_size_mb: float
    codec: str

    @property
    def resolution(self) -> str:
        """Return human-readable resolution string."""
        return f"{self.width}x{self.height}"

    @property
    def duration_formatted(self) -> str:
        """Return duration formatted as MM:SS.ss."""
        return format_timestamp(self.duration_sec)


@dataclass
class ExtractedFrame:
    """Represents a single sampled video frame, its timestamp, and saved file."""

    frame_index: int
    timestamp_sec: float
    image_path: str
    frame_bgr: np.ndarray
    width: int = 0
    height: int = 0
    timestamp_label: str = ""

    def __post_init__(self) -> None:
        if (self.width <= 0 or self.height <= 0) and self.frame_bgr is not None:
            self.height, self.width = self.frame_bgr.shape[:2]
        if not self.timestamp_label:
            self.timestamp_label = format_timestamp(self.timestamp_sec)


@dataclass
class VideoProcessingResult:
    """Output bundle returned after extracting frames from a video."""

    metadata: VideoMetadata
    frames: List[ExtractedFrame]
    output_dir: str
    interval_sec: float
    resized: bool
    warnings: List[str] = field(default_factory=list)


def format_timestamp(seconds: float) -> str:
    """Format a non-negative timestamp in seconds into MM:SS.ss (or HH:MM:SS.ss)."""
    sec = max(0.0, float(seconds))
    hours = int(sec // 3600)
    minutes = int((sec % 3600) // 60)
    rem_sec = sec % 60.0
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{rem_sec:05.2f}"
    return f"{minutes:02d}:{rem_sec:05.2f}"


def ensure_directories() -> None:
    """Create all required project data and output directories if missing."""
    for directory in (
        DATA_DIR,
        UPLOADED_VIDEOS_DIR,
        PROCESSED_FRAMES_DIR,
        REFERENCE_IMAGES_DIR,
        RESULTS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def validate_video_extension(filename: str) -> bool:
    """Return True if the filename has a supported video extension."""
    return Path(filename).suffix.lower() in SUPPORTED_EXTENSIONS


def sanitize_filename(filename: str) -> str:
    """Sanitize a filename while preserving its extension."""
    path = Path(filename)
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", path.stem).strip("_")
    stem = stem or "tree_video"
    ext = path.suffix.lower()
    return f"{stem}{ext}"


def _decode_fourcc(fourcc_int: int) -> str:
    """Convert an OpenCV integer FOURCC code into a readable 4-char string."""
    if fourcc_int <= 0:
        return "UNKNOWN"
    chars = [chr((fourcc_int >> (8 * i)) & 0xFF) for i in range(4)]
    decoded = "".join(c if 32 <= ord(c) <= 126 else "?" for c in chars).strip()
    return decoded or "UNKNOWN"


def resize_keep_aspect(
    image: np.ndarray,
    max_dim: int = DEFAULT_MAX_DIMENSION,
) -> np.ndarray:
    """Resize an image proportionally so its largest side is at most max_dim."""
    if max_dim <= 0:
        return image
    h, w = image.shape[:2]
    largest = max(h, w)
    if largest <= max_dim:
        return image
    scale = max_dim / float(largest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)


class VideoProcessor:
    """End-to-end handler for uploaded video validation, metadata, and frame extraction."""

    def __init__(
        self,
        upload_dir: Optional[Path] = None,
        frames_dir: Optional[Path] = None,
        default_max_dimension: Optional[int] = DEFAULT_MAX_DIMENSION,
    ) -> None:
        ensure_directories()
        self.upload_dir = Path(upload_dir) if upload_dir else UPLOADED_VIDEOS_DIR
        self.frames_dir = Path(frames_dir) if frames_dir else PROCESSED_FRAMES_DIR
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        self.default_max_dimension = default_max_dimension

    def accept_uploaded_video(
        self,
        file_bytes: bytes,
        original_filename: str,
        session_id: Optional[str] = None,
    ) -> Tuple[Path, VideoMetadata]:
        """Validate an uploaded video, save it to disk, and read its properties.

        Deletes the saved file automatically if stream validation fails so
        corrupted uploads do not accumulate in data/uploaded_videos/.
        """
        if not original_filename:
            raise UnsupportedVideoError("No video filename was provided.")

        if not validate_video_extension(original_filename):
            ext = Path(original_filename).suffix or "<none>"
            raise UnsupportedVideoError(
                f"Unsupported video format '{ext}'. Please upload an MP4, AVI, or MOV file."
            )

        if not file_bytes or len(file_bytes) < 64:
            raise CorruptedVideoError(
                f"Uploaded video '{original_filename}' is empty or too small to be valid."
            )

        safe_name = sanitize_filename(original_filename)
        prefix = session_id or datetime.now().strftime("%Y%m%d_%H%M%S")
        dest_path = self.upload_dir / f"{prefix}_{safe_name}"
        dest_path.write_bytes(file_bytes)

        try:
            metadata = self.read_metadata(dest_path)
        except Exception:
            dest_path.unlink(missing_ok=True)
            raise

        return dest_path, metadata

    def read_metadata(self, video_path: str | Path) -> VideoMetadata:
        """Read FPS, duration, width, height, frame count, and codec using OpenCV."""
        path = Path(video_path)
        if not path.exists():
            raise FileNotFoundError(f"Video file not found: {path}")

        if not validate_video_extension(path.name):
            raise UnsupportedVideoError(
                f"Unsupported video format '{path.suffix}'. Allowed: MP4, AVI, MOV."
            )

        if path.stat().st_size == 0:
            raise CorruptedVideoError(f"Video file '{path.name}' is 0 bytes (empty).")

        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            cap.release()
            raise CorruptedVideoError(
                f"Unable to open '{path.name}'. The file may be corrupted or use an unsupported codec."
            )

        try:
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = float(cap.get(cv2.CAP_PROP_FPS))
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fourcc_raw = int(cap.get(cv2.CAP_PROP_FOURCC))

            # Verify at least one frame actually decodes
            ret, first_frame = cap.read()
            if not ret or first_frame is None or first_frame.size == 0:
                raise CorruptedVideoError(
                    f"Video '{path.name}' could not decode an initial frame (corrupted stream)."
                )

            if width <= 0 or height <= 0:
                height, width = first_frame.shape[:2]

            # Fallback frame counting when container header omits frame count
            if total_frames <= 0:
                count = 1
                while True:
                    ok, _ = cap.read()
                    if not ok:
                        break
                    count += 1
                total_frames = count

            if width <= 0 or height <= 0 or total_frames <= 0:
                raise CorruptedVideoError(
                    f"Video '{path.name}' reported invalid dimensions ({width}x{height}) or zero frames."
                )

            if fps <= 0 or np.isnan(fps) or np.isinf(fps):
                fps = 30.0

            duration_sec = total_frames / fps
            file_size_mb = path.stat().st_size / (1024 * 1024)

            return VideoMetadata(
                filename=path.name,
                filepath=str(path),
                extension=path.suffix.lower(),
                width=width,
                height=height,
                fps=round(fps, 3),
                total_frames=total_frames,
                duration_sec=round(duration_sec, 3),
                file_size_mb=round(file_size_mb, 3),
                codec=_decode_fourcc(fourcc_raw),
            )
        finally:
            cap.release()

    def extract_frames(
        self,
        video_path: str | Path,
        session_id: str,
        interval_sec: float = DEFAULT_SAMPLE_INTERVAL_SEC,
        max_frames: int = 120,
        max_dimension: Optional[int] = None,
        progress_callback: Optional[Callable[[float, str], None]] = None,
    ) -> VideoProcessingResult:
        """Extract and save frames at a configurable time interval.

        Args:
            video_path: Path to the validated video file.
            session_id: Subfolder name under data/processed_frames/.
            interval_sec: Sampling interval in seconds (default: 2.0s).
            max_frames: Upper bound on extracted frames to protect memory/UI.
            max_dimension: Max width/height in pixels (None uses default; 0 disables resizing).
            progress_callback: Optional callback receiving (progress_0_to_1, status_message).

        Returns:
            VideoProcessingResult containing metadata, saved ExtractedFrame objects, and warnings.
        """
        if interval_sec <= 0:
            raise ValueError("Sampling interval must be greater than 0 seconds.")

        metadata = self.read_metadata(video_path)
        target_max_dim = self.default_max_dimension if max_dimension is None else max_dimension

        session_dir = self.frames_dir / session_id
        session_dir.mkdir(parents=True, exist_ok=True)

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            cap.release()
            raise CorruptedVideoError(f"Failed to reopen '{metadata.filename}' for extraction.")

        fps = metadata.fps if metadata.fps > 0 else 30.0
        step_frames = max(1, int(round(interval_sec * fps)))
        target_indices = list(range(0, metadata.total_frames, step_frames))

        # Include final frame if it adds meaningful trailing coverage (> 0.25 * interval)
        last_idx = metadata.total_frames - 1
        if target_indices and target_indices[-1] != last_idx:
            trailing_sec = (last_idx - target_indices[-1]) / fps
            if trailing_sec >= min(0.5, interval_sec * 0.25):
                target_indices.append(last_idx)

        if len(target_indices) > max_frames > 1:
            picked = np.linspace(0, len(target_indices) - 1, num=max_frames, dtype=int)
            target_indices = [target_indices[i] for i in sorted(set(picked.tolist()))]

        target_set = set(target_indices)
        total_targets = max(1, len(target_indices))
        last_target = target_indices[-1] if target_indices else 0

        extracted: List[ExtractedFrame] = []
        warnings_list: List[str] = []
        resized_any = False
        prev_ts = -1.0

        try:
            frame_idx = 0
            while frame_idx <= last_target:
                ret, frame = cap.read()
                if not ret or frame is None or frame.size == 0:
                    if frame_idx < metadata.total_frames - 1:
                        warnings_list.append(
                            f"Stream ended early or encountered corrupted frame at index {frame_idx}."
                        )
                    break

                if frame_idx in target_set:
                    # Preserve original stream timestamp if valid & monotonic, else index/fps
                    pos_msec = float(cap.get(cv2.CAP_PROP_POS_MSEC))
                    calc_ts = frame_idx / fps
                    if frame_idx == 0:
                        ts_sec = 0.0 if pos_msec <= 0 else pos_msec / 1000.0
                    elif pos_msec > 0 and (pos_msec / 1000.0) > prev_ts:
                        ts_sec = pos_msec / 1000.0
                    else:
                        ts_sec = calc_ts
                    ts_sec = round(ts_sec, 3)
                    prev_ts = ts_sec

                    orig_h, orig_w = frame.shape[:2]
                    if target_max_dim and target_max_dim > 0:
                        processed_frame = resize_keep_aspect(frame, max_dim=target_max_dim)
                        if processed_frame.shape[:2] != (orig_h, orig_w):
                            resized_any = True
                    else:
                        processed_frame = frame

                    out_path = session_dir / f"frame_{frame_idx:05d}.png"
                    if not cv2.imwrite(str(out_path), processed_frame):
                        warnings_list.append(f"Failed to write frame {frame_idx} to disk.")
                    else:
                        ef = ExtractedFrame(
                            frame_index=frame_idx,
                            timestamp_sec=ts_sec,
                            image_path=str(out_path),
                            frame_bgr=processed_frame,
                        )
                        extracted.append(ef)

                    if progress_callback is not None:
                        pct = min(1.0, len(extracted) / total_targets)
                        progress_callback(
                            pct,
                            f"Extracted frame {len(extracted)}/{total_targets} (t={ef.timestamp_label})...",
                        )

                frame_idx += 1

            if progress_callback is not None:
                progress_callback(1.0, f"Completed extraction of {len(extracted)} frames.")
        finally:
            cap.release()

        if not extracted:
            raise CorruptedVideoError(
                f"No valid frames could be extracted from '{metadata.filename}'."
            )

        return VideoProcessingResult(
            metadata=metadata,
            frames=extracted,
            output_dir=str(session_dir),
            interval_sec=interval_sec,
            resized=resized_any,
            warnings=warnings_list,
        )


# ---------------------------------------------------------------------------
# Module-level convenience wrappers
# ---------------------------------------------------------------------------
def save_uploaded_video(
    file_bytes: bytes,
    original_filename: str,
    session_id: Optional[str] = None,
) -> Path:
    """Validate and save uploaded video bytes into data/uploaded_videos/."""
    processor = VideoProcessor()
    saved_path, _ = processor.accept_uploaded_video(
        file_bytes=file_bytes,
        original_filename=original_filename,
        session_id=session_id,
    )
    return saved_path


def extract_video_metadata(video_path: str | Path) -> VideoMetadata:
    """Inspect a video file with OpenCV and return its stream metadata."""
    return VideoProcessor().read_metadata(video_path)


def get_reference_frame(
    video_path: str | Path,
    frame_index: int = 0,
    max_dim: Optional[int] = DEFAULT_MAX_DIMENSION,
) -> np.ndarray:
    """Read a single frame from a video file for ROI selection and preview."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise CorruptedVideoError(f"Could not open video: {video_path}")

    try:
        if frame_index > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ret, frame = cap.read()
        if not ret or frame is None or frame.size == 0:
            raise CorruptedVideoError(f"Failed to read frame {frame_index} from {video_path}")

        if max_dim is not None and max_dim > 0:
            frame = resize_keep_aspect(frame, max_dim=max_dim)
        return frame
    finally:
        cap.release()


def _render_synthetic_tree_video(
    output_path: Path,
    duration_sec: float,
    fps: int,
    width: int,
    height: int,
    angle_for_progress: Callable[[float], float],
) -> Path:
    """Shared synthetic tree video renderer driven by angle_for_progress(progress_0_to_1)."""
    ensure_directories()
    total_frames = max(2, int(round(duration_sec * fps)))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, float(fps), (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to initialize VideoWriter for {output_path}")

    bg = np.zeros((height, width, 3), dtype=np.uint8)
    horizon_y = int(height * 0.78)
    for y in range(horizon_y):
        t = y / max(1, horizon_y - 1)
        b = int(235 - 25 * t)
        g = int(195 + 25 * t)
        r = int(145 + 65 * t)
        bg[y, :] = (b, g, r)
    for y in range(horizon_y, height):
        t = (y - horizon_y) / max(1, height - horizon_y - 1)
        bg[y, :] = (int(45 - 10 * t), int(115 - 25 * t), int(55 - 10 * t))

    cv2.rectangle(bg, (65, horizon_y - 70), (77, horizon_y + 15), (90, 95, 105), -1)

    base_x = width // 2
    base_y = int(height * 0.84)
    trunk_length = int(height * 0.52)

    rng = np.random.default_rng(42)
    bark_offsets = rng.integers(-12, 13, size=(30, 3))

    try:
        for idx in range(total_frames):
            progress = idx / max(1, total_frames - 1)
            angle_deg = float(angle_for_progress(progress))
            angle_rad = np.deg2rad(angle_deg)

            frame = bg.copy()
            top_x = base_x + trunk_length * np.sin(angle_rad)
            top_y = base_y - trunk_length * np.cos(angle_rad)

            nx = np.cos(angle_rad)
            ny = np.sin(angle_rad)
            half_w_bot = 26.0
            half_w_top = 14.0

            pts = np.array(
                [
                    [base_x - half_w_bot * nx, base_y - half_w_bot * ny],
                    [base_x + half_w_bot * nx, base_y + half_w_bot * ny],
                    [top_x + half_w_top * nx, top_y + half_w_top * ny],
                    [top_x - half_w_top * nx, top_y - half_w_top * ny],
                ],
                dtype=np.int32,
            )
            cv2.fillPoly(frame, [pts], (42, 62, 92))
            cv2.polylines(frame, [pts], True, (28, 42, 65), 2, lineType=cv2.LINE_AA)

            for k in range(8):
                frac = 0.1 + 0.8 * (k / 8.0)
                cx = base_x + frac * (top_x - base_x) + bark_offsets[k, 0] * 0.35
                cy = base_y + frac * (top_y - base_y)
                dx = int(18 * np.sin(angle_rad))
                dy = int(-18 * np.cos(angle_rad))
                cv2.line(
                    frame,
                    (int(cx), int(cy)),
                    (int(cx + dx), int(cy + dy)),
                    (30, 46, 72),
                    2,
                    lineType=cv2.LINE_AA,
                )

            canopy_centers = [
                (int(top_x), int(top_y - 38), 68),
                (int(top_x - 45), int(top_y - 12), 52),
                (int(top_x + 48), int(top_y - 10), 50),
                (int(top_x - 20), int(top_y - 68), 46),
                (int(top_x + 24), int(top_y - 64), 44),
            ]
            for cx, cy, rad in canopy_centers:
                cv2.circle(frame, (cx, cy), rad, (42, 128, 52), -1, lineType=cv2.LINE_AA)
                cv2.circle(
                    frame,
                    (cx - 6, cy - 6),
                    int(rad * 0.72),
                    (56, 152, 68),
                    -1,
                    lineType=cv2.LINE_AA,
                )

            writer.write(frame)
    finally:
        writer.release()

    return output_path


def create_sample_tree_video(
    output_path: Optional[str | Path] = None,
    duration_sec: float = 8.0,
    fps: int = 15,
    width: int = 800,
    height: int = 600,
    initial_angle_deg: float = 0.5,
    max_additional_lean_deg: float = 4.6,
) -> Path:
    """Generate a synthetic progressive-lean tree video for demonstration and QA."""
    ensure_directories()
    dest = Path(output_path) if output_path else (UPLOADED_VIDEOS_DIR / "sample_tree_inclination_demo.mp4")

    def _lean_curve(p: float) -> float:
        sway = 0.35 * np.sin(2.0 * np.pi * p * 2.5)
        return initial_angle_deg + max_additional_lean_deg * (p ** 1.15) + sway

    return _render_synthetic_tree_video(dest, duration_sec, fps, width, height, _lean_curve)


def create_sample_storm_recovery_video(
    output_path: Optional[str | Path] = None,
    duration_sec: float = 10.0,
    fps: int = 15,
    width: int = 800,
    height: int = 600,
    initial_angle_deg: float = 0.5,
    peak_gust_bending_deg: float = 6.0,
    residual_deg: float = 0.2,
) -> Path:
    """Generate a synthetic storm-gust bending and elastic recovery tree video."""
    ensure_directories()
    dest = Path(output_path) if output_path else (UPLOADED_VIDEOS_DIR / "sample_storm_recovery_demo.mp4")

    def _gust_recovery_curve(p: float) -> float:
        # Smooth bell-shaped wind gust peaking at p=0.45 and recovering afterward
        gust = peak_gust_bending_deg * float(np.exp(-((p - 0.45) / 0.18) ** 2))
        residual = residual_deg * float(1.0 / (1.0 + np.exp(-(p - 0.55) * 10.0)))
        return initial_angle_deg + gust + residual

    return _render_synthetic_tree_video(dest, duration_sec, fps, width, height, _gust_recovery_curve)

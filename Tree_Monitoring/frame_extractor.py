"""Video frame extraction utilities for structural tree monitoring.

Provides FrameExtractor around VideoProcessor so frames can be sampled at a
configurable time interval (default: every 2.0 seconds) while preserving
original timestamps, aspect-ratio-safe resizing, and disk persistence.
"""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Callable, List, Optional

import numpy as np

from video_processor import (
    DEFAULT_MAX_DIMENSION,
    DEFAULT_SAMPLE_INTERVAL_SEC,
    PROCESSED_FRAMES_DIR,
    ExtractedFrame,
    VideoProcessor,
    ensure_directories,
)


class FrameExtractor:
    """Extracts evenly sampled frames from a video stream."""

    def __init__(self, output_base_dir: Optional[Path] = None) -> None:
        ensure_directories()
        self.output_base_dir = Path(output_base_dir) if output_base_dir else PROCESSED_FRAMES_DIR
        self._processor = VideoProcessor(
            frames_dir=self.output_base_dir,
            default_max_dimension=DEFAULT_MAX_DIMENSION,
        )

    def compute_sample_indices(
        self,
        total_frames: int,
        fps: float,
        sample_interval_sec: float = DEFAULT_SAMPLE_INTERVAL_SEC,
        max_frames: int = 60,
    ) -> List[int]:
        """Compute sorted unique frame indices to sample from the video."""
        if total_frames <= 0:
            return []

        fps = fps if fps > 0 else 30.0
        step = max(1, int(round(sample_interval_sec * fps)))
        indices = list(range(0, total_frames, step))

        if indices and indices[-1] != total_frames - 1:
            trailing_sec = (total_frames - 1 - indices[-1]) / fps
            if trailing_sec >= min(0.5, sample_interval_sec * 0.25):
                indices.append(total_frames - 1)

        if len(indices) > max_frames > 1:
            selected = np.linspace(0, len(indices) - 1, num=max_frames, dtype=int)
            indices = [indices[i] for i in sorted(set(selected.tolist()))]

        return indices

    def extract_frames(
        self,
        video_path: str | Path,
        session_id: str,
        sample_interval_sec: float = DEFAULT_SAMPLE_INTERVAL_SEC,
        max_frames: int = 60,
        resize_max_dim: Optional[int] = DEFAULT_MAX_DIMENSION,
        progress_callback: Optional[Callable[..., None]] = None,
    ) -> List[ExtractedFrame]:
        """Extract sampled frames from video_path and save them as PNGs."""
        wrapped_cb: Optional[Callable[[float, str], None]] = None
        if progress_callback is not None:
            sig = inspect.signature(progress_callback)
            if len(sig.parameters) == 1:
                wrapped_cb = lambda pct, _msg: progress_callback(pct)
            else:
                wrapped_cb = progress_callback

        max_dim_arg = 0 if resize_max_dim is None else resize_max_dim
        result = self._processor.extract_frames(
            video_path=video_path,
            session_id=session_id,
            interval_sec=sample_interval_sec,
            max_frames=max_frames,
            max_dimension=max_dim_arg,
            progress_callback=wrapped_cb,
        )
        return result.frames

"""Single Tree Structural Change Monitoring System - Streamlit Dashboard.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import inspect
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from change_detector import ChangeDetector, ChangeThresholds
from database import (
    delete_session,
    get_all_sessions,
    get_session_by_id,
    get_session_measurements,
    init_db,
    save_monitoring_session,
)
from inclination_detector import InclinationDetector
from movement_analyzer import MovementAnalyzer
from report_generator import (
    export_measurements_csv,
    generate_analysis_charts,
    generate_text_report,
)
from tree_selector import (
    TreeROI,
    auto_detect_tree_roi,
    crop_tree_roi,
    draw_roi_overlay,
    get_default_roi,
    save_reference_artifacts,
)
from video_processor import (
    CorruptedVideoError,
    DEFAULT_SAMPLE_INTERVAL_SEC,
    UnsupportedVideoError,
    VideoProcessingError,
    VideoProcessor,
    create_sample_tree_video,
    ensure_directories,
    extract_video_metadata,
    get_reference_frame,
)

# ---------------------------------------------------------------------------
# Page Configuration & Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Single Tree Structural Change Monitoring System",
    page_icon="🌲",
    layout="wide",
    initial_sidebar_state="expanded",
)

ensure_directories()
init_db()

# Compatibility helper for Streamlit >=1.49 (width='stretch') vs >=1.32 (use_container_width=True)
_SUPPORTS_WIDTH_STRETCH = "width" in inspect.signature(st.image).parameters
STRETCH_IMG_KW: Dict[str, Any] = (
    {"width": "stretch"} if _SUPPORTS_WIDTH_STRETCH else {"use_container_width": True}
)
STRETCH_DF_KW: Dict[str, Any] = (
    {"width": "stretch"}
    if "width" in inspect.signature(st.dataframe).parameters
    else {"use_container_width": True}
)


def _inject_custom_css() -> None:
    """Apply clean dashboard styling for status badges and metric cards."""
    st.markdown(
        """
        <style>
        .main-header {
            padding: 0.75rem 1.1rem;
            border-radius: 10px;
            background: linear-gradient(135deg, #13382c 0%, #1f5c47 100%);
            color: #ffffff;
            margin-bottom: 1rem;
        }
        .main-header h1 {
            margin: 0;
            font-size: 1.65rem;
            font-weight: 700;
        }
        .main-header p {
            margin: 0.25rem 0 0 0;
            font-size: 0.92rem;
            color: #d7efe5;
        }
        .status-banner {
            padding: 0.85rem 1.1rem;
            border-radius: 8px;
            font-weight: 600;
            margin-bottom: 1rem;
            border-left: 6px solid;
        }
        .status-NORMAL {
            background-color: #eafaf1;
            border-color: #27ae60;
            color: #145a32;
        }
        .status-WARNING {
            background-color: #fef5e7;
            border-color: #f39c12;
            color: #7e5109;
        }
        .status-CRITICAL {
            background-color: #fdedec;
            border-color: #e74c3c;
            color: #78281f;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _bgr_to_rgb(image_bgr: np.ndarray) -> np.ndarray:
    """Convert OpenCV BGR image array to RGB for Streamlit display."""
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def _init_session_state() -> None:
    """Initialize required keys in Streamlit session_state."""
    defaults = {
        "active_video_signature": None,
        "video_path": None,
        "video_metadata": None,
        "reference_frame_bgr": None,
        "roi_x": 0,
        "roi_y": 0,
        "roi_w": 200,
        "roi_h": 300,
        "roi_mode": "auto",
        "extracted_result": None,
        "extracted_signature": None,
        "analysis_result": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _apply_roi_to_state(roi: TreeROI) -> None:
    """Store a TreeROI object into Streamlit widget state keys."""
    st.session_state["roi_x"] = int(roi.x)
    st.session_state["roi_y"] = int(roi.y)
    st.session_state["roi_w"] = int(roi.w)
    st.session_state["roi_h"] = int(roi.h)
    st.session_state["roi_mode"] = roi.selection_mode


def _load_video_into_state(video_path: Path, signature: str) -> None:
    """Extract metadata, grab reference frame, and auto-propose tree ROI."""
    metadata = extract_video_metadata(video_path)
    ref_frame = get_reference_frame(video_path, frame_index=0, max_dim=1280)
    proposed_roi = auto_detect_tree_roi(ref_frame)

    st.session_state["active_video_signature"] = signature
    st.session_state["video_path"] = str(video_path)
    st.session_state["video_metadata"] = metadata
    st.session_state["reference_frame_bgr"] = ref_frame
    st.session_state["extracted_result"] = None
    st.session_state["extracted_signature"] = None
    st.session_state["analysis_result"] = None
    _apply_roi_to_state(proposed_roi)


def _extract_frames_with_progress(
    video_path: Path,
    session_id: str,
    sample_interval_sec: float,
    max_frames: int,
    max_dimension: int,
    progress_bar: Any,
    progress_range: tuple[float, float] = (0.0, 1.0),
) -> Any:
    """Run VideoProcessor.extract_frames while updating a Streamlit progress bar."""
    processor = VideoProcessor(default_max_dimension=max_dimension)
    p_start, p_end = progress_range

    def _on_progress(pct: float, message: str) -> None:
        scaled = p_start + (p_end - p_start) * pct
        progress_bar.progress(min(1.0, max(0.0, scaled)), text=message)

    return processor.extract_frames(
        video_path=video_path,
        session_id=session_id,
        interval_sec=sample_interval_sec,
        max_frames=max_frames,
        max_dimension=max_dimension,
        progress_callback=_on_progress,
    )


def _run_monitoring_pipeline(
    tree_label: str,
    sample_interval_sec: float,
    max_frames: int,
    max_dimension: int,
    detection_method: str,
    smoothing_window: int,
    thresholds: ChangeThresholds,
) -> Dict[str, Any]:
    """Execute frame extraction, inclination detection, movement & change analysis, and DB save."""
    video_path = Path(st.session_state["video_path"])
    metadata = st.session_state["video_metadata"]
    ref_frame = st.session_state["reference_frame_bgr"]

    roi = TreeROI(
        x=st.session_state["roi_x"],
        y=st.session_state["roi_y"],
        w=st.session_state["roi_w"],
        h=st.session_state["roi_h"],
        selection_mode=st.session_state["roi_mode"],
    ).clamp_to_frame(ref_frame.shape)

    session_uid = datetime.now().strftime("tree_%Y%m%d_%H%M%S")
    progress_bar = st.progress(0.0, text="Initializing structural monitoring pipeline...")

    # 1. Save reference ROI images
    ref_overlay_path, roi_crop_path = save_reference_artifacts(ref_frame, roi, session_uid)

    # 2. Extract frames (reuse preview extraction if parameters match, else extract fresh)
    extract_sig = f"{video_path}:{sample_interval_sec}:{max_frames}:{max_dimension}"
    cached_res = st.session_state.get("extracted_result")
    if cached_res is not None and st.session_state.get("extracted_signature") == extract_sig:
        extracted_frames = cached_res.frames
        progress_bar.progress(0.40, text=f"Reusing {len(extracted_frames)} extracted frames...")
    else:
        progress_bar.progress(0.05, text="Extracting sampled video frames...")
        proc_result = _extract_frames_with_progress(
            video_path=video_path,
            session_id=session_uid,
            sample_interval_sec=sample_interval_sec,
            max_frames=max_frames,
            max_dimension=max_dimension,
            progress_bar=progress_bar,
            progress_range=(0.05, 0.40),
        )
        st.session_state["extracted_result"] = proc_result
        st.session_state["extracted_signature"] = extract_sig
        extracted_frames = proc_result.frames

    # 3. Detect trunk inclination frame-by-frame
    detector = InclinationDetector(method=detection_method)
    measurements = []
    total = len(extracted_frames)
    for idx, ef in enumerate(extracted_frames):
        m = detector.detect_frame(
            frame_bgr=ef.frame_bgr,
            roi=roi,
            frame_index=ef.frame_index,
            timestamp_sec=ef.timestamp_sec,
        )
        measurements.append(m)
        frac = (idx + 1) / max(1, total)
        progress_bar.progress(
            0.40 + 0.35 * frac,
            text=f"Measuring trunk inclination: frame {idx + 1}/{total}...",
        )

    # 4. Analyze temporal kinematics & evaluate structural changes
    progress_bar.progress(0.78, text="Analyzing structural movement and trends...")
    analyzer = MovementAnalyzer()
    df, summary = analyzer.analyze(
        measurements=measurements,
        baseline_frames=1,
        smoothing_window=smoothing_window,
    )

    change_detector = ChangeDetector()
    df, change_report = change_detector.evaluate(df, summary, thresholds=thresholds)

    # 5. Annotate frames with inclination centerline & telemetry
    annotated_frames: List[Dict[str, Any]] = []
    for ef, m, (_, row) in zip(extracted_frames, measurements, df.iterrows()):
        ann_bgr = detector.annotate_frame(
            frame_bgr=ef.frame_bgr,
            roi=roi,
            measurement=m,
            delta_angle_deg=float(row["delta_angle_deg"]),
            alert_level=str(row["alert_level"]),
        )
        annotated_frames.append(
            {
                "frame_index": ef.frame_index,
                "timestamp_sec": ef.timestamp_sec,
                "angle_deg": float(row["angle_deg"]),
                "delta_angle_deg": float(row["delta_angle_deg"]),
                "alert_level": str(row["alert_level"]),
                "confidence": float(row["confidence"]),
                "image_bgr": ann_bgr,
            }
        )

    # 6. Generate charts, CSV, and Markdown report
    progress_bar.progress(0.88, text="Generating Matplotlib charts and monitoring report...")
    fig, chart_path = generate_analysis_charts(
        df=df,
        summary=summary,
        change_report=change_report,
        thresholds=thresholds,
        session_uid=session_uid,
    )
    plt.close(fig)

    csv_path = export_measurements_csv(df=df, session_uid=session_uid)
    report_md, report_path = generate_text_report(
        session_uid=session_uid,
        tree_label=tree_label,
        metadata=metadata,
        roi=roi,
        summary=summary,
        change_report=change_report,
        thresholds=thresholds,
    )

    # 7. Store session & measurements in SQLite
    progress_bar.progress(0.95, text="Saving results to SQLite database...")
    db_session_id = save_monitoring_session(
        session_uid=session_uid,
        tree_label=tree_label,
        metadata=metadata,
        roi=roi,
        summary=summary,
        change_report=change_report,
        measurements_df=df,
        chart_path=str(chart_path),
        report_path=str(report_path),
        csv_path=str(csv_path),
    )

    progress_bar.progress(1.0, text="Analysis complete and saved to SQLite.")

    return {
        "db_session_id": db_session_id,
        "session_uid": session_uid,
        "tree_label": tree_label,
        "metadata": metadata,
        "roi": roi,
        "summary": summary,
        "change_report": change_report,
        "thresholds": thresholds,
        "df": df,
        "annotated_frames": annotated_frames,
        "chart_path": str(chart_path),
        "csv_path": str(csv_path),
        "report_path": str(report_path),
        "report_md": report_md,
        "ref_overlay_path": ref_overlay_path,
        "roi_crop_path": roi_crop_path,
    }


def _render_sidebar() -> Dict[str, Any]:
    """Render sidebar configuration controls and return parameter values."""
    with st.sidebar:
        st.header("Monitoring Settings")

        tree_label = st.text_input(
            "Tree Identifier",
            value="Specimen-Tree-01",
            help="Label stored in SQLite and monitoring reports.",
        ).strip() or "Specimen-Tree-01"

        st.subheader("Video Sampling & Vision")
        sample_interval_sec = st.slider(
            "Frame Sampling Interval (sec)",
            min_value=0.5,
            max_value=10.0,
            value=DEFAULT_SAMPLE_INTERVAL_SEC,
            step=0.5,
            help="Time interval between extracted frames (default: every 2.0 seconds).",
        )
        max_frames = st.slider(
            "Max Frames to Analyze",
            min_value=5,
            max_value=120,
            value=40,
            step=5,
        )
        max_dimension = st.selectbox(
            "Max Frame Dimension (Resize)",
            options=[640, 960, 1280, 1920, 0],
            index=2,
            format_func=lambda v: "Original (No Resize)" if v == 0 else f"{v} px (Preserve Aspect Ratio)",
            help="Downscales oversized frames proportionally to speed up processing.",
        )
        detection_method = st.selectbox(
            "Trunk Axis Detection Method",
            options=["auto", "silhouette", "hough"],
            index=0,
            help="'auto' combines adaptive silhouette centerline fitting with Hough edge fallback.",
        )
        smoothing_window = st.slider(
            "Trend Smoothing Window (frames)",
            min_value=1,
            max_value=7,
            value=3,
            step=2,
        )

        st.subheader("Structural Alert Thresholds")
        warning_deg = st.slider(
            "Warning Deviation (±deg)",
            min_value=0.5,
            max_value=10.0,
            value=1.5,
            step=0.25,
        )
        critical_deg = st.slider(
            "Critical Deviation (±deg)",
            min_value=1.0,
            max_value=15.0,
            value=3.5,
            step=0.25,
        )
        if critical_deg <= warning_deg:
            critical_deg = warning_deg + 0.5
            st.caption(f"Critical threshold adjusted to ±{critical_deg:.2f}° (> Warning).")

        rapid_velocity = st.slider(
            "Rapid Angular Velocity Alert (deg/s)",
            min_value=0.5,
            max_value=10.0,
            value=1.5,
            step=0.25,
        )

        st.divider()
        st.subheader("Demo / Quick Test")
        if st.button("Generate & Load Sample Video", help="Creates a synthetic leaning-tree MP4 to test the pipeline immediately."):
            sample_path = create_sample_tree_video()
            _load_video_into_state(sample_path, f"sample::{sample_path.stat().st_mtime}")
            st.success("Sample leaning-tree video loaded.")
            st.rerun()

    return {
        "tree_label": tree_label,
        "sample_interval_sec": sample_interval_sec,
        "max_frames": max_frames,
        "max_dimension": max_dimension,
        "detection_method": detection_method,
        "smoothing_window": smoothing_window,
        "thresholds": ChangeThresholds(
            warning_deg=warning_deg,
            critical_deg=critical_deg,
            rapid_velocity_deg_s=rapid_velocity,
        ),
    }


def _render_upload_and_roi_tab(settings: Dict[str, Any]) -> None:
    """Tab 1: Video upload, playback, metadata display, and single-tree ROI selection."""
    st.subheader("1. Upload Monitoring Video")
    uploaded_file = st.file_uploader(
        "Upload a tree monitoring video (MP4, AVI, MOV)",
        type=["mp4", "avi", "mov"],
        accept_multiple_files=False,
    )

    if uploaded_file is not None:
        signature = f"{uploaded_file.name}:{uploaded_file.size}"
        if st.session_state["active_video_signature"] != signature:
            try:
                processor = VideoProcessor()
                saved_path, _ = processor.accept_uploaded_video(
                    file_bytes=uploaded_file.getvalue(),
                    original_filename=uploaded_file.name,
                )
                _load_video_into_state(saved_path, signature)
            except (UnsupportedVideoError, CorruptedVideoError, VideoProcessingError) as exc:
                st.error(f"Invalid or unsupported video: {exc}")
                return
            except Exception as exc:
                st.error(f"Unexpected error reading uploaded video: {exc}")
                return

    if st.session_state["video_path"] is None:
        st.info(
            "Upload an **MP4**, **AVI**, or **MOV** video above, or click "
            "**Generate & Load Sample Video** in the sidebar to begin."
        )
        return

    video_path = Path(st.session_state["video_path"])
    metadata = st.session_state["video_metadata"]
    ref_frame = st.session_state["reference_frame_bgr"]

    col_video, col_meta = st.columns([1.35, 1.0], gap="large")
    with col_video:
        st.markdown("#### Uploaded Video Preview")
        st.video(str(video_path))
        if metadata.extension == ".avi":
            st.caption(
                "Note: Browser playback for AVI depends on codec support, while OpenCV frame extraction works natively."
            )

    with col_meta:
        st.markdown("#### Video Stream Metadata")
        m1, m2 = st.columns(2)
        m1.metric("Resolution", metadata.resolution)
        m2.metric("Frame Rate", f"{metadata.fps:.2f} FPS")
        m3, m4 = st.columns(2)
        m3.metric("Duration", f"{metadata.duration_sec:.2f} s")
        m4.metric("Total Frames", f"{metadata.total_frames}")
        m5, m6 = st.columns(2)
        m5.metric("Codec", metadata.codec)
        m6.metric("File Size", f"{metadata.file_size_mb:.2f} MB")
        st.caption(f"Stored at: `{video_path.name}`")

    st.divider()
    st.subheader("2. Extract Frames & Inspect Timestamps")
    extract_col1, extract_col2 = st.columns([1.2, 2.8])
    with extract_col1:
        if st.button("Extract Video Frames", help="Extract frames at the configured interval and save them to data/processed_frames/."):
            try:
                p_bar = st.progress(0.0, text="Starting frame extraction...")
                preview_session_id = datetime.now().strftime("frames_%Y%m%d_%H%M%S")
                proc_res = _extract_frames_with_progress(
                    video_path=video_path,
                    session_id=preview_session_id,
                    sample_interval_sec=settings["sample_interval_sec"],
                    max_frames=settings["max_frames"],
                    max_dimension=settings["max_dimension"],
                    progress_bar=p_bar,
                )
                st.session_state["extracted_result"] = proc_res
                st.session_state["extracted_signature"] = (
                    f"{video_path}:{settings['sample_interval_sec']}:{settings['max_frames']}:{settings['max_dimension']}"
                )
            except (UnsupportedVideoError, CorruptedVideoError, VideoProcessingError) as exc:
                st.error(f"Frame extraction failed: {exc}")
    with extract_col2:
        st.caption(
            f"Configured extraction interval: every **{settings['sample_interval_sec']:.1f} s** "
            f"| Resize limit: **{'Original' if settings['max_dimension'] == 0 else str(settings['max_dimension']) + ' px'}**"
        )

    proc_res = st.session_state.get("extracted_result")
    if proc_res is not None and proc_res.frames:
        resize_note = "Resized (aspect ratio preserved)" if proc_res.resized else "Original aspect & size kept"
        st.success(
            f"Saved **{len(proc_res.frames)}** frames to `{Path(proc_res.output_dir).name}/` "
            f"({resize_note})."
        )
        for warn in proc_res.warnings:
            st.warning(warn)

        cols_per_row = 4
        frames_list = proc_res.frames
        for start_i in range(0, len(frames_list), cols_per_row):
            row_cols = st.columns(cols_per_row)
            for col_idx, ef in enumerate(frames_list[start_i : start_i + cols_per_row]):
                with row_cols[col_idx]:
                    st.image(
                        _bgr_to_rgb(ef.frame_bgr),
                        caption=f"Frame #{ef.frame_index} | {ef.timestamp_label} ({ef.timestamp_sec:.2f}s) | {ef.width}x{ef.height}",
                        **STRETCH_IMG_KW,
                    )

    st.divider()
    st.subheader("3. Select Single Tree Region of Interest (ROI)")

    img_h, img_w = ref_frame.shape[:2]

    btn_col1, btn_col2, _ = st.columns([1.1, 1.1, 2.5])
    with btn_col1:
        if st.button("Auto-Detect Tree Trunk"):
            detected = auto_detect_tree_roi(ref_frame)
            _apply_roi_to_state(detected)
            st.rerun()
    with btn_col2:
        if st.button("Reset to Center ROI"):
            default_roi = get_default_roi(ref_frame.shape)
            _apply_roi_to_state(default_roi)
            st.rerun()

    roi_ctrl_col, roi_prev_col = st.columns([1.0, 1.5], gap="large")
    with roi_ctrl_col:
        st.markdown("Fine-tune the bounding box around the target tree trunk:")
        x_val = st.slider(
            "ROI X (left, px)",
            min_value=0,
            max_value=max(1, img_w - 24),
            value=min(int(st.session_state["roi_x"]), max(1, img_w - 24)),
            key="roi_x_slider",
        )
        y_val = st.slider(
            "ROI Y (top, px)",
            min_value=0,
            max_value=max(1, img_h - 24),
            value=min(int(st.session_state["roi_y"]), max(1, img_h - 24)),
            key="roi_y_slider",
        )
        max_w = max(24, img_w - x_val)
        max_h = max(24, img_h - y_val)
        w_val = st.slider(
            "ROI Width (px)",
            min_value=24,
            max_value=max_w,
            value=min(max(24, int(st.session_state["roi_w"])), max_w),
            key="roi_w_slider",
        )
        h_val = st.slider(
            "ROI Height (px)",
            min_value=24,
            max_value=max_h,
            value=min(max(24, int(st.session_state["roi_h"])), max_h),
            key="roi_h_slider",
        )

        st.session_state["roi_x"] = x_val
        st.session_state["roi_y"] = y_val
        st.session_state["roi_w"] = w_val
        st.session_state["roi_h"] = h_val

        current_roi = TreeROI(
            x=x_val,
            y=y_val,
            w=w_val,
            h=h_val,
            selection_mode=st.session_state["roi_mode"],
        ).clamp_to_frame(ref_frame.shape)

        cropped_roi, _ = crop_tree_roi(ref_frame, current_roi)
        st.markdown("**Cropped Trunk Preview**")
        st.image(_bgr_to_rgb(cropped_roi), caption=f"Selected Trunk Region ({current_roi.w}x{current_roi.h}px)", width=220)

    with roi_prev_col:
        overlay_bgr = draw_roi_overlay(ref_frame, current_roi)
        st.image(
            _bgr_to_rgb(overlay_bgr),
            caption="Reference Frame with Target Tree ROI Overlay",
            **STRETCH_IMG_KW,
        )

    st.divider()
    if st.button("Run Structural Inclination Analysis", type="primary"):
        try:
            result = _run_monitoring_pipeline(
                tree_label=settings["tree_label"],
                sample_interval_sec=settings["sample_interval_sec"],
                max_frames=settings["max_frames"],
                max_dimension=settings["max_dimension"],
                detection_method=settings["detection_method"],
                smoothing_window=settings["smoothing_window"],
                thresholds=settings["thresholds"],
            )
            st.session_state["analysis_result"] = result
            st.success(
                f"Analysis complete (Session #{result['db_session_id']}: {result['change_report'].overall_status}). "
                "Switch to the **Analysis & Results** tab to inspect charts and frames."
            )
        except Exception as exc:
            st.error(f"Analysis failed: {exc}")


def _render_analysis_results_tab() -> None:
    """Tab 2: KPIs, Matplotlib graphs, annotated frame viewer, and export downloads."""
    result = st.session_state.get("analysis_result")
    if result is None:
        st.info(
            "No analysis results yet. Upload or load a video in **Upload & Tree Selection** "
            "and click **Run Structural Inclination Analysis**."
        )
        return

    summary = result["summary"]
    report = result["change_report"]
    df: pd.DataFrame = result["df"]
    annotated_frames: List[Dict[str, Any]] = result["annotated_frames"]

    # Status Banner
    st.markdown(
        f"""
        <div class="status-banner status-{report.overall_status}">
            Structural Status: {report.overall_status} &nbsp;|&nbsp;
            Movement Pattern: {report.movement_pattern} &nbsp;|&nbsp;
            {report.recommendation}
        </div>
        """,
        unsafe_allow_html=True,
    )

    # KPI Row
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Baseline Angle", f"{summary.baseline_angle_deg:+.2f}°")
    k2.metric("Final Angle", f"{summary.final_angle_deg:+.2f}°")
    k3.metric(
        "Net Change (Δθ)",
        f"{summary.net_change_deg:+.2f}°",
        delta=summary.dominant_direction,
        delta_color="off",
    )
    k4.metric("Max Deviation", f"{summary.max_abs_change_deg:.2f}°")
    k5.metric("Mean Confidence", f"{summary.mean_confidence:.2f}")

    # Matplotlib Multi-Panel Visualization
    st.subheader("Inclination & Structural Change Graphs")
    chart_path = Path(result["chart_path"])
    if chart_path.exists():
        st.image(str(chart_path), caption="Structural Inclination & Movement Telemetry", **STRETCH_IMG_KW)

    # Baseline vs Peak/Final Frame Comparison
    st.subheader("Visual Trunk Axis Inspection")
    if annotated_frames:
        peak_idx = int(df["abs_delta_deg"].idxmax())
        c1, c2 = st.columns(2, gap="medium")
        with c1:
            first_f = annotated_frames[0]
            st.image(
                _bgr_to_rgb(first_f["image_bgr"]),
                caption=f"Baseline Frame #{first_f['frame_index']} (t={first_f['timestamp_sec']:.2f}s | Angle={first_f['angle_deg']:+.2f}°)",
                **STRETCH_IMG_KW,
            )
        with c2:
            peak_f = annotated_frames[peak_idx]
            st.image(
                _bgr_to_rgb(peak_f["image_bgr"]),
                caption=(
                    f"Peak Deviation Frame #{peak_f['frame_index']} "
                    f"(t={peak_f['timestamp_sec']:.2f}s | Δθ={peak_f['delta_angle_deg']:+.2f}° | {peak_f['alert_level']})"
                ),
                **STRETCH_IMG_KW,
            )

        with st.expander("Interactive Frame-by-Frame Inspector", expanded=False):
            if len(annotated_frames) > 1:
                sel_pos = st.slider(
                    "Select Sampled Frame",
                    min_value=0,
                    max_value=len(annotated_frames) - 1,
                    value=0,
                )
            else:
                sel_pos = 0
            chosen = annotated_frames[sel_pos]
            st.image(
                _bgr_to_rgb(chosen["image_bgr"]),
                caption=(
                    f"Frame #{chosen['frame_index']} | t={chosen['timestamp_sec']:.2f}s | "
                    f"Angle={chosen['angle_deg']:+.2f}° | Δθ={chosen['delta_angle_deg']:+.2f}° | "
                    f"Conf={chosen['confidence']:.2f}"
                ),
                **STRETCH_IMG_KW,
            )

    # Detected Events
    st.subheader("Detected Structural Change Events")
    if report.events:
        events_df = pd.DataFrame(
            [
                {
                    "Timestamp (s)": ev.timestamp_sec,
                    "Frame": ev.frame_index,
                    "Severity": ev.severity,
                    "Event": ev.event_type,
                    "Delta Angle (deg)": ev.delta_angle_deg,
                    "Details": ev.description,
                }
                for ev in report.events
            ]
        )
        st.dataframe(events_df, hide_index=True, **STRETCH_DF_KW)
    else:
        st.success("No warning or critical threshold events were triggered during this monitoring video.")

    # Measurement Table & Downloads
    st.subheader("Frame-by-Frame Measurement Data")
    st.dataframe(df, hide_index=True, **STRETCH_DF_KW)

    dl1, dl2, dl3 = st.columns(3)
    with dl1:
        csv_bytes = Path(result["csv_path"]).read_bytes()
        st.download_button(
            "Download Measurements (CSV)",
            data=csv_bytes,
            file_name=Path(result["csv_path"]).name,
            mime="text/csv",
        )
    with dl2:
        report_bytes = Path(result["report_path"]).read_bytes()
        st.download_button(
            "Download Monitoring Report (MD)",
            data=report_bytes,
            file_name=Path(result["report_path"]).name,
            mime="text/markdown",
        )
    with dl3:
        chart_bytes = chart_path.read_bytes()
        st.download_button(
            "Download Analysis Chart (PNG)",
            data=chart_bytes,
            file_name=chart_path.name,
            mime="image/png",
        )


def _render_history_tab() -> None:
    """Tab 3: SQLite monitoring history browser, trend viewer, and session management."""
    st.subheader("SQLite Monitoring History")
    sessions_df = get_all_sessions()

    if sessions_df.empty:
        st.info("No monitoring sessions saved in SQLite yet. Run an analysis to populate history.")
        return

    h1, h2, h3, h4 = st.columns(4)
    h1.metric("Stored Sessions", len(sessions_df))
    h2.metric("Critical Alerts", int((sessions_df["status"] == "CRITICAL").sum()))
    h3.metric("Warning Alerts", int((sessions_df["status"] == "WARNING").sum()))
    h4.metric(
        "Avg Max Deviation",
        f"{sessions_df['max_abs_change_deg'].mean():.2f}°",
    )

    st.dataframe(sessions_df, hide_index=True, **STRETCH_DF_KW)

    st.divider()
    session_options = {
        f"#{row['id']} — {row['tree_label']} | {row['video_filename']} ({row['status']}, Δ={row['net_change_deg']:+.2f}°)": int(row["id"])
        for _, row in sessions_df.iterrows()
    }
    selected_label = st.selectbox("Inspect Saved Session", options=list(session_options.keys()))
    selected_id = session_options[selected_label]

    session_record = get_session_by_id(selected_id)
    if session_record is None:
        return

    meas_df = get_session_measurements(selected_id)

    info_col, action_col = st.columns([3.5, 1.0])
    with info_col:
        st.markdown(
            f"**Session UID:** `{session_record['session_uid']}` &nbsp;|&nbsp; "
            f"**Recorded:** `{session_record['created_at']}` &nbsp;|&nbsp; "
            f"**Pattern:** `{session_record['movement_pattern']}` &nbsp;|&nbsp; "
            f"**Status:** `{session_record['status']}`"
        )
        st.caption(session_record["summary_notes"])
    with action_col:
        if st.button("Delete Session", type="secondary"):
            if delete_session(selected_id):
                st.success(f"Deleted session #{selected_id} from SQLite.")
                st.rerun()

    saved_chart = session_record.get("chart_path")
    if saved_chart and Path(saved_chart).exists():
        st.image(saved_chart, caption=f"Saved Analysis Chart (Session #{selected_id})", **STRETCH_IMG_KW)
    elif not meas_df.empty:
        fig, ax = plt.subplots(figsize=(10, 3.8), dpi=120)
        ax.plot(meas_df["timestamp_sec"], meas_df["angle_deg"], marker="o", label="Angle (deg)")
        ax.plot(meas_df["timestamp_sec"], meas_df["smoothed_angle_deg"], linewidth=2, label="Smoothed")
        ax.set_title(f"Session #{selected_id} Trunk Inclination Over Time")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Angle (deg)")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend()
        st.pyplot(fig)
        plt.close(fig)

    if not meas_df.empty:
        with st.expander("View Stored Frame Measurements (SQLite)", expanded=False):
            st.dataframe(meas_df, hide_index=True, **STRETCH_DF_KW)


def main() -> None:
    """Main Streamlit application entry point."""
    _inject_custom_css()
    _init_session_state()

    st.markdown(
        """
        <div class="main-header">
            <h1>🌲 Single Tree Structural Change Monitoring System</h1>
            <p>Computer-vision trunk inclination tracking, kinematic trend analysis, and SQLite structural history</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    settings = _render_sidebar()

    tab_upload, tab_results, tab_history = st.tabs(
        [
            "1. Upload & Tree Selection",
            "2. Analysis & Results",
            "3. Monitoring History (SQLite)",
        ]
    )

    with tab_upload:
        _render_upload_and_roi_tab(settings)

    with tab_results:
        _render_analysis_results_tab()

    with tab_history:
        _render_history_tab()


if __name__ == "__main__":
    main()

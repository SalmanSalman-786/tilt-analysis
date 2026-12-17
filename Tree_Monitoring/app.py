"""Single Tree Structural Change Monitoring System — Environmental Monitoring Dashboard.

Run with:
    streamlit run app.py

Dashboard Sections:
    1. Overview (Tree ID, Uploaded Video Name, Duration, Analysis Status)
    2. Video Analysis (Original Video, Extracted Frames, Detected Trunk Overlay, Measured Inclination)
    3. Structural Change (Baseline, Current, Maximum Inclination, Difference from Baseline)
    4. Graphs (Inclination vs. Timestamp, Change from Baseline vs. Timestamp)
    5. Storm Analysis (Maximum Bending, Recovery Trend, Residual Inclination)
    6. Monitoring Result (Stable / Change detected / Inspection recommended)
    7. Historical Records (Previous Observations, Dates, Measurements, Previous Alerts via SQLite)
"""

from __future__ import annotations

import inspect
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from change_detector import ChangeDetector, ChangeReport, ChangeThresholds
from database import (
    delete_session,
    get_all_sessions,
    get_session_by_id,
    get_session_measurements,
    init_db,
    save_monitoring_session,
)
from inclination_detector import InclinationDetector, InclinationMeasurement
from movement_analyzer import MovementAnalyzer
from report_generator import (
    export_measurements_csv,
    generate_analysis_charts,
    generate_text_report,
)
from storm_recovery_analyzer import StormRecoveryAnalyzer, StormRecoveryConfig
from tree_selector import (
    TrackedFrameROI,
    TreeROI,
    TreeSelector,
    auto_detect_tree_roi,
    crop_tree_roi,
    draw_roi_overlay,
    get_default_roi,
    save_reference_artifacts,
    save_roi_config,
)
from video_processor import (
    CorruptedVideoError,
    DEFAULT_SAMPLE_INTERVAL_SEC,
    UnsupportedVideoError,
    VideoProcessingError,
    VideoProcessor,
    create_sample_storm_recovery_video,
    create_sample_tree_video,
    ensure_directories,
    extract_video_metadata,
    get_reference_frame,
)

# ---------------------------------------------------------------------------
# Page Configuration & Initialization
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Single Tree Structural Change Monitoring System",
    page_icon="🌲",
    layout="wide",
    initial_sidebar_state="expanded",
)

ensure_directories()
init_db()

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
    """Apply a clean environmental monitoring theme and status card styling."""
    st.markdown(
        """
        <style>
        .env-header {
            padding: 1.0rem 1.35rem;
            border-radius: 10px;
            background: linear-gradient(135deg, #0f2f24 0%, #1b4d3e 60%, #24634f 100%);
            color: #ffffff;
            margin-bottom: 1.1rem;
            border-bottom: 3px solid #52b788;
        }
        .env-header h1 {
            margin: 0;
            font-size: 1.65rem;
            font-weight: 700;
            letter-spacing: -0.01em;
        }
        .env-header p {
            margin: 0.3rem 0 0 0;
            font-size: 0.92rem;
            color: #d8f3dc;
        }
        .section-title {
            font-size: 1.15rem;
            font-weight: 700;
            color: #1b4332;
            border-left: 4px solid #2d6a4f;
            padding-left: 0.6rem;
            margin: 0.75rem 0 0.65rem 0;
        }
        .status-card {
            padding: 0.95rem 1.1rem;
            border-radius: 8px;
            border: 1px solid #d5e0db;
            text-align: center;
            background-color: #f8faf9;
            color: #5c6b64;
        }
        .status-card.active-stable {
            background-color: #eafaf1;
            border: 2px solid #27ae60;
            color: #145a32;
            font-weight: 700;
        }
        .status-card.active-change {
            background-color: #fef5e7;
            border: 2px solid #f39c12;
            color: #7e5109;
            font-weight: 700;
        }
        .status-card.active-inspect {
            background-color: #fdedec;
            border: 2px solid #e74c3c;
            color: #78281f;
            font-weight: 700;
        }
        .status-banner {
            padding: 0.85rem 1.1rem;
            border-radius: 8px;
            font-weight: 600;
            margin-bottom: 0.9rem;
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
        "reference_frame_index": 0,
        "roi_x": 0,
        "roi_y": 0,
        "roi_w": 200,
        "roi_h": 300,
        "roi_mode": "auto",
        "tracked_rois": None,
        "tracked_signature": None,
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
    """Extract metadata, grab representative frame, and auto-propose tree ROI."""
    metadata = extract_video_metadata(video_path)
    ref_frame = get_reference_frame(video_path, frame_index=0, max_dim=1280)
    proposed_roi = auto_detect_tree_roi(ref_frame)

    st.session_state["active_video_signature"] = signature
    st.session_state["video_path"] = str(video_path)
    st.session_state["video_metadata"] = metadata
    st.session_state["reference_frame_bgr"] = ref_frame
    st.session_state["reference_frame_index"] = 0
    st.session_state["tracked_rois"] = None
    st.session_state["tracked_signature"] = None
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


def _finalize_measurements_and_save(
    session_uid: str,
    tree_label: str,
    metadata: Any,
    roi: TreeROI,
    extracted_frames: List[Any],
    tracked_rois: List[TrackedFrameROI],
    measurements: List[InclinationMeasurement],
    smoothing_window: int,
    thresholds: ChangeThresholds,
    storm_config: StormRecoveryConfig,
    ref_overlay_path: str,
    roi_crop_path: str,
) -> Dict[str, Any]:
    """Run movement, change detection, storm recovery, charts, reports, and SQLite save."""
    analyzer = MovementAnalyzer()
    df, summary = analyzer.analyze(
        measurements=measurements,
        baseline_frames=1,
        smoothing_window=smoothing_window,
    )

    change_detector = ChangeDetector()
    df, change_report = change_detector.evaluate(df, summary, thresholds=thresholds)

    storm_analyzer = StormRecoveryAnalyzer()
    storm_df, storm_report = storm_analyzer.analyze(measurements, config=storm_config)

    annotated_frames: List[Dict[str, Any]] = []
    for ef, troi, m, (_, row) in zip(extracted_frames, tracked_rois, measurements, df.iterrows()):
        delta_val = None if pd.isna(row["delta_angle_deg"]) else float(row["delta_angle_deg"])
        angle_val = None if pd.isna(row["angle_deg"]) else float(row["angle_deg"])
        ann_bgr = InclinationDetector.annotate_frame(
            frame_bgr=ef.frame_bgr,
            roi=troi.roi,
            measurement=m,
            delta_angle_deg=delta_val,
            alert_level=str(row["alert_level"]),
        )
        annotated_frames.append(
            {
                "frame_index": ef.frame_index,
                "timestamp_sec": ef.timestamp_sec,
                "angle_deg": angle_val,
                "delta_angle_deg": delta_val,
                "alert_level": str(row["alert_level"]),
                "confidence": float(row["confidence"]),
                "is_valid": bool(row["is_valid"]),
                "is_manual": bool(row["is_manual"]),
                "failure_reason": str(row.get("failure_reason", "")),
                "image_bgr": ann_bgr,
            }
        )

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

    return {
        "db_session_id": db_session_id,
        "session_uid": session_uid,
        "tree_label": tree_label,
        "metadata": metadata,
        "roi": roi,
        "smoothing_window": smoothing_window,
        "extracted_frames": extracted_frames,
        "tracked_rois": tracked_rois,
        "measurements": measurements,
        "summary": summary,
        "change_report": change_report,
        "storm_df": storm_df,
        "storm_report": storm_report,
        "storm_config": storm_config,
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


def _run_monitoring_pipeline(
    tree_label: str,
    sample_interval_sec: float,
    max_frames: int,
    max_dimension: int,
    detection_method: str,
    min_detection_conf: float,
    tracking_mode: str,
    min_tracking_conf: float,
    smoothing_window: int,
    thresholds: ChangeThresholds,
    storm_config: StormRecoveryConfig,
) -> Dict[str, Any]:
    """Execute extraction, ROI tracking, inclination measurement, change & storm analysis, and DB save."""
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
    progress_bar = st.progress(0.0, text="Initializing monitoring pipeline...")

    ref_overlay_path, roi_crop_path = save_reference_artifacts(ref_frame, roi, session_uid)

    extract_sig = f"{video_path}:{sample_interval_sec}:{max_frames}:{max_dimension}"
    cached_res = st.session_state.get("extracted_result")
    if cached_res is not None and st.session_state.get("extracted_signature") == extract_sig:
        extracted_frames = cached_res.frames
        progress_bar.progress(0.40, text=f"Using {len(extracted_frames)} extracted frames...")
    else:
        progress_bar.progress(0.05, text="Extracting video frames...")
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

    track_sig = f"{extract_sig}:{roi.as_tuple()}:{tracking_mode}"
    cached_tracked: Optional[List[TrackedFrameROI]] = st.session_state.get("tracked_rois")
    if (
        cached_tracked is not None
        and len(cached_tracked) == len(extracted_frames)
        and st.session_state.get("tracked_signature") == track_sig
    ):
        tracked_rois = cached_tracked
    else:
        progress_bar.progress(0.42, text="Tracking selected tree ROI across frames...")
        selector = TreeSelector(min_tracking_confidence=min_tracking_conf)
        tracked_rois = selector.track_across_frames(
            frames=extracted_frames,
            initial_roi=roi,
            reference_frame_bgr=ref_frame,
            tracking_mode=tracking_mode,
        )
        st.session_state["tracked_rois"] = tracked_rois
        st.session_state["tracked_signature"] = track_sig

    detector = InclinationDetector(method=detection_method, min_confidence=min_detection_conf)
    locked_method = detector.resolve_consistent_method(
        extracted_frames[0].frame_bgr,
        tracked_rois[0].roi,
    )
    measurements: List[InclinationMeasurement] = []
    total = len(extracted_frames)
    for idx, (ef, troi) in enumerate(zip(extracted_frames, tracked_rois)):
        m = detector.detect_frame(
            frame_bgr=ef.frame_bgr,
            roi=troi.roi,
            frame_index=ef.frame_index,
            timestamp_sec=ef.timestamp_sec,
            locked_method=locked_method,
        )
        measurements.append(m)
        frac = (idx + 1) / max(1, total)
        progress_bar.progress(
            0.45 + 0.32 * frac,
            text=f"Measuring trunk inclination ({locked_method}): frame {idx + 1}/{total}...",
        )

    progress_bar.progress(0.82, text="Computing structural change, storm recovery & saving to SQLite...")
    result = _finalize_measurements_and_save(
        session_uid=session_uid,
        tree_label=tree_label,
        metadata=metadata,
        roi=roi,
        extracted_frames=extracted_frames,
        tracked_rois=tracked_rois,
        measurements=measurements,
        smoothing_window=smoothing_window,
        thresholds=thresholds,
        storm_config=storm_config,
        ref_overlay_path=ref_overlay_path,
        roi_crop_path=roi_crop_path,
    )
    progress_bar.progress(1.0, text="Monitoring analysis completed and persisted to SQLite.")
    return result


def _render_sidebar() -> Dict[str, Any]:
    """Render sidebar monitoring controls and return configuration parameters."""
    with st.sidebar:
        st.header("Monitoring Configuration")

        tree_label = (
            st.text_input(
                "Tree ID",
                value="TREE-001",
                help="Unique identifier stored in SQLite and monitoring reports.",
            ).strip()
            or "TREE-001"
        )

        st.subheader("Video Sampling & Vision")
        sample_interval_sec = st.slider(
            "Frame Sampling Interval (sec)",
            min_value=0.5,
            max_value=10.0,
            value=DEFAULT_SAMPLE_INTERVAL_SEC,
            step=0.5,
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
            format_func=lambda v: "Original (No Resize)" if v == 0 else f"{v} px (Aspect Preserved)",
        )
        detection_method = st.selectbox(
            "Trunk Detection Method",
            options=["auto", "silhouette", "hough"],
            index=0,
        )
        min_detection_conf = st.slider(
            "Min Inclination Confidence",
            min_value=0.15,
            max_value=0.85,
            value=0.35,
            step=0.05,
        )
        tracking_mode = st.selectbox(
            "ROI Tracking Mode",
            options=["template", "fixed"],
            index=0,
            format_func=lambda v: "OpenCV Template Tracking" if v == "template" else "Fixed Static ROI",
        )
        min_tracking_conf = st.slider(
            "Min ROI Tracking Confidence",
            min_value=0.20,
            max_value=0.90,
            value=0.50,
            step=0.05,
        )
        smoothing_window = st.slider(
            "Smoothing Window (frames)",
            min_value=1,
            max_value=7,
            value=3,
            step=2,
        )

        st.subheader("Configurable Change Thresholds")
        change_detected_deg = st.slider(
            "Change Detected Threshold (±deg)",
            min_value=0.5,
            max_value=10.0,
            value=1.5,
            step=0.25,
        )
        inspection_recommended_deg = st.slider(
            "Inspection Recommended Threshold (±deg)",
            min_value=1.0,
            max_value=15.0,
            value=3.5,
            step=0.25,
        )
        if inspection_recommended_deg <= change_detected_deg:
            inspection_recommended_deg = change_detected_deg + 0.5
            st.caption(f"Inspection threshold set to ±{inspection_recommended_deg:.2f}°.")

        stability_tolerance_deg = st.slider(
            "Stability Tolerance (±deg)",
            min_value=0.2,
            max_value=3.0,
            value=0.5,
            step=0.1,
        )
        min_persistence_frames = st.slider(
            "Min Persistent Frames",
            min_value=1,
            max_value=5,
            value=2,
            step=1,
        )

        st.subheader("Storm Recovery Parameters")
        storm_sig_bend = st.slider(
            "Significant Storm Bending (deg)",
            min_value=0.5,
            max_value=8.0,
            value=1.5,
            step=0.25,
        )
        storm_rec_tol = st.slider(
            "Recovery Tolerance (±deg)",
            min_value=0.25,
            max_value=4.0,
            value=1.0,
            step=0.25,
        )
        storm_rec_frac = st.slider(
            "Min Full Recovery Fraction",
            min_value=0.30,
            max_value=0.95,
            value=0.65,
            step=0.05,
        )

        st.caption(
            "Thresholds are user-configurable site parameters. This system tracks visible "
            "inclination changes and does not predict tree failure."
        )

        with st.expander("Synthetic Video QA Generator", expanded=False):
            st.caption("Generates real synthetic MP4 files processed through the full CV pipeline.")
            if st.button("Load Stable Tree Video"):
                stable_path = create_sample_tree_video(
                    output_path=Path(__file__).resolve().parent / "data" / "uploaded_videos" / "sample_stable_tree_demo.mp4",
                    duration_sec=8.0,
                    max_additional_lean_deg=0.0,
                )
                _load_video_into_state(stable_path, f"stable::{stable_path.stat().st_mtime}")
                st.rerun()
            if st.button("Load Progressive Lean Video"):
                sample_path = create_sample_tree_video(duration_sec=10.0, max_additional_lean_deg=5.2)
                _load_video_into_state(sample_path, f"sample::{sample_path.stat().st_mtime}")
                st.rerun()
            if st.button("Load Storm Gust & Recovery Video"):
                storm_path = create_sample_storm_recovery_video()
                _load_video_into_state(storm_path, f"storm::{storm_path.stat().st_mtime}")
                st.rerun()

    return {
        "tree_label": tree_label,
        "sample_interval_sec": sample_interval_sec,
        "max_frames": max_frames,
        "max_dimension": max_dimension,
        "detection_method": detection_method,
        "min_detection_conf": min_detection_conf,
        "tracking_mode": tracking_mode,
        "min_tracking_conf": min_tracking_conf,
        "smoothing_window": smoothing_window,
        "thresholds": ChangeThresholds(
            change_detected_deg=change_detected_deg,
            inspection_recommended_deg=inspection_recommended_deg,
            stability_tolerance_deg=stability_tolerance_deg,
            smoothing_window=smoothing_window,
            min_persistence_frames=min_persistence_frames,
            min_confidence=min_detection_conf,
        ),
        "storm_config": StormRecoveryConfig(
            significant_bending_deg=storm_sig_bend,
            recovery_tolerance_deg=storm_rec_tol,
            min_recovery_fraction=storm_rec_frac,
            min_confidence=min_detection_conf,
        ),
    }


def _render_overview_section(settings: Dict[str, Any]) -> None:
    """Section 1: Overview (Tree ID, Uploaded video name, Duration, Analysis status)."""
    st.markdown('<div class="section-title">1. Overview</div>', unsafe_allow_html=True)

    metadata = st.session_state.get("video_metadata")
    result = st.session_state.get("analysis_result")

    tree_id = result["tree_label"] if result is not None else settings["tree_label"]
    video_name = metadata.filename if metadata is not None else "No video uploaded"
    duration_str = f"{metadata.duration_sec:.2f} s ({metadata.fps:.1f} FPS)" if metadata is not None else "—"

    if result is not None:
        analysis_status = f"Completed — {result['change_report'].overall_status}"
    elif metadata is not None:
        analysis_status = "Video Loaded — Pending Analysis"
    else:
        analysis_status = "Awaiting Video Upload"

    o1, o2, o3, o4 = st.columns(4)
    o1.metric("Tree ID", tree_id)
    o2.metric("Uploaded Video Name", video_name)
    o3.metric("Video Duration", duration_str)
    o4.metric("Analysis Status", analysis_status)


def _render_upload_and_roi_controls(settings: Dict[str, Any]) -> None:
    """Video upload, representative frame selection, ROI selection/tracking, and analysis trigger."""
    uploaded_file = st.file_uploader(
        "Upload Tree Monitoring Video (MP4, AVI, MOV)",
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
                st.error(f"Unexpected error reading video: {exc}")
                return

    if st.session_state["video_path"] is None:
        st.info("Upload an **MP4**, **AVI**, or **MOV** video above to begin monitoring.")
        return

    video_path = Path(st.session_state["video_path"])
    metadata = st.session_state["video_metadata"]
    ref_frame = st.session_state["reference_frame_bgr"]

    with st.expander("Target Tree Selection, Frame Extraction & ROI Tracking Setup", expanded=st.session_state["analysis_result"] is None):
        rep_c1, rep_c2 = st.columns([2.0, 1.0])
        with rep_c1:
            max_ref_idx = max(0, metadata.total_frames - 1)
            chosen_ref_idx = st.slider(
                "Representative Frame Index",
                min_value=0,
                max_value=max_ref_idx,
                value=min(int(st.session_state["reference_frame_index"]), max_ref_idx),
            )
            if chosen_ref_idx != st.session_state["reference_frame_index"]:
                new_ref = get_reference_frame(
                    video_path,
                    frame_index=chosen_ref_idx,
                    max_dim=settings["max_dimension"] if settings["max_dimension"] > 0 else 1280,
                )
                st.session_state["reference_frame_bgr"] = new_ref
                st.session_state["reference_frame_index"] = chosen_ref_idx
                st.session_state["tracked_rois"] = None
                ref_frame = new_ref
        with rep_c2:
            dim_outside = st.checkbox("Dim Outside ROI", value=True)

        img_h, img_w = ref_frame.shape[:2]
        b1, b2, b3, b4 = st.columns(4)
        with b1:
            if st.button("Auto-Detect Trunk ROI"):
                _apply_roi_to_state(auto_detect_tree_roi(ref_frame))
                st.session_state["tracked_rois"] = None
                st.rerun()
        with b2:
            if st.button("Reset Center ROI"):
                _apply_roi_to_state(get_default_roi(ref_frame.shape))
                st.session_state["tracked_rois"] = None
                st.rerun()
        with b3:
            store_roi_clicked = st.button("Store ROI Config")
        with b4:
            extract_now_clicked = st.button("Extract Video Frames")

        if extract_now_clicked:
            try:
                p_bar = st.progress(0.0, text="Extracting frames...")
                proc_res = _extract_frames_with_progress(
                    video_path=video_path,
                    session_id=datetime.now().strftime("frames_%Y%m%d_%H%M%S"),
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

        roi_ctrl, roi_prev = st.columns([1.0, 1.5], gap="large")
        with roi_ctrl:
            x_val = st.slider("ROI X (px)", 0, max(1, img_w - 24), min(int(st.session_state["roi_x"]), max(1, img_w - 24)), key="roi_x_slider")
            y_val = st.slider("ROI Y (px)", 0, max(1, img_h - 24), min(int(st.session_state["roi_y"]), max(1, img_h - 24)), key="roi_y_slider")
            w_val = st.slider("ROI Width (px)", 24, max(24, img_w - x_val), min(max(24, int(st.session_state["roi_w"])), max(24, img_w - x_val)), key="roi_w_slider")
            h_val = st.slider("ROI Height (px)", 24, max(24, img_h - y_val), min(max(24, int(st.session_state["roi_h"])), max(24, img_h - y_val)), key="roi_h_slider")

            st.session_state["roi_x"] = x_val
            st.session_state["roi_y"] = y_val
            st.session_state["roi_w"] = w_val
            st.session_state["roi_h"] = h_val

            current_roi = TreeROI(x=x_val, y=y_val, w=w_val, h=h_val, selection_mode=st.session_state["roi_mode"]).clamp_to_frame(ref_frame.shape)
            if store_roi_clicked:
                cfg_p = save_roi_config(current_roi, session_id=f"roi_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
                st.success(f"Stored ROI `{current_roi.as_tuple()}` to `{cfg_p.name}`.")

            cropped_roi, _ = crop_tree_roi(ref_frame, current_roi)
            st.image(_bgr_to_rgb(cropped_roi), caption=f"Isolated Trunk ({current_roi.w}x{current_roi.h}px)", width=190)

        with roi_prev:
            overlay_bgr = draw_roi_overlay(
                ref_frame,
                current_roi,
                label=f"Selected Tree (Frame #{st.session_state['reference_frame_index']})",
                dim_outside=dim_outside,
            )
            st.image(_bgr_to_rgb(overlay_bgr), caption="Representative Frame with Tree Bounding Box", **STRETCH_IMG_KW)

        # Optional ROI tracking preview & adjustment
        t_col1, t_col2 = st.columns([1.2, 2.8])
        with t_col1:
            if st.button("Track ROI Across Frames"):
                proc_res = st.session_state.get("extracted_result")
                extract_sig = f"{video_path}:{settings['sample_interval_sec']}:{settings['max_frames']}:{settings['max_dimension']}"
                if proc_res is None or st.session_state.get("extracted_signature") != extract_sig:
                    p_bar = st.progress(0.0, text="Extracting frames for ROI tracking...")
                    proc_res = _extract_frames_with_progress(
                        video_path=video_path,
                        session_id=datetime.now().strftime("frames_%Y%m%d_%H%M%S"),
                        sample_interval_sec=settings["sample_interval_sec"],
                        max_frames=settings["max_frames"],
                        max_dimension=settings["max_dimension"],
                        progress_bar=p_bar,
                    )
                    st.session_state["extracted_result"] = proc_res
                    st.session_state["extracted_signature"] = extract_sig

                selector = TreeSelector(min_tracking_confidence=settings["min_tracking_conf"])
                st.session_state["tracked_rois"] = selector.track_across_frames(
                    frames=proc_res.frames,
                    initial_roi=current_roi,
                    reference_frame_bgr=ref_frame,
                    tracking_mode=settings["tracking_mode"],
                )
                st.session_state["tracked_signature"] = f"{extract_sig}:{current_roi.as_tuple()}:{settings['tracking_mode']}"
        with t_col2:
            tracked_rois = st.session_state.get("tracked_rois")
            proc_res = st.session_state.get("extracted_result")
            if tracked_rois and proc_res and len(tracked_rois) == len(proc_res.frames):
                mean_tc = float(np.mean([t.tracking_confidence for t in tracked_rois]))
                low_cnt = sum(1 for t in tracked_rois if t.is_low_confidence)
                st.caption(f"Tracked {len(tracked_rois)} frames | Mean Confidence: {mean_tc:.2f} | Low-Conf Frames: {low_cnt}")

        if tracked_rois and proc_res and len(tracked_rois) == len(proc_res.frames):
            frame_labels = [
                f"#{t.frame_index} (t={t.timestamp_sec:.2f}s | Conf={t.tracking_confidence:.2f}{' ⚠️' if t.is_low_confidence else ''})"
                for t in tracked_rois
            ]
            sel_t_pos = st.selectbox("Inspect / Adjust Tracked Frame ROI", options=list(range(len(tracked_rois))), format_func=lambda i: frame_labels[i])
            sel_ef = proc_res.frames[sel_t_pos]
            sel_t = tracked_rois[sel_t_pos]
            fh, fw = sel_ef.frame_bgr.shape[:2]
            ac1, ac2 = st.columns([1.0, 1.5])
            with ac1:
                ax_v = st.slider("Adjust X", 0, max(1, fw - 24), min(sel_t.roi.x, max(1, fw - 24)), key=f"ax_{sel_t_pos}")
                ay_v = st.slider("Adjust Y", 0, max(1, fh - 24), min(sel_t.roi.y, max(1, fh - 24)), key=f"ay_{sel_t_pos}")
                aw_v = st.slider("Adjust W", 24, max(24, fw - ax_v), min(sel_t.roi.w, max(24, fw - ax_v)), key=f"aw_{sel_t_pos}")
                ah_v = st.slider("Adjust H", 24, max(24, fh - ay_v), min(sel_t.roi.h, max(24, fh - ay_v)), key=f"ah_{sel_t_pos}")
                adj_roi = TreeROI(x=ax_v, y=ay_v, w=aw_v, h=ah_v, selection_mode="manual_adjusted")
                ab1, ab2 = st.columns(2)
                with ab1:
                    if st.button("Apply Frame ROI"):
                        st.session_state["tracked_rois"] = TreeSelector.adjust_single_frame_roi(tracked_rois, sel_t_pos, adj_roi, sel_ef.frame_bgr.shape, current_roi)
                        st.rerun()
                with ab2:
                    if st.button("Re-Track From Here"):
                        selector = TreeSelector(min_tracking_confidence=settings["min_tracking_conf"])
                        st.session_state["tracked_rois"] = selector.track_across_frames(proc_res.frames, adj_roi, tracking_mode=settings["tracking_mode"], start_pos=sel_t_pos, existing_tracked=tracked_rois)
                        st.rerun()
            with ac2:
                st.image(
                    _bgr_to_rgb(draw_roi_overlay(sel_ef.frame_bgr, adj_roi, label=f"Tracked #{sel_ef.frame_index}", tracking_confidence=sel_t.tracking_confidence, dim_outside=dim_outside)),
                    **STRETCH_IMG_KW,
                )

    if st.button("Run Structural Monitoring Analysis", type="primary"):
        try:
            res = _run_monitoring_pipeline(
                tree_label=settings["tree_label"],
                sample_interval_sec=settings["sample_interval_sec"],
                max_frames=settings["max_frames"],
                max_dimension=settings["max_dimension"],
                detection_method=settings["detection_method"],
                min_detection_conf=settings["min_detection_conf"],
                tracking_mode=settings["tracking_mode"],
                min_tracking_conf=settings["min_tracking_conf"],
                smoothing_window=settings["smoothing_window"],
                thresholds=settings["thresholds"],
                storm_config=settings["storm_config"],
            )
            st.session_state["analysis_result"] = res
            st.rerun()
        except Exception as exc:
            st.error(f"Analysis failed: {exc}")


def _render_video_analysis_section() -> None:
    """Section 2: Original video, extracted frames, detected trunk overlay, measured inclination."""
    st.markdown('<div class="section-title">2. Video Analysis</div>', unsafe_allow_html=True)

    video_path_str = st.session_state.get("video_path")
    metadata = st.session_state.get("video_metadata")
    proc_res = st.session_state.get("extracted_result")
    result = st.session_state.get("analysis_result")

    if video_path_str is None or metadata is None:
        st.info("Upload a video above to view the original stream, extracted frames, trunk overlays, and inclination measurements.")
        return

    tab_orig, tab_frames, tab_overlay, tab_meas = st.tabs(
        [
            "Original Video",
            "Extracted Frames",
            "Detected Trunk Overlay",
            "Measured Inclination",
        ]
    )

    with tab_orig:
        vc1, vc2 = st.columns([1.4, 1.0], gap="large")
        with vc1:
            st.video(str(video_path_str))
        with vc2:
            m1, m2 = st.columns(2)
            m1.metric("Resolution", metadata.resolution)
            m2.metric("Frame Rate", f"{metadata.fps:.2f} FPS")
            m3, m4 = st.columns(2)
            m3.metric("Duration", f"{metadata.duration_sec:.2f} s")
            m4.metric("Total Frames", f"{metadata.total_frames}")
            m5, m6 = st.columns(2)
            m5.metric("Codec", metadata.codec)
            m6.metric("File Size", f"{metadata.file_size_mb:.2f} MB")

    with tab_frames:
        if proc_res is None or not proc_res.frames:
            st.info("Click **Extract Video Frames** or **Run Structural Monitoring Analysis** to populate timestamped frames.")
        else:
            st.caption(f"Saved {len(proc_res.frames)} frames to `{Path(proc_res.output_dir).name}/` (aspect ratio preserved).")
            cols_per_row = 4
            for start_i in range(0, len(proc_res.frames), cols_per_row):
                row_cols = st.columns(cols_per_row)
                for c_idx, ef in enumerate(proc_res.frames[start_i : start_i + cols_per_row]):
                    with row_cols[c_idx]:
                        st.image(
                            _bgr_to_rgb(ef.frame_bgr),
                            caption=f"Frame #{ef.frame_index} | {ef.timestamp_label} ({ef.timestamp_sec:.2f}s)",
                            **STRETCH_IMG_KW,
                        )

    with tab_overlay:
        if result is None or not result.get("annotated_frames"):
            st.info("Run **Run Structural Monitoring Analysis** to inspect detected trunk centerlines and reference plumb lines.")
        else:
            annotated_frames = result["annotated_frames"]
            df: pd.DataFrame = result["df"]
            valid_positions = [i for i, af in enumerate(annotated_frames) if af.get("is_valid", True)]
            first_pos = valid_positions[0] if valid_positions else 0
            peak_idx = int(df.loc[df["abs_delta_deg"].notna(), "abs_delta_deg"].idxmax())

            oc1, oc2 = st.columns(2, gap="medium")
            with oc1:
                f0 = annotated_frames[first_pos]
                ang0 = f"{f0['angle_deg']:+.2f}°" if f0["angle_deg"] is not None else "N/A"
                st.image(_bgr_to_rgb(f0["image_bgr"]), caption=f"Baseline Overlay — Frame #{f0['frame_index']} (t={f0['timestamp_sec']:.2f}s | {ang0})", **STRETCH_IMG_KW)
            with oc2:
                fp = annotated_frames[peak_idx]
                angp = f"{fp['angle_deg']:+.2f}°" if fp["angle_deg"] is not None else "N/A"
                st.image(_bgr_to_rgb(fp["image_bgr"]), caption=f"Peak Deviation Overlay — Frame #{fp['frame_index']} (t={fp['timestamp_sec']:.2f}s | {angp} | {fp['alert_level']})", **STRETCH_IMG_KW)

            if len(annotated_frames) > 1:
                insp_pos = st.slider("Inspect Frame Overlay", 0, len(annotated_frames) - 1, 0)
            else:
                insp_pos = 0
            chosen = annotated_frames[insp_pos]
            c_ang = f"{chosen['angle_deg']:+.2f}°" if chosen["angle_deg"] is not None else "N/A"
            c_del = f"{chosen['delta_angle_deg']:+.2f}°" if chosen["delta_angle_deg"] is not None else "N/A"
            st.image(
                _bgr_to_rgb(chosen["image_bgr"]),
                caption=f"Frame #{chosen['frame_index']} | t={chosen['timestamp_sec']:.2f}s | Inclination={c_ang} | Δ={c_del} | Conf={chosen['confidence']:.2f}",
                **STRETCH_IMG_KW,
            )

    with tab_meas:
        if result is None:
            st.info("Run **Run Structural Monitoring Analysis** to view measured frame inclination data.")
        else:
            df = result["df"]
            invalid_rows = df[~df["is_valid"]] if "is_valid" in df.columns else df.iloc[0:0]
            if not invalid_rows.empty:
                st.warning(
                    f"{len(invalid_rows)} frame(s) had unclear trunk boundaries or low confidence (no angle invented). "
                    "Use Manual Trunk Line Correction below if needed."
                )
            st.dataframe(df, hide_index=True, **STRETCH_DF_KW)

            dl1, dl2, dl3 = st.columns(3)
            with dl1:
                st.download_button("Download Measurements (CSV)", Path(result["csv_path"]).read_bytes(), Path(result["csv_path"]).name, "text/csv")
            with dl2:
                st.download_button("Download Report (MD)", Path(result["report_path"]).read_bytes(), Path(result["report_path"]).name, "text/markdown")
            with dl3:
                st.download_button("Download Summary Chart (PNG)", Path(result["chart_path"]).read_bytes(), Path(result["chart_path"]).name, "image/png")

            with st.expander("Manual Trunk Line Correction", expanded=not invalid_rows.empty):
                raw_frames = result.get("extracted_frames", [])
                raw_tracked = result.get("tracked_rois", [])
                raw_meas: List[InclinationMeasurement] = result.get("measurements", [])
                if raw_frames and raw_meas:
                    def_pos = next((i for i, m in enumerate(raw_meas) if not m.is_valid), 0)
                    corr_pos = st.selectbox(
                        "Frame to Correct",
                        options=list(range(len(raw_meas))),
                        index=def_pos,
                        format_func=lambda i: f"Frame #{raw_meas[i].frame_index} (t={raw_meas[i].timestamp_sec:.2f}s | {'N/A' if not raw_meas[i].is_valid else f'{raw_meas[i].angle_deg:+.2f}°'})",
                    )
                    cef = raw_frames[corr_pos]
                    ctroi = raw_tracked[corr_pos]
                    cm = raw_meas[corr_pos]
                    fh, fw = cef.frame_bgr.shape[:2]
                    rb = ctroi.roi
                    dtx, dty = cm.top_point if cm.top_point else (rb.x + rb.w // 2, rb.y + int(rb.h * 0.12))
                    dbx, dby = cm.bottom_point if cm.bottom_point else (rb.x + rb.w // 2, rb.y + int(rb.h * 0.88))

                    mc1, mc2 = st.columns([1.0, 1.5])
                    with mc1:
                        tx = st.slider("Top X (px)", 0, fw - 1, min(dtx, fw - 1), key=f"mtx_{corr_pos}")
                        ty = st.slider("Top Y (px)", 0, max(1, fh - 6), min(dty, fh - 6), key=f"mty_{corr_pos}")
                        bx = st.slider("Base X (px)", 0, fw - 1, min(dbx, fw - 1), key=f"mbx_{corr_pos}")
                        by = st.slider("Base Y (px)", min(ty + 5, fh - 1), fh - 1, max(ty + 5, min(dby, fh - 1)), key=f"mby_{corr_pos}")
                        pm = InclinationDetector.create_manual_measurement(cef.frame_index, cef.timestamp_sec, (tx, ty), (bx, by))
                        st.metric("Manual Inclination", f"{pm.angle_deg:+.2f}°")
                        if st.button("Apply Manual Correction & Recompute"):
                            upd_meas = list(raw_meas)
                            upd_meas[corr_pos] = pm
                            st.session_state["analysis_result"] = _finalize_measurements_and_save(
                                session_uid=result["session_uid"],
                                tree_label=result["tree_label"],
                                metadata=result["metadata"],
                                roi=result["roi"],
                                extracted_frames=raw_frames,
                                tracked_rois=raw_tracked,
                                measurements=upd_meas,
                                smoothing_window=result.get("smoothing_window", 3),
                                thresholds=result["thresholds"],
                                storm_config=result["storm_config"],
                                ref_overlay_path=result["ref_overlay_path"],
                                roi_crop_path=result["roi_crop_path"],
                            )
                            st.rerun()
                    with mc2:
                        st.image(_bgr_to_rgb(InclinationDetector.annotate_frame(cef.frame_bgr, rb, pm, None, "Stable")), **STRETCH_IMG_KW)


def _render_structural_change_section() -> None:
    """Section 3: Baseline, Current, Maximum inclination, and Difference from baseline."""
    st.markdown('<div class="section-title">3. Structural Change</div>', unsafe_allow_html=True)
    result = st.session_state.get("analysis_result")
    if result is None:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Baseline Inclination", "—")
        c2.metric("Current Inclination", "—")
        c3.metric("Maximum Inclination", "—")
        c4.metric("Difference from Baseline", "—")
        return

    report: ChangeReport = result["change_report"]
    summary = result["summary"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Baseline Inclination",
        f"{report.baseline_angle_deg:+.2f}°",
        delta=f"t={report.baseline_timestamp_sec:.2f}s (#{report.baseline_frame_index})",
        delta_color="off",
    )
    c2.metric("Current Inclination", f"{report.current_angle_deg:+.2f}°")
    c3.metric("Maximum Inclination", f"{report.max_measured_angle_deg:+.2f}°")
    c4.metric(
        "Difference from Baseline",
        f"{report.difference_from_baseline_deg:+.2f}°",
        delta=f"{report.inclination_trend} | Change Duration: {report.duration_of_observed_change_sec:.2f}s",
        delta_color="off",
    )
    st.caption(
        f"Valid observations: **{summary.valid_frames_count}/{summary.total_frames_analyzed}** "
        f"| Mean confidence: **{summary.mean_confidence:.2f}** "
        f"| Ignored low-confidence/invalid frames: **{report.ignored_invalid_frames}**"
    )


def _render_graphs_section() -> None:
    """Section 4: Inclination vs. timestamp and Change from baseline vs. timestamp."""
    st.markdown('<div class="section-title">4. Graphs</div>', unsafe_allow_html=True)
    result = st.session_state.get("analysis_result")
    if result is None:
        st.info("Run monitoring analysis to render **Inclination vs. Timestamp** and **Change from Baseline vs. Timestamp** graphs.")
        return

    df: pd.DataFrame = result["df"]
    report: ChangeReport = result["change_report"]
    thresholds: ChangeThresholds = result["thresholds"]
    valid_df = df[df["angle_deg"].notna()]
    rel_df = valid_df[valid_df["delta_angle_deg"].notna()] if "delta_angle_deg" in valid_df.columns else valid_df

    t = valid_df["timestamp_sec"].to_numpy(dtype=np.float64)
    angles = valid_df["angle_deg"].to_numpy(dtype=np.float64)
    t_rel = rel_df["timestamp_sec"].to_numpy(dtype=np.float64)
    smoothed = rel_df["smoothed_angle_deg"].to_numpy(dtype=np.float64)
    delta = rel_df["delta_angle_deg"].to_numpy(dtype=np.float64)
    s_delta = rel_df["smoothed_delta_deg"].to_numpy(dtype=np.float64)

    g1, g2 = st.columns(2, gap="medium")
    with g1:
        fig1, ax1 = plt.subplots(figsize=(6.4, 4.0), dpi=130, constrained_layout=True)
        ax1.plot(t, angles, color="#1F77B4", alpha=0.55, marker="o", markersize=4, linewidth=1.4, label="Measured Angle")
        ax1.plot(t_rel, smoothed, color="#0B3C5D", linewidth=2.2, label="Smoothed Trend")
        ax1.axhline(report.baseline_angle_deg, color="#27AE60", linestyle="--", linewidth=1.2, label=f"Baseline ({report.baseline_angle_deg:+.2f}°)")
        ax1.set_title("Inclination vs. Video Timestamp", fontsize=11, fontweight="bold")
        ax1.set_xlabel("Video Timestamp (s)")
        ax1.set_ylabel("Inclination Angle (deg)")
        ax1.grid(True, linestyle="--", alpha=0.35)
        ax1.legend(loc="best", fontsize=8)
        st.pyplot(fig1)
        plt.close(fig1)

    with g2:
        fig2, ax2 = plt.subplots(figsize=(6.4, 4.0), dpi=130, constrained_layout=True)
        max_y = max(
            thresholds.inspection_recommended_deg * 1.25,
            float(np.nanmax(np.abs(delta))) * 1.15 if len(delta) else 4.0,
        )
        ax2.axhspan(-thresholds.change_detected_deg, thresholds.change_detected_deg, color="#E8F8F0", alpha=0.7, label="Stable Zone")
        ax2.axhspan(thresholds.change_detected_deg, thresholds.inspection_recommended_deg, color="#FFF4E0", alpha=0.75)
        ax2.axhspan(-thresholds.inspection_recommended_deg, -thresholds.change_detected_deg, color="#FFF4E0", alpha=0.75, label="Change Detected Zone")
        ax2.axhline(thresholds.inspection_recommended_deg, color="#E74C3C", linestyle="--", linewidth=1.1, label=f"Inspection (±{thresholds.inspection_recommended_deg:.1f}°)")
        ax2.axhline(-thresholds.inspection_recommended_deg, color="#E74C3C", linestyle="--", linewidth=1.1)
        ax2.axhline(0.0, color="#555555", linewidth=0.9)
        ax2.plot(t_rel, delta, color="#8E44AD", alpha=0.45, marker="o", markersize=3.5, linewidth=1.2, label="Raw Change (Δθ)")
        ax2.plot(t_rel, s_delta, color="#6C3483", linewidth=2.2, label="Smoothed Change")
        ax2.set_ylim(-max_y, max_y)
        ax2.set_title("Change from Baseline vs. Timestamp", fontsize=11, fontweight="bold")
        ax2.set_xlabel("Video Timestamp (s)")
        ax2.set_ylabel("Change from Baseline Δθ (deg)")
        ax2.grid(True, linestyle="--", alpha=0.35)
        ax2.legend(loc="best", fontsize=8)
        st.pyplot(fig2)
        plt.close(fig2)


def _render_storm_analysis_section() -> None:
    """Section 5: Maximum bending, Recovery trend, Residual inclination."""
    st.markdown('<div class="section-title">5. Storm Analysis</div>', unsafe_allow_html=True)
    result = st.session_state.get("analysis_result")
    if result is None:
        s1, s2, s3 = st.columns(3)
        s1.metric("Maximum Bending", "—")
        s2.metric("Recovery Trend", "—")
        s3.metric("Residual Inclination", "—")
        return

    storm_df = result["storm_df"]
    storm_report = result["storm_report"]
    storm_cfg = result["storm_config"]

    s1, s2, s3 = st.columns(3)
    s1.metric(
        "Maximum Bending",
        f"{storm_report.max_bending_deg:.2f}°",
        delta=f"Peak @ t={storm_report.max_bending_timestamp_sec:.2f}s ({storm_report.max_bending_angle_deg:+.2f}°)",
        delta_color="off",
    )
    s2.metric(
        "Recovery Trend",
        storm_report.displacement_classification,
        delta=f"Recovered {storm_report.recovery_percentage:.1f}% ({storm_report.recovery_amount_deg:.2f}°)",
        delta_color="off",
    )
    s3.metric(
        "Residual Inclination",
        f"{storm_report.residual_inclination_deg:+.2f}°",
        delta=f"Returned toward initial: {'Yes' if storm_report.returned_towards_initial else 'No'}",
        delta_color="off",
    )

    st.caption(storm_report.interpretation)
    with st.expander("Storm Bending & Recovery Time-Series Chart and Limitations", expanded=False):
        fig_storm, _ = StormRecoveryAnalyzer.plot_recovery_timeline(
            df=storm_df,
            report=storm_report,
            config=storm_cfg,
        )
        st.pyplot(fig_storm)
        plt.close(fig_storm)
        st.info(storm_report.limitations_note)


def _render_monitoring_result_section() -> None:
    """Section 6: Monitoring Result (Stable / Change detected / Inspection recommended)."""
    st.markdown('<div class="section-title">6. Monitoring Result</div>', unsafe_allow_html=True)
    result = st.session_state.get("analysis_result")
    active_status = result["change_report"].overall_status if result is not None else None

    c_stab, c_chg, c_insp = st.columns(3)
    with c_stab:
        cls = "active-stable" if active_status == "Stable" else ""
        st.markdown(f'<div class="status-card {cls}">🟢 Stable</div>', unsafe_allow_html=True)
    with c_chg:
        cls = "active-change" if active_status == "Change detected" else ""
        st.markdown(f'<div class="status-card {cls}">🟠 Change detected</div>', unsafe_allow_html=True)
    with c_insp:
        cls = "active-inspect" if active_status == "Inspection recommended" else ""
        st.markdown(f'<div class="status-card {cls}">🔴 Inspection recommended</div>', unsafe_allow_html=True)

    if result is not None:
        report: ChangeReport = result["change_report"]
        banner_map = {
            "Stable": "status-NORMAL",
            "Change detected": "status-WARNING",
            "Inspection recommended": "status-CRITICAL",
        }
        st.markdown(
            f'<div class="status-banner {banner_map.get(report.overall_status, "status-NORMAL")}" style="margin-top:0.75rem;">'
            f'{report.recommendation}</div>',
            unsafe_allow_html=True,
        )
    else:
        st.caption("No completed analysis in the current session yet.")


def _render_historical_records_section() -> None:
    """Section 7: Previous uploaded observations, dates, measurements, previous alerts (SQLite)."""
    st.markdown('<div class="section-title">7. Historical Records (SQLite)</div>', unsafe_allow_html=True)
    sessions_df = get_all_sessions()

    if sessions_df.empty:
        st.info("No historical records stored in SQLite (`results/tree_monitoring.db`) yet.")
        return

    h1, h2, h3, h4 = st.columns(4)
    h1.metric("Stored Observations", len(sessions_df))
    h2.metric("Inspection Recommended Alerts", int((sessions_df["status"] == "Inspection recommended").sum()))
    h3.metric("Change Detected Alerts", int((sessions_df["status"] == "Change detected").sum()))
    h4.metric("Stable Observations", int((sessions_df["status"] == "Stable").sum()))

    display_cols = [
        "id",
        "tree_label",
        "video_filename",
        "created_at",
        "baseline_angle_deg",
        "final_angle_deg",
        "net_change_deg",
        "max_abs_change_deg",
        "movement_pattern",
        "status",
    ]
    available_cols = [c for c in display_cols if c in sessions_df.columns]
    history_view = sessions_df[available_cols].rename(
        columns={
            "id": "ID",
            "tree_label": "Tree ID",
            "video_filename": "Observation Video",
            "created_at": "Date",
            "baseline_angle_deg": "Baseline (°)",
            "final_angle_deg": "Final (°)",
            "net_change_deg": "Net Change (°)",
            "max_abs_change_deg": "Max Deviation (°)",
            "movement_pattern": "Pattern",
            "status": "Alert Category",
        }
    )
    st.dataframe(history_view, hide_index=True, **STRETCH_DF_KW)

    session_options = {
        f"#{row['id']} — {row['tree_label']} | {row['video_filename']} | {row['created_at']} ({row['status']})": int(row["id"])
        for _, row in sessions_df.iterrows()
    }
    selected_label = st.selectbox("Inspect Stored Observation", options=list(session_options.keys()))
    selected_id = session_options[selected_label]

    session_record = get_session_by_id(selected_id)
    if session_record is None:
        return

    meas_df = get_session_measurements(selected_id)
    info_c, del_c = st.columns([3.5, 1.0])
    with info_c:
        st.markdown(
            f"**Session UID:** `{session_record['session_uid']}` | "
            f"**Date:** `{session_record['created_at']}` | "
            f"**Alert:** `{session_record['status']}`"
        )
        st.caption(session_record["summary_notes"])
    with del_c:
        if st.button("Delete Record", type="secondary"):
            if delete_session(selected_id):
                st.success(f"Deleted record #{selected_id}.")
                st.rerun()

    saved_chart = session_record.get("chart_path")
    if saved_chart and Path(saved_chart).exists():
        st.image(saved_chart, caption=f"Stored Telemetry Chart (Observation #{selected_id})", **STRETCH_IMG_KW)

    if not meas_df.empty:
        with st.expander("Stored Frame Measurements (SQLite)", expanded=False):
            st.dataframe(meas_df, hide_index=True, **STRETCH_DF_KW)


def main() -> None:
    """Main Streamlit Environmental Monitoring Dashboard entry point."""
    _inject_custom_css()
    _init_session_state()

    st.markdown(
        """
        <div class="env-header">
            <h1>🌲 Single Tree Structural Change Monitoring System</h1>
            <p>Environmental Structural Monitoring Dashboard — Trunk Inclination, Storm Recovery &amp; SQLite Observation History</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    settings = _render_sidebar()

    # 1. Overview (Always visible at top)
    _render_overview_section(settings)

    # Video Ingestion & ROI Selection Setup
    _render_upload_and_roi_controls(settings)

    st.divider()
    # 2. Video Analysis
    _render_video_analysis_section()

    st.divider()
    # 3. Structural Change & 4. Graphs
    _render_structural_change_section()
    _render_graphs_section()

    st.divider()
    # 5. Storm Analysis & 6. Monitoring Result
    _render_storm_analysis_section()
    _render_monitoring_result_section()

    st.divider()
    # 7. Historical Records (SQLite)
    _render_historical_records_section()


if __name__ == "__main__":
    main()

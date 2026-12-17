"""SQLite persistence layer for Single Tree Structural Change Monitoring System.

Stores monitoring session metadata, ROI geometry, summary inclination metrics,
and per-frame structural measurement time series in results/tree_monitoring.db.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd

from change_detector import ChangeReport
from movement_analyzer import MovementSummary
from tree_selector import TreeROI
from video_processor import RESULTS_DIR, VideoMetadata, ensure_directories

DEFAULT_DB_PATH = RESULTS_DIR / "tree_monitoring.db"


def _connect(db_path: Optional[Path] = None) -> sqlite3.Connection:
    """Open a SQLite connection with foreign keys enabled."""
    ensure_directories()
    target = Path(db_path) if db_path else DEFAULT_DB_PATH
    conn = sqlite3.connect(str(target))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(db_path: Optional[Path] = None) -> Path:
    """Initialize SQLite tables if they do not already exist."""
    target = Path(db_path) if db_path else DEFAULT_DB_PATH
    with _connect(target) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS monitoring_sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_uid TEXT NOT NULL UNIQUE,
                tree_label TEXT NOT NULL,
                video_filename TEXT NOT NULL,
                video_path TEXT NOT NULL,
                created_at TEXT NOT NULL,
                duration_sec REAL NOT NULL,
                fps REAL NOT NULL,
                resolution TEXT NOT NULL,
                total_frames_analyzed INTEGER NOT NULL,
                roi_x INTEGER NOT NULL,
                roi_y INTEGER NOT NULL,
                roi_w INTEGER NOT NULL,
                roi_h INTEGER NOT NULL,
                baseline_angle_deg REAL NOT NULL,
                final_angle_deg REAL NOT NULL,
                net_change_deg REAL NOT NULL,
                max_abs_change_deg REAL NOT NULL,
                lean_rate_deg_per_sec REAL NOT NULL,
                mean_confidence REAL NOT NULL,
                movement_pattern TEXT NOT NULL,
                status TEXT NOT NULL,
                summary_notes TEXT NOT NULL,
                chart_path TEXT,
                report_path TEXT,
                csv_path TEXT
            );
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS frame_measurements (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id INTEGER NOT NULL,
                frame_index INTEGER NOT NULL,
                timestamp_sec REAL NOT NULL,
                angle_deg REAL NOT NULL,
                delta_angle_deg REAL NOT NULL,
                smoothed_angle_deg REAL NOT NULL,
                angular_velocity_deg_s REAL NOT NULL,
                lateral_offset_px REAL NOT NULL,
                confidence REAL NOT NULL,
                alert_level TEXT NOT NULL,
                FOREIGN KEY (session_id) REFERENCES monitoring_sessions(id) ON DELETE CASCADE
            );
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_frame_measurements_session
            ON frame_measurements(session_id, frame_index);
            """
        )
        conn.commit()
    return target


def save_monitoring_session(
    session_uid: str,
    tree_label: str,
    metadata: VideoMetadata,
    roi: TreeROI,
    summary: MovementSummary,
    change_report: ChangeReport,
    measurements_df: pd.DataFrame,
    chart_path: Optional[str] = None,
    report_path: Optional[str] = None,
    csv_path: Optional[str] = None,
    db_path: Optional[Path] = None,
) -> int:
    """Persist a completed monitoring session and its frame measurements to SQLite.

    Returns:
        Integer primary key ID of the inserted monitoring_sessions row.
    """
    init_db(db_path)
    created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    with _connect(db_path) as conn:
        # Replace existing record if re-saving the same session_uid
        conn.execute(
            "DELETE FROM monitoring_sessions WHERE session_uid = ?;",
            (session_uid,),
        )

        cursor = conn.execute(
            """
            INSERT INTO monitoring_sessions (
                session_uid, tree_label, video_filename, video_path, created_at,
                duration_sec, fps, resolution, total_frames_analyzed,
                roi_x, roi_y, roi_w, roi_h,
                baseline_angle_deg, final_angle_deg, net_change_deg,
                max_abs_change_deg, lean_rate_deg_per_sec, mean_confidence,
                movement_pattern, status, summary_notes,
                chart_path, report_path, csv_path
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                session_uid,
                tree_label,
                metadata.filename,
                metadata.filepath,
                created_at,
                metadata.duration_sec,
                metadata.fps,
                metadata.resolution,
                summary.total_frames_analyzed,
                roi.x,
                roi.y,
                roi.w,
                roi.h,
                change_report.baseline_angle_deg,
                change_report.current_angle_deg,
                change_report.difference_from_baseline_deg,
                change_report.max_difference_from_baseline_deg,
                summary.lean_rate_deg_per_sec,
                summary.mean_confidence,
                change_report.movement_pattern,
                change_report.overall_status,
                change_report.recommendation,
                chart_path,
                report_path,
                csv_path,
            ),
        )
        session_id = int(cursor.lastrowid)

        # Store only reliable measurements with complete baseline-relative values
        valid_rows = measurements_df[
            measurements_df["angle_deg"].notna()
            & measurements_df["delta_angle_deg"].notna()
            & measurements_df["smoothed_angle_deg"].notna()
        ]
        rows_to_insert = [
            (
                session_id,
                int(row["frame_index"]),
                float(row["timestamp_sec"]),
                float(row["angle_deg"]),
                float(row["delta_angle_deg"]),
                float(row["smoothed_angle_deg"]),
                float(row["angular_velocity_deg_s"]) if not pd.isna(row["angular_velocity_deg_s"]) else 0.0,
                float(row["lateral_offset_px"]) if not pd.isna(row["lateral_offset_px"]) else 0.0,
                float(row["confidence"]),
                str(row["alert_level"]),
            )
            for _, row in valid_rows.iterrows()
        ]
        conn.executemany(
            """
            INSERT INTO frame_measurements (
                session_id, frame_index, timestamp_sec, angle_deg,
                delta_angle_deg, smoothed_angle_deg, angular_velocity_deg_s,
                lateral_offset_px, confidence, alert_level
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            rows_to_insert,
        )
        conn.commit()
    return session_id


def get_all_sessions(db_path: Optional[Path] = None) -> pd.DataFrame:
    """Fetch all stored monitoring sessions ordered from newest to oldest."""
    init_db(db_path)
    with _connect(db_path) as conn:
        return pd.read_sql_query(
            """
            SELECT
                id, session_uid, tree_label, video_filename, created_at,
                duration_sec, resolution, total_frames_analyzed,
                baseline_angle_deg, final_angle_deg, net_change_deg,
                max_abs_change_deg, lean_rate_deg_per_sec, mean_confidence,
                movement_pattern, status
            FROM monitoring_sessions
            ORDER BY id DESC;
            """,
            conn,
        )


def get_session_by_id(
    session_id: int,
    db_path: Optional[Path] = None,
) -> Optional[Dict[str, Any]]:
    """Fetch a single monitoring session record by integer ID."""
    init_db(db_path)
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM monitoring_sessions WHERE id = ?;",
            (int(session_id),),
        ).fetchone()
        return dict(row) if row is not None else None


def get_session_measurements(
    session_id: int,
    db_path: Optional[Path] = None,
) -> pd.DataFrame:
    """Fetch all frame-level measurements for a stored monitoring session."""
    init_db(db_path)
    with _connect(db_path) as conn:
        return pd.read_sql_query(
            """
            SELECT
                frame_index, timestamp_sec, angle_deg, delta_angle_deg,
                smoothed_angle_deg, angular_velocity_deg_s,
                lateral_offset_px, confidence, alert_level
            FROM frame_measurements
            WHERE session_id = ?
            ORDER BY frame_index ASC;
            """,
            conn,
            params=(int(session_id),),
        )


def delete_session(session_id: int, db_path: Optional[Path] = None) -> bool:
    """Delete a monitoring session and cascade-delete its frame measurements."""
    init_db(db_path)
    with _connect(db_path) as conn:
        cursor = conn.execute(
            "DELETE FROM monitoring_sessions WHERE id = ?;",
            (int(session_id),),
        )
        conn.commit()
        return cursor.rowcount > 0

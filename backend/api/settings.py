from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field

from ..auth import get_current_user, require_admin
from ..database import get_db, row_to_dict

router = APIRouter(prefix="/settings", tags=["settings"])

_SETTINGS_SELECT = """
    SELECT ai_detection, realtime_alerts, auto_logging, camera_monitoring,
           crowd_threshold, confidence_threshold, alert_timeout
    FROM settings
    WHERE id = 1
"""


class SettingsOut(BaseModel):
    ai_detection: bool
    realtime_alerts: bool
    auto_logging: bool
    camera_monitoring: bool
    crowd_threshold: int
    confidence_threshold: int
    alert_timeout: int


class SettingsUpdate(BaseModel):
    ai_detection: bool
    realtime_alerts: bool
    auto_logging: bool
    camera_monitoring: bool
    crowd_threshold: int = Field(..., ge=0, le=100)
    confidence_threshold: int = Field(..., ge=0, le=100)
    alert_timeout: int = Field(..., ge=1, le=30)


def _row_to_settings(row: dict) -> SettingsOut:
    return SettingsOut(
        ai_detection=bool(row["ai_detection"]),
        realtime_alerts=bool(row["realtime_alerts"]),
        auto_logging=bool(row["auto_logging"]),
        camera_monitoring=bool(row["camera_monitoring"]),
        crowd_threshold=int(row["crowd_threshold"]),
        confidence_threshold=int(row["confidence_threshold"]),
        alert_timeout=int(row["alert_timeout"]),
    )


def _load_settings(conn) -> dict | None:
    return row_to_dict(conn.execute(_SETTINGS_SELECT).fetchone())


@router.get("", response_model=SettingsOut)
def get_settings(_user: dict = Depends(get_current_user)) -> SettingsOut:
    with get_db() as conn:
        row = _load_settings(conn)
    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Settings not found")
    return _row_to_settings(row)


@router.put("", response_model=SettingsOut)
def put_settings(payload: SettingsUpdate, _admin: dict = Depends(require_admin)) -> SettingsOut:
    with get_db() as conn:
        existing = _load_settings(conn)
        if existing is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Settings not found")
        conn.execute(
            """
            UPDATE settings SET
                ai_detection = ?,
                realtime_alerts = ?,
                auto_logging = ?,
                camera_monitoring = ?,
                crowd_threshold = ?,
                confidence_threshold = ?,
                alert_timeout = ?
            WHERE id = 1
            """,
            (
                int(payload.ai_detection),
                int(payload.realtime_alerts),
                int(payload.auto_logging),
                int(payload.camera_monitoring),
                payload.crowd_threshold,
                payload.confidence_threshold,
                payload.alert_timeout,
            ),
        )
        updated = _load_settings(conn)
    if updated is None:
        raise HTTPException(status_code=500, detail="Settings were not updated")
    return _row_to_settings(updated)

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request
from pydantic import BaseModel

from ..database import get_db, rows_to_dicts

router = APIRouter(prefix="/cameras", tags=["cameras"])


class CameraOut(BaseModel):
    id: str
    station: str | None = None
    platform: str | None = None
    status: str | None = None
    detection: str | None = None
    confidence: float | None = None
    last_updated: str | None = None
    source_type: str | None = None
    frames: int | None = None
    stream_error: str | None = None
    live: bool = False


@router.get("", response_model=list[CameraOut])
def list_cameras(request: Request) -> list[CameraOut]:
    with get_db() as conn:
        rows = conn.execute(
            """
            SELECT id, station, platform, status, detection, confidence, last_updated
            FROM cameras
            ORDER BY id
            """
        ).fetchall()
        cameras = rows_to_dicts(rows)
    health_by_id = _stream_health(request)
    return [CameraOut.model_validate(_with_stream(camera, health_by_id)) for camera in cameras]


def _stream_health(request: Request) -> dict[str, dict[str, Any]]:
    streams = getattr(request.app.state, "streams", None)
    if streams is None:
        return {}
    try:
        return {row["camera_id"]: row for row in streams.public_status()}
    except Exception:
        return {}


def _with_stream(camera: dict[str, Any], health_by_id: dict[str, dict[str, Any]]) -> dict[str, Any]:
    record = dict(camera)
    health = health_by_id.get(str(record.get("id") or ""))
    if health:
        record["status"] = health.get("status") or "Offline"
        record["source_type"] = health.get("source_type")
        record["frames"] = health.get("frames")
        record["stream_error"] = health.get("last_error")
        record["live"] = record["status"] != "Offline"
        return record
    record["status"] = "Offline"
    record["live"] = False
    record["source_type"] = None
    record["frames"] = 0
    record["stream_error"] = None
    return record

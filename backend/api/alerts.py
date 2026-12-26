from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from ..database import get_db, row_to_dict, rows_to_dicts
from ..services.event_manager import EventManager

router = APIRouter(prefix="/alerts", tags=["alerts"])


class AlertOut(BaseModel):
    id: str
    type: str | None = None
    severity: str | None = None
    time: str | None = None
    station: str | None = None
    platform: str | None = None
    camera: str | None = None
    confidence: float | None = None
    status: str | None = None
    description: str | None = None


class AlertStatusUpdate(BaseModel):
    status: str


_ALERT_SELECT = """
    SELECT id, type, severity, time, station, platform,
           camera, confidence, status, description
    FROM alerts
"""


@router.get("", response_model=list[AlertOut])
def list_alerts() -> list[AlertOut]:
    with get_db() as conn:
        rows = conn.execute(_ALERT_SELECT + " ORDER BY id").fetchall()
        return [AlertOut.model_validate(row) for row in rows_to_dicts(rows)]


@router.patch("/{alert_id}", response_model=AlertOut)
def update_alert(alert_id: str, payload: AlertStatusUpdate, request: Request) -> AlertOut:
    with get_db() as conn:
        existing = conn.execute(
            _ALERT_SELECT + " WHERE id = ?",
            (alert_id,),
        ).fetchone()
        if existing is None:
            raise HTTPException(status_code=404, detail="Alert not found")
        previous = existing["status"]
        conn.execute(
            "UPDATE alerts SET status = ? WHERE id = ?",
            (payload.status, alert_id),
        )
        row = conn.execute(_ALERT_SELECT + " WHERE id = ?", (alert_id,)).fetchone()
        updated = row_to_dict(row)
        if updated is None:
            raise HTTPException(status_code=500, detail="Alert was not updated")
    manager: EventManager | None = getattr(request.app.state, "events", None)
    if manager is not None:
        manager.publish_alert_status(updated, previous_status=previous)
    return AlertOut.model_validate(updated)

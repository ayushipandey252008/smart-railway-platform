from __future__ import annotations

import sqlite3

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from ..database import get_db, row_to_dict, rows_to_dicts

router = APIRouter(prefix="/incidents", tags=["incidents"])


class IncidentCreate(BaseModel):
    incident_type: str
    station: str
    platform: str
    camera: str = "N/A"
    description: str = ""
    time: str = Field(..., description="Display time, e.g. 10:23 AM")


class IncidentOut(BaseModel):
    id: int
    incident_type: str | None = None
    station: str | None = None
    platform: str | None = None
    camera: str | None = None
    description: str | None = None
    time: str | None = None


@router.get("", response_model=list[IncidentOut])
def list_incidents() -> list[IncidentOut]:
    with get_db() as conn:
        rows = conn.execute(
            """
            SELECT id, incident_type, station, platform,
                   COALESCE(camera, 'N/A') AS camera, description, time
            FROM incidents
            ORDER BY id DESC
            """
        ).fetchall()
        return [IncidentOut.model_validate(row) for row in rows_to_dicts(rows)]


def _normalize_camera(camera: str) -> str | None:
    value = (camera or "").strip()
    if not value or value.upper() == "N/A":
        return None
    return value


@router.post("", response_model=IncidentOut, status_code=201)
def create_incident(incident: IncidentCreate) -> IncidentOut:
    payload = incident.model_dump()
    payload["camera"] = _normalize_camera(payload.get("camera") or "")
    try:
        with get_db() as conn:
            cursor = conn.execute(
                """
                INSERT INTO incidents (incident_type, station, platform, camera, description, time)
                VALUES (:incident_type, :station, :platform, :camera, :description, :time)
                """,
                payload,
            )
            row = conn.execute(
                """
                SELECT id, incident_type, station, platform,
                       COALESCE(camera, 'N/A') AS camera, description, time
                FROM incidents
                WHERE id = ?
                """,
                (cursor.lastrowid,),
            ).fetchone()
            created = row_to_dict(row)
    except sqlite3.IntegrityError:
        raise HTTPException(status_code=400, detail="Invalid station or camera reference")
    if created is None:
        raise HTTPException(status_code=500, detail="Incident was not saved")
    return IncidentOut.model_validate(created)

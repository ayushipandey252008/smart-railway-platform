from __future__ import annotations

from fastapi import APIRouter
from pydantic import BaseModel

from ..database import get_db, rows_to_dicts

router = APIRouter(prefix="/stations", tags=["stations"])


class StationOut(BaseModel):
    name: str
    city: str | None = None
    cameras: int | None = None
    active_alerts: int | None = None
    crowd_level: str | None = None
    status: str | None = None


@router.get("", response_model=list[StationOut])
def list_stations() -> list[StationOut]:
    with get_db() as conn:
        rows = conn.execute(
            """
            SELECT
                s.name,
                s.city,
                (SELECT COUNT(*) FROM cameras c WHERE c.station = s.name) AS cameras,
                (
                    SELECT COUNT(*) FROM alerts a
                    WHERE a.station = s.name AND IFNULL(a.status, '') = 'Active'
                ) AS active_alerts,
                CASE
                    WHEN (
                        SELECT COUNT(*) FROM cameras c
                        WHERE c.station = s.name
                          AND c.detection IN ('High Crowd', 'High Crowd Density')
                    ) > 0 THEN 'High'
                    WHEN (
                        SELECT COUNT(*) FROM alerts a
                        WHERE a.station = s.name AND IFNULL(a.status, '') = 'Active'
                    ) > 0 THEN 'Medium'
                    ELSE 'Low'
                END AS crowd_level,
                CASE
                    WHEN (
                        SELECT COUNT(*) FROM alerts a
                        WHERE a.station = s.name
                          AND IFNULL(a.status, '') = 'Active'
                          AND a.severity = 'High'
                    ) > 0 THEN 'Critical'
                    WHEN (
                        SELECT COUNT(*) FROM alerts a
                        WHERE a.station = s.name AND IFNULL(a.status, '') = 'Active'
                    ) > 0 THEN 'Warning'
                    ELSE 'Safe'
                END AS status
            FROM stations s
            ORDER BY name
            """
        ).fetchall()
        return [StationOut.model_validate(row) for row in rows_to_dicts(rows)]

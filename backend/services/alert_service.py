"""Persist AlertCandidate rows into SQLite. Does not run models or FastAPI."""

from __future__ import annotations

import logging
import re
import sqlite3
from ai.types import AlertCandidate

from ..schema import utc_now

logger = logging.getLogger(__name__)

ALERT_PREFIX = "ALRT-"


class AlertPersistError(Exception):
    """Raised when an alert cannot be written."""


class AlertService:
    """Inserts generator output using the caller's transaction."""

    def persist(
        self,
        conn: sqlite3.Connection,
        candidates: list[AlertCandidate],
        *,
        camera: dict,
        realtime: bool = True,
    ) -> list[dict]:
        if not realtime:
            logger.info("realtime alerts disabled; skipping %s candidate(s)", len(candidates))
            return []
        stored: list[dict] = []
        station = camera.get("station") or ""
        platform = camera.get("platform") or ""
        camera_id = camera.get("id") or ""
        for candidate in candidates:
            row = self._row_from_candidate(
                candidate,
                camera_id=camera_id,
                station=station,
                platform=platform,
            )
            if row is None:
                continue
            row["id"] = next_alert_id(conn)
            try:
                conn.execute(
                    """
                    INSERT INTO alerts (
                        id, type, severity, time, station, platform,
                        camera, confidence, status, description
                    ) VALUES (
                        :id, :type, :severity, :time, :station, :platform,
                        :camera, :confidence, :status, :description
                    )
                    """,
                    row,
                )
            except sqlite3.IntegrityError as exc:
                logger.exception("alert insert failed for %s", row["id"])
                raise AlertPersistError(str(exc)) from exc
            stored.append(row)
            logger.info(
                "stored alert %s type=%s camera=%s confidence=%s",
                row["id"],
                row["type"],
                row["camera"],
                row["confidence"],
            )
        return stored

    def _row_from_candidate(
        self,
        candidate: AlertCandidate,
        *,
        camera_id: str,
        station: str,
        platform: str,
    ) -> dict | None:
        event_type = (candidate.type or "").strip()
        if not event_type:
            logger.warning("dropping alert candidate with empty type")
            return None
        cam = (candidate.camera or camera_id or "").strip()
        if not cam:
            logger.warning("dropping alert candidate without camera")
            return None
        confidence = _bounded_confidence(candidate.confidence)
        if confidence is None:
            logger.warning("dropping alert candidate with invalid confidence")
            return None
        return {
            "type": event_type[:120],
            "severity": (candidate.severity or "Medium")[:32],
            "time": (candidate.time or _clock())[:32],
            "station": (candidate.station or station) or None,
            "platform": (candidate.platform or platform) or None,
            "camera": cam,
            "confidence": confidence,
            "status": (candidate.status or "Active")[:32],
            "description": (candidate.description or "")[:2000],
        }


def next_alert_id(conn: sqlite3.Connection) -> str:
    return _next_prefixed_id(conn, "alerts", ALERT_PREFIX)


def next_detection_id(conn: sqlite3.Connection) -> str:
    return _next_prefixed_id(conn, "detections", "DET-")


def _next_prefixed_id(conn: sqlite3.Connection, table: str, prefix: str) -> str:
    rows = conn.execute(f"SELECT id FROM {table} WHERE id LIKE ?", (f"{prefix}%",)).fetchall()
    highest = 0
    for row in rows:
        match = re.match(rf"^{re.escape(prefix)}(\d+)$", str(row["id"]), re.IGNORECASE)
        if match:
            highest = max(highest, int(match.group(1)))
    return f"{prefix}{highest + 1:03d}"


def _bounded_confidence(value: object) -> float | None:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    if number != number or number < 0 or number > 100:
        return None
    return round(number, 1)


def _clock() -> str:
    stamp = utc_now()
    return stamp[11:16] if len(stamp) >= 16 else stamp

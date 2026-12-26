"""Seed railway.db from the existing frontend mock datasets.

Inserts only columns that already exist on each table. Extra mock fields
(camera name/live, station lat/lon) are skipped so the schema stays unchanged.
Re-runs use INSERT OR IGNORE on primary keys to avoid duplicates.

Camera inventory is seeded without fabricated detections or live status.
Alerts are not seeded — those rows must come from the inference pipeline
or an operator-recorded incident.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FRONTEND = ROOT / "frontend"
if str(FRONTEND) not in sys.path:
    sys.path.insert(0, str(FRONTEND))

from data.mock_cameras import CAMERAS
from data.mock_stations import STATIONS
from data.mock_users import USERS

from backend import database as database_mod
from backend.auth import DEMO_PASSWORD, hash_password
from backend.database import get_db

CAMERA_COLUMNS = ("id", "station", "platform", "status", "detection", "confidence", "last_updated")
STATION_COLUMNS = ("name", "city", "cameras", "active_alerts", "crowd_level", "status")
USER_COLUMNS = ("name", "role", "station", "status", "last_login")
SEED_ALERT_IDS = tuple(f"ALRT-{index:03d}" for index in range(1, 6))


def _project(record: dict, columns: tuple[str, ...]) -> dict:
    return {column: record[column] for column in columns}


def _insert_many(conn, table: str, columns: tuple[str, ...], records: list[dict]) -> int:
    placeholders = ", ".join(f":{column}" for column in columns)
    sql = (
        f"INSERT OR IGNORE INTO {table} ({', '.join(columns)}) "
        f"VALUES ({placeholders})"
    )
    before = conn.total_changes
    conn.executemany(sql, [_project(record, columns) for record in records])
    return conn.total_changes - before


def _count(conn, table: str) -> int:
    return conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]


def _camera_inventory() -> list[dict]:
    return [
        {
            "id": camera["id"],
            "station": camera["station"],
            "platform": camera["platform"],
            "status": "Offline",
            "detection": "N/A",
            "confidence": 0,
            "last_updated": None,
        }
        for camera in CAMERAS
    ]


def _station_inventory() -> list[dict]:
    camera_counts: dict[str, int] = {}
    for camera in CAMERAS:
        name = str(camera.get("station") or "")
        camera_counts[name] = camera_counts.get(name, 0) + 1
    return [
        {
            "name": station["name"],
            "city": station["city"],
            "cameras": camera_counts.get(station["name"], 0),
            "active_alerts": 0,
            "crowd_level": "Low",
            "status": "Safe",
        }
        for station in STATIONS
    ]


def refresh_station_stats(conn) -> None:
    """Recompute station camera/alert totals from live tables."""
    conn.execute(
        """
        UPDATE stations SET
            cameras = (
                SELECT COUNT(*) FROM cameras WHERE cameras.station = stations.name
            ),
            active_alerts = (
                SELECT COUNT(*) FROM alerts
                WHERE alerts.station = stations.name
                  AND IFNULL(alerts.status, '') = 'Active'
            )
        """
    )
    conn.execute(
        """
        UPDATE stations SET
            status = CASE
                WHEN (
                    SELECT COUNT(*) FROM alerts
                    WHERE alerts.station = stations.name
                      AND IFNULL(alerts.status, '') = 'Active'
                      AND alerts.severity = 'High'
                ) > 0 THEN 'Critical'
                WHEN active_alerts > 0 THEN 'Warning'
                ELSE 'Safe'
            END,
            crowd_level = CASE
                WHEN (
                    SELECT COUNT(*) FROM cameras
                    WHERE cameras.station = stations.name
                      AND cameras.detection IN ('High Crowd', 'High Crowd Density')
                ) > 0 THEN 'High'
                WHEN active_alerts > 0 THEN 'Medium'
                ELSE 'Low'
            END
        """
    )


def sanitize_unverified_inventory(conn) -> dict[str, int]:
    """Drop fabricated seed detections/alerts that were never produced by inference."""
    cameras = conn.execute(
        """
        UPDATE cameras
        SET detection = 'N/A', confidence = 0
        WHERE id NOT IN (SELECT DISTINCT camera FROM detections WHERE camera IS NOT NULL)
          AND IFNULL(detection, 'N/A') NOT IN ('N/A', '')
        """
    )
    placeholders = ", ".join("?" for _ in SEED_ALERT_IDS)
    alerts = conn.execute(
        f"""
        DELETE FROM alerts
        WHERE id IN ({placeholders})
          AND id NOT IN (SELECT alert_id FROM detections WHERE alert_id IS NOT NULL)
        """,
        SEED_ALERT_IDS,
    )
    refresh_station_stats(conn)
    return {
        "cameras_cleared": cameras.rowcount if cameras.rowcount is not None else 0,
        "alerts_removed": alerts.rowcount if alerts.rowcount is not None else 0,
    }


def seed() -> dict[str, int]:
    db_path = database_mod.DB_PATH
    if not db_path.exists():
        raise FileNotFoundError(f"Database not found: {db_path}")

    with get_db() as conn:
        inserted = {
            "stations": _insert_many(conn, "stations", STATION_COLUMNS, _station_inventory()),
            "cameras": _insert_many(conn, "cameras", CAMERA_COLUMNS, _camera_inventory()),
            "users": _insert_many(conn, "users", USER_COLUMNS, USERS),
        }
        sanitised = sanitize_unverified_inventory(conn)
        empty = conn.execute(
            "SELECT name FROM users WHERE password_hash IS NULL OR password_hash = ''"
        ).fetchall()
        for row in empty:
            conn.execute(
                "UPDATE users SET password_hash = ? WHERE name = ?",
                (hash_password(DEMO_PASSWORD), row["name"]),
            )
        counts = {
            table: _count(conn, table)
            for table in ("cameras", "alerts", "stations", "users")
        }

    print(f"Database: {db_path}")
    for table in ("cameras", "alerts", "stations", "users"):
        inserted_count = inserted.get(table, 0)
        print(f"{table}: inserted {inserted_count}, total {counts[table]}")
    print(
        "sanitised: "
        f"cameras_cleared={sanitised['cameras_cleared']} "
        f"alerts_removed={sanitised['alerts_removed']}"
    )
    return counts


if __name__ == "__main__":
    seed()

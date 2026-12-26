"""
SQLite database helper.

This module is intentionally minimal for the first version of the platform.
The dashboard works fully from mock data even if the database is empty or
missing; this module exists so a future version can persist real
cameras/alerts/stations/incidents/users without changing the UI layer.
"""

from __future__ import annotations
import sqlite3
from pathlib import Path
from contextlib import contextmanager

DB_PATH = Path(__file__).resolve().parent.parent.parent / "database" / "railway.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS cameras (
    id TEXT PRIMARY KEY,
    station TEXT,
    platform TEXT,
    status TEXT,
    detection TEXT,
    confidence REAL,
    last_updated TEXT
);

CREATE TABLE IF NOT EXISTS alerts (
    id TEXT PRIMARY KEY,
    type TEXT,
    severity TEXT,
    time TEXT,
    station TEXT,
    platform TEXT,
    camera TEXT,
    confidence REAL,
    status TEXT,
    description TEXT
);

CREATE TABLE IF NOT EXISTS stations (
    name TEXT PRIMARY KEY,
    city TEXT,
    cameras INTEGER,
    active_alerts INTEGER,
    crowd_level TEXT,
    status TEXT
);

CREATE TABLE IF NOT EXISTS incidents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    incident_type TEXT,
    station TEXT,
    platform TEXT,
    camera TEXT,
    description TEXT,
    time TEXT
);

CREATE TABLE IF NOT EXISTS users (
    name TEXT PRIMARY KEY,
    role TEXT,
    station TEXT,
    status TEXT,
    last_login TEXT,
    password_hash TEXT
);
"""


def init_db() -> None:
    """Create the database file and tables if they do not already exist."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        conn.executescript(SCHEMA)
        conn.commit()


@contextmanager
def get_connection():
    """Context-managed SQLite connection with row access by column name."""
    init_db()
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()


def save_incident(incident: dict) -> None:
    """Persist an operator-recorded incident to the database."""
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO incidents (incident_type, station, platform, camera, description, time)
            VALUES (:incident_type, :station, :platform, :camera, :description, :time)
            """,
            incident,
        )
        conn.commit()


def load_incidents() -> list[dict]:
    with get_connection() as conn:
        rows = conn.execute("SELECT * FROM incidents ORDER BY id DESC").fetchall()
        return [dict(r) for r in rows]

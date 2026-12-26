"""Relational SQLite schema: FKs, indexes, timestamps, and idempotent upgrades."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone

UTC_NOW_SQL = "datetime('now')"


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


INDEXES = (
    "CREATE INDEX IF NOT EXISTS ix_cameras_station ON cameras (station)",
    "CREATE INDEX IF NOT EXISTS ix_cameras_status ON cameras (status)",
    "CREATE INDEX IF NOT EXISTS ix_alerts_station ON alerts (station)",
    "CREATE INDEX IF NOT EXISTS ix_alerts_camera ON alerts (camera)",
    "CREATE INDEX IF NOT EXISTS ix_alerts_status ON alerts (status)",
    "CREATE INDEX IF NOT EXISTS ix_alerts_severity ON alerts (severity)",
    "CREATE INDEX IF NOT EXISTS ix_incidents_station ON incidents (station)",
    "CREATE INDEX IF NOT EXISTS ix_incidents_camera ON incidents (camera)",
    "CREATE INDEX IF NOT EXISTS ix_users_station ON users (station)",
    "CREATE INDEX IF NOT EXISTS ix_users_role ON users (role)",
    "CREATE INDEX IF NOT EXISTS ix_users_status ON users (status)",
    "CREATE INDEX IF NOT EXISTS ix_detections_camera ON detections (camera)",
    "CREATE INDEX IF NOT EXISTS ix_detections_type ON detections (event_type)",
    "CREATE INDEX IF NOT EXISTS ix_detections_verified ON detections (verified)",
    "CREATE INDEX IF NOT EXISTS ix_detections_created ON detections (created_at)",
)

TRIGGERS = (
    """
    CREATE TRIGGER IF NOT EXISTS trg_stations_updated_at
    AFTER UPDATE ON stations
    FOR EACH ROW WHEN NEW.updated_at = OLD.updated_at
    BEGIN
        UPDATE stations SET updated_at = datetime('now') WHERE name = NEW.name;
    END
    """,
    """
    CREATE TRIGGER IF NOT EXISTS trg_cameras_updated_at
    AFTER UPDATE ON cameras
    FOR EACH ROW WHEN NEW.updated_at = OLD.updated_at
    BEGIN
        UPDATE cameras SET updated_at = datetime('now') WHERE id = NEW.id;
    END
    """,
    """
    CREATE TRIGGER IF NOT EXISTS trg_alerts_updated_at
    AFTER UPDATE ON alerts
    FOR EACH ROW WHEN NEW.updated_at = OLD.updated_at
    BEGIN
        UPDATE alerts SET updated_at = datetime('now') WHERE id = NEW.id;
    END
    """,
    """
    CREATE TRIGGER IF NOT EXISTS trg_incidents_updated_at
    AFTER UPDATE ON incidents
    FOR EACH ROW WHEN NEW.updated_at = OLD.updated_at
    BEGIN
        UPDATE incidents SET updated_at = datetime('now') WHERE id = NEW.id;
    END
    """,
    """
    CREATE TRIGGER IF NOT EXISTS trg_users_updated_at
    AFTER UPDATE ON users
    FOR EACH ROW WHEN NEW.updated_at = OLD.updated_at
    BEGIN
        UPDATE users SET updated_at = datetime('now') WHERE name = NEW.name;
    END
    """,
    """
    CREATE TRIGGER IF NOT EXISTS trg_settings_updated_at
    AFTER UPDATE ON settings
    FOR EACH ROW WHEN NEW.updated_at = OLD.updated_at
    BEGIN
        UPDATE settings SET updated_at = datetime('now') WHERE id = NEW.id;
    END
    """,
    """
    CREATE TRIGGER IF NOT EXISTS trg_detections_updated_at
    AFTER UPDATE ON detections
    FOR EACH ROW WHEN NEW.updated_at = OLD.updated_at
    BEGIN
        UPDATE detections SET updated_at = datetime('now') WHERE id = NEW.id;
    END
    """,
)

CREATE_STATIONS = """
CREATE TABLE stations (
    name TEXT PRIMARY KEY,
    city TEXT,
    cameras INTEGER,
    active_alerts INTEGER,
    crowd_level TEXT,
    status TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
)
"""

CREATE_CAMERAS = """
CREATE TABLE cameras (
    id TEXT PRIMARY KEY,
    station TEXT NOT NULL REFERENCES stations(name) ON UPDATE CASCADE ON DELETE RESTRICT,
    platform TEXT,
    status TEXT,
    detection TEXT,
    confidence REAL,
    last_updated TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
)
"""

CREATE_USERS = """
CREATE TABLE users (
    name TEXT PRIMARY KEY,
    role TEXT,
    station TEXT REFERENCES stations(name) ON UPDATE CASCADE ON DELETE RESTRICT,
    status TEXT,
    last_login TEXT,
    password_hash TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
)
"""

CREATE_ALERTS = """
CREATE TABLE alerts (
    id TEXT PRIMARY KEY,
    type TEXT,
    severity TEXT,
    time TEXT,
    station TEXT REFERENCES stations(name) ON UPDATE CASCADE ON DELETE RESTRICT,
    platform TEXT,
    camera TEXT REFERENCES cameras(id) ON UPDATE CASCADE ON DELETE RESTRICT,
    confidence REAL,
    status TEXT,
    description TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
)
"""

CREATE_INCIDENTS = """
CREATE TABLE incidents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    incident_type TEXT,
    station TEXT REFERENCES stations(name) ON UPDATE CASCADE ON DELETE RESTRICT,
    platform TEXT,
    camera TEXT REFERENCES cameras(id) ON UPDATE CASCADE ON DELETE SET NULL,
    description TEXT,
    time TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
)
"""

CREATE_DETECTIONS = """
CREATE TABLE detections (
    id TEXT PRIMARY KEY,
    camera TEXT NOT NULL REFERENCES cameras(id) ON UPDATE CASCADE ON DELETE RESTRICT,
    station TEXT REFERENCES stations(name) ON UPDATE CASCADE ON DELETE RESTRICT,
    platform TEXT,
    event_type TEXT NOT NULL,
    severity TEXT,
    confidence REAL,
    bbox TEXT,
    track_id INTEGER,
    frame_index INTEGER,
    timestamp REAL,
    verified INTEGER NOT NULL DEFAULT 0,
    source TEXT,
    extras TEXT,
    alert_id TEXT REFERENCES alerts(id) ON UPDATE CASCADE ON DELETE SET NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
)
"""

CREATE_SETTINGS = """
CREATE TABLE settings (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    ai_detection INTEGER NOT NULL DEFAULT 1,
    realtime_alerts INTEGER NOT NULL DEFAULT 1,
    auto_logging INTEGER NOT NULL DEFAULT 1,
    camera_monitoring INTEGER NOT NULL DEFAULT 1,
    crowd_threshold INTEGER NOT NULL DEFAULT 75,
    confidence_threshold INTEGER NOT NULL DEFAULT 80,
    alert_timeout INTEGER NOT NULL DEFAULT 5,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
)
"""


def _table_names(conn: sqlite3.Connection) -> set[str]:
    rows = conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
    ).fetchall()
    return {row[0] for row in rows}


def _columns(conn: sqlite3.Connection, table: str) -> list[str]:
    return [row[1] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()]


def has_relational_schema(conn: sqlite3.Connection) -> bool:
    if "cameras" not in _table_names(conn):
        return False
    fks = conn.execute("PRAGMA foreign_key_list(cameras)").fetchall()
    cols = set(_columns(conn, "cameras"))
    return bool(fks) and "created_at" in cols and "updated_at" in cols


def _copy_table(conn: sqlite3.Connection, source: str, dest: str, dest_columns: list[str]) -> None:
    if source not in _table_names(conn):
        return
    shared = [col for col in dest_columns if col in _columns(conn, source)]
    if not shared:
        return
    cols = ", ".join(shared)
    conn.execute(f"INSERT INTO {dest} ({cols}) SELECT {cols} FROM {source}")


def _replace_table(conn: sqlite3.Connection, name: str, create_sql: str, dest_columns: list[str]) -> None:
    tmp = f"{name}__new"
    conn.execute(f"DROP TABLE IF EXISTS {tmp}")
    conn.execute(create_sql.replace(f"CREATE TABLE {name}", f"CREATE TABLE {tmp}", 1))
    _copy_table(conn, name, tmp, dest_columns)
    conn.execute(f"DROP TABLE IF EXISTS {name}")
    conn.execute(f"ALTER TABLE {tmp} RENAME TO {name}")


def _ensure_indexes_and_triggers(conn: sqlite3.Connection) -> None:
    for statement in INDEXES:
        conn.execute(statement)
    for statement in TRIGGERS:
        conn.execute(statement)


def _ensure_detections_table(conn: sqlite3.Connection) -> None:
    """Idempotent detections table for inference events. Safe on already-upgraded DBs."""
    if "detections" not in _table_names(conn):
        conn.execute(CREATE_DETECTIONS)


def ensure_detections_table(conn: sqlite3.Connection) -> None:
    _ensure_detections_table(conn)
    _ensure_indexes_and_triggers(conn)


def _ensure_settings_row(conn: sqlite3.Connection) -> None:
    row = conn.execute("SELECT id FROM settings WHERE id = 1").fetchone()
    if row is None:
        conn.execute(
            """
            INSERT INTO settings (
                id, ai_detection, realtime_alerts, auto_logging, camera_monitoring,
                crowd_threshold, confidence_threshold, alert_timeout
            ) VALUES (1, 1, 1, 1, 1, 75, 80, 5)
            """
        )


def create_fresh_schema(conn: sqlite3.Connection) -> None:
    conn.execute("PRAGMA foreign_keys = OFF")
    for statement in (
        CREATE_STATIONS,
        CREATE_CAMERAS,
        CREATE_USERS,
        CREATE_ALERTS,
        CREATE_INCIDENTS,
        CREATE_SETTINGS,
        CREATE_DETECTIONS,
    ):
        conn.execute(statement)
    _ensure_indexes_and_triggers(conn)
    _ensure_settings_row(conn)
    conn.execute("PRAGMA foreign_keys = ON")


def upgrade_relational_schema(conn: sqlite3.Connection) -> None:
    """Rebuild existing tables in place, copying current rows."""
    if has_relational_schema(conn):
        _ensure_detections_table(conn)
        _ensure_indexes_and_triggers(conn)
        _ensure_settings_row(conn)
        return

    names = _table_names(conn)
    if not names:
        create_fresh_schema(conn)
        return

    conn.execute("PRAGMA foreign_keys = OFF")
    _replace_table(
        conn,
        "stations",
        CREATE_STATIONS,
        ["name", "city", "cameras", "active_alerts", "crowd_level", "status", "created_at", "updated_at"],
    )
    _replace_table(
        conn,
        "cameras",
        CREATE_CAMERAS,
        ["id", "station", "platform", "status", "detection", "confidence", "last_updated", "created_at", "updated_at"],
    )
    _replace_table(
        conn,
        "users",
        CREATE_USERS,
        ["name", "role", "station", "status", "last_login", "password_hash", "created_at", "updated_at"],
    )
    _replace_table(
        conn,
        "alerts",
        CREATE_ALERTS,
        [
            "id",
            "type",
            "severity",
            "time",
            "station",
            "platform",
            "camera",
            "confidence",
            "status",
            "description",
            "created_at",
            "updated_at",
        ],
    )
    sequence = None
    try:
        sequence = conn.execute(
            "SELECT seq FROM sqlite_sequence WHERE name = 'incidents'"
        ).fetchone()
    except sqlite3.OperationalError:
        sequence = None
    _replace_table(
        conn,
        "incidents",
        CREATE_INCIDENTS,
        [
            "id",
            "incident_type",
            "station",
            "platform",
            "camera",
            "description",
            "time",
            "created_at",
            "updated_at",
        ],
    )
    if sequence is not None:
        conn.execute("DELETE FROM sqlite_sequence WHERE name = 'incidents'")
        conn.execute("INSERT INTO sqlite_sequence (name, seq) VALUES ('incidents', ?)", (sequence[0],))
    _replace_table(
        conn,
        "settings",
        CREATE_SETTINGS,
        [
            "id",
            "ai_detection",
            "realtime_alerts",
            "auto_logging",
            "camera_monitoring",
            "crowd_threshold",
            "confidence_threshold",
            "alert_timeout",
            "created_at",
            "updated_at",
        ],
    )
    _ensure_detections_table(conn)
    _ensure_indexes_and_triggers(conn)
    _ensure_settings_row(conn)
    violations = conn.execute("PRAGMA foreign_key_check").fetchall()
    if violations:
        raise sqlite3.IntegrityError(f"foreign key check failed: {violations}")
    conn.execute("PRAGMA foreign_keys = ON")

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from backend.backup import backup_database, restore_database
from backend.database import ensure_schema, get_db, init_database
from backend.schema import has_relational_schema


@pytest.fixture()
def db(tmp_path, monkeypatch):
    path = tmp_path / "railway.db"
    monkeypatch.setattr("backend.database.DB_PATH", path)
    monkeypatch.setattr("backend.backup.DB_PATH", path)
    ensure_schema()
    return path


def _station(conn, name="New Delhi"):
    conn.execute(
        """
        INSERT INTO stations (name, city, cameras, active_alerts, crowd_level, status)
        VALUES (?, 'Delhi', 1, 0, 'Low', 'Safe')
        """,
        (name,),
    )


def test_fresh_schema_has_foreign_keys_indexes_and_timestamps(db):
    with get_db() as conn:
        assert has_relational_schema(conn)
        fks = conn.execute("PRAGMA foreign_key_list(cameras)").fetchall()
        assert any(row[2] == "stations" for row in fks)
        indexes = {
            row["name"]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'index' AND name LIKE 'ix_%'"
            )
        }
        assert "ix_cameras_station" in indexes
        assert "ix_alerts_status" in indexes
        assert "ix_users_role" in indexes
        cols = {row[1] for row in conn.execute("PRAGMA table_info(alerts)")}
        assert {"created_at", "updated_at"} <= cols
        settings = dict(conn.execute("SELECT * FROM settings WHERE id = 1").fetchone())
        assert settings["crowd_threshold"] == 75
        assert settings["created_at"]


def test_foreign_key_rejects_unknown_station(db):
    with pytest.raises(sqlite3.IntegrityError):
        with get_db() as conn:
            conn.execute(
                """
                INSERT INTO cameras (id, station, platform, status, detection, confidence, last_updated)
                VALUES ('CAM-99', 'Nowhere', 'Platform 1', 'Online', 'N/A', 0, '10:00 AM')
                """
            )


def test_foreign_key_allows_valid_camera_station(db):
    with get_db() as conn:
        _station(conn)
        conn.execute(
            """
            INSERT INTO cameras (id, station, platform, status, detection, confidence, last_updated)
            VALUES ('CAM-01', 'New Delhi', 'Platform 1', 'Online', 'N/A', 0, '10:00 AM')
            """
        )
        row = conn.execute("SELECT created_at, updated_at FROM cameras WHERE id = 'CAM-01'").fetchone()
        assert row["created_at"]
        assert row["updated_at"]


def test_incident_camera_null_is_allowed(db):
    with get_db() as conn:
        _station(conn)
        conn.execute(
            """
            INSERT INTO incidents (incident_type, station, platform, camera, description, time)
            VALUES ('Other', 'New Delhi', 'Platform 1', NULL, '', '10:00 AM')
            """
        )
        count = conn.execute("SELECT COUNT(*) FROM incidents").fetchone()[0]
        assert count == 1


def test_transaction_rollback(db):
    try:
        with get_db() as conn:
            _station(conn)
            raise RuntimeError("boom")
    except RuntimeError:
        pass
    with get_db() as conn:
        count = conn.execute("SELECT COUNT(*) FROM stations").fetchone()[0]
        assert count == 0


def test_updated_at_changes_on_update(db):
    with get_db() as conn:
        _station(conn)
        original = conn.execute("SELECT updated_at FROM stations WHERE name = 'New Delhi'").fetchone()[0]
        conn.execute("UPDATE stations SET status = 'Warning' WHERE name = 'New Delhi'")
        updated = conn.execute("SELECT updated_at FROM stations WHERE name = 'New Delhi'").fetchone()[0]
    assert updated >= original


def test_legacy_schema_upgrade_preserves_rows(tmp_path, monkeypatch):
    path = tmp_path / "legacy.db"
    monkeypatch.setattr("backend.database.DB_PATH", path)
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE stations (name TEXT PRIMARY KEY, city TEXT, cameras INTEGER, active_alerts INTEGER, crowd_level TEXT, status TEXT);
        CREATE TABLE cameras (id TEXT PRIMARY KEY, station TEXT, platform TEXT, status TEXT, detection TEXT, confidence REAL, last_updated TEXT);
        CREATE TABLE users (name TEXT PRIMARY KEY, role TEXT, station TEXT, status TEXT, last_login TEXT, password_hash TEXT);
        CREATE TABLE alerts (id TEXT PRIMARY KEY, type TEXT, severity TEXT, time TEXT, station TEXT, platform TEXT, camera TEXT, confidence REAL, status TEXT, description TEXT);
        CREATE TABLE incidents (id INTEGER PRIMARY KEY AUTOINCREMENT, incident_type TEXT, station TEXT, platform TEXT, camera TEXT, description TEXT, time TEXT);
        INSERT INTO stations VALUES ('New Delhi', 'Delhi', 1, 0, 'Low', 'Safe');
        INSERT INTO cameras VALUES ('CAM-01', 'New Delhi', 'Platform 1', 'Online', 'N/A', 0, '10:00 AM');
        INSERT INTO users VALUES ('Rajesh Kumar', 'Admin', 'New Delhi', 'Active', NULL, 'hash');
        INSERT INTO alerts VALUES ('ALRT-001', 'Person on Track', 'High', '10:23 AM', 'New Delhi', 'Platform 3', 'CAM-01', 94.2, 'Active', 'desc');
        INSERT INTO incidents VALUES (1, 'Person on Track', 'New Delhi', 'Platform 3', 'CAM-01', 'desc', '10:23 AM');
        """
    )
    conn.commit()
    conn.close()

    init_database()
    with get_db() as upgraded:
        assert has_relational_schema(upgraded)
        assert upgraded.execute("SELECT COUNT(*) FROM cameras").fetchone()[0] == 1
        assert upgraded.execute("SELECT COUNT(*) FROM alerts").fetchone()[0] == 1
        assert upgraded.execute("SELECT created_at FROM users WHERE name = 'Rajesh Kumar'").fetchone()[0]
        fks = upgraded.execute("PRAGMA foreign_key_list(alerts)").fetchall()
        assert {row[2] for row in fks} >= {"stations", "cameras"}
        detection_tables = {
            row[0] for row in upgraded.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
        }
        assert "detections" in detection_tables


def test_alembic_upgrade_records_revision(tmp_path, monkeypatch):
    from alembic import command
    from alembic.config import Config

    path = tmp_path / "railway.db"
    monkeypatch.setattr("backend.database.DB_PATH", path)
    cfg = Config(str(Path(__file__).resolve().parent.parent / "alembic.ini"))
    command.upgrade(cfg, "head")
    conn = sqlite3.connect(path)
    try:
        versions = [row[0] for row in conn.execute("SELECT version_num FROM alembic_version")]
        tables = {
            row[0]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
        }
    finally:
        conn.close()
    assert versions == ["20261118_0002"]
    assert {"stations", "cameras", "alerts", "incidents", "users", "settings", "detections"} <= tables


def test_backup_and_restore(db, tmp_path, monkeypatch):
    with get_db() as conn:
        _station(conn, "Howrah Jn")
    backup_path = tmp_path / "copy.db"
    written = backup_database(backup_path)
    assert written.exists()

    with get_db() as conn:
        conn.execute("DELETE FROM stations")
        assert conn.execute("SELECT COUNT(*) FROM stations").fetchone()[0] == 0

    restore_database(backup_path)
    monkeypatch.setattr("backend.database.DB_PATH", db)
    with get_db() as conn:
        names = [row[0] for row in conn.execute("SELECT name FROM stations")]
        assert "Howrah Jn" in names

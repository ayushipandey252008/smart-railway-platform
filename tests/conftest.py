from __future__ import annotations

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture()
def client(tmp_path, monkeypatch):
    db_file = tmp_path / "railway.db"
    monkeypatch.setenv("RAILWAY_INFERENCE_MOCK", "1")
    monkeypatch.setattr("backend.database.DB_PATH", db_file)

    from backend import main as main_mod
    from backend.auth import hash_password
    from backend.database import ensure_schema, get_db

    monkeypatch.setattr(main_mod, "DB_PATH", db_file)
    ensure_schema()
    with get_db() as conn:
        for name, city in (
            ("New Delhi", "Delhi"),
            ("Mumbai CST", "Mumbai"),
            ("Chennai Central", "Chennai"),
            ("Jaipur Jn", "Jaipur"),
            ("Howrah Jn", "Kolkata"),
        ):
            conn.execute(
                """
                INSERT INTO stations (name, city, cameras, active_alerts, crowd_level, status)
                VALUES (?, ?, 0, 0, 'Low', 'Safe')
                """,
                (name, city),
            )
        conn.execute(
            """
            INSERT INTO users (name, role, station, status, last_login, password_hash)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                "Rajesh Kumar",
                "Admin",
                "New Delhi",
                "Active",
                None,
                hash_password("railway123"),
            ),
        )
        conn.execute(
            """
            INSERT INTO users (name, role, station, status, last_login, password_hash)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                "Anita Sharma",
                "RPF Officer",
                "Mumbai CST",
                "Active",
                None,
                hash_password("railway123"),
            ),
        )
        conn.execute(
            """
            INSERT INTO users (name, role, station, status, last_login, password_hash)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                "Vikram Singh",
                "Station Manager",
                "Chennai Central",
                "Inactive",
                None,
                hash_password("railway123"),
            ),
        )

    with TestClient(main_mod.app) as test_client:
        yield test_client


def auth_header(client: TestClient, username: str = "Rajesh Kumar", password: str = "railway123") -> dict[str, str]:
    response = client.post("/api/auth/login", json={"username": username, "password": password})
    assert response.status_code == 200, response.text
    token = response.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}

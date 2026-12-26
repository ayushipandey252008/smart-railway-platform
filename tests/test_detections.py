from __future__ import annotations

import threading

from tests.conftest import auth_header
from backend.services.inference_service import InferenceService
from ai.config import TRAINED_WEIGHTS


def _seed_camera(client, camera_id: str = "CAM-01"):
    from backend.database import get_db

    with get_db() as conn:
        conn.execute(
            """
            INSERT OR IGNORE INTO cameras (id, station, platform, status, detection, confidence, last_updated)
            VALUES (?, 'New Delhi', 'Platform 1', 'Online', 'N/A', 0, '10:00 AM')
            """,
            (camera_id,),
        )


def test_inference_from_env_prefers_trained_weights_when_mock_unset(monkeypatch):
    monkeypatch.delenv("RAILWAY_INFERENCE_MOCK", raising=False)
    service = InferenceService.from_env()
    assert service.mock is (not TRAINED_WEIGHTS.is_file())
    if TRAINED_WEIGHTS.is_file():
        assert service.mock is False


def test_process_requires_auth(client):
    _seed_camera(client)
    response = client.post("/api/detections/process", json={"camera_id": "CAM-01"})
    assert response.status_code == 401


def test_process_unknown_camera(client):
    headers = auth_header(client)
    response = client.post("/api/detections/process", json={"camera_id": "CAM-99"}, headers=headers)
    assert response.status_code == 404
    assert response.json()["detail"] == "Camera not found"


def test_mock_process_stores_verified_detection_and_alert(client):
    _seed_camera(client)
    headers = auth_header(client)
    response = client.post(
        "/api/detections/process",
        json={"camera_id": "CAM-01", "source": "mock"},
        headers=headers,
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["camera_id"] == "CAM-01"
    assert body["worker_thread"] != body["submit_thread"]
    assert body["worker_thread"] != threading.get_ident()
    assert body["people_count"] >= 1
    assert body["unique_people"] >= 1
    assert body["source"] == "mock"
    assert body["crowd"]["risk"] in {"LOW", "MEDIUM", "HIGH", "CRITICAL"}
    assert body["detections"], body
    det = body["detections"][0]
    assert det["verified"] is True
    assert det["camera"] == "CAM-01"
    assert det["event_type"]
    assert det["id"].startswith("DET-")
    assert body["alerts"], "expected an alert from the mock person-on-track event"
    assert body["alerts"][0]["id"].startswith("ALRT-")
    assert body["alerts"][0]["camera"] == "CAM-01"

    listed = client.get("/api/detections", headers=headers)
    assert listed.status_code == 200
    assert any(row["id"] == det["id"] for row in listed.json())

    fetched = client.get(f"/api/detections/{det['id']}", headers=headers)
    assert fetched.status_code == 200
    assert fetched.json()["id"] == det["id"]
    assert fetched.json()["verified"] is True

    alerts = client.get("/api/alerts")
    assert any(row["id"] == body["alerts"][0]["id"] for row in alerts.json())


def test_get_detection_not_found(client):
    headers = auth_header(client)
    response = client.get("/api/detections/DET-missing", headers=headers)
    assert response.status_code == 404
    assert response.json()["detail"] == "Detection not found"


def test_process_disabled_ai(client):
    _seed_camera(client)
    headers = auth_header(client)
    from backend.database import get_db

    with get_db() as conn:
        conn.execute("UPDATE settings SET ai_detection = 0 WHERE id = 1")
    response = client.post(
        "/api/detections/process",
        json={"camera_id": "CAM-01"},
        headers=headers,
    )
    assert response.status_code == 409


def test_sample_source_runs_without_live_cctv(client):
    _seed_camera(client, "CAM-02")
    headers = auth_header(client)
    response = client.post(
        "/api/detections/process",
        json={"camera_id": "CAM-02", "source": "sample"},
        headers=headers,
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["people_count"] >= 1
    assert body["crowd"]["people_count"] >= 1
    assert body["worker_thread"] != body["submit_thread"]


def test_stream_source_without_frame_is_400(client):
    _seed_camera(client)
    headers = auth_header(client)
    response = client.post(
        "/api/detections/process",
        json={"camera_id": "CAM-01", "source": "stream"},
        headers=headers,
    )
    assert response.status_code == 400


def test_alert_and_detection_share_a_transaction(client):
    _seed_camera(client)
    from backend.database import get_db
    from backend.services.alert_service import AlertService
    from ai.types import AlertCandidate

    service = AlertService()
    try:
        with get_db() as conn:
            service.persist(
                conn,
                [
                    AlertCandidate(
                        type="Person on Track",
                        severity="High",
                        time="10:00 AM",
                        station="New Delhi",
                        platform="Platform 1",
                        camera="CAM-MISSING",
                        confidence=94.0,
                    )
                ],
                camera={"id": "CAM-MISSING", "station": "New Delhi", "platform": "Platform 1"},
            )
    except Exception:
        pass
    with get_db() as conn:
        alerts = conn.execute("SELECT COUNT(*) AS n FROM alerts").fetchone()["n"]
        detections = conn.execute("SELECT COUNT(*) AS n FROM detections").fetchone()["n"]
    assert alerts == 0
    assert detections == 0

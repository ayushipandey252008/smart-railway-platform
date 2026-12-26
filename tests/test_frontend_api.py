from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
FRONTEND = ROOT / "frontend"
if str(FRONTEND) not in sys.path:
    sys.path.insert(0, str(FRONTEND))

from tests.conftest import auth_header
from utils.api import (
    AuthError,
    BackendUnavailable,
    auth_headers,
    detection_media_url,
    fetch_detections,
    issue_ws_ticket,
    websocket_url,
)
from utils.live_events import handshake


class _FakeResponse:
    def __init__(self, payload, status_code=200):
        self._payload = payload
        self.status_code = status_code
        self.content = b"{}" if payload is not None else b""

    def json(self):
        return self._payload


def test_auth_headers_use_bearer_not_query():
    assert auth_headers("secret-jwt") == {"Authorization": "Bearer secret-jwt"}
    assert auth_headers(None) == {}
    assert auth_headers("") == {}
    url = websocket_url("http://127.0.0.1:8000")
    assert url == "ws://127.0.0.1:8000/ws/events"
    assert "?" not in url


def test_issue_ws_ticket_sends_bearer_and_last_event_id(monkeypatch):
    captured: dict = {}

    def fake_request(method, url, headers=None, json=None, params=None, timeout=None):
        captured.update(method=method, url=url, headers=headers, json=json)
        return _FakeResponse({"ticket": "one-time", "expires_in": 30, "token_type": "ws_ticket"})

    monkeypatch.setattr("utils.api.requests.request", fake_request)
    payload = issue_ws_ticket("jwt-token", last_event_id=9)
    assert captured["method"] == "POST"
    assert captured["url"].endswith("/api/auth/ws-ticket")
    assert captured["headers"]["Authorization"] == "Bearer jwt-token"
    assert captured["json"] == {"last_event_id": 9}
    assert "ticket=" not in captured["url"]
    assert payload["ticket"] == "one-time"


def test_fetch_detections_uses_auth_and_query_filters(monkeypatch):
    captured: dict = {}

    def fake_request(method, url, headers=None, json=None, params=None, timeout=None):
        captured.update(method=method, url=url, headers=headers, params=params)
        return _FakeResponse([{"id": "DET-001", "camera": "CAM-01", "event_type": "Person on Track"}])

    monkeypatch.setattr("utils.api.requests.request", fake_request)
    rows = fetch_detections("jwt-token", camera="CAM-01", limit=20)
    assert captured["url"].endswith("/api/detections")
    assert captured["headers"]["Authorization"] == "Bearer jwt-token"
    assert captured["params"]["camera"] == "CAM-01"
    assert rows[0]["id"] == "DET-001"


def test_issue_ws_ticket_maps_401(monkeypatch):
    def fake_request(method, url, headers=None, json=None, params=None, timeout=None):
        return _FakeResponse({"detail": "User is inactive"}, status_code=401)

    monkeypatch.setattr("utils.api.requests.request", fake_request)
    with pytest.raises(AuthError):
        issue_ws_ticket("bad")


def test_backend_unavailable(monkeypatch):
    def fake_request(*_args, **_kwargs):
        raise ConnectionError("down")

    monkeypatch.setattr("utils.api.requests.request", fake_request)
    with pytest.raises(BackendUnavailable):
        fetch_detections("jwt-token")


def test_frontend_ticket_handshake_against_backend(client):
    token = auth_header(client)["Authorization"].split(" ", 1)[1]
    issued = client.post(
        "/api/auth/ws-ticket",
        json={"last_event_id": 0},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert issued.status_code == 200, issued.text
    ticket = issued.json()["ticket"]
    with client.websocket_connect("/ws/events") as ws:
        hello = handshake(ws.send_json, ws.receive_json, ticket)
        assert hello["type"] == "hello"
        assert hello["payload"]["user"] == "Rajesh Kumar"


def test_store_backend_result_shows_people_bag_and_real_source(monkeypatch):
    from types import SimpleNamespace

    fake_st = SimpleNamespace(session_state={})
    monkeypatch.setattr("components.camera_grid.st", fake_st)
    from components.camera_grid import _store_backend_result

    _store_backend_result(
        "CAM-01",
        {
            "source": "yolo",
            "people_count": 4,
            "unique_people": 4,
            "crowd": {
                "people_count": 3,
                "risk": "MEDIUM",
                "occupancy": 0.4,
                "growth_rate": 0.0,
                "mean_speed": 0.0,
                "patterns": [],
            },
            "ui_detections": [
                {
                    "label": "Unattended Bag",
                    "confidence": 81.0,
                    "bbox": [0.62, 0.55, 0.14, 0.18],
                }
            ],
            "preview_jpeg_base64": "aGVsbG8=",
            "preview_mp4_base64": "dmlkZW8=",
            "preview_mp4_url": "/api/detections/media/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa_annotated.mp4",
        },
    )
    assert fake_st.session_state["people_count_CAM-01"] == 4
    assert fake_st.session_state["unique_people_CAM-01"] == 4
    assert fake_st.session_state["crowd_CAM-01"]["risk"] == "MEDIUM"
    assert fake_st.session_state["detections_simulated_CAM-01"] is False
    labels = [row["label"] for row in fake_st.session_state["detections_CAM-01"]]
    assert "Unattended Bag" in labels
    assert fake_st.session_state["annotated_CAM-01"] == b"hello"
    assert fake_st.session_state["annotated_video_CAM-01"] == b"video"
    assert fake_st.session_state["annotated_video_url_CAM-01"].endswith(
        "/api/detections/media/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa_annotated.mp4"
    )


def test_store_backend_result_uses_url_when_base64_omitted(monkeypatch):
    from types import SimpleNamespace

    fake_st = SimpleNamespace(session_state={})
    monkeypatch.setattr("components.camera_grid.st", fake_st)
    from components.camera_grid import _store_backend_result

    _store_backend_result(
        "CAM-02",
        {
            "source": "yolo",
            "people_count": 2,
            "unique_people": 2,
            "crowd": {"people_count": 2, "risk": "LOW", "occupancy": 0.1, "growth_rate": 0.0, "mean_speed": 0.0, "patterns": []},
            "ui_detections": [{"label": "Person on Track", "confidence": 90.0, "bbox": [0.2, 0.2, 0.1, 0.2]}],
            "preview_jpeg_base64": "aGVsbG8=",
            "preview_mp4_url": "/api/detections/media/bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb_annotated.mp4",
        },
    )
    assert "annotated_video_CAM-02" not in fake_st.session_state
    assert fake_st.session_state["annotated_video_url_CAM-02"].endswith("_annotated.mp4")
    assert fake_st.session_state["people_count_CAM-02"] == 2
    assert "detect_error_CAM-02" not in fake_st.session_state


def test_detection_media_url_prefixes_api_base():
    assert detection_media_url(None) is None
    assert detection_media_url("/api/detections/media/clip.mp4").endswith("/api/detections/media/clip.mp4")
    assert detection_media_url("http://127.0.0.1:8000/api/detections/media/clip.mp4").startswith("http")


def test_frontend_rejects_jwt_query_like_backend(client):
    token = auth_header(client)["Authorization"].split(" ", 1)[1]
    with client.websocket_connect(f"/ws/events?token={token}") as ws:
        message = ws.receive_json()
        assert message["type"] == "error"
        assert "URL" in message["payload"]["detail"]

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
FRONTEND = ROOT / "frontend"
if str(FRONTEND) not in sys.path:
    sys.path.insert(0, str(FRONTEND))

from utils.data_source import load_cameras
from utils.live_events import (
    LiveAuthError,
    LiveState,
    decide_reconnect,
    handshake,
    overlay_alerts,
    overlay_cameras,
    overlay_detections,
    ticket_request_body,
    websocket_url,
)


class _FakeQuery(dict):
    pass


def test_set_session_never_writes_url_token(monkeypatch):
    fake_st = SimpleNamespace(session_state={}, query_params=_FakeQuery({"auth": "leftover-jwt"}))
    monkeypatch.setattr("utils.auth_session.st", fake_st)
    monkeypatch.setattr("utils.auth_session.fetch_current_user", lambda token: {"name": "Rajesh Kumar"})
    from utils.auth_session import clear_session, current_token, restore_session, set_session

    restore_session()
    assert "auth" not in fake_st.query_params
    assert not fake_st.session_state.get("auth_token")

    fake_st.query_params["auth"] = "should-not-stick"
    set_session("session-jwt", {"name": "Rajesh Kumar", "role": "Admin"})
    assert current_token() == "session-jwt"
    assert "auth" not in fake_st.query_params
    restore_session()
    assert current_token() == "session-jwt"
    clear_session()
    assert current_token() is None
    assert "auth" not in fake_st.query_params


def test_apply_detection_alert_status_camera_and_crowd():
    state = LiveState()
    state.apply_message(
        {
            "id": 1,
            "type": "detection",
            "camera_id": "CAM-01",
            "payload": {"id": "DET-001", "camera": "CAM-01", "event_type": "Person on Track", "confidence": 94.2},
        }
    )
    state.apply_message(
        {
            "id": 2,
            "type": "alert",
            "payload": {"id": "ALRT-001", "type": "Person on Track", "severity": "High", "status": "Active", "camera": "CAM-01"},
        }
    )
    state.apply_message(
        {
            "id": 3,
            "type": "alert_status",
            "payload": {"id": "ALRT-001", "status": "Acknowledged", "previous_status": "Active"},
        }
    )
    state.apply_message(
        {
            "id": 4,
            "type": "camera_status",
            "payload": {"camera_id": "CAM-01", "status": "Offline"},
        }
    )
    state.apply_message(
        {
            "id": 5,
            "type": "crowd_risk",
            "payload": {"camera_id": "CAM-01", "risk": "HIGH", "people_count": 12},
        }
    )
    assert state.last_event_id == 5
    cameras = overlay_cameras([{"id": "CAM-01", "status": "Online", "live": True, "detection": "N/A"}], state)
    assert cameras[0]["status"] == "Offline"
    assert cameras[0]["live"] is False
    assert cameras[0]["crowd_risk"] == "HIGH"
    assert cameras[0]["people_count"] == 12
    assert cameras[0]["detection"] == "Person on Track"
    alerts = overlay_alerts([{"id": "ALRT-001", "status": "Active", "type": "Person on Track"}], state)
    assert alerts[0]["status"] == "Acknowledged"
    detections = overlay_detections([], state)
    assert detections[0]["id"] == "DET-001"
    notices = state.pop_notices()
    assert any("Detection" in item for item in notices)
    assert any("Acknowledged" in item for item in notices)
    assert any("Crowd risk" in item for item in notices)


def test_expired_ticket_replays_last_event_id():
    expired = decide_reconnect(4401, last_event_id=18, attempt=4, detail="Ticket expired")
    assert expired.action == "issue_ticket"
    assert expired.last_event_id == 18
    assert expired.delay_seconds == 0
    assert ticket_request_body(expired.last_event_id) == {"last_event_id": 18}
    used = decide_reconnect(4401, 18, 1, detail="Invalid or used ticket")
    assert used.action == "issue_ticket"
    assert used.delay_seconds == 0
    inactive = decide_reconnect(4403, 18, 1, detail="User is inactive")
    assert inactive.action == "stop"
    dropped = decide_reconnect(None, 18, 3)
    assert dropped.action == "issue_ticket"
    assert dropped.delay_seconds == 8


def test_handshake_rejects_error_and_accepts_hello():
    sent: list[dict] = []

    def send(message):
        sent.append(message)

    hello = handshake(send, lambda: {"type": "hello", "payload": {"user": "Rajesh Kumar"}}, "ticket-value")
    assert sent == [{"type": "auth", "ticket": "ticket-value"}]
    assert hello["payload"]["user"] == "Rajesh Kumar"

    with pytest.raises(LiveAuthError) as caught:
        handshake(lambda _msg: None, lambda: {"type": "error", "payload": {"detail": "Ticket expired"}}, "old")
    assert caught.value.code == 4401
    assert "expired" in caught.value.detail.lower()


def test_load_cameras_falls_back_to_mock(monkeypatch):
    from utils.api import BackendUnavailable

    monkeypatch.setattr("utils.data_source.is_mock_session", lambda: True)
    monkeypatch.setattr("utils.data_source.current_token", lambda: None)
    monkeypatch.setattr("utils.data_source.fetch_cameras", lambda token=None: (_ for _ in ()).throw(BackendUnavailable("down")))
    cameras, source = load_cameras()
    assert source == "mock"
    assert cameras
    assert cameras[0]["id"].startswith("CAM-")


def test_websocket_url_never_embeds_secrets():
    assert websocket_url("https://control.example:8443/api") == "wss://control.example:8443/ws/events"
    assert "token" not in websocket_url("http://127.0.0.1:8000")

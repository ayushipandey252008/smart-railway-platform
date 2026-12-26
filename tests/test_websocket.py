from __future__ import annotations

import logging
import time

import pytest
from starlette.websockets import WebSocketDisconnect

from backend.auth import create_access_token
from backend.websocket.auth import redact_secrets
from backend.websocket.tickets import TicketError, WebSocketTicketStore
from tests.conftest import auth_header
from tests.test_detections import _seed_camera


def _token(client, username: str = "Rajesh Kumar") -> str:
    return auth_header(client, username)["Authorization"].split(" ", 1)[1]


def _issue_ticket(client, token: str, **body) -> str:
    response = client.post(
        "/api/auth/ws-ticket",
        json=body or {},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["token_type"] == "ws_ticket"
    assert "ticket" in payload
    return payload["ticket"]


def _open_events(client, ticket: str):
    return client.websocket_connect("/ws/events")


def _auth_hello(ws, ticket: str) -> dict:
    ws.send_json({"type": "auth", "ticket": ticket})
    hello = ws.receive_json()
    assert hello["type"] == "hello", hello
    return hello


def _collect(ws, wanted: set[str], limit: int = 24) -> list[dict]:
    found: list[dict] = []
    types: set[str] = set()
    for _ in range(limit):
        message = ws.receive_json()
        kind = message.get("type")
        if kind == "hello":
            continue
        if kind == "ping":
            ws.send_json({"type": "pong"})
            continue
        found.append(message)
        types.add(kind)
        if wanted <= types:
            break
    return found


def test_ws_ticket_requires_auth(client):
    response = client.post("/api/auth/ws-ticket", json={})
    assert response.status_code == 401


def test_inactive_user_cannot_issue_ticket(client):
    token = create_access_token("Vikram Singh")
    response = client.post(
        "/api/auth/ws-ticket",
        json={},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert response.status_code == 401


def test_websocket_requires_ticket_not_jwt_query(client):
    token = _token(client)
    with client.websocket_connect(f"/ws/events?token={token}") as ws:
        message = ws.receive_json()
        assert message["type"] == "error"
        assert "URL" in message["payload"]["detail"]
        with pytest.raises(WebSocketDisconnect) as caught:
            ws.receive_json()
        assert caught.value.code == 4401


def test_websocket_rejects_ticket_query_without_consuming(client):
    token = _token(client)
    ticket = _issue_ticket(client, token)
    with client.websocket_connect(f"/ws/events?ticket={ticket}") as ws:
        message = ws.receive_json()
        assert message["type"] == "error"
        with pytest.raises(WebSocketDisconnect) as caught:
            ws.receive_json()
        assert caught.value.code == 4401
    with client.websocket_connect("/ws/events") as ws:
        hello = _auth_hello(ws, ticket)
        assert hello["payload"]["user"] == "Rajesh Kumar"


def test_inactive_user_ticket_is_rejected(client):
    raw, _, _ = client.app.state.ws_tickets.issue("Vikram Singh")
    with client.websocket_connect("/ws/events") as ws:
        ws.send_json({"type": "auth", "ticket": raw})
        message = ws.receive_json()
        assert message["type"] == "error"
        assert "inactive" in message["payload"]["detail"].lower()
        with pytest.raises(WebSocketDisconnect) as caught:
            ws.receive_json()
        assert caught.value.code == 4403


def test_unknown_ticket_is_rejected(client):
    with client.websocket_connect("/ws/events") as ws:
        ws.send_json({"type": "auth", "ticket": "not-a-real-ticket-value-at-all-xxxxx"})
        message = ws.receive_json()
        assert message["type"] == "error"
        with pytest.raises(WebSocketDisconnect) as caught:
            ws.receive_json()
        assert caught.value.code == 4401


def test_websocket_rejects_jwt_in_auth_message(client):
    token = _token(client)
    with client.websocket_connect("/ws/events") as ws:
        ws.send_json({"type": "auth", "token": token})
        message = ws.receive_json()
        assert message["type"] == "error"
        with pytest.raises(WebSocketDisconnect) as caught:
            ws.receive_json()
        assert caught.value.code == 4401


def test_websocket_rejects_missing_auth_message(client):
    with client.websocket_connect("/ws/events") as ws:
        message = ws.receive_json()
        assert message["type"] == "error"
        with pytest.raises(WebSocketDisconnect) as caught:
            ws.receive_json()
        assert caught.value.code == 4401


def test_ticket_replay_is_rejected(client):
    token = _token(client)
    ticket = _issue_ticket(client, token)
    with _open_events(client, ticket) as ws:
        hello = _auth_hello(ws, ticket)
        assert hello["payload"]["user"] == "Rajesh Kumar"
    with _open_events(client, ticket) as ws:
        ws.send_json({"type": "auth", "ticket": ticket})
        message = ws.receive_json()
        assert message["type"] == "error"
        with pytest.raises(WebSocketDisconnect) as caught:
            ws.receive_json()
        assert caught.value.code == 4401


def test_ticket_expiry_is_rejected(client):
    token = _token(client)
    client.app.state.ws_tickets = WebSocketTicketStore(ttl_seconds=0.05)
    ticket = _issue_ticket(client, token)
    time.sleep(0.12)
    with client.websocket_connect("/ws/events") as ws:
        ws.send_json({"type": "auth", "ticket": ticket})
        message = ws.receive_json()
        assert message["type"] == "error"
        assert "expired" in message["payload"]["detail"].lower()
        with pytest.raises(WebSocketDisconnect) as caught:
            ws.receive_json()
        assert caught.value.code == 4401


def test_live_detection_and_emergency_alert_delivery(client):
    _seed_camera(client)
    token = _token(client)
    ticket = _issue_ticket(client, token)
    with client.websocket_connect("/ws/events") as ws:
        _auth_hello(ws, ticket)
        response = client.post(
            "/api/detections/process",
            json={"camera_id": "CAM-01", "source": "mock"},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200, response.text
        body = response.json()
        events = _collect(ws, {"detection", "alert", "crowd_risk", "camera_status"})
        types = {item["type"] for item in events}
        assert "detection" in types
        assert "alert" in types
        assert "crowd_risk" in types
        assert "camera_status" in types
        alert = next(item for item in events if item["type"] == "alert")
        assert alert["payload"]["emergency"] is True
        assert alert["payload"]["id"] == body["alerts"][0]["id"]
        detection = next(item for item in events if item["type"] == "detection")
        assert detection["payload"]["id"] == body["detections"][0]["id"]
        crowd = next(item for item in events if item["type"] == "crowd_risk")
        assert crowd["payload"]["risk"] in {"LOW", "MEDIUM", "HIGH", "CRITICAL"}


def test_alert_status_update_is_pushed(client):
    _seed_camera(client)
    token = _token(client)
    created = client.post(
        "/api/detections/process",
        json={"camera_id": "CAM-01", "source": "mock"},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert created.status_code == 200
    alert_id = created.json()["alerts"][0]["id"]
    ticket = _issue_ticket(client, token)
    with client.websocket_connect("/ws/events") as ws:
        _auth_hello(ws, ticket)
        patched = client.patch(f"/api/alerts/{alert_id}", json={"status": "Acknowledged"})
        assert patched.status_code == 200
        assert patched.json()["status"] == "Acknowledged"
        events = _collect(ws, {"alert_status"})
        status_event = next(item for item in events if item["type"] == "alert_status")
        assert status_event["payload"]["id"] == alert_id
        assert status_event["payload"]["status"] == "Acknowledged"
        assert status_event["payload"]["previous_status"] == "Active"


def test_disconnect_does_not_break_rest_and_reconnect_replays(client):
    _seed_camera(client)
    token = _token(client)
    ticket = _issue_ticket(client, token)
    with client.websocket_connect("/ws/events") as ws:
        hello = _auth_hello(ws, ticket)
        assert hello["payload"]["user"] == "Rajesh Kumar"
    listed = client.get("/api/alerts")
    assert listed.status_code == 200
    first = client.post(
        "/api/detections/process",
        json={"camera_id": "CAM-01", "source": "mock"},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert first.status_code == 200, first.text
    last_id = 0
    ticket = _issue_ticket(client, token, last_event_id=0)
    with client.websocket_connect("/ws/events") as ws:
        hello = _auth_hello(ws, ticket)
        assert hello["payload"]["replayed"] >= 1
        replayed = _collect(ws, {"detection", "alert"})
        assert any(item["type"] == "detection" for item in replayed)
        last_id = max(item["id"] for item in replayed if item.get("id"))
    second = client.post(
        "/api/detections/process",
        json={"camera_id": "CAM-01", "source": "mock"},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert second.status_code == 200
    ticket = _issue_ticket(client, token, last_event_id=last_id)
    with client.websocket_connect("/ws/events") as ws:
        hello = _auth_hello(ws, ticket)
        follow = _collect(ws, {"detection"})
        assert all(item["id"] > last_id for item in follow if item.get("id"))


def test_ticket_not_logged(client, caplog):
    token = _token(client)
    with caplog.at_level(logging.INFO):
        ticket = _issue_ticket(client, token)
        logger = logging.getLogger("backend.websocket.tickets")
        logger.info("opened stream ticket=%s Bearer %s", ticket, token)
    text = caplog.text
    assert ticket not in text
    assert token not in text
    assert "ticket=***" in redact_secrets(f"ticket={ticket}")
    assert "Bearer ***" in redact_secrets(f"Bearer {token}")


def test_ticket_store_single_use_and_expiry():
    store = WebSocketTicketStore(ttl_seconds=0.05)
    raw, ttl, _expires = store.issue("Rajesh Kumar", last_event_id=7)
    assert ttl == 0.05 or ttl >= 0
    redeemed = store.redeem(raw)
    assert redeemed.user_name == "Rajesh Kumar"
    assert redeemed.last_event_id == 7
    with pytest.raises(TicketError):
        store.redeem(raw)
    raw2, _, _ = store.issue("Rajesh Kumar")
    time.sleep(0.12)
    with pytest.raises(TicketError) as caught:
        store.redeem(raw2)
    assert "expired" in caught.value.detail.lower()

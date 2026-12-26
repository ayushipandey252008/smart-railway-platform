"""WebSocket ticket protocol and live event folding. No backend logic here."""

from __future__ import annotations

import json
import logging
import threading
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable
from urllib.parse import urlparse, urlunparse

logger = logging.getLogger(__name__)

MAX_NOTICES = 40
MAX_DETECTIONS = 100
MAX_ALERTS = 200

SendJson = Callable[[dict[str, Any]], None]
RecvJson = Callable[[], dict[str, Any]]


class LiveAuthError(Exception):
    def __init__(self, detail: str, code: int | None = None) -> None:
        super().__init__(detail)
        self.detail = detail
        self.code = code


@dataclass
class ReconnectDecision:
    action: str
    last_event_id: int
    delay_seconds: float


def websocket_url(api_base: str) -> str:
    parsed = urlparse(api_base)
    scheme = "wss" if parsed.scheme == "https" else "ws"
    path = "/ws/events"
    return urlunparse((scheme, parsed.netloc, path, "", "", ""))


def handshake(send_json: SendJson, recv_json: RecvJson, ticket: str) -> dict[str, Any]:
    """Authenticate with a first-message ticket. Never puts secrets in a URL."""
    send_json({"type": "auth", "ticket": ticket})
    message = recv_json()
    if not isinstance(message, dict):
        raise LiveAuthError("Not authenticated", code=4401)
    if message.get("type") == "error":
        detail = str((message.get("payload") or {}).get("detail") or "Not authenticated")
        code = 4403 if "inactive" in detail.lower() else 4401
        raise LiveAuthError(detail, code=code)
    if message.get("type") != "hello":
        raise LiveAuthError("Not authenticated", code=4401)
    return message


def decide_reconnect(
    close_code: int | None,
    last_event_id: int,
    attempt: int,
    *,
    detail: str = "",
) -> ReconnectDecision:
    """Choose the next ticket/backoff step after a socket drop."""
    lowered = (detail or "").lower()
    if close_code == 4403 or "inactive" in lowered:
        return ReconnectDecision("stop", last_event_id, 0.0)
    if close_code == 4401 or "expired" in lowered or "used" in lowered or "not authenticated" in lowered:
        return ReconnectDecision("issue_ticket", last_event_id, 0.0)
    delay = min(15.0, float(2 ** max(0, attempt)))
    return ReconnectDecision("issue_ticket", last_event_id, delay)


def ticket_request_body(last_event_id: int, topics: list[str] | None = None) -> dict[str, Any]:
    body: dict[str, Any] = {"last_event_id": max(0, int(last_event_id))}
    if topics:
        body["topics"] = list(topics)
    return body


@dataclass
class LiveState:
    last_event_id: int = 0
    connected: bool = False
    status: str = "disconnected"
    detections: list[dict[str, Any]] = field(default_factory=list)
    alerts_by_id: dict[str, dict[str, Any]] = field(default_factory=dict)
    camera_overlays: dict[str, dict[str, Any]] = field(default_factory=dict)
    notices: deque[str] = field(default_factory=lambda: deque(maxlen=MAX_NOTICES))
    lock: threading.Lock = field(default_factory=threading.Lock)

    def apply_message(self, message: dict[str, Any]) -> str | None:
        if not isinstance(message, dict):
            return None
        kind = message.get("type")
        if kind in {"hello", "ping", "pong", "info"}:
            if kind == "hello":
                with self.lock:
                    self.connected = True
                    self.status = "connected"
            return None
        if kind == "error":
            return None

        event_id = message.get("id")
        payload = message.get("payload") if isinstance(message.get("payload"), dict) else {}
        notice: str | None = None
        with self.lock:
            if isinstance(event_id, int):
                self.last_event_id = max(self.last_event_id, event_id)
            if kind == "detection":
                notice = self._apply_detection(payload, message)
            elif kind == "alert":
                notice = self._apply_alert(payload)
            elif kind == "alert_status":
                notice = self._apply_alert_status(payload)
            elif kind == "camera_status":
                notice = self._apply_camera_status(payload, message)
            elif kind == "crowd_risk":
                notice = self._apply_crowd_risk(payload, message)
            if notice:
                self.notices.append(notice)
        return notice

    def pop_notices(self) -> list[str]:
        with self.lock:
            items = list(self.notices)
            self.notices.clear()
        return items

    def snapshot_detections(self) -> list[dict[str, Any]]:
        with self.lock:
            return [dict(row) for row in self.detections]

    def _apply_detection(self, payload: dict[str, Any], message: dict[str, Any]) -> str:
        row = dict(payload)
        camera_id = str(row.get("camera") or message.get("camera_id") or "")
        if camera_id:
            overlay = self.camera_overlays.setdefault(camera_id, {})
            overlay["detection"] = row.get("event_type") or overlay.get("detection")
            if row.get("confidence") is not None:
                overlay["confidence"] = row.get("confidence")
            overlay["live"] = True
        self.detections.insert(0, row)
        del self.detections[MAX_DETECTIONS:]
        label = row.get("event_type") or "Detection"
        return f"Detection: {label} on {camera_id or 'camera'}"

    def _apply_alert(self, payload: dict[str, Any]) -> str:
        row = dict(payload)
        alert_id = str(row.get("id") or "")
        if alert_id:
            existing = self.alerts_by_id.get(alert_id, {})
            existing.update(row)
            self.alerts_by_id[alert_id] = existing
            if len(self.alerts_by_id) > MAX_ALERTS:
                extra = list(self.alerts_by_id)[MAX_ALERTS:]
                for key in extra:
                    self.alerts_by_id.pop(key, None)
        return f"Alert: {row.get('type') or alert_id or 'new'} ({row.get('severity') or ''})".strip()

    def _apply_alert_status(self, payload: dict[str, Any]) -> str:
        row = dict(payload)
        alert_id = str(row.get("id") or "")
        if alert_id:
            existing = self.alerts_by_id.get(alert_id, {})
            existing.update(row)
            self.alerts_by_id[alert_id] = existing
        status = row.get("status") or "updated"
        return f"Alert {alert_id or ''} {status}".strip()

    def _apply_camera_status(self, payload: dict[str, Any], message: dict[str, Any]) -> str:
        camera_id = str(payload.get("camera_id") or message.get("camera_id") or "")
        status = str(payload.get("status") or "")
        if camera_id:
            overlay = self.camera_overlays.setdefault(camera_id, {})
            if status:
                overlay["status"] = status
                overlay["live"] = status != "Offline"
            if payload.get("detection"):
                overlay["detection"] = payload.get("detection")
            if payload.get("confidence") is not None:
                overlay["confidence"] = payload.get("confidence")
        return f"Camera {camera_id or ''} {status or 'updated'}".strip()

    def _apply_crowd_risk(self, payload: dict[str, Any], message: dict[str, Any]) -> str:
        camera_id = str(payload.get("camera_id") or message.get("camera_id") or "")
        risk = str(payload.get("risk") or "")
        if camera_id:
            overlay = self.camera_overlays.setdefault(camera_id, {})
            overlay["crowd_risk"] = risk
            if payload.get("people_count") is not None:
                overlay["people_count"] = payload.get("people_count")
            if payload.get("unique_people") is not None:
                overlay["unique_people"] = payload.get("unique_people")
            if payload.get("occupancy") is not None:
                overlay["occupancy"] = payload.get("occupancy")
        return f"Crowd risk {camera_id or ''} {risk}".strip()


def overlay_cameras(cameras: list[dict[str, Any]], state: LiveState) -> list[dict[str, Any]]:
    with state.lock:
        overlays = {key: dict(value) for key, value in state.camera_overlays.items()}
    merged = []
    for camera in cameras:
        row = dict(camera)
        extra = overlays.get(str(row.get("id") or ""))
        if extra:
            row.update({key: value for key, value in extra.items() if value is not None})
            if "status" in extra:
                row["live"] = extra["status"] != "Offline"
        merged.append(row)
    return merged


def overlay_alerts(alerts: list[dict[str, Any]], state: LiveState) -> list[dict[str, Any]]:
    by_id: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    for alert in alerts:
        alert_id = str(alert.get("id") or "")
        row = dict(alert)
        if alert_id:
            by_id[alert_id] = row
            order.append(alert_id)
        else:
            order.append("")
            by_id.setdefault("", row)
    with state.lock:
        live_alerts = {key: dict(value) for key, value in state.alerts_by_id.items()}
    live_ids = [key for key in live_alerts if key not in by_id]
    for alert_id, row in live_alerts.items():
        if alert_id in by_id:
            by_id[alert_id].update(row)
        else:
            by_id[alert_id] = row
    merged = [by_id[alert_id] for alert_id in live_ids]
    merged.extend(by_id[alert_id] for alert_id in order if alert_id in by_id)
    return merged


def overlay_detections(
    detections: list[dict[str, Any]],
    state: LiveState,
) -> list[dict[str, Any]]:
    seen: set[str] = set()
    merged: list[dict[str, Any]] = []
    for row in state.snapshot_detections() + [dict(item) for item in detections]:
        key = str(row.get("id") or "")
        if key and key in seen:
            continue
        if key:
            seen.add(key)
        merged.append(row)
        if len(merged) >= MAX_DETECTIONS:
            break
    return merged


def iter_socket_messages(
    recv_json: RecvJson,
    send_json: SendJson,
    state: LiveState,
    *,
    should_stop: Callable[[], bool] | None = None,
) -> None:
    """Read messages until the socket dies. Replies to ping. Does not log tickets."""
    while should_stop is None or not should_stop():
        message = recv_json()
        if not isinstance(message, dict):
            continue
        if message.get("type") == "ping":
            send_json({"type": "pong"})
            continue
        state.apply_message(message)


def encode_auth_message(ticket: str) -> str:
    return json.dumps({"type": "auth", "ticket": ticket})

"""In-process pub/sub for live platform events.

Publishers (REST handlers, inference, camera workers) call ``publish`` from
any thread. WebSocket subscribers receive events on asyncio queues. A short
replay buffer supports reconnect via ``last_event_id``.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from collections import deque
from dataclasses import dataclass
from typing import Any, Iterable
from uuid import uuid4

from ai.labels import HIGH_SEVERITY

from ..schema import utc_now

logger = logging.getLogger(__name__)

DETECTION = "detection"
ALERT = "alert"
ALERT_STATUS = "alert_status"
CAMERA_STATUS = "camera_status"
CROWD_RISK = "crowd_risk"
TOPICS = (DETECTION, ALERT, ALERT_STATUS, CAMERA_STATUS, CROWD_RISK)


@dataclass(frozen=True)
class LiveEvent:
    id: int
    type: str
    timestamp: str
    payload: dict[str, Any]
    camera_id: str | None = None
    station: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "type": self.type,
            "timestamp": self.timestamp,
            "camera_id": self.camera_id,
            "station": self.station,
            "payload": self.payload,
        }


@dataclass
class Subscription:
    connection_id: str
    queue: asyncio.Queue
    topics: frozenset[str] | None
    user: str = ""
    last_sent: int = 0


class EventManager:
    """Fan-out live events. Does not talk to FastAPI or SQLite."""

    def __init__(self, *, replay_limit: int = 200, queue_size: int = 64) -> None:
        self.replay_limit = replay_limit
        self.queue_size = queue_size
        self._seq = 0
        self._lock = threading.Lock()
        self._replay: deque[LiveEvent] = deque(maxlen=replay_limit)
        self._subs: dict[str, Subscription] = {}
        self._loop: asyncio.AbstractEventLoop | None = None
        self._last_crowd_risk: dict[str, str] = {}
        self._last_camera_status: dict[str, str] = {}

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    @property
    def subscriber_count(self) -> int:
        with self._lock:
            return len(self._subs)

    def publish(
        self,
        event_type: str,
        payload: dict[str, Any],
        *,
        camera_id: str | None = None,
        station: str | None = None,
    ) -> LiveEvent:
        with self._lock:
            self._seq += 1
            event = LiveEvent(
                id=self._seq,
                type=event_type,
                timestamp=utc_now(),
                payload=dict(payload),
                camera_id=camera_id,
                station=station,
            )
            self._replay.append(event)
            targets = [
                sub
                for sub in self._subs.values()
                if sub.topics is None or event_type in sub.topics
            ]
        for sub in targets:
            self._enqueue(sub, event)
        return event

    def publish_detection(self, detection: dict[str, Any]) -> LiveEvent:
        return self.publish(
            DETECTION,
            detection,
            camera_id=detection.get("camera") or detection.get("camera_id"),
            station=detection.get("station"),
        )

    def publish_alert(self, alert: dict[str, Any]) -> LiveEvent:
        payload = dict(alert)
        payload["emergency"] = _is_emergency(alert)
        return self.publish(
            ALERT,
            payload,
            camera_id=alert.get("camera"),
            station=alert.get("station"),
        )

    def publish_alert_status(self, alert: dict[str, Any], *, previous_status: str | None) -> LiveEvent:
        payload = dict(alert)
        payload["previous_status"] = previous_status
        return self.publish(
            ALERT_STATUS,
            payload,
            camera_id=alert.get("camera"),
            station=alert.get("station"),
        )

    def publish_camera_status(
        self,
        *,
        camera_id: str,
        status: str,
        station: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> LiveEvent | None:
        previous = self._last_camera_status.get(camera_id)
        payload = {"camera_id": camera_id, "status": status, "previous_status": previous}
        if extra:
            payload.update(extra)
        changed = previous != status or bool(extra)
        if not changed:
            return None
        self._last_camera_status[camera_id] = status
        return self.publish(CAMERA_STATUS, payload, camera_id=camera_id, station=station)

    def publish_crowd_risk(
        self,
        *,
        camera_id: str,
        risk: str,
        station: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> LiveEvent | None:
        previous = self._last_crowd_risk.get(camera_id)
        if previous == risk:
            return None
        self._last_crowd_risk[camera_id] = risk
        payload = {"camera_id": camera_id, "risk": risk, "previous_risk": previous}
        if extra:
            payload.update(extra)
        return self.publish(CROWD_RISK, payload, camera_id=camera_id, station=station)

    def subscribe(
        self,
        *,
        topics: Iterable[str] | None = None,
        last_event_id: int = 0,
        user: str = "",
        connection_id: str | None = None,
    ) -> tuple[str, asyncio.Queue, list[LiveEvent]]:
        conn_id = connection_id or uuid4().hex
        allowed = _normalize_topics(topics)
        queue: asyncio.Queue = asyncio.Queue(maxsize=self.queue_size)
        with self._lock:
            self._subs[conn_id] = Subscription(
                connection_id=conn_id,
                queue=queue,
                topics=allowed,
                user=user,
                last_sent=last_event_id,
            )
            replay = [
                event
                for event in self._replay
                if event.id > last_event_id and (allowed is None or event.type in allowed)
            ]
        logger.info("websocket subscribed id=%s user=%s replay=%s", conn_id, user, len(replay))
        return conn_id, queue, replay

    def unsubscribe(self, connection_id: str) -> None:
        with self._lock:
            sub = self._subs.pop(connection_id, None)
        if sub is None:
            return
        self._enqueue(sub, None)
        logger.info("websocket unsubscribed id=%s user=%s", connection_id, sub.user)

    def events_since(self, last_event_id: int, topics: Iterable[str] | None = None) -> list[LiveEvent]:
        allowed = _normalize_topics(topics)
        with self._lock:
            return [
                event
                for event in self._replay
                if event.id > last_event_id and (allowed is None or event.type in allowed)
            ]

    def shutdown(self) -> None:
        with self._lock:
            subs = list(self._subs.values())
            self._subs.clear()
        for sub in subs:
            self._enqueue(sub, None)

    def _enqueue(self, sub: Subscription, item: LiveEvent | None) -> None:
        loop = self._loop
        if loop is None or not loop.is_running():
            _queue_put(sub.queue, item)
            return

        def _put() -> None:
            _queue_put(sub.queue, item)

        try:
            loop.call_soon_threadsafe(_put)
        except RuntimeError:
            _queue_put(sub.queue, item)


def emit_process_events(
    manager: EventManager | None,
    *,
    camera: dict[str, Any],
    detections: list[dict[str, Any]],
    alerts: list[dict[str, Any]],
    crowd: dict[str, Any] | None,
) -> None:
    """Best-effort fan-out after a successful process transaction."""
    if manager is None:
        return
    camera_id = camera.get("id") or ""
    station = camera.get("station")
    for detection in detections:
        manager.publish_detection(detection)
    for alert in alerts:
        manager.publish_alert(alert)
    if crowd:
        extra = {
            key: crowd[key]
            for key in ("people_count", "unique_people", "occupancy", "growth_rate", "patterns")
            if key in crowd
        }
        manager.publish_crowd_risk(
            camera_id=camera_id,
            risk=str(crowd.get("risk") or "LOW"),
            station=station,
            extra=extra,
        )
    extra_cam = {}
    if detections:
        top = max(detections, key=lambda row: row.get("confidence") or 0)
        extra_cam = {"detection": top.get("event_type"), "confidence": top.get("confidence")}
    manager.publish_camera_status(
        camera_id=camera_id,
        status=str(camera.get("status") or "Online"),
        station=station,
        extra=extra_cam or None,
    )


def _is_emergency(alert: dict[str, Any]) -> bool:
    severity = str(alert.get("severity") or "").lower()
    event_type = alert.get("type")
    return severity in {"high", "critical"} or event_type in HIGH_SEVERITY


def _normalize_topics(topics: Iterable[str] | None) -> frozenset[str] | None:
    if not topics:
        return None
    allowed = frozenset(topic for topic in topics if topic in TOPICS)
    return allowed or None


def _queue_put(queue: asyncio.Queue, item: LiveEvent | None) -> None:
    try:
        queue.put_nowait(item)
        return
    except asyncio.QueueFull:
        pass
    try:
        queue.get_nowait()
    except asyncio.QueueEmpty:
        pass
    try:
        queue.put_nowait(item)
    except asyncio.QueueFull:
        logger.warning("dropping live event; subscriber queue is full")

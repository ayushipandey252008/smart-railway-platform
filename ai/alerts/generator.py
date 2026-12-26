"""Turn analyzer events into alert rows that match the existing alerts schema.

This module does not write to SQLite or FastAPI. A later sink can POST
AlertCandidate dicts to /api/alerts without changing the generators.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Protocol

from ..config import AIConfig
from ..labels import EVENT_TO_ALERT_TYPE, NORMAL_ACTIVITY, default_severity
from ..types import AlertCandidate, Event, FramePacket


class AlertSink(Protocol):
    def publish(self, alert: AlertCandidate) -> None:
        """Persist or dispatch one alert. Optional."""


class NullSink:
    def publish(self, alert: AlertCandidate) -> None:
        _ = alert


class AlertGenerator:
    def __init__(self, config: AIConfig | None = None, sink: AlertSink | None = None) -> None:
        self.config = config or AIConfig()
        self.sink = sink or NullSink()
        self._last_emitted: dict[tuple[str, str, int | None], float] = {}

    def generate(self, packet: FramePacket, events: list[Event]) -> list[AlertCandidate]:
        alerts: list[AlertCandidate] = []
        for event in events:
            if event.type == NORMAL_ACTIVITY:
                continue
            if event.confidence < self.config.alert_confidence:
                continue
            key = (packet.camera_id, event.type, event.track_id)
            last = self._last_emitted.get(key)
            if last is not None and packet.timestamp - last < self.config.alert_cooldown_seconds:
                continue
            self._last_emitted[key] = packet.timestamp
            alert = AlertCandidate(
                type=EVENT_TO_ALERT_TYPE.get(event.type, event.type),
                severity=event.severity or default_severity(event.type),
                time=_display_time(packet.timestamp),
                station=packet.station,
                platform=packet.platform,
                camera=packet.camera_id,
                confidence=round(event.confidence, 1),
                status="Active",
                description=event.description,
            )
            self.sink.publish(alert)
            alerts.append(alert)
        return alerts


def _display_time(timestamp: float) -> str:
    if timestamp < 1_000_000_000:
        now = datetime.now()
    else:
        try:
            now = datetime.fromtimestamp(timestamp, tz=timezone.utc).astimezone()
        except (OSError, ValueError, OverflowError):
            now = datetime.now()
    return now.strftime("%I:%M %p").lstrip("0")

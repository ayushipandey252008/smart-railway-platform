"""Heuristic abnormal behaviour: running, sharp turns, loitering. No trained model."""

from __future__ import annotations

from ..config import AIConfig
from ..geometry import angle_delta_deg, distance
from ..labels import ABNORMAL_BEHAVIOUR, is_person
from ..types import Event, FramePacket, ObjectDetection, Track
from ..zones import ZoneRegistry


class AbnormalBehaviourAnalyzer:
    name = "abnormal_behaviour"

    def __init__(self, config: AIConfig | None = None, zones: ZoneRegistry | None = None) -> None:
        self.config = config or AIConfig()
        self.zones = zones or ZoneRegistry()
        self._headings: dict[tuple[str, int], float] = {}

    def analyze(
        self,
        packet: FramePacket,
        tracks: list[Track],
        detections: list[ObjectDetection],
    ) -> list[Event]:
        _ = detections
        events: list[Event] = []
        for track in tracks:
            if not is_person(track.class_name):
                continue
            speed = distance((0.0, 0.0), track.velocity)
            reasons: list[str] = []
            if speed >= self.config.run_speed:
                reasons.append(f"running (speed {speed:.2f})")
            if track.stationary_seconds >= self.config.loiter_seconds:
                reasons.append(f"loitering ({track.stationary_seconds:.0f}s)")
            key = (packet.camera_id, track.track_id)
            if track.heading_deg is not None and key in self._headings:
                jump = angle_delta_deg(self._headings[key], track.heading_deg)
                if jump >= self.config.heading_jump_deg and speed > 0.05:
                    reasons.append(f"sudden turn ({jump:.0f} deg)")
            if track.heading_deg is not None:
                self._headings[key] = track.heading_deg
            if not reasons:
                continue
            events.append(
                Event(
                    type=ABNORMAL_BEHAVIOUR,
                    severity="Medium",
                    confidence=track.confidence * 100.0,
                    camera_id=packet.camera_id,
                    description="Abnormal behaviour: " + ", ".join(reasons) + ".",
                    bbox=track.bbox,
                    track_id=track.track_id,
                    extras={"speed": speed, "reasons": reasons},
                )
            )
        return events

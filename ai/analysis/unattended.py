"""Unattended luggage: stationary bag with no person nearby."""

from __future__ import annotations

from ..config import AIConfig
from ..geometry import distance
from ..labels import UNATTENDED_BAG, is_bag, is_person
from ..types import Event, FramePacket, ObjectDetection, Track
from ..zones import ZoneRegistry


class UnattendedObjectAnalyzer:
    name = "unattended"

    def __init__(self, config: AIConfig | None = None, zones: ZoneRegistry | None = None) -> None:
        self.config = config or AIConfig()
        self.zones = zones or ZoneRegistry()

    def analyze(
        self,
        packet: FramePacket,
        tracks: list[Track],
        detections: list[ObjectDetection],
    ) -> list[Event]:
        _ = detections
        people = [t for t in tracks if is_person(t.class_name)]
        events: list[Event] = []
        for track in tracks:
            if not is_bag(track.class_name):
                continue
            if track.stationary_seconds < self.config.unattended_seconds:
                continue
            nearest = min((distance(track.centroid, p.centroid) for p in people), default=1.0)
            if nearest < self.config.unattended_person_gap:
                continue
            events.append(
                Event(
                    type=UNATTENDED_BAG,
                    severity="Medium",
                    confidence=track.confidence * 100.0,
                    camera_id=packet.camera_id,
                    description=(
                        f"Unattended {track.class_name} stationary for "
                        f"{track.stationary_seconds:.0f}s with no person nearby."
                    ),
                    bbox=track.bbox,
                    track_id=track.track_id,
                    extras={"stationary_seconds": track.stationary_seconds, "person_gap": nearest},
                )
            )
        return events

"""Crowd density from person count versus a per-camera capacity."""

from __future__ import annotations

from ..config import AIConfig
from ..labels import HIGH_CROWD_DENSITY, is_person
from ..types import Event, FramePacket, ObjectDetection, Track
from ..zones import ZoneRegistry


class CrowdDensityAnalyzer:
    name = "crowd_density"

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
        zone = self.zones.get(packet.camera_id)
        people = [t for t in tracks if is_person(t.class_name)]
        in_view = [t for t in people if zone.box_in(t.bbox, "platform") or zone.box_in(t.bbox, "track")]
        if not in_view:
            in_view = people
        occupancy = min(100.0, 100.0 * len(in_view) / max(1, self.config.crowd_capacity))
        if occupancy < self.config.crowd_threshold:
            return []
        confidence = max((t.confidence for t in in_view), default=0.9) * 100.0
        return [
            Event(
                type=HIGH_CROWD_DENSITY,
                severity="Medium",
                confidence=confidence,
                camera_id=packet.camera_id,
                description=(
                    f"Crowd density {occupancy:.0f}% "
                    f"({len(in_view)} people) exceeded the {self.config.crowd_threshold:.0f}% threshold."
                ),
                extras={"occupancy": occupancy, "count": len(in_view)},
            )
        ]

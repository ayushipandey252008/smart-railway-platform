"""Restricted-area and track-bed intrusion from zone polygons."""

from __future__ import annotations

from ..config import AIConfig
from ..labels import OBJECT_ON_TRACK, PERSON_ON_TRACK, RESTRICTED_INTRUSION, is_bag, is_person
from ..types import Event, FramePacket, ObjectDetection, Track
from ..zones import ZoneRegistry, subject_point


class IntrusionAnalyzer:
    name = "intrusion"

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
        events: list[Event] = []
        for track in tracks:
            point = subject_point(track)
            on_track = zone.point_in(point, "track")
            restricted = zone.point_in(point, "restricted")
            confidence = track.confidence * 100.0
            if is_person(track.class_name) and on_track:
                events.append(
                    Event(
                        type=PERSON_ON_TRACK,
                        severity="High",
                        confidence=confidence,
                        camera_id=packet.camera_id,
                        description="Person detected on the railway track.",
                        bbox=track.bbox,
                        track_id=track.track_id,
                    )
                )
            elif (not is_person(track.class_name)) and on_track:
                kind = "bag" if is_bag(track.class_name) else "object"
                events.append(
                    Event(
                        type=OBJECT_ON_TRACK,
                        severity="High",
                        confidence=confidence,
                        camera_id=packet.camera_id,
                        description=f"Unidentified {kind} detected on the railway track.",
                        bbox=track.bbox,
                        track_id=track.track_id,
                    )
                )
            elif is_person(track.class_name) and restricted and not on_track:
                events.append(
                    Event(
                        type=RESTRICTED_INTRUSION,
                        severity="High",
                        confidence=confidence,
                        camera_id=packet.camera_id,
                        description="Person entered a restricted area.",
                        bbox=track.bbox,
                        track_id=track.track_id,
                    )
                )
        return events

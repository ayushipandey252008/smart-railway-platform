"""Shared dataclasses passed between detection, tracking, analysis, and alerts.

Confidence conventions:
- ObjectDetection.confidence is 0..1 (YOLO-native).
- Event / AlertCandidate.confidence is 0..100 (matches cameras.confidence
  and alerts.confidence in SQLite / the Streamlit UI).
- ai.detector.Detection.confidence stays 0..100 for the existing camera grid.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class FramePacket:
    """One camera frame plus the metadata analyzers and alerts need."""

    camera_id: str
    image: Any = None
    timestamp: float = 0.0
    frame_index: int = 0
    station: str = ""
    platform: str = ""
    width: int = 0
    height: int = 0

    def size(self) -> tuple[int, int]:
        if self.width > 0 and self.height > 0:
            return self.width, self.height
        image = self.image
        if image is None:
            return 0, 0
        if hasattr(image, "shape"):
            height, width = image.shape[:2]
            return int(width), int(height)
        size = getattr(image, "size", None)
        if size is not None:
            return int(size[0]), int(size[1])
        return 0, 0


@dataclass(frozen=True)
class ObjectDetection:
    """Single-frame object box produced by a Detector. No track id yet."""

    class_name: str
    confidence: float
    bbox: tuple[float, float, float, float]
    class_id: int = -1


@dataclass
class Track:
    """A detection associated across frames by the tracker."""

    track_id: int
    class_name: str
    confidence: float
    bbox: tuple[float, float, float, float]
    centroid: tuple[float, float]
    hits: int = 1
    age: int = 1
    time_since_update: int = 0
    velocity: tuple[float, float] = (0.0, 0.0)
    history: tuple[tuple[float, float], ...] = ()
    stationary_seconds: float = 0.0
    heading_deg: float | None = None
    occluded: bool = False


@dataclass(frozen=True)
class Event:
    """Analyzer finding. Not yet an operator-facing alert row."""

    type: str
    severity: str
    confidence: float
    camera_id: str
    description: str
    bbox: tuple[float, float, float, float] | None = None
    track_id: int | None = None
    extras: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class AlertCandidate:
    """Payload shaped like the existing alerts table / API, not yet persisted."""

    type: str
    severity: str
    time: str
    station: str
    platform: str
    camera: str
    confidence: float
    status: str = "Active"
    description: str = ""


@dataclass
class PipelineResult:
    """Outputs of one pipeline step. UI and persistence stay optional."""

    packet: FramePacket
    detections: list[ObjectDetection]
    tracks: list[Track]
    events: list[Event]
    alerts: list[AlertCandidate]

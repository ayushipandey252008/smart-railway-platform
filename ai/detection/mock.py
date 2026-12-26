"""Detector that replays canned boxes. Used by tests and the UI mock path."""

from __future__ import annotations

from ..types import FramePacket, ObjectDetection


class MockDetector:
    def __init__(self, detections: list[ObjectDetection] | None = None) -> None:
        self._detections = list(
            detections
            if detections is not None
            else [
                ObjectDetection("person", 0.94, (0.18, 0.70, 0.10, 0.22), class_id=0),
                ObjectDetection("suitcase", 0.80, (0.62, 0.48, 0.10, 0.14), class_id=28),
            ]
        )

    def detect(self, packet: FramePacket) -> list[ObjectDetection]:
        _ = packet
        return list(self._detections)

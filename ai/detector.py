"""UI-facing detector contract used by the Streamlit camera grid.

MockRailwayDetector.detect() is unchanged so the frontend can keep calling it.
A later swap can use PipelineRailwayDetector, which still returns list[Detection].
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from .pipeline import InferencePipeline, build_pipeline, packet_from_frame
from .types import FramePacket


@dataclass(frozen=True)
class Detection:
    """Single detection result consumed by camera_grid._draw_detections()."""

    label: str
    confidence: float
    bbox: tuple[float, float, float, float]  # normalized x, y, w, h in 0..1


class RailwayDetector(Protocol):
    def detect(self, frame: Any = None) -> list[Detection]:
        """Return UI detections. `frame` may be a PIL image, numpy array, or None."""


class MockRailwayDetector:
    """Returns canned detections so the UI can render boxes without a model."""

    def detect(self, frame: Any = None) -> list[Detection]:
        """Return mock detections. `frame` may be a PIL image or None."""
        _ = frame  # unused in the mock; kept so the real detector can take a frame
        return [
            Detection(
                label="Person on Track",
                confidence=94.2,
                bbox=(0.18, 0.42, 0.16, 0.38),
            ),
            Detection(
                label="Unattended Bag",
                confidence=79.5,
                bbox=(0.62, 0.55, 0.14, 0.18),
            ),
        ]


class PipelineRailwayDetector:
    """Adapts InferencePipeline to the detect() contract. Not wired into the UI yet.

    Example (not used by Streamlit today)::

        from ultralytics import YOLO  # loaded inside YOLODetector on first call
        detector = PipelineRailwayDetector(mock=False)
        boxes = detector.detect(frame)
    """

    def __init__(
        self,
        pipeline: InferencePipeline | None = None,
        *,
        mock: bool = True,
        camera_id: str = "CAM-01",
    ) -> None:
        self.pipeline = pipeline or build_pipeline(mock=mock)
        self.camera_id = camera_id

    def detect(self, frame: Any = None) -> list[Detection]:
        packet: FramePacket = packet_from_frame(frame, camera_id=self.camera_id)
        result = self.pipeline.process(packet)
        return self.pipeline.to_ui_detections(result)

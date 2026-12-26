"""Orchestrates detect → track → analyze → alerts without mixing their jobs."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Sequence

from .alerts import AlertGenerator
from .analysis import (
    AbnormalBehaviourAnalyzer,
    CrowdDensityAnalyzer,
    IntrusionAnalyzer,
    PanicAnalyzer,
    UnattendedObjectAnalyzer,
)
from .config import AIConfig
from .detection import Detector, MockDetector, YOLODetector
from .tracking import ByteTrackTracker, Tracker
from .types import FramePacket, ObjectDetection, PipelineResult
from .zones import ZoneRegistry

if TYPE_CHECKING:
    from .analysis.base import Analyzer
    from .detector import Detection


class InferencePipeline:
    def __init__(
        self,
        detector: Detector,
        tracker: Tracker,
        analyzers: Sequence[Analyzer],
        alert_generator: AlertGenerator,
        config: AIConfig | None = None,
    ) -> None:
        self.detector = detector
        self.tracker = tracker
        self.analyzers = list(analyzers)
        self.alert_generator = alert_generator
        self.config = config or AIConfig()

    def process(
        self,
        packet: FramePacket,
        detections: list[ObjectDetection] | None = None,
    ) -> PipelineResult:
        boxes = list(detections) if detections is not None else self.detector.detect(packet)
        tracks = self.tracker.update(boxes, packet)
        events = []
        for analyzer in self.analyzers:
            events.extend(analyzer.analyze(packet, tracks, boxes))
        alerts = self.alert_generator.generate(packet, events)
        return PipelineResult(
            packet=packet,
            detections=boxes,
            tracks=tracks,
            events=events,
            alerts=alerts,
        )

    def to_ui_detections(self, result: PipelineResult) -> list[Detection]:
        from .detector import Detection

        boxes: list[Detection] = []
        seen: set[tuple[str, int | None]] = set()
        for event in result.events:
            if event.bbox is None:
                continue
            key = (event.type, event.track_id)
            if key in seen:
                continue
            seen.add(key)
            boxes.append(
                Detection(label=event.type, confidence=event.confidence, bbox=event.bbox)
            )
        return boxes


def build_pipeline(
    *,
    mock: bool = True,
    config: AIConfig | None = None,
    zones: ZoneRegistry | None = None,
    detector: Detector | None = None,
    tracker: Tracker | None = None,
) -> InferencePipeline:
    """Factory used by tests and, later, a worker process. Does not load YOLO unless mock=False."""

    cfg = config or AIConfig()
    zone_registry = zones or ZoneRegistry()
    if detector is None:
        detector = MockDetector() if mock else YOLODetector(cfg)
    if tracker is None:
        tracker = ByteTrackTracker(cfg)
    analyzers = [
        IntrusionAnalyzer(cfg, zone_registry),
        UnattendedObjectAnalyzer(cfg, zone_registry),
        CrowdDensityAnalyzer(cfg, zone_registry),
        AbnormalBehaviourAnalyzer(cfg, zone_registry),
        PanicAnalyzer(cfg, zone_registry),
    ]
    return InferencePipeline(
        detector=detector,
        tracker=tracker,
        analyzers=analyzers,
        alert_generator=AlertGenerator(cfg),
        config=cfg,
    )


def packet_from_frame(
    frame: Any,
    *,
    camera_id: str = "CAM-01",
    station: str = "",
    platform: str = "",
    timestamp: float = 0.0,
) -> FramePacket:
    width, height = 0, 0
    if frame is not None:
        dummy = FramePacket(camera_id=camera_id, image=frame)
        width, height = dummy.size()
    return FramePacket(
        camera_id=camera_id,
        image=frame,
        timestamp=timestamp,
        station=station,
        platform=platform,
        width=width,
        height=height,
    )

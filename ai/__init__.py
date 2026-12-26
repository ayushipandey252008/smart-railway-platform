"""Smart Railway AI package: detect → track → analyze → alerts."""

from .detector import Detection, MockRailwayDetector, PipelineRailwayDetector, RailwayDetector
from .pipeline import InferencePipeline, build_pipeline
from .video_processor import MockFrameSource, OpenCVFrameSource

__all__ = [
    "Detection",
    "InferencePipeline",
    "MockFrameSource",
    "MockRailwayDetector",
    "OpenCVFrameSource",
    "PipelineRailwayDetector",
    "RailwayDetector",
    "build_pipeline",
]

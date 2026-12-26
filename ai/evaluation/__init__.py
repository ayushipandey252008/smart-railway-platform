"""Real-world video evaluation for YOLO + ByteTrack. Does not train or change weights."""

from .discover import discover_videos, is_synthetic
from .metrics import detection_scores, tracking_scores
from .run import evaluate_dataset, evaluate_video

__all__ = [
    "detection_scores",
    "discover_videos",
    "evaluate_dataset",
    "evaluate_video",
    "is_synthetic",
    "tracking_scores",
]

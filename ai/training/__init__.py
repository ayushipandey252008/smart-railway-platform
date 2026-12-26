"""Person-detection YOLO training (transfer learning)."""

from .config import TrainConfig, resolve_device
from .person_yolo import TrainResult, train_person_detector
from .readiness import DatasetNotReady, inspect_person_detection

__all__ = [
    "DatasetNotReady",
    "TrainConfig",
    "TrainResult",
    "inspect_person_detection",
    "resolve_device",
    "train_person_detector",
]

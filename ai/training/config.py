"""Training hyperparameters for person detection. Transfer learning from COCO YOLO."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "ai" / "models"
DEFAULT_WEIGHTS = "yolov8n.pt"


@dataclass
class TrainConfig:
    """Ultralytics train() knobs. `yolov8n.pt` is COCO-pretrained (transfer learning)."""

    weights: str = DEFAULT_WEIGHTS
    epochs: int = 50
    batch: int = 8
    imgsz: int = 640
    device: str = "auto"
    workers: int = 2
    patience: int = 20
    seed: int = 42
    freeze: int = 0
    project: Path = MODELS_DIR / "runs"
    run_name: str = "person_detection"
    export_dir: Path = MODELS_DIR / "person_detection"

    def resolved_device(self) -> str | int:
        return resolve_device(self.device)


def resolve_device(requested: str) -> str | int:
    """`auto` prefers CUDA, then Apple MPS, then CPU. Digits are GPU indexes."""
    value = (requested or "auto").strip().lower()
    if value not in {"", "auto"}:
        return int(value) if value.isdigit() else value
    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.cuda.is_available():
        return 0
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"

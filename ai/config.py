"""Runtime knobs for the AI pipeline. Defaults match Settings page sliders."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

MODELS_DIR = Path(__file__).resolve().parent / "models"
TRAINED_WEIGHTS = MODELS_DIR / "person_detection" / "best.pt"


def resolve_person_weights() -> str:
    """Prefer RAILWAY_YOLO_WEIGHTS, then a finished training export, else COCO YOLOv8n."""
    env = os.environ.get("RAILWAY_YOLO_WEIGHTS")
    if env and env.strip():
        return env.strip()
    if TRAINED_WEIGHTS.is_file():
        return str(TRAINED_WEIGHTS)
    return "yolov8n.pt"


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    return float(raw)


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    return int(raw)


@dataclass
class AIConfig:
    """Thresholds and model paths. No weights are downloaded at import time."""

    weights: str = field(default_factory=resolve_person_weights)
    device: str = field(default_factory=lambda: os.environ.get("RAILWAY_YOLO_DEVICE", ""))
    detect_confidence: float = 0.25
    alert_confidence: float = field(default_factory=lambda: _env_float("RAILWAY_CONFIDENCE_THRESHOLD", 80.0))
    crowd_threshold: float = field(default_factory=lambda: _env_float("RAILWAY_CROWD_THRESHOLD", 75.0))
    crowd_capacity: int = 12
    alert_cooldown_seconds: float = 30.0
    alert_timeout_minutes: int = field(default_factory=lambda: _env_int("RAILWAY_ALERT_TIMEOUT", 5))
    unattended_seconds: float = 8.0
    unattended_person_gap: float = 0.18
    run_speed: float = 0.35
    loiter_seconds: float = 20.0
    heading_jump_deg: float = 90.0
    panic_min_people: int = 5
    panic_speed_factor: float = 2.5
    stampede_score: float = 70.0
    track_high_thresh: float = 0.6
    track_match_thresh: float = 0.3
    track_max_age: int = 30
    history_length: int = 30
    fps_hint: float = 10.0

    @classmethod
    def from_settings(
        cls,
        *,
        crowd_threshold: float | None = None,
        confidence_threshold: float | None = None,
        alert_timeout: int | None = None,
    ) -> AIConfig:
        cfg = cls()
        if crowd_threshold is not None:
            cfg.crowd_threshold = float(crowd_threshold)
        if confidence_threshold is not None:
            cfg.alert_confidence = float(confidence_threshold)
        if alert_timeout is not None:
            cfg.alert_timeout_minutes = int(alert_timeout)
        return cfg

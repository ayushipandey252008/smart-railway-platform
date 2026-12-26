"""YOLO person-detection training: COCO transfer learning, then a held-out test eval.

Training is not started if `inspect_person_detection()` fails. Weights are not
loaded in that case, so a missing dataset cannot be reported as a successful run.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

from .config import TrainConfig
from .data_yaml import write_person_detection_yaml
from .metrics import extract_metrics, write_metrics
from .readiness import DatasetNotReady, Readiness, require_ready

ModelFactory = Callable[[str], Any]


@dataclass
class TrainResult:
    best_model: Path
    last_checkpoint: Path | None
    metrics_path: Path
    metrics: dict[str, Any]
    run_dir: Path
    data_yaml: Path
    device: str | int
    skipped: bool = False


def train_person_detector(
    config: TrainConfig | None = None,
    *,
    dataset_root: Path | None = None,
    model_factory: ModelFactory | None = None,
) -> TrainResult:
    """Fine-tune pretrained YOLO on person_detection. Evaluates on splits/test.txt."""
    cfg = config or TrainConfig()
    readiness = require_ready(dataset_root)
    device = cfg.resolved_device()
    cfg.export_dir.mkdir(parents=True, exist_ok=True)
    cfg.project.mkdir(parents=True, exist_ok=True)
    data_yaml = write_person_detection_yaml(readiness.paths, cfg.export_dir / "data.yaml")
    _write_run_config(cfg, device, readiness, cfg.export_dir / "train_config.json")

    factory = model_factory or _load_yolo
    model = factory(cfg.weights)
    train_kwargs: dict[str, Any] = {
        "data": str(data_yaml),
        "epochs": cfg.epochs,
        "batch": cfg.batch,
        "imgsz": cfg.imgsz,
        "device": device,
        "workers": cfg.workers,
        "patience": cfg.patience,
        "seed": cfg.seed,
        "project": str(cfg.project),
        "name": cfg.run_name,
        "exist_ok": True,
        "pretrained": True,
        "plots": True,
        "save": True,
        "val": True,
    }
    if cfg.freeze > 0:
        train_kwargs["freeze"] = cfg.freeze
    train_output = model.train(**train_kwargs)
    run_dir = Path(getattr(train_output, "save_dir", cfg.project / cfg.run_name))
    best_src = _first_existing(run_dir / "weights" / "best.pt", run_dir / "best.pt")
    last_src = _first_existing(run_dir / "weights" / "last.pt", run_dir / "last.pt")
    if best_src is None:
        raise RuntimeError(f"Training finished but best.pt was not written under {run_dir}")
    best_dest = cfg.export_dir / "best.pt"
    shutil.copy2(best_src, best_dest)
    last_dest = None
    if last_src is not None:
        last_dest = cfg.export_dir / "last.pt"
        shutil.copy2(last_src, last_dest)
    _copy_if_exists(run_dir / "results.csv", cfg.export_dir / "results.csv")

    eval_name = f"{cfg.run_name}_test"
    val_output = model.val(
        data=str(data_yaml),
        split="test",
        imgsz=cfg.imgsz,
        device=device,
        plots=True,
        project=str(cfg.project),
        name=eval_name,
        exist_ok=True,
    )
    metrics = extract_metrics(val_output)
    metrics["dataset"] = str(readiness.paths.root)
    metrics["weights"] = cfg.weights
    metrics["device"] = str(device)
    metrics["epochs"] = cfg.epochs
    metrics["batch"] = cfg.batch
    metrics["imgsz"] = cfg.imgsz
    metrics["train_images"] = len(readiness.train_images)
    metrics["val_images"] = len(readiness.val_images)
    metrics["test_images"] = len(readiness.test_images)
    metrics["train_boxes"] = readiness.train_boxes
    metrics["best_model"] = str(best_dest)
    metrics_path = write_metrics(metrics, cfg.export_dir)
    val_dir = Path(getattr(val_output, "save_dir", cfg.project / eval_name))
    _copy_if_exists(val_dir / "confusion_matrix.png", cfg.export_dir / "confusion_matrix_ultralytics.png")
    return TrainResult(
        best_model=best_dest,
        last_checkpoint=last_dest,
        metrics_path=metrics_path,
        metrics=metrics,
        run_dir=run_dir,
        data_yaml=data_yaml,
        device=device,
    )


def _load_yolo(weights: str) -> Any:
    from ultralytics import YOLO

    return YOLO(weights)


def _first_existing(*candidates: Path) -> Path | None:
    for path in candidates:
        if path.is_file():
            return path
    return None


def _copy_if_exists(source: Path, dest: Path) -> None:
    if source.is_file():
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, dest)


def _write_run_config(cfg: TrainConfig, device: str | int, readiness: Readiness, path: Path) -> None:
    payload = asdict(cfg)
    payload["project"] = str(cfg.project)
    payload["export_dir"] = str(cfg.export_dir)
    payload["resolved_device"] = device
    payload["dataset"] = str(readiness.paths.root)
    payload["train_images"] = len(readiness.train_images)
    payload["val_images"] = len(readiness.val_images)
    payload["test_images"] = len(readiness.test_images)
    payload["transfer_learning"] = (
        f"Fine-tune {cfg.weights} (COCO pretrained backbone) on classes "
        "person, backpack, handbag, suitcase. Detection head is re-initialized for 4 classes."
    )
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

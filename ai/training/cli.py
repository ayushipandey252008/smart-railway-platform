"""CLI for person-detection training.

    python -m ai.training --check
    python -m ai.training --epochs 50 --batch 8 --imgsz 640 --device auto
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import DEFAULT_WEIGHTS, MODELS_DIR, TrainConfig
from .person_yolo import DatasetNotReady, train_person_detector
from .readiness import inspect_person_detection


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fine-tune pretrained YOLO on ai/datasets/person_detection (no frontend changes)."
    )
    parser.add_argument("--check", action="store_true", help="Only inspect the dataset; do not train")
    parser.add_argument("--weights", default=DEFAULT_WEIGHTS, help="Pretrained YOLO weights (transfer learning)")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="auto", help="auto | cpu | 0 | mps | cuda:0")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--freeze", type=int, default=0, help="Freeze first N layers (0 = train all)")
    parser.add_argument("--dataset-root", type=Path, default=None, help="Override ai/datasets parent")
    parser.add_argument("--export-dir", type=Path, default=MODELS_DIR / "person_detection")
    parser.add_argument("--project", type=Path, default=MODELS_DIR / "runs")
    parser.add_argument("--name", default="person_detection")
    args = parser.parse_args(argv)

    readiness = inspect_person_detection(args.dataset_root)
    if args.check or not readiness.ok:
        if readiness.ok:
            print("Dataset is ready for person-detection training.")
            print(f"train={len(readiness.train_images)} val={len(readiness.val_images)} "
                  f"test={len(readiness.test_images)} boxes={readiness.train_boxes}")
            return 0
        print("Dataset is not ready for training. No weights were loaded and no model was saved.", file=sys.stderr)
        for reason in readiness.reasons:
            print(f"- {reason}", file=sys.stderr)
        return 2

    config = TrainConfig(
        weights=args.weights,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        workers=args.workers,
        patience=args.patience,
        seed=args.seed,
        freeze=args.freeze,
        project=args.project,
        run_name=args.name,
        export_dir=args.export_dir,
    )
    try:
        result = train_person_detector(config, dataset_root=args.dataset_root)
    except DatasetNotReady as exc:
        print(str(exc), file=sys.stderr)
        print("Training was not started. No model was saved.", file=sys.stderr)
        return 2
    print(f"best_model={result.best_model}")
    print(f"metrics={result.metrics_path}")
    summary = {
        "precision": result.metrics.get("precision"),
        "recall": result.metrics.get("recall"),
        "mAP50": result.metrics.get("mAP50"),
        "mAP50-95": result.metrics.get("mAP50-95"),
        "device": result.device,
    }
    print(json.dumps(summary, indent=2))
    return 0

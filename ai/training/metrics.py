"""Extract precision, recall, mAP and confusion matrix from Ultralytics val results."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from ..datasets.catalog import PERSON_CLASSES

CLASS_NAMES = list(PERSON_CLASSES)


def extract_metrics(results: Any, class_names: list[str] | None = None) -> dict[str, Any]:
    names = class_names or CLASS_NAMES
    box = getattr(results, "box", None)
    precision = _metric(box, "mp")
    recall = _metric(box, "mr")
    map50 = _metric(box, "map50")
    map5095 = _metric(box, "map")
    per_class: dict[str, float] = {}
    maps = getattr(box, "maps", None) if box is not None else None
    if maps is not None:
        values = maps.tolist() if hasattr(maps, "tolist") else list(maps)
        for index, name in enumerate(names):
            if index < len(values):
                per_class[name] = float(values[index])
    matrix = _confusion_matrix(results)
    labels = _matrix_labels(matrix, names)
    return {
        "precision": precision,
        "recall": recall,
        "mAP50": map50,
        "mAP50-95": map5095,
        "per_class_mAP50-95": per_class,
        "confusion_matrix": matrix,
        "confusion_matrix_labels": labels,
    }


def write_metrics(metrics: dict[str, Any], directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "metrics.json"
    path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    markdown = directory / "evaluation.md"
    markdown.write_text(_markdown(metrics), encoding="utf-8")
    matrix = metrics.get("confusion_matrix")
    labels = metrics.get("confusion_matrix_labels") or CLASS_NAMES
    if matrix:
        save_confusion_matrix_png(matrix, labels, directory / "confusion_matrix.png")
    return path


def save_confusion_matrix_png(matrix: list[list[float]], labels: list[str], path: Path) -> Path:
    rows = len(matrix)
    cols = len(matrix[0]) if matrix else 0
    cell = 36
    left = 90
    top = 24
    width = left + cols * cell + 16
    height = top + rows * cell + 48
    image = Image.new("RGB", (width, height), (15, 23, 42))
    draw = ImageDraw.Draw(image)
    peak = max((max(row) if row else 0) for row in matrix) or 1
    for r, row in enumerate(matrix):
        for c, value in enumerate(row):
            t = float(value) / float(peak)
            color = (int(15 + 224 * t), int(23 + 80 * (1 - t)), int(42 + 40 * (1 - t)))
            x0, y0 = left + c * cell, top + r * cell
            draw.rectangle([x0, y0, x0 + cell - 2, y0 + cell - 2], fill=color)
            draw.text((x0 + 4, y0 + 10), str(int(value)), fill=(226, 232, 240))
        name = labels[r] if r < len(labels) else str(r)
        draw.text((4, top + r * cell + 10), name[:12], fill=(148, 163, 184))
    for c in range(cols):
        name = labels[c] if c < len(labels) else str(c)
        draw.text((left + c * cell + 2, top + rows * cell + 8), name[:8], fill=(148, 163, 184))
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, format="PNG")
    return path


def _metric(box: Any, name: str) -> float | None:
    if box is None:
        return None
    value = getattr(box, name, None)
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _confusion_matrix(results: Any) -> list[list[float]] | None:
    cm = getattr(results, "confusion_matrix", None)
    if cm is None:
        return None
    matrix = getattr(cm, "matrix", cm)
    if hasattr(matrix, "tolist"):
        raw = matrix.tolist()
    else:
        raw = matrix
    if not raw:
        return None
    return [[float(cell) for cell in row] for row in raw]


def _matrix_labels(matrix: list[list[float]] | None, names: list[str]) -> list[str]:
    if not matrix:
        return list(names)
    size = len(matrix)
    if size == len(names) + 1:
        return list(names) + ["background"]
    if size == len(names):
        return list(names)
    return [str(index) for index in range(size)]


def _markdown(metrics: dict[str, Any]) -> str:
    lines = [
        "# Person detection test-set evaluation",
        "",
        f"- Precision: {_fmt(metrics.get('precision'))}",
        f"- Recall: {_fmt(metrics.get('recall'))}",
        f"- mAP50: {_fmt(metrics.get('mAP50'))}",
        f"- mAP50-95: {_fmt(metrics.get('mAP50-95'))}",
        "",
        "## Per-class mAP50-95",
        "",
        "| Class | mAP50-95 |",
        "|---|---|",
    ]
    per_class = metrics.get("per_class_mAP50-95") or {}
    for name, value in per_class.items():
        lines.append(f"| {name} | {_fmt(value)} |")
    if not per_class:
        lines.append("| _(none)_ | — |")
    lines.append("")
    return "\n".join(lines)


def _fmt(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value:.4f}"

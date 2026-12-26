"""Refuse training unless person_detection media, labels, and disjoint splits exist."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from ..datasets.annotations import parse_yolo_line
from ..datasets.catalog import DATASETS_ROOT, IMAGE_EXTENSIONS, TaskPaths, get_task
from ..datasets.split import collect_samples
from ..datasets.validate import format_report, validate_dataset


class DatasetNotReady(RuntimeError):
    """Raised before any YOLO weights are loaded or checkpoints are written."""

    def __init__(self, reasons: list[str]) -> None:
        self.reasons = reasons
        message = "Dataset is not ready for training:\n" + "\n".join(f"- {item}" for item in reasons)
        super().__init__(message)


@dataclass
class Readiness:
    paths: TaskPaths
    reasons: list[str] = field(default_factory=list)
    train_images: list[Path] = field(default_factory=list)
    val_images: list[Path] = field(default_factory=list)
    test_images: list[Path] = field(default_factory=list)
    train_boxes: int = 0

    @property
    def ok(self) -> bool:
        return not self.reasons


def inspect_person_detection(root: Path | None = None) -> Readiness:
    """Validate config, labels, media, attribution, and video-disjoint splits."""
    spec = get_task("person_detection")
    datasets_root = root or DATASETS_ROOT
    paths = TaskPaths.for_task(spec.name, datasets_root)
    report = validate_dataset(spec.name, root=datasets_root, require_media=True)
    reasons = _report_reasons(report)
    readiness = Readiness(paths=paths, reasons=list(reasons))

    if not paths.root.is_dir():
        readiness.reasons.append(f"Missing dataset directory {paths.root}")
        return readiness

    train_list = paths.splits / "train.txt"
    val_list = paths.splits / "val.txt"
    test_list = paths.splits / "test.txt"
    readiness.train_images = _listed_images(paths, train_list, readiness.reasons, "train")
    readiness.val_images = _listed_images(paths, val_list, readiness.reasons, "val")
    readiness.test_images = _listed_images(paths, test_list, readiness.reasons, "test")

    if readiness.train_images and readiness.test_images:
        train_videos = _video_ids(paths, readiness.train_images)
        test_videos = _video_ids(paths, readiness.test_images)
        overlap = train_videos & test_videos
        if overlap:
            readiness.reasons.append(
                f"Train and test share video_id {sorted(overlap)}; "
                "never mix footage from the same video."
            )

    readiness.train_boxes = _count_boxes(paths, readiness.train_images, readiness.reasons)
    if readiness.train_images and readiness.train_boxes == 0:
        readiness.reasons.append("Training split has no YOLO boxes. Label at least one person or bag.")

    found = list(spec.classes)
    if paths.classes_file.is_file():
        from ..datasets.catalog import load_classes_yaml

        loaded = load_classes_yaml(paths.classes_file)
        if loaded and [name.lower() for name in loaded] != [name.lower() for name in found]:
            readiness.reasons.append(f"classes.yaml {loaded} does not match {found}")
    return readiness


def require_ready(root: Path | None = None) -> Readiness:
    readiness = inspect_person_detection(root)
    if not readiness.ok:
        raise DatasetNotReady(readiness.reasons)
    return readiness


def _report_reasons(report) -> list[str]:
    reasons: list[str] = []
    reasons.extend(report.errors)
    for issue in report.media_issues:
        reasons.append(f"media {issue.code}: {issue.path}: {issue.message}")
    for issue in report.annotation_issues:
        reasons.append(f"annotation {issue.code}: {issue.path}: {issue.message}")
    if not reasons and not report.ok:
        reasons.append(format_report(report).strip())
    return reasons


def _listed_images(paths: TaskPaths, list_path: Path, reasons: list[str], split: str) -> list[Path]:
    if not list_path.is_file():
        reasons.append(
            f"Missing {list_path.relative_to(paths.root)} — "
            "run `python -m ai.datasets split --task person_detection` first."
        )
        return []
    lines = [line.strip() for line in list_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not lines:
        reasons.append(f"{split} split file is empty: {list_path}")
        return []
    images: list[Path] = []
    for rel in lines:
        image = (paths.root / rel).resolve()
        if not image.is_file() or image.suffix.lower() not in IMAGE_EXTENSIONS:
            reasons.append(f"{split} lists missing or non-image path: {rel}")
            continue
        images.append(image)
        label = paths.labels / f"{image.stem}.txt"
        if not label.is_file():
            reasons.append(f"{split} image {rel} has no label {label.relative_to(paths.root)}")
    if split in {"train", "test"} and not images:
        reasons.append(f"{split} split resolved to zero images.")
    return images


def _count_boxes(paths: TaskPaths, images: list[Path], reasons: list[str]) -> int:
    spec = get_task("person_detection")
    total = 0
    for image in images:
        label = paths.labels / f"{image.stem}.txt"
        if not label.is_file():
            continue
        for line in label.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                box = parse_yolo_line(line, allow_track_id=False)
            except ValueError as exc:
                reasons.append(f"{label.name}: {exc}")
                continue
            if box.class_id < 0 or box.class_id >= len(spec.classes):
                reasons.append(f"{label.name}: class_id {box.class_id} is not in {spec.classes}")
                continue
            total += 1
    return total


def _video_ids(paths: TaskPaths, images: list[Path]) -> set[str]:
    by_path = {sample.path.resolve(): sample.video_id for sample in collect_samples(paths)}
    return {by_path.get(image, image.stem) for image in images}

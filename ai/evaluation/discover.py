"""Find person-detection videos and any real ground-truth that belongs to them."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from ..datasets.annotations import parse_yolo_line
from ..datasets.attribution import SourceRecord, index_manifest, load_manifest, lookup
from ..datasets.catalog import DATASETS_ROOT, VIDEO_EXTENSIONS, TaskPaths, get_task, iter_files
from ..datasets.split import FRAME_SUFFIX, video_id_from_name
from ..geometry import xyxy_to_xywh

SYNTHETIC_MARKERS = (
    "synthetic",
    "generated",
    "demo",
    "mock",
    "sample_crossing",
    "fake",
    "procedural",
)
UNLABELLED_MARKERS = ("unlabelled", "unlabeled", "no ground truth", "no-gt", "nagt")


@dataclass(frozen=True)
class GroundTruthBox:
    bbox: tuple[float, float, float, float]
    class_id: int
    class_name: str
    track_id: int | None = None
    normalized: bool = True


@dataclass
class VideoCase:
    video_id: str
    path: Path
    record: SourceRecord | None
    synthetic: bool
    synthetic_reason: str = ""
    unlabelled: bool = False
    detection_gt: dict[int, list[GroundTruthBox]] = field(default_factory=dict)
    tracking_gt: dict[int, list[GroundTruthBox]] = field(default_factory=dict)

    @property
    def has_detection_gt(self) -> bool:
        return bool(self.detection_gt)

    @property
    def has_tracking_gt(self) -> bool:
        return bool(self.tracking_gt)

    @property
    def gt_blocked_reason(self) -> str | None:
        if self.synthetic:
            return self.synthetic_reason or "synthetic footage cannot be used as ground truth"
        if self.unlabelled:
            return "listed as unlabelled; not treated as ground truth"
        return None


def discover_videos(
    *,
    dataset_root: Path | None = None,
    tracking_root: Path | None = None,
) -> list[VideoCase]:
    """List clips under person_detection/videos plus any usable GT.

    Unlabelled clips are included so they can still be processed. Their
    detection/tracking metrics stay unavailable. Synthetic clips never expose GT.
    """
    paths = TaskPaths.for_task("person_detection", dataset_root or DATASETS_ROOT)
    spec = get_task("person_detection")
    records = index_manifest(load_manifest(paths.manifest))
    videos = iter_files(paths.videos, VIDEO_EXTENSIONS)
    cases: list[VideoCase] = []
    for path in sorted(videos):
        record = lookup(records, path, paths.root)
        video_id = video_id_from_name(path, record)
        synthetic, reason = is_synthetic(path, record, video_id)
        unlabelled = is_unlabelled_note(record)
        detection_gt = load_detection_gt(paths, video_id, spec.classes)
        tracking_gt = load_tracking_gt(paths, video_id, spec.classes)
        tracking_root_path = tracking_root
        if tracking_root_path is None:
            tracking_root_path = (dataset_root or DATASETS_ROOT) / "tracking"
        task_mot = load_mot_sequence(tracking_root_path / "labels" / video_id / "gt.txt", spec.classes)
        if task_mot:
            tracking_gt = task_mot
        if synthetic or unlabelled:
            detection_gt = {}
            tracking_gt = {}
        cases.append(
            VideoCase(
                video_id=video_id,
                path=path,
                record=record,
                synthetic=synthetic,
                synthetic_reason=reason,
                unlabelled=unlabelled,
                detection_gt=detection_gt,
                tracking_gt=tracking_gt,
            )
        )
    return cases


def is_synthetic(path: Path, record: SourceRecord | None, video_id: str = "") -> tuple[bool, str]:
    parts = [path.name, path.stem, video_id]
    if record is not None:
        parts.extend([record.source, record.notes, record.license, record.path])
    blob = " ".join(parts).lower()
    for marker in SYNTHETIC_MARKERS:
        if marker in blob:
            return True, f"marked synthetic ({marker})"
    return False, ""


def is_unlabelled_note(record: SourceRecord | None) -> bool:
    if record is None:
        return False
    blob = f"{record.notes} {record.source}".lower()
    return any(marker in blob for marker in UNLABELLED_MARKERS)


def load_detection_gt(paths: TaskPaths, video_id: str, classes: tuple[str, ...]) -> dict[int, list[GroundTruthBox]]:
    frames: dict[int, list[GroundTruthBox]] = {}
    if not paths.labels.is_dir():
        return frames
    for label in paths.labels.rglob("*.txt"):
        if label.name.lower() in {"gt.txt", "seqinfo.txt"}:
            continue
        frame_index = _frame_index_for_video(label, video_id)
        if frame_index is None:
            continue
        boxes = _yolo_file_boxes(label, classes)
        if not boxes:
            continue
        frames.setdefault(frame_index, []).extend(boxes)
    return frames


def load_tracking_gt(paths: TaskPaths, video_id: str, classes: tuple[str, ...]) -> dict[int, list[GroundTruthBox]]:
    mot = load_mot_sequence(paths.labels / video_id / "gt.txt", classes)
    if mot:
        return mot
    frames: dict[int, list[GroundTruthBox]] = {}
    if not paths.labels.is_dir():
        return frames
    for label in paths.labels.rglob("*.txt"):
        if label.name.lower() in {"gt.txt", "seqinfo.txt"}:
            continue
        frame_index = _frame_index_for_video(label, video_id)
        if frame_index is None:
            continue
        tracked = [box for box in _yolo_file_boxes(label, classes) if box.track_id is not None]
        if tracked:
            frames.setdefault(frame_index, []).extend(tracked)
    return frames


def load_mot_sequence(path: Path, classes: tuple[str, ...]) -> dict[int, list[GroundTruthBox]]:
    frames: dict[int, list[GroundTruthBox]] = {}
    if not path.is_file():
        return frames
    width, height = _mot_size(path.parent)
    for line in path.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text or text.startswith("#"):
            continue
        parts = [part.strip() for part in text.split(",")]
        if len(parts) < 6:
            continue
        try:
            frame = int(float(parts[0]))
            track_id = int(float(parts[1]))
            left, top, box_w, box_h = (float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5]))
        except ValueError:
            continue
        conf = float(parts[6]) if len(parts) > 6 else 1.0
        if conf == 0:
            continue
        class_id = 0
        if len(parts) > 7:
            try:
                class_id = int(float(parts[7]))
            except ValueError:
                class_id = 0
        if not _mot_is_person(class_id, classes):
            continue
        if width > 0 and height > 0:
            bbox = xyxy_to_xywh(left / width, top / height, (left + box_w) / width, (top + box_h) / height)
            normalized = True
        elif max(abs(left), abs(top), abs(box_w), abs(box_h)) <= 1.5:
            bbox = xyxy_to_xywh(left, top, left + box_w, top + box_h)
            normalized = True
        else:
            bbox = (left, top, box_w, box_h)
            normalized = False
        frames.setdefault(frame, []).append(
            GroundTruthBox(
                bbox=bbox,
                class_id=0,
                class_name="person",
                track_id=track_id,
                normalized=normalized,
            )
        )
    return frames


def yolo_center_to_xywh(xc: float, yc: float, width: float, height: float) -> tuple[float, float, float, float]:
    return (xc - width / 2.0, yc - height / 2.0, width, height)


def _yolo_file_boxes(path: Path, classes: tuple[str, ...]) -> list[GroundTruthBox]:
    boxes: list[GroundTruthBox] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            parsed = parse_yolo_line(line, allow_track_id=True)
        except ValueError:
            continue
        xc, yc, width, height = parsed.bbox
        class_name = classes[parsed.class_id] if 0 <= parsed.class_id < len(classes) else str(parsed.class_id)
        boxes.append(
            GroundTruthBox(
                bbox=yolo_center_to_xywh(xc, yc, width, height),
                class_id=parsed.class_id,
                class_name=class_name,
                track_id=parsed.track_id,
            )
        )
    return boxes


def _frame_index_for_video(path: Path, video_id: str) -> int | None:
    stem = path.stem
    if path.parent.name == video_id:
        if stem.isdigit():
            return int(stem)
        match = FRAME_SUFFIX.match(stem)
        if match:
            return int(match.group("frame"))
        return None
    match = FRAME_SUFFIX.match(stem)
    if not match:
        return None
    if match.group("video") != video_id:
        return None
    return int(match.group("frame"))


def _mot_size(sequence_dir: Path) -> tuple[int, int]:
    info = sequence_dir / "seqinfo.ini"
    if not info.is_file():
        return (0, 0)
    width = height = 0
    for line in info.read_text(encoding="utf-8").splitlines():
        if line.lower().startswith("imwidth"):
            width = int(line.split("=", 1)[1].strip())
        elif line.lower().startswith("imheight"):
            height = int(line.split("=", 1)[1].strip())
    return width, height


def _mot_is_person(class_id: int, classes: tuple[str, ...]) -> bool:
    if class_id in (-1, 0, 1):
        return True
    if 0 <= class_id < len(classes):
        return classes[class_id].lower() == "person"
    return False

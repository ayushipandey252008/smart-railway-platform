"""Run YOLO + ByteTrack on person_detection videos. Does not train or write weights."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from ..config import AIConfig
from ..datasets.catalog import DATASETS_ROOT
from ..detection.yolo import YOLODetector
from ..labels import is_person
from ..sources.opencv import OpenCVFrameSource
from ..tracker import resolve_person_weights
from ..tracking.bytetrack import ByteTrackTracker
from ..types import FramePacket, ObjectDetection, Track
from .discover import GroundTruthBox, VideoCase, discover_videos
from .metrics import DetectionScores, PredBox, TrackingScores, detection_scores, tracking_scores
from .render import VideoWriter, save_preview

SourceFactory = Callable[[VideoCase], Iterable[FramePacket]]


@dataclass
class VideoReport:
    video_id: str
    path: str
    synthetic: bool
    unlabelled: bool
    frames: int = 0
    detection: DetectionScores = field(default_factory=DetectionScores)
    tracking: TrackingScores = field(default_factory=TrackingScores)
    annotated_video: str | None = None
    previews: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    error: str | None = None
    weights: str = ""

    def as_dict(self) -> dict:
        return {
            "video_id": self.video_id,
            "path": self.path,
            "synthetic": self.synthetic,
            "unlabelled": self.unlabelled,
            "frames": self.frames,
            "weights": self.weights,
            "error": self.error,
            "notes": self.notes,
            "annotated_video": self.annotated_video,
            "previews": self.previews,
            "detection": self.detection.as_dict(),
            "tracking": self.tracking.as_dict(),
        }


@dataclass
class DatasetReport:
    videos: list[VideoReport]
    detection: DetectionScores
    tracking: TrackingScores
    weights: str
    output_dir: str
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "weights": self.weights,
            "output_dir": self.output_dir,
            "video_count": len(self.videos),
            "notes": self.notes,
            "detection": self.detection.as_dict(),
            "tracking": self.tracking.as_dict(),
            "videos": [item.as_dict() for item in self.videos],
        }


class PacketSource:
    """In-memory frames for tests. Does not open files or load YOLO."""

    def __init__(self, packets: Sequence[FramePacket]) -> None:
        self.packets = list(packets)

    def __iter__(self):
        yield from self.packets

    def close(self) -> None:
        return None


def evaluate_dataset(
    *,
    dataset_root: Path | None = None,
    output_dir: Path | None = None,
    detector: Any | None = None,
    config: AIConfig | None = None,
    source_factory: SourceFactory | None = None,
    max_frames: int = 0,
    preview_every: int = 10,
    write_video: bool = True,
    weights: str | None = None,
) -> DatasetReport:
    root = dataset_root or DATASETS_ROOT
    cases = discover_videos(dataset_root=root)
    dest = output_dir or (root / "person_detection" / "reports" / "video_eval")
    dest.mkdir(parents=True, exist_ok=True)
    cfg = config or AIConfig()
    weight_name = weights or cfg.weights or resolve_person_weights()
    if detector is None:
        detector = YOLODetector(replace(cfg, weights=weight_name))
    reports: list[VideoReport] = []
    for case in cases:
        reports.append(
            evaluate_video(
                case,
                detector=detector,
                config=cfg,
                output_dir=dest,
                source_factory=source_factory,
                max_frames=max_frames,
                preview_every=preview_every,
                write_video=write_video,
                weights=weight_name,
            )
        )
    from .metrics import combine_detection, combine_tracking

    det_reason, track_reason = _aggregate_reasons(cases, reports)
    aggregate = DatasetReport(
        videos=reports,
        detection=combine_detection((item.detection for item in reports), empty_reason=det_reason),
        tracking=combine_tracking((item.tracking for item in reports), empty_reason=track_reason),
        weights=weight_name,
        output_dir=str(dest),
        notes=_dataset_notes(cases, reports),
    )
    from .report import write_reports

    write_reports(dest, aggregate)
    return aggregate


def evaluate_video(
    case: VideoCase,
    *,
    detector: Any,
    config: AIConfig | None = None,
    output_dir: Path,
    source_factory: SourceFactory | None = None,
    max_frames: int = 0,
    preview_every: int = 10,
    write_video: bool = True,
    weights: str = "",
) -> VideoReport:
    report = VideoReport(
        video_id=case.video_id,
        path=str(case.path),
        synthetic=case.synthetic,
        unlabelled=case.unlabelled,
        weights=weights,
    )
    if case.synthetic:
        report.notes.append("synthetic footage is processed for visualisation only; it is never ground truth")
    if case.unlabelled:
        report.notes.append("unlabelled footage is processed; detection and tracking metrics stay unavailable")
    source = None
    writer = None
    tracker = ByteTrackTracker(config or AIConfig())
    detection_pairs: list[tuple[list[PredBox], list[GroundTruthBox]]] = []
    tracking_pairs: list[tuple[list[PredBox], list[GroundTruthBox]]] = []
    video_dir = output_dir / case.video_id
    preview_dir = video_dir / "previews"
    try:
        source = (source_factory or default_source_factory)(case)
        if write_video:
            writer = VideoWriter(video_dir / f"{case.video_id}_annotated.mp4")
        for packet in source:
            if max_frames and packet.frame_index > max_frames:
                break
            detections = detector.detect(packet)
            people = [det for det in detections if is_person(det.class_name)]
            tracks = tracker.update(people, packet)
            report.frames += 1
            width, height = packet.size()
            det_gt = _normalized(case.detection_gt.get(packet.frame_index, []), width, height)
            track_gt = _normalized(case.tracking_gt.get(packet.frame_index, []), width, height)
            if case.has_detection_gt and packet.frame_index in case.detection_gt:
                detection_pairs.append((_pred_from_detections(people), det_gt))
            if case.has_tracking_gt and packet.frame_index in case.tracking_gt:
                tracking_pairs.append((_pred_from_tracks(tracks), track_gt))
            if writer is not None:
                writer.write(packet, tracks)
            if packet.image is not None and _want_preview(packet.frame_index, preview_every, report.frames == 1):
                saved = save_preview(
                    preview_dir / f"{case.video_id}_{packet.frame_index:06d}.jpg",
                    packet.image,
                    tracks,
                    camera_id=packet.camera_id or case.video_id,
                )
                if saved is not None:
                    report.previews.append(str(saved))
        if report.frames == 0:
            report.error = "video produced no readable frames"
            report.notes.append(report.error)
        report.detection = detection_scores(
            detection_pairs,
            reason_if_empty=_detection_reason(case, detection_pairs),
        )
        report.tracking = tracking_scores(
            tracking_pairs,
            reason_if_empty=_tracking_reason(case, tracking_pairs),
        )
        if writer is not None:
            written = writer.close()
            writer = None
            if written is not None:
                report.annotated_video = str(written)
            else:
                report.notes.append("annotated video was not written (OpenCV writer unavailable)")
    except Exception as exc:
        report.error = str(exc)
        report.notes.append(f"processing stopped: {exc}")
        report.detection = detection_scores([], reason_if_empty=_detection_reason(case, detection_pairs))
        report.tracking = tracking_scores([], reason_if_empty=_tracking_reason(case, tracking_pairs))
        if writer is not None:
            writer.close()
    finally:
        close = getattr(source, "close", None)
        if callable(close):
            close()
    return report


def default_source_factory(case: VideoCase) -> Iterable[FramePacket]:
    try:
        import cv2  # noqa: F401
    except ImportError as exc:
        raise RuntimeError("OpenCV is required to read evaluation videos.") from exc
    return OpenCVFrameSource(str(case.path), camera_id=case.video_id)


def _pred_from_detections(detections: Sequence[ObjectDetection]) -> list[PredBox]:
    return [
        PredBox(bbox=det.bbox, confidence=det.confidence, class_name=det.class_name)
        for det in detections
    ]


def _pred_from_tracks(tracks: Sequence[Track]) -> list[PredBox]:
    return [
        PredBox(
            bbox=track.bbox,
            confidence=track.confidence,
            track_id=track.track_id,
            class_name=track.class_name,
        )
        for track in tracks
        if is_person(track.class_name)
    ]


def _normalized(boxes: Sequence[GroundTruthBox], width: int, height: int) -> list[GroundTruthBox]:
    out: list[GroundTruthBox] = []
    for box in boxes:
        if box.normalized:
            out.append(box)
            continue
        if width <= 0 or height <= 0:
            continue
        x, y, w, h = box.bbox
        out.append(
            replace(
                box,
                bbox=(x / width, y / height, w / width, h / height),
                normalized=True,
            )
        )
    return out


def _want_preview(frame_index: int, every: int, first: bool) -> bool:
    if first:
        return True
    step = max(1, every)
    return frame_index % step == 0


def _detection_reason(case: VideoCase, pairs: Sequence) -> str:
    blocked = case.gt_blocked_reason
    if blocked:
        return blocked
    if not case.has_detection_gt:
        return "no person-detection annotations"
    if not pairs:
        return "annotations exist but none matched processed frame indices"
    return "no annotated frames"


def _tracking_reason(case: VideoCase, pairs: Sequence) -> str:
    blocked = case.gt_blocked_reason
    if blocked:
        return blocked
    if not case.has_tracking_gt:
        return "no tracking annotations"
    if not pairs:
        return "tracking annotations exist but none matched processed frame indices"
    return "no tracking annotations"


def _dataset_notes(cases: Sequence[VideoCase], reports: Sequence[VideoReport]) -> list[str]:
    notes = [
        "This run loads existing YOLO weights for inference only. It does not train or modify checkpoints.",
        "Precision, recall, and confidence are computed only on frames that have person-detection ground truth.",
        "ID switches and ID consistency are computed only where tracking annotations exist.",
        "Synthetic and unlabelled clips are never treated as ground truth.",
    ]
    labelled = sum(1 for case in cases if case.has_detection_gt)
    tracked = sum(1 for case in cases if case.has_tracking_gt)
    synthetic = sum(1 for case in cases if case.synthetic)
    unlabelled = sum(1 for case in cases if case.unlabelled)
    notes.append(
        f"{len(cases)} video(s): {labelled} with detection GT, {tracked} with tracking GT, "
        f"{synthetic} synthetic, {unlabelled} unlabelled."
    )
    errors = [item.video_id for item in reports if item.error]
    if errors:
        notes.append("processing errors: " + ", ".join(errors))
    return notes


def _aggregate_reasons(cases: Sequence[VideoCase], reports: Sequence[VideoReport]) -> tuple[str, str]:
    if not cases:
        return "no videos in person_detection/videos", "no videos in person_detection/videos"
    if any(item.detection.precision.status == "measured" for item in reports):
        det = "measured"
    elif all(case.synthetic or case.unlabelled for case in cases):
        det = "all clips are synthetic or unlabelled"
    elif not any(case.has_detection_gt for case in cases):
        det = "no person-detection annotations"
    else:
        det = "no annotated frames overlapped processed clips"
    if any(item.tracking.id_switches.status == "measured" for item in reports):
        track = "measured"
    elif all(case.synthetic or case.unlabelled for case in cases):
        track = "all clips are synthetic or unlabelled"
    elif not any(case.has_tracking_gt for case in cases):
        track = "no tracking annotations"
    else:
        track = "no tracking annotations overlapped processed clips"
    return det, track

"""Multi-person ByteTrack on top of the YOLO person detector.

Independent of Streamlit. Each camera keeps its own ByteTrack state so IDs
are persistent per stream, including through short occlusions.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable

from .config import AIConfig, resolve_person_weights
from .detection.yolo import YOLODetector
from .geometry import xywh_to_xyxy
from .labels import is_person
from .sources.opencv import OpenCVFrameSource
from .tracking.bytetrack import ByteTrackTracker
from .types import FramePacket, ObjectDetection, Track

TRACK_COLORS = [
    (59, 130, 246),
    (239, 68, 68),
    (34, 197, 94),
    (245, 158, 11),
    (168, 85, 247),
    (14, 165, 233),
    (244, 63, 94),
    (132, 204, 22),
]


@dataclass
class TrackedPerson:
    """One identity on one camera for the current frame."""

    track_id: int
    camera_id: str
    bbox: tuple[float, float, float, float]
    centroid: tuple[float, float]
    trajectory: tuple[tuple[float, float], ...]
    velocity: tuple[float, float]
    confidence: float
    occluded: bool = False
    hits: int = 1
    age: int = 1

    @classmethod
    def from_track(cls, track: Track, camera_id: str) -> TrackedPerson:
        return cls(
            track_id=track.track_id,
            camera_id=camera_id,
            bbox=track.bbox,
            centroid=track.centroid,
            trajectory=track.history,
            velocity=track.velocity,
            confidence=track.confidence,
            occluded=track.occluded,
            hits=track.hits,
            age=track.age,
        )


@dataclass
class TrackFrame:
    camera_id: str
    frame_index: int
    timestamp: float
    tracks: list[TrackedPerson]
    detections: int = 0
    image: Any = None

    @property
    def active_count(self) -> int:
        return sum(1 for track in self.tracks if not track.occluded)

    @property
    def occluded_count(self) -> int:
        return sum(1 for track in self.tracks if track.occluded)


@dataclass
class CameraStats:
    camera_id: str
    unique_people: int
    active: int
    occluded: int
    frames: int = 0


class PersonTracker:
    """YOLO detections → ByteTrack IDs for a single camera."""

    def __init__(
        self,
        camera_id: str = "CAM-01",
        *,
        detector: Any | None = None,
        config: AIConfig | None = None,
        person_only: bool = True,
    ) -> None:
        base = config or AIConfig()
        self.config = replace(base, history_length=max(base.history_length, 90), track_max_age=max(base.track_max_age, 30))
        if detector is None:
            weights = base.weights if base.weights not in ("", "yolov8n.pt") else resolve_person_weights()
            self.detector = YOLODetector(replace(self.config, weights=weights))
        else:
            self.detector = detector
        self.camera_id = camera_id
        self.person_only = person_only
        self._byte = ByteTrackTracker(self.config)
        self._last: TrackFrame | None = None
        self._frames = 0

    def reset(self) -> None:
        self._byte.reset()
        self._last = None
        self._frames = 0

    def update(self, packet: FramePacket) -> TrackFrame:
        detections = self.detector.detect(packet)
        if self.person_only:
            detections = [det for det in detections if is_person(det.class_name)]
        self._byte.update(detections, packet)
        people = [TrackedPerson.from_track(track, packet.camera_id) for track in self._byte.snapshot()]
        self._frames += 1
        result = TrackFrame(
            camera_id=packet.camera_id,
            frame_index=packet.frame_index,
            timestamp=packet.timestamp,
            tracks=people,
            detections=len(detections),
            image=packet.image,
        )
        self._last = result
        return result

    def unique_count(self) -> int:
        return self._byte.unique_count()

    def trajectory(self, track_id: int) -> tuple[tuple[float, float], ...]:
        if self._last is None:
            return ()
        for person in self._last.tracks:
            if person.track_id == track_id:
                return person.trajectory
        return ()

    def stats(self) -> CameraStats:
        last = self._last
        return CameraStats(
            camera_id=self.camera_id,
            unique_people=self.unique_count(),
            active=last.active_count if last else 0,
            occluded=last.occluded_count if last else 0,
            frames=self._frames,
        )


class MultiCameraTracker:
    """One YOLO detector, isolated ByteTrack state per camera_id."""

    def __init__(self, *, detector: Any | None = None, config: AIConfig | None = None) -> None:
        base = config or AIConfig()
        self.config = replace(base, history_length=max(base.history_length, 90), track_max_age=max(base.track_max_age, 30))
        if detector is None:
            det_cfg = replace(self.config, weights=resolve_person_weights())
            self.detector = YOLODetector(det_cfg)
        else:
            self.detector = detector
        self._cameras: dict[str, PersonTracker] = {}

    def _camera(self, camera_id: str) -> PersonTracker:
        tracker = self._cameras.get(camera_id)
        if tracker is None:
            tracker = PersonTracker(
                camera_id,
                detector=self.detector,
                config=self.config,
            )
            self._cameras[camera_id] = tracker
        return tracker

    def update(self, packet: FramePacket) -> TrackFrame:
        return self._camera(packet.camera_id).update(packet)

    def unique_count(self, camera_id: str | None = None) -> int:
        if camera_id is not None:
            return self._camera(camera_id).unique_count()
        return sum(tracker.unique_count() for tracker in self._cameras.values())

    def trajectory(self, camera_id: str, track_id: int) -> tuple[tuple[float, float], ...]:
        return self._camera(camera_id).trajectory(track_id)

    def stats(self) -> dict[str, CameraStats]:
        return {camera_id: tracker.stats() for camera_id, tracker in self._cameras.items()}

    def reset(self, camera_id: str | None = None) -> None:
        if camera_id is None:
            for tracker in self._cameras.values():
                tracker.reset()
            return
        if camera_id in self._cameras:
            self._cameras[camera_id].reset()


def annotate_frame(image: Any, tracks: Iterable[TrackedPerson], *, width: int = 0, height: int = 0) -> Any:
    """Draw track IDs, boxes, and trajectories. Accepts BGR numpy or PIL images."""
    import numpy as np
    from PIL import Image, ImageDraw

    array, bgr = _as_rgb_array(image)
    if array is None:
        return image
    h, w = array.shape[:2]
    if width > 0 and height > 0:
        w, h = width, height
    canvas = Image.fromarray(array)
    draw = ImageDraw.Draw(canvas)
    for person in tracks:
        color = TRACK_COLORS[(person.track_id - 1) % len(TRACK_COLORS)]
        x1, y1, x2, y2 = xywh_to_xyxy(person.bbox)
        box = [int(x1 * w), int(y1 * h), int(x2 * w), int(y2 * h)]
        width_px = 1 if person.occluded else 3
        draw.rectangle(box, outline=color, width=width_px)
        label = f"ID {person.track_id}" + (" lost" if person.occluded else "")
        draw.rectangle([box[0], max(0, box[1] - 14), box[0] + 8 * len(label), box[1]], fill=color)
        draw.text((box[0] + 2, max(0, box[1] - 13)), label, fill=(255, 255, 255))
        if len(person.trajectory) >= 2:
            points = [(int(x * w), int(y * h)) for x, y in person.trajectory]
            draw.line(points, fill=color, width=2)
    out = np.asarray(canvas)
    if bgr:
        return out[:, :, ::-1].copy()
    return out


def process_video(
    uri: str | Path,
    camera_id: str,
    tracker: MultiCameraTracker | PersonTracker,
    *,
    output: Path | None = None,
    max_frames: int = 0,
    preview_dir: Path | None = None,
    preview_every: int = 10,
) -> CameraStats:
    """Run tracking on a file/RTSP URI and optionally write an annotated video."""
    try:
        import cv2  # noqa: F401
    except ImportError as exc:
        raise RuntimeError("OpenCV is required to read video files. Use --demo for a synthetic clip.") from exc
    source = OpenCVFrameSource(str(uri), camera_id=camera_id)
    writer = None
    stats = CameraStats(camera_id=camera_id, unique_people=0, active=0, occluded=0)
    try:
        for packet in source:
            if max_frames and packet.frame_index > max_frames:
                break
            frame = tracker.update(packet)
            annotated = annotate_frame(packet.image, frame.tracks, width=packet.width, height=packet.height)
            if preview_dir is not None and packet.frame_index % max(1, preview_every) == 0:
                preview_dir.mkdir(parents=True, exist_ok=True)
                _save_preview(preview_dir / f"{camera_id}_{packet.frame_index:06d}.jpg", annotated)
            if output is not None and annotated is not None:
                writer = _ensure_writer(writer, output, packet)
                if writer is not None:
                    import cv2

                    bgr = annotated if getattr(annotated, "ndim", 0) == 3 and annotated.shape[2] == 3 else None
                    if bgr is not None:
                        writer.write(bgr if _looks_bgr(packet.image) else bgr[:, :, ::-1])
            stats = tracker.stats()[camera_id] if isinstance(tracker, MultiCameraTracker) else tracker.stats()
    finally:
        source.close()
        if writer is not None:
            writer.release()
    return stats


def generate_sample_scene(*, frames: int = 48, size: tuple[int, int] = (320, 240)) -> tuple[list[Any], list[list[ObjectDetection]]]:
    """In-memory two-person crossing clip plus the boxes used to draw it."""
    import numpy as np

    width, height = size
    images: list[Any] = []
    schedule: list[list[ObjectDetection]] = []
    for index in range(frames):
        t = index / max(1, frames - 1)
        ax = 0.12 + 0.76 * t
        bx = 0.88 - 0.76 * t
        a = _person_box(ax, 0.42)
        b = _person_box(bx, 0.48)
        overlap = abs(ax - bx) < 0.10
        detections = [] if overlap else [
            ObjectDetection("person", 0.92, a, class_id=0),
            ObjectDetection("person", 0.90, b, class_id=0),
        ]
        schedule.append(detections)
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        frame[:] = (30, 36, 48)
        _draw_blob(frame, a, (60, 120, 255))
        _draw_blob(frame, b, (80, 220, 120))
        images.append(frame)
    return images, schedule


def write_sample_crossing_video(path: Path, *, frames: int = 48, size: tuple[int, int] = (320, 240)) -> list[list[ObjectDetection]]:
    """Synthetic two-person clip used by tests and `--demo`. Not real CCTV."""
    images, schedule = generate_sample_scene(frames=frames, size=size)
    path.parent.mkdir(parents=True, exist_ok=True)
    width, height = size
    writer = _open_writer(path, width, height, fps=10)
    if writer is not None:
        for frame in images:
            writer.write(frame)
        writer.release()
    return schedule


class ScriptedDetector:
    """Replay per-frame boxes. Used with sample videos so tests do not download YOLO."""

    def __init__(self, schedule: list[list[ObjectDetection]]) -> None:
        self.schedule = schedule

    def detect(self, packet: FramePacket) -> list[ObjectDetection]:
        index = max(0, packet.frame_index - 1)
        if index >= len(self.schedule):
            return []
        return list(self.schedule[index])


def _person_box(cx: float, cy: float, w: float = 0.10, h: float = 0.28) -> tuple[float, float, float, float]:
    return (max(0.0, cx - w / 2), max(0.0, cy - h / 2), w, h)


def _draw_blob(frame: Any, bbox: tuple[float, float, float, float], color: tuple[int, int, int]) -> None:
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = xywh_to_xyxy(bbox)
    x1, y1, x2, y2 = int(x1 * w), int(y1 * h), int(x2 * w), int(y2 * h)
    frame[max(0, y1) : min(h, y2), max(0, x1) : min(w, x2)] = color


def _as_rgb_array(image: Any):
    import numpy as np

    if image is None:
        return None, False
    if hasattr(image, "shape"):
        array = np.asarray(image)
        if array.ndim == 3 and array.shape[2] == 3:
            if _looks_bgr(image):
                return array[:, :, ::-1].copy(), True
            return array.copy(), False
        return None, False
    size = getattr(image, "size", None)
    if size is not None:
        from PIL import Image

        return np.asarray(image.convert("RGB")), False
    return None, False


def _looks_bgr(image: Any) -> bool:
    return hasattr(image, "shape") and not hasattr(image, "mode")


def _save_preview(path: Path, array: Any) -> None:
    from PIL import Image
    import numpy as np

    rgb = np.asarray(array)
    if rgb.ndim == 3 and _looks_bgr(array):
        rgb = rgb[:, :, ::-1]
    Image.fromarray(rgb).save(path, format="JPEG", quality=85)


def _open_writer(path: Path, width: int, height: int, fps: int = 10):
    try:
        import cv2
    except ImportError:
        return None
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    if not writer.isOpened():
        return None
    return writer


def _write_frames_video(path: Path, frames: list[Any], fps: int = 10) -> None:
    if not frames:
        return
    height, width = frames[0].shape[:2]
    writer = _open_writer(path, width, height, fps=fps)
    if writer is None:
        return
    for frame in frames:
        writer.write(frame if _looks_bgr(frame) else frame[:, :, ::-1])
    writer.release()


def _ensure_writer(writer, output: Path, packet: FramePacket):
    if writer is not None:
        return writer
    width, height = packet.size()
    if width <= 0 or height <= 0:
        return None
    return _open_writer(output, width, height)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ByteTrack multi-person tracking (no Streamlit).")
    parser.add_argument("--video", type=Path, help="Video file or RTSP URL")
    parser.add_argument("--camera", default="CAM-01")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--demo", action="store_true", help="Generate a synthetic two-person clip and track it")
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--preview-dir", type=Path, default=None)
    parser.add_argument(
        "--stream",
        action="append",
        default=[],
        metavar="CAM=PATH",
        help="Additional camera stream (repeatable). Example: --stream CAM-02=clip.mp4",
    )
    args = parser.parse_args(argv)

    if args.demo:
        images, schedule = generate_sample_scene()
        tracker = MultiCameraTracker(detector=ScriptedDetector(schedule))
        preview_dir = args.preview_dir or Path("ai/models/person_detection/previews")
        preview_dir.mkdir(parents=True, exist_ok=True)
        annotated_frames = []
        for index, image in enumerate(images, start=1):
            if args.max_frames and index > args.max_frames:
                break
            packet = FramePacket(
                camera_id=args.camera,
                image=image,
                timestamp=index / 10.0,
                frame_index=index,
                width=320,
                height=240,
            )
            result = tracker.update(packet)
            annotated = annotate_frame(image, result.tracks, width=320, height=240)
            annotated_frames.append(annotated)
            if index % 8 == 1 or index == len(images):
                _save_preview(preview_dir / f"{args.camera}_{index:06d}.jpg", annotated)
        out = args.out
        if out is None:
            sample = Path(args.video) if args.video else Path("ai/models/person_detection/sample_crossing.mp4")
            write_sample_crossing_video(sample, frames=len(images))
            out = sample.with_name("sample_crossing_tracked.mp4")
        _write_frames_video(out, annotated_frames)
        stats = tracker.stats()[args.camera]
        print(f"annotated={out if out.exists() else preview_dir}")
        print(f"previews={preview_dir}")
        print(f"unique_people={stats.unique_people} active={stats.active}")
        return 0

    streams = [(args.camera, args.video)] if args.video else []
    for item in args.stream:
        if "=" not in item:
            raise SystemExit(f"Expected CAM=PATH, got {item!r}")
        camera_id, uri = item.split("=", 1)
        streams.append((camera_id.strip(), Path(uri)))
    if not streams:
        parser.error("Provide --video, --stream CAM=PATH, or --demo")

    tracker = MultiCameraTracker()
    for camera_id, uri in streams:
        out = args.out if len(streams) == 1 else (args.out.parent / f"{camera_id}_{args.out.name}" if args.out else None)
        stats = process_video(
            uri,
            camera_id,
            tracker,
            output=out,
            max_frames=args.max_frames,
            preview_dir=args.preview_dir,
        )
        print(f"{camera_id}: unique={stats.unique_people} active={stats.active} occluded={stats.occluded}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

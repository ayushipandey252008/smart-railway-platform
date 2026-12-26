from __future__ import annotations

from pathlib import Path

from ai.tracker import (
    MultiCameraTracker,
    PersonTracker,
    ScriptedDetector,
    annotate_frame,
    generate_sample_scene,
    process_video,
    write_sample_crossing_video,
)
from ai.types import FramePacket, ObjectDetection


def _packet(frame_index: int, detections_unused=None, **kwargs) -> FramePacket:
    base = dict(
        camera_id="CAM-01",
        timestamp=frame_index / 10.0,
        frame_index=frame_index,
        width=320,
        height=240,
    )
    base.update(kwargs)
    return FramePacket(**base)


def test_persistent_id_and_trajectory():
    schedule = [
        [ObjectDetection("person", 0.93, (0.20 + i * 0.02, 0.40, 0.10, 0.25), class_id=0)]
        for i in range(6)
    ]
    tracker = PersonTracker(detector=ScriptedDetector(schedule), camera_id="CAM-01")
    ids = []
    for index in range(1, 7):
        result = tracker.update(_packet(index))
        assert result.active_count == 1
        ids.append(result.tracks[0].track_id)
    assert len(set(ids)) == 1
    assert tracker.unique_count() == 1
    path = tracker.trajectory(ids[0])
    assert len(path) >= 5
    assert path[-1][0] > path[0][0]


def test_occlusion_reuses_the_same_id():
    schedule: list[list[ObjectDetection]] = []
    x = 0.20
    for i in range(20):
        box = (x, 0.40, 0.10, 0.25)
        schedule.append([] if 8 <= i < 12 else [ObjectDetection("person", 0.93, box, class_id=0)])
        x += 0.02
    tracker = PersonTracker(detector=ScriptedDetector(schedule), camera_id="CAM-01")
    seen = []
    occluded_seen = False
    for index in range(1, 21):
        result = tracker.update(_packet(index))
        if result.occluded_count:
            occluded_seen = True
        if result.active_count:
            seen.append(result.tracks[0].track_id)
    assert occluded_seen
    assert set(seen) == {1}
    assert tracker.unique_count() == 1


def test_unique_people_two_bodies():
    schedule = [
        [
            ObjectDetection("person", 0.91, (0.20, 0.40, 0.10, 0.25), class_id=0),
            ObjectDetection("person", 0.90, (0.70, 0.40, 0.10, 0.25), class_id=0),
        ]
        for _ in range(5)
    ]
    tracker = PersonTracker(detector=ScriptedDetector(schedule), camera_id="CAM-03")
    last = None
    for index in range(1, 6):
        last = tracker.update(_packet(index, camera_id="CAM-03"))
    assert last is not None
    assert last.active_count == 2
    assert tracker.unique_count() == 2


def test_multi_camera_streams_are_isolated():
    det_a = ScriptedDetector(
        [[ObjectDetection("person", 0.9, (0.2, 0.4, 0.1, 0.25), class_id=0)] for _ in range(4)]
    )
    # Shared detector would mix schedules; use two trackers with one MultiCameraTracker
    # by feeding different cameras through ScriptedDetector keyed only by frame index.
    tracker = MultiCameraTracker(detector=det_a)
    for index in range(1, 5):
        tracker.update(_packet(index, camera_id="CAM-01"))
        tracker.update(_packet(index, camera_id="CAM-02"))
    assert tracker.unique_count("CAM-01") == 1
    assert tracker.unique_count("CAM-02") == 1
    assert tracker.unique_count() == 2
    stats = tracker.stats()
    assert set(stats) == {"CAM-01", "CAM-02"}
    assert tracker.trajectory("CAM-01", 1)
    assert tracker.trajectory("CAM-02", 1)


def test_sample_video_visualization(tmp_path: Path):
    images, schedule = generate_sample_scene(frames=40, size=(320, 240))
    tracker = PersonTracker(detector=ScriptedDetector(schedule), camera_id="CAM-01")
    preview = tmp_path / "previews"
    preview.mkdir()
    unique_ids: set[int] = set()
    for index, image in enumerate(images, start=1):
        packet = _packet(index, image=image, width=320, height=240)
        result = tracker.update(packet)
        unique_ids.update(person.track_id for person in result.tracks if not person.occluded)
        annotated = annotate_frame(image, result.tracks, width=320, height=240)
        if index in {1, 12, 20, 39}:
            from PIL import Image

            rgb = annotated[:, :, ::-1] if getattr(annotated, "shape", (0, 0, 0))[2] == 3 else annotated
            Image.fromarray(rgb).save(preview / f"frame_{index:03d}.jpg", quality=85)
    assert tracker.unique_count() == 2
    assert unique_ids == {1, 2}
    saved = list(preview.glob("*.jpg"))
    assert len(saved) == 4
    assert all(path.stat().st_size > 0 for path in saved)

    video_path = tmp_path / "crossing.mp4"
    write_sample_crossing_video(video_path, frames=24, size=(160, 120))
    if video_path.is_file() and video_path.stat().st_size > 0:
        images_small, schedule_small = generate_sample_scene(frames=24, size=(160, 120))
        _ = images_small
        cam = MultiCameraTracker(detector=ScriptedDetector(schedule_small))
        out = tmp_path / "crossing_tracked.mp4"
        stats = process_video(video_path, "CAM-01", cam, output=out, preview_dir=preview, preview_every=8)
        assert stats.unique_people == 2
        assert out.is_file() or list(preview.glob("CAM-01_*.jpg"))

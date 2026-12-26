from __future__ import annotations

import numpy as np
from PIL import Image

from ai.overlay import Mp4Writer, PERSON_ALERT_COLOR, PERSON_COLOR, UNATTENDED_COLOR, annotate_image
from ai.sources.opencv import OpenCVFrameSource
from ai.types import Track
from ai.geometry import centroid


def _track(track_id: int, class_name: str, bbox, **kwargs) -> Track:
    x, y, w, h = bbox
    values = dict(
        track_id=track_id,
        class_name=class_name,
        confidence=0.9,
        bbox=bbox,
        centroid=centroid(bbox),
        hits=5,
        age=5,
    )
    values.update(kwargs)
    return Track(**values)


def _near(pixel, color, tol: int = 40) -> bool:
    return all(abs(int(pixel[i]) - color[i]) <= tol for i in range(3))


def test_person_is_centroid_dot_not_full_box():
    image = np.zeros((100, 200, 3), dtype=np.uint8)
    image[:] = (10, 10, 10)
    person = _track(1, "person", (0.10, 0.10, 0.40, 0.50))
    annotated = annotate_image(image, tracks=[person])
    cx, cy = int(0.30 * 200), int(0.35 * 100)
    assert _near(annotated[cy, cx][::-1], PERSON_COLOR)
    corner = annotated[12, 22][::-1]
    assert not _near(corner, PERSON_COLOR, tol=25)


def test_bag_box_and_unattended_caption():
    image = np.zeros((120, 240, 3), dtype=np.uint8)
    image[:] = (8, 8, 8)
    bag = _track(7, "suitcase", (0.62, 0.40, 0.18, 0.22))
    plain = annotate_image(image, tracks=[bag], unattended_ids=set())
    flagged = annotate_image(image, tracks=[bag], unattended_ids={7})
    x, y = int(0.60 * 240), int(0.40 * 120)
    assert _near(flagged[y, min(x + 1, 239)][::-1], UNATTENDED_COLOR)
    caption = flagged[max(0, y - 8), min(x + 10, 239)][::-1]
    assert _near(caption, UNATTENDED_COLOR)
    plain_caption = plain[max(0, y - 8), min(x + 10, 239)][::-1]
    assert not _near(plain_caption, UNATTENDED_COLOR, tol=25)


def test_person_on_track_detection_is_a_dot():
    image = Image.new("RGB", (200, 100), (12, 12, 12))
    detections = [
        {"label": "Person on Track", "confidence": 90.0, "bbox": [0.20, 0.20, 0.30, 0.50], "track_id": 2}
    ]
    annotated = np.asarray(annotate_image(image, detections=detections))
    cx, cy = int(0.35 * 200), int(0.45 * 100)
    assert _near(annotated[cy, cx], PERSON_ALERT_COLOR)
    assert not _near(annotated[22, 42], PERSON_ALERT_COLOR, tol=25)


def test_consecutive_stride_uses_display_fps_not_spread_samples():
    source = OpenCVFrameSource(
        "unused.mp4",
        "CAM-01",
        max_frames=10,
        target_fps=10.0,
        consecutive=True,
    )

    class Capture:
        def get(self, idx):
            if idx == 5:
                return 30.0
            if idx == 7:
                return 90.0
            return 0

    source._configure_stride(Capture())
    assert source._stride == 3
    assert abs(source.output_fps - 10.0) < 0.01

    spread = OpenCVFrameSource("unused.mp4", "CAM-01", max_frames=10, consecutive=False)

    class CaptureCount:
        def get(self, idx):
            if idx == 5:
                return 30.0
            if idx == 7:
                return 90.0
            return 0

    spread._configure_stride(CaptureCount())
    assert spread._stride == 9


def test_mp4_writer_close_path_finalizes_file(tmp_path):
    frame = np.zeros((48, 64, 3), dtype=np.uint8)
    frame[:] = (20, 80, 20)
    dest = tmp_path / "clip_annotated.mp4"
    writer = Mp4Writer(dest, 64, 48, 10.0)
    if not writer.opened:
        return
    writer.write_bgr(frame)
    writer.write_bgr(frame)
    path = writer.close_path()
    assert path is not None
    assert path.is_file()
    assert path.stat().st_size > 0

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

from ai.tracker import generate_sample_scene, write_sample_crossing_video
from backend.services.camera_stream import (
    CameraSource,
    CameraStreamService,
    FrameCapture,
    FrameSequenceCapture,
    StreamSettings,
    load_camera_sources,
    redact_text,
    redact_uri,
)


SECRET_URI = "rtsp://admin:hunter2@10.8.0.12:554/cam?token=abc123"


def _sample_frames(count: int = 24):
    images, _schedule = generate_sample_scene(frames=count, size=(160, 120))
    return images


def _service(**kwargs) -> CameraStreamService:
    settings = kwargs.pop("settings", StreamSettings(file_fps=0, reconnect_delay_seconds=0.05, max_read_failures=2))
    return CameraStreamService(settings=settings, **kwargs)


class FlakyCapture(FrameCapture):
    def __init__(self, frames, fail_opens: int = 1):
        self._inner = FrameSequenceCapture(frames, loop=True)
        self.fail_opens = fail_opens
        self.opens = 0
        self.released = False
        self.eof = False

    def open(self) -> bool:
        self.opens += 1
        self.released = False
        if self.opens <= self.fail_opens:
            return False
        return self._inner.open()

    def read(self):
        return self._inner.read()

    def is_open(self) -> bool:
        return self._inner.is_open()

    def release(self) -> None:
        self._inner.release()
        self.released = True
        self.eof = self._inner.eof


def test_redact_uri_strips_userinfo_and_tokens():
    safe = redact_uri(SECRET_URI)
    assert "hunter2" not in safe
    assert "admin" not in safe
    assert "abc123" not in safe
    assert "10.8.0.12" in safe
    assert "***:***@" in safe
    assert "token=***" in safe
    assert "hunter2" not in redact_text(f"failed to open {SECRET_URI}")


def test_env_config_does_not_leak_credentials():
    env = {
        "RAILWAY_CAMERA_STREAMS": f"CAM-09={SECRET_URI};CAM-01=file:samples/demo.mp4",
        "RAILWAY_CAMERA_LOOP_FILES": "1",
    }
    sources = load_camera_sources(env)
    by_id = {item.camera_id: item for item in sources}
    assert by_id["CAM-09"].kind == "rtsp"
    assert "hunter2" not in by_id["CAM-09"].safe_uri()
    dumped = json.dumps(by_id["CAM-09"].safe_uri())
    assert "hunter2" not in dumped
    assert by_id["CAM-01"].kind == "file"


def test_json_config_and_upload_dir(tmp_path: Path):
    config = tmp_path / "cameras.json"
    config.write_text(
        json.dumps(
            {
                "cameras": [
                    {
                        "id": "CAM-03",
                        "uri": SECRET_URI,
                        "station": "Howrah Jn",
                        "platform": "Platform 2",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    (uploads / "CAM-04.mp4").write_bytes(b"not a real video")
    sources = load_camera_sources(
        {
            "RAILWAY_CAMERA_CONFIG": str(config),
            "RAILWAY_CAMERA_VIDEO_DIR": str(uploads),
        }
    )
    by_id = {item.camera_id: item for item in sources}
    assert by_id["CAM-03"].station == "Howrah Jn"
    assert "hunter2" not in by_id["CAM-03"].safe_uri()
    assert by_id["CAM-04"].kind == "file"
    assert by_id["CAM-04"].uri.endswith("CAM-04.mp4")


def test_sample_video_worker_goes_online_and_releases():
    frames = _sample_frames(20)
    capture_holder: dict[str, FrameSequenceCapture] = {}

    def factory(source, settings):
        capture = FrameSequenceCapture(source.frames or frames, loop=True)
        capture_holder[source.camera_id] = capture
        return capture

    with _service(capture_factory=factory) as service:
        service.attach_frames("CAM-01", frames, loop=True, station="New Delhi", platform="Platform 1")
        service.start("CAM-01")
        assert service.wait_for_status("CAM-01", "Online", timeout=2.0, min_frames=5)
        packet = service.latest("CAM-01")
        assert packet is not None
        assert packet.camera_id == "CAM-01"
        assert packet.width == 160 and packet.height == 120
        health = service.health("CAM-01").public_dict()
        assert health["status"] == "Online"
        assert health["source_type"] == "memory"
        assert "hunter2" not in json.dumps(health)
        service.stop("CAM-01")
        assert service.health("CAM-01").status == "Offline"
        assert capture_holder["CAM-01"].released is True


def test_independent_workers_do_not_share_state():
    frames_a = _sample_frames(16)
    frames_b = _sample_frames(16)
    with _service() as service:
        service.attach_frames("CAM-01", frames_a, loop=True)
        service.attach_frames("CAM-02", frames_b, loop=True)
        service.start_all()
        assert service.wait_for_status("CAM-01", "Online", min_frames=2)
        assert service.wait_for_status("CAM-02", "Online", min_frames=2)
        service.stop("CAM-01")
        assert service.health("CAM-01").status == "Offline"
        assert service.wait_for_status("CAM-02", "Online", timeout=1.0, min_frames=service.health("CAM-02").frames)
        assert service.latest("CAM-02") is not None
        assert service.latest("CAM-02").camera_id == "CAM-02"


def test_end_of_uploaded_video_marks_offline_without_reconnect_loop():
    frames = _sample_frames(6)
    with _service() as service:
        service.attach_frames("CAM-01", frames, loop=False)
        service.start("CAM-01")
        assert service.wait_for_status("CAM-01", "Offline", timeout=2.0, min_frames=6)
        health = service.health("CAM-01")
        assert health.frames == 6
        assert health.status == "Offline"


def test_reconnect_after_open_failure():
    frames = _sample_frames(8)
    capture = FlakyCapture(frames, fail_opens=1)

    def factory(source, settings):
        _ = source, settings
        return capture

    with _service(capture_factory=factory) as service:
        service.attach_frames("CAM-07", frames, loop=True)
        service.start("CAM-07")
        assert service.wait_for_status("CAM-07", "Online", timeout=3.0, min_frames=1)
        assert service.health("CAM-07").reconnects >= 1
        assert capture.opens >= 2


def test_public_status_and_logs_never_include_rtsp_password(caplog):
    caplog.set_level(logging.INFO, logger="backend.services.camera_stream")
    with _service() as service:
        service.add(CameraSource(camera_id="CAM-09", uri=SECRET_URI, kind="rtsp"))
        payload = json.dumps(service.public_status())
        log_text = caplog.text
        for secret in ("hunter2", "admin:hunter2", "token=abc123"):
            assert secret not in payload
            assert secret not in log_text
        assert service.public_status()[0]["uri"].startswith("rtsp://")
        assert "***" in service.public_status()[0]["uri"]


def test_sample_file_source_when_opencv_can_write(tmp_path: Path):
    video_path = tmp_path / "sample_crossing.mp4"
    write_sample_crossing_video(video_path, frames=20, size=(160, 120))
    if not video_path.is_file() or video_path.stat().st_size == 0:
        pytest.skip("OpenCV video writer is not available in this environment")
    try:
        import cv2
    except ImportError:
        pytest.skip("OpenCV is not installed")
    probe = cv2.VideoCapture(str(video_path))
    ok, frame = probe.read()
    probe.release()
    if not ok or frame is None:
        pytest.skip("OpenCV cannot read the sample video in this environment")

    with _service() as service:
        service.attach_video("CAM-01", video_path, loop=True, start=True)
        assert service.wait_for_status("CAM-01", "Online", timeout=4.0, min_frames=1)
        packet = service.latest("CAM-01")
        assert packet is not None
        assert packet.camera_id == "CAM-01"
        assert packet.width > 0 and packet.height > 0
        health = service.health("CAM-01").public_dict()
        assert health["source_type"] == "file"
        assert "rtsp://" not in json.dumps(health)
        service.stop("CAM-01")
        assert service.health("CAM-01").status == "Offline"

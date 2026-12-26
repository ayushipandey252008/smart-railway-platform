from __future__ import annotations

import io
import threading
from pathlib import Path

import pytest

from ai.types import AlertCandidate, Event, FramePacket
from backend.services.inference_service import InferenceError, VideoOutcome
from backend.services.uploads import (
    UploadError,
    VideoMeta,
    resolve_media,
    sniff_extension,
    store_upload,
    validate_meta,
)
from tests.conftest import auth_header
from tests.test_detections import _seed_camera

FTPY_HEADER = b"\x00\x00\x00\x18ftypmp41" + b"\x00" * 32


def _fake_meta(_path) -> VideoMeta:
    return VideoMeta(width=160, height=120, fps=10, frame_count=12, duration_seconds=1.2)


def _video_outcome(camera_id: str, submit_thread: int) -> VideoOutcome:
    packet = FramePacket(camera_id=camera_id, frame_index=3, width=160, height=120, timestamp=1.0)
    return VideoOutcome(
        job_id="uploadjob",
        worker_thread=submit_thread + 7,
        submit_thread=submit_thread,
        packet=packet,
        events=[
            Event(
                type="Person on Track",
                severity="High",
                confidence=94.2,
                camera_id=camera_id,
                description="Person on the track",
                bbox=(0.18, 0.70, 0.10, 0.22),
                extras={"frame_index": 3},
            )
        ],
        alerts=[
            AlertCandidate(
                type="Person on Track",
                severity="High",
                time="10:00 AM",
                station="New Delhi",
                platform="Platform 1",
                camera=camera_id,
                confidence=94.2,
                description="Person on the track",
            )
        ],
        crowd=None,
        ui_detections=[{"label": "Person on Track", "confidence": 94.2, "bbox": [0.18, 0.70, 0.10, 0.22]}],
        preview_jpeg=None,
        frames_processed=12,
        duration_seconds=1.2,
        source="yolo",
        elapsed_seconds=0.2,
        unique_people=3,
        peak_people=2,
    )


def test_sniff_ignores_user_filename():
    assert sniff_extension(FTPY_HEADER) == ".mp4"
    assert sniff_extension(b"RIFF\x00\x00\x00\x00AVI ") == ".avi"
    assert sniff_extension(b"hello world not a video") is None


def test_store_upload_rejects_empty_and_unknown_type(tmp_path, monkeypatch):
    monkeypatch.setenv("RAILWAY_UPLOAD_DIR", str(tmp_path))
    with pytest.raises(UploadError) as empty:
        store_upload(io.BytesIO(b""), filename_hint="../../etc/passwd.mp4")
    assert empty.value.status_code == 400
    with pytest.raises(UploadError) as bad_type:
        store_upload(io.BytesIO(b"not a video at all"), filename_hint="clip.mp4")
    assert bad_type.value.status_code == 415
    assert list(tmp_path.glob("*")) == []


def test_store_upload_uses_uuid_and_enforces_size(tmp_path, monkeypatch):
    monkeypatch.setenv("RAILWAY_UPLOAD_DIR", str(tmp_path))
    monkeypatch.setenv("RAILWAY_UPLOAD_MAX_BYTES", "80")
    with pytest.raises(UploadError) as too_big:
        store_upload(io.BytesIO(FTPY_HEADER + b"\x00" * 200), filename_hint="../../secret.mp4")
    assert too_big.value.status_code == 413
    monkeypatch.setenv("RAILWAY_UPLOAD_MAX_BYTES", "10000")
    stored = store_upload(io.BytesIO(FTPY_HEADER + b"\x00" * 20), filename_hint="../../etc/passwd.mp4")
    assert stored.stored_name.endswith(".mp4")
    assert "passwd" not in stored.stored_name
    assert ".." not in stored.stored_name
    assert stored.path.parent == tmp_path
    assert stored.path.name == stored.stored_name


def test_validate_meta_rejects_long_videos():
    with pytest.raises(UploadError) as caught:
        validate_meta(
            VideoMeta(width=64, height=48, fps=10, frame_count=400, duration_seconds=40),
            max_seconds=5,
        )
    assert caught.value.status_code == 400
    assert "too long" in caught.value.detail.lower()
    validate_meta(VideoMeta(width=64, height=48, fps=10, frame_count=20, duration_seconds=2), max_seconds=5)


def test_upload_requires_auth(client):
    _seed_camera(client)
    response = client.post(
        "/api/detections/upload",
        data={"camera_id": "CAM-01"},
        files={"file": ("clip.mp4", FTPY_HEADER, "video/mp4")},
    )
    assert response.status_code == 401


def test_upload_unknown_camera(client, tmp_path, monkeypatch):
    monkeypatch.setenv("RAILWAY_UPLOAD_DIR", str(tmp_path))
    headers = auth_header(client)
    response = client.post(
        "/api/detections/upload",
        data={"camera_id": "CAM-99"},
        files={"file": ("clip.mp4", FTPY_HEADER, "video/mp4")},
        headers=headers,
    )
    assert response.status_code == 404
    assert response.json()["detail"] == "Camera not found"


def test_upload_rejects_unsupported_type(client, tmp_path, monkeypatch):
    _seed_camera(client)
    monkeypatch.setenv("RAILWAY_UPLOAD_DIR", str(tmp_path))
    headers = auth_header(client)
    response = client.post(
        "/api/detections/upload",
        data={"camera_id": "CAM-01"},
        files={"file": ("notes.txt", b"just text pretending to be video", "text/plain")},
        headers=headers,
    )
    assert response.status_code == 415
    assert "passwd" not in response.text


def test_upload_processes_and_persists(client, tmp_path, monkeypatch):
    _seed_camera(client)
    monkeypatch.setenv("RAILWAY_UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setattr("backend.api.detections.probe_video", _fake_meta)
    monkeypatch.setattr("backend.api.detections.validate_meta", lambda meta: None)

    def fake_process(path, **kwargs):
        outcome = _video_outcome(kwargs["camera_id"], threading.get_ident())
        annotated = Path(path).with_name(f"{Path(path).stem}_annotated.mp4")
        annotated.write_bytes(FTPY_HEADER + b"\x00" * 40)
        outcome.annotated_name = annotated.name
        return outcome

    monkeypatch.setattr(client.app.state.inference, "process_video_path", fake_process)
    headers = auth_header(client)
    response = client.post(
        "/api/detections/upload",
        data={"camera_id": "CAM-01", "timeout_seconds": "30"},
        files={"file": ("../../etc/passwd.mp4", FTPY_HEADER + b"\x00" * 40, "video/mp4")},
        headers=headers,
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["status"] == "completed"
    assert body["camera_id"] == "CAM-01"
    assert body["source"] == "yolo"
    assert body["frames_processed"] >= 1
    assert body["people_count"] == 3
    assert body["unique_people"] == 3
    assert body["worker_thread"] != body["submit_thread"]
    assert "passwd" not in body["stored_name"]
    assert ".." not in body["stored_name"]
    assert body["detections"]
    assert body["detections"][0]["event_type"] == "Person on Track"
    assert body["detections"][0]["verified"] is True
    assert body["detections"][0]["extras"]["unique_people"] == 3
    assert body["detections"][0]["extras"]["detector"] == "yolo"
    stem = Path(body["stored_name"]).stem
    assert body["preview_mp4_url"] == f"/api/detections/media/{stem}_annotated.mp4"
    media = client.get(body["preview_mp4_url"])
    assert media.status_code == 200, media.text
    assert media.headers["content-type"].startswith("video/mp4")
    assert media.content.startswith(b"\x00\x00\x00\x18ftyp")
    listed = client.get("/api/detections?camera=CAM-01", headers=headers)
    assert listed.status_code == 200
    stored_ids = {row["id"] for row in listed.json()}
    assert body["detections"][0]["id"] in stored_ids
    alerts = client.get("/api/alerts")
    assert any(row["id"] == body["alerts"][0]["id"] for row in alerts.json())


def test_upload_processing_failure(client, tmp_path, monkeypatch):
    _seed_camera(client)
    monkeypatch.setenv("RAILWAY_UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setattr("backend.api.detections.probe_video", _fake_meta)
    monkeypatch.setattr("backend.api.detections.validate_meta", lambda meta: None)
    headers = auth_header(client)

    def boom(*_args, **_kwargs):
        raise InferenceError("decoder exploded")

    monkeypatch.setattr(client.app.state.inference, "process_video_path", boom)
    response = client.post(
        "/api/detections/upload",
        data={"camera_id": "CAM-01"},
        files={"file": ("clip.mp4", FTPY_HEADER + b"\x00" * 40, "video/mp4")},
        headers=headers,
    )
    assert response.status_code == 500
    assert response.json()["detail"] == "Inference failed"
    from backend.database import get_db

    with get_db() as conn:
        detections = conn.execute("SELECT COUNT(*) AS n FROM detections").fetchone()["n"]
        alerts = conn.execute("SELECT COUNT(*) AS n FROM alerts").fetchone()["n"]
    assert detections == 0
    assert alerts == 0


def test_upload_unreadable_video(client, tmp_path, monkeypatch):
    _seed_camera(client)
    monkeypatch.setenv("RAILWAY_UPLOAD_DIR", str(tmp_path / "uploads"))
    headers = auth_header(client)

    def unreadable(_path):
        raise UploadError("Unreadable video", 400)

    monkeypatch.setattr("backend.api.detections.probe_video", unreadable)
    response = client.post(
        "/api/detections/upload",
        data={"camera_id": "CAM-01"},
        files={"file": ("clip.mp4", FTPY_HEADER + b"\x00" * 40, "video/mp4")},
        headers=headers,
    )
    assert response.status_code == 400
    assert response.json()["detail"] == "Unreadable video"


def test_mock_video_job_counts_people_unattended_and_zones(client, tmp_path, monkeypatch):
    from ai.tracker import generate_sample_scene
    from ai.types import FramePacket

    images, _schedule = generate_sample_scene(frames=90, size=(160, 120))

    class FakeSource:
        def __init__(self, *_args, **_kwargs):
            self._images = images

        def __iter__(self):
            for index, image in enumerate(self._images, start=1):
                height, width = image.shape[:2]
                yield FramePacket(
                    camera_id="CAM-CLIP",
                    image=image,
                    timestamp=index / 10.0,
                    frame_index=index,
                    width=int(width),
                    height=int(height),
                    station="New Delhi",
                    platform="Platform 1",
                )

        def close(self):
            return None

    monkeypatch.setattr("ai.sources.opencv.OpenCVFrameSource", FakeSource)
    outcome = client.app.state.inference.process_video_path(
        tmp_path / "station.mp4",
        camera_id="CAM-CLIP",
        station="New Delhi",
        platform="Platform 1",
        max_frames=90,
        timeout=30,
    )
    assert outcome.source == "mock"
    assert outcome.frames_processed >= 8
    assert outcome.unique_people >= 1
    assert outcome.people_count >= 1
    types = {event.type for event in outcome.events}
    assert "Person on Track" in types
    assert "Unattended Bag" in types
    assert any(item["label"] == "Unattended Bag" for item in outcome.ui_detections)
    assert outcome.crowd is not None
    assert outcome.crowd.risk in {"LOW", "MEDIUM", "HIGH", "CRITICAL"}
    assert outcome.preview_jpeg
    assert outcome.preview_jpeg[:2] == b"\xff\xd8"
    if outcome.preview_mp4:
        assert b"ftyp" in outcome.preview_mp4[:32] or outcome.preview_mp4[:4] == b"\x00\x00\x00\x18"
    if outcome.annotated_name:
        written = tmp_path / outcome.annotated_name
        assert written.is_file()
        assert written.stat().st_size > 0


def test_resolve_media_rejects_bad_names(tmp_path, monkeypatch):
    monkeypatch.setenv("RAILWAY_UPLOAD_DIR", str(tmp_path))
    with pytest.raises(UploadError):
        resolve_media("../etc/passwd")
    with pytest.raises(UploadError):
        resolve_media("not-a-uuid.mp4")
    missing = "a" * 32 + "_annotated.mp4"
    with pytest.raises(UploadError):
        resolve_media(missing)
    (tmp_path / missing).write_bytes(FTPY_HEADER + b"\x00" * 20)
    path = resolve_media(missing)
    assert path.name == missing
    assert path.parent == tmp_path


def test_media_route_streams_annotated_mp4(client, tmp_path, monkeypatch):
    monkeypatch.setenv("RAILWAY_UPLOAD_DIR", str(tmp_path))
    name = "b" * 32 + "_annotated.mp4"
    payload = FTPY_HEADER + b"\x00" * 80
    (tmp_path / name).write_bytes(payload)
    response = client.get(f"/api/detections/media/{name}")
    assert response.status_code == 200
    assert response.content == payload
    assert response.headers["content-type"].startswith("video/mp4")
    assert client.get("/api/detections/media/not-a-uuid.mp4").status_code == 404

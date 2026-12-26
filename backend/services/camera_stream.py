"""CCTV / file video ingestion with one worker thread per camera.

Sources:
- RTSP / RTSPS URLs from environment or a config file (not the database)
- Uploaded or sample video files for development
- In-memory frame sequences for tests

Workers reconnect on drop, honour open/read timeouts, track Online/Offline,
and release capture handles on stop. RTSP userinfo and token query params are
stripped from logs, health snapshots, and any public dict.

Physical cameras are not required. Load sample frames or a file URI instead:

    RAILWAY_CAMERA_STREAMS=CAM-01=file:ai/models/person_detection/sample_crossing.mp4
    RAILWAY_CAMERA_CONFIG=/path/to/cameras.json   # see backend/cameras.example.json
    RAILWAY_CAMERA_VIDEO_DIR=/path/to/uploads     # CAM-01.mp4, CAM-02.avi, ...

This module does not run YOLO, POST alerts, or start on FastAPI import.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal
from urllib.parse import parse_qsl, urlparse, urlunparse

from ai.types import FramePacket

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".webm"}
SECRET_QUERY_KEYS = {"password", "passwd", "pwd", "token", "secret", "api_key", "apikey", "api-key"}
USERINFO_RE = re.compile(r"(?i)\b(rtsp[s]?://|https?://|rtmp://)([^/@\s]+)@")
QUERY_SECRET_RE = re.compile(
    r"(?i)(\b(?:password|passwd|pwd|token|secret|api[_-]?key)=)([^&\s]+)"
)

SourceKind = Literal["rtsp", "file", "memory"]
CameraStatus = Literal["Online", "Offline"]
CaptureFactory = Callable[["CameraSource", "StreamSettings"], "FrameCapture"]


class RedactCredentialsFilter(logging.Filter):
    """Last-resort scrub so a leaked URI cannot reach the log handler."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = redact_text(record.msg)
        if record.args:
            if isinstance(record.args, dict):
                record.args = {key: _redact_value(value) for key, value in record.args.items()}
            else:
                record.args = tuple(_redact_value(item) for item in record.args)
        return True


logger.addFilter(RedactCredentialsFilter())


def redact_uri(uri: str | None) -> str:
    """Return a log-safe URI with userinfo and secret query values removed."""
    if not uri:
        return ""
    text = str(uri).strip()
    try:
        parsed = urlparse(text)
    except Exception:
        return redact_text(text)
    scheme = (parsed.scheme or "").lower()
    if scheme in {"rtsp", "rtsps", "http", "https", "rtmp", "rtmps"}:
        host = parsed.hostname or ""
        netloc = f"{host}:{parsed.port}" if parsed.port else host
        if parsed.username is not None or parsed.password is not None:
            netloc = f"***:***@{netloc}" if netloc else "***:***"
        query_pairs = []
        for key, value in parse_qsl(parsed.query, keep_blank_values=True):
            if key.lower() in SECRET_QUERY_KEYS:
                query_pairs.append((key, "***"))
            else:
                query_pairs.append((key, value))
        query = "&".join(f"{key}={value}" for key, value in query_pairs)
        return urlunparse((parsed.scheme, netloc, parsed.path, parsed.params, query, ""))
    return text


def redact_text(value: str) -> str:
    scrubbed = USERINFO_RE.sub(r"\1***:***@", str(value))
    return QUERY_SECRET_RE.sub(r"\1***", scrubbed)


def _redact_value(value: Any) -> Any:
    return redact_text(value) if isinstance(value, str) else value


@dataclass
class StreamSettings:
    open_timeout_seconds: float = 8.0
    read_timeout_seconds: float = 5.0
    reconnect_delay_seconds: float = 1.0
    reconnect_max_delay_seconds: float = 15.0
    stale_seconds: float = 8.0
    file_fps: float = 0.0
    loop_files: bool = True
    max_read_failures: int = 3

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> StreamSettings:
        source = env if env is not None else os.environ
        return cls(
            open_timeout_seconds=_env_float(source, "RAILWAY_CAMERA_OPEN_TIMEOUT_SECONDS", 8.0),
            read_timeout_seconds=_env_float(source, "RAILWAY_CAMERA_READ_TIMEOUT_SECONDS", 5.0),
            reconnect_delay_seconds=_env_float(source, "RAILWAY_CAMERA_RECONNECT_DELAY_SECONDS", 1.0),
            reconnect_max_delay_seconds=_env_float(source, "RAILWAY_CAMERA_RECONNECT_MAX_DELAY_SECONDS", 15.0),
            stale_seconds=_env_float(source, "RAILWAY_CAMERA_STALE_SECONDS", 8.0),
            file_fps=_env_float(source, "RAILWAY_CAMERA_FILE_FPS", 0.0),
            loop_files=_env_bool(source, "RAILWAY_CAMERA_LOOP_FILES", True),
            max_read_failures=int(_env_float(source, "RAILWAY_CAMERA_MAX_READ_FAILURES", 3.0)),
        )


@dataclass
class CameraSource:
    camera_id: str
    uri: str = ""
    kind: SourceKind = "file"
    station: str = ""
    platform: str = ""
    loop: bool = False
    frames: list[Any] | None = None

    def safe_uri(self) -> str:
        if self.kind == "memory":
            return "memory://frames"
        return redact_uri(self.uri)


@dataclass
class StreamHealth:
    camera_id: str
    source_type: SourceKind
    status: CameraStatus = "Offline"
    frames: int = 0
    reconnects: int = 0
    last_frame_at: float | None = None
    last_error: str | None = None
    safe_uri: str = ""
    station: str = ""
    platform: str = ""

    def public_dict(self) -> dict[str, Any]:
        return {
            "camera_id": self.camera_id,
            "source_type": self.source_type,
            "status": self.status,
            "frames": self.frames,
            "reconnects": self.reconnects,
            "last_frame_at": self.last_frame_at,
            "last_error": redact_text(self.last_error) if self.last_error else None,
            "uri": self.safe_uri,
            "station": self.station,
            "platform": self.platform,
        }


class FrameCapture:
    """Blocking frame reader. Implementations must be safe to release twice."""

    eof: bool = False

    def open(self) -> bool:
        raise NotImplementedError

    def read(self) -> Any | None:
        raise NotImplementedError

    def is_open(self) -> bool:
        raise NotImplementedError

    def release(self) -> None:
        raise NotImplementedError


class FrameSequenceCapture(FrameCapture):
    """In-memory sample video. Used by tests so development needs no CCTV or OpenCV."""

    def __init__(self, frames: list[Any], *, loop: bool = False) -> None:
        self._frames = list(frames)
        self._loop = loop
        self._index = 0
        self._open = False
        self.eof = False
        self.released = False

    def open(self) -> bool:
        if not self._frames:
            self.eof = True
            return False
        self._open = True
        self._index = 0
        self.eof = False
        self.released = False
        return True

    def read(self) -> Any | None:
        if not self._open:
            return None
        if self._index >= len(self._frames):
            if self._loop and self._frames:
                self._index = 0
            else:
                self.eof = True
                return None
        frame = self._frames[self._index]
        self._index += 1
        return frame

    def is_open(self) -> bool:
        return self._open

    def release(self) -> None:
        self._open = False
        self.released = True


class OpenCVCapture(FrameCapture):
    """File or RTSP capture. OpenCV is imported only when a worker actually opens."""

    def __init__(self, uri: str, settings: StreamSettings, *, loop: bool = False) -> None:
        self._uri = uri
        self._settings = settings
        self._loop = loop
        self._capture: Any = None
        self.eof = False
        self.released = False

    def open(self) -> bool:
        self.release()
        try:
            import cv2
        except ImportError:
            logger.warning("OpenCV is not installed; cannot open %s", redact_uri(self._uri))
            return False
        capture = cv2.VideoCapture()
        open_ms = max(1, int(self._settings.open_timeout_seconds * 1000))
        read_ms = max(1, int(self._settings.read_timeout_seconds * 1000))
        try:
            capture.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, open_ms)
            capture.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, read_ms)
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
        try:
            ok = capture.open(self._uri)
        except Exception:
            logger.exception("failed to open %s", redact_uri(self._uri))
            capture.release()
            return False
        if not ok or not capture.isOpened():
            capture.release()
            return False
        self._capture = capture
        self.eof = False
        self.released = False
        return True

    def read(self) -> Any | None:
        capture = self._capture
        if capture is None:
            return None
        ok, frame = capture.read()
        if ok and frame is not None:
            return frame
        if self._loop:
            try:
                import cv2

                capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = capture.read()
                if ok and frame is not None:
                    return frame
            except Exception:
                logger.debug("rewind failed for %s", redact_uri(self._uri))
        self.eof = True
        return None

    def is_open(self) -> bool:
        capture = self._capture
        return bool(capture is not None and capture.isOpened())

    def release(self) -> None:
        capture = self._capture
        self._capture = None
        if capture is None:
            self.released = True
            return
        try:
            capture.release()
        except Exception:
            logger.debug("capture.release failed for %s", redact_uri(self._uri))
        self.released = True
        self.eof = True


class CameraStreamWorker:
    """One thread, one capture, one camera_id. Other cameras never share this state."""

    def __init__(
        self,
        source: CameraSource,
        settings: StreamSettings,
        capture_factory: CaptureFactory,
        on_status: Callable[["StreamHealth", str | None], None] | None = None,
    ) -> None:
        self.source = source
        self.settings = settings
        self._factory = capture_factory
        self._on_status = on_status
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._latest: FramePacket | None = None
        self._capture: FrameCapture | None = None
        self.health = StreamHealth(
            camera_id=source.camera_id,
            source_type=source.kind,
            safe_uri=source.safe_uri(),
            station=source.station,
            platform=source.platform,
        )

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run,
            name=f"camera-stream-{self.source.camera_id}",
            daemon=True,
        )
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)
        self._release_capture()
        self._set_status("Offline")
        self._thread = None

    def latest(self) -> FramePacket | None:
        with self._lock:
            return self._latest

    def _run(self) -> None:
        backoff = self.settings.reconnect_delay_seconds
        failures = 0
        try:
            while not self._stop.is_set():
                if self._capture is None or not self._capture.is_open():
                    if not self._open_capture():
                        self._set_status("Offline", "open failed or timed out")
                        if self._stop.wait(backoff):
                            break
                        backoff = min(
                            self.settings.reconnect_max_delay_seconds,
                            max(self.settings.reconnect_delay_seconds, backoff * 2),
                        )
                        with self._lock:
                            self.health.reconnects += 1
                        continue
                    backoff = self.settings.reconnect_delay_seconds
                    failures = 0

                frame = self._read_frame()
                if self._stop.is_set():
                    break
                if frame is None:
                    failures += 1
                    ended = bool(self._capture and self._capture.eof and self.source.kind != "rtsp")
                    stale = failures >= self.settings.max_read_failures
                    if ended and not self.source.loop:
                        self._set_status("Offline", "end of file")
                        self._release_capture()
                        break
                    if ended or stale:
                        self._set_status("Offline", "stream timeout or disconnect")
                        self._release_capture()
                        with self._lock:
                            self.health.reconnects += 1
                        if self._stop.wait(backoff):
                            break
                        backoff = min(
                            self.settings.reconnect_max_delay_seconds,
                            max(self.settings.reconnect_delay_seconds, backoff * 2),
                        )
                    continue

                failures = 0
                backoff = self.settings.reconnect_delay_seconds
                packet = self._packet(frame)
                with self._lock:
                    previous = self.health.status
                    self._latest = packet
                    self.health.frames += 1
                    self.health.last_frame_at = time.time()
                    self.health.last_error = None
                    self.health.status = "Online"
                if previous != "Online":
                    self._notify_status(previous)
                if self.source.kind != "rtsp" and self.settings.file_fps > 0:
                    self._stop.wait(1.0 / self.settings.file_fps)
        except Exception as exc:
            logger.exception("worker crashed for %s", self.source.camera_id)
            self._set_status("Offline", redact_text(str(exc)))
        finally:
            self._release_capture()
            if not self._stop.is_set():
                self._set_status("Offline", self.health.last_error or "worker stopped")

    def _open_capture(self) -> bool:
        self._release_capture()
        try:
            capture = self._factory(self.source, self.settings)
            opened = capture.open()
        except Exception as exc:
            logger.exception("open failed for %s at %s", self.source.camera_id, self.source.safe_uri())
            self._set_status("Offline", redact_text(str(exc)))
            return False
        if not opened:
            capture.release()
            return False
        self._capture = capture
        return True

    def _read_frame(self) -> Any | None:
        capture = self._capture
        if capture is None:
            return None
        try:
            return capture.read()
        except Exception as exc:
            logger.warning("read failed for %s: %s", self.source.camera_id, redact_text(str(exc)))
            return None

    def _packet(self, frame: Any) -> FramePacket:
        width = height = 0
        if hasattr(frame, "shape") and len(frame.shape) >= 2:
            height, width = int(frame.shape[0]), int(frame.shape[1])
        index = self.health.frames + 1
        return FramePacket(
            camera_id=self.source.camera_id,
            image=frame,
            timestamp=time.time(),
            frame_index=index,
            station=self.source.station,
            platform=self.source.platform,
            width=width,
            height=height,
        )

    def _set_status(self, status: CameraStatus, error: str | None = None) -> None:
        with self._lock:
            previous = self.health.status
            self.health.status = status
            if error:
                self.health.last_error = redact_text(error)
        if previous != status:
            self._notify_status(previous)

    def _notify_status(self, previous: str | None) -> None:
        callback = self._on_status
        if callback is None:
            return
        try:
            callback(self.health, previous)
        except Exception:
            logger.exception("camera status listener failed for %s", self.source.camera_id)

    def _release_capture(self) -> None:
        capture = self._capture
        self._capture = None
        if capture is None:
            return
        try:
            capture.release()
        except Exception:
            logger.debug("release failed for %s", self.source.camera_id)


class CameraStreamService:
    """Registry of independent camera workers. Does not start until start() is called."""

    def __init__(
        self,
        *,
        settings: StreamSettings | None = None,
        capture_factory: CaptureFactory | None = None,
        on_status: Callable[["StreamHealth", str | None], None] | None = None,
    ) -> None:
        self.settings = settings or StreamSettings()
        self._factory = capture_factory or default_capture_factory
        self._on_status = on_status
        self._workers: dict[str, CameraStreamWorker] = {}
        self._lock = threading.Lock()

    @classmethod
    def from_env(
        cls,
        env: dict[str, str] | None = None,
        *,
        on_status: Callable[["StreamHealth", str | None], None] | None = None,
    ) -> CameraStreamService:
        source = env if env is not None else os.environ
        service = cls(settings=StreamSettings.from_env(source), on_status=on_status)
        for camera in load_camera_sources(source):
            service.add(camera)
        return service

    def add(self, source: CameraSource) -> CameraSource:
        with self._lock:
            existing = self._workers.get(source.camera_id)
            if existing is not None:
                existing.stop()
            worker = CameraStreamWorker(source, self.settings, self._factory, on_status=self._on_status)
            self._workers[source.camera_id] = worker
        logger.info(
            "registered camera %s type=%s uri=%s",
            source.camera_id,
            source.kind,
            source.safe_uri(),
        )
        return source

    def attach_video(
        self,
        camera_id: str,
        path: str | Path,
        *,
        loop: bool | None = None,
        station: str = "",
        platform: str = "",
        start: bool = False,
    ) -> CameraSource:
        """Register an uploaded / sample video file. No RTSP required."""
        resolved = _resolve_file_uri(str(path))
        source = CameraSource(
            camera_id=camera_id,
            uri=resolved,
            kind="file",
            station=station,
            platform=platform,
            loop=self.settings.loop_files if loop is None else loop,
        )
        self.add(source)
        if start:
            self.start(camera_id)
        return source

    def attach_frames(
        self,
        camera_id: str,
        frames: list[Any],
        *,
        loop: bool = False,
        station: str = "",
        platform: str = "",
        start: bool = False,
    ) -> CameraSource:
        source = CameraSource(
            camera_id=camera_id,
            uri="memory://frames",
            kind="memory",
            station=station,
            platform=platform,
            loop=loop,
            frames=list(frames),
        )
        self.add(source)
        if start:
            self.start(camera_id)
        return source

    def start(self, camera_id: str) -> None:
        worker = self._worker(camera_id)
        worker.start()

    def start_all(self) -> None:
        with self._lock:
            workers = list(self._workers.values())
        for worker in workers:
            worker.start()

    def stop(self, camera_id: str, timeout: float = 5.0) -> None:
        with self._lock:
            worker = self._workers.get(camera_id)
        if worker is not None:
            worker.stop(timeout=timeout)

    def stop_all(self, timeout: float = 5.0) -> None:
        with self._lock:
            workers = list(self._workers.values())
        for worker in workers:
            worker.stop(timeout=timeout)

    def remove(self, camera_id: str) -> None:
        with self._lock:
            worker = self._workers.pop(camera_id, None)
        if worker is not None:
            worker.stop()

    def latest(self, camera_id: str) -> FramePacket | None:
        return self._worker(camera_id).latest()

    def health(self, camera_id: str) -> StreamHealth:
        worker = self._worker(camera_id)
        with worker._lock:
            snapshot = StreamHealth(**{**worker.health.__dict__})
        snapshot.last_error = redact_text(snapshot.last_error) if snapshot.last_error else None
        snapshot.safe_uri = redact_uri(snapshot.safe_uri) if snapshot.source_type == "rtsp" else snapshot.safe_uri
        return snapshot

    def public_status(self) -> list[dict[str, Any]]:
        with self._lock:
            ids = list(self._workers)
        return [self.health(camera_id).public_dict() for camera_id in ids]

    def wait_for_status(
        self,
        camera_id: str,
        status: CameraStatus,
        *,
        timeout: float = 3.0,
        min_frames: int = 0,
    ) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            health = self.health(camera_id)
            if health.status == status and health.frames >= min_frames:
                return True
            time.sleep(0.02)
        return False

    def _worker(self, camera_id: str) -> CameraStreamWorker:
        with self._lock:
            worker = self._workers.get(camera_id)
        if worker is None:
            raise KeyError(f"unknown camera {camera_id}")
        return worker

    def __enter__(self) -> CameraStreamService:
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop_all()


def default_capture_factory(source: CameraSource, settings: StreamSettings) -> FrameCapture:
    if source.kind == "memory" or source.frames is not None:
        return FrameSequenceCapture(source.frames or [], loop=source.loop)
    return OpenCVCapture(source.uri, settings, loop=source.loop)


def load_camera_sources(env: dict[str, str] | None = None) -> list[CameraSource]:
    """Load camera URIs from env, optional JSON config, and an upload directory."""
    source = env if env is not None else os.environ
    cameras: dict[str, CameraSource] = {}
    loop_files = _env_bool(source, "RAILWAY_CAMERA_LOOP_FILES", True)
    video_dir = source.get("RAILWAY_CAMERA_VIDEO_DIR", "").strip()
    if video_dir:
        for item in _sources_from_video_dir(video_dir, loop=loop_files):
            cameras[item.camera_id] = item
    config_path = source.get("RAILWAY_CAMERA_CONFIG", "").strip()
    if config_path:
        for item in _sources_from_config_file(config_path):
            cameras[item.camera_id] = item
    blob = source.get("RAILWAY_CAMERA_STREAMS", "").strip()
    if blob:
        for item in _sources_from_streams_blob(blob, loop_files=loop_files):
            cameras[item.camera_id] = item
    return [cameras[key] for key in sorted(cameras)]


def parse_source(camera_id: str, uri: str, **kwargs: Any) -> CameraSource:
    kind = classify_uri(uri)
    resolved = uri
    if kind == "file":
        resolved = _resolve_file_uri(uri)
    loop = kwargs.pop("loop", kind == "file")
    return CameraSource(camera_id=camera_id, uri=resolved, kind=kind, loop=bool(loop), **kwargs)


def classify_uri(uri: str) -> SourceKind:
    lowered = uri.strip().lower()
    if lowered.startswith("memory:"):
        return "memory"
    if lowered.startswith("rtsp://") or lowered.startswith("rtsps://"):
        return "rtsp"
    return "file"


def _sources_from_streams_blob(blob: str, *, loop_files: bool = True) -> list[CameraSource]:
    items: list[CameraSource] = []
    for raw in blob.replace("\n", ";").split(";"):
        chunk = raw.strip()
        if not chunk or chunk.startswith("#"):
            continue
        if "=" not in chunk:
            logger.warning("ignoring camera stream entry without camera_id")
            continue
        camera_id, uri = chunk.split("=", 1)
        camera_id, uri = camera_id.strip(), uri.strip()
        if not camera_id or not uri:
            continue
        kind = classify_uri(uri)
        items.append(parse_source(camera_id, uri, loop=loop_files if kind == "file" else False))
    return items


def _sources_from_config_file(path: str) -> list[CameraSource]:
    config_path = Path(path).expanduser()
    if not config_path.is_file():
        logger.warning("camera config file not found")
        return []
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    rows = payload.get("cameras", payload) if isinstance(payload, dict) else payload
    items: list[CameraSource] = []
    for row in rows:
        camera_id = str(row.get("id") or row.get("camera_id") or "").strip()
        uri = str(row.get("uri") or "").strip()
        if not camera_id or not uri:
            continue
        items.append(
            parse_source(
                camera_id,
                uri,
                station=str(row.get("station") or ""),
                platform=str(row.get("platform") or ""),
                loop=bool(row.get("loop", classify_uri(uri) == "file")),
            )
        )
    return items


def _sources_from_video_dir(path: str, *, loop: bool = True) -> list[CameraSource]:
    directory = Path(path).expanduser()
    if not directory.is_dir():
        return []
    items: list[CameraSource] = []
    for file_path in sorted(directory.iterdir()):
        if file_path.suffix.lower() not in VIDEO_SUFFIXES:
            continue
        items.append(parse_source(file_path.stem, str(file_path), loop=loop))
    return items


def _resolve_file_uri(uri: str) -> str:
    text = uri.strip()
    if text.lower().startswith("file:"):
        text = text[5:]
        if text.startswith("//"):
            text = text[2:]
            if len(text) >= 3 and text[1] == ":":
                pass
            elif not text.startswith("/"):
                text = "/" + text
    path = Path(text).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return str(path)


def _env_float(env: dict[str, str], name: str, default: float) -> float:
    raw = env.get(name)
    if raw is None or str(raw).strip() == "":
        return default
    return float(raw)


def _env_bool(env: dict[str, str], name: str, default: bool) -> bool:
    raw = env.get(name)
    if raw is None or str(raw).strip() == "":
        return default
    return str(raw).strip().lower() in {"1", "true", "yes", "on"}

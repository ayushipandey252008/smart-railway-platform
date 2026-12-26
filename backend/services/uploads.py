"""Safe video upload storage and validation. Never trusts the supplied filename."""

from __future__ import annotations

import os
import re
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO
from uuid import uuid4

logger = logging.getLogger(__name__)

DEFAULT_MAX_BYTES = 50 * 1024 * 1024
DEFAULT_MAX_SECONDS = 60.0
ALLOWED_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
_SAFE_NAME = re.compile(r"^[a-f0-9]{32}\.(mp4|avi|mov|mkv|webm)$")
_MEDIA_NAME = re.compile(r"^[a-f0-9]{32}(?:_annotated(?:_h264)?)?\.(mp4|avi|mov|mkv|webm)$")


class UploadError(Exception):
    def __init__(self, detail: str, status_code: int = 400) -> None:
        super().__init__(detail)
        self.detail = detail
        self.status_code = status_code


@dataclass(frozen=True)
class StoredUpload:
    path: Path
    stored_name: str
    size_bytes: int
    extension: str


@dataclass(frozen=True)
class VideoMeta:
    width: int
    height: int
    fps: float
    frame_count: int
    duration_seconds: float


def upload_dir() -> Path:
    raw = os.environ.get("RAILWAY_UPLOAD_DIR", "").strip()
    if raw:
        return Path(raw)
    return Path(__file__).resolve().parent.parent.parent / "database" / "uploads"


def max_upload_bytes() -> int:
    return _env_int("RAILWAY_UPLOAD_MAX_BYTES", DEFAULT_MAX_BYTES, minimum=32)


def max_upload_seconds() -> float:
    return _env_float("RAILWAY_UPLOAD_MAX_SECONDS", DEFAULT_MAX_SECONDS, minimum=0.5)


def store_upload(stream: BinaryIO, *, filename_hint: str | None = None) -> StoredUpload:
    """Write a video to a UUID path after sniffing the container. Ignores user names."""
    header = stream.read(64)
    if not header:
        raise UploadError("Empty file", 400)
    extension = sniff_extension(header)
    if extension is None:
        logger.info("upload rejected reason=type filename_ignored=%s", _ignored_name(filename_hint))
        raise UploadError("Unsupported video type", 415)
    dest_dir = upload_dir()
    dest_dir.mkdir(parents=True, exist_ok=True)
    stored_name = f"{uuid4().hex}{extension}"
    if not _SAFE_NAME.match(stored_name):
        raise UploadError("Unsupported video type", 415)
    path = dest_dir / stored_name
    if path.resolve().parent != dest_dir.resolve():
        raise UploadError("Invalid upload path", 400)
    limit = max_upload_bytes()
    size = len(header)
    try:
        with path.open("wb") as handle:
            handle.write(header)
            while True:
                chunk = stream.read(64 * 1024)
                if not chunk:
                    break
                size += len(chunk)
                if size > limit:
                    raise UploadError("File too large", 413)
                handle.write(chunk)
    except UploadError:
        path.unlink(missing_ok=True)
        raise
    except OSError as exc:
        path.unlink(missing_ok=True)
        raise UploadError("Could not store upload", 500) from exc
    if size <= 0:
        path.unlink(missing_ok=True)
        raise UploadError("Empty file", 400)
    logger.info("stored upload name=%s bytes=%s", stored_name, size)
    return StoredUpload(path=path, stored_name=stored_name, size_bytes=size, extension=extension)


def probe_video(path: Path) -> VideoMeta:
    try:
        import cv2
    except ImportError as exc:
        raise UploadError("Video inspection is unavailable", 500) from exc
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise UploadError("Unreadable video", 400)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        ok, frame = capture.read()
        if not ok or frame is None or width <= 0 or height <= 0:
            raise UploadError("Unreadable video", 400)
        duration = frame_count / fps if fps > 0 and frame_count > 0 else 0.0
        if duration <= 0 and frame_count > 0:
            duration = frame_count / 10.0
        return VideoMeta(
            width=width,
            height=height,
            fps=fps if fps > 0 else 10.0,
            frame_count=max(frame_count, 1),
            duration_seconds=duration,
        )
    finally:
        capture.release()


def validate_meta(meta: VideoMeta, *, max_seconds: float | None = None) -> None:
    limit = max_upload_seconds() if max_seconds is None else max_seconds
    if meta.width <= 0 or meta.height <= 0:
        raise UploadError("Unreadable video", 400)
    if meta.duration_seconds > limit:
        raise UploadError("Video is too long", 400)


def remove_upload(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        logger.info("could not remove upload path=%s", path.name)


def resolve_media(name: str) -> Path:
    """Resolve a UUID upload/annotated filename inside the upload directory."""
    if not _MEDIA_NAME.match(name or ""):
        raise UploadError("Media not found", 404)
    dest = upload_dir().resolve()
    path = (dest / name).resolve()
    if path.parent != dest or not path.is_file():
        raise UploadError("Media not found", 404)
    return path


def annotated_name_for(stored_name: str) -> str | None:
    stem = Path(stored_name).stem
    if not re.fullmatch(r"[a-f0-9]{32}", stem):
        return None
    dest = upload_dir()
    for candidate in (f"{stem}_annotated_h264.mp4", f"{stem}_annotated.mp4"):
        path = dest / candidate
        try:
            if path.is_file() and path.stat().st_size > 0:
                return candidate
        except OSError:
            continue
    return None


def sniff_extension(header: bytes) -> str | None:
    if len(header) >= 12 and header[4:8] == b"ftyp":
        brand = header[8:12]
        if brand in {b"qt  ", b"mqt "}:
            return ".mov"
        return ".mp4"
    if header.startswith(b"RIFF") and b"AVI" in header[:16]:
        return ".avi"
    if header.startswith(b"\x1aE\xdf\xa3"):
        if b"webm" in header[:64].lower():
            return ".webm"
        return ".mkv"
    return None


def _ignored_name(filename_hint: str | None) -> str:
    if not filename_hint:
        return "-"
    return Path(str(filename_hint).replace("\\", "/")).name[:80]


def _env_int(name: str, default: int, *, minimum: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return max(minimum, int(raw))
    except ValueError:
        return default


def _env_float(name: str, default: float, *, minimum: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return max(minimum, float(raw))
    except ValueError:
        return default

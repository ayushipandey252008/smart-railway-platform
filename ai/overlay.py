"""Person dots, bag boxes, and unattended captions on camera frames.

Zone tints are painted first so they never cover the marks. Used by the
upload job (annotated MP4) and the Streamlit mock fallback.
"""

from __future__ import annotations

import shutil
import subprocess
from io import BytesIO
from pathlib import Path
from typing import Any, Iterable, Sequence

from .geometry import centroid as box_centroid
from .labels import (
    OBJECT_ON_TRACK,
    PERSON_ON_TRACK,
    RESTRICTED_INTRUSION,
    UNATTENDED_BAG,
    is_bag,
    is_person,
)
from .types import Track
from .zones import ZoneRegistry

PERSON_COLOR = (34, 197, 94)
PERSON_ALERT_COLOR = (239, 68, 68)
BAG_COLOR = (245, 158, 11)
UNATTENDED_COLOR = (245, 158, 11)
UNATTENDED_CAPTION = "unattended"
DOT_OUTLINE = (255, 255, 255)
LABEL_INK = (11, 18, 32)

PERSON_LABELS = {
    "person",
    PERSON_ON_TRACK,
    RESTRICTED_INTRUSION,
    "Abnormal Behaviour",
    "Crowd Panic",
    "Stampede Risk",
    "Normal Activity",
}
BAG_LABELS = {"backpack", "handbag", "suitcase", "bag", UNATTENDED_BAG, OBJECT_ON_TRACK}


def annotate_image(
    image: Any,
    *,
    tracks: Sequence[Track] | None = None,
    detections: Iterable[Any] | None = None,
    unattended_ids: Iterable[int] | None = None,
    person_alert_ids: Iterable[int] | None = None,
    zones: ZoneRegistry | None = None,
    camera_id: str = "",
    crowd_risk: str = "LOW",
) -> Any:
    """Draw overlay marks and return an image in the same color order as `image`."""
    picture, was_bgr = _as_pil(image)
    if picture is None:
        return image
    width, height = picture.size
    if zones is not None:
        picture = _paint_zones(picture, zones, camera_id, crowd_risk)
    draw = _drawer(picture)
    flagged = {int(item) for item in (unattended_ids or ()) if item is not None}
    alerted = {int(item) for item in (person_alert_ids or ()) if item is not None}
    if tracks:
        _draw_tracks(draw, tracks, width, height, flagged, alerted)
    elif detections:
        _draw_detections(draw, detections, width, height)
    array = _pil_to_array(picture)
    if was_bgr:
        return array[:, :, ::-1].copy()
    return array


def annotate_pil(image: Any, detections: Iterable[Any] | None = None, **kwargs: Any) -> Any:
    """PIL in, PIL out — used by the Streamlit mock fallback."""
    from PIL import Image

    picture, _was_bgr = _as_pil(image)
    if picture is None:
        return image
    annotated = annotate_image(picture, detections=detections, **kwargs)
    if isinstance(annotated, Image.Image):
        return annotated
    return Image.fromarray(annotated)


def jpeg_bytes(image: Any, *, quality: int = 85) -> bytes | None:
    picture, _was_bgr = _as_pil(image)
    if picture is None:
        return None
    buffer = BytesIO()
    picture.convert("RGB").save(buffer, format="JPEG", quality=quality)
    return buffer.getvalue()


class Mp4Writer:
    """Incremental annotated-video writer. Prefers an H.264 file browsers can play."""

    def __init__(self, path: Path, width: int, height: int, fps: float) -> None:
        self.path = Path(path)
        self.width = int(width)
        self.height = int(height)
        self.fps = max(1.0, float(fps or 10.0))
        self._writer = None
        self._opened = False
        if self.width > 0 and self.height > 0:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._writer = _open_writer(self.path, self.width, self.height, self.fps)
            self._opened = self._writer is not None

    @property
    def opened(self) -> bool:
        return self._opened

    def write_bgr(self, frame: Any) -> None:
        if self._writer is None or frame is None:
            return
        import numpy as np

        array = np.asarray(frame)
        if array.ndim != 3 or array.shape[2] != 3:
            return
        if array.shape[0] != self.height or array.shape[1] != self.width:
            return
        self._writer.write(array)

    def close_path(self) -> Path | None:
        """Finalize the MP4 (writes the moov atom) and return a playable path."""
        if self._writer is not None:
            self._writer.release()
            self._writer = None
        if not self._opened or not self.path.is_file() or self.path.stat().st_size <= 0:
            return None
        playable = _maybe_h264(self.path)
        if not playable.is_file() or playable.stat().st_size <= 0:
            return None
        return playable

    def close_bytes(self) -> bytes | None:
        playable = self.close_path()
        if playable is None:
            return None
        try:
            return playable.read_bytes()
        except OSError:
            return None


def write_mp4_bytes(frames: Sequence[Any], fps: float, path: Path | None = None) -> bytes | None:
    if not frames:
        return None
    import numpy as np

    first = np.asarray(frames[0])
    height, width = first.shape[:2]
    dest = path or Path("annotated_preview.mp4")
    writer = Mp4Writer(dest, width, height, fps)
    if not writer.opened:
        return None
    for frame in frames:
        writer.write_bgr(frame)
    return writer.close_bytes()


def is_person_mark(label: str) -> bool:
    name = (label or "").strip()
    return is_person(name) or name in PERSON_LABELS


def is_bag_mark(label: str) -> bool:
    name = (label or "").strip()
    return is_bag(name) or name in BAG_LABELS


def _draw_tracks(
    draw: Any,
    tracks: Sequence[Track],
    width: int,
    height: int,
    unattended_ids: set[int],
    person_alert_ids: set[int],
) -> None:
    for track in tracks:
        if track.occluded:
            continue
        if is_person(track.class_name):
            color = PERSON_ALERT_COLOR if track.track_id in person_alert_ids else PERSON_COLOR
            _draw_person_dot(draw, track.bbox, width, height, color, track.track_id)
        elif is_bag(track.class_name):
            flagged = track.track_id in unattended_ids
            _draw_bag_box(draw, track.bbox, width, height, flagged=flagged)


def _draw_detections(draw: Any, detections: Iterable[Any], width: int, height: int) -> None:
    for item in detections:
        label, bbox, track_id = _detection_parts(item)
        if bbox is None:
            continue
        if is_person_mark(label):
            color = PERSON_ALERT_COLOR if label == PERSON_ON_TRACK else PERSON_COLOR
            _draw_person_dot(draw, bbox, width, height, color, track_id)
        elif is_bag_mark(label):
            _draw_bag_box(draw, bbox, width, height, flagged=label == UNATTENDED_BAG)


def _draw_person_dot(
    draw: Any,
    bbox: Any,
    width: int,
    height: int,
    color: tuple[int, int, int],
    track_id: int | None,
) -> None:
    cx, cy = _pixel_centroid(bbox, width, height)
    radius = _dot_radius(width, height)
    box = [cx - radius, cy - radius, cx + radius, cy + radius]
    draw.ellipse(box, fill=color, outline=DOT_OUTLINE)
    if track_id is None:
        return
    text = str(int(track_id))
    draw.text((cx + radius + 2, max(0, cy - 6)), text, fill=DOT_OUTLINE)


def _draw_bag_box(
    draw: Any,
    bbox: Any,
    width: int,
    height: int,
    *,
    flagged: bool,
) -> None:
    x, y, w, h = _pixel_square(bbox, width, height)
    color = UNATTENDED_COLOR if flagged else BAG_COLOR
    draw.rectangle([x, y, x + w, y + h], outline=color, width=3)
    if not flagged:
        return
    text = UNATTENDED_CAPTION
    text_w = min(width - x, max(72, 7 * len(text) + 10))
    top = max(0, y - 16)
    draw.rectangle([x, top, x + text_w, y], fill=UNATTENDED_COLOR)
    draw.text((x + 4, max(1, top + 1)), text, fill=LABEL_INK)


def _paint_zones(picture: Any, zones: ZoneRegistry, camera_id: str, crowd_risk: str) -> Any:
    from PIL import Image, ImageDraw

    overlay = Image.new("RGBA", picture.size, (0, 0, 0, 0))
    zone_draw = ImageDraw.Draw(overlay)
    camera_zones = zones.get(camera_id or "CAM-01")
    width, height = picture.size
    _fill_polygons(zone_draw, camera_zones.platform, width, height, _platform_fill(crowd_risk))
    _fill_polygons(zone_draw, camera_zones.restricted, width, height, (239, 68, 68, 50))
    _fill_polygons(zone_draw, camera_zones.track, width, height, (239, 68, 68, 55))
    return Image.alpha_composite(picture.convert("RGBA"), overlay).convert("RGB")


def _platform_fill(crowd_risk: str) -> tuple[int, int, int, int]:
    risk = (crowd_risk or "LOW").upper()
    if risk == "CRITICAL":
        return (220, 38, 38, 70)
    if risk == "HIGH":
        return (239, 68, 68, 60)
    if risk == "MEDIUM":
        return (245, 158, 11, 50)
    return (34, 197, 94, 40)


def _fill_polygons(draw: Any, polygons: Any, width: int, height: int, fill: tuple[int, int, int, int]) -> None:
    for polygon in polygons or ():
        if not polygon:
            continue
        points = [(int(float(x) * width), int(float(y) * height)) for x, y in polygon]
        if len(points) >= 3:
            draw.polygon(points, fill=fill)


def _pixel_centroid(bbox: Any, width: int, height: int) -> tuple[int, int]:
    cx, cy = box_centroid(_xywh(bbox))
    return int(cx * width), int(cy * height)


def _pixel_square(bbox: Any, width: int, height: int) -> tuple[int, int, int, int]:
    x, y, w, h = _xywh(bbox)
    side = max(w, h)
    cx, cy = x + w / 2.0, y + h / 2.0
    left = max(0.0, cx - side / 2.0)
    top = max(0.0, cy - side / 2.0)
    px = int(left * width)
    py = int(top * height)
    pw = max(4, int(side * width))
    ph = max(4, int(side * height))
    if px + pw > width:
        px = max(0, width - pw)
    if py + ph > height:
        py = max(0, height - ph)
    return px, py, min(pw, width), min(ph, height)


def _dot_radius(width: int, height: int) -> int:
    return max(5, int(0.014 * min(width, height)))


def _xywh(bbox: Any) -> tuple[float, float, float, float]:
    values = list(bbox)
    if len(values) != 4:
        return (0.0, 0.0, 0.0, 0.0)
    return (float(values[0]), float(values[1]), float(values[2]), float(values[3]))


def _detection_parts(item: Any) -> tuple[str, Any, int | None]:
    if isinstance(item, dict):
        bbox = item.get("bbox")
        track_id = item.get("track_id")
        label = str(item.get("label") or item.get("class_name") or "")
    else:
        bbox = getattr(item, "bbox", None)
        track_id = getattr(item, "track_id", None)
        label = str(getattr(item, "label", None) or getattr(item, "class_name", None) or "")
    if bbox is None or len(bbox) != 4:
        return label, None, _as_int(track_id)
    return label, bbox, _as_int(track_id)


def _as_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _as_pil(image: Any) -> tuple[Any, bool]:
    try:
        from PIL import Image
        import numpy as np
    except ImportError:
        return None, False
    if image is None:
        return None, False
    if isinstance(image, Image.Image):
        return image.convert("RGB"), False
    if hasattr(image, "mode") and hasattr(image, "size"):
        return image.convert("RGB"), False
    try:
        array = np.asarray(image)
    except Exception:
        return None, False
    if array.ndim != 3 or array.shape[2] != 3:
        return None, False
    was_bgr = not hasattr(image, "mode")
    rgb = array[:, :, ::-1] if was_bgr else array
    return Image.fromarray(rgb.astype("uint8")), was_bgr


def _pil_to_array(picture: Any) -> Any:
    import numpy as np

    return np.asarray(picture.convert("RGB"))


def _drawer(picture: Any) -> Any:
    from PIL import ImageDraw

    return ImageDraw.Draw(picture)


def _open_writer(path: Path, width: int, height: int, fps: float):
    try:
        import cv2
    except ImportError:
        return None
    size = (int(width), int(height))
    for name in ("avc1", "H264", "mp4v"):
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*name), float(fps), size)
        if writer.isOpened():
            return writer
        writer.release()
    return None


def _ffmpeg_bin() -> str | None:
    found = shutil.which("ffmpeg")
    if found:
        return found
    for candidate in ("/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg"):
        if Path(candidate).is_file():
            return candidate
    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None
    return exe if exe and Path(exe).is_file() else None


def _maybe_h264(path: Path) -> Path:
    ffmpeg = _ffmpeg_bin()
    if not ffmpeg:
        return path
    dest = path.with_name(f"{path.stem}_h264.mp4")
    command = [
        ffmpeg,
        "-y",
        "-i",
        str(path),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-an",
        str(dest),
    ]
    try:
        subprocess.run(command, check=True, capture_output=True, timeout=90)
    except (OSError, subprocess.SubprocessError):
        return path
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    return path

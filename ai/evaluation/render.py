"""Annotated videos and JPEG previews. Rendering never writes model weights."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

from ..tracker import TrackedPerson, annotate_frame, _open_writer, _looks_bgr
from ..types import FramePacket, Track


def tracks_to_people(tracks: Iterable[Track], camera_id: str) -> list[TrackedPerson]:
    return [TrackedPerson.from_track(track, camera_id) for track in tracks]


def save_preview(path: Path, image: Any, tracks: Iterable[Track], *, camera_id: str) -> Path | None:
    path.parent.mkdir(parents=True, exist_ok=True)
    people = tracks_to_people(tracks, camera_id)
    annotated = annotate_frame(image, people)
    try:
        from PIL import Image
        import numpy as np
    except ImportError:
        return None
    array = np.asarray(annotated)
    if array.ndim == 3 and array.shape[2] == 3 and _looks_bgr(image):
        array = array[:, :, ::-1]
    Image.fromarray(array).save(path, format="JPEG", quality=85)
    return path


class VideoWriter:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._writer = None
        self.opened = False

    def write(self, packet: FramePacket, tracks: Iterable[Track]) -> None:
        people = tracks_to_people(tracks, packet.camera_id)
        annotated = annotate_frame(packet.image, people, width=packet.width, height=packet.height)
        if annotated is None:
            return
        if self._writer is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            width, height = packet.size()
            if width <= 0 or height <= 0:
                return
            self._writer = _open_writer(self.path, width, height, fps=10)
            self.opened = self._writer is not None
        if self._writer is None:
            return
        import numpy as np

        frame = np.asarray(annotated)
        if frame.ndim != 3:
            return
        bgr = frame if _looks_bgr(packet.image) else frame[:, :, ::-1]
        self._writer.write(bgr)

    def close(self) -> Path | None:
        if self._writer is not None:
            self._writer.release()
            self._writer = None
        if self.opened and self.path.is_file() and self.path.stat().st_size > 0:
            return self.path
        return None

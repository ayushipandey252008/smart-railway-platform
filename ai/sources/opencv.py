"""OpenCV capture source for files, device indexes, or RTSP URLs."""

from __future__ import annotations

import math
from typing import Any

from ..types import FramePacket


class OpenCVFrameSource:
    """Same FrameSource contract as MockFrameSource. Does not start on import."""

    def __init__(
        self,
        uri: str | int,
        camera_id: str,
        *,
        station: str = "",
        platform: str = "",
        max_frames: int = 0,
        target_fps: float = 0.0,
        consecutive: bool = False,
    ) -> None:
        self.uri = uri
        self.camera_id = camera_id
        self.station = station
        self.platform = platform
        self.max_frames = max(0, int(max_frames or 0))
        self.target_fps = max(0.0, float(target_fps or 0.0))
        self.consecutive = bool(consecutive)
        self.source_fps = 10.0
        self.output_fps = 10.0
        self._capture: Any = None
        self._index = 0
        self._stride = 1
        self._stride_ready = False

    def _ensure(self) -> Any:
        if self._capture is None:
            import cv2

            self._capture = cv2.VideoCapture(self.uri)
        return self._capture

    def _configure_stride(self, capture: Any) -> None:
        if self._stride_ready:
            return
        self._stride_ready = True
        src_fps = float(capture.get(5) or 0.0)  # CAP_PROP_FPS
        if src_fps <= 0:
            src_fps = 10.0
        self.source_fps = src_fps
        if self.consecutive:
            display = self.target_fps if self.target_fps > 0 else src_fps
            self._stride = max(1, int(round(src_fps / max(display, 1.0))))
            self.output_fps = src_fps / float(self._stride)
            return
        if self.max_frames <= 0:
            self._stride = 1
            self.output_fps = src_fps
            return
        count = int(capture.get(7) or 0)  # CAP_PROP_FRAME_COUNT
        if count > self.max_frames:
            self._stride = max(1, math.ceil(count / self.max_frames))
        else:
            self._stride = 1
        self.output_fps = src_fps / float(self._stride)

    def read(self) -> FramePacket | None:
        capture = self._ensure()
        self._configure_stride(capture)
        for _ in range(max(0, self._stride - 1)):
            if not capture.grab():
                return None
            self._index += 1
        ok, frame = capture.read()
        if not ok or frame is None:
            return None
        self._index += 1
        height, width = frame.shape[:2]
        fps = max(self.source_fps, 1.0)
        return FramePacket(
            camera_id=self.camera_id,
            image=frame,
            timestamp=self._index / fps,
            frame_index=self._index,
            station=self.station,
            platform=self.platform,
            width=int(width),
            height=int(height),
        )

    def close(self) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None

    def __iter__(self):
        while True:
            packet = self.read()
            if packet is None:
                break
            yield packet

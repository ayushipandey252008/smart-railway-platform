"""Deterministic frame source for tests and the README plug-in example."""

from __future__ import annotations

from ..types import FramePacket


class MockFrameSource:
    """Yields a fixed number of empty packets so the pipeline can be exercised."""

    def __init__(
        self,
        camera_id: str = "CAM-01",
        *,
        frames: int = 3,
        station: str = "New Delhi",
        platform: str = "Platform 1",
        width: int = 1280,
        height: int = 720,
    ) -> None:
        self.camera_id = camera_id
        self.station = station
        self.platform = platform
        self.width = width
        self.height = height
        self._remaining = frames
        self._index = 0

    def read(self) -> FramePacket | None:
        if self._remaining <= 0:
            return None
        self._remaining -= 1
        self._index += 1
        return FramePacket(
            camera_id=self.camera_id,
            image=None,
            timestamp=float(self._index) / 10.0,
            frame_index=self._index,
            station=self.station,
            platform=self.platform,
            width=self.width,
            height=self.height,
        )

    def close(self) -> None:
        self._remaining = 0

    def __iter__(self):
        while True:
            packet = self.read()
            if packet is None:
                break
            yield packet

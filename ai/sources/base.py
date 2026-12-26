"""Frame source contract. Implementations must not know about YOLO or alerts."""

from __future__ import annotations

from typing import Iterator, Protocol

from ..types import FramePacket


class FrameSource(Protocol):
    camera_id: str

    def read(self) -> FramePacket | None:
        """Return the next frame, or None at end-of-stream / failure."""

    def close(self) -> None:
        """Release capture handles."""

    def __iter__(self) -> Iterator[FramePacket]:
        while True:
            packet = self.read()
            if packet is None:
                break
            yield packet

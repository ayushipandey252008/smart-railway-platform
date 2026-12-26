"""Detector contract: frame in, per-frame boxes out. No IDs, no alerts."""

from __future__ import annotations

from typing import Protocol

from ..types import FramePacket, ObjectDetection


class Detector(Protocol):
    def detect(self, packet: FramePacket) -> list[ObjectDetection]:
        """Run object/person detection on a single frame."""

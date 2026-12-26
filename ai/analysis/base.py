"""Analyzer contract: tracks in, semantic events out. No alert persistence."""

from __future__ import annotations

from typing import Protocol

from ..types import Event, FramePacket, ObjectDetection, Track


class Analyzer(Protocol):
    name: str

    def analyze(
        self,
        packet: FramePacket,
        tracks: list[Track],
        detections: list[ObjectDetection],
    ) -> list[Event]:
        """Inspect this frame's tracks and emit zero or more events."""

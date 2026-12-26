"""Tracker contract: per-frame boxes in, persistent identities out."""

from __future__ import annotations

from typing import Protocol

from ..types import FramePacket, ObjectDetection, Track


class Tracker(Protocol):
    def update(self, detections: list[ObjectDetection], packet: FramePacket) -> list[Track]:
        """Associate detections with tracks for this frame."""

    def reset(self) -> None:
        """Drop all identities (camera switch / seek)."""

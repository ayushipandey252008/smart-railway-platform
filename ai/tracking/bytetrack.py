"""Simplified ByteTrack: two-stage IoU association with constant-velocity prediction.

High-score detections are matched first; unmatched tracks may recover using
low-score detections (occlusion). No model training is involved.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..config import AIConfig
from ..geometry import centroid, clamp, distance, heading_deg, iou
from ..labels import is_person
from ..types import FramePacket, ObjectDetection, Track


@dataclass
class _Active:
    track_id: int
    class_name: str
    confidence: float
    bbox: tuple[float, float, float, float]
    cx: float
    cy: float
    vx: float = 0.0
    vy: float = 0.0
    hits: int = 1
    age: int = 1
    time_since_update: int = 0
    history: list[tuple[float, float]] = field(default_factory=list)
    stationary_seconds: float = 0.0
    last_timestamp: float = 0.0


def _greedy_match(
    tracks: list[_Active],
    detections: list[ObjectDetection],
    thresh: float,
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    pairs: list[tuple[float, int, int]] = []
    for ti, track in enumerate(tracks):
        for di, det in enumerate(detections):
            score = iou(track.bbox, det.bbox)
            if score >= thresh:
                pairs.append((score, ti, di))
    pairs.sort(reverse=True)
    used_t: set[int] = set()
    used_d: set[int] = set()
    matches: list[tuple[int, int]] = []
    for _, ti, di in pairs:
        if ti in used_t or di in used_d:
            continue
        used_t.add(ti)
        used_d.add(di)
        matches.append((ti, di))
    unmatched_t = [i for i in range(len(tracks)) if i not in used_t]
    unmatched_d = [i for i in range(len(detections)) if i not in used_d]
    return matches, unmatched_t, unmatched_d


class ByteTrackTracker:
    """Independent tracker. Consumes ObjectDetection, emits Track."""

    def __init__(self, config: AIConfig | None = None) -> None:
        self.config = config or AIConfig()
        self._tracks: list[_Active] = []
        self._next_id = 1
        self._last_timestamp: float | None = None
        self._seen_ids: set[int] = set()
        self._seen_people: set[int] = set()

    def reset(self) -> None:
        self._tracks = []
        self._next_id = 1
        self._last_timestamp = None
        self._seen_ids = set()
        self._seen_people = set()

    def unique_count(self) -> int:
        return len(self._seen_ids)

    def unique_people(self) -> int:
        return len(self._seen_people)

    def snapshot(self) -> list[Track]:
        """Visible and occluded tracks still inside max_age."""
        return [self._export(track) for track in self._tracks]

    def update(self, detections: list[ObjectDetection], packet: FramePacket) -> list[Track]:
        dt = self._dt(packet.timestamp)
        self._predict(dt)
        high = [d for d in detections if d.confidence >= self.config.track_high_thresh]
        low = [d for d in detections if d.confidence < self.config.track_high_thresh]

        matches, unmatched_t, unmatched_d = _greedy_match(
            self._tracks, high, self.config.track_match_thresh
        )
        unmatched_tracks = [self._tracks[i] for i in unmatched_t]
        leftover_high = [high[i] for i in unmatched_d]

        if unmatched_tracks and low:
            extra, still_t, _ = _greedy_match(unmatched_tracks, low, self.config.track_match_thresh)
            recovered = {id(unmatched_tracks[ti]) for ti, _ in extra}
            for ti, di in extra:
                self._apply(unmatched_tracks[ti], low[di], packet.timestamp, dt)
            unmatched_tracks = [t for t in unmatched_tracks if id(t) not in recovered]

        for ti, di in matches:
            self._apply(self._tracks[ti], high[di], packet.timestamp, dt)

        for det in leftover_high:
            self._tracks.append(self._birth(det, packet.timestamp))

        lost = {id(t) for t in unmatched_tracks}
        kept: list[_Active] = []
        for track in self._tracks:
            if id(track) in lost:
                track.time_since_update += 1
                track.history.append((track.cx, track.cy))
                if len(track.history) > self.config.history_length:
                    track.history = track.history[-self.config.history_length :]
                if track.time_since_update > self.config.track_max_age:
                    continue
            kept.append(track)
        self._tracks = kept
        self._last_timestamp = packet.timestamp
        return [self._export(t) for t in self._tracks if t.time_since_update == 0]

    def _dt(self, timestamp: float) -> float:
        if self._last_timestamp is None:
            return 1.0 / self.config.fps_hint
        delta = timestamp - self._last_timestamp
        if delta <= 0:
            return 1.0 / self.config.fps_hint
        return delta

    def _predict(self, dt: float) -> None:
        for track in self._tracks:
            track.cx = clamp(track.cx + track.vx * dt)
            track.cy = clamp(track.cy + track.vy * dt)
            x, y, w, h = track.bbox
            track.bbox = (clamp(track.cx - w / 2.0), clamp(track.cy - h / 2.0), w, h)
            track.age += 1

    def _birth(self, det: ObjectDetection, timestamp: float) -> _Active:
        cx, cy = centroid(det.bbox)
        track_id = self._next_id
        self._next_id += 1
        self._seen_ids.add(track_id)
        if is_person(det.class_name):
            self._seen_people.add(track_id)
        return _Active(
            track_id=track_id,
            class_name=det.class_name,
            confidence=det.confidence,
            bbox=det.bbox,
            cx=cx,
            cy=cy,
            history=[(cx, cy)],
            last_timestamp=timestamp,
        )

    def _apply(self, track: _Active, det: ObjectDetection, timestamp: float, dt: float) -> None:
        cx, cy = centroid(det.bbox)
        if dt > 0:
            track.vx = (cx - track.cx) / dt
            track.vy = (cy - track.cy) / dt
        moved = distance((cx, cy), (track.cx, track.cy))
        if moved < 0.01:
            track.stationary_seconds += dt
        else:
            track.stationary_seconds = 0.0
        track.cx, track.cy = cx, cy
        track.bbox = det.bbox
        track.class_name = det.class_name
        track.confidence = det.confidence
        track.hits += 1
        track.time_since_update = 0
        track.last_timestamp = timestamp
        track.history.append((cx, cy))
        if len(track.history) > self.config.history_length:
            track.history = track.history[-self.config.history_length :]

    def _export(self, track: _Active) -> Track:
        return Track(
            track_id=track.track_id,
            class_name=track.class_name,
            confidence=track.confidence,
            bbox=track.bbox,
            centroid=(track.cx, track.cy),
            hits=track.hits,
            age=track.age,
            time_since_update=track.time_since_update,
            velocity=(track.vx, track.vy),
            history=tuple(track.history),
            stationary_seconds=track.stationary_seconds,
            heading_deg=heading_deg(track.vx, track.vy),
            occluded=track.time_since_update > 0,
        )

"""Modular video anomaly detection from tracks — heuristic, not emergency dispatch.

Detectors (each is independently toggleable):

- Sudden crowd dispersal — occupancy collapse plus outward motion
- Unusual movement — run, sharp turn, heading jitter, loiter
- Restricted-area intrusion — person inside track / restricted polygons
- Unattended object — stationary bag with no nearby person
- Abnormal crowd density change — occupancy jump or drop over a window

Every published record has ``event_type``, ``camera_id``, ``timestamp``,
``confidence``, ``bounding_box``, and ``severity``.

False-positive controls: min track hits, min confidence, occluded-track skip,
temporal confirmation, and per-key cooldown. A one-frame spike is not enough.

This module never POSTs alerts and never marks a detection ``verified``.
``to_emergency_alerts()`` returns an empty list for demo or unverified output.
Synthetic clips are demo predictions, not incidents.
"""

from __future__ import annotations

import math
from collections import defaultdict, deque
from dataclasses import dataclass, field, replace
from typing import Iterable, Literal, Protocol, Sequence

from .config import AIConfig
from .geometry import Point, angle_delta_deg, centroid, distance, heading_deg, point_in_polygon
from .labels import (
    ABNORMAL_DENSITY_CHANGE,
    RESTRICTED_INTRUSION,
    SUDDEN_CROWD_DISPERSAL,
    UNATTENDED_BAG,
    UNUSUAL_MOVEMENT,
    is_bag,
    is_person,
)
from .types import AlertCandidate, FramePacket, ObjectDetection, Track
from .zones import ZoneRegistry, subject_point

Severity = Literal["Low", "Medium", "High"]
AnomalyKey = tuple[str, str, int | None]

DISCLAIMER = (
    "Heuristic video anomaly scores from tracking geometry over a time window. "
    "Unverified. Not an emergency alert and not a guaranteed incident."
)

LIMITATIONS = (
    "Tracker misses, occlusions, and ID switches create false positives and negatives.",
    "Restricted polygons are placeholders until a camera is surveyed.",
    "Speed is image-plane units / second, not metres per second.",
    "A single frame never publishes; confirmation and cooldown still miss some flicker.",
    "Demo and synthetic clips are unverified and must not dispatch emergency alerts.",
)


@dataclass
class AnomalyThresholds:
    """Measurable cut-offs shared by the detectors and the confirmation gate."""

    min_track_confidence: float = 0.35
    min_track_hits: int = 3
    min_event_confidence: float = 40.0
    confirm_seconds: float = 0.6
    cooldown_seconds: float = 8.0
    history_seconds: float = 6.0
    min_history_frames: int = 5

    dispersal_min_people: int = 6
    dispersal_drop_fraction: float = 0.40
    dispersal_window_seconds: float = 2.0
    dispersal_outward_speed: float = 0.12

    run_speed: float = 0.35
    heading_jump_deg: float = 90.0
    heading_jitter_deg: float = 55.0
    loiter_seconds: float = 20.0

    unattended_seconds: float = 8.0
    unattended_person_gap: float = 0.18

    density_capacity: int = 12
    density_delta: float = 0.30
    density_window_seconds: float = 2.0
    density_min_people: int = 4

    @classmethod
    def from_ai_config(cls, config: AIConfig) -> AnomalyThresholds:
        occupancy_high = max(0.05, min(1.0, config.crowd_threshold / 100.0))
        return cls(
            run_speed=config.run_speed,
            heading_jump_deg=config.heading_jump_deg,
            loiter_seconds=config.loiter_seconds,
            unattended_seconds=config.unattended_seconds,
            unattended_person_gap=config.unattended_person_gap,
            density_capacity=config.crowd_capacity,
            density_delta=max(0.15, occupancy_high - 0.45),
            min_event_confidence=min(90.0, config.alert_confidence),
            cooldown_seconds=max(4.0, min(config.alert_cooldown_seconds, 15.0)),
        )


@dataclass
class AnomalyDetection:
    """One published anomaly. ``verified`` is never set by the detectors."""

    event_type: str
    camera_id: str
    timestamp: float
    confidence: float
    bounding_box: tuple[float, float, float, float] | None
    severity: Severity
    track_id: int | None = None
    reason: str = ""
    extras: dict = field(default_factory=dict)
    verified: bool = False
    demo: bool = False
    disclaimer: str = DISCLAIMER

    @property
    def key(self) -> AnomalyKey:
        return (self.camera_id, self.event_type, self.track_id)

    def as_record(self) -> dict:
        return {
            "event_type": self.event_type,
            "camera_id": self.camera_id,
            "timestamp": self.timestamp,
            "confidence": self.confidence,
            "bounding_box": self.bounding_box,
            "severity": self.severity,
        }


class AnomalyDetector(Protocol):
    name: str

    def update(
        self,
        packet: FramePacket,
        tracks: Sequence[Track],
        detections: Sequence[ObjectDetection],
    ) -> list[AnomalyDetection]:
        """Return currently active candidates. Confirmation happens upstream."""


class ConfirmationGate:
    """Require a live signal to persist, then suppress repeats during cooldown."""

    def __init__(self, confirm_seconds: float, cooldown_seconds: float) -> None:
        self.confirm_seconds = confirm_seconds
        self.cooldown_seconds = cooldown_seconds
        self._since: dict[AnomalyKey, float] = {}
        self._last_emit: dict[AnomalyKey, float] = {}

    def decide(self, key: AnomalyKey, timestamp: float, active: bool) -> bool:
        if not active:
            self._since.pop(key, None)
            return False
        started = self._since.setdefault(key, timestamp)
        if timestamp - started < self.confirm_seconds:
            return False
        last = self._last_emit.get(key)
        if last is not None and timestamp - last < self.cooldown_seconds:
            return False
        self._last_emit[key] = timestamp
        return True

    def clear_inactive(self, camera_id: str, active: set[AnomalyKey]) -> None:
        for key in list(self._since):
            if key[0] == camera_id and key not in active:
                self._since.pop(key, None)

    def reset(self, camera_id: str | None = None) -> None:
        if camera_id is None:
            self._since.clear()
            self._last_emit.clear()
            return
        for store in (self._since, self._last_emit):
            for key in [item for item in store if item[0] == camera_id]:
                store.pop(key, None)


@dataclass
class _CrowdObs:
    timestamp: float
    count: int
    occupancy: float
    centroid: Point | None
    mean_speed: float
    bbox: tuple[float, float, float, float] | None


class SuddenDispersalDetector:
    """Crowd occupancy collapses while remaining people move outward."""

    name = "sudden_dispersal"

    def __init__(self, thresholds: AnomalyThresholds) -> None:
        self.thresholds = thresholds
        self._history: dict[str, deque[_CrowdObs]] = defaultdict(
            lambda: deque(maxlen=120)
        )

    def update(
        self,
        packet: FramePacket,
        tracks: Sequence[Track],
        detections: Sequence[ObjectDetection],
    ) -> list[AnomalyDetection]:
        _ = detections
        people = [track for track in tracks if is_person(_class_name(track))]
        obs = _crowd_obs(packet.timestamp, people, self.thresholds.density_capacity)
        history = self._history[packet.camera_id]
        past = _lookup(history, packet.timestamp, self.thresholds.dispersal_window_seconds)
        history.append(obs)
        if past is None or len(history) < self.thresholds.min_history_frames:
            return []
        if past.count < self.thresholds.dispersal_min_people:
            return []
        drop = (past.count - obs.count) / max(1, past.count)
        if drop < self.thresholds.dispersal_drop_fraction:
            return []
        outward = _outward_speed(people, past.centroid)
        if outward < self.thresholds.dispersal_outward_speed and drop < 0.70:
            return []
        confidence = min(100.0, 45.0 + drop * 70.0 + min(outward, 0.5) * 40.0)
        return [
            AnomalyDetection(
                event_type=SUDDEN_CROWD_DISPERSAL,
                camera_id=packet.camera_id,
                timestamp=packet.timestamp,
                confidence=confidence,
                bounding_box=obs.bbox or past.bbox,
                severity="High",
                reason=f"count {past.count}→{obs.count} ({drop:.0%} drop), outward speed {outward:.2f}",
                extras={"drop_fraction": drop, "outward_speed": outward, "past_count": past.count, "count": obs.count},
            )
        ]


class UnusualMovementDetector:
    """Per-person run, heading jump, heading jitter, or long loiter."""

    name = "unusual_movement"

    def __init__(self, thresholds: AnomalyThresholds) -> None:
        self.thresholds = thresholds
        self._headings: dict[tuple[str, int], deque[float]] = defaultdict(lambda: deque(maxlen=12))

    def update(
        self,
        packet: FramePacket,
        tracks: Sequence[Track],
        detections: Sequence[ObjectDetection],
    ) -> list[AnomalyDetection]:
        _ = detections
        events: list[AnomalyDetection] = []
        for track in tracks:
            if not is_person(_class_name(track)):
                continue
            speed = _speed(track)
            heading = _heading(track)
            key = (packet.camera_id, int(track.track_id))
            reasons: list[str] = []
            if speed >= self.thresholds.run_speed:
                reasons.append(f"running ({speed:.2f})")
            stationary = float(getattr(track, "stationary_seconds", 0.0))
            if stationary >= self.thresholds.loiter_seconds:
                reasons.append(f"loitering ({stationary:.0f}s)")
            history = self._headings[key]
            if heading is not None:
                if history:
                    jump = angle_delta_deg(history[-1], heading)
                    if jump >= self.thresholds.heading_jump_deg and speed > 0.05:
                        reasons.append(f"sudden turn ({jump:.0f} deg)")
                history.append(heading)
                jitter = _heading_jitter(history)
                if len(history) >= 4 and jitter >= self.thresholds.heading_jitter_deg and speed > 0.08:
                    reasons.append(f"erratic heading ({jitter:.0f} deg)")
            if not reasons:
                continue
            confidence = min(100.0, 50.0 + speed * 80.0 + 8.0 * len(reasons))
            severity: Severity = "High" if speed >= self.thresholds.run_speed * 1.3 else "Medium"
            events.append(
                AnomalyDetection(
                    event_type=UNUSUAL_MOVEMENT,
                    camera_id=packet.camera_id,
                    timestamp=packet.timestamp,
                    confidence=confidence,
                    bounding_box=track.bbox,
                    severity=severity,
                    track_id=track.track_id,
                    reason="; ".join(reasons),
                    extras={"speed": speed, "reasons": reasons},
                )
            )
        return events


class RestrictedIntrusionDetector:
    """Person whose centroid stays inside a restricted or track polygon."""

    name = "restricted_intrusion"

    def __init__(self, thresholds: AnomalyThresholds, zones: ZoneRegistry) -> None:
        self.thresholds = thresholds
        self.zones = zones

    def update(
        self,
        packet: FramePacket,
        tracks: Sequence[Track],
        detections: Sequence[ObjectDetection],
    ) -> list[AnomalyDetection]:
        _ = detections
        zone = self.zones.get(packet.camera_id)
        events: list[AnomalyDetection] = []
        for track in tracks:
            if not is_person(_class_name(track)):
                continue
            point = subject_point(track) if isinstance(track, Track) else _centroid(track)
            on_track = any(point_in_polygon(point, poly) for poly in zone.track)
            restricted = any(point_in_polygon(point, poly) for poly in zone.restricted)
            if not (on_track or restricted):
                continue
            kind = "track" if on_track else "restricted"
            confidence = min(100.0, max(40.0, _confidence_pct(track)))
            events.append(
                AnomalyDetection(
                    event_type=RESTRICTED_INTRUSION,
                    camera_id=packet.camera_id,
                    timestamp=packet.timestamp,
                    confidence=confidence,
                    bounding_box=track.bbox,
                    severity="High",
                    track_id=track.track_id,
                    reason=f"person inside {kind} zone",
                    extras={"zone": kind},
                )
            )
        return events


class UnattendedObjectDetector:
    """Bag class, stationary long enough, with no person within the gap."""

    name = "unattended_object"

    def __init__(self, thresholds: AnomalyThresholds) -> None:
        self.thresholds = thresholds

    def update(
        self,
        packet: FramePacket,
        tracks: Sequence[Track],
        detections: Sequence[ObjectDetection],
    ) -> list[AnomalyDetection]:
        _ = detections
        people = [track for track in tracks if is_person(_class_name(track))]
        events: list[AnomalyDetection] = []
        for track in tracks:
            if not is_bag(_class_name(track)):
                continue
            stationary = float(getattr(track, "stationary_seconds", 0.0))
            if stationary < self.thresholds.unattended_seconds:
                continue
            nearest = min((_distance(track, person) for person in people), default=1.0)
            if nearest < self.thresholds.unattended_person_gap:
                continue
            confidence = min(100.0, 55.0 + min(stationary, 20.0) * 1.5)
            events.append(
                AnomalyDetection(
                    event_type=UNATTENDED_BAG,
                    camera_id=packet.camera_id,
                    timestamp=packet.timestamp,
                    confidence=confidence,
                    bounding_box=track.bbox,
                    severity="Medium",
                    track_id=track.track_id,
                    reason=(
                        f"{_class_name(track)} stationary {stationary:.0f}s, "
                        f"nearest person {nearest:.2f}"
                    ),
                    extras={"stationary_seconds": stationary, "person_gap": nearest},
                )
            )
        return events


class DensityChangeDetector:
    """Occupancy rises or falls faster than the configured delta over the window."""

    name = "density_change"

    def __init__(self, thresholds: AnomalyThresholds) -> None:
        self.thresholds = thresholds
        self._history: dict[str, deque[_CrowdObs]] = defaultdict(lambda: deque(maxlen=120))

    def update(
        self,
        packet: FramePacket,
        tracks: Sequence[Track],
        detections: Sequence[ObjectDetection],
    ) -> list[AnomalyDetection]:
        _ = detections
        people = [track for track in tracks if is_person(_class_name(track))]
        obs = _crowd_obs(packet.timestamp, people, self.thresholds.density_capacity)
        history = self._history[packet.camera_id]
        past = _lookup(history, packet.timestamp, self.thresholds.density_window_seconds)
        history.append(obs)
        if past is None or len(history) < self.thresholds.min_history_frames:
            return []
        if max(past.count, obs.count) < self.thresholds.density_min_people:
            return []
        delta = obs.occupancy - past.occupancy
        if abs(delta) < self.thresholds.density_delta:
            return []
        direction = "increase" if delta > 0 else "decrease"
        confidence = min(100.0, 40.0 + abs(delta) * 100.0)
        severity: Severity = "High" if abs(delta) >= self.thresholds.density_delta * 1.5 else "Medium"
        return [
            AnomalyDetection(
                event_type=ABNORMAL_DENSITY_CHANGE,
                camera_id=packet.camera_id,
                timestamp=packet.timestamp,
                confidence=confidence,
                bounding_box=obs.bbox or past.bbox,
                severity=severity,
                reason=f"occupancy {past.occupancy:.0%}→{obs.occupancy:.0%} ({direction})",
                extras={
                    "delta": delta,
                    "direction": direction,
                    "past_count": past.count,
                    "count": obs.count,
                },
            )
        ]


class AnomalyDetectionSystem:
    """Runs the enabled detectors, then applies confirmation and demo safety."""

    def __init__(
        self,
        *,
        thresholds: AnomalyThresholds | None = None,
        zones: ZoneRegistry | None = None,
        config: AIConfig | None = None,
        detectors: Sequence[AnomalyDetector] | None = None,
        demo: bool = False,
    ) -> None:
        self.thresholds = thresholds or (
            AnomalyThresholds.from_ai_config(config) if config is not None else AnomalyThresholds()
        )
        self.zones = zones or ZoneRegistry()
        self.demo = demo
        self.gate = ConfirmationGate(self.thresholds.confirm_seconds, self.thresholds.cooldown_seconds)
        self.detectors: list[AnomalyDetector] = list(detectors) if detectors is not None else [
            SuddenDispersalDetector(self.thresholds),
            UnusualMovementDetector(self.thresholds),
            RestrictedIntrusionDetector(self.thresholds, self.zones),
            UnattendedObjectDetector(self.thresholds),
            DensityChangeDetector(self.thresholds),
        ]

    def update(
        self,
        packet: FramePacket,
        tracks: Sequence[Track] | object,
        detections: Sequence[ObjectDetection] | None = None,
    ) -> list[AnomalyDetection]:
        usable = _usable_tracks(tracks, self.thresholds)
        boxes = list(detections or [])
        active: set[AnomalyKey] = set()
        published: list[AnomalyDetection] = []
        for detector in self.detectors:
            for candidate in detector.update(packet, usable, boxes):
                if candidate.confidence < self.thresholds.min_event_confidence:
                    continue
                active.add(candidate.key)
                if not self.gate.decide(candidate.key, packet.timestamp, True):
                    continue
                published.append(self._finalize(candidate))
        self.gate.clear_inactive(packet.camera_id, active)
        return published

    def reset(self, camera_id: str | None = None) -> None:
        self.gate.reset(camera_id)

    def mark_verified(self, detection: AnomalyDetection) -> AnomalyDetection:
        """Operator review only. Detectors and ``update()`` never call this."""
        if self.demo:
            return replace(detection, verified=False, demo=True)
        return replace(detection, verified=True, demo=False)

    def to_emergency_alerts(self, detections: Sequence[AnomalyDetection]) -> list[AlertCandidate]:
        """Refuse demo and unverified records. Does not POST or touch a sink."""
        if self.demo:
            return []
        alerts: list[AlertCandidate] = []
        for item in detections:
            if item.demo or not item.verified:
                continue
            alerts.append(
                AlertCandidate(
                    type=item.event_type,
                    severity=item.severity,
                    time=_clock(item.timestamp),
                    station="",
                    platform="",
                    camera=item.camera_id,
                    confidence=round(item.confidence, 1),
                    status="Active",
                    description=item.reason or item.event_type,
                )
            )
        return alerts

    def _finalize(self, candidate: AnomalyDetection) -> AnomalyDetection:
        return replace(
            candidate,
            verified=False,
            demo=self.demo,
            extras={**candidate.extras, "limitations": LIMITATIONS, "unverified": True},
        )


def default_system(*, demo: bool = False, config: AIConfig | None = None) -> AnomalyDetectionSystem:
    return AnomalyDetectionSystem(demo=demo, config=config)


def _usable_tracks(tracks: Sequence[Track] | object, thresholds: AnomalyThresholds) -> list[Track]:
    items: Iterable
    if hasattr(tracks, "tracks"):
        items = getattr(tracks, "tracks")
    else:
        items = tracks
    usable: list[Track] = []
    for item in items:
        if getattr(item, "occluded", False):
            continue
        if _hits(item) < thresholds.min_track_hits:
            continue
        if _confidence01(item) < thresholds.min_track_confidence:
            continue
        usable.append(item)
    return usable


def _class_name(track: object) -> str:
    return str(getattr(track, "class_name", "person"))


def _hits(track: object) -> int:
    return int(getattr(track, "hits", 1))


def _confidence01(track: object) -> float:
    value = float(getattr(track, "confidence", 0.9))
    return value / 100.0 if value > 1.0 else value


def _confidence_pct(track: object) -> float:
    return _confidence01(track) * 100.0


def _speed(track: object) -> float:
    velocity = getattr(track, "velocity", (0.0, 0.0))
    return distance((0.0, 0.0), (float(velocity[0]), float(velocity[1])))


def _heading(track: object) -> float | None:
    heading = getattr(track, "heading_deg", None)
    if heading is not None:
        return float(heading)
    velocity = getattr(track, "velocity", (0.0, 0.0))
    return heading_deg(float(velocity[0]), float(velocity[1]))


def _centroid(track: object) -> Point:
    point = getattr(track, "centroid", None)
    if point is not None:
        return (float(point[0]), float(point[1]))
    bbox = getattr(track, "bbox")
    return centroid(bbox)


def _distance(a: object, b: object) -> float:
    return distance(_centroid(a), _centroid(b))


def _union_bbox(tracks: Sequence[object]) -> tuple[float, float, float, float] | None:
    if not tracks:
        return None
    x1 = y1 = 1.0
    x2 = y2 = 0.0
    for track in tracks:
        x, y, w, h = track.bbox
        x1, y1 = min(x1, x), min(y1, y)
        x2, y2 = max(x2, x + w), max(y2, y + h)
    return (x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1))


def _crowd_obs(timestamp: float, people: Sequence[Track], capacity: int) -> _CrowdObs:
    count = len(people)
    occupancy = min(1.0, count / max(1, capacity))
    if people:
        cx = sum(_centroid(person)[0] for person in people) / count
        cy = sum(_centroid(person)[1] for person in people) / count
        center: Point | None = (cx, cy)
        speed = sum(_speed(person) for person in people) / count
    else:
        center = None
        speed = 0.0
    return _CrowdObs(
        timestamp=timestamp,
        count=count,
        occupancy=occupancy,
        centroid=center,
        mean_speed=speed,
        bbox=_union_bbox(people),
    )


def _lookup(history: deque[_CrowdObs], timestamp: float, window: float) -> _CrowdObs | None:
    if not history:
        return None
    target = timestamp - window
    past = history[0]
    for obs in history:
        if obs.timestamp >= target:
            return obs
        past = obs
    return past


def _outward_speed(people: Sequence[Track], origin: Point | None) -> float:
    if not people:
        return 0.0
    if origin is None:
        return sum(_speed(person) for person in people) / len(people)
    scores: list[float] = []
    for person in people:
        vx, vy = getattr(person, "velocity", (0.0, 0.0))
        dx = _centroid(person)[0] - origin[0]
        dy = _centroid(person)[1] - origin[1]
        norm = math.hypot(dx, dy) or 1e-6
        radial = (vx * dx + vy * dy) / norm
        scores.append(max(0.0, radial))
    return sum(scores) / len(scores)


def _heading_jitter(headings: Sequence[float]) -> float:
    if len(headings) < 3:
        return 0.0
    deltas = [angle_delta_deg(headings[i - 1], headings[i]) for i in range(1, len(headings))]
    return sum(deltas) / len(deltas)


def _clock(timestamp: float) -> str:
    from datetime import datetime, timezone

    if timestamp < 1_000_000_000:
        now = datetime.now()
    else:
        try:
            now = datetime.fromtimestamp(timestamp, tz=timezone.utc).astimezone()
        except (OSError, ValueError, OverflowError):
            now = datetime.now()
    return now.strftime("%I:%M %p").lstrip("0")


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Video anomaly detection (heuristic, unverified).")
    parser.add_argument("--demo", action="store_true", help="Run synthetic clips; never emits emergency alerts")
    args = parser.parse_args(argv)
    if not args.demo:
        parser.error("Pass --demo to run synthetic clips. Live emergency dispatch is not supported.")

    from .tracker import PersonTracker, ScriptedDetector, generate_sample_scene
    from .crowd_analysis import generate_sample_crowd_scene

    print("UNVERIFIED DEMO — detections are heuristic and will not dispatch emergency alerts.")
    system = AnomalyDetectionSystem(demo=True)
    images, schedule = generate_sample_scene(frames=40)
    tracker = PersonTracker(detector=ScriptedDetector(schedule), camera_id="CAM-01")
    for index, image in enumerate(images, start=1):
        packet = FramePacket(camera_id="CAM-01", image=image, timestamp=index / 10.0, frame_index=index)
        tracked = tracker.update(packet)
        for item in system.update(packet, tracked):
            print(item.as_record(), item.reason, "verified=", item.verified)
    crowd_images, crowd_schedule = generate_sample_crowd_scene(frames=60, people=10, surge_at=35)
    crowd_tracker = PersonTracker(detector=ScriptedDetector(crowd_schedule), camera_id="CAM-02")
    crowd_system = AnomalyDetectionSystem(demo=True)
    for index, image in enumerate(crowd_images, start=1):
        packet = FramePacket(camera_id="CAM-02", image=image, timestamp=index / 10.0, frame_index=index)
        tracked = crowd_tracker.update(packet)
        for item in crowd_system.update(packet, tracked):
            print(item.as_record(), item.reason)
    print(DISCLAIMER)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

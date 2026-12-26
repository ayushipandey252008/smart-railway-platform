"""Crowd metrics and risk from tracking history — not a stampede predictor.

Counts, regional density, growth, speed, heading, and pattern flags are
computed every frame. HIGH and CRITICAL require those signals to persist
across a time window. A single crowded frame is never labelled CRITICAL.

Limitations (always treat output as advisory):

- Counts follow the tracker. Occlusions, missed detections, and ID switches
  under- or over-count people.
- Density uses calibrated region *capacity* (people), not true people/m²,
  unless polygons are surveyed. Default zones are placeholders.
- Speed is in normalized frame units / second, not m/s. Camera angle and
  distance warp it.
- Heading spread is a 2D image-plane statistic; it is not 3D flow.
- Growth rate cannot see arrivals outside the camera FOV.
- CRITICAL is a heuristic coincidence of density + motion change over time.
  It is **not** a guaranteed stampede forecast and must not be used as one.
- Sample/demo clips are synthetic. They do not validate behaviour on live
  station CCTV.
"""

from __future__ import annotations

import math
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Iterable, Literal, Sequence

from .config import AIConfig
from .geometry import (
    Point,
    Polygon,
    angle_delta_deg,
    centroid,
    distance,
    heading_deg,
    point_in_polygon,
)
from .labels import is_person
from .tracker import TrackFrame, TrackedPerson
from .types import FramePacket, ObjectDetection, Track
from .zones import CameraZones, ZoneRegistry

RiskLevel = Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]
RISK_RANK = {"LOW": 0, "MEDIUM": 1, "HIGH": 2, "CRITICAL": 3}

DISCLAIMER = (
    "Heuristic risk from counts, density, speed, and heading over a time window. "
    "Not a stampede prediction; occlusions and camera geometry distort the numbers."
)

LIMITATIONS = (
    "Tracker misses and ID switches distort people_count.",
    "Region capacity is configured, not measured floor area.",
    "Speed/direction are image-plane units, not metres per second.",
    "HIGH/CRITICAL need a sustained window; one frame is never CRITICAL.",
    "No model here forecasts a stampede; labels are retrospective heuristics.",
)


@dataclass
class CrowdThresholds:
    """Measurable cut-offs. Occupancy is people / region capacity."""

    frame_capacity: int = 12
    platform_capacity: int = 10
    track_capacity: int = 4
    density_medium: float = 0.50
    density_high: float = 0.75
    density_critical: float = 0.90
    growth_medium: float = 0.8
    growth_high: float = 2.0
    growth_critical: float = 4.0
    speed_medium: float = 0.12
    speed_high: float = 0.25
    speed_critical: float = 0.40
    surge_ratio_medium: float = 1.8
    surge_ratio_high: float = 2.5
    surge_ratio_critical: float = 3.5
    divergence_high_deg: float = 55.0
    opposing_fraction_high: float = 0.35
    window_seconds: float = 2.0
    baseline_seconds: float = 6.0
    high_hold_seconds: float = 1.0
    critical_hold_seconds: float = 2.0
    min_people_for_flow: int = 4
    min_history_frames: int = 5
    history_maxlen: int = 120

    @classmethod
    def from_ai_config(cls, config: AIConfig) -> CrowdThresholds:
        occupancy_high = max(0.05, min(1.0, config.crowd_threshold / 100.0))
        return cls(
            frame_capacity=config.crowd_capacity,
            platform_capacity=max(1, config.crowd_capacity - 2),
            density_high=occupancy_high,
            density_critical=min(1.0, occupancy_high + 0.15),
            surge_ratio_high=config.panic_speed_factor,
            speed_high=config.run_speed * 0.7,
            speed_critical=config.run_speed,
        )


@dataclass
class CrowdRegion:
    name: str
    polygon: Polygon
    capacity: int


@dataclass
class RegionDensity:
    name: str
    people: int
    capacity: int
    occupancy: float
    areal_density: float


@dataclass
class CrowdSnapshot:
    camera_id: str
    frame_index: int
    timestamp: float
    people_count: int
    region_density: list[RegionDensity]
    growth_rate: float
    mean_speed: float
    mean_heading_deg: float | None
    heading_spread_deg: float
    speed_ratio: float
    patterns: list[str]
    risk: RiskLevel
    raw_risk: RiskLevel
    risk_score: float
    hold_seconds: float
    reasons: list[str]
    disclaimer: str = DISCLAIMER
    limitations: tuple[str, ...] = LIMITATIONS

    @property
    def occupancy(self) -> float:
        if not self.region_density:
            return 0.0
        return max(item.occupancy for item in self.region_density)


@dataclass
class _Obs:
    timestamp: float
    count: int
    mean_speed: float
    heading_spread: float
    occupancy: float
    score: float
    raw_risk: RiskLevel


class CrowdAnalyzer:
    """Stateful crowd analysis. Call update() once per frame with tracker output."""

    def __init__(
        self,
        *,
        thresholds: CrowdThresholds | None = None,
        regions: Sequence[CrowdRegion] | None = None,
        zones: ZoneRegistry | None = None,
        config: AIConfig | None = None,
    ) -> None:
        self.thresholds = thresholds or (
            CrowdThresholds.from_ai_config(config) if config is not None else CrowdThresholds()
        )
        self.zones = zones or ZoneRegistry()
        self._regions = list(regions) if regions is not None else None
        self._history: dict[str, deque[_Obs]] = defaultdict(
            lambda: deque(maxlen=self.thresholds.history_maxlen)
        )
        self._elevated_since: dict[str, float | None] = defaultdict(lambda: None)

    def regions_for(self, camera_id: str) -> list[CrowdRegion]:
        if self._regions is not None:
            return list(self._regions)
        zone = self.zones.get(camera_id)
        return default_regions(zone, self.thresholds)

    def update(
        self,
        packet: FramePacket,
        tracks: Sequence[Track | TrackedPerson] | TrackFrame,
    ) -> CrowdSnapshot:
        people = _visible_people(tracks)
        regions = self.regions_for(packet.camera_id)
        densities = [_region_density(people, region) for region in regions]
        occupancy = max((item.occupancy for item in densities), default=0.0)
        speeds = [_speed(person) for person in people]
        mean_speed = sum(speeds) / len(speeds) if speeds else 0.0
        headings = [_heading(person) for person in people]
        headings = [value for value in headings if value is not None]
        mean_heading = _circular_mean_deg(headings)
        spread = _circular_std_deg(headings)
        history = self._history[packet.camera_id]
        growth = _growth_rate(history, packet.timestamp, len(people), self.thresholds.window_seconds)
        baseline_speed = _baseline_speed(
            history,
            packet.timestamp,
            self.thresholds.window_seconds,
            self.thresholds.baseline_seconds,
        )
        speed_ratio = mean_speed / max(baseline_speed, 1e-4) if baseline_speed > 0 else 1.0
        freeze_then_surge = speed_ratio >= self.thresholds.surge_ratio_high and _recent_slow(
            history, packet.timestamp, self.thresholds
        )
        patterns = _patterns(
            people,
            mean_speed,
            speed_ratio,
            spread,
            headings,
            mean_heading,
            growth,
            occupancy,
            self.thresholds,
            freeze_then_surge=freeze_then_surge,
        )
        score, raw_risk, reasons = _score(
            occupancy,
            growth,
            mean_speed,
            speed_ratio,
            spread,
            len(people),
            patterns,
            self.thresholds,
        )
        published, hold, reasons = self._apply_hold(
            packet.camera_id,
            packet.timestamp,
            raw_risk,
            len(history),
            reasons,
        )
        history.append(
            _Obs(
                timestamp=packet.timestamp,
                count=len(people),
                mean_speed=mean_speed,
                heading_spread=spread,
                occupancy=occupancy,
                score=score,
                raw_risk=raw_risk,
            )
        )
        return CrowdSnapshot(
            camera_id=packet.camera_id,
            frame_index=packet.frame_index,
            timestamp=packet.timestamp,
            people_count=len(people),
            region_density=densities,
            growth_rate=growth,
            mean_speed=mean_speed,
            mean_heading_deg=mean_heading,
            heading_spread_deg=spread,
            speed_ratio=speed_ratio,
            patterns=patterns,
            risk=published,
            raw_risk=raw_risk,
            risk_score=score,
            hold_seconds=hold,
            reasons=reasons,
        )

    def reset(self, camera_id: str | None = None) -> None:
        if camera_id is None:
            self._history.clear()
            self._elevated_since.clear()
            return
        self._history.pop(camera_id, None)
        self._elevated_since.pop(camera_id, None)

    def _apply_hold(
        self,
        camera_id: str,
        timestamp: float,
        raw_risk: RiskLevel,
        history_len: int,
        reasons: list[str],
    ) -> tuple[RiskLevel, float, list[str]]:
        thr = self.thresholds
        if history_len + 1 < thr.min_history_frames:
            reasons = reasons + [
                f"only {history_len + 1} frames of history "
                f"(need {thr.min_history_frames}); risk capped at MEDIUM"
            ]
            capped = raw_risk if RISK_RANK[raw_risk] <= RISK_RANK["MEDIUM"] else "MEDIUM"
            self._elevated_since[camera_id] = timestamp if RISK_RANK[raw_risk] >= RISK_RANK["HIGH"] else None
            return capped, 0.0, reasons

        if RISK_RANK[raw_risk] >= RISK_RANK["HIGH"]:
            started = self._elevated_since[camera_id]
            if started is None:
                self._elevated_since[camera_id] = timestamp
                started = timestamp
            hold = max(0.0, timestamp - started)
        else:
            self._elevated_since[camera_id] = None
            hold = 0.0

        published = raw_risk
        if raw_risk == "CRITICAL" and hold < thr.critical_hold_seconds:
            published = "HIGH"
            reasons = reasons + [
                f"CRITICAL held {hold:.1f}s < {thr.critical_hold_seconds:.1f}s; publishing HIGH"
            ]
        if published == "HIGH" and hold < thr.high_hold_seconds:
            published = "MEDIUM"
            reasons = reasons + [
                f"HIGH held {hold:.1f}s < {thr.high_hold_seconds:.1f}s; publishing MEDIUM"
            ]
        if published == "CRITICAL":
            reasons = reasons + [
                "CRITICAL is a sustained heuristic, not a stampede forecast"
            ]
        return published, hold, reasons


def default_regions(zone: CameraZones, thresholds: CrowdThresholds) -> list[CrowdRegion]:
    platform = zone.platform[0] if zone.platform else ((0.0, 0.28), (1.0, 0.28), (1.0, 0.62), (0.0, 0.62))
    track = zone.track[0] if zone.track else ((0.0, 0.62), (1.0, 0.62), (1.0, 1.0), (0.0, 1.0))
    return [
        CrowdRegion("frame", ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)), thresholds.frame_capacity),
        CrowdRegion("platform", platform, thresholds.platform_capacity),
        CrowdRegion("track", track, thresholds.track_capacity),
    ]


def _visible_people(tracks: Sequence[Track | TrackedPerson] | TrackFrame) -> list[Track | TrackedPerson]:
    items: Iterable[Track | TrackedPerson]
    if isinstance(tracks, TrackFrame):
        items = tracks.tracks
    else:
        items = tracks
    visible: list[Track | TrackedPerson] = []
    for item in items:
        if getattr(item, "occluded", False):
            continue
        class_name = getattr(item, "class_name", "person")
        if not is_person(class_name):
            continue
        visible.append(item)
    return visible


def _speed(person: Track | TrackedPerson) -> float:
    vx, vy = person.velocity
    return distance((0.0, 0.0), (vx, vy))


def _heading(person: Track | TrackedPerson) -> float | None:
    heading = getattr(person, "heading_deg", None)
    if heading is not None:
        return heading
    return heading_deg(*person.velocity)


def _centroid(person: Track | TrackedPerson) -> Point:
    if isinstance(person, TrackedPerson):
        return person.centroid
    return person.centroid if person.centroid else centroid(person.bbox)


def _region_density(people: Sequence[Track | TrackedPerson], region: CrowdRegion) -> RegionDensity:
    count = sum(1 for person in people if point_in_polygon(_centroid(person), region.polygon))
    occupancy = min(1.0, count / max(1, region.capacity))
    area = max(_polygon_area(region.polygon), 1e-6)
    return RegionDensity(
        name=region.name,
        people=count,
        capacity=region.capacity,
        occupancy=occupancy,
        areal_density=count / area,
    )


def _polygon_area(polygon: Polygon) -> float:
    if len(polygon) < 3:
        return 0.0
    area = 0.0
    for index, (x1, y1) in enumerate(polygon):
        x2, y2 = polygon[(index + 1) % len(polygon)]
        area += x1 * y2 - x2 * y1
    return abs(area) / 2.0


def _growth_rate(history: deque[_Obs], timestamp: float, count: int, window: float) -> float:
    if not history:
        return 0.0
    target = timestamp - window
    past = history[0]
    for obs in history:
        if obs.timestamp >= target:
            past = obs
            break
        past = obs
    dt = timestamp - past.timestamp
    if dt <= 1e-6:
        return 0.0
    return (count - past.count) / dt


def _baseline_speed(history: deque[_Obs], timestamp: float, window: float, baseline: float) -> float:
    samples = [
        obs.mean_speed
        for obs in history
        if timestamp - baseline <= obs.timestamp <= timestamp - window
    ]
    if not samples:
        samples = [obs.mean_speed for obs in history if obs.timestamp < timestamp - window / 2]
    if not samples:
        return 0.0
    return sum(samples) / len(samples)


def _patterns(
    people: Sequence[Track | TrackedPerson],
    mean_speed: float,
    speed_ratio: float,
    spread: float,
    headings: list[float],
    mean_heading: float | None,
    growth: float,
    occupancy: float,
    thr: CrowdThresholds,
    freeze_then_surge: bool = False,
) -> list[str]:
    flags: list[str] = []
    n = len(people)
    if occupancy >= thr.density_high:
        flags.append("overcapacity")
    if growth >= thr.growth_high:
        flags.append("rapid_growth")
    if mean_speed >= thr.speed_high:
        flags.append("high_speed")
    if speed_ratio >= thr.surge_ratio_high and n >= thr.min_people_for_flow:
        flags.append("motion_surge")
    if spread >= thr.divergence_high_deg and n >= thr.min_people_for_flow and mean_speed >= thr.speed_medium:
        flags.append("scatter")
    if mean_heading is not None and n >= thr.min_people_for_flow:
        opposing = sum(1 for heading in headings if angle_delta_deg(heading, mean_heading) >= 90.0)
        if opposing / n >= thr.opposing_fraction_high:
            flags.append("opposing_flow")
    if n >= 2 and mean_speed < thr.speed_medium * 0.5 and growth >= thr.growth_medium:
        flags.append("gathering")
    if freeze_then_surge:
        flags.append("freeze_then_surge")
    return flags


def _score(
    occupancy: float,
    growth: float,
    mean_speed: float,
    speed_ratio: float,
    spread: float,
    people: int,
    patterns: list[str],
    thr: CrowdThresholds,
) -> tuple[float, RiskLevel, list[str]]:
    density_term = min(1.0, occupancy / max(thr.density_critical, 1e-6)) * 40.0
    growth_term = min(1.0, max(0.0, growth) / max(thr.growth_critical, 1e-6)) * 15.0
    surge_term = min(1.0, max(0.0, speed_ratio - 1.0) / max(thr.surge_ratio_critical - 1.0, 1e-6)) * 20.0
    speed_term = min(1.0, mean_speed / max(thr.speed_critical, 1e-6)) * 15.0
    spread_term = 0.0
    if people >= thr.min_people_for_flow:
        spread_term = min(1.0, spread / 90.0) * 10.0
    score = min(100.0, density_term + growth_term + surge_term + speed_term + spread_term)
    reasons = [
        f"occupancy={occupancy:.2f}",
        f"growth={growth:.2f} people/s",
        f"speed={mean_speed:.3f} (x{speed_ratio:.2f} baseline)",
        f"heading_spread={spread:.0f} deg",
        f"people={people}",
    ]
    if patterns:
        reasons.append("patterns=" + ",".join(patterns))

    raw: RiskLevel = "LOW"
    if score >= 25 or occupancy >= thr.density_medium or growth >= thr.growth_medium:
        raw = "MEDIUM"
    if (
        score >= 50
        or occupancy >= thr.density_high
        or (speed_ratio >= thr.surge_ratio_high and people >= thr.min_people_for_flow)
        or growth >= thr.growth_high
    ):
        raw = "HIGH"
    disordered = "scatter" in patterns or "opposing_flow" in patterns or "freeze_then_surge" in patterns
    critical_motion = (
        speed_ratio >= thr.surge_ratio_high
        or (mean_speed >= thr.speed_high and disordered)
        or (occupancy >= thr.density_critical and disordered)
    )
    if occupancy >= thr.density_critical and people >= thr.min_people_for_flow and critical_motion:
        raw = "CRITICAL"
        score = max(score, 80.0)
        reasons.append("CRITICAL needs density + motion change + time hold")
    return score, raw, reasons


def _circular_mean_deg(degrees: list[float]) -> float | None:
    if not degrees:
        return None
    radians = [math.radians(value) for value in degrees]
    mean_c = sum(math.cos(angle) for angle in radians) / len(radians)
    mean_s = sum(math.sin(angle) for angle in radians) / len(radians)
    if math.hypot(mean_c, mean_s) < 1e-9:
        return None
    return (math.degrees(math.atan2(mean_s, mean_c)) + 360.0) % 360.0


def _circular_std_deg(degrees: list[float]) -> float:
    if len(degrees) < 2:
        return 0.0
    radians = [math.radians(value) for value in degrees]
    mean_c = sum(math.cos(angle) for angle in radians) / len(radians)
    mean_s = sum(math.sin(angle) for angle in radians) / len(radians)
    radius = min(1.0, math.hypot(mean_c, mean_s))
    if radius <= 1e-9:
        return 180.0
    return math.degrees(math.sqrt(max(0.0, -2.0 * math.log(radius))))


def _recent_slow(history: deque[_Obs], timestamp: float, thr: CrowdThresholds) -> bool:
    window = [obs for obs in history if timestamp - thr.window_seconds <= obs.timestamp < timestamp]
    if len(window) < 3:
        return False
    return all(obs.mean_speed < thr.speed_medium * 0.5 for obs in window)


def generate_sample_crowd_scene(
    *,
    frames: int = 80,
    size: tuple[int, int] = (320, 240),
    people: int = 12,
    surge_at: int = 40,
) -> tuple[list, list[list[ObjectDetection]]]:
    """Synthetic platform crowd that gathers, then surges. Not real CCTV."""
    import numpy as np

    from .tracker import _draw_blob, _person_box

    width, height = size
    images: list = []
    schedule: list[list[ObjectDetection]] = []
    columns = max(1, int(math.ceil(math.sqrt(people))))
    for index in range(frames):
        surge = max(0.0, (index - surge_at) / max(1, frames - surge_at))
        detections: list[ObjectDetection] = []
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        frame[:] = (28, 32, 44)
        frame[int(0.62 * height) :, :] = (42, 38, 36)
        for n in range(people):
            row, col = divmod(n, columns)
            cx = 0.12 + col * (0.76 / max(1, columns - 1))
            cy = 0.36 + row * 0.10
            if index >= surge_at:
                cx = min(0.92, cx + 0.35 * surge + (0.02 if n % 2 else -0.01))
                cy = min(0.70, cy + 0.08 * surge)
            box = _person_box(cx, cy, w=0.07, h=0.18)
            detections.append(ObjectDetection("person", 0.90, box, class_id=0))
            _draw_blob(frame, box, (70 + (n * 17) % 140, 110, 220 - (n * 11) % 80))
        schedule.append(detections)
        images.append(frame)
    return images, schedule


def main(argv: list[str] | None = None) -> int:
    import argparse
    from pathlib import Path

    from .tracker import PersonTracker, ScriptedDetector, annotate_frame

    parser = argparse.ArgumentParser(description="Crowd analysis over tracking (not a stampede predictor).")
    parser.append_argument("--demo", action="store_true", help="Run the synthetic crowd clip")
    parser.add_argument("--preview-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    if not args.demo:
        parser.error("Provide --demo")

    images, schedule = generate_sample_crowd_scene()
    tracker = PersonTracker(detector=ScriptedDetector(schedule), camera_id="CAM-01")
    analyzer = CrowdAnalyzer()
    preview = args.preview_dir or Path("ai/models/person_detection/crowd_previews")
    preview.mkdir(parents=True, exist_ok=True)
    last = None
    for index, image in enumerate(images, start=1):
        packet = FramePacket(
            camera_id="CAM-01",
            image=image,
            timestamp=index / 10.0,
            frame_index=index,
            width=320,
            height=240,
        )
        tracked = tracker.update(packet)
        last = analyzer.update(packet, tracked)
        if index in {1, 20, 45, 80}:
            annotated = annotate_frame(image, tracked.tracks, width=320, height=240)
            from .tracker import _save_preview

            _save_preview(preview / f"crowd_{index:03d}.jpg", annotated)
            print(
                f"frame={index} people={last.people_count} risk={last.risk} "
                f"raw={last.raw_risk} growth={last.growth_rate:.2f} "
                f"speed={last.mean_speed:.3f} patterns={last.patterns}"
            )
    assert last is not None
    print(last.disclaimer)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

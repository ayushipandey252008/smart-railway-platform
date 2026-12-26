"""Crowd panic and stampede-risk from density, speed spike, and heading spread."""

from __future__ import annotations

import math
from collections import defaultdict, deque

from ..config import AIConfig
from ..geometry import distance
from ..labels import CROWD_PANIC, STAMPEDE_RISK, is_person
from ..types import Event, FramePacket, ObjectDetection, Track
from ..zones import ZoneRegistry


class PanicAnalyzer:
    name = "panic"

    def __init__(self, config: AIConfig | None = None, zones: ZoneRegistry | None = None) -> None:
        self.config = config or AIConfig()
        self.zones = zones or ZoneRegistry()
        self._speed_history: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=20))

    def analyze(
        self,
        packet: FramePacket,
        tracks: list[Track],
        detections: list[ObjectDetection],
    ) -> list[Event]:
        _ = detections
        people = [t for t in tracks if is_person(t.class_name)]
        if len(people) < self.config.panic_min_people:
            if people:
                mean_speed = sum(distance((0.0, 0.0), t.velocity) for t in people) / len(people)
                self._speed_history[packet.camera_id].append(mean_speed)
            return []

        speeds = [distance((0.0, 0.0), t.velocity) for t in people]
        mean_speed = sum(speeds) / len(speeds)
        history = self._speed_history[packet.camera_id]
        baseline = (sum(history) / len(history)) if history else mean_speed
        history.append(mean_speed)

        headings = [t.heading_deg for t in people if t.heading_deg is not None]
        divergence = _circular_std(headings) if len(headings) >= 3 else 0.0
        occupancy = min(100.0, 100.0 * len(people) / max(1, self.config.crowd_capacity))
        speed_ratio = mean_speed / max(baseline, 1e-6)
        stampede_score = min(
            100.0,
            0.4 * occupancy + 0.35 * min(100.0, speed_ratio * 25.0) + 0.25 * min(100.0, divergence),
        )

        events: list[Event] = []
        person_conf = max((t.confidence for t in people), default=0.9) * 100.0
        sudden = speed_ratio >= self.config.panic_speed_factor and mean_speed >= 0.12
        # history already includes this frame; stampede needs a prior baseline.
        has_prior_frame = len(history) >= 2
        if sudden and has_prior_frame:
            events.append(
                Event(
                    type=CROWD_PANIC,
                    severity="High",
                    confidence=person_conf,
                    camera_id=packet.camera_id,
                    description=(
                        f"Crowd panic indicators: {len(people)} people, "
                        f"speed {speed_ratio:.1f}x baseline, heading spread {divergence:.0f}."
                    ),
                    extras={
                        "count": len(people),
                        "mean_speed": mean_speed,
                        "speed_ratio": speed_ratio,
                        "divergence": divergence,
                    },
                )
            )
        if (
            has_prior_frame
            and (sudden or speed_ratio >= 1.5)
            and stampede_score >= self.config.stampede_score
            and occupancy >= self.config.crowd_threshold
        ):
            events.append(
                Event(
                    type=STAMPEDE_RISK,
                    severity="High",
                    confidence=max(stampede_score, person_conf),
                    camera_id=packet.camera_id,
                    description=(
                        f"Stampede risk score {stampede_score:.0f} "
                        f"with occupancy {occupancy:.0f}% and speed ratio {speed_ratio:.1f}x. "
                        "Heuristic only — not an emergency dispatch."
                    ),
                    extras={"score": stampede_score, "occupancy": occupancy, "count": len(people)},
                )
            )
        return events


def _circular_std(degrees: list[float]) -> float:
    if not degrees:
        return 0.0
    radians = [math.radians(d) for d in degrees]
    mean_c = sum(math.cos(a) for a in radians) / len(radians)
    mean_s = sum(math.sin(a) for a in radians) / len(radians)
    r = min(1.0, math.hypot(mean_c, mean_s))
    if r <= 1e-9:
        return 180.0
    return math.degrees(math.sqrt(max(0.0, -2.0 * math.log(r))))

from __future__ import annotations

import math

from ai.anomaly_detection import (
    DISCLAIMER,
    LIMITATIONS,
    AnomalyDetectionSystem,
    AnomalyThresholds,
    DensityChangeDetector,
    RestrictedIntrusionDetector,
    SuddenDispersalDetector,
    UnattendedObjectDetector,
    UnusualMovementDetector,
)
from ai.geometry import heading_deg
from ai.labels import (
    ABNORMAL_DENSITY_CHANGE,
    RESTRICTED_INTRUSION,
    SUDDEN_CROWD_DISPERSAL,
    UNATTENDED_BAG,
    UNUSUAL_MOVEMENT,
)
from ai.tracker import PersonTracker, ScriptedDetector, generate_sample_scene
from ai.types import FramePacket, Track
from ai.zones import CameraZones, ZoneRegistry


REQUIRED_FIELDS = ("event_type", "camera_id", "timestamp", "confidence", "bounding_box", "severity")


def _packet(frame_index: int, camera_id: str = "CAM-01", fps: float = 10.0, **kwargs) -> FramePacket:
    base = dict(
        camera_id=camera_id,
        timestamp=frame_index / fps,
        frame_index=frame_index,
        width=320,
        height=240,
    )
    base.update(kwargs)
    return FramePacket(**base)


def _person(
    track_id: int,
    x: float,
    y: float,
    vx: float = 0.0,
    vy: float = 0.0,
    *,
    hits: int = 6,
    occluded: bool = False,
    class_name: str = "person",
    stationary: float = 0.0,
    confidence: float = 0.92,
) -> Track:
    return Track(
        track_id=track_id,
        class_name=class_name,
        confidence=confidence,
        bbox=(x - 0.04, y - 0.10, 0.08, 0.20),
        centroid=(x, y),
        velocity=(vx, vy),
        heading_deg=heading_deg(vx, vy),
        occluded=occluded,
        hits=hits,
        age=hits,
        stationary_seconds=stationary,
    )


def _run(
    system: AnomalyDetectionSystem,
    frames: list[list[Track]],
    *,
    camera_id: str = "CAM-01",
    start: int = 1,
):
    published = []
    for offset, tracks in enumerate(frames):
        published.append(system.update(_packet(start + offset, camera_id=camera_id), tracks))
    return published, start + len(frames)


def _types(batches) -> list[str]:
    return [item.event_type for batch in batches for item in batch]


def test_record_contract_and_unverified_demo_refuses_emergency_alerts():
    thresholds = AnomalyThresholds(confirm_seconds=0.0, min_history_frames=1, min_track_hits=1)
    system = AnomalyDetectionSystem(thresholds=thresholds, demo=True)
    tracks = [_person(1, 0.40, 0.80, hits=6)]
    detections = system.update(_packet(1), tracks)
    assert detections
    record = detections[0].as_record()
    assert tuple(record) == REQUIRED_FIELDS
    assert detections[0].verified is False
    assert detections[0].demo is True
    assert detections[0].disclaimer == DISCLAIMER
    assert system.to_emergency_alerts(detections) == []
    verified = system.mark_verified(detections[0])
    assert verified.verified is False
    assert LIMITATIONS


def test_sample_crossing_video_is_not_an_emergency():
    images, schedule = generate_sample_scene(frames=40, size=(320, 240))
    tracker = PersonTracker(detector=ScriptedDetector(schedule), camera_id="CAM-01")
    system = AnomalyDetectionSystem(demo=True)
    found = []
    for index, image in enumerate(images, start=1):
        packet = _packet(index, image=image)
        tracked = tracker.update(packet)
        found.extend(system.update(packet, tracked))
    assert SUDDEN_CROWD_DISPERSAL not in {item.event_type for item in found}
    assert system.to_emergency_alerts(found) == []
    assert all(item.verified is False for item in found)


def test_single_frame_does_not_publish_any_anomaly():
    thresholds = AnomalyThresholds(confirm_seconds=0.6, min_history_frames=5)
    system = AnomalyDetectionSystem(thresholds=thresholds)
    crowd = [_person(i, 0.12 + i * 0.10, 0.80, 0.40, 0.0) for i in range(8)]
    crowd.append(_person(20, 0.70, 0.40, 0.0, 0.0, class_name="suitcase", stationary=20.0))
    first = system.update(_packet(1), crowd)
    assert first == []


def test_sudden_dispersal_needs_drop_motion_and_hold():
    thresholds = AnomalyThresholds(
        confirm_seconds=0.5,
        cooldown_seconds=20.0,
        min_history_frames=5,
        dispersal_min_people=6,
        dispersal_drop_fraction=0.40,
        dispersal_window_seconds=2.0,
        density_delta=1.1,
        run_speed=2.0,
    )
    system = AnomalyDetectionSystem(
        thresholds=thresholds,
        detectors=[SuddenDispersalDetector(thresholds), DensityChangeDetector(thresholds)],
    )
    clustered = [[_person(i, 0.20 + i * 0.07, 0.45) for i in range(8)] for _ in range(25)]
    sparse = [
        _person(0, 0.12, 0.45, -0.35, 0.0),
        _person(7, 0.88, 0.45, 0.35, 0.0),
    ]
    early, nxt = _run(system, clustered + [sparse])
    assert SUDDEN_CROWD_DISPERSAL not in _types(early)
    held, _ = _run(system, [sparse for _ in range(8)], start=nxt)
    types = _types(held)
    assert SUDDEN_CROWD_DISPERSAL in types
    event = next(item for batch in held for item in batch if item.event_type == SUDDEN_CROWD_DISPERSAL)
    assert event.severity == "High"
    assert event.bounding_box is not None
    assert event.confidence >= 40
    assert event.verified is False


def test_unusual_movement_confirms_running_and_erratic_heading():
    thresholds = AnomalyThresholds(confirm_seconds=0.4, cooldown_seconds=20.0, run_speed=0.30)
    runner = AnomalyDetectionSystem(thresholds=thresholds, detectors=[UnusualMovementDetector(thresholds)])
    slow = [_person(1, 0.40, 0.40, 0.04, 0.0)]
    calm, nxt = _run(runner, [slow for _ in range(8)])
    assert _types(calm) == []
    fast = [_person(1, 0.40, 0.40, 0.42, 0.0)]
    one, nxt = _run(runner, [fast], start=nxt)
    assert one == [[]]
    later, _ = _run(runner, [fast for _ in range(8)], start=nxt)
    assert UNUSUAL_MOVEMENT in _types(later)

    jitter_thr = AnomalyThresholds(confirm_seconds=0.3, run_speed=2.0, heading_jitter_deg=40.0)
    jitter = AnomalyDetectionSystem(thresholds=jitter_thr, detectors=[UnusualMovementDetector(jitter_thr)])
    headings = [0.0, 80.0, 160.0, 240.0, 20.0, 100.0, 200.0, 10.0]
    frames = []
    for deg in headings:
        rad = math.radians(deg)
        frames.append([_person(3, 0.40, 0.42, 0.18 * math.cos(rad), 0.18 * math.sin(rad))])
    types = _types(_run(jitter, frames)[0])
    assert UNUSUAL_MOVEMENT in types


def test_restricted_intrusion_ignores_platform_and_needs_hold():
    zones = ZoneRegistry()
    zones.register(
        CameraZones(
            camera_id="CAM-09",
            track=((0.0, 0.80), (1.0, 0.80), (1.0, 1.0), (0.0, 1.0)),
            restricted=((0.0, 0.30), (0.18, 0.30), (0.18, 0.55), (0.0, 0.55)),
            platform=((0.20, 0.30), (1.0, 0.30), (1.0, 0.70), (0.20, 0.70)),
        )
    )
    thresholds = AnomalyThresholds(confirm_seconds=0.5, cooldown_seconds=20.0)
    system = AnomalyDetectionSystem(
        thresholds=thresholds,
        zones=zones,
        detectors=[RestrictedIntrusionDetector(thresholds, zones)],
    )
    platform = [_person(1, 0.50, 0.45)]
    quiet, nxt = _run(system, [platform for _ in range(12)], camera_id="CAM-09")
    assert _types(quiet) == []
    restricted = [_person(2, 0.08, 0.40)]
    first, nxt = _run(system, [restricted], camera_id="CAM-09", start=nxt)
    assert first == [[]]
    held, _ = _run(system, [restricted for _ in range(10)], camera_id="CAM-09", start=nxt)
    assert RESTRICTED_INTRUSION in _types(held)
    event = next(item for batch in held for item in batch if item.event_type == RESTRICTED_INTRUSION)
    assert event.bounding_box is not None
    assert event.severity == "High"
    assert event.extras["zone"] == "restricted"


def test_unattended_object_requires_time_gap_and_confirmation():
    thresholds = AnomalyThresholds(confirm_seconds=0.4, unattended_seconds=8.0, unattended_person_gap=0.18)
    system = AnomalyDetectionSystem(thresholds=thresholds, detectors=[UnattendedObjectDetector(thresholds)])
    bag = _person(4, 0.62, 0.45, class_name="suitcase", stationary=9.0)
    owner = _person(5, 0.63, 0.44)
    watched, nxt = _run(system, [[bag, owner] for _ in range(10)])
    assert _types(watched) == []
    lone, nxt = _run(system, [[bag] for _ in range(2)], start=nxt)
    assert UNATTENDED_BAG not in _types(lone)
    found, _ = _run(system, [[bag] for _ in range(8)], start=nxt)
    assert UNATTENDED_BAG in _types(found)
    event = next(item for batch in found for item in batch if item.event_type == UNATTENDED_BAG)
    assert event.severity == "Medium"
    assert event.bounding_box is not None


def test_density_change_is_temporal_not_a_single_spike():
    thresholds = AnomalyThresholds(
        confirm_seconds=0.5,
        cooldown_seconds=20.0,
        density_delta=0.25,
        density_min_people=4,
        density_capacity=10,
        dispersal_min_people=50,
        run_speed=2.0,
    )
    system = AnomalyDetectionSystem(thresholds=thresholds)
    quiet = [_person(i, 0.20 + i * 0.12, 0.42) for i in range(2)]
    dense = [_person(i, 0.12 + i * 0.09, 0.42) for i in range(8)]
    early, nxt = _run(system, [quiet for _ in range(20)] + [dense])
    assert ABNORMAL_DENSITY_CHANGE not in _types(early)
    later, _ = _run(system, [dense for _ in range(8)], start=nxt)
    assert ABNORMAL_DENSITY_CHANGE in _types(later)


def test_occluded_and_low_hit_tracks_are_ignored():
    thresholds = AnomalyThresholds(confirm_seconds=0.0, min_track_hits=3, min_history_frames=1)
    system = AnomalyDetectionSystem(
        thresholds=thresholds,
        detectors=[RestrictedIntrusionDetector(thresholds, ZoneRegistry())],
    )
    occluded = [_person(1, 0.40, 0.85, occluded=True, hits=8)]
    newborn = [_person(2, 0.40, 0.85, hits=1)]
    assert system.update(_packet(1), occluded) == []
    assert system.update(_packet(2), newborn) == []


def test_production_alerts_still_require_human_verification():
    thresholds = AnomalyThresholds(confirm_seconds=0.0, min_history_frames=1, min_track_hits=1)
    system = AnomalyDetectionSystem(thresholds=thresholds, demo=False)
    detections = system.update(_packet(1), [_person(1, 0.40, 0.80)])
    assert detections
    assert detections[0].verified is False
    assert system.to_emergency_alerts(detections) == []
    reviewed = system.mark_verified(detections[0])
    alerts = system.to_emergency_alerts([reviewed])
    assert len(alerts) == 1
    assert alerts[0].camera == "CAM-01"
    assert alerts[0].type == RESTRICTED_INTRUSION

from __future__ import annotations

from pathlib import Path

from ai.crowd_analysis import (
    DISCLAIMER,
    LIMITATIONS,
    CrowdAnalyzer,
    CrowdRegion,
    CrowdThresholds,
    generate_sample_crowd_scene,
)
from ai.geometry import heading_deg
from ai.tracker import PersonTracker, ScriptedDetector, generate_sample_scene
from ai.types import FramePacket, Track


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
    occluded: bool = False,
    class_name: str = "person",
) -> Track:
    return Track(
        track_id=track_id,
        class_name=class_name,
        confidence=0.92,
        bbox=(x - 0.04, y - 0.10, 0.08, 0.20),
        centroid=(x, y),
        velocity=(vx, vy),
        heading_deg=heading_deg(vx, vy),
        occluded=occluded,
        hits=4,
        age=4,
    )


def _run(analyzer: CrowdAnalyzer, tracks_by_frame: list[list[Track]], *, camera_id: str = "CAM-01") -> list:
    snapshots = []
    for index, tracks in enumerate(tracks_by_frame, start=1):
        snapshots.append(analyzer.update(_packet(index, camera_id=camera_id), tracks))
    return snapshots


def test_two_person_sample_video_stays_low():
    images, schedule = generate_sample_scene(frames=40, size=(320, 240))
    tracker = PersonTracker(detector=ScriptedDetector(schedule), camera_id="CAM-01")
    analyzer = CrowdAnalyzer()
    snapshots = []
    for index, image in enumerate(images, start=1):
        packet = _packet(index, image=image)
        tracked = tracker.update(packet)
        snapshots.append(analyzer.update(packet, tracked))
    counts = [snap.people_count for snap in snapshots]
    assert max(counts) <= 2
    assert snapshots[0].people_count >= 1
    assert all(snap.risk in {"LOW", "MEDIUM"} for snap in snapshots)
    assert snapshots[0].risk != "CRITICAL"
    assert snapshots[0].disclaimer == DISCLAIMER
    assert snapshots[-1].mean_speed >= 0.0
    assert any(item.name == "platform" for item in snapshots[-1].region_density)


def test_sample_crowd_video_never_critical_on_first_frames(tmp_path: Path):
    images, schedule = generate_sample_crowd_scene(frames=80, people=12, surge_at=40)
    tracker = PersonTracker(detector=ScriptedDetector(schedule), camera_id="CAM-02")
    analyzer = CrowdAnalyzer(thresholds=CrowdThresholds(frame_capacity=12, platform_capacity=12))
    snapshots = []
    for index, image in enumerate(images, start=1):
        packet = _packet(index, camera_id="CAM-02", image=image)
        tracked = tracker.update(packet)
        snapshots.append(analyzer.update(packet, tracked))
    warmup = snapshots[: CrowdThresholds().min_history_frames]
    assert all(snap.risk != "CRITICAL" for snap in warmup)
    assert snapshots[0].risk != "CRITICAL"
    assert max(snap.people_count for snap in snapshots) >= 8
    late = snapshots[-1]
    assert late.growth_rate == late.growth_rate
    assert late.disclaimer == DISCLAIMER
    preview = tmp_path / "crowd.jpg"
    from PIL import Image
    import numpy as np

    rgb = np.asarray(images[-1])[:, :, ::-1]
    Image.fromarray(rgb).save(preview, quality=85)
    assert preview.stat().st_size > 0


def test_single_crowded_frame_is_not_critical():
    analyzer = CrowdAnalyzer()
    crowd = [_person(i, 0.15 + (i % 6) * 0.12, 0.40 + (i // 6) * 0.08, 0.45, 0.0) for i in range(12)]
    snap = analyzer.update(_packet(1), crowd)
    assert snap.people_count == 12
    assert snap.occupancy >= 0.9
    assert snap.risk != "CRITICAL"
    assert snap.risk in {"LOW", "MEDIUM"}
    assert "frames of history" in " ".join(snap.reasons)


def test_people_count_skips_occluded_and_bags():
    analyzer = CrowdAnalyzer()
    tracks = [
        _person(1, 0.30, 0.40, 0.05, 0.0),
        _person(2, 0.50, 0.40, 0.05, 0.0, occluded=True),
        _person(3, 0.70, 0.40, 0.0, 0.0, class_name="suitcase"),
    ]
    snap = analyzer.update(_packet(1), tracks)
    assert snap.people_count == 1


def test_region_density_platform_versus_track():
    analyzer = CrowdAnalyzer()
    tracks = [
        _person(1, 0.20, 0.40),
        _person(2, 0.40, 0.45),
        _person(3, 0.60, 0.50),
        _person(4, 0.30, 0.80),
        _person(5, 0.70, 0.85),
    ]
    snap = analyzer.update(_packet(1), tracks)
    by_name = {item.name: item for item in snap.region_density}
    assert by_name["platform"].people == 3
    assert by_name["track"].people == 2
    assert by_name["frame"].people == 5
    assert by_name["track"].occupancy == 2 / CrowdThresholds().track_capacity
    assert by_name["platform"].areal_density > 0


def test_custom_regions_override_defaults():
    left = CrowdRegion("left", ((0.0, 0.0), (0.5, 0.0), (0.5, 1.0), (0.0, 1.0)), capacity=4)
    right = CrowdRegion("right", ((0.5, 0.0), (1.0, 0.0), (1.0, 1.0), (0.5, 1.0)), capacity=4)
    analyzer = CrowdAnalyzer(regions=[left, right])
    tracks = [_person(1, 0.20, 0.50), _person(2, 0.80, 0.50), _person(3, 0.75, 0.40)]
    snap = analyzer.update(_packet(1), tracks)
    by_name = {item.name: item for item in snap.region_density}
    assert by_name["left"].people == 1
    assert by_name["right"].people == 2
    assert "platform" not in by_name


def test_growth_rate_from_temporal_window():
    analyzer = CrowdAnalyzer()
    snapshots = []
    for index in range(1, 26):
        n = 2 if index <= 5 else 8
        tracks = [_person(i, 0.15 + i * 0.08, 0.45, 0.02, 0.0) for i in range(n)]
        snapshots.append(analyzer.update(_packet(index), tracks))
    later = snapshots[-1]
    assert later.people_count == 8
    assert later.growth_rate > 0
    assert "gathering" in later.patterns or later.growth_rate >= CrowdThresholds().growth_medium


def test_speed_and_direction_and_sudden_surge():
    analyzer = CrowdAnalyzer()
    snapshots = []
    for index in range(1, 81):
        speed = 0.04 if index < 40 else 0.42
        tracks = [_person(i, 0.20 + i * 0.12, 0.45, speed, 0.0) for i in range(5)]
        snapshots.append(analyzer.update(_packet(index), tracks))
    calm = snapshots[20]
    surge = snapshots[-1]
    peak_ratio = max(snap.speed_ratio for snap in snapshots)
    assert calm.mean_speed < 0.10
    assert surge.mean_speed > calm.mean_speed * 2
    assert peak_ratio >= CrowdThresholds().surge_ratio_medium
    assert surge.mean_heading_deg is not None
    assert surge.mean_heading_deg < 20 or surge.mean_heading_deg > 340
    assert "motion_surge" in surge.patterns or "high_speed" in surge.patterns or peak_ratio >= CrowdThresholds().surge_ratio_high
    assert any("freeze_then_surge" in snap.patterns for snap in snapshots)


def test_scatter_and_opposing_flow_patterns():
    scatter_analyzer = CrowdAnalyzer()
    headings = [(0.30, 0.0), (-0.25, 0.15), (0.10, -0.28), (0.05, 0.32), (-0.22, -0.18)]
    scatter_snaps = []
    for index in range(1, 20):
        tracks = [_person(i, 0.20 + i * 0.12, 0.42, vx, vy) for i, (vx, vy) in enumerate(headings)]
        scatter_snaps.append(scatter_analyzer.update(_packet(index), tracks))
    assert "scatter" in scatter_snaps[-1].patterns
    assert scatter_snaps[-1].heading_spread_deg >= CrowdThresholds().divergence_high_deg

    oppose = CrowdAnalyzer()
    snaps = []
    for index in range(1, 20):
        tracks = [_person(i, 0.12 + i * 0.10, 0.45, 0.22 if i < 5 else -0.22, 0.0) for i in range(8)]
        snaps.append(oppose.update(_packet(index), tracks))
    assert "opposing_flow" in snaps[-1].patterns


def test_risk_escalates_only_after_hold():
    analyzer = CrowdAnalyzer()
    snapshots = []
    for index in range(1, 90):
        if index < 30:
            tracks = [_person(i, 0.18 + i * 0.12, 0.44, 0.04, 0.0) for i in range(4)]
        else:
            tracks = [
                _person(
                    i,
                    0.10 + (i % 6) * 0.14,
                    0.38 + (i // 6) * 0.08,
                    0.45 if i % 2 == 0 else -0.40,
                    0.05 if i % 3 == 0 else -0.04,
                )
                for i in range(12)
            ]
        snapshots.append(analyzer.update(_packet(index), tracks))

    first_dense = snapshots[29]
    assert first_dense.people_count == 12
    assert first_dense.risk != "CRITICAL"
    assert all(snap.risk != "CRITICAL" for snap in snapshots[:30])

    published = [snap.risk for snap in snapshots]
    assert "HIGH" in published or "CRITICAL" in published
    first_high = next(i for i, snap in enumerate(snapshots) if snap.risk in {"HIGH", "CRITICAL"})
    first_raw_high = next(i for i, snap in enumerate(snapshots) if snap.raw_risk in {"HIGH", "CRITICAL"})
    assert first_high >= first_raw_high
    assert snapshots[-1].raw_risk == "CRITICAL"
    assert snapshots[-1].risk == "CRITICAL"
    assert snapshots[-1].hold_seconds >= CrowdThresholds().critical_hold_seconds
    assert "not a stampede forecast" in " ".join(snapshots[-1].reasons).lower()


def test_risk_levels_are_configurable():
    tight = CrowdThresholds(
        frame_capacity=4,
        density_medium=0.25,
        density_high=0.50,
        min_history_frames=1,
        high_hold_seconds=0.0,
        critical_hold_seconds=10.0,
    )
    analyzer = CrowdAnalyzer(thresholds=tight)
    tracks = [_person(i, 0.20 + i * 0.15, 0.45) for i in range(3)]
    snap = analyzer.update(_packet(1), tracks)
    assert snap.risk in {"MEDIUM", "HIGH"}
    assert snap.occupancy == 0.75


def test_cameras_are_isolated_and_reset_clears_history():
    analyzer = CrowdAnalyzer()
    dense = [_person(i, 0.15 + i * 0.08, 0.42) for i in range(10)]
    for index in range(1, 8):
        analyzer.update(_packet(index, camera_id="CAM-01"), dense)
    quiet = [_person(1, 0.30, 0.40)]
    other = analyzer.update(_packet(1, camera_id="CAM-02"), quiet)
    assert other.people_count == 1
    assert other.risk != "CRITICAL"
    analyzer.reset("CAM-01")
    after = analyzer.update(_packet(1, camera_id="CAM-01"), dense)
    assert "frames of history" in " ".join(after.reasons)


def test_limitations_are_exported_and_non_predictive():
    joined = " ".join(LIMITATIONS).lower()
    assert "stampede" in joined
    assert "one frame" in joined or "single frame" in joined or "never critical" in joined
    assert DISCLAIMER
    snap = CrowdAnalyzer().update(_packet(1), [])
    assert snap.people_count == 0
    assert snap.risk == "LOW"
    assert snap.limitations == LIMITATIONS

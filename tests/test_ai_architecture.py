from __future__ import annotations

from ai.alerts import AlertGenerator
from ai.analysis import (
    AbnormalBehaviourAnalyzer,
    CrowdDensityAnalyzer,
    IntrusionAnalyzer,
    PanicAnalyzer,
    UnattendedObjectAnalyzer,
)
from ai.config import AIConfig
from ai.detector import Detection, MockRailwayDetector, PipelineRailwayDetector
from ai.pipeline import build_pipeline
from ai.sources.mock import MockFrameSource
from ai.tracking import ByteTrackTracker
from ai.types import Event, FramePacket, ObjectDetection, Track
from ai.zones import CameraZones, ZoneRegistry
from ai.labels import (
    ABNORMAL_BEHAVIOUR,
    CROWD_PANIC,
    HIGH_CROWD_DENSITY,
    OBJECT_ON_TRACK,
    PERSON_ON_TRACK,
    RESTRICTED_INTRUSION,
    STAMPEDE_RISK,
    UNATTENDED_BAG,
    is_tracked_class,
)


def _packet(**kwargs) -> FramePacket:
    base = dict(camera_id="CAM-01", timestamp=1_700_000_000.0, station="New Delhi", platform="Platform 3")
    base.update(kwargs)
    return FramePacket(**base)


def _track(track_id: int, class_name: str, bbox, **kwargs) -> Track:
    x, y, w, h = bbox
    values = dict(
        track_id=track_id,
        class_name=class_name,
        confidence=0.94,
        bbox=bbox,
        centroid=(x + w / 2.0, y + h / 2.0),
        hits=5,
        age=5,
    )
    values.update(kwargs)
    return Track(**values)


def test_mock_detector_contract_unchanged():
    boxes = MockRailwayDetector().detect(None)
    assert boxes == [
        Detection("Person on Track", 94.2, (0.18, 0.42, 0.16, 0.38)),
        Detection("Unattended Bag", 79.5, (0.62, 0.55, 0.14, 0.18)),
    ]


def test_bytetrack_keeps_stable_ids():
    tracker = ByteTrackTracker(AIConfig())
    det = ObjectDetection("person", 0.92, (0.20, 0.40, 0.10, 0.20), class_id=0)
    first = tracker.update([det], _packet(timestamp=1_700_000_000.0, frame_index=1))
    moved = ObjectDetection("person", 0.91, (0.21, 0.41, 0.10, 0.20), class_id=0)
    second = tracker.update([moved], _packet(timestamp=1_700_000_000.1, frame_index=2))
    assert len(first) == 1 and len(second) == 1
    assert first[0].track_id == second[0].track_id
    assert tracker.unique_people() == 1
    assert tracker.unique_count() == 1


def test_bytetrack_unique_people_ignores_bags():
    tracker = ByteTrackTracker(AIConfig())
    tracker.update(
        [
            ObjectDetection("person", 0.92, (0.20, 0.40, 0.10, 0.20), class_id=0),
            ObjectDetection("suitcase", 0.88, (0.62, 0.48, 0.10, 0.12), class_id=28),
        ],
        _packet(timestamp=1.0, frame_index=1),
    )
    tracker.update(
        [
            ObjectDetection("person", 0.91, (0.21, 0.40, 0.10, 0.20), class_id=0),
            ObjectDetection("suitcase", 0.86, (0.62, 0.48, 0.10, 0.12), class_id=28),
        ],
        _packet(timestamp=1.1, frame_index=2),
    )
    assert tracker.unique_count() == 2
    assert tracker.unique_people() == 1
    tracker.reset()
    assert tracker.unique_people() == 0


def test_intrusion_person_on_track():
    events = IntrusionAnalyzer().analyze(
        _packet(),
        [_track(1, "person", (0.40, 0.70, 0.08, 0.18))],
        [],
    )
    assert [e.type for e in events] == [PERSON_ON_TRACK]
    assert events[0].severity == "High"


def test_intrusion_object_on_track_and_restricted_zone():
    analyzer = IntrusionAnalyzer()
    object_events = analyzer.analyze(
        _packet(),
        [_track(2, "bottle", (0.30, 0.80, 0.06, 0.08))],
        [],
    )
    assert [e.type for e in object_events] == [OBJECT_ON_TRACK]

    zones = ZoneRegistry()
    zones.register(
        CameraZones(
            camera_id="CAM-09",
            track=((0.0, 0.80), (1.0, 0.80), (1.0, 1.0), (0.0, 1.0)),
            restricted=((0.0, 0.30), (0.20, 0.30), (0.20, 0.55), (0.0, 0.55)),
        )
    )
    restricted = IntrusionAnalyzer(zones=zones).analyze(
        _packet(camera_id="CAM-09"),
        [_track(3, "person", (0.04, 0.36, 0.08, 0.14))],
        [],
    )
    assert [e.type for e in restricted] == [RESTRICTED_INTRUSION]


def test_unattended_bag_requires_time_and_distance():
    analyzer = UnattendedObjectAnalyzer(AIConfig(unattended_seconds=8, unattended_person_gap=0.18))
    bag = _track(4, "suitcase", (0.60, 0.45, 0.10, 0.12), stationary_seconds=8.5)
    nearby = _track(5, "person", (0.61, 0.44, 0.08, 0.16))
    assert analyzer.analyze(_packet(), [bag, nearby], []) == []
    events = analyzer.analyze(_packet(), [bag], [])
    assert [e.type for e in events] == [UNATTENDED_BAG]


def test_crowd_density_uses_capacity_threshold():
    cfg = AIConfig(crowd_capacity=10, crowd_threshold=75)
    people = [_track(i, "person", (0.10 + i * 0.08, 0.40, 0.05, 0.12)) for i in range(8)]
    events = CrowdDensityAnalyzer(cfg).analyze(_packet(), people, [])
    assert [e.type for e in events] == [HIGH_CROWD_DENSITY]
    assert events[0].extras["count"] == 8


def test_abnormal_behaviour_running():
    track = _track(8, "person", (0.20, 0.40, 0.08, 0.16), velocity=(0.40, 0.0))
    events = AbnormalBehaviourAnalyzer(AIConfig(run_speed=0.35)).analyze(_packet(), [track], [])
    assert [e.type for e in events] == [ABNORMAL_BEHAVIOUR]


def test_panic_and_stampede_from_speed_spike():
    cfg = AIConfig(panic_min_people=5, panic_speed_factor=2.5, crowd_capacity=8, crowd_threshold=50, stampede_score=40)
    analyzer = PanicAnalyzer(cfg)
    slow = [
        _track(i, "person", (0.08 * i, 0.40, 0.06, 0.14), velocity=(0.02, 0.0), heading_deg=0.0)
        for i in range(5)
    ]
    assert analyzer.analyze(_packet(), slow, []) == []
    fast = [
        _track(i, "person", (0.08 * i, 0.40, 0.06, 0.14), velocity=(0.40, 0.05 * (i - 2)), heading_deg=20.0 * i)
        for i in range(5)
    ]
    types = {e.type for e in analyzer.analyze(_packet(timestamp=1_700_000_001.0), fast, [])}
    assert CROWD_PANIC in types
    assert STAMPEDE_RISK in types


def test_stampede_not_emitted_from_a_single_crowded_frame():
    cfg = AIConfig(panic_min_people=5, panic_speed_factor=2.5, crowd_capacity=8, crowd_threshold=50, stampede_score=40)
    crowded = [
        _track(i, "person", (0.08 * i, 0.40, 0.06, 0.14), velocity=(0.40, 0.05 * (i - 2)), heading_deg=20.0 * i)
        for i in range(5)
    ]
    types = {event.type for event in PanicAnalyzer(cfg).analyze(_packet(), crowded, [])}
    assert STAMPEDE_RISK not in types
    assert CROWD_PANIC not in types


def test_alert_generator_cooldown_and_schema():
    gen = AlertGenerator(AIConfig(alert_confidence=80, alert_cooldown_seconds=30))
    event = Event(
        type=PERSON_ON_TRACK,
        severity="High",
        confidence=94.2,
        camera_id="CAM-03",
        description="Person detected on the railway track.",
        track_id=1,
    )
    packet = _packet(camera_id="CAM-03", platform="Platform 3")
    first = gen.generate(packet, [event])
    second = gen.generate(_packet(camera_id="CAM-03", timestamp=packet.timestamp + 5, platform="Platform 3"), [event])
    assert len(first) == 1 and second == []
    alert = first[0]
    assert alert.type == PERSON_ON_TRACK
    assert alert.camera == "CAM-03"
    assert alert.status == "Active"
    assert alert.confidence == 94.2
    assert alert.station == "New Delhi"


def test_pipeline_separates_stages_and_emits_ui_boxes():
    pipeline = build_pipeline(mock=True)
    packet = _packet()
    result = pipeline.process(packet)
    assert result.detections
    assert result.tracks
    assert any(e.type == PERSON_ON_TRACK for e in result.events)
    ui = pipeline.to_ui_detections(result)
    assert ui
    assert all(isinstance(box, Detection) for box in ui)
    assert all(box.confidence > 1 for box in ui)


def test_pipeline_accepts_injected_detector():
    class OnlyBags:
        def detect(self, packet: FramePacket) -> list[ObjectDetection]:
            _ = packet
            return [ObjectDetection("suitcase", 0.88, (0.30, 0.75, 0.10, 0.12), class_id=28)]

    pipeline = build_pipeline(detector=OnlyBags(), config=AIConfig(alert_confidence=80))
    result = pipeline.process(_packet())
    assert all(t.class_name == "suitcase" for t in result.tracks)
    assert any(e.type == OBJECT_ON_TRACK for e in result.events)


def test_tracked_classes_are_person_and_bags_only():
    assert is_tracked_class("person")
    assert is_tracked_class("suitcase")
    assert is_tracked_class("backpack")
    assert is_tracked_class("Handbag")
    assert not is_tracked_class("train")
    assert not is_tracked_class("chair")


def test_yolo_keeps_person_and_bags_only():
    import numpy as np

    from ai.detection.yolo import YOLODetector

    class _Val:
        def __init__(self, value):
            self._value = value

        def item(self):
            return self._value

        def tolist(self):
            return list(self._value)

    class _Boxes:
        xyxy = [_Val([0, 0, 10, 20]), _Val([20, 20, 30, 40]), _Val([40, 40, 50, 60])]
        conf = [_Val(0.9), _Val(0.8), _Val(0.7)]
        cls = [_Val(0), _Val(2), _Val(28)]

        def __len__(self):
            return 3

    class _Result:
        boxes = _Boxes()
        names = {0: "person", 2: "car", 28: "suitcase"}

    class _Model:
        names = {0: "person", 2: "car", 28: "suitcase"}

        def predict(self, *_args, **_kwargs):
            return [_Result()]

    detector = YOLODetector(model=_Model())
    packet = FramePacket(
        camera_id="CAM-01",
        image=np.zeros((100, 100, 3), dtype=np.uint8),
        width=100,
        height=100,
    )
    names = {box.class_name for box in detector.detect(packet)}
    assert names == {"person", "suitcase"}


def test_mock_frame_source_and_pipeline_detector_adapter():
    source = MockFrameSource(frames=2)
    assert source.read() is not None
    assert source.read() is not None
    assert source.read() is None
    adapter = PipelineRailwayDetector(mock=True)
    boxes = adapter.detect(None)
    assert isinstance(boxes, list)

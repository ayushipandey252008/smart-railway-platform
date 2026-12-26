from __future__ import annotations

from backend.services.event_manager import (
    ALERT,
    CAMERA_STATUS,
    CROWD_RISK,
    DETECTION,
    EventManager,
)


def test_publish_and_replay_for_reconnect():
    manager = EventManager()
    first = manager.publish(DETECTION, {"id": "DET-001"}, camera_id="CAM-01")
    second = manager.publish(ALERT, {"id": "ALRT-001", "severity": "High"}, camera_id="CAM-01")
    missed = manager.events_since(first.id)
    assert [event.id for event in missed] == [second.id]
    replayed = manager.publish_alert({"id": "ALRT-002", "severity": "High", "type": "Person on Track", "camera": "CAM-01"})
    assert replayed.payload["emergency"] is True
    assert manager.events_since(0)[-1].id == replayed.id


def test_crowd_risk_emits_only_on_change():
    manager = EventManager()
    first = manager.publish_crowd_risk(camera_id="CAM-01", risk="LOW", extra={"people_count": 2})
    assert first is not None
    assert first.type == CROWD_RISK
    assert manager.publish_crowd_risk(camera_id="CAM-01", risk="LOW") is None
    raised = manager.publish_crowd_risk(camera_id="CAM-01", risk="HIGH", extra={"people_count": 10})
    assert raised is not None
    assert raised.payload["previous_risk"] == "LOW"
    assert raised.payload["risk"] == "HIGH"


def test_camera_status_change_and_unsubscribe_are_safe():
    manager = EventManager()
    event = manager.publish_camera_status(camera_id="CAM-02", status="Online")
    assert event is not None
    assert event.type == CAMERA_STATUS
    assert manager.publish_camera_status(camera_id="CAM-02", status="Online") is None
    offline = manager.publish_camera_status(camera_id="CAM-02", status="Offline")
    assert offline is not None
    manager.unsubscribe("missing-connection")
    manager.shutdown()
    manager.publish(DETECTION, {"id": "DET-009"})


def test_topic_filter_on_replay():
    manager = EventManager()
    manager.publish(DETECTION, {"id": "DET-001"})
    manager.publish(ALERT, {"id": "ALRT-001", "severity": "High"})
    only_alerts = manager.events_since(0, topics=[ALERT])
    assert all(event.type == ALERT for event in only_alerts)
    assert len(only_alerts) == 1

from __future__ import annotations

from tests.conftest import auth_header

DEFAULTS = {
    "ai_detection": True,
    "realtime_alerts": True,
    "auto_logging": True,
    "camera_monitoring": True,
    "crowd_threshold": 75,
    "confidence_threshold": 80,
    "alert_timeout": 5,
}

UPDATED = {
    "ai_detection": False,
    "realtime_alerts": True,
    "auto_logging": False,
    "camera_monitoring": True,
    "crowd_threshold": 60,
    "confidence_threshold": 90,
    "alert_timeout": 8,
}


def test_get_settings_requires_auth(client):
    response = client.get("/api/settings")
    assert response.status_code == 401


def test_get_settings(client):
    headers = auth_header(client, "Anita Sharma")
    response = client.get("/api/settings", headers=headers)
    assert response.status_code == 200
    assert response.json() == DEFAULTS


def test_put_settings_forbidden_for_non_admin(client):
    headers = auth_header(client, "Anita Sharma")
    response = client.put("/api/settings", headers=headers, json=UPDATED)
    assert response.status_code == 403


def test_put_settings_as_admin(client):
    headers = auth_header(client)
    response = client.put("/api/settings", headers=headers, json=UPDATED)
    assert response.status_code == 200
    assert response.json() == UPDATED
    fetched = client.get("/api/settings", headers=headers)
    assert fetched.json() == UPDATED


def test_put_settings_validation(client):
    headers = auth_header(client)
    payload = dict(UPDATED)
    payload["crowd_threshold"] = 150
    response = client.put("/api/settings", headers=headers, json=payload)
    assert response.status_code == 422
    payload = dict(UPDATED)
    payload["alert_timeout"] = 0
    response = client.put("/api/settings", headers=headers, json=payload)
    assert response.status_code == 422

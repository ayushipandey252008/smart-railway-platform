"""Load page data from the API, falling back to mock modules when it is down."""

from __future__ import annotations

from typing import Any

from utils.api import (
    ApiError,
    BackendUnavailable,
    create_incident as api_create_incident,
    fetch_alerts,
    fetch_cameras,
    fetch_detections,
    fetch_incidents,
    fetch_settings,
    fetch_stations,
    fetch_users,
    get_alert_by_id as api_get_alert,
    get_camera_by_id as api_get_camera,
    save_settings as api_save_settings,
    update_alert_status as api_update_alert,
)
from utils.auth_session import current_token, is_mock_session
from utils.live_events import LiveState, overlay_alerts, overlay_cameras, overlay_detections


def _token() -> str | None:
    if is_mock_session():
        return None
    return current_token()


def _try(load, fallback):
    try:
        return load(), "api"
    except (BackendUnavailable, ApiError, OSError, ValueError):
        return fallback(), "mock"


def load_cameras() -> tuple[list[dict[str, Any]], str]:
    def _api():
        return fetch_cameras(_token())

    def _mock():
        from data.mock_cameras import CAMERAS

        return [dict(row) for row in CAMERAS]

    return _try(_api, _mock)


def load_alerts() -> tuple[list[dict[str, Any]], str]:
    def _api():
        return fetch_alerts(_token())

    def _mock():
        from data.mock_alerts import get_alerts

        return [dict(row) for row in get_alerts()]

    return _try(_api, _mock)


def load_stations() -> tuple[list[dict[str, Any]], str]:
    def _api():
        return fetch_stations(_token())

    def _mock():
        from data.mock_stations import STATIONS

        return [dict(row) for row in STATIONS]

    return _try(_api, _mock)


def load_incidents() -> tuple[list[dict[str, Any]], str]:
    def _api():
        return fetch_incidents(_token())

    def _mock():
        return []

    return _try(_api, _mock)


def load_detections(camera: str | None = None) -> tuple[list[dict[str, Any]], str]:
    token = _token()
    if not token:
        return [], "mock"

    def _api():
        return fetch_detections(token, camera=camera)

    return _try(_api, lambda: [])


def load_users() -> tuple[list[dict[str, Any]], str]:
    token = _token()

    def _api():
        if not token:
            raise BackendUnavailable("No token")
        return fetch_users(token)

    def _mock():
        from data.mock_users import USERS

        return [dict(row) for row in USERS]

    return _try(_api, _mock)


def load_settings() -> tuple[dict[str, Any], str]:
    token = _token()
    defaults = {
        "ai_detection": True,
        "realtime_alerts": True,
        "auto_logging": True,
        "camera_monitoring": True,
        "crowd_threshold": 75,
        "confidence_threshold": 80,
        "alert_timeout": 5,
    }

    def _api():
        if not token:
            raise BackendUnavailable("No token")
        return fetch_settings(token)

    return _try(_api, lambda: dict(defaults))


def save_settings(payload: dict[str, Any]) -> str:
    token = _token()
    if not token:
        return "mock"
    try:
        api_save_settings(token, payload)
        return "api"
    except (BackendUnavailable, ApiError, OSError):
        return "mock"


def get_alert_by_id(alert_id: str) -> dict[str, Any] | None:
    try:
        return api_get_alert(alert_id, _token())
    except (BackendUnavailable, ApiError, OSError):
        from data.mock_alerts import get_alert_by_id as mock_get

        return mock_get(alert_id)


def get_camera_by_id(camera_id: str) -> dict[str, Any] | None:
    try:
        return api_get_camera(camera_id, _token())
    except (BackendUnavailable, ApiError, OSError):
        from data.mock_cameras import get_camera_by_id as mock_get

        return mock_get(camera_id)


def update_alert_status(alert_id: str, new_status: str) -> str:
    try:
        api_update_alert(alert_id, new_status, _token())
        return "api"
    except (BackendUnavailable, ApiError, OSError):
        from data.mock_alerts import update_alert_status as mock_update

        mock_update(alert_id, new_status)
        return "mock"


def record_incident(incident: dict[str, Any]) -> str:
    try:
        api_create_incident(incident, _token())
        return "api"
    except (BackendUnavailable, ApiError, OSError):
        from data.mock_alerts import add_incident

        add_incident(
            {
                "type": incident.get("incident_type"),
                "severity": "Medium",
                "time": incident.get("time"),
                "station": incident.get("station"),
                "platform": incident.get("platform"),
                "camera": incident.get("camera"),
                "confidence": 0,
                "description": incident.get("description"),
            }
        )
        return "mock"


def station_names() -> list[str]:
    stations, _source = load_stations()
    return [str(row.get("name") or "") for row in stations if row.get("name")]


def apply_live(
    *,
    cameras: list[dict[str, Any]] | None = None,
    alerts: list[dict[str, Any]] | None = None,
    detections: list[dict[str, Any]] | None = None,
    state: LiveState | None = None,
) -> tuple[list[dict[str, Any]] | None, list[dict[str, Any]] | None, list[dict[str, Any]] | None]:
    if state is None:
        return cameras, alerts, detections
    live_cameras = overlay_cameras(cameras, state) if cameras is not None else None
    live_alerts = overlay_alerts(alerts, state) if alerts is not None else None
    live_detections = overlay_detections(detections, state) if detections is not None else None
    return live_cameras, live_alerts, live_detections

"""HTTP client for the FastAPI backend. Tokens are sent as Bearer headers only."""

from __future__ import annotations

import os
from typing import Any
from urllib.parse import urlparse, urlunparse

import requests

def get_api_base() -> str:
    """Public FastAPI URL. Env first, then Streamlit Cloud secrets, then localhost."""
    raw = (os.environ.get("RAILWAY_API_URL") or "").strip()
    if raw:
        return raw.rstrip("/")
    try:
        import streamlit as st

        secret = st.secrets.get("RAILWAY_API_URL")
        if secret:
            return str(secret).strip().rstrip("/")
    except Exception:
        pass
    return "http://127.0.0.1:8000"


API_BASE = get_api_base()

DETECTION_TYPES = [
    "Person on Track",
    "Object on Track",
    "High Crowd",
    "High Crowd Density",
    "Unattended Bag",
    "Restricted Area Intrusion",
    "Normal Activity",
]

STATION_COORDINATES = {
    "New Delhi": (28.6431, 77.2197),
    "Jaipur Jn": (26.9196, 75.7878),
    "Ahmedabad Jn": (23.0258, 72.6011),
    "Bhopal Jn": (23.2680, 77.4009),
    "Mumbai CST": (18.9402, 72.8353),
    "Howrah Jn": (22.5839, 88.3427),
    "Chennai Central": (13.0827, 80.2755),
    "Bengaluru City": (12.9767, 77.5713),
}

STATUS_COLOR = {
    "Safe": "#22c55e",
    "Warning": "#f59e0b",
    "Critical": "#ef4444",
}


class ApiError(Exception):
    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class AuthError(ApiError):
    pass


class BackendUnavailable(ApiError):
    pass


def auth_headers(token: str | None = None) -> dict[str, str]:
    if not token:
        return {}
    return {"Authorization": f"Bearer {token}"}


def websocket_url(api_base: str | None = None) -> str:
    parsed = urlparse(api_base or get_api_base())
    scheme = "wss" if parsed.scheme == "https" else "ws"
    return urlunparse((scheme, parsed.netloc, "/ws/events", "", "", ""))


def fetch_health() -> dict[str, Any] | None:
    try:
        response = requests.get(f"{get_api_base()}/health", timeout=2)
    except (requests.RequestException, OSError):
        return None
    if response.status_code != 200:
        return None
    try:
        payload = response.json()
    except ValueError:
        return {"status": "ok"}
    return payload if isinstance(payload, dict) else {"status": "ok"}


def healthcheck() -> bool:
    return fetch_health() is not None


def _request(
    method: str,
    path: str,
    *,
    token: str | None = None,
    json: dict[str, Any] | None = None,
    params: dict[str, Any] | None = None,
    timeout: float = 5,
) -> Any:
    try:
        response = requests.request(
            method,
            f"{get_api_base()}{path}",
            headers=auth_headers(token),
            json=json,
            params=params,
            timeout=timeout,
        )
    except (requests.RequestException, OSError) as exc:
        raise BackendUnavailable("Could not reach the API") from exc
    if response.status_code in (401, 403):
        detail = _detail(response) or "Not authenticated"
        raise AuthError(detail, status_code=response.status_code)
    if response.status_code >= 400:
        raise ApiError(_detail(response) or f"API error {response.status_code}", status_code=response.status_code)
    if response.status_code == 204 or not response.content:
        return None
    return response.json()


def _detail(response: requests.Response) -> str:
    try:
        payload = response.json()
    except ValueError:
        return ""
    if isinstance(payload, dict) and payload.get("detail"):
        return str(payload["detail"])
    return ""


def login(username: str, password: str) -> dict[str, Any]:
    try:
        response = requests.post(
            f"{get_api_base()}/api/auth/login",
            json={"username": username, "password": password},
            timeout=5,
        )
    except (requests.RequestException, OSError) as exc:
        raise BackendUnavailable("Could not reach the authentication API") from exc
    if response.status_code >= 400:
        raise AuthError(_detail(response) or "Invalid username or password", status_code=response.status_code)
    return response.json()


def fetch_current_user(token: str) -> dict[str, Any]:
    return _request("GET", "/api/auth/me", token=token)


def issue_ws_ticket(
    token: str,
    *,
    last_event_id: int = 0,
    topics: list[str] | None = None,
) -> dict[str, Any]:
    body: dict[str, Any] = {"last_event_id": max(0, int(last_event_id))}
    if topics:
        body["topics"] = topics
    return _request("POST", "/api/auth/ws-ticket", token=token, json=body)


def fetch_alerts(token: str | None = None) -> list[dict[str, Any]]:
    return list(_request("GET", "/api/alerts", token=token) or [])


def get_alert_by_id(alert_id: str, token: str | None = None) -> dict[str, Any] | None:
    for alert in fetch_alerts(token):
        if alert.get("id") == alert_id:
            return alert
    return None


def fetch_incidents(token: str | None = None) -> list[dict[str, Any]]:
    return list(_request("GET", "/api/incidents", token=token) or [])


def create_incident(incident: dict[str, Any], token: str | None = None) -> dict[str, Any]:
    return _request("POST", "/api/incidents", token=token, json=incident)


def update_alert_status(alert_id: str, new_status: str, token: str | None = None) -> dict[str, Any]:
    return _request("PATCH", f"/api/alerts/{alert_id}", token=token, json={"status": new_status})


def _camera_for_ui(camera: dict[str, Any]) -> dict[str, Any]:
    """Fill UI-only fields the camera cards expect (name, live)."""
    record = dict(camera)
    camera_id = str(record.get("id") or "")
    suffix = camera_id.removeprefix("CAM-") if camera_id.startswith("CAM-") else camera_id
    record.setdefault("name", f"Camera {suffix}" if suffix else camera_id)
    if "live" not in record or record.get("live") is None:
        record["live"] = record.get("status") != "Offline"
    return record


def fetch_cameras(token: str | None = None) -> list[dict[str, Any]]:
    return [_camera_for_ui(camera) for camera in (_request("GET", "/api/cameras", token=token) or [])]


def get_camera_by_id(camera_id: str, token: str | None = None) -> dict[str, Any] | None:
    for camera in fetch_cameras(token):
        if camera.get("id") == camera_id:
            return camera
    return None


def filter_cameras(
    cameras: list[dict[str, Any]],
    station: str = "All",
    status: str = "All",
    detection_type: str = "All",
    search: str = "",
) -> list[dict[str, Any]]:
    results = cameras
    if station != "All":
        results = [c for c in results if c.get("station") == station]
    if status != "All":
        results = [c for c in results if c.get("status") == status]
    if detection_type != "All":
        results = [c for c in results if c.get("detection") == detection_type]
    if search:
        s = search.lower()
        results = [
            c
            for c in results
            if s in str(c.get("name") or "").lower()
            or s in str(c.get("station") or "").lower()
            or s in str(c.get("id") or "").lower()
        ]
    return results


def _station_for_ui(station: dict[str, Any]) -> dict[str, Any]:
    record = dict(station)
    coords = STATION_COORDINATES.get(record.get("name"))
    if coords:
        record.setdefault("lat", coords[0])
        record.setdefault("lon", coords[1])
    return record


def fetch_stations(token: str | None = None) -> list[dict[str, Any]]:
    return [_station_for_ui(station) for station in (_request("GET", "/api/stations", token=token) or [])]


def get_station_by_name(name: str, token: str | None = None) -> dict[str, Any] | None:
    for station in fetch_stations(token):
        if station.get("name") == name:
            return station
    return None


def filter_stations(
    stations: list[dict[str, Any]],
    search: str = "",
) -> list[dict[str, Any]]:
    if not search:
        return stations
    s = search.lower()
    return [
        station
        for station in stations
        if s in str(station.get("name") or "").lower()
        or s in str(station.get("city") or "").lower()
    ]


def filter_alerts(
    alerts: list[dict[str, Any]],
    severity: str = "All",
    station: str = "All",
    platform: str = "All",
    alert_type: str = "All",
    status: str = "All",
    search: str = "",
) -> list[dict[str, Any]]:
    results = alerts
    if severity != "All":
        results = [a for a in results if a.get("severity") == severity]
    if station != "All":
        results = [a for a in results if a.get("station") == station]
    if platform != "All":
        results = [a for a in results if a.get("platform") == platform]
    if alert_type != "All":
        results = [a for a in results if a.get("type") == alert_type]
    if status != "All":
        results = [a for a in results if a.get("status") == status]
    if search:
        s = search.lower()
        results = [
            a
            for a in results
            if s in str(a.get("type") or "").lower()
            or s in str(a.get("station") or "").lower()
            or s in str(a.get("camera") or "").lower()
        ]
    return results


def detection_media_url(name_or_url: str | None) -> str | None:
    if not name_or_url:
        return None
    value = str(name_or_url).strip()
    if not value:
        return None
    if value.startswith("http://") or value.startswith("https://"):
        return value
    if value.startswith("/"):
        return f"{get_api_base()}{value}"
    return f"{get_api_base()}/api/detections/media/{value}"


def fetch_detection_media(token: str | None, name_or_url: str, *, timeout: float = 60.0) -> bytes:
    url = detection_media_url(name_or_url)
    if not url:
        raise ApiError("Annotated video is missing")
    try:
        response = requests.get(url, headers=auth_headers(token), timeout=timeout)
    except (requests.RequestException, OSError) as exc:
        raise BackendUnavailable("Could not reach the API") from exc
    if response.status_code in (401, 403):
        raise AuthError(_detail(response) or "Not authenticated", status_code=response.status_code)
    if response.status_code >= 400:
        raise ApiError(_detail(response) or f"API error {response.status_code}", status_code=response.status_code)
    if not response.content:
        raise ApiError("Annotated video is empty")
    return response.content


def upload_and_process_video(
    token: str,
    camera_id: str,
    content: bytes,
    *,
    timeout: float = 180.0,
) -> dict[str, Any]:
    try:
        response = requests.post(
            f"{get_api_base()}/api/detections/upload",
            headers=auth_headers(token),
            data={"camera_id": camera_id},
            files={"file": ("clip.mp4", content, "video/mp4")},
            timeout=timeout,
        )
    except (requests.RequestException, OSError) as exc:
        raise BackendUnavailable("Could not reach the API") from exc
    if response.status_code in (401, 403):
        raise AuthError(_detail(response) or "Not authenticated", status_code=response.status_code)
    if response.status_code >= 400:
        raise ApiError(_detail(response) or f"API error {response.status_code}", status_code=response.status_code)
    try:
        payload = response.json()
    except ValueError as exc:
        raise ApiError("Detection API returned an invalid response") from exc
    if not isinstance(payload, dict):
        raise ApiError("Detection API returned an invalid response")
    return payload


def fetch_detections(
    token: str,
    *,
    camera: str | None = None,
    event_type: str | None = None,
    verified: bool | None = None,
    limit: int = 100,
) -> list[dict[str, Any]]:
    params: dict[str, Any] = {"limit": limit}
    if camera:
        params["camera"] = camera
    if event_type:
        params["event_type"] = event_type
    if verified is not None:
        params["verified"] = verified
    return list(_request("GET", "/api/detections", token=token, params=params) or [])


def fetch_users(token: str) -> list[dict[str, Any]]:
    return list(_request("GET", "/api/users", token=token) or [])


def fetch_settings(token: str) -> dict[str, Any]:
    return _request("GET", "/api/settings", token=token)


def save_settings(token: str, payload: dict[str, Any]) -> dict[str, Any]:
    return _request("PUT", "/api/settings", token=token, json=payload)


def filter_users(users: list[dict[str, Any]], search: str = "") -> list[dict[str, Any]]:
    if not search:
        return users
    needle = search.lower()
    return [
        user
        for user in users
        if needle in str(user.get("name") or "").lower()
        or needle in str(user.get("role") or "").lower()
        or needle in str(user.get("station") or "").lower()
    ]

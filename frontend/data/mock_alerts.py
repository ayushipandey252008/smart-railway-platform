"""
Mock alert data and lightweight in-memory alert state helpers.

Alert status transitions (Active -> Acknowledged -> Resolved) are applied to
Streamlit's session_state at runtime so the UI reflects operator actions
without needing a real backend yet.
"""

from __future__ import annotations
from typing import List, Dict, Any
import streamlit as st

ALERTS: List[Dict[str, Any]] = [
    {
        "id": "ALRT-001",
        "type": "Person on Track",
        "severity": "High",
        "time": "10:23 AM",
        "station": "New Delhi",
        "platform": "Platform 3",
        "camera": "CAM-03",
        "confidence": 94.2,
        "status": "Active",
        "description": "AI detected a person on the railway track near platform 3.",
    },
    {
        "id": "ALRT-002",
        "type": "High Crowd Density",
        "severity": "Medium",
        "time": "10:21 AM",
        "station": "Bengaluru City",
        "platform": "Platform 1",
        "camera": "CAM-01",
        "confidence": 91.4,
        "status": "Active",
        "description": "Crowd density has exceeded the configured safety threshold.",
    },
    {
        "id": "ALRT-003",
        "type": "Unattended Bag",
        "severity": "Medium",
        "time": "10:18 AM",
        "station": "Chennai Central",
        "platform": "Platform 4",
        "camera": "CAM-04",
        "confidence": 79.5,
        "status": "Acknowledged",
        "description": "An unattended bag has been detected on the platform.",
    },
    {
        "id": "ALRT-004",
        "type": "Object on Track",
        "severity": "High",
        "time": "10:15 AM",
        "station": "New Delhi",
        "platform": "Platform 2",
        "camera": "CAM-02",
        "confidence": 88.7,
        "status": "Active",
        "description": "An unidentified object has been detected on the track.",
    },
    {
        "id": "ALRT-005",
        "type": "Normal Activity",
        "severity": "Low",
        "time": "10:10 AM",
        "station": "Howrah Jn",
        "platform": "Platform 5",
        "camera": "CAM-05",
        "confidence": 99.1,
        "status": "Resolved",
        "description": "Routine monitoring, no abnormal activity detected.",
    },
]

SEVERITY_COLOR = {
    "High": "#ef4444",
    "Medium": "#f59e0b",
    "Low": "#22c55e",
}


def _ensure_state() -> None:
    """Initialize a mutable copy of ALERTS in session_state on first run."""
    if "alerts" not in st.session_state:
        st.session_state["alerts"] = [dict(a) for a in ALERTS]


def get_alerts() -> List[Dict[str, Any]]:
    _ensure_state()
    return st.session_state["alerts"]


def get_alert_by_id(alert_id: str) -> Dict[str, Any] | None:
    for alert in get_alerts():
        if alert["id"] == alert_id:
            return alert
    return None


def update_alert_status(alert_id: str, new_status: str) -> None:
    """Update an alert's status in session state (Acknowledge / Resolve)."""
    for alert in get_alerts():
        if alert["id"] == alert_id:
            alert["status"] = new_status
            break


def add_incident(incident: Dict[str, Any]) -> None:
    """Append an operator-recorded incident as a new alert entry."""
    _ensure_state()
    new_id = f"ALRT-{len(st.session_state['alerts']) + 1:03d}"
    incident = {"id": new_id, "status": "Active", **incident}
    st.session_state["alerts"].insert(0, incident)


def filter_alerts(
    severity: str = "All",
    station: str = "All",
    platform: str = "All",
    alert_type: str = "All",
    status: str = "All",
    search: str = "",
) -> List[Dict[str, Any]]:
    results = get_alerts()
    if severity != "All":
        results = [a for a in results if a["severity"] == severity]
    if station != "All":
        results = [a for a in results if a["station"] == station]
    if platform != "All":
        results = [a for a in results if a["platform"] == platform]
    if alert_type != "All":
        results = [a for a in results if a["type"] == alert_type]
    if status != "All":
        results = [a for a in results if a["status"] == status]
    if search:
        s = search.lower()
        results = [
            a
            for a in results
            if s in a["type"].lower()
            or s in a["station"].lower()
            or s in a["camera"].lower()
        ]
    return results

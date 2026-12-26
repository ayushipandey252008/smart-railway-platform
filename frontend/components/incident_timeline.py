"""Vertical incident timeline."""

from __future__ import annotations
import streamlit as st
from utils.api import fetch_incidents

LEVEL_COLOR = {"critical": "#ef4444", "warning": "#f59e0b", "normal": "#22c55e"}
LEVEL_ICON = {"critical": "🔴", "warning": "🟠", "normal": "🟢"}

_CRITICAL_TYPES = {"Person on Track", "Object on Track"}
_WARNING_TYPES = {"High Crowd", "High Crowd Density", "Unattended Bag"}


def _incident_level(incident_type: str) -> str:
    if incident_type in _CRITICAL_TYPES:
        return "critical"
    if incident_type in _WARNING_TYPES:
        return "warning"
    return "normal"


def render_incident_timeline(incidents: list[dict] | None = None) -> None:
    if incidents is None:
        try:
            incidents = fetch_incidents()
        except Exception:
            incidents = []

    st.markdown('<div class="rw-card-title" style="font-size:0.95rem; margin-bottom:8px;">Incident Timeline</div>', unsafe_allow_html=True)
    html = '<div class="rw-card">'
    for incident in incidents:
        incident_type = incident.get("incident_type") or "Incident"
        level = _incident_level(incident_type)
        color = LEVEL_COLOR[level]
        html += f"""
        <div class="rw-timeline-item">
            <div class="rw-timeline-dot" style="background:{color};"></div>
            <div style="font-size:0.72rem; color:#8b98b3;">{incident.get("time") or ""}</div>
            <div style="font-size:0.88rem;">{LEVEL_ICON[level]} {incident_type}</div>
        </div>
        """
    html += "</div>"
    st.markdown(html, unsafe_allow_html=True)

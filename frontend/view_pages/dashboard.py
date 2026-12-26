"""Main Dashboard page — the primary command-center view."""

from __future__ import annotations
import streamlit as st

from components.stat_cards import render_stat_cards
from components.camera_grid import render_camera_grid
from components.station_map import render_station_map
from components.alert_panel import render_alert_panel
from components.alert_summary import render_alert_summary
from components.incident_timeline import render_incident_timeline
from components.analytics import render_analytics_cards, render_analytics_chart
from components.common import section_title
from utils.data_source import apply_live, load_alerts, load_cameras, load_incidents, load_stations
from utils.live_client import get_live_state


def render() -> None:
    cameras, camera_source = load_cameras()
    alerts, alert_source = load_alerts()
    stations, station_source = load_stations()
    incidents, _incident_source = load_incidents()
    cameras, alerts, _ = apply_live(cameras=cameras, alerts=alerts, state=get_live_state())
    cameras = cameras or []
    alerts = alerts or []

    section_title("Live Overview", "Real-time railway safety monitoring status")
    _source_caption({"cameras": camera_source, "alerts": alert_source, "stations": station_source})
    render_stat_cards(cameras, alerts, stations)

    st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)
    section_title("Live Camera Feeds")
    render_camera_grid(cameras[:6], columns=3, compact=True)

    st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)
    col_left, col_right = st.columns([1.4, 1])
    with col_left:
        render_station_map(stations)
    with col_right:
        render_alert_panel(alerts[:5])

    st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)
    col_a, col_b = st.columns([1, 1.4])
    with col_a:
        render_alert_summary(alerts)
    with col_b:
        render_incident_timeline(incidents)

    st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)
    section_title("Analytics Overview")
    render_analytics_cards(alerts)
    st.caption(
        "Total Passengers, False Alerts, and Response Time are mock values — they are not stored in the database."
    )
    st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)
    render_analytics_chart()
    st.caption(
        "Alerts vs Resolved (Hourly) is mock data — alerts store display times only, not dated hourly history."
    )


def _source_caption(sources: dict[str, str]) -> None:
    if all(value == "api" for value in sources.values()):
        state = get_live_state()
        if state.connected:
            st.caption(f"Live events connected · last id {state.last_event_id}")
        elif state.status == "reconnecting":
            st.caption("Reconnecting to live events…")
        else:
            st.caption("Connected to the API.")
        return
    st.caption("Showing mock data because the backend is unavailable.")

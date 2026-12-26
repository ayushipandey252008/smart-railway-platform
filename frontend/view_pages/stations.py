"""Stations page — list of all monitored stations with search and detail view."""

from __future__ import annotations
import streamlit as st

from components.common import section_title, empty_state
from utils.api import STATUS_COLOR, filter_stations
from utils.data_source import load_stations
from utils.styles import status_badge


@st.dialog("Station Details")
def _station_details_dialog(station: dict) -> None:
    st.markdown(f"### {station['name']}")
    st.markdown(f"**City:** {station['city']}")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f"**Cameras:** {station['cameras']}")
        st.markdown(f"**Active Alerts:** {station['active_alerts']}")
    with c2:
        st.markdown(f"**Crowd Level:** {station['crowd_level']}")
        color = {"Safe": "green", "Warning": "yellow", "Critical": "red"}.get(station["status"], "blue")
        st.markdown(f"**Status:** {status_badge(station['status'], color)}", unsafe_allow_html=True)


def render() -> None:
    section_title("Stations", "All monitored stations across the network")

    all_stations, source = load_stations()
    if source != "api":
        st.caption("Showing mock stations because the backend is unavailable.")
    else:
        st.caption(
            "Camera counts and alert totals are live from the database. "
            "Crowd level is derived from stored camera detections and active alerts, not a passenger census."
        )

    search = st.text_input("Search stations", placeholder="Search by station or city...")
    stations = filter_stations(all_stations, search=search)

    st.markdown(f"<div style='color:#8b98b3; font-size:0.8rem; margin:8px 0;'>{len(stations)} station(s) found</div>", unsafe_allow_html=True)

    if not stations:
        empty_state("No stations match your search.")
        return

    cols = st.columns(3)
    for i, s in enumerate(stations):
        color = STATUS_COLOR.get(s["status"], "#3b82f6")
        badge_color = {"Safe": "green", "Warning": "yellow", "Critical": "red"}.get(s["status"], "blue")
        with cols[i % 3]:
            st.markdown(
                f"""
                <div class="rw-card" style="margin-bottom:10px;">
                    <div style="font-weight:700;">{s['name']}</div>
                    <div style="font-size:0.78rem; color:#8b98b3;">{s['city']}</div>
                    <div style="margin-top:8px; font-size:0.8rem;">📹 {s['cameras']} cameras &nbsp; 🚨 {s['active_alerts']} alerts</div>
                    <div style="margin-top:6px;">{status_badge(s['status'], badge_color)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if st.button("View Details", key=f"station_{s['name']}", use_container_width=True):
                _station_details_dialog(s)

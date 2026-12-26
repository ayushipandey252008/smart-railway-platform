"""Alerts management page — full list with filters and status actions."""

from __future__ import annotations
import streamlit as st

from components.alert_panel import render_alert_row
from components.common import section_title, empty_state
from utils.api import filter_alerts
from utils.data_source import apply_live, load_alerts
from utils.helpers import unique_values
from utils.live_client import get_live_state


def render() -> None:
    section_title("Alerts", "Manage and track all AI-generated safety alerts")

    alerts, source = load_alerts()
    alerts, _, _ = apply_live(alerts=alerts, state=get_live_state())
    alerts = alerts or []
    if source != "api":
        st.caption("Showing mock alerts because the backend is unavailable.")
    severities = ["All"] + unique_values(alerts, "severity")
    stations = ["All"] + unique_values(alerts, "station")
    platforms = ["All"] + unique_values(alerts, "platform")
    types_ = ["All"] + unique_values(alerts, "type")
    statuses = ["All", "Active", "Acknowledged", "Resolved"]

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        severity = st.selectbox("Severity", severities)
    with c2:
        station = st.selectbox("Station", stations)
    with c3:
        platform = st.selectbox("Platform", platforms)
    with c4:
        alert_type = st.selectbox("Alert Type", types_)
    with c5:
        status = st.selectbox("Status", statuses)

    search = st.text_input("Search alerts", placeholder="Search by type, station, camera...")

    filtered = filter_alerts(
        alerts,
        severity=severity, station=station, platform=platform,
        alert_type=alert_type, status=status, search=search,
    )

    st.markdown(f"<div style='color:#8b98b3; font-size:0.8rem; margin:8px 0;'>{len(filtered)} alert(s) found</div>", unsafe_allow_html=True)

    if filtered:
        for alert in filtered:
            render_alert_row(alert)
    else:
        empty_state("No alerts match the selected filters.")

"""Analytics page — deeper analytics overview view."""

from __future__ import annotations
import streamlit as st

from components.common import section_title
from components.analytics import render_analytics_cards, render_analytics_chart
from components.alert_summary import render_alert_summary
from components.incident_timeline import render_incident_timeline
from utils.data_source import apply_live, load_alerts, load_incidents
from utils.live_client import get_live_state


def render() -> None:
    section_title("Analytics", "Trends and performance across the monitoring network")

    alerts, alert_source = load_alerts()
    incidents, _incident_source = load_incidents()
    _, alerts, _ = apply_live(alerts=alerts, state=get_live_state())
    alerts = alerts or []
    if alert_source != "api":
        st.caption("Showing mock analytics because the backend is unavailable.")

    render_analytics_cards(alerts)
    st.caption(
        "Total Passengers, False Alerts, and Response Time are mock values — they are not stored in the database."
    )

    st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)
    render_analytics_chart()
    st.caption(
        "Alerts vs Resolved (Hourly) is mock data — alerts store display times only, not dated hourly history."
    )

    st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)
    col_a, col_b = st.columns([1, 1.4])
    with col_a:
        render_alert_summary(alerts)
    with col_b:
        render_incident_timeline(incidents)

"""Sidebar navigation + Quick Actions."""

from __future__ import annotations
import streamlit as st
from components.modals import (
    broadcast_message_dialog,
    record_incident_dialog,
    emergency_alarm_dialog,
)

NAV_ITEMS = [
    ("Dashboard", "🏠"),
    ("Live Monitoring", "📹"),
    ("Alerts", "🚨"),
    ("Stations", "🚉"),
    ("Cameras", "🎥"),
    ("Reports", "📄"),
    ("Analytics", "📊"),
    ("Users", "👤"),
    ("Settings", "⚙️"),
]


def render_sidebar() -> None:
    if "active_page" not in st.session_state:
        st.session_state["active_page"] = "Dashboard"

    with st.sidebar:
        st.markdown(
            '<div style="font-weight:700; font-size:0.95rem; padding:6px 0 12px 0;">NAVIGATION</div>',
            unsafe_allow_html=True,
        )

        for label, icon in NAV_ITEMS:
            is_active = st.session_state["active_page"] == label
            if st.button(
                f"{icon}  {label}",
                key=f"nav_{label}",
                use_container_width=True,
                type="primary" if is_active else "secondary",
            ):
                st.session_state["active_page"] = label
                st.rerun()

        st.markdown('<hr class="rw-divider"/>', unsafe_allow_html=True)
        st.markdown(
            '<div style="font-weight:700; font-size:0.95rem; padding:6px 0 12px 0;">QUICK ACTIONS</div>',
            unsafe_allow_html=True,
        )

        if st.button("📢  Broadcast Message", use_container_width=True, key="qa_broadcast"):
            broadcast_message_dialog()
        if st.button("📝  Record Incident", use_container_width=True, key="qa_incident"):
            record_incident_dialog()
        if st.button("🚨  Emergency Alarm", use_container_width=True, key="qa_alarm"):
            emergency_alarm_dialog()

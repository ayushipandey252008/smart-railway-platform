"""Recent alerts panel with clickable alert details dialog."""

from __future__ import annotations
import streamlit as st
from utils.styles import severity_to_color, status_badge
from components.modals import alert_details_dialog

SEVERITY_ICON = {"High": "🔴", "Medium": "🟠", "Low": "🟢"}


def render_alert_row(alert: dict) -> None:
    color = severity_to_color(alert["severity"])
    st.markdown(
        f"""
        <div class="rw-card" style="padding:10px 14px; margin-bottom:8px;">
            <div style="display:flex; justify-content:space-between; align-items:center;">
                <div>
                    <span style="font-weight:600;">{SEVERITY_ICON.get(alert['severity'], '⚪')} {alert['type']}</span>
                    <div style="font-size:0.72rem; color:#8b98b3; margin-top:2px;">
                        {alert['time']} · {alert['platform']} · {alert['camera']}
                    </div>
                </div>
                <div>{status_badge(alert['severity'], color)}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if st.button("View Details", key=f"alert_view_{alert['id']}", use_container_width=True):
        alert_details_dialog(alert["id"])


def render_alert_panel(alerts: list[dict], title: str = "Recent Alerts") -> None:
    st.markdown(f'<div class="rw-card-title" style="font-size:0.95rem; margin-bottom:10px;">{title}</div>', unsafe_allow_html=True)
    for alert in alerts:
        render_alert_row(alert)

"""Top header bar: logo/title on the left, system status and clock on the right."""

from __future__ import annotations
import streamlit as st
from utils.api import fetch_health
from utils.auth_session import clear_session, current_user, is_mock_session
from utils.helpers import current_date_str, current_time_str


def _system_status() -> tuple[str, str]:
    """Return (label, color). Never claims a live system when the API is down."""
    if is_mock_session():
        return "● MOCK DATA", "#f59e0b"
    health = fetch_health()
    if not health:
        return "● BACKEND OFFLINE", "#ef4444"
    if health.get("inference_mock"):
        return "● API ONLINE · MOCK DETECTOR", "#f59e0b"
    return "● SYSTEM ONLINE", "#22c55e"


def render_header(*, show_user_menu: bool = True) -> None:
    date_str = current_date_str()
    time_str = current_time_str()
    status_label, status_color = _system_status()

    st.markdown(
        f"""
        <div style="
            display:flex; justify-content:space-between; align-items:center;
            background:#0f172a; border:1px solid #243049; border-radius:10px;
            padding:12px 20px; margin-bottom:16px;">
            <div style="display:flex; align-items:center; gap:14px;">
                <div style="
                    width:44px; height:44px; border-radius:8px; background:#1e3a5f;
                    display:flex; align-items:center; justify-content:center;
                    font-size:1.3rem; border:1px solid #3b82f6;">🚆</div>
                <div>
                    <div style="font-size:0.75rem; letter-spacing:0.08em; color:#8b98b3;">INDIAN RAILWAYS</div>
                    <div class="rw-header-title">SMART RAILWAY AI PLATFORM</div>
                </div>
            </div>
            <div style="display:flex; align-items:center; gap:22px;">
                <div style="font-size:0.85rem;">
                    <span style="color:{status_color}; font-weight:700;">{status_label}</span>
                </div>
                <div style="text-align:right; font-size:0.8rem; color:#8b98b3; line-height:1.3;">
                    <div>{date_str}</div>
                    <div>{time_str}</div>
                </div>
                <div style="font-size:0.8rem; color:#8b98b3; border-left:1px solid #243049; padding-left:18px;">
                    RPF Control Room
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not show_user_menu:
        return

    user = current_user()
    if user is None:
        return

    display_name = f"{user.get('name', 'User')} (You)"

    def _on_account_menu() -> None:
        if st.session_state.get("admin_dropdown") == "Sign out":
            clear_session()

    with st.container():
        cols = st.columns([6, 1.2])
        with cols[1]:
            st.selectbox(
                "Account",
                [display_name, "Sign out"],
                key="admin_dropdown",
                label_visibility="collapsed",
                on_change=_on_account_menu,
            )

"""
Smart Railway AI Platform
=========================
Entry point for the Streamlit application. Run with:

    streamlit run app.py

This file only wires together the header, sidebar, and the currently
active page. All real UI logic lives in `components/` and `view_pages/`.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Packages still import as `components`, `view_pages`, `data`, and `utils`.
# After moving them under frontend/, add that folder to sys.path so those
# imports keep working without rewriting every UI file.
_FRONTEND_DIR = Path(__file__).resolve().parent / "frontend"
if str(_FRONTEND_DIR) not in sys.path:
    sys.path.insert(0, str(_FRONTEND_DIR))

import streamlit as st

from utils.styles import inject_global_css
from utils.database import init_db
from utils.auth_session import is_authenticated, restore_session
from utils.live_client import drain_live_notices, start_live_listener
from components.header import render_header
from components.login import render_login
from components.sidebar import render_sidebar

from view_pages import (
    dashboard,
    live_monitoring,
    alerts,
    stations,
    cameras,
    reports,
    analytics,
    users,
    settings,
)

st.set_page_config(
    page_title="Smart Railway AI Platform",
    page_icon="🚆",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Initialize the (optional) local SQLite database. The app works fine even
# if this silently does nothing meaningful yet, since all pages fall back
# to mock data.
try:
    init_db()
except Exception:
    pass

inject_global_css()
restore_session()

if not is_authenticated():
    render_header(show_user_menu=False)
    render_login()
    st.stop()

render_header()
render_sidebar()
live_state = start_live_listener()
for notice in drain_live_notices(live_state):
    st.toast(notice)

PAGE_ROUTER = {
    "Dashboard": dashboard.render,
    "Live Monitoring": live_monitoring.render,
    "Alerts": alerts.render,
    "Stations": stations.render,
    "Cameras": cameras.render,
    "Reports": reports.render,
    "Analytics": analytics.render,
    "Users": users.render,
    "Settings": settings.render,
}

active_page = st.session_state.get("active_page", "Dashboard")
render_fn = PAGE_ROUTER.get(active_page, dashboard.render)
render_fn()

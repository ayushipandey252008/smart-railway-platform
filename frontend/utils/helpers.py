"""Small shared helper functions used across pages and components."""

from __future__ import annotations
from datetime import datetime


def current_date_str() -> str:
    return datetime.now().strftime("%A, %d %B %Y")


def current_time_str() -> str:
    return datetime.now().strftime("%I:%M:%S %p")


def set_active_page(page_name: str) -> None:
    """Update the session-state driven navigation target."""
    import streamlit as st

    st.session_state["active_page"] = page_name


def unique_values(records: list[dict], key: str) -> list[str]:
    """Return a sorted list of unique values for `key` across dict records,
    used to populate filter dropdowns from mock data."""
    return sorted({str(r[key]) for r in records if r.get(key)})

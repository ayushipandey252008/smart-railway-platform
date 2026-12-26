"""Users page — basic user directory (no real authentication yet)."""

from __future__ import annotations
import streamlit as st
import pandas as pd

from components.common import section_title
from utils.api import filter_users
from utils.data_source import load_users


def render() -> None:
    section_title("Users", "Control room and field personnel directory")
    st.caption("Directory from the users table when the API is connected. Role-based page permissions are not applied yet.")

    users, source = load_users()
    if source != "api":
        st.caption("Showing mock users because the backend is unavailable.")

    search = st.text_input("Search users", placeholder="Search by name, role, or station...")
    users = filter_users(users, search=search)

    if not users:
        st.info("No users match your search.")
        return

    df = pd.DataFrame(users)[["name", "role", "station", "status", "last_login"]]
    df.columns = ["Name", "Role", "Station", "Status", "Last Login"]
    st.dataframe(df, use_container_width=True, hide_index=True)

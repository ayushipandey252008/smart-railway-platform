"""Login form shown when no authenticated session exists."""

from __future__ import annotations

import streamlit as st

from utils.api import AuthError, BackendUnavailable, healthcheck, login
from utils.auth_session import set_mock_session, set_session


def render_login() -> None:
    st.markdown(
        """
        <style>
        section[data-testid="stSidebar"] {display: none;}
        </style>
        """,
        unsafe_allow_html=True,
    )

    left, center, right = st.columns([1, 1.2, 1])
    with center:
        st.markdown(
            """
            <div class="rw-card" style="margin-top:28px;">
                <div class="rw-card-title">Control Room Sign In</div>
                <div style="font-size:1.15rem; font-weight:700; margin-bottom:6px;">Authenticate to continue</div>
                <div style="font-size:0.8rem; color:#8b98b3;">Use your directory name and password.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)

        with st.form("login_form"):
            username = st.text_input("Username", placeholder="Rajesh Kumar")
            password = st.text_input("Password", type="password", placeholder="Enter password")
            submitted = st.form_submit_button("Sign In", type="primary", use_container_width=True)

        if submitted:
            if not username.strip() or not password:
                st.error("Enter a username and password.")
                return
            try:
                result = login(username.strip(), password)
            except AuthError as exc:
                st.error(str(exc))
                return
            except BackendUnavailable:
                st.error("Could not reach the authentication API. Is the backend running?")
                if st.button("Continue with mock data", use_container_width=True):
                    set_mock_session()
                    st.rerun()
                return
            except Exception:
                st.error("Could not reach the authentication API. Is the backend running?")
                return
            set_session(result["access_token"], result["user"])
            st.rerun()

        st.caption("Demo password for seeded users: `railway123`")
        if not healthcheck() and st.button("Continue with mock data", use_container_width=True, key="mock_mode"):
            set_mock_session()
            st.rerun()

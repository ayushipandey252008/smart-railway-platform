"""Streamlit session helpers for JWT auth. Tokens stay in session_state only."""

from __future__ import annotations

from typing import Any

import streamlit as st

from utils.api import AuthError, BackendUnavailable, fetch_current_user

TOKEN_KEY = "auth_token"
USER_KEY = "auth_user"
MOCK_KEY = "auth_mock"
QUERY_KEY = "auth"

MOCK_USER = {
    "name": "Rajesh Kumar",
    "role": "Admin",
    "station": "New Delhi",
    "status": "Active",
    "last_login": "Today",
}


def current_user() -> dict[str, Any] | None:
    user = st.session_state.get(USER_KEY)
    return user if isinstance(user, dict) else None


def current_token() -> str | None:
    token = st.session_state.get(TOKEN_KEY)
    return token if token else None


def is_mock_session() -> bool:
    return bool(st.session_state.get(MOCK_KEY))


def is_authenticated() -> bool:
    if current_user() is None:
        return False
    return is_mock_session() or bool(current_token())


def set_session(token: str, user: dict[str, Any], *, mock: bool = False) -> None:
    st.session_state[TOKEN_KEY] = "" if mock else token
    st.session_state[USER_KEY] = user
    st.session_state[MOCK_KEY] = mock
    st.session_state["_auth_validated"] = not mock
    _drop_query_token()


def set_mock_session(user: dict[str, Any] | None = None) -> None:
    set_session("", user or dict(MOCK_USER), mock=True)


def clear_session() -> None:
    st.session_state.pop(TOKEN_KEY, None)
    st.session_state.pop(USER_KEY, None)
    st.session_state.pop(MOCK_KEY, None)
    st.session_state.pop("_auth_validated", None)
    st.session_state.pop("admin_dropdown", None)
    st.session_state.pop("live_thread_started", None)
    _drop_query_token()


def restore_session() -> None:
    _drop_query_token()
    if not is_authenticated():
        return
    if is_mock_session() or not current_token():
        return
    if st.session_state.get("_auth_validated"):
        return
    try:
        user = fetch_current_user(current_token() or "")
    except AuthError:
        clear_session()
        return
    except BackendUnavailable:
        return
    except Exception:
        return
    st.session_state[USER_KEY] = user
    st.session_state["_auth_validated"] = True


def _drop_query_token() -> None:
    try:
        params = st.query_params
    except Exception:
        return
    if QUERY_KEY in params:
        del params[QUERY_KEY]

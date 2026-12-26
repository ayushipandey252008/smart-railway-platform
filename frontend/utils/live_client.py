"""Background WebSocket listener for Streamlit. Tickets and JWTs are never logged."""

from __future__ import annotations

import json
import logging
import threading
import time
from typing import Any

from utils.api import AuthError, BackendUnavailable, get_api_base, issue_ws_ticket, websocket_url
from utils.auth_session import current_token, is_mock_session
from utils.live_events import LiveAuthError, LiveState, decide_reconnect, handshake, iter_socket_messages

logger = logging.getLogger(__name__)

_LOCK = threading.Lock()
_THREADS: dict[str, threading.Event] = {}


def get_live_state() -> LiveState:
    import streamlit as st

    if "live_state" not in st.session_state:
        st.session_state["live_state"] = LiveState()
    return st.session_state["live_state"]


def start_live_listener() -> LiveState:
    state = get_live_state()
    if is_mock_session():
        state.status = "mock"
        return state
    token = current_token()
    if not token:
        state.status = "disconnected"
        return state
    key = "listener"
    with _LOCK:
        import streamlit as st

        if st.session_state.get("live_thread_started"):
            return state
        stop = threading.Event()
        _THREADS[key] = stop
        thread = threading.Thread(
            target=_run_loop,
            args=(token, state, stop),
            name="railway-ws-events",
            daemon=True,
        )
        st.session_state["live_thread_started"] = True
        thread.start()
    return state


def drain_live_notices(state: LiveState | None = None) -> list[str]:
    current = state or get_live_state()
    return current.pop_notices()


def _run_loop(token: str, state: LiveState, stop: threading.Event) -> None:
    attempt = 0
    while not stop.is_set():
        try:
            ticket_payload = issue_ws_ticket(token, last_event_id=state.last_event_id)
            ticket = str(ticket_payload.get("ticket") or "")
            if not ticket:
                raise LiveAuthError("Not authenticated", code=4401)
            logger.info("websocket ticket issued last_event_id=%s", state.last_event_id)
            _session(ticket, state, stop)
            attempt = 0
            decision = decide_reconnect(None, state.last_event_id, attempt)
        except LiveAuthError as exc:
            decision = decide_reconnect(exc.code, state.last_event_id, attempt, detail=exc.detail)
            logger.info("websocket auth failed code=%s", exc.code)
        except (AuthError, BackendUnavailable, OSError, TimeoutError) as exc:
            decision = decide_reconnect(None, state.last_event_id, attempt, detail=str(exc))
            logger.info("websocket reconnect scheduled delay=%s", decision.delay_seconds)
        except Exception:
            decision = decide_reconnect(None, state.last_event_id, attempt)
            logger.info("websocket session ended")
        if decision.action == "stop":
            with state.lock:
                state.connected = False
                state.status = "stopped"
            return
        with state.lock:
            state.connected = False
            state.status = "reconnecting"
        if decision.delay_seconds:
            stop.wait(decision.delay_seconds)
        attempt += 1


def _session(ticket: str, state: LiveState, stop: threading.Event) -> None:
    adapter = _open_socket()
    try:
        handshake(adapter.send_json, adapter.recv_json, ticket)
        with state.lock:
            state.connected = True
            state.status = "connected"
        iter_socket_messages(
            adapter.recv_json,
            adapter.send_json,
            state,
            should_stop=stop.is_set,
        )
    finally:
        adapter.close()
        with state.lock:
            state.connected = False


class _Socket:
    def __init__(self, connection: Any) -> None:
        self._connection = connection

    def send_json(self, message: dict[str, Any]) -> None:
        payload = json.dumps(message)
        send = getattr(self._connection, "send", None)
        if send is None:
            raise LiveAuthError("WebSocket send is unavailable")
        send(payload)

    def recv_json(self) -> dict[str, Any]:
        raw = self._connection.recv()
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        data = json.loads(raw)
        return data if isinstance(data, dict) else {}

    def close(self) -> None:
        close = getattr(self._connection, "close", None)
        if close:
            close()


def _open_socket() -> _Socket:
    url = websocket_url(get_api_base())
    try:
        from websockets.sync.client import connect

        return _Socket(connect(url, open_timeout=5, close_timeout=2, max_size=2**20))
    except ImportError:
        pass
    import asyncio

    try:
        import websockets
    except ImportError as exc:
        raise BackendUnavailable("WebSocket client is unavailable") from exc

    loop = asyncio.new_event_loop()
    connection = loop.run_until_complete(websockets.connect(url, open_timeout=5, max_size=2**20))
    return _Socket(_AsyncBridge(loop, connection))


class _AsyncBridge:
    def __init__(self, loop: Any, connection: Any) -> None:
        self._loop = loop
        self._connection = connection

    def send(self, payload: str) -> None:
        self._loop.run_until_complete(self._connection.send(payload))

    def recv(self) -> str:
        return self._loop.run_until_complete(self._connection.recv())

    def close(self) -> None:
        self._loop.run_until_complete(self._connection.close())
        self._loop.close()

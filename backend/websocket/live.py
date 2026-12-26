"""WebSocket endpoint for live detections, alerts, cameras, and crowd risk."""

from __future__ import annotations

import asyncio
import logging
from typing import Any
from uuid import uuid4

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from ..services.event_manager import EventManager, LiveEvent, TOPICS
from .auth import (
    RedactSecretsFilter,
    WebSocketAuthError,
    query_has_credential,
    ticket_from_message,
    user_from_ticket,
)
from .tickets import WebSocketTicketStore

logger = logging.getLogger(__name__)
logger.addFilter(RedactSecretsFilter())

router = APIRouter(tags=["websocket"])

HEARTBEAT_SECONDS = 20.0
AUTH_WAIT_SECONDS = 1.0


@router.websocket("/ws/events")
async def events_socket(websocket: WebSocket) -> None:
    await websocket.accept()
    manager: EventManager | None = getattr(websocket.app.state, "events", None)
    tickets: WebSocketTicketStore | None = getattr(websocket.app.state, "ws_tickets", None)
    if manager is None or tickets is None:
        await websocket.send_json({"type": "error", "payload": {"detail": "Event service unavailable"}})
        await websocket.close(code=1013)
        return

    if query_has_credential(websocket):
        logger.info("websocket rejected reason=credentials_in_query")
        await websocket.send_json(
            {
                "type": "error",
                "payload": {
                    "detail": "Do not put tokens or tickets in the WebSocket URL. "
                    "POST /api/auth/ws-ticket then send {type:auth, ticket:...}."
                },
            }
        )
        await websocket.close(code=4401)
        return

    connection_id = uuid4().hex
    try:
        user, redeemed = await _authenticate(websocket, tickets)
    except WebSocketAuthError as exc:
        await websocket.send_json({"type": "error", "payload": {"detail": exc.detail}})
        await websocket.close(code=exc.code)
        return

    last_event_id = redeemed.last_event_id
    topics = list(redeemed.topics) if redeemed.topics else None
    conn_id, queue, replay = manager.subscribe(
        topics=topics,
        last_event_id=last_event_id,
        user=user.get("name") or "",
        connection_id=connection_id,
    )
    await websocket.send_json(
        {
            "type": "hello",
            "payload": {
                "connection_id": conn_id,
                "user": user.get("name"),
                "heartbeat_seconds": HEARTBEAT_SECONDS,
                "last_event_id": last_event_id,
                "replayed": len(replay),
                "topics": list(topics) if topics else list(TOPICS),
            },
        }
    )
    try:
        for event in replay:
            await websocket.send_json(event.as_dict())
        await _session_loop(websocket, queue)
    except WebSocketDisconnect:
        logger.info("websocket disconnected id=%s user=%s", conn_id, user.get("name"))
    except Exception:
        logger.exception("websocket session failed id=%s", conn_id)
    finally:
        manager.unsubscribe(conn_id)


async def _authenticate(websocket: WebSocket, store: WebSocketTicketStore) -> tuple[dict[str, Any], Any]:
    try:
        message = await asyncio.wait_for(websocket.receive_json(), timeout=AUTH_WAIT_SECONDS)
    except (asyncio.TimeoutError, WebSocketDisconnect) as exc:
        raise WebSocketAuthError("Not authenticated", code=4401) from exc
    ticket = ticket_from_message(message if isinstance(message, dict) else None)
    if not ticket:
        raise WebSocketAuthError("Not authenticated", code=4401)
    return user_from_ticket(store, ticket)


async def _session_loop(websocket: WebSocket, queue: asyncio.Queue) -> None:
    sender = asyncio.create_task(_send_loop(websocket, queue), name="ws-send")
    receiver = asyncio.create_task(_recv_loop(websocket), name="ws-recv")
    try:
        done, pending = await asyncio.wait({sender, receiver}, return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            exc = task.exception()
            if exc and not isinstance(exc, WebSocketDisconnect):
                raise exc
            if isinstance(exc, WebSocketDisconnect):
                raise exc
    finally:
        sender.cancel()
        receiver.cancel()
        for task in (sender, receiver):
            try:
                await task
            except (asyncio.CancelledError, WebSocketDisconnect):
                pass


async def _send_loop(websocket: WebSocket, queue: asyncio.Queue) -> None:
    while True:
        try:
            item = await asyncio.wait_for(queue.get(), timeout=HEARTBEAT_SECONDS)
        except asyncio.TimeoutError:
            await websocket.send_json({"type": "ping", "payload": {"heartbeat_seconds": HEARTBEAT_SECONDS}})
            continue
        if item is None:
            return
        if isinstance(item, LiveEvent):
            await websocket.send_json(item.as_dict())
        else:
            await websocket.send_json(item)


async def _recv_loop(websocket: WebSocket) -> None:
    while True:
        message = await websocket.receive_json()
        if not isinstance(message, dict):
            continue
        kind = message.get("type")
        if kind in {"pong", "ping"}:
            if kind == "ping":
                await websocket.send_json({"type": "pong"})
            continue
        if kind == "subscribe":
            await websocket.send_json(
                {
                    "type": "info",
                    "payload": {"detail": "Request a new ticket with topics to resubscribe."},
                }
            )

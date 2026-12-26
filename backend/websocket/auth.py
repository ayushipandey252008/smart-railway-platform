"""WebSocket ticket auth. JWTs and tickets are never read from query strings."""

from __future__ import annotations

import logging
import re
from typing import Any

from fastapi import WebSocket

from ..auth import get_user_by_name, public_user
from .tickets import TicketError, WebSocketTicketStore

logger = logging.getLogger(__name__)

_SECRET_IN_TEXT = re.compile(
    r"(?i)"
    r"(bearer\s+)[a-z0-9._\-+=/]+|"
    r"((?:ticket|token|access_token)=)[^&\s\"']+|"
    r"(eyj[a-z0-9_\-]+=*\.[a-z0-9_\-]+=*\.[a-z0-9_\-]+=*)"
)
_STANDALONE_SECRET = re.compile(r"^[A-Za-z0-9_-]{40,}$")


class WebSocketAuthError(Exception):
    def __init__(self, detail: str, code: int = 4401) -> None:
        super().__init__(detail)
        self.detail = detail
        self.code = code


class RedactSecretsFilter(logging.Filter):
    """Scrub JWTs and tickets if they ever appear in a log record."""

    def filter(self, record: logging.LogRecord) -> bool:
        if record.args:
            if isinstance(record.args, dict):
                record.args = {key: _redact_value(value) for key, value in record.args.items()}
            else:
                record.args = tuple(_redact_value(item) for item in record.args)
        elif isinstance(record.msg, str):
            record.msg = redact_secrets(record.msg)
        return True


def redact_secrets(value: str) -> str:
    return _SECRET_IN_TEXT.sub(_scrub, value)


def _scrub(match: re.Match) -> str:
    if match.group(1):
        return match.group(1) + "***"
    if match.group(2):
        return match.group(2) + "***"
    return "***"


def _redact_value(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    if _STANDALONE_SECRET.match(value):
        return "***"
    return redact_secrets(value)


def install_secret_redaction() -> None:
    """Attach redaction to auth, ticket, and access loggers. Safe to call twice."""
    filt = RedactSecretsFilter()
    for name in (
        "uvicorn.access",
        "uvicorn.error",
        "backend.websocket.tickets",
        "backend.websocket.live",
        "backend.websocket.auth",
        "backend.api.auth",
        "backend.auth",
    ):
        target = logging.getLogger(name)
        if not any(isinstance(existing, RedactSecretsFilter) for existing in target.filters):
            target.addFilter(filt)


logger.addFilter(RedactSecretsFilter())
install_secret_redaction()


def query_has_credential(websocket: WebSocket) -> bool:
    params = websocket.query_params
    return bool(params.get("token") or params.get("ticket") or params.get("access_token"))


def ticket_from_message(message: dict | None) -> str | None:
    if not message or message.get("type") != "auth":
        return None
    if message.get("token"):
        # JWT-in-message is not accepted for WebSockets.
        return None
    ticket = message.get("ticket")
    if isinstance(ticket, str) and ticket.strip():
        return ticket.strip()
    return None


def user_from_ticket(store: WebSocketTicketStore, ticket: str) -> tuple[dict[str, Any], Any]:
    try:
        redeemed = store.redeem(ticket)
    except TicketError as exc:
        raise WebSocketAuthError(exc.detail, code=4401) from exc
    user = get_user_by_name(redeemed.user_name)
    if user is None:
        raise WebSocketAuthError("User not found", code=4401)
    if user.get("status") != "Active":
        raise WebSocketAuthError("User is inactive", code=4403)
    return public_user(user), redeemed

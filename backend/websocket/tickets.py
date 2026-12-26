"""Short-lived, single-use WebSocket tickets. The raw secret is never stored."""

from __future__ import annotations

import hashlib
import hmac
import logging
import os
import secrets
import threading
import time
from dataclasses import dataclass

logger = logging.getLogger(__name__)

DEFAULT_TTL_SECONDS = 30.0
MIN_TTL_SECONDS = 5.0
MAX_TTL_SECONDS = 120.0


class TicketError(Exception):
    def __init__(self, detail: str) -> None:
        super().__init__(detail)
        self.detail = detail


@dataclass(frozen=True)
class RedeemedTicket:
    user_name: str
    last_event_id: int
    topics: tuple[str, ...] | None
    issued_at: float
    expires_at: float


@dataclass
class _Record:
    user_name: str
    last_event_id: int
    topics: tuple[str, ...] | None
    issued_at: float
    expires_at: float


class WebSocketTicketStore:
    """In-memory ticket vault. Hash-at-rest, one redeem, then gone."""

    def __init__(self, *, ttl_seconds: float | None = None) -> None:
        if ttl_seconds is None:
            ttl = min(MAX_TTL_SECONDS, max(MIN_TTL_SECONDS, _ttl_from_env()))
        else:
            ttl = max(0.01, float(ttl_seconds))
        self.ttl_seconds = ttl
        self._lock = threading.Lock()
        self._tickets: dict[str, _Record] = {}

    def issue(
        self,
        user_name: str,
        *,
        last_event_id: int = 0,
        topics: list[str] | tuple[str, ...] | None = None,
        now: float | None = None,
    ) -> tuple[str, int, float]:
        if not user_name:
            raise TicketError("Invalid ticket request")
        issued_at = time.time() if now is None else now
        expires_at = issued_at + self.ttl_seconds
        raw = secrets.token_urlsafe(32)
        digest = _digest(raw)
        record = _Record(
            user_name=user_name,
            last_event_id=max(0, int(last_event_id)),
            topics=tuple(topics) if topics else None,
            issued_at=issued_at,
            expires_at=expires_at,
        )
        with self._lock:
            self._purge_locked(issued_at)
            self._tickets[digest] = record
        logger.info(
            "issued websocket ticket user=%s ttl=%s last_event_id=%s",
            user_name,
            int(self.ttl_seconds),
            record.last_event_id,
        )
        return raw, int(self.ttl_seconds), expires_at

    def redeem(self, ticket: str, *, now: float | None = None) -> RedeemedTicket:
        moment = time.time() if now is None else now
        digest = _digest(ticket or "")
        with self._lock:
            record = self._tickets.pop(digest, None)
            self._purge_locked(moment)
        if record is None:
            logger.info("websocket ticket rejected reason=unknown_or_used")
            raise TicketError("Invalid or used ticket")
        if record.expires_at <= moment:
            logger.info("websocket ticket rejected reason=expired user=%s", record.user_name)
            raise TicketError("Ticket expired")
        logger.info("websocket ticket redeemed user=%s", record.user_name)
        return RedeemedTicket(
            user_name=record.user_name,
            last_event_id=record.last_event_id,
            topics=record.topics,
            issued_at=record.issued_at,
            expires_at=record.expires_at,
        )

    def remaining(self) -> int:
        with self._lock:
            return len(self._tickets)

    def _purge_locked(self, now: float) -> None:
        expired = [key for key, record in self._tickets.items() if record.expires_at <= now]
        for key in expired:
            self._tickets.pop(key, None)


def _digest(ticket: str) -> str:
    return hashlib.sha256(ticket.encode("utf-8")).hexdigest()


def tickets_equal(left: str, right: str) -> bool:
    return hmac.compare_digest(left.encode("utf-8"), right.encode("utf-8"))


def _ttl_from_env() -> float:
    raw = os.environ.get("RAILWAY_WS_TICKET_TTL", "").strip()
    if not raw:
        return DEFAULT_TTL_SECONDS
    try:
        return float(raw)
    except ValueError:
        return DEFAULT_TTL_SECONDS

from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Body, Depends, HTTPException, Request, status
from pydantic import BaseModel, Field

from ..auth import (
    create_access_token,
    get_current_user,
    get_user_by_name,
    public_user,
    touch_last_login,
    verify_password,
)
from ..services.event_manager import TOPICS
from ..websocket.tickets import WebSocketTicketStore

router = APIRouter(prefix="/auth", tags=["auth"])


class LoginRequest(BaseModel):
    username: str
    password: str


class UserOut(BaseModel):
    name: str
    role: str | None = None
    station: str | None = None
    status: str | None = None
    last_login: str | None = None


class TokenOut(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserOut


class WsTicketRequest(BaseModel):
    last_event_id: int = Field(0, ge=0)
    topics: list[str] | None = None


class WsTicketOut(BaseModel):
    ticket: str
    expires_in: int
    expires_at: str
    token_type: str = "ws_ticket"
    websocket_path: str = "/ws/events"


@router.post("/login", response_model=TokenOut)
def login(payload: LoginRequest) -> TokenOut:
    username = payload.username.strip()
    user = get_user_by_name(username)
    password_hash = (user or {}).get("password_hash") or ""
    if user is None or not verify_password(payload.password, password_hash):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password",
        )
    if user.get("status") != "Active":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password",
        )
    touch_last_login(user["name"])
    refreshed = get_user_by_name(user["name"]) or user
    return TokenOut(
        access_token=create_access_token(user["name"]),
        user=UserOut.model_validate(public_user(refreshed)),
    )


@router.get("/me", response_model=UserOut)
def me(current_user: dict = Depends(get_current_user)) -> UserOut:
    return UserOut.model_validate(current_user)


@router.post("/ws-ticket", response_model=WsTicketOut)
def issue_ws_ticket(
    request: Request,
    current_user: dict = Depends(get_current_user),
    payload: WsTicketRequest | None = Body(default=None),
) -> WsTicketOut:
    store: WebSocketTicketStore | None = getattr(request.app.state, "ws_tickets", None)
    if store is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="WebSocket tickets are unavailable",
        )
    body = payload or WsTicketRequest()
    topics = None
    if body.topics:
        topics = [topic for topic in body.topics if topic in TOPICS]
        if not topics:
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="Unknown topics")
    raw, expires_in, expires_at = store.issue(
        current_user["name"],
        last_event_id=body.last_event_id,
        topics=topics,
    )
    return WsTicketOut(
        ticket=raw,
        expires_in=expires_in,
        expires_at=datetime.fromtimestamp(expires_at, tz=timezone.utc).isoformat().replace("+00:00", "Z"),
    )

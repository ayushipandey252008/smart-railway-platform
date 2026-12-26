"""Password hashing, JWT tokens, and user lookup for the existing users table."""

from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone
from typing import Any

import bcrypt
import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from .database import get_db, row_to_dict

JWT_SECRET = os.environ.get("RAILWAY_JWT_SECRET", "smart-railway-dev-secret-change-me")
JWT_ALGORITHM = "HS256"
JWT_EXPIRE_HOURS = int(os.environ.get("RAILWAY_JWT_HOURS", "12"))
DEMO_PASSWORD = os.environ.get("RAILWAY_DEMO_PASSWORD", "railway123")

_USER_PUBLIC_COLUMNS = "name, role, station, status, last_login"
_bearer = HTTPBearer(auto_error=False)


def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def verify_password(password: str, password_hash: str) -> bool:
    try:
        return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("utf-8"))
    except (ValueError, TypeError):
        return False


def create_access_token(name: str) -> str:
    now = datetime.now(timezone.utc)
    payload = {
        "sub": name,
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(hours=JWT_EXPIRE_HOURS)).timestamp()),
    }
    return jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGORITHM)


def decode_access_token(token: str) -> str:
    try:
        payload = jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALGORITHM])
    except jwt.ExpiredSignatureError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Session expired",
            headers={"WWW-Authenticate": "Bearer"},
        )
    except jwt.InvalidTokenError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token",
            headers={"WWW-Authenticate": "Bearer"},
        )
    name = payload.get("sub")
    if not name:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return str(name)


def public_user(row: dict[str, Any]) -> dict[str, Any]:
    return {key: row.get(key) for key in ("name", "role", "station", "status", "last_login")}


def ensure_auth_schema() -> None:
    """Add password_hash only if missing. Required to store hashed passwords."""
    from .database import ensure_schema

    ensure_schema()
    with get_db() as conn:
        columns = {row[1] for row in conn.execute("PRAGMA table_info(users)").fetchall()}
        if "password_hash" not in columns:
            conn.execute("ALTER TABLE users ADD COLUMN password_hash TEXT")
        rows = conn.execute(
            "SELECT name, password_hash FROM users WHERE password_hash IS NULL OR password_hash = ''"
        ).fetchall()
        for row in rows:
            conn.execute(
                "UPDATE users SET password_hash = ? WHERE name = ?",
                (hash_password(DEMO_PASSWORD), row["name"]),
            )


def get_user_by_name(name: str) -> dict[str, Any] | None:
    with get_db() as conn:
        row = conn.execute(
            f"SELECT {_USER_PUBLIC_COLUMNS}, password_hash FROM users WHERE name = ?",
            (name,),
        ).fetchone()
        return row_to_dict(row)


def touch_last_login(name: str) -> None:
    stamp = datetime.now().strftime("Today, %I:%M %p")
    with get_db() as conn:
        conn.execute("UPDATE users SET last_login = ? WHERE name = ?", (stamp, name))


def _unauthorized(detail: str) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail=detail,
        headers={"WWW-Authenticate": "Bearer"},
    )


def get_current_user(
    creds: HTTPAuthorizationCredentials | None = Depends(_bearer),
) -> dict[str, Any]:
    if creds is None or creds.scheme.lower() != "bearer":
        raise _unauthorized("Not authenticated")
    name = decode_access_token(creds.credentials)
    user = get_user_by_name(name)
    if user is None:
        raise _unauthorized("User not found")
    if user.get("status") != "Active":
        raise _unauthorized("User is inactive")
    return public_user(user)


def require_admin(current_user: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
    if current_user.get("role") != "Admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Admin role required",
        )
    return current_user

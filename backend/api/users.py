from __future__ import annotations

import sqlite3
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field, field_validator

from ..auth import get_current_user, hash_password, require_admin
from ..database import get_db, row_to_dict, rows_to_dicts

router = APIRouter(prefix="/users", tags=["users"])

UserRole = Literal[
    "Admin",
    "RPF Officer",
    "Station Manager",
    "Control Room Operator",
    "Security Officer",
]
UserStatus = Literal["Active", "Inactive"]

_USER_SELECT = "SELECT name, role, station, status, last_login FROM users"


class UserOut(BaseModel):
    name: str
    role: str | None = None
    station: str | None = None
    status: str | None = None
    last_login: str | None = None


class UserCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    role: UserRole
    station: str = Field(..., min_length=1, max_length=120)
    status: UserStatus = "Active"
    password: str = Field(..., min_length=8, max_length=128)

    @field_validator("name", "station")
    @classmethod
    def strip_required(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("must not be empty")
        return cleaned


class UserUpdate(BaseModel):
    role: UserRole | None = None
    station: str | None = Field(default=None, min_length=1, max_length=120)
    status: UserStatus | None = None
    password: str | None = Field(default=None, min_length=8, max_length=128)

    @field_validator("station")
    @classmethod
    def strip_station(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("must not be empty")
        return cleaned


def _not_found() -> HTTPException:
    return HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found")


def _fetch_user(conn, name: str) -> dict | None:
    row = conn.execute(_USER_SELECT + " WHERE name = ?", (name,)).fetchone()
    return row_to_dict(row)


def _admin_count(conn, *, exclude_name: str | None = None) -> int:
    if exclude_name:
        row = conn.execute(
            "SELECT COUNT(*) FROM users WHERE role = 'Admin' AND name != ?",
            (exclude_name,),
        ).fetchone()
    else:
        row = conn.execute("SELECT COUNT(*) FROM users WHERE role = 'Admin'").fetchone()
    return int(row[0]) if row else 0


@router.get("", response_model=list[UserOut])
def list_users(_user: dict = Depends(get_current_user)) -> list[UserOut]:
    with get_db() as conn:
        rows = conn.execute(_USER_SELECT + " ORDER BY name").fetchall()
        return [UserOut.model_validate(row) for row in rows_to_dicts(rows)]


@router.get("/{id}", response_model=UserOut)
def get_user(id: str, _user: dict = Depends(get_current_user)) -> UserOut:
    with get_db() as conn:
        found = _fetch_user(conn, id)
    if found is None:
        raise _not_found()
    return UserOut.model_validate(found)


@router.post("", response_model=UserOut, status_code=status.HTTP_201_CREATED)
def create_user(payload: UserCreate, _admin: dict = Depends(require_admin)) -> UserOut:
    with get_db() as conn:
        existing = conn.execute("SELECT name FROM users WHERE name = ?", (payload.name,)).fetchone()
        if existing is not None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="A user with this name already exists",
            )
        try:
            conn.execute(
                """
                INSERT INTO users (name, role, station, status, last_login, password_hash)
                VALUES (?, ?, ?, ?, NULL, ?)
                """,
                (
                    payload.name,
                    payload.role,
                    payload.station,
                    payload.status,
                    hash_password(payload.password),
                ),
            )
        except sqlite3.IntegrityError:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid station reference",
            )
        created = _fetch_user(conn, payload.name)
    if created is None:
        raise HTTPException(status_code=500, detail="User was not saved")
    return UserOut.model_validate(created)


@router.patch("/{id}", response_model=UserOut)
def update_user(
    id: str,
    payload: UserUpdate,
    _admin: dict = Depends(require_admin),
) -> UserOut:
    updates = payload.model_dump(exclude_unset=True)
    if not updates:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="No fields to update",
        )

    with get_db() as conn:
        existing = _fetch_user(conn, id)
        if existing is None:
            raise _not_found()

        next_role = updates.get("role", existing.get("role"))
        next_status = updates.get("status", existing.get("status"))
        if existing.get("role") == "Admin" and (next_role != "Admin" or next_status != "Active"):
            if _admin_count(conn, exclude_name=id) == 0:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail="Cannot demote or deactivate the last Admin",
                )

        assignments = []
        values: list = []
        if "role" in updates:
            assignments.append("role = ?")
            values.append(updates["role"])
        if "station" in updates:
            assignments.append("station = ?")
            values.append(updates["station"])
        if "status" in updates:
            assignments.append("status = ?")
            values.append(updates["status"])
        if "password" in updates:
            assignments.append("password_hash = ?")
            values.append(hash_password(updates["password"]))

        values.append(id)
        try:
            conn.execute(f"UPDATE users SET {', '.join(assignments)} WHERE name = ?", values)
        except sqlite3.IntegrityError:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid station reference",
            )
        updated = _fetch_user(conn, id)
    if updated is None:
        raise HTTPException(status_code=500, detail="User was not updated")
    return UserOut.model_validate(updated)


@router.delete("/{id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_user(id: str, admin: dict = Depends(require_admin)) -> None:
    if admin.get("name") == id:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Cannot delete your own account",
        )
    with get_db() as conn:
        existing = _fetch_user(conn, id)
        if existing is None:
            raise _not_found()
        if existing.get("role") == "Admin" and _admin_count(conn) <= 1:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Cannot delete the last Admin",
            )
        conn.execute("DELETE FROM users WHERE name = ?", (id,))

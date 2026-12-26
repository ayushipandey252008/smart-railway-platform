"""SQLite access, transactions, and connection lifecycle for the API."""

from __future__ import annotations

import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from .schema import create_fresh_schema, has_relational_schema, upgrade_relational_schema

DB_PATH = Path(__file__).resolve().parent.parent / "database" / "railway.db"

_local = threading.local()
_init_lock = threading.Lock()
_initialized = False


def configure_connection(conn: sqlite3.Connection) -> sqlite3.Connection:
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA busy_timeout = 5000")
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA synchronous = NORMAL")
    return conn


def get_connection(*, autocommit: bool = False) -> sqlite3.Connection:
    # isolation_level=None applies PRAGMAs (WAL) outside a transaction.
    conn = sqlite3.connect(
        DB_PATH,
        timeout=30,
        isolation_level=None,
        check_same_thread=False,
    )
    configure_connection(conn)
    if not autocommit:
        conn.execute("BEGIN")
    return conn


def init_database() -> None:
    """Open the DB file, apply pragmas, and ensure the relational schema exists."""
    global _initialized
    with _init_lock:
        DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        conn = get_connection()
        try:
            names = {
                row[0]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
                )
            }
            if not names:
                create_fresh_schema(conn)
            else:
                upgrade_relational_schema(conn)
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()
        _initialized = True


def close_database() -> None:
    """Checkpoint WAL and drop any thread-local connection."""
    if DB_PATH.exists():
        conn = get_connection(autocommit=True)
        try:
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        finally:
            conn.close()
    _release_thread_connection()


def _release_thread_connection() -> None:
    conn = getattr(_local, "connection", None)
    if conn is not None:
        try:
            conn.close()
        except sqlite3.Error:
            pass
        _local.connection = None


@contextmanager
def transaction() -> Iterator[sqlite3.Connection]:
    """Request-scoped write transaction: commit on success, rollback on error."""
    conn = get_connection()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


@contextmanager
def get_db() -> Iterator[sqlite3.Connection]:
    """Backward-compatible transaction context used by API modules."""
    with transaction() as conn:
        yield conn


def row_to_dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
    if row is None:
        return None
    return dict(row)


def rows_to_dicts(rows: list[sqlite3.Row]) -> list[dict[str, Any]]:
    return [dict(row) for row in rows]


def ensure_schema() -> None:
    """Create or upgrade schema. Safe to call from tests and startup."""
    init_database()


__all__ = [
    "DB_PATH",
    "close_database",
    "configure_connection",
    "ensure_schema",
    "get_connection",
    "get_db",
    "init_database",
    "row_to_dict",
    "rows_to_dicts",
    "transaction",
]

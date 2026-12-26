"""SQLite backup and restore using the native backup API (WAL-safe)."""

from __future__ import annotations

import argparse
import shutil
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from .database import DB_PATH, close_database, configure_connection, get_connection, init_database

DEFAULT_BACKUP_DIR = Path(__file__).resolve().parent.parent / "database" / "backups"


def _stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def backup_database(destination: Path | None = None) -> Path:
    """Copy the live database to destination via sqlite3.backup()."""
    if not DB_PATH.exists():
        raise FileNotFoundError(f"Database not found: {DB_PATH}")
    if destination is None:
        DEFAULT_BACKUP_DIR.mkdir(parents=True, exist_ok=True)
        destination = DEFAULT_BACKUP_DIR / f"railway-{_stamp()}.db"
    else:
        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)

    source = get_connection(autocommit=True)
    target = sqlite3.connect(destination)
    try:
        configure_connection(target)
        source.backup(target)
        target.commit()
    finally:
        target.close()
        source.close()
    return destination


def restore_database(source: Path, *, destination: Path | None = None) -> Path:
    """Replace the live database with a backup file."""
    source = Path(source)
    if not source.exists():
        raise FileNotFoundError(f"Backup not found: {source}")
    target = Path(destination) if destination is not None else DB_PATH
    close_database()
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        safety = target.with_name(target.stem + f".pre-restore-{_stamp()}.db")
        shutil.copy2(target, safety)
    src_conn = sqlite3.connect(source)
    dst_conn = sqlite3.connect(target)
    try:
        src_conn.backup(dst_conn)
        dst_conn.commit()
    finally:
        src_conn.close()
        dst_conn.close()
    init_database()
    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Backup or restore railway.db")
    sub = parser.add_subparsers(dest="command", required=True)

    backup_parser = sub.add_parser("backup", help="Write a consistent SQLite backup")
    backup_parser.add_argument("path", nargs="?", type=Path, help="Output .db path")

    restore_parser = sub.add_parser("restore", help="Restore railway.db from a backup")
    restore_parser.add_argument("path", type=Path, help="Backup .db path")

    args = parser.parse_args(argv)
    if args.command == "backup":
        written = backup_database(args.path)
        print(written)
        return 0
    written = restore_database(args.path)
    print(written)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

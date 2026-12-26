"""Add detections table for verified inference events.

Revision ID: 20261118_0002
Revises: 20261112_0001
Create Date: 2026-11-18
"""
from __future__ import annotations

revision = "20261118_0002"
down_revision = "20261112_0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    from backend.database import get_connection
    from backend.schema import ensure_detections_table

    conn = get_connection(autocommit=True)
    try:
        conn.execute("BEGIN")
        ensure_detections_table(conn)
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def downgrade() -> None:
    raise NotImplementedError("Detections table downgrade is not supported")

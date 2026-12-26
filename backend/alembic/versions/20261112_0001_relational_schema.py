"""Add foreign keys, indexes, and created_at/updated_at timestamps.

Revision ID: 20261112_0001
Revises:
Create Date: 2026-11-12
"""
from __future__ import annotations

revision = "20261112_0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    from backend.database import get_connection
    from backend.schema import upgrade_relational_schema

    conn = get_connection(autocommit=True)
    try:
        conn.execute("BEGIN")
        upgrade_relational_schema(conn)
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def downgrade() -> None:
    raise NotImplementedError("Relational schema downgrade is not supported")

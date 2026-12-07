"""Add sources.metadata (JSONB) for provenance details that have no column of their own.

Used for: how a date was established (stated on the page vs. page metadata vs. not stated),
a page's "modified" date, the HTTP Last-Modified header, the content type and the
mapping from the assessment's topic names to the current NCERT chapters.

Revision ID: 0002_source_metadata
Revises: 0001_initial
Create Date: 2026-12-07
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0002_source_metadata"
down_revision: str | None = "0001_initial"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "sources",
        sa.Column("metadata", postgresql.JSONB(), server_default="{}", nullable=False),
    )


def downgrade() -> None:
    op.drop_column("sources", "metadata")

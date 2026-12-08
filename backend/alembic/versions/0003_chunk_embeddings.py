"""Add chunk_embeddings: one vector per (chunk, embedding model) for the Cohere migration.

The Cohere vectors (embed-v5.0-fast, 768 dimensions) go into this new table, never into the
column holding the original gemini-embedding-2 vectors, so the two embedding spaces cannot mix
and the Gemini vectors stay intact until the Cohere ones are validated. Retrieval reads only the
rows of the configured model.

knowledge_chunks.embedding / embedding_model / embedding_dim become nullable: existing rows keep
their Gemini vectors unchanged; chunks added later need none. No data is modified or deleted.

Downgrade drops chunk_embeddings and makes the three columns NOT NULL again. That fails if a
chunk without a Gemini vector was added after this migration, rather than deleting anything.

Revision ID: 0003_chunk_embeddings
Revises: 0002_source_metadata
Create Date: 2026-12-07
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import Vector

revision: str = "0003_chunk_embeddings"
down_revision: str | None = "0002_source_metadata"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

EMBEDDING_DIMENSIONS = 768  # frozen at the value of this revision


def upgrade() -> None:
    op.create_table(
        "chunk_embeddings",
        sa.Column("chunk_id", sa.String(128), nullable=False),
        sa.Column("embedding_model", sa.String(128), nullable=False),
        sa.Column("embedding_dim", sa.Integer(), nullable=False),
        sa.Column("embedding", Vector(EMBEDDING_DIMENSIONS), nullable=False),
        sa.Column("content_hash", sa.String(64), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.PrimaryKeyConstraint("chunk_id", "embedding_model", name="pk_chunk_embeddings"),
        sa.ForeignKeyConstraint(
            ["chunk_id"],
            ["knowledge_chunks.chunk_id"],
            name="fk_chunk_embeddings_chunk_id_knowledge_chunks",
            ondelete="CASCADE",
        ),
        sa.CheckConstraint(
            f"embedding_dim = {EMBEDDING_DIMENSIONS}", name="ck_chunk_embeddings_embedding_dim"
        ),
    )
    op.create_index("ix_chunk_embeddings_embedding_model", "chunk_embeddings", ["embedding_model"])
    op.create_index(
        "ix_chunk_embeddings_embedding_hnsw",
        "chunk_embeddings",
        ["embedding"],
        postgresql_using="hnsw",
        postgresql_ops={"embedding": "vector_cosine_ops"},
    )
    for column, type_ in (
        ("embedding", Vector(EMBEDDING_DIMENSIONS)),
        ("embedding_model", sa.String(128)),
        ("embedding_dim", sa.Integer()),
    ):
        op.alter_column("knowledge_chunks", column, existing_type=type_, nullable=True)


def downgrade() -> None:
    for column, type_ in (
        ("embedding", Vector(EMBEDDING_DIMENSIONS)),
        ("embedding_model", sa.String(128)),
        ("embedding_dim", sa.Integer()),
    ):
        op.alter_column("knowledge_chunks", column, existing_type=type_, nullable=False)
    op.drop_index("ix_chunk_embeddings_embedding_hnsw", table_name="chunk_embeddings")
    op.drop_index("ix_chunk_embeddings_embedding_model", table_name="chunk_embeddings")
    op.drop_table("chunk_embeddings")

"""Academic knowledge base: source provenance, chunks and their embeddings (architecture §7, §9).

Vectors live in ``chunk_embeddings``, one row per (chunk, embedding model), so vectors of
different models can never share a column or be compared with each other. Retrieval reads only
the rows of the configured model.

``knowledge_chunks.embedding`` / ``embedding_model`` / ``embedding_dim`` hold the original
``gemini-embedding-2`` vectors from ingestion (2026-12-07). Since the Gemini-only consolidation
(2026-12-08) retrieval reads the same vectors from ``chunk_embeddings`` (copied by
``scripts.reembed --from-legacy``, verified identical to fresh API output); the legacy columns
are kept unchanged and are never searched. New chunks leave them empty.
"""

from __future__ import annotations

from datetime import date
from typing import Any

from pgvector.sqlalchemy import Vector
from sqlalchemy import CheckConstraint, Date, ForeignKey, Index, Integer, String, Text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.constants import SCHEMA_EMBEDDING_DIMENSIONS
from app.models.base import Base, CreatedAtMixin

SOURCE_CATEGORIES = (
    "ncert_textbook",
    "curriculum",
    "supplementary_nasa",
    "supplementary_isro",
    "supplementary_other",
)


class Source(CreatedAtMixin, Base):
    __tablename__ = "sources"
    __table_args__ = (
        CheckConstraint(
            "category IN (" + ", ".join(f"'{c}'" for c in SOURCE_CATEGORIES) + ")",
            name="category_allowed",
        ),
    )

    source_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    title: Mapped[str] = mapped_column(Text, nullable=False)
    publisher: Mapped[str] = mapped_column(String(255), nullable=False)
    edition: Mapped[str | None] = mapped_column(String(128))
    # Free text on purpose: sources give "2026", "2024-03-12" or nothing at all.
    publication_date: Mapped[str | None] = mapped_column(String(32))
    chapter: Mapped[str | None] = mapped_column(String(32))
    url: Mapped[str] = mapped_column(Text, nullable=False)
    access_date: Mapped[date] = mapped_column(Date, nullable=False)
    category: Mapped[str] = mapped_column(String(32), nullable=False)
    license_note: Mapped[str | None] = mapped_column(Text)
    sha256: Mapped[str | None] = mapped_column(String(64))
    curriculum_topic: Mapped[str | None] = mapped_column(String(128))
    # "metadata" is reserved on declarative classes (see KnowledgeChunk.chunk_metadata).
    source_metadata: Mapped[dict[str, Any]] = mapped_column(
        "metadata", JSONB, nullable=False, server_default="{}"
    )

    chunks: Mapped[list[KnowledgeChunk]] = relationship(back_populates="source")


class KnowledgeChunk(CreatedAtMixin, Base):
    __tablename__ = "knowledge_chunks"
    __table_args__ = (
        Index("ix_knowledge_chunks_source_id", "source_id"),
        Index(
            "ix_knowledge_chunks_embedding_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
        CheckConstraint(
            "page_start IS NULL OR page_end IS NULL OR page_end >= page_start", name="page_range"
        ),
    )

    chunk_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    source_id: Mapped[str] = mapped_column(
        ForeignKey("sources.source_id", ondelete="CASCADE"), nullable=False
    )
    text: Mapped[str] = mapped_column(Text, nullable=False)
    chapter: Mapped[str | None] = mapped_column(String(32))
    section: Mapped[str | None] = mapped_column(String(32))
    section_title: Mapped[str | None] = mapped_column(Text)
    page_start: Mapped[int | None] = mapped_column(Integer)
    page_end: Mapped[int | None] = mapped_column(Integer)
    token_count: Mapped[int | None] = mapped_column(Integer)
    # Legacy gemini-embedding-2 vectors (see module docstring). Never read by retrieval.
    embedding: Mapped[list[float] | None] = mapped_column(Vector(SCHEMA_EMBEDDING_DIMENSIONS))
    embedding_model: Mapped[str | None] = mapped_column(String(128))
    embedding_dim: Mapped[int | None] = mapped_column(Integer)
    # "metadata" is reserved on declarative classes, so the attribute name differs from the column.
    chunk_metadata: Mapped[dict[str, Any]] = mapped_column(
        "metadata", JSONB, nullable=False, server_default="{}"
    )
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False)

    source: Mapped[Source] = relationship(back_populates="chunks")
    embeddings: Mapped[list[ChunkEmbedding]] = relationship(
        back_populates="chunk", cascade="all, delete-orphan", passive_deletes=True
    )


class ChunkEmbedding(CreatedAtMixin, Base):
    """One chunk's vector for one embedding model (document input type)."""

    __tablename__ = "chunk_embeddings"
    __table_args__ = (
        Index("ix_chunk_embeddings_embedding_model", "embedding_model"),
        Index(
            "ix_chunk_embeddings_embedding_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
        CheckConstraint(f"embedding_dim = {SCHEMA_EMBEDDING_DIMENSIONS}", name="embedding_dim"),
    )

    chunk_id: Mapped[str] = mapped_column(
        ForeignKey("knowledge_chunks.chunk_id", ondelete="CASCADE"), primary_key=True
    )
    embedding_model: Mapped[str] = mapped_column(String(128), primary_key=True)
    embedding_dim: Mapped[int] = mapped_column(Integer, nullable=False)
    embedding: Mapped[list[float]] = mapped_column(Vector(SCHEMA_EMBEDDING_DIMENSIONS), nullable=False)
    # content_hash of the chunk text this vector was computed from (stale-vector detection).
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False)

    chunk: Mapped[KnowledgeChunk] = relationship(back_populates="embeddings")

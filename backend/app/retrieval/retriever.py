"""Semantic retrieval over ``knowledge_chunks`` with pgvector cosine similarity.

``score`` is cosine similarity (1 - cosine distance), in [-1, 1]; higher is more relevant.
Retrieval refuses to run when the stored chunks were embedded with a different model or
dimension than the query embedder, so vector spaces are never mixed silently.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import KnowledgeChunk, Source


class EmbeddingConfigMismatch(Exception):
    pass


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: str
    source_id: str
    score: float
    text: str
    section: str | None
    section_title: str | None
    page_start: int | None
    page_end: int | None
    category: str
    title: str
    publisher: str
    url: str
    publication_date: str | None
    chapter: str | None
    # Every section the chunk covers (more than one when a small section was merged forward).
    sections: tuple[str, ...] = ()


@dataclass
class RetrievalResult:
    chunks: list[RetrievedChunk]
    top_k: int
    min_score: float | None
    categories: list[str] | None
    candidates: int
    duration_ms: float
    warnings: list[str] = field(default_factory=list)

    def as_diagnostics(self) -> dict[str, Any]:
        return {
            "top_k": self.top_k,
            "threshold": self.min_score,
            "categories": self.categories,
            "candidates": self.candidates,
            "kept": len(self.chunks),
            "duration_ms": round(self.duration_ms, 1),
            "chunks": [{"chunk_id": c.chunk_id, "score": round(c.score, 4)} for c in self.chunks],
        }


def check_embedding_config(db: Session, model: str, dimensions: int) -> None:
    stored = db.execute(select(KnowledgeChunk.embedding_model, KnowledgeChunk.embedding_dim).distinct()).all()
    mismatched = [(m, d) for m, d in stored if (m, d) != (model, dimensions)]
    if mismatched:
        raise EmbeddingConfigMismatch(
            f"knowledge_chunks contain embeddings from {mismatched}, but queries use {(model, dimensions)}. "
            "Re-run ingestion with the current configuration."
        )


def search(
    db: Session,
    query_vector: Sequence[float],
    *,
    embedding_model: str,
    embedding_dim: int,
    top_k: int = 5,
    min_score: float | None = None,
    categories: Sequence[str] | None = None,
    source_ids: Sequence[str] | None = None,
) -> RetrievalResult:
    if len(query_vector) != embedding_dim:
        raise EmbeddingConfigMismatch(f"query vector has {len(query_vector)} dims, expected {embedding_dim}")
    started = time.perf_counter()
    check_embedding_config(db, embedding_model, embedding_dim)

    distance = KnowledgeChunk.embedding.cosine_distance(list(query_vector)).label("distance")
    stmt = (
        select(KnowledgeChunk, Source, distance)
        .join(Source, Source.source_id == KnowledgeChunk.source_id)
        .order_by(distance)
        .limit(top_k)
    )
    if categories:
        stmt = stmt.where(Source.category.in_(list(categories)))
    if source_ids:
        stmt = stmt.where(Source.source_id.in_(list(source_ids)))
    rows = db.execute(stmt).all()

    chunks: list[RetrievedChunk] = []
    for chunk, source, dist in rows:
        score = 1.0 - float(dist)
        if min_score is not None and score < min_score:
            continue
        chunks.append(
            RetrievedChunk(
                chunk_id=chunk.chunk_id,
                source_id=source.source_id,
                score=score,
                text=chunk.text,
                section=chunk.section,
                section_title=chunk.section_title,
                page_start=chunk.page_start,
                page_end=chunk.page_end,
                category=source.category,
                title=source.title,
                publisher=source.publisher,
                url=source.url,
                publication_date=source.publication_date,
                chapter=source.chapter,
                sections=tuple((chunk.chunk_metadata or {}).get("sections") or [chunk.section]),
            )
        )
    return RetrievalResult(
        chunks=chunks,
        top_k=top_k,
        min_score=min_score,
        categories=list(categories) if categories else None,
        candidates=len(rows),
        duration_ms=(time.perf_counter() - started) * 1000,
    )

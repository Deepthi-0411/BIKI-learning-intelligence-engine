"""Write sources and embedded chunks to PostgreSQL, idempotently.

Per source, in one transaction:

* ``sources`` row: inserted or updated from the manifest and the acquisition log.
* ``knowledge_chunks``: a chunk whose ID and content hash are unchanged and that already has a
  vector of the configured embedding model (``chunk_embeddings``) is left alone (and not
  re-embedded). New or changed chunks are embedded and upserted, and their vector row for this
  model is written. Chunks of this source that the current chunking no longer produces are
  deleted (their vectors go with them). The legacy Gemini vector columns are never written.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.ingestion.acquire import Acquisition
from app.ingestion.chunker import Chunk
from app.ingestion.embedder import GeminiEmbedder
from app.ingestion.manifest import SourceSpec
from app.models import ChunkEmbedding, KnowledgeChunk, Source


@dataclass
class LoadResult:
    source_id: str
    inserted: int = 0
    updated: int = 0
    unchanged: int = 0
    deleted: int = 0


def chunk_title(source_title: str, category: str, section: str | None, section_title: str | None) -> str:
    """Title passed to the embedding model with each chunk (unchanged since M4)."""
    where = f"Section {section} " if category == "ncert_textbook" else ""
    return f"{source_title} | {where}{section_title}"


def embedding_title(spec: SourceSpec, chunk: Chunk) -> str:
    return chunk_title(spec.title, spec.category, chunk.section, chunk.section_title)


def upsert_vector(
    db: Session, chunk_id: str, model: str, dimensions: int, vector: list[float], content_hash: str
) -> None:
    """Insert or replace the (chunk, model) vector row. Never touches another model's vectors."""
    row = db.get(ChunkEmbedding, (chunk_id, model))
    if row is None:
        db.add(
            ChunkEmbedding(
                chunk_id=chunk_id,
                embedding_model=model,
                embedding_dim=dimensions,
                embedding=vector,
                content_hash=content_hash,
            )
        )
    else:
        row.embedding, row.embedding_dim, row.content_hash = vector, dimensions, content_hash


def upsert_source(db: Session, spec: SourceSpec, acq: Acquisition, parsed_title: str | None) -> Source:
    metadata: dict[str, Any] = {
        "date_basis": spec.date_basis,
        "modified_date": spec.modified_date,
        "format": spec.format,
        "final_url": acq.final_url,
        "http_last_modified": acq.http_last_modified,
        "size_bytes": acq.size_bytes,
        "accessed_at": acq.accessed_at,
        "curriculum_connection": spec.curriculum_connection,
        "book_pages": spec.book_pages,
        "parsed_title": parsed_title,
    }
    values = {
        "title": spec.title,
        "publisher": spec.publisher,
        "edition": spec.edition,
        "publication_date": spec.publication_date,
        "chapter": spec.chapter,
        "url": str(spec.url),
        "access_date": date.fromisoformat(acq.access_date),
        "category": spec.category,
        "license_note": spec.license_note,
        "sha256": acq.sha256,
        "curriculum_topic": spec.curriculum_topic,
        "source_metadata": {k: v for k, v in metadata.items() if v is not None},
    }
    source = db.get(Source, spec.source_id)
    if source is None:
        source = Source(source_id=spec.source_id, **values)
        db.add(source)
    else:
        for k, v in values.items():
            setattr(source, k, v)
    db.flush()
    return source


def load_chunks(
    db: Session,
    spec: SourceSpec,
    acq: Acquisition,
    chunks: list[Chunk],
    embedder: GeminiEmbedder,
    parsed_title: str | None = None,
) -> LoadResult:
    result = LoadResult(source_id=spec.source_id)
    try:
        upsert_source(db, spec, acq, parsed_title)
        existing = {
            c.chunk_id: c
            for c in db.scalars(select(KnowledgeChunk).where(KnowledgeChunk.source_id == spec.source_id))
        }

        vectors_of = {
            e.chunk_id: e
            for e in db.scalars(
                select(ChunkEmbedding).where(
                    ChunkEmbedding.chunk_id.in_(list(existing)),
                    ChunkEmbedding.embedding_model == embedder.model,
                )
            )
        }

        def unchanged(c: Chunk) -> bool:
            row, vec = existing.get(c.chunk_id), vectors_of.get(c.chunk_id)
            return (
                row is not None
                and vec is not None
                and row.content_hash == c.content_hash
                and vec.content_hash == c.content_hash
                and vec.embedding_dim == embedder.dimensions
            )

        todo = [c for c in chunks if not unchanged(c)]
        vectors = embedder.embed_documents([(embedding_title(spec, c), c.text) for c in todo])

        for c, vector in zip(todo, vectors, strict=True):
            fields = {
                "source_id": spec.source_id,
                "text": c.text,
                "chapter": spec.chapter,
                "section": c.section[:32],
                "section_title": c.section_title,
                "page_start": c.page_start,
                "page_end": c.page_end,
                "token_count": c.token_count,
                "chunk_metadata": {
                    **c.metadata,
                    "category": spec.category,
                    "curriculum_topic": spec.curriculum_topic,
                },
                "content_hash": c.content_hash,
            }
            row = existing.get(c.chunk_id)
            if row is None:
                db.add(KnowledgeChunk(chunk_id=c.chunk_id, **fields))
                db.flush()
                result.inserted += 1
            else:
                for k, v in fields.items():
                    setattr(row, k, v)
                result.updated += 1
            upsert_vector(db, c.chunk_id, embedder.model, embedder.dimensions, vector, c.content_hash)
        result.unchanged = len(chunks) - len(todo)

        keep = {c.chunk_id for c in chunks}
        stale = [cid for cid in existing if cid not in keep]
        if stale:
            db.execute(delete(KnowledgeChunk).where(KnowledgeChunk.chunk_id.in_(stale)))
        result.deleted = len(stale)
        db.commit()
    except BaseException:
        db.rollback()
        raise
    return result

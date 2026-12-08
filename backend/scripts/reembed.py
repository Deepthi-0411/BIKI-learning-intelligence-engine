"""Re-embed the stored knowledge chunks with the configured embedding model (Cohere migration).

Usage (from backend/, after `alembic upgrade head` (0003) and with COHERE_API_KEY set):
    uv run python -m scripts.reembed --dry-run    # counts only, no API call, nothing written
    uv run python -m scripts.reembed              # embed every chunk, validate, store, verify

What it does:

1. Reads every chunk's stored text from ``knowledge_chunks`` (no parsing, no re-chunking; the
   chunk text, IDs, pages, sections and metadata are not modified).
2. Embeds them as documents (``search_document``) in batches of up to 96, with the same title
   preprocessing as ingestion.
3. Validates every vector before writing anything: one per chunk, the configured dimension,
   finite values, non-zero.
4. Writes all ``chunk_embeddings`` rows for the model in ONE transaction (insert or replace).
   The legacy Gemini vectors in ``knowledge_chunks`` are not touched.
5. Verifies after the commit: one row per chunk for this model, every dimension correct, every
   row's content hash equal to its chunk's, and the Gemini vectors still present.

A JSON record goes to evaluation/results/reembed_<UTC timestamp>.json.
Exit codes: 0 verified · 1 validation or verification failed · 2 configuration error.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.config import BACKEND_DIR, Settings
from app.ingestion.db_loader import chunk_title, upsert_vector
from app.ingestion.embedder import CohereEmbedder, EmbeddingError
from app.models import ChunkEmbedding, KnowledgeChunk, Source

RESULTS_DIR = BACKEND_DIR / "evaluation" / "results"


def load_chunks(db: Session) -> list[tuple[KnowledgeChunk, Source]]:
    rows = db.execute(
        select(KnowledgeChunk, Source)
        .join(Source, Source.source_id == KnowledgeChunk.source_id)
        .order_by(KnowledgeChunk.chunk_id)
    ).all()
    return [(c, s) for c, s in rows]


def validate_vectors(vectors: list[list[float]], expected: int, dimensions: int) -> list[str]:
    problems = []
    if len(vectors) != expected:
        problems.append(f"{len(vectors)} vectors for {expected} chunks")
    for i, v in enumerate(vectors):
        if len(v) != dimensions:
            problems.append(f"vector {i}: {len(v)} dimensions, expected {dimensions}")
        elif not all(math.isfinite(x) for x in v):
            problems.append(f"vector {i}: non-finite value")
        elif not any(v):
            problems.append(f"vector {i}: zero vector")
    return problems


def verify(db: Session, model: str, dimensions: int) -> dict[str, Any]:
    chunks = db.scalar(select(func.count()).select_from(KnowledgeChunk)) or 0
    stored = db.scalar(
        select(func.count()).select_from(ChunkEmbedding).where(ChunkEmbedding.embedding_model == model)
    )
    wrong_dim = db.scalar(
        select(func.count())
        .select_from(ChunkEmbedding)
        .where(ChunkEmbedding.embedding_model == model, ChunkEmbedding.embedding_dim != dimensions)
    )
    stale = db.scalar(
        select(func.count())
        .select_from(ChunkEmbedding)
        .join(KnowledgeChunk, KnowledgeChunk.chunk_id == ChunkEmbedding.chunk_id)
        .where(
            ChunkEmbedding.embedding_model == model,
            ChunkEmbedding.content_hash != KnowledgeChunk.content_hash,
        )
    )
    actual_dims = db.scalar(
        select(func.min(func.vector_dims(ChunkEmbedding.embedding))).where(
            ChunkEmbedding.embedding_model == model
        )
    )
    gemini_vectors = db.scalar(
        select(func.count()).select_from(KnowledgeChunk).where(KnowledgeChunk.embedding.is_not(None))
    )
    return {
        "chunks": chunks,
        "stored_vectors": stored,
        "wrong_dimension": wrong_dim,
        "stale_content_hash": stale,
        "stored_vector_dims": actual_dims,
        "legacy_gemini_vectors_kept": gemini_vectors,
        "ok": bool(chunks)
        and stored == chunks
        and wrong_dim == 0
        and stale == 0
        and actual_dims == dimensions,
    }


def main(argv: list[str] | None = None, out: Callable[[str], None] = print) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    settings = Settings()

    from app.database.session import build_engine, build_session_factory

    engine = build_engine(settings)
    factory = build_session_factory(engine)
    record: dict[str, Any] = {
        "model": settings.cohere_embedding_model,
        "dimensions": settings.cohere_embedding_dimensions,
    }
    try:
        with factory() as db:
            rows = load_chunks(db)
            out(f"{len(rows)} chunks in knowledge_chunks; model {record['model']} ({record['dimensions']}d)")
            if args.dry_run:
                out(json.dumps(verify(db, record["model"], record["dimensions"]), indent=2))
                return 0
            try:
                embedder = CohereEmbedder(settings)
            except EmbeddingError as exc:
                out(f"CONFIG ERROR: {exc}")
                return 2
            started = time.perf_counter()
            items = [(chunk_title(s.title, s.category, c.section, c.section_title), c.text) for c, s in rows]
            try:
                vectors = embedder.embed_documents(items)
            except EmbeddingError as exc:
                out(f"EMBEDDING FAILED ({exc.kind}): {exc}")
                record.update(error=exc.kind, status_code=exc.status_code)
                return _finish(record, out, 1)
            record.update(
                api_calls=embedder.api_calls,
                billed_input_tokens=embedder.input_tokens,
                embed_seconds=round(time.perf_counter() - started, 2),
            )
            problems = validate_vectors(vectors, len(rows), embedder.dimensions)
            if problems:
                out("VALIDATION FAILED, nothing written:\n  " + "\n  ".join(problems[:20]))
                record["validation_problems"] = problems
                return _finish(record, out, 1)
            for (c, _), v in zip(rows, vectors, strict=True):
                upsert_vector(db, c.chunk_id, embedder.model, embedder.dimensions, v, c.content_hash)
            db.commit()
            out(f"stored {len(vectors)} vectors in one transaction")
        with factory() as db:
            check = verify(db, record["model"], record["dimensions"])
        record["verification"] = check
        out(json.dumps(check, indent=2))
        return _finish(record, out, 0 if check["ok"] else 1)
    finally:
        engine.dispose()


def _finish(record: dict[str, Any], out: Callable[[str], None], code: int) -> int:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"reembed_{stamp}.json"
    path.write_text(
        json.dumps({"generated_at": stamp, "exit_code": code, **record}, indent=2), encoding="utf-8"
    )
    out(f"report: evaluation/results/{path.name}")
    return code


if __name__ == "__main__":
    sys.exit(main())

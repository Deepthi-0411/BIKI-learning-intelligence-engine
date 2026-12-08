"""Store the configured embedding model's vectors for every knowledge chunk (chunk_embeddings).

Usage (from backend/, after `alembic upgrade head` and with GEMINI_API_KEY set):
    uv run python -m scripts.reembed --dry-run          # counts only, no API call, nothing written
    uv run python -m scripts.reembed --from-legacy      # reuse stored legacy vectors (+ spot check)
    uv run python -m scripts.reembed                    # embed every chunk through the API

What it does:

1. Reads every chunk's stored text from ``knowledge_chunks`` (no parsing, no re-chunking; the
   chunk text, IDs, pages, sections and metadata are not modified).
2. ``--from-legacy``: takes the vectors already stored in ``knowledge_chunks.embedding`` when they
   were made by the configured model at the configured dimension (no API call for them); chunks
   without one are embedded. Then ``--verify-sample`` chunks (default 3) are re-embedded through
   the API and must match their stored vector (cosine >= 0.9999), which proves the stored vectors
   and the current model/preprocessing agree. Without the flag every chunk is embedded as a
   document with the same title preprocessing as ingestion.
3. Validates every vector before writing anything: one per chunk, the configured dimension,
   finite values, non-zero.
4. Writes all ``chunk_embeddings`` rows for the model in ONE transaction (insert or replace).
   ``knowledge_chunks`` is not touched; rows of other models are not touched.
5. Verifies after the commit: one row per chunk for this model, every dimension correct, every
   row's content hash equal to its chunk's.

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
from app.ingestion.embedder import EmbeddingError, GeminiEmbedder, document_text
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
    return {
        "chunks": chunks,
        "stored_vectors": stored,
        "wrong_dimension": wrong_dim,
        "stale_content_hash": stale,
        "stored_vector_dims": actual_dims,
        "ok": bool(chunks)
        and stored == chunks
        and wrong_dim == 0
        and stale == 0
        and actual_dims == dimensions,
    }


def cosine(a: list[float], b: list[float]) -> float:
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    return sum(x * y for x, y in zip(a, b, strict=True)) / (na * nb) if na and nb else 0.0


def main(argv: list[str] | None = None, out: Callable[[str], None] = print, embedder_factory=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--from-legacy", action="store_true", help="reuse knowledge_chunks vectors of this model"
    )
    parser.add_argument(
        "--verify-sample", type=int, default=3, help="chunks re-embedded to check --from-legacy"
    )
    args = parser.parse_args(argv)
    settings = Settings()

    from app.database.session import build_engine, build_session_factory

    engine = build_engine(settings)
    factory = build_session_factory(engine)
    model, dims = settings.gemini_embedding_model, settings.embedding_dimensions
    record: dict[str, Any] = {"model": model, "dimensions": dims, "from_legacy": args.from_legacy}
    try:
        with factory() as db:
            rows = load_chunks(db)
            out(f"{len(rows)} chunks in knowledge_chunks; model {model} ({dims}d)")
            if args.dry_run:
                out(json.dumps(verify(db, model, dims), indent=2))
                return 0
            try:
                embedder = (embedder_factory or GeminiEmbedder)(settings)
            except EmbeddingError as exc:
                out(f"CONFIG ERROR: {exc}")
                return 2
            started = time.perf_counter()
            items = [(chunk_title(s.title, s.category, c.section, c.section_title), c.text) for c, s in rows]
            vectors: list[list[float] | None] = [None] * len(rows)
            if args.from_legacy:
                for i, (c, _) in enumerate(rows):
                    if c.embedding is not None and c.embedding_model == model and c.embedding_dim == dims:
                        vectors[i] = [float(x) for x in c.embedding]
                record["reused_legacy"] = sum(v is not None for v in vectors)
                out(f"reusing {record['reused_legacy']} stored {model} vectors")
            todo = [i for i, v in enumerate(vectors) if v is None]
            try:
                if todo:
                    fresh = embedder.embed_documents([items[i] for i in todo])
                    for i, v in zip(todo, fresh, strict=True):
                        vectors[i] = v
                reused = [i for i in range(len(rows)) if i not in set(todo)]
                n = max(0, args.verify_sample)
                # Spread the sample over the corpus rather than taking the first chunks.
                sample = reused[:: max(1, len(reused) // n)][:n] if n and reused else []
                if args.from_legacy and sample:
                    checks = embedder.embed_uncached([document_text(*items[i]) for i in sample])
                    sims = {
                        rows[i][0].chunk_id: round(cosine(vectors[i], v), 6)
                        for i, v in zip(sample, checks, strict=True)
                    }  # type: ignore[arg-type]
                    record["legacy_spot_check"] = sims
                    out(f"spot check (cosine stored vs fresh): {sims}")
                    if min(sims.values()) < 0.9999:
                        out(
                            "SPOT CHECK FAILED: stored vectors do not match the current model; "
                            "nothing written"
                        )
                        return _finish(record, out, 1)
            except EmbeddingError as exc:
                out(f"EMBEDDING FAILED ({exc.kind}): {exc}")
                record.update(error=exc.kind, status_code=exc.status_code)
                return _finish(record, out, 1)
            record.update(
                embedded=len(todo),
                api_calls=embedder.api_calls,
                input_tokens=embedder.input_tokens,
                embed_seconds=round(time.perf_counter() - started, 2),
            )
            final = [v for v in vectors if v is not None]
            problems = validate_vectors(final, len(rows), dims)
            if problems:
                out("VALIDATION FAILED, nothing written:\n  " + "\n  ".join(problems[:20]))
                record["validation_problems"] = problems
                return _finish(record, out, 1)
            for (c, _), v in zip(rows, final, strict=True):
                upsert_vector(db, c.chunk_id, model, dims, v, c.content_hash)
            db.commit()
            out(f"stored {len(final)} vectors in one transaction")
        with factory() as db:
            check = verify(db, model, dims)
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

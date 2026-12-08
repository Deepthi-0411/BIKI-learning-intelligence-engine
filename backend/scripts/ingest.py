"""Parse, chunk, embed and load the curated academic sources into PostgreSQL + pgvector.

Usage (from backend/, after `scripts.acquire_sources` and `alembic upgrade head`):
    uv run python -m scripts.ingest                       # all manifest sources
    uv run python -m scripts.ingest --only NCERT-9SCI-2026-CH06
    uv run python -m scripts.ingest --dry-run             # parse + chunk only; writes
                                                          # data/processed/chunks.jsonl for inspection
    uv run python -m scripts.ingest --target-tokens 400 --overlap-tokens 60

Re-running is idempotent: unchanged chunks are neither re-embedded nor rewritten.
Exit codes: 0 ok · 1 a source failed · 2 configuration/missing files.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sqlalchemy.exc import SQLAlchemyError

from app.core.config import REPO_ROOT, Settings
from app.database.session import build_engine, build_session_factory
from app.ingestion.acquire import read_log
from app.ingestion.chunker import DEFAULT_OVERLAP_TOKENS, DEFAULT_TARGET_TOKENS, ChunkConfig
from app.ingestion.db_loader import load_chunks
from app.ingestion.embedder import CohereEmbedder, EmbeddingError
from app.ingestion.manifest import load_manifest
from app.ingestion.pipeline import MissingSourceFile, build_chunks

DRY_RUN_OUTPUT = REPO_ROOT / "data" / "processed" / "chunks.jsonl"


def main(argv: list[str] | None = None, out: Callable[[str], None] = print) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", nargs="*", default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--target-tokens", type=int, default=DEFAULT_TARGET_TOKENS)
    parser.add_argument("--overlap-tokens", type=int, default=DEFAULT_OVERLAP_TOKENS)
    args = parser.parse_args(argv)

    config = ChunkConfig(target_tokens=args.target_tokens, overlap_tokens=args.overlap_tokens)
    specs = [s for s in load_manifest().sources if not args.only or s.source_id in args.only]
    log = read_log()
    missing = [s.source_id for s in specs if s.source_id not in log]
    if missing:
        out(f"Not acquired yet: {missing}. Run `uv run python -m scripts.acquire_sources`.")
        return 2

    out(f"chunking: target {config.target_tokens} tokens, overlap {config.overlap_tokens} (estimated tokens)")
    built = []
    for spec in specs:
        try:
            parsed, chunks = build_chunks(spec, config)
        except MissingSourceFile as exc:
            out(str(exc))
            return 2
        sizes = [c.token_count for c in chunks]
        out(
            f"  {spec.source_id:<26} {len(parsed.units):>4} units -> {len(chunks):>3} chunks "
            f"(tokens min {min(sizes, default=0)}, max {max(sizes, default=0)})"
            + (f"  warnings: {parsed.warnings}" if parsed.warnings else "")
        )
        built.append((spec, parsed, chunks))

    if args.dry_run:
        DRY_RUN_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        with DRY_RUN_OUTPUT.open("w", encoding="utf-8") as f:
            for _, _, chunks in built:
                for c in chunks:
                    f.write(
                        json.dumps({**c.__dict__, "content_hash": c.content_hash}, ensure_ascii=False) + "\n"
                    )
        out(f"dry run: wrote {sum(len(c) for _, _, c in built)} chunks to {DRY_RUN_OUTPUT}")
        return 0

    settings = Settings()
    try:
        embedder = CohereEmbedder(settings)
    except EmbeddingError as exc:
        out(f"CONFIG ERROR: {exc}")
        return 2
    engine = build_engine(settings)
    failures = 0
    try:
        factory = build_session_factory(engine)
        for spec, parsed, chunks in built:
            try:
                with factory() as db:
                    r = load_chunks(db, spec, log[spec.source_id], chunks, embedder, parsed.title)
                out(
                    f"  loaded {spec.source_id:<26} inserted {r.inserted:>3} updated {r.updated:>3} "
                    f"unchanged {r.unchanged:>3} deleted {r.deleted:>3}"
                )
            except (EmbeddingError, SQLAlchemyError) as exc:
                failures += 1
                out(f"  FAILED {spec.source_id}: {type(exc).__name__}: {str(exc)[:200]}")
    finally:
        engine.dispose()
    out(
        f"embedding model {embedder.model} ({embedder.dimensions}d): "
        f"{embedder.api_calls} API calls, {embedder.input_tokens} billed input tokens this run"
    )
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

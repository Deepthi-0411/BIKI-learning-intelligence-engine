"""Measure retrieval quality on the probe set and derive the evidence threshold tau.

Usage (from backend/):
    uv run python -m scripts.validate_retrieval                  # the ingested index in PostgreSQL,
                                                                 # through app.retrieval.search
    uv run python -m scripts.validate_retrieval --sweep 300 400 500
                                                                 # re-chunk in memory at each target
                                                                 # size and compare (no DB writes)
    uv run python -m scripts.validate_retrieval --min-recall 0.9 # exit 1 below this recall@5

Metrics, over answerable probes: recall@5 (at least one relevant chunk in the top 5), hit@1,
MRR@5 and precision@5 (share of the top 5 that is relevant). For tau, the best score of each
answerable probe is compared with the best score of each off-topic probe.
Embeddings are real Gemini embeddings (cached on disk, so re-runs are free).
A JSON report is written to evaluation/results/.

Exit codes: 0 ok · 1 recall below --min-recall · 2 configuration error.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml

from app.core.config import BACKEND_DIR, Settings
from app.database.session import build_engine, build_session_factory
from app.ingestion.chunker import DEFAULT_OVERLAP_TOKENS, DEFAULT_TARGET_TOKENS, ChunkConfig
from app.ingestion.db_loader import embedding_title
from app.ingestion.embedder import EmbeddingError, GeminiEmbedder
from app.ingestion.manifest import load_manifest
from app.ingestion.pipeline import MissingSourceFile, build_chunks
from app.retrieval.retriever import EmbeddingConfigMismatch, search

PROBES_PATH = BACKEND_DIR / "evaluation" / "retrieval_probes.yaml"
RESULTS_DIR = BACKEND_DIR / "evaluation" / "results"
TOP_K = 5


@dataclass(frozen=True)
class Probe:
    id: str
    query: str
    relevant: tuple[str, ...]
    off_topic: bool


@dataclass(frozen=True)
class Hit:
    chunk_id: str
    source_id: str
    sections: tuple[str, ...]
    score: float


def load_probes(path: Path = PROBES_PATH) -> list[Probe]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    probes = [
        Probe(p["id"], p["query"], tuple(p.get("relevant", [])), bool(p.get("off_topic", False)))
        for p in data["probes"]
    ]
    for p in probes:
        if p.off_topic == bool(p.relevant):
            raise ValueError(f"{p.id}: give either `relevant` or `off_topic: true`")
    return probes


def is_relevant(hit: Hit, labels: Sequence[str]) -> bool:
    for label in labels:
        source, _, section = label.partition("#")
        if hit.source_id == source and (not section or section in hit.sections):
            return True
    return False


def evaluate(probes: list[Probe], ranked: dict[str, list[Hit]]) -> dict:
    answerable = [p for p in probes if not p.off_topic]
    off_topic = [p for p in probes if p.off_topic]
    per_probe = []
    for p in probes:
        hits = ranked[p.id][:TOP_K]
        flags = [is_relevant(h, p.relevant) for h in hits]
        rank = next((i for i, ok in enumerate(flags, 1) if ok), None)
        per_probe.append(
            {
                "id": p.id,
                "off_topic": p.off_topic,
                "first_relevant_rank": rank,
                "relevant_in_top": sum(flags),
                "top_score": round(hits[0].score, 4) if hits else None,
                "top": [{"chunk_id": h.chunk_id, "score": round(h.score, 4)} for h in hits],
            }
        )
    by_id = {r["id"]: r for r in per_probe}
    ranks = [by_id[p.id]["first_relevant_rank"] for p in answerable]
    found = [r for r in ranks if r is not None]
    ans_scores = [by_id[p.id]["top_score"] for p in answerable]
    off_scores = [by_id[p.id]["top_score"] for p in off_topic]
    return {
        "answerable_probes": len(answerable),
        "off_topic_probes": len(off_topic),
        "recall_at_5": round(len(found) / len(answerable), 4),
        "hit_at_1": round(sum(1 for r in found if r == 1) / len(answerable), 4),
        "mrr_at_5": round(sum(1 / r for r in found) / len(answerable), 4),
        # Share of the top 5 that is relevant evidence (how much off-target text reaches the prompt).
        "precision_at_5": round(
            sum(by_id[p.id]["relevant_in_top"] for p in answerable) / (TOP_K * len(answerable)), 4
        ),
        "misses": [p.id for p, r in zip(answerable, ranks, strict=True) if r is None],
        "answerable_top_score": _stats(ans_scores),
        "off_topic_top_score": _stats(off_scores),
        "threshold": suggest_threshold(ans_scores, off_scores),
        "probes": per_probe,
    }


def _stats(xs: list[float]) -> dict:
    return {"min": min(xs), "median": round(statistics.median(xs), 4), "max": max(xs)}


def suggest_threshold(answerable: list[float], off_topic: list[float]) -> dict:
    """Pick tau so that answerable probes pass and off-topic probes are refused.

    If the two groups are separable, tau is the midpoint of the gap. Otherwise tau is the value
    with the fewest errors (ties: refuse fewer answerable probes), and the errors are reported.
    """
    lo, hi = max(off_topic), min(answerable)
    if hi > lo:
        return {"separable": True, "gap": [lo, hi], "tau": round((lo + hi) / 2, 3), "errors": 0}
    best: tuple[int, int, float] | None = None
    for tau in sorted({*answerable, *off_topic}):
        refused = sum(1 for s in answerable if s < tau)
        admitted = sum(1 for s in off_topic if s >= tau)
        key = (refused + admitted, refused, tau)
        if best is None or key < best:
            best = key
    assert best is not None
    errors, refused, tau = best
    return {
        "separable": False,
        "gap": [lo, hi],
        "tau": round(tau, 3),
        "errors": errors,
        "answerable_refused": refused,
        "off_topic_admitted": errors - refused,
    }


# --------------------------------------------------------------------------- rankers


def rank_from_database(
    settings: Settings, embedder: GeminiEmbedder, probes: list[Probe]
) -> dict[str, list[Hit]]:
    engine = build_engine(settings)
    try:
        factory = build_session_factory(engine)
        ranked: dict[str, list[Hit]] = {}
        with factory() as db:
            for p in probes:
                result = search(
                    db,
                    embedder.embed_query(p.query),
                    embedding_model=embedder.model,
                    embedding_dim=embedder.dimensions,
                    top_k=TOP_K,
                )
                ranked[p.id] = [
                    Hit(c.chunk_id, c.source_id, tuple(c.sections), c.score) for c in result.chunks
                ]
        return ranked
    finally:
        engine.dispose()


def rank_in_memory(
    embedder: GeminiEmbedder, probes: list[Probe], config: ChunkConfig, out: Callable[[str], None]
) -> dict[str, list[Hit]]:
    """Chunk every source with ``config``, embed (cached) and rank by cosine similarity."""
    docs: list[tuple[Hit, list[float]]] = []
    for spec in load_manifest().sources:
        _, chunks = build_chunks(spec, config)
        vectors = embedder.embed_documents([(embedding_title(spec, c), c.text) for c in chunks])
        docs.extend(
            (Hit(c.chunk_id, spec.source_id, tuple(c.metadata["sections"]), 0.0), v)
            for c, v in zip(chunks, vectors, strict=True)
        )
    out(f"  {len(docs)} chunks at target {config.target_tokens} tokens")
    ranked: dict[str, list[Hit]] = {}
    for p in probes:
        q = embedder.embed_query(p.query)
        scored = [
            Hit(h.chunk_id, h.source_id, h.sections, sum(a * b for a, b in zip(q, v, strict=True)))
            for h, v in docs
        ]
        ranked[p.id] = sorted(scored, key=lambda h: h.score, reverse=True)[:TOP_K]
    return ranked


# --------------------------------------------------------------------------- CLI


def _summary(label: str, r: dict) -> str:
    t = r["threshold"]
    tau = f"tau {t['tau']} ({'separable' if t['separable'] else str(t['errors']) + ' errors'})"
    return (
        f"{label:<14} recall@5 {r['recall_at_5']:.3f}  hit@1 {r['hit_at_1']:.3f}  MRR@5 {r['mrr_at_5']:.3f}  "
        f"P@5 {r['precision_at_5']:.3f}  "
        f"answerable top {r['answerable_top_score']['min']:.3f}..{r['answerable_top_score']['max']:.3f}  "
        f"off-topic top {r['off_topic_top_score']['min']:.3f}..{r['off_topic_top_score']['max']:.3f}  {tau}"
        + (f"  misses {r['misses']}" if r["misses"] else "")
    )


def main(argv: list[str] | None = None, out: Callable[[str], None] = print) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sweep", type=int, nargs="+", metavar="TOKENS")
    parser.add_argument("--overlap-tokens", type=int, default=DEFAULT_OVERLAP_TOKENS)
    parser.add_argument("--min-recall", type=float, default=None)
    parser.add_argument("--no-report", action="store_true", help="do not write the JSON report")
    args = parser.parse_args(argv)

    settings = Settings()
    try:
        embedder = GeminiEmbedder(settings)
    except EmbeddingError as exc:
        out(f"CONFIG ERROR: {exc}")
        return 2
    probes = load_probes()
    out(f"{len(probes)} probes, embedding model {embedder.model} ({embedder.dimensions}d), top {TOP_K}")

    results: dict[str, dict] = {}
    try:
        if args.sweep:
            for target in args.sweep:
                config = ChunkConfig(target_tokens=target, overlap_tokens=args.overlap_tokens)
                results[f"chunks_{target}"] = evaluate(probes, rank_in_memory(embedder, probes, config, out))
        else:
            results["database"] = evaluate(probes, rank_from_database(settings, embedder, probes))
    except (MissingSourceFile, EmbeddingConfigMismatch, EmbeddingError) as exc:
        out(f"ERROR: {type(exc).__name__}: {exc}")
        return 2

    for label, r in results.items():
        out(_summary(label, r))
    out(f"embedding API calls this run: {embedder.api_calls}")

    if not args.no_report:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        name = f"retrieval_{'sweep' if args.sweep else 'database'}_{stamp}.json"
        report = {
            "generated_at": stamp,
            "embedding_model": embedder.model,
            "embedding_dim": embedder.dimensions,
            "top_k": TOP_K,
            "default_chunk_config": {
                "target_tokens": DEFAULT_TARGET_TOKENS,
                "overlap_tokens": DEFAULT_OVERLAP_TOKENS,
            },
            "overlap_tokens": args.overlap_tokens,
            "results": results,
        }
        (RESULTS_DIR / name).write_text(json.dumps(report, indent=2), encoding="utf-8")
        out(f"report: evaluation/results/{name}")

    if args.min_recall is not None and any(r["recall_at_5"] < args.min_recall for r in results.values()):
        out(f"FAIL: recall@5 below {args.min_recall}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

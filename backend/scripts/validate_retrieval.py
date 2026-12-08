"""Measure retrieval quality on the probe set and derive the evidence threshold tau.

Usage (from backend/):
    uv run python -m scripts.validate_retrieval                  # the ingested index in PostgreSQL,
                                                                 # through app.retrieval.search
    uv run python -m scripts.validate_retrieval --sweep 300 400 500
                                                                 # re-chunk in memory at each target
                                                                 # size and compare (no DB writes)
    uv run python -m scripts.validate_retrieval --min-recall 0.9 # exit 1 below this recall@5
    uv run python -m scripts.validate_retrieval --evidence       # the evidence the tutor would use:
                                                                 # hybrid search, tau gate and the
                                                                 # concept query (REAL Gemini calls)
    uv run python -m scripts.validate_retrieval --evidence --no-expansion

Metrics, over answerable probes: recall@5 (at least one relevant chunk in the top 5), hit@1,
MRR@5 and precision@5 (share of the top 5 that is relevant). For tau, the best score of each
answerable probe is compared with the best score of each off-topic probe.
With ``--evidence`` the metrics are computed on what passes the tau gate, as the tutor would use
it (RETRIEVAL_* settings: hybrid fusion, weights, concept query): a probe with no evidence counts
as a miss ("refused"), and an off-topic probe with any evidence as "admitted". Each concept query
is a real Gemini request (``--pause-s`` between them, for the requests-per-minute limit).
Embeddings are real embeddings of the configured model (cached on disk, so re-runs are free).
Probes marked `added:` were added after the Gemini baseline; results are reported for all probes
and for the baseline set alone, so models can be compared on the same probes.
A JSON report is written to evaluation/results/.

Exit codes: 0 ok · 1 recall below --min-recall · 2 configuration error.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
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
from app.retrieval.retriever import EmbeddingConfigMismatch, FusionConfig, search, select_evidence
from app.services.deadline import Deadline
from app.services.gemini_factory import build_generation_router
from app.services.query_expander import QueryExpander

PROBES_PATH = BACKEND_DIR / "evaluation" / "retrieval_probes.yaml"
RESULTS_DIR = BACKEND_DIR / "evaluation" / "results"
TOP_K = 5


@dataclass(frozen=True)
class Probe:
    id: str
    query: str
    relevant: tuple[str, ...]
    off_topic: bool
    added: str | None = None  # date the probe was added after the M4 (Gemini) baseline


@dataclass(frozen=True)
class Hit:
    chunk_id: str
    source_id: str
    sections: tuple[str, ...]
    score: float


def load_probes(path: Path = PROBES_PATH) -> list[Probe]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    probes = [
        Probe(
            p["id"],
            p["query"],
            tuple(p.get("relevant", [])),
            bool(p.get("off_topic", False)),
            str(p["added"]) if p.get("added") else None,
        )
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


def fusion_config(settings: Settings) -> FusionConfig:
    return FusionConfig(
        candidates=settings.retrieval_candidates,
        rrf_k=settings.retrieval_rrf_k,
        vector_weight=settings.retrieval_vector_weight,
        fts_weight=settings.retrieval_fts_weight,
        use_fts=settings.retrieval_hybrid,
    )


def rank_evidence(
    settings: Settings,
    embedder: GeminiEmbedder,
    probes: list[Probe],
    *,
    expand: bool,
    pause_s: float,
    out: Callable[[str], None],
) -> tuple[dict[str, list[Hit]], dict[str, dict]]:
    """The tutor's first-turn retrieval for each probe: what passes the gate, in prompt order."""
    config = fusion_config(settings)
    tau, below = settings.retrieval_min_score, settings.retrieval_expansion_below
    expander = QueryExpander(settings, build_generation_router(settings)) if expand else None
    engine = build_engine(settings)
    ranked: dict[str, list[Hit]] = {}
    info: dict[str, dict] = {}
    try:
        with build_session_factory(engine)() as db:

            def select(variants: list[tuple[str, list[float]]]):
                return select_evidence(
                    db,
                    variants,
                    embedding_model=embedder.model,
                    embedding_dim=embedder.dimensions,
                    config=config,
                    min_score=tau,
                    top_k=TOP_K,
                )

            for p in probes:
                variants = [(p.query, embedder.embed_query(p.query))]
                sel = select(variants)
                own_best = sel.best_score(0)
                entry: dict = {"own_best": round(own_best, 4) if own_best is not None else None}
                if expander is not None and own_best is not None and own_best < below:
                    time.sleep(pause_s)
                    e = expander.expand(p.query, own_best, Deadline(settings.tutor_request_deadline_s))
                    entry["expansion"] = e.model_dump(
                        include={"method", "query", "reason", "latency_ms", "input_tokens", "output_tokens"}
                    )
                    out(f"  {p.id} concept query: {e.method} {e.query or e.reason or ''}")
                    if e.method == "expanded" and e.query:
                        variants.append((e.query, embedder.embed_query(e.query)))
                        sel = select(variants)
                entry.update(evidence=sel.details, fts_candidates=sel.fts_candidates, gated_out=sel.gated_out)
                info[p.id] = entry
                ranked[p.id] = [Hit(c.chunk_id, c.source_id, tuple(c.sections), c.score) for c in sel.kept]
            db.rollback()
    finally:
        engine.dispose()
    return ranked, info


def evaluate_evidence(probes: list[Probe], evidence: dict[str, list[Hit]], info: dict[str, dict]) -> dict:
    answerable = [p for p in probes if not p.off_topic]
    per_probe, ranks, precision = [], [], 0
    for p in probes:
        flags = [is_relevant(h, p.relevant) for h in evidence[p.id]] if not p.off_topic else []
        rank = next((i for i, ok in enumerate(flags, 1) if ok), None)
        if not p.off_topic:
            ranks.append(rank)
            precision += sum(flags)
        per_probe.append({"id": p.id, "off_topic": p.off_topic, "first_relevant_rank": rank, **info[p.id]})
    found = [r for r in ranks if r is not None]
    n = len(answerable)
    return {
        "mode": "evidence",
        "answerable_probes": n,
        "off_topic_probes": len(probes) - n,
        "recall_at_5": round(len(found) / n, 4),
        "hit_at_1": round(sum(1 for r in found if r == 1) / n, 4),
        "mrr_at_5": round(sum(1 / r for r in found) / n, 4),
        "precision_at_5": round(precision / (TOP_K * n), 4),
        "refused": [p.id for p in answerable if not evidence[p.id]],
        "misses": [p.id for p, r in zip(answerable, ranks, strict=True) if r is None and evidence[p.id]],
        "off_topic_admitted": [p.id for p in probes if p.off_topic and evidence[p.id]],
        "expanded": [p.id for p in probes if (info[p.id].get("expansion") or {}).get("method") == "expanded"],
        "probes": per_probe,
    }


# --------------------------------------------------------------------------- CLI


def _summary(label: str, r: dict) -> str:
    if r.get("mode") == "evidence":
        return (
            f"{label:<14} recall@5 {r['recall_at_5']:.3f}  hit@1 {r['hit_at_1']:.3f}  "
            f"MRR@5 {r['mrr_at_5']:.3f}  P@5 {r['precision_at_5']:.3f}  "
            f"refused {r['refused']}  wrong evidence {r['misses']}  "
            f"off-topic admitted {r['off_topic_admitted']}  concept queries {r['expanded']}"
        )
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
    parser.add_argument("--evidence", action="store_true", help="metrics on the gated evidence (see above)")
    parser.add_argument("--no-expansion", action="store_true", help="with --evidence: no concept query")
    parser.add_argument("--pause-s", type=float, default=6.0, help="pause before each concept query")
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
        if args.evidence:
            expand = settings.retrieval_expansion and not args.no_expansion
            if expand and not settings.gemini_key_configured:
                out("CONFIG ERROR: the concept query needs GEMINI_API_KEY (or pass --no-expansion)")
                return 2
            ranked, info = rank_evidence(
                settings, embedder, probes, expand=expand, pause_s=args.pause_s, out=out
            )
            results["evidence"] = evaluate_evidence(probes, ranked, info)
            baseline = [p for p in probes if p.added is None]
            if len(baseline) < len(probes):
                results["evidence_baseline_probes"] = evaluate_evidence(baseline, ranked, info)
        elif args.sweep:
            for target in args.sweep:
                config = ChunkConfig(target_tokens=target, overlap_tokens=args.overlap_tokens)
                results[f"chunks_{target}"] = evaluate(probes, rank_in_memory(embedder, probes, config, out))
        else:
            ranked = rank_from_database(settings, embedder, probes)
            results["database"] = evaluate(probes, ranked)
            baseline = [p for p in probes if p.added is None]
            if len(baseline) < len(probes):
                results["database_baseline_probes"] = evaluate(baseline, ranked)
    except (MissingSourceFile, EmbeddingConfigMismatch, EmbeddingError) as exc:
        out(f"ERROR: {type(exc).__name__}: {exc}")
        return 2

    for label, r in results.items():
        out(_summary(label, r))
    out(f"embedding API calls this run: {embedder.api_calls}")

    if not args.no_report:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        kind = "evidence" if args.evidence else "sweep" if args.sweep else "database"
        name = f"retrieval_{kind}_{stamp}.json"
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
        if args.evidence:
            report["retrieval_settings"] = {
                "threshold": settings.retrieval_min_score,
                "fusion": fusion_config(settings).__dict__,
                "expansion": settings.retrieval_expansion and not args.no_expansion,
                "expansion_below": settings.retrieval_expansion_below,
                "generation_model": settings.gemini_model,
            }
        (RESULTS_DIR / name).write_text(json.dumps(report, indent=2), encoding="utf-8")
        out(f"report: evaluation/results/{name}")

    if args.min_recall is not None and any(r["recall_at_5"] < args.min_recall for r in results.values()):
        out(f"FAIL: recall@5 below {args.min_recall}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

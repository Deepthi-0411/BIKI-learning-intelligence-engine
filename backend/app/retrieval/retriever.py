"""Retrieval over ``knowledge_chunks``: pgvector cosine similarity, plus hybrid search.

``search``: cosine similarity only. ``hybrid_search``: cosine similarity and PostgreSQL full-text
search, fused by weighted reciprocal rank; ``score`` stays the cosine similarity, so the tau gate
means the same thing in both.

``score`` is cosine similarity (1 - cosine distance), in [-1, 1]; higher is more relevant.
Only the ``chunk_embeddings`` rows of the query embedder's model are searched, so vector spaces
are never mixed. Retrieval refuses to run when that model has no vectors, a different
dimension, or fewer vectors than there are chunks (an incomplete re-index).
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy import func, select, text
from sqlalchemy.orm import Session

from app.models import ChunkEmbedding, KnowledgeChunk, Source


def _chunk_id(item: Any) -> str:
    return str(item.chunk_id)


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
    chunks = db.scalar(select(func.count()).select_from(KnowledgeChunk)) or 0
    rows = db.execute(
        select(ChunkEmbedding.embedding_dim, func.count())
        .where(ChunkEmbedding.embedding_model == model)
        .group_by(ChunkEmbedding.embedding_dim)
    ).all()
    stored = sum(n for _, n in rows)
    if chunks and stored == 0:
        raise EmbeddingConfigMismatch(
            f"no stored vectors for embedding model {model!r}. Run `python -m scripts.reembed` "
            "(existing chunks) or `python -m scripts.ingest`."
        )
    if any(d != dimensions for d, _ in rows):
        raise EmbeddingConfigMismatch(
            f"stored vectors for {model!r} have dimensions {sorted(d for d, _ in rows)}, "
            f"but queries use {dimensions}. Re-embed with the current configuration."
        )
    if stored < chunks:
        raise EmbeddingConfigMismatch(
            f"only {stored} of {chunks} chunks have a {model!r} vector: the index is incomplete. "
            "Run `python -m scripts.reembed`."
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
    chunk_ids: Sequence[str] | None = None,
) -> RetrievalResult:
    if len(query_vector) != embedding_dim:
        raise EmbeddingConfigMismatch(f"query vector has {len(query_vector)} dims, expected {embedding_dim}")
    started = time.perf_counter()
    check_embedding_config(db, embedding_model, embedding_dim)

    distance = ChunkEmbedding.embedding.cosine_distance(list(query_vector)).label("distance")
    stmt = (
        select(KnowledgeChunk, Source, distance)
        .join(ChunkEmbedding, ChunkEmbedding.chunk_id == KnowledgeChunk.chunk_id)
        .join(Source, Source.source_id == KnowledgeChunk.source_id)
        .where(ChunkEmbedding.embedding_model == embedding_model)
        .order_by(distance)
        .limit(top_k)
    )
    if categories:
        stmt = stmt.where(Source.category.in_(list(categories)))
    if source_ids:
        stmt = stmt.where(Source.source_id.in_(list(source_ids)))
    if chunk_ids is not None:
        stmt = stmt.where(KnowledgeChunk.chunk_id.in_(list(chunk_ids)))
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


# --------------------------------------------------------------------------- hybrid search

# Full-text search over the chunk text and its section title. The tsvector is computed per query
# (118 chunks: a few ms), so there is no new column or index and no migration. The student's words
# become an OR query of their English lexemes (stop words dropped, words stemmed): an AND query
# would almost never match a whole question. ``quote_literal`` makes every lexeme a literal, so
# no character of the student's text is read as tsquery syntax; ``simple`` keeps the lexemes as
# they are (they are already stemmed). Rank normalisation 2 divides by the document length, so a
# long chunk does not win by matching many common words (measured: higher MRR than 0, 1, 8 or 32).
FTS_SQL = text(
    """
    WITH q AS (
        SELECT to_tsquery('simple', string_agg(quote_literal(lexeme), ' | ')) AS q
        FROM unnest(to_tsvector('english', :query))
    )
    SELECT c.chunk_id, ts_rank_cd(d.doc, q.q, 2) AS rank
    FROM knowledge_chunks c
    CROSS JOIN q
    CROSS JOIN LATERAL (
        SELECT to_tsvector('english', coalesce(c.section_title, '') || ' ' || c.text) AS doc
    ) d
    WHERE q.q IS NOT NULL AND d.doc @@ q.q
    ORDER BY rank DESC, c.chunk_id
    LIMIT :limit
    """
)


@dataclass(frozen=True)
class FusionConfig:
    candidates: int = 20  # taken from each ranked list
    rrf_k: int = 60
    vector_weight: float = 1.0
    fts_weight: float = 0.3
    use_fts: bool = True


@dataclass(frozen=True)
class FusedChunk:
    chunk: RetrievedChunk  # chunk.score is the cosine similarity to this query
    fused: float  # weighted reciprocal rank score
    vector_rank: int | None
    fts_rank: int | None

    def as_diagnostics(self, query_index: int) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk.chunk_id,
            "cosine": round(self.chunk.score, 4),
            "query": query_index,
            "vector_rank": self.vector_rank,
            "fts_rank": self.fts_rank,
            "rrf": round(self.fused, 5),
        }


@dataclass
class HybridResult:
    fused: list[FusedChunk]  # every candidate, best fused score first
    vector_candidates: int
    fts_candidates: int
    duration_ms: float

    def kept(self, min_score: float) -> list[FusedChunk]:
        """The tau gate: only candidates whose cosine similarity reaches ``min_score``."""
        return [f for f in self.fused if f.chunk.score >= min_score]


def fts_search(db: Session, query: str, *, limit: int) -> list[tuple[str, float]]:
    return [(cid, float(rank)) for cid, rank in db.execute(FTS_SQL, {"query": query, "limit": limit})]


def rrf(ranked_lists: Sequence[tuple[float, Sequence[str]]], k: int) -> dict[str, float]:
    """Weighted reciprocal rank fusion: sum over lists of weight / (k + rank), rank from 1."""
    scores: dict[str, float] = {}
    for weight, ids in ranked_lists:
        if weight <= 0:
            continue
        for rank, cid in enumerate(ids, 1):
            scores[cid] = scores.get(cid, 0.0) + weight / (k + rank)
    return scores


def hybrid_search(
    db: Session,
    query: str,
    query_vector: Sequence[float],
    *,
    embedding_model: str,
    embedding_dim: int,
    config: FusionConfig,
) -> HybridResult:
    """Cosine top-N and full-text top-N of one query, fused; each candidate keeps its cosine.

    Chunks found only by full-text search get their cosine similarity computed, so the caller's
    tau gate applies to every candidate. Ties in the fused score go to the higher cosine, then
    to the chunk id, so the order is deterministic.
    """
    started = time.perf_counter()
    vec = search(
        db,
        query_vector,
        embedding_model=embedding_model,
        embedding_dim=embedding_dim,
        top_k=config.candidates,
    ).chunks
    fts = fts_search(db, query, limit=config.candidates) if config.use_fts else []
    by_id = {c.chunk_id: c for c in vec}
    missing = [cid for cid, _ in fts if cid not in by_id]
    if missing:
        extra = search(
            db,
            query_vector,
            embedding_model=embedding_model,
            embedding_dim=embedding_dim,
            top_k=len(missing),
            chunk_ids=missing,
        ).chunks
        by_id.update({c.chunk_id: c for c in extra})
    vector_ids = [c.chunk_id for c in vec]
    fts_ids = [cid for cid, _ in fts if cid in by_id]
    scores = rrf([(config.vector_weight, vector_ids), (config.fts_weight, fts_ids)], config.rrf_k)
    vrank = {cid: i for i, cid in enumerate(vector_ids, 1)}
    frank = {cid: i for i, cid in enumerate(fts_ids, 1)}
    order = sorted(scores, key=lambda cid: (-scores[cid], -by_id[cid].score, cid))
    return HybridResult(
        fused=[FusedChunk(by_id[cid], scores[cid], vrank.get(cid), frank.get(cid)) for cid in order],
        vector_candidates=len(vec),
        fts_candidates=len(fts),
        duration_ms=(time.perf_counter() - started) * 1000,
    )


PRIMARY_CATEGORY = "ncert_textbook"
Pick = tuple[int, FusedChunk]  # (query index, candidate)


@dataclass
class EvidenceSelection:
    kept: list[RetrievedChunk]  # the evidence, in prompt order
    details: list[dict[str, Any]]  # one per kept chunk: cosine, query, ranks, fused score
    results: list[HybridResult]  # one per query, same order as the queries
    gated_out: int  # fused candidates (of all queries) below the tau gate

    @property
    def candidates(self) -> int:
        return len({f.chunk.chunk_id for r in self.results for f in r.fused})

    @property
    def fts_candidates(self) -> int:
        return len({f.chunk.chunk_id for r in self.results for f in r.fused if f.fts_rank is not None})

    def best_score(self, query_index: int | None = None) -> float | None:
        """Best cosine of one query (or of all), over every candidate, before the gate."""
        results = self.results if query_index is None else [self.results[query_index]]
        scores = [f.chunk.score for r in results for f in r.fused]
        return max(scores) if scores else None


def select_evidence(
    db: Session,
    queries: Sequence[tuple[str, Sequence[float]]],
    *,
    embedding_model: str,
    embedding_dim: int,
    config: FusionConfig,
    min_score: float,
    top_k: int,
    min_primary: int = 0,
) -> EvidenceSelection:
    """Hybrid search per query, the tau gate per query, then the gated lists interleaved by rank.

    Each query (text, vector) is searched on its own; a candidate is kept only if its cosine to
    *that* query reaches ``min_score``. The kept lists are then interleaved (rank 1 of each query,
    then rank 2, ...) without duplicates, so every query keeps its best evidence in the top k
    (in a conversation, the student's words still reach the prompt when the rewritten query
    scores higher). With ``config.use_fts`` off this is the earlier cosine-only behaviour.

    ``min_primary``: the textbook is the primary source, but supplementary pages written in
    everyday language can outrank it (measured 2026-12-08: for "What is inertia? Give an everyday
    example." the top 5 were all NASA, while nine NCERT chunks also passed tau, the best at fused
    rank 6). When fewer than ``min_primary`` chosen chunks are NCERT and other NCERT candidates
    passed the gate, the best-ranked of them replace the lowest-ranked supplementary picks. Only
    chunks that already passed tau are used, so this never admits weaker evidence.
    """
    results = [
        hybrid_search(
            db, text_, vector, embedding_model=embedding_model, embedding_dim=embedding_dim, config=config
        )
        for text_, vector in queries
    ]
    gated = [[(qi, f) for f in r.kept(min_score)] for qi, r in enumerate(results)]

    def pick_id(item: Pick) -> str:
        return item[1].chunk.chunk_id

    chosen = interleave(gated, top_k, key=pick_id)
    if min_primary > 0:
        everything = interleave(gated, sum(len(g) for g in gated), key=pick_id)
        chosen = ensure_primary(chosen, everything, min_primary)
    candidates = {f.chunk.chunk_id for r in results for f in r.fused}
    passed = {f.chunk.chunk_id for g in gated for _, f in g}
    return EvidenceSelection(
        kept=[f.chunk for _, f in chosen],
        details=[f.as_diagnostics(qi) for qi, f in chosen],
        results=results,
        gated_out=len(candidates - passed),
    )


def ensure_primary(chosen: list[Pick], ranked: Sequence[Pick], min_primary: int) -> list[Pick]:
    """Swap the lowest-ranked supplementary picks for the best-ranked gated NCERT candidates.

    ``ranked`` is every gated candidate in selection order (``chosen`` is its prefix). The result
    keeps selection order, has the same length, and never drops an NCERT pick.
    """

    def is_primary(item: Pick) -> bool:
        return item[1].chunk.category == PRIMARY_CATEGORY

    have = sum(1 for item in chosen if is_primary(item))
    taken = {item[1].chunk.chunk_id for item in chosen}
    spare = [item for item in ranked if is_primary(item) and item[1].chunk.chunk_id not in taken]
    need = min(min_primary - have, len(spare))
    if need <= 0:
        return chosen
    out = list(chosen)
    for incoming in spare[:need]:
        # Replace the last supplementary item (the weakest pick) with the next NCERT candidate.
        for i in range(len(out) - 1, -1, -1):
            if not is_primary(out[i]):
                out[i] = incoming
                break
    order = {item[1].chunk.chunk_id: n for n, item in enumerate(ranked)}
    return sorted(out, key=lambda item: order.get(item[1].chunk.chunk_id, len(order)))


def interleave[T](lists: Sequence[Sequence[T]], limit: int, key: Callable[[T], str] = _chunk_id) -> list[T]:
    """Rank 1 of each list, then rank 2 of each, ...; an item whose key was already taken is skipped."""
    out: list[T] = []
    seen: set[str] = set()
    for rank in range(max((len(x) for x in lists), default=0)):
        for found in lists:
            if rank < len(found) and key(found[rank]) not in seen and len(out) < limit:
                seen.add(key(found[rank]))
                out.append(found[rank])
    return out

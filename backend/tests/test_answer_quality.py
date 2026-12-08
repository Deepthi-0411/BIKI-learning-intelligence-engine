"""Answer-quality retrieval changes of 2026-12-08 (see docs/RETRIEVAL_EVALUATION.md):

* ``ensure_primary``: NCERT evidence that passed tau is not crowded out of the top k by
  supplementary pages (live: "What is inertia?" kept five NASA chunks, NCERT first at rank 6).
* ``retrieval_expansion_min_kept``: the concept query also runs when the student's own words leave
  too few chunks past tau (live: the seat-belt question kept one chunk at 0.478).

Providers are mocked (``tests.fakes``); the corpus is the one of ``tests.test_hybrid_retrieval``.
"""

from __future__ import annotations

from sqlalchemy.orm import Session, sessionmaker

from app.retrieval.retriever import FusedChunk, Pick, RetrievedChunk, ensure_primary
from app.schemas.tutor import RewriteDiagnostics
from tests.test_hybrid_retrieval import (  # noqa: F401  (corpus is a fixture)
    HYB_SETTINGS,
    NCERT,
    THIRD_LAW_Q,
    _answer,
    _ask,
    _concept,
    _service,
    corpus,
)


def _pick(chunk_id: str, category: str, score: float = 0.5) -> Pick:
    chunk = RetrievedChunk(
        chunk_id=chunk_id,
        source_id=chunk_id.split("#")[0],
        score=score,
        text="",
        section=None,
        section_title=None,
        page_start=None,
        page_end=None,
        category=category,
        title="t",
        publisher="p",
        url="https://example.org",
        publication_date=None,
        chapter=None,
    )
    return (0, FusedChunk(chunk, fused=score, vector_rank=None, fts_rank=None))


def _ids(picks: list[Pick]) -> list[str]:
    return [p[1].chunk.chunk_id for p in picks]


NASA = "supplementary_nasa"
NCERT_CAT = "ncert_textbook"


def test_ensure_primary_swaps_the_weakest_supplementary_picks_for_gated_ncert_chunks() -> None:
    ranked = [_pick(f"nasa#{i}", NASA) for i in range(5)] + [
        _pick("ncert#a", NCERT_CAT),
        _pick("ncert#b", NCERT_CAT),
        _pick("ncert#c", NCERT_CAT),
    ]
    out = ensure_primary(ranked[:5], ranked, min_primary=2)
    # Same size, the two best NCERT candidates in, the two lowest-ranked NASA picks out, in rank order.
    assert _ids(out) == ["nasa#0", "nasa#1", "nasa#2", "ncert#a", "ncert#b"]


def test_ensure_primary_leaves_enough_ncert_alone_and_never_invents_candidates() -> None:
    mixed = [_pick("ncert#a", NCERT_CAT), _pick("nasa#0", NASA), _pick("ncert#b", NCERT_CAT)]
    assert _ids(ensure_primary(mixed, mixed, min_primary=2)) == _ids(mixed)
    only_nasa = [_pick(f"nasa#{i}", NASA) for i in range(3)]
    # No NCERT chunk passed the gate: nothing to add, nothing removed.
    assert _ids(ensure_primary(only_nasa, only_nasa, min_primary=2)) == _ids(only_nasa)
    one = [_pick("nasa#0", NASA), _pick("nasa#1", NASA)]
    ranked = [*one, _pick("ncert#a", NCERT_CAT)]
    assert _ids(ensure_primary(one, ranked, min_primary=2)) == ["nasa#0", "ncert#a"]


def test_should_expand_on_too_few_kept_chunks_even_with_a_good_best_score() -> None:
    settings = HYB_SETTINGS.model_copy(
        update={"retrieval_expansion_below": 0.45, "retrieval_expansion_min_kept": 2}
    )
    service, _, _ = _service(settings=settings)
    assert service._should_expand(None, 0.478, own_kept=1)  # the live seat-belt case
    assert not service._should_expand(None, 0.478, own_kept=3)
    assert service._should_expand(None, 0.30, own_kept=5)  # the score trigger still applies
    rewritten = RewriteDiagnostics(method="rewritten", original="q", query="q2")
    assert not service._should_expand(rewritten, 0.30, own_kept=0)  # a rewrite formed the query
    off = HYB_SETTINGS.model_copy(
        update={"retrieval_expansion_min_kept": 0, "retrieval_expansion_below": 0.3}
    )
    service_off, _, _ = _service(settings=off)
    assert not service_off._should_expand(None, 0.478, own_kept=1)


def test_a_single_kept_chunk_triggers_the_concept_query(corpus: sessionmaker[Session]) -> None:  # noqa: F811
    settings = HYB_SETTINGS.model_copy(update={"retrieval_expansion_min_kept": 2})
    service, groq, _ = _service(_concept("Newton's third law action reaction"), _answer(), settings=settings)
    with corpus() as db:
        a = _ask(service, db, THIRD_LAW_Q)
    r = a.diagnostics.retrieval
    assert r.expansion is not None and r.expansion.method == "expanded"
    assert len(groq.requests) == 2  # concept query + answer
    assert a.status == "answered" and any(e.source_id == NCERT for e in a.evidence)

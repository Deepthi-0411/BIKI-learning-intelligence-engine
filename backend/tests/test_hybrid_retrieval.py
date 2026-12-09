"""Hybrid retrieval (cosine + PostgreSQL full-text search, reciprocal rank fusion), the tau gate
and the concept query for everyday-language questions.

Runs the real SQL (pgvector and to_tsvector) on the isolated test database with a small corpus
that mirrors the real problem: the passage that explains "passengers lurch forward when the bus
stops" talks about inertia and Newton's first law and shares no content word with the question,
while an acceleration example does mention a bus. Providers are MOCKED (``tests.fakes``):
bag-of-words query vectors and scripted Gemini replies, so the concept query here is scripted, not
model output. Live results are in docs/RETRIEVAL_EVALUATION.md.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

import pytest
from sqlalchemy import delete
from sqlalchemy.orm import Session, sessionmaker

from app.ingestion.acquire import Acquisition
from app.ingestion.chunker import Chunk, ChunkConfig, chunk_units
from app.ingestion.db_loader import load_chunks
from app.ingestion.manifest import SourceSpec
from app.ingestion.units import Unit
from app.models import KnowledgeChunk, Source
from app.retrieval import retriever
from app.retrieval.retriever import FusionConfig, hybrid_search, rrf, select_evidence
from app.schemas.tutor import RewriteDiagnostics
from app.services.gemini_provider import GeminiClient
from app.services.tutor_service import TutorService
from tests.fakes import GenResponse, MockGemini, contents_of, mock_gemini, unavailable
from tests.test_tutor import SETTINGS, _llm_json, embedder_for

NCERT, NASA, ISRO = "TEST-HYB-NCERT", "TEST-HYB-NASA", "TEST-HYB-ISRO"
CORPUS: dict[str, list[tuple[str, str, str]]] = {
    NCERT: [
        (
            "6.4",
            "Newton's first law of motion",
            "An object remains in a state of rest or of uniform motion in a straight line unless "
            "compelled to change that state by an applied force. This tendency of objects to resist a "
            "change in their state of rest or of uniform motion is called inertia.",
        ),
        (
            "6.6",
            "Newton's third law of motion",
            "To every action there is always an equal and opposite reaction. Action and reaction "
            "forces act on two different objects.",
        ),
        (
            "4.1.4",
            "Rate of change of velocity",
            "A bus starts from rest and its velocity increases uniformly. The acceleration of the bus "
            "is the change in velocity divided by the time taken.",
        ),
        (
            "6.5",
            "Momentum",
            "Momentum is the product of mass and velocity. A loaded truck has more momentum than a "
            "bicycle moving at the same speed.",
        ),
    ],
    NASA: [
        (
            "thrust",
            "How rockets fly",
            "A rocket engine throws exhaust gas backward at high speed, so the gas pushes the rocket "
            "forward. Thrust works in a vacuum: the rocket does not need air to push against.",
        ),
    ],
    ISRO: [
        (
            "pslv",
            "PSLV",
            "ISRO's PSLV launch vehicle has four stages that use solid and liquid propellants alternately.",
        ),
    ],
}
CATEGORY = {NCERT: "ncert_textbook", NASA: "supplementary_nasa", ISRO: "supplementary_isro"}
FIRST_LAW, THIRD_LAW, BUS = (f"{NCERT}#6.4", f"{NCERT}#6.6", f"{NCERT}#4.1.4")

BUS_QUESTION = "Why do passengers lurch forward when a moving bus stops suddenly?"
CONCEPT = "inertia Newton's first law of motion uniform motion"

# tau and the expansion trigger are fixed for the bag-of-words vectors of this corpus (see the
# cosines in test_corpus_cosines_are_what_the_tests_assume); the live values are in config.py.
# The "too few chunks past tau" trigger (retrieval_expansion_min_kept) is off here: in this six-chunk
# corpus one passage is often the whole answer; that trigger is tested in test_answer_quality.py.
HYB_SETTINGS = SETTINGS.model_copy(
    update={
        "retrieval_min_score": 0.3,
        "retrieval_expansion": True,
        "retrieval_expansion_below": 0.33,
        "retrieval_expansion_min_kept": 0,
        "retrieval_expansion_primary_below": -1.0,  # tested on its own below
    }
)


def _spec(source_id: str) -> SourceSpec:
    return SourceSpec(
        source_id=source_id,
        title=f"Test {source_id}",
        publisher="NCERT" if source_id == NCERT else source_id.rsplit("-", 1)[-1],
        date_basis="not_stated",
        chapter="6" if source_id == NCERT else None,
        url="https://example.org/x",
        format="pdf" if source_id == NCERT else "html",
        book_pages="94-95" if source_id == NCERT else None,
        category=CATEGORY[source_id],
        curriculum_topic="force_and_laws_of_motion",
        license_note="test only",
    )


def _acq(source_id: str) -> Acquisition:
    return Acquisition(
        source_id=source_id,
        url="https://example.org/x",
        final_url="https://example.org/x",
        path="data/raw/sources/x",
        sha256="0" * 64,
        size_bytes=1,
        content_type="text/html",
        http_last_modified=None,
        accessed_at="2026-12-08T00:00:00+00:00",
    )


def _chunks(source_id: str) -> list[Chunk]:
    units = [
        # Repeated so that every section is a chunk of its own (small sections are merged forward).
        Unit(
            kind="paragraph",
            text=" ".join([text] * 8),
            section=s,
            section_title=title,
            page=94 if source_id == NCERT else None,
        )
        for s, title, text in CORPUS[source_id]
    ]
    return chunk_units(source_id, units, ChunkConfig(target_tokens=400, overlap_tokens=0))


@pytest.fixture
def corpus(db_factory: sessionmaker[Session]) -> Iterator[sessionmaker[Session]]:
    def wipe() -> None:
        with db_factory() as db:
            db.execute(delete(KnowledgeChunk))
            db.execute(delete(Source))
            db.commit()

    wipe()
    embedder = embedder_for(HYB_SETTINGS)
    for sid in CORPUS:
        with db_factory() as db:
            load_chunks(db, _spec(sid), _acq(sid), _chunks(sid), embedder)
    try:
        yield db_factory
    finally:
        wipe()


def label(chunk: Any) -> str:
    """``SOURCE#section`` of a retrieved chunk."""
    return f"{chunk.source_id}#{chunk.section}"


def _vector(text: str) -> list[float]:
    return embedder_for(HYB_SETTINGS).embed_query(text)


def _select(db: Session, *texts: str, config: FusionConfig | None = None, min_score: float = 0.3):
    return select_evidence(
        db,
        [(t, _vector(t)) for t in texts],
        embedding_model=HYB_SETTINGS.gemini_embedding_model,
        embedding_dim=HYB_SETTINGS.embedding_dimensions,
        config=config or FusionConfig(),
        min_score=min_score,
        top_k=5,
    )


def _service(*script: Any, settings=HYB_SETTINGS) -> tuple[TutorService, MockGemini, MockGemini]:
    """(service, generation API, embedding API): one MockGemini serves both, as one SDK client does."""
    api = mock_gemini(*script)
    llm = GeminiClient(settings, client=api, sleep=api.sleeps.append)
    return TutorService(settings, embedder_for(settings, api), llm), api, api


def _concept(query: str, in_scope: bool = True) -> GenResponse:
    return GenResponse(json.dumps({"in_scope": in_scope, "query": query}))


def _answer(**overrides: Any) -> GenResponse:
    return GenResponse(_llm_json(**overrides))


# --------------------------------------------------------------------------- corpus check

THIRD_LAW_Q = "Is there an equal and opposite reaction to every action?"
ROCKET_Q = "How can a rocket push itself forward in a vacuum where there is no air?"
ISRO_Q = "Give me an ISRO example."
TEXTBOOK_MOMENTUM_Q = "What is momentum, the product of mass and velocity?"
EVERYDAY_MOMENTUM_Q = "Why is it hard to stop a heavy truck that is already moving?"
OHM_Q = "Explain Ohm's law for an electric circuit"


def _hybrid(db: Session, q: str, config: FusionConfig | None = None) -> retriever.HybridResult:
    return hybrid_search(
        db,
        q,
        _vector(q),
        embedding_model=HYB_SETTINGS.gemini_embedding_model,
        embedding_dim=HYB_SETTINGS.embedding_dimensions,
        config=config or FusionConfig(),
    )


def test_corpus_cosines_are_what_the_tests_assume(corpus: sessionmaker[Session]) -> None:
    """The premise: the bus question's words reach nothing above tau, its concept query does."""
    with corpus() as db:
        bus = _hybrid(db, BUS_QUESTION)
        concept = _hybrid(db, CONCEPT)
    assert max(f.chunk.score for f in bus.fused) < 0.3
    assert label(bus.fused[0].chunk) == BUS  # word overlap ("bus") favours the acceleration example
    assert label(concept.fused[0].chunk) == FIRST_LAW and concept.fused[0].chunk.score >= 0.3


# --------------------------------------------------------------------------- fusion and full-text search


def test_rrf_sums_weighted_reciprocal_ranks() -> None:
    scores = rrf([(1.0, ["a", "b"]), (0.5, ["b", "c"]), (0.0, ["d"])], k=60)
    assert scores == pytest.approx({"a": 1 / 61, "b": 1 / 62 + 0.5 / 61, "c": 0.5 / 62})
    assert "d" not in scores  # a list with weight 0 contributes nothing


def test_full_text_search_matches_exact_terms_and_treats_any_input_as_words(
    corpus: sessionmaker[Session],
) -> None:
    with corpus() as db:
        found = retriever.fts_search(db, "ISRO PSLV", limit=5)
        assert [cid for cid, _ in found][:1] == [c.chunk_id for c in _chunks(ISRO)]
        # Quotes, tsquery operators and SQL are only words: no syntax error, no injection.
        for hostile in ("'); DROP TABLE knowledge_chunks; --", "a & | ! :* <-> ( ) \\", "rocket's 'thrust'"):
            retriever.fts_search(db, hostile, limit=5)
        assert retriever.fts_search(db, "the of and is", limit=5) == []  # stop words only: no query
        assert retriever.fts_search(db, "", limit=5) == []
        assert db.query(KnowledgeChunk).count() == 6  # the hostile input changed nothing


def test_full_text_only_candidates_get_their_cosine_and_face_the_gate(corpus: sessionmaker[Session]) -> None:
    """Ohm's law: full-text search matches 'law' in the Newton passages; tau still refuses them."""
    with corpus() as db:
        r = _hybrid(db, OHM_Q, FusionConfig(candidates=2))
    fts_only = [f for f in r.fused if f.vector_rank is None]
    assert fts_only and all(f.fts_rank is not None for f in fts_only)
    assert all(0.0 <= f.chunk.score < 0.3 for f in fts_only)  # measured cosine, not a placeholder
    assert {label(f.chunk) for f in r.fused if f.fts_rank} <= {FIRST_LAW, THIRD_LAW}
    assert r.kept(0.3) == []


def test_vector_only_config_keeps_the_cosine_order(corpus: sessionmaker[Session]) -> None:
    with corpus() as db:
        r = _hybrid(db, TEXTBOOK_MOMENTUM_Q, FusionConfig(use_fts=False))
    scores = [f.chunk.score for f in r.fused]
    assert scores == sorted(scores, reverse=True) and r.fts_candidates == 0
    assert all(f.fts_rank is None for f in r.fused)


def test_evidence_is_deduplicated_across_query_variants(corpus: sessionmaker[Session]) -> None:
    with corpus() as db:
        sel = _select(db, THIRD_LAW_Q, "Explain action and reaction forces")
        both = _select(db, BUS_QUESTION, CONCEPT)
    ids = [c.chunk_id for c in sel.kept]
    assert len(ids) == len(set(ids)) and label(sel.kept[0]) == THIRD_LAW
    assert [label(c) for c in both.kept] == [FIRST_LAW]
    assert both.details[0]["query"] == 1  # found through the concept query, not the student's words
    assert both.gated_out > 0  # the bus example and the rest stayed out


# --------------------------------------------------------------------------- the tutor pipeline


def _ask(service: TutorService, db: Session, question: str, **kw: Any):
    return service.answer(db, question, **kw)


def test_everyday_bus_question_reaches_inertia_through_the_concept_query(
    corpus: sessionmaker[Session],
) -> None:
    service, gen, emb = _service(_concept(CONCEPT), _answer(answer_markdown="Inertia [E1].", citations=[]))
    with corpus() as db:
        a = _ask(service, db, BUS_QUESTION)
    r = a.diagnostics.retrieval
    assert a.status == "answered" and r.grounded and r.threshold == 0.3  # tau unchanged
    assert [(e.evidence_id, f"{e.source_id}#{_section(e.chunk_id)}") for e in a.evidence] == [
        ("E1", FIRST_LAW)
    ]
    assert r.expansion is not None and r.expansion.method == "expanded" and r.expansion.query == CONCEPT
    assert r.expansion.best_score_before is not None and r.expansion.best_score_before < 0.3
    assert r.queries == [BUS_QUESTION, CONCEPT] and r.method == "hybrid"
    assert r.chunks[0]["query"] == 1 and r.chunks[0]["cosine"] >= 0.3
    expansion_body, answer_body = gen.bodies()
    assert set(expansion_body["schema"]["properties"]) == {"in_scope", "query"}
    assert expansion_body["thinking_level"] == "MINIMAL"  # GEMINI_HELPER_THINKING_LEVEL
    assert BUS_QUESTION in contents_of(expansion_body)
    assert BUS_QUESTION in contents_of(answer_body)  # the answer is still to the student's words
    assert "tendency of objects to resist a change" in contents_of(answer_body)
    assert len(emb.calls()) == 2  # the student's words, then the concept query
    assert a.diagnostics.embedding is not None and a.diagnostics.embedding.attempts == 2
    assert [c.chunk_id for c in a.citations] == [a.evidence[0].chunk_id]


def _section(chunk_id: str) -> str:
    with_section = {c.chunk_id: c.section for sid in CORPUS for c in _chunks(sid)}
    return with_section[chunk_id] or ""


def test_without_the_concept_query_the_bus_question_is_refused_at_the_same_tau(
    corpus: sessionmaker[Session],
) -> None:
    settings = HYB_SETTINGS.model_copy(update={"retrieval_expansion": False})
    service, gen, _ = _service(
        _answer(answer_markdown="Because of inertia [E1].", citations=[{"evidence_id": "E1", "claim": "x"}]),
        settings=settings,
    )
    with corpus() as db:
        a = _ask(service, db, BUS_QUESTION)
    r = a.diagnostics.retrieval
    assert a.status == "insufficient_evidence" and a.evidence == [] and a.citations == []
    assert r.expansion is None and r.fts_candidates > 0 and r.gated_out > 0  # "bus" matched: not admitted
    # Nothing passed tau, so no answer request was sent (GENERATE_WITHOUT_EVIDENCE=false).
    assert (
        gen.requests == []
        and "generation_skipped: no evidence passed the threshold" in a.diagnostics.warnings
    )


def test_textbook_wording_of_newtons_third_law_needs_no_concept_query(corpus: sessionmaker[Session]) -> None:
    service, gen, _ = _service(_answer())
    with corpus() as db:
        a = _ask(service, db, THIRD_LAW_Q)
    assert a.status == "answered" and len(gen.requests) == 1  # no expansion call
    assert a.diagnostics.retrieval.expansion is None
    assert a.evidence[0].chunk_id in {c.chunk_id for c in _chunks(NCERT) if c.section == "6.6"}


def test_rocket_thrust_in_vacuum_retrieves_the_nasa_passage(corpus: sessionmaker[Session]) -> None:
    service, gen, _ = _service(_answer())
    with corpus() as db:
        a = _ask(service, db, ROCKET_Q)
    assert a.status == "answered" and len(gen.requests) == 1
    assert (a.evidence[0].source_id, a.evidence[0].category) == (NASA, "supplementary_nasa")
    detail = a.diagnostics.retrieval.chunks[0]
    assert detail["vector_rank"] == 1 and detail["fts_rank"] == 1


def test_a_vague_isro_request_reaches_the_isro_passage(corpus: sessionmaker[Session]) -> None:
    service, gen, _ = _service(_concept("ISRO PSLV launch vehicle stages"), _answer())
    with corpus() as db:
        a = _ask(service, db, ISRO_Q)
    r = a.diagnostics.retrieval
    assert r.expansion is not None and r.expansion.method == "expanded"
    assert [e.source_id for e in a.evidence] == [ISRO] and a.evidence[0].category == "supplementary_isro"
    assert len(gen.requests) == 2


def test_everyday_paraphrase_and_textbook_wording_reach_the_same_passage(
    corpus: sessionmaker[Session],
) -> None:
    textbook, g1, _ = _service(_answer())
    everyday, g2, _ = _service(_concept("momentum mass velocity loaded truck"), _answer())
    with corpus() as db:
        a = _ask(textbook, db, TEXTBOOK_MOMENTUM_Q)
        b = _ask(everyday, db, EVERYDAY_MOMENTUM_Q)
    momentum = next(c.chunk_id for c in _chunks(NCERT) if c.section == "6.5")
    assert a.evidence[0].chunk_id == momentum and len(g1.requests) == 1  # strong match: no expansion
    assert b.evidence[0].chunk_id == momentum and len(g2.requests) == 2
    assert b.diagnostics.retrieval.expansion is not None


def test_ohms_law_is_refused_and_not_stretched_into_mechanics(corpus: sessionmaker[Session]) -> None:
    service, gen, emb = _service(
        _concept("", in_scope=False),
        _answer(status="insufficient_evidence", answer_markdown="Not in my sources.", citations=[]),
    )
    with corpus() as db:
        a = _ask(service, db, OHM_Q)
    r = a.diagnostics.retrieval
    assert a.status == "out_of_scope" and a.evidence == [] and a.citations == []
    assert r.expansion is not None and r.expansion.method == "out_of_scope" and r.expansion.query is None
    assert r.queries == [OHM_Q] and len(emb.calls()) == 1  # nothing else searched
    assert r.fts_candidates >= 2 and r.gated_out >= 2  # 'law' matched Newton passages; the gate held
    assert len(gen.requests) == 1  # no answer generation without evidence
    assert gen.bodies()[0]["max_output_tokens"] == 512


def test_a_failed_concept_query_falls_back_to_the_students_words(corpus: sessionmaker[Session]) -> None:
    service, gen, _ = _service(
        unavailable(),
        _answer(status="insufficient_evidence", answer_markdown="Not in my sources.", citations=[]),
    )
    with corpus() as db:
        a = _ask(service, db, BUS_QUESTION)
    r = a.diagnostics.retrieval
    assert r.expansion is not None and r.expansion.method == "failed"
    assert r.expansion.reason == "provider_error: unavailable" and r.expansion.attempts == 1  # no retry
    assert "expansion_failed: provider_error: unavailable" in a.diagnostics.warnings
    assert a.status == "insufficient_evidence" and len(gen.requests) == 1  # the failed concept query only


@pytest.mark.parametrize(
    ("reply", "reason"),
    [
        ('{"in_scope": true, "query": ""}', "invalid_output: empty query"),
        ('{"in_scope": "yes", "query": "inertia"}', "invalid_output: schema mismatch"),
        ("not json", "invalid_output: not JSON"),
        (json.dumps({"in_scope": True, "query": "inertia " * 60}), "invalid_output: query too long"),
    ],
)
def test_invalid_concept_output_is_not_used(corpus: sessionmaker[Session], reply: str, reason: str) -> None:
    service, _, emb = _service(GenResponse(reply), _answer(status="insufficient_evidence", citations=[]))
    with corpus() as db:
        a = _ask(service, db, BUS_QUESTION)
    assert a.diagnostics.retrieval.expansion.reason == reason  # type: ignore[union-attr]
    assert len(emb.calls()) == 1 and a.evidence == []


def test_a_rewritten_follow_up_gets_no_concept_query(corpus: sessionmaker[Session]) -> None:
    service, gen, _ = _service(_answer(status="insufficient_evidence", citations=[]))
    rewrite = RewriteDiagnostics(method="rewritten", original="And the bus?", query=BUS_QUESTION)
    with corpus() as db:
        a = _ask(service, db, "And the bus?", retrieval_query=BUS_QUESTION, rewrite=rewrite)
    assert a.diagnostics.retrieval.expansion is None and len(gen.requests) == 1


def test_a_refusal_with_evidence_gets_one_concept_query_and_a_second_answer(
    corpus: sessionmaker[Session],
) -> None:
    # D48, live 2026-12-09: a textbook question in everyday words passed tau with passages near the
    # topic, the model refused, and no concept query had run. The retry searches in textbook terms.
    service, gen, _ = _service(
        _answer(status="insufficient_evidence", answer_markdown="Not in my sources.", citations=[]),
        _concept("Newton's third law of motion action and reaction"),
        _answer(),
    )
    with corpus() as db:
        a = _ask(service, db, THIRD_LAW_Q)
    d = a.diagnostics
    assert a.status == "answered" and len(gen.requests) == 3
    assert d.warnings[0] == "second_chance_after_refusal: concept query retried"
    assert d.retrieval.expansion is not None and d.retrieval.expansion.method == "expanded"
    assert d.requests.answer == 2 and d.requests.generation == 3


def test_the_refusal_stands_when_the_second_chance_also_refuses(corpus: sessionmaker[Session]) -> None:
    refusal = {"status": "insufficient_evidence", "answer_markdown": "Not in my sources.", "citations": []}
    service, gen, _ = _service(
        _answer(**refusal), _concept("Newton's third law of motion"), _answer(**refusal)
    )
    with corpus() as db:
        a = _ask(service, db, THIRD_LAW_Q)
    assert a.status == "insufficient_evidence" and len(gen.requests) == 3
    assert "second_chance_failed: insufficient_evidence" in a.diagnostics.warnings

"""REAL Gemini API tests. Skipped unless explicitly enabled; they send a few requests.

Enable (from backend/, with GEMINI_API_KEY in backend/.env):

    $env:RUN_LIVE_PROVIDERS = "1"; uv run pytest tests/live -v                   # PowerShell
    RUN_LIVE_PROVIDERS=1 uv run pytest tests/live -v                              # bash

The RAG test reads the development database (ingested corpus with gemini-embedding-2 vectors in
chunk_embeddings) and writes nothing. Requests contain fixed curriculum questions only, never
student data. A failure here is a real provider or application result, not a mocked one; a 503
from the primary model is expected to be absorbed by the fallback model in the RAG test.
"""

from __future__ import annotations

import json
import os

import pytest

from app.core.config import Settings
from app.ingestion.embedder import GeminiEmbedder
from app.services.gemini_factory import build_generation_router
from app.services.gemini_provider import GeminiClient

pytestmark = pytest.mark.live

ENABLED = os.environ.get("RUN_LIVE_PROVIDERS") == "1"
SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string"}, "citations": {"type": "array", "items": {"type": "string"}}},
    "required": ["answer", "citations"],
}
PROMPT = 'Evidence E1: "A force is a push or a pull on an object."\nQuestion: What is a force? Cite E1.'


@pytest.fixture(scope="module")
def settings() -> Settings:
    if not ENABLED:
        pytest.skip("live provider tests are off (set RUN_LIVE_PROVIDERS=1)")
    s = Settings()
    if s.gemini_api_key is None:
        pytest.skip("GEMINI_API_KEY must be set")
    return s


def test_live_structured_generation(settings: Settings) -> None:
    router = build_generation_router(settings)
    r = router.generate_json(
        system_instruction="Answer only from the evidence. Reply as JSON.",
        contents=PROMPT,
        response_json_schema=SCHEMA,
        thinking_level=settings.gemini_helper_thinking_level,
    )
    assert r.model_requested in settings.generation_models and r.http_status == 200
    data = json.loads(r.text)
    assert data["answer"] and "E1" in data["citations"]
    print(
        f"\nLIVE {r.model_requested} version={r.model_version} id={r.response_id} attempts={len(r.attempts)} "
        f"fallback={r.provider_fallback_reason} tokens={r.usage} latency_ms={r.latency_ms:.0f}"
    )


def test_live_primary_model_alone(settings: Settings) -> None:
    """The primary without routing: its own state (a 503 from an overloaded model is reported, not hidden)."""
    try:
        r = GeminiClient(settings).generate_json(
            system_instruction="Reply as JSON.",
            contents=PROMPT,
            response_json_schema=SCHEMA,
            thinking_level=settings.gemini_helper_thinking_level,
        )
    except Exception as exc:  # report the real outcome, then fail
        pytest.fail(f"{settings.gemini_model}: {getattr(exc, 'kind', type(exc).__name__)}")
    assert r.model_requested == settings.gemini_model


def test_live_embeddings_have_the_configured_dimensions(settings: Settings) -> None:
    e = GeminiEmbedder(settings, cache_path=None)
    doc = e.embed_documents([("Force", "A force is a push or a pull on an object.")])[0]
    related, unrelated = e.embed_queries(["What is a force?", "Who won the cricket world cup?"])
    assert len(doc) == len(related) == settings.embedding_dimensions

    def cos(a: list[float], b: list[float]) -> float:
        return sum(x * y for x, y in zip(a, b, strict=True))

    print(f"\nLIVE {e.model} cos(related)={cos(doc, related):.3f} cos(unrelated)={cos(doc, unrelated):.3f}")
    assert cos(doc, related) > cos(doc, unrelated)


def test_live_grounded_rag_answer(settings: Settings) -> None:
    from app.database.session import build_engine, build_session_factory
    from app.models import KnowledgeChunk
    from app.services.tutor_service import TutorService

    engine = build_engine(settings)
    try:
        service = TutorService(settings, GeminiEmbedder(settings), build_generation_router(settings))
        with build_session_factory(engine)() as db:
            a = service.answer(db, "Why does a rocket move upward when it fires its engine?", "learn")
            stored = {c.chunk_id: db.get(KnowledgeChunk, c.chunk_id) for c in a.citations}
            db.rollback()  # read-only
    finally:
        engine.dispose()
    d = a.diagnostics
    print(
        f"\nLIVE RAG status={a.status} model={d.model_used} fallback={d.provider_fallback_reason} "
        f"attempts={d.attempts} http={d.http_status} id={d.response_id} kept={d.retrieval.kept} "
        f"citations={[c.chunk_id for c in a.citations]} warnings={d.warnings} latency={d.latency_ms}"
    )
    assert a.status == "answered", d.provider_error
    assert d.provider == "gemini" and d.model_requested == settings.gemini_model
    assert d.retrieval.grounded and a.citations
    assert all(stored.values()), "every citation must resolve to a stored chunk"
    assert not any(w.startswith("unknown_citation_removed") for w in d.warnings)

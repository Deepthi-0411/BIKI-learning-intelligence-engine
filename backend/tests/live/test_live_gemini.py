"""REAL Gemini API tests. Skipped unless explicitly enabled; they send a few requests to Google.

Enable (from backend/, with GEMINI_API_KEY in backend/.env):

    $env:RUN_LIVE_GEMINI = "1"; uv run pytest tests/live -v                      # PowerShell
    RUN_LIVE_GEMINI=1 uv run pytest tests/live -v                                 # bash

The diagnostic candidate model (GEMINI_CANDIDATE_MODEL) is only called when
RUN_LIVE_GEMINI_CANDIDATE=1 is also set. The RAG test reads the development database
(ingested corpus) and writes nothing. Requests contain fixed curriculum questions only, never
student data. A failure here is a real provider or application result, not a mocked one.
"""

from __future__ import annotations

import os
from typing import Any

import pytest

from app.core.config import Settings
from app.services.gemini_client import GeminiClient

pytestmark = pytest.mark.live

ENABLED = os.environ.get("RUN_LIVE_GEMINI") == "1"
CANDIDATE_ENABLED = ENABLED and os.environ.get("RUN_LIVE_GEMINI_CANDIDATE") == "1"
SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string"}, "citations": {"type": "array", "items": {"type": "string"}}},
    "required": ["answer", "citations"],
}
PROMPT = 'Evidence E1: "A force is a push or a pull on an object."\nQuestion: What is a force? Cite E1.'


@pytest.fixture(scope="module")
def settings() -> Settings:
    if not ENABLED:
        pytest.skip("live Gemini tests are off (set RUN_LIVE_GEMINI=1)")
    s = Settings()
    if s.gemini_api_key is None:
        pytest.skip("GEMINI_API_KEY is not set")
    return s


def _generate(settings: Settings, model: str) -> Any:
    client = GeminiClient(settings.model_copy(update={"gemini_model": model, "gemini_fallback_model": None}))
    return client.generate_json(
        system_instruction="Answer only from the evidence. Reply as JSON.",
        contents=PROMPT,
        response_json_schema=SCHEMA,
    )


def test_live_structured_generation_with_configured_model(settings: Settings) -> None:
    import json

    r = _generate(settings, settings.gemini_model)
    assert r.model_used == settings.gemini_model and r.http_status == 200 and r.response_id
    data = json.loads(r.text)
    assert data["answer"] and "E1" in data["citations"]
    print(
        f"\nLIVE {r.model_used} version={r.model_version} id={r.response_id} attempts={len(r.attempts)} "
        f"tokens={r.usage} server_timing={r.server_timing}"
    )


def test_live_grounded_rag_answer(settings: Settings) -> None:
    from app.database.session import build_engine, build_session_factory
    from app.ingestion.embedder import GeminiEmbedder
    from app.models import KnowledgeChunk
    from app.services.tutor_service import TutorService

    engine = build_engine(settings)
    try:
        service = TutorService(settings, GeminiEmbedder(settings), GeminiClient(settings))
        with build_session_factory(engine)() as db:
            a = service.answer(db, "Why does a rocket move upward when it fires its engine?", "learn")
            stored = {c.chunk_id: db.get(KnowledgeChunk, c.chunk_id) for c in a.citations}
            db.rollback()  # read-only
    finally:
        engine.dispose()
    d = a.diagnostics
    print(
        f"\nLIVE RAG status={a.status} model={d.model_used} attempts={d.attempts} http={d.http_status} "
        f"id={d.response_id} kept={d.retrieval.kept} citations={[c.chunk_id for c in a.citations]} "
        f"warnings={d.warnings} latency={d.latency_ms}"
    )
    assert a.status == "answered", d.provider_error
    assert d.model_requested == d.model_used == settings.gemini_model and not d.fallback_used
    assert d.retrieval.grounded and a.citations
    assert all(stored.values()), "every citation must resolve to a stored chunk"
    assert not any(w.startswith("unknown_citation_removed") for w in d.warnings)


@pytest.mark.skipif(not CANDIDATE_ENABLED, reason="candidate model check off (RUN_LIVE_GEMINI_CANDIDATE=1)")
def test_live_candidate_model(settings: Settings) -> None:
    """Records whether GEMINI_CANDIDATE_MODEL works today. A failure keeps it unverified."""
    if not settings.gemini_candidate_model:
        pytest.skip("GEMINI_CANDIDATE_MODEL is not set")
    r = _generate(settings, settings.gemini_candidate_model)
    assert r.model_used == settings.gemini_candidate_model and r.http_status == 200

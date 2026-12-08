"""The operational scripts of the Cohere + Groq migration: ``scripts.check_providers`` and
``scripts.reembed``. MOCKED providers (``tests.fakes``); the re-embedding runs against the test
database. Reports go to a temporary directory, never to evaluation/results.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest
from sqlalchemy import func, select, update
from sqlalchemy.engine import URL
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings
from app.ingestion.embedder import CohereEmbedder
from app.models import ChunkEmbedding, KnowledgeChunk
from scripts import check_providers, reembed
from tests.conftest import settings_for
from tests.fakes import TEST_KEY, GenResponse, HttpError, MockCohere, MockGroq, MockOpenAI
from tests.test_knowledge_store import _load_all, store  # noqa: F401  (fixture)
from tests.test_tutor import embedder_for

MODEL = "embed-v5.0-fast"


def _route(
    monkeypatch: pytest.MonkeyPatch,
    groq: MockGroq,
    cohere: MockCohere,
    openai: MockOpenAI | None = None,
) -> None:
    """Every ``httpx.Client`` the scripts build talks to the mocks, chosen by host."""
    real_client = httpx.Client

    def handle(request: httpx.Request) -> httpx.Response:
        if request.url.host == "api.groq.com":
            api = groq
        elif request.url.host == "api.openai.com":
            api = openai
        else:
            api = cohere
        if api is None:
            raise AssertionError(f"No OpenAI mock configured for {request.url.host}")
        return api.transport.handle_request(request)

    monkeypatch.setattr(httpx, "Client", lambda *a, **kw: real_client(transport=httpx.MockTransport(handle)))


@pytest.fixture
def keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GROQ_API_KEY", TEST_KEY)
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setenv("COHERE_API_KEY", TEST_KEY)
    for name in ("GROQ_RETRY_INITIAL_DELAY_S", "GROQ_RETRY_MAX_DELAY_S", "COHERE_RETRY_INITIAL_DELAY_S"):
        monkeypatch.setenv(name, "0")
    monkeypatch.setenv("COHERE_RETRY_MAX_DELAY_S", "0")
    monkeypatch.setenv("GROQ_RETRY_JITTER_S", "0")


# --------------------------------------------------------------------------- check_providers


def _check(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, groq: MockGroq, cohere: MockCohere
) -> tuple[int, str]:
    _route(monkeypatch, groq, cohere)
    monkeypatch.setattr(check_providers, "RESULTS_DIR", tmp_path)
    lines: list[str] = []
    code = check_providers.main([], out=lines.append)
    return code, "\n".join(lines)


def test_check_providers_passes_with_working_keys(
    keys: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    groq = MockGroq(GenResponse('{"answer": "Inertia is resistance to change.", "is_physics": true}'))
    cohere = MockCohere()
    code, text = _check(monkeypatch, tmp_path, groq, cohere)
    assert code == 0, text
    assert text.count("[PASS]") == 4 and text.count("[SKIP]") == 2 and "[FAIL]" not in text
    assert [b["input_type"] for b in cohere.embed_bodies()] == ["search_document", "search_query"]
    assert all(b["output_dimension"] == 768 for b in cohere.embed_bodies())
    assert len(list(tmp_path.glob("provider_check_*.json"))) == 1
    report = next(tmp_path.glob("provider_check_*.json")).read_text(encoding="utf-8")
    assert TEST_KEY not in text and TEST_KEY not in report


def test_check_providers_tests_openai_when_configured(
    keys: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", TEST_KEY)
    groq = MockGroq(GenResponse('{"answer":"Inertia resists change.", "is_physics": true}'))
    openai = MockOpenAI(GenResponse('{"answer":"Inertia resists change.", "is_physics": true}'))
    cohere = MockCohere()
    _route(monkeypatch, groq, cohere, openai)
    monkeypatch.setattr(check_providers, "RESULTS_DIR", tmp_path)
    lines: list[str] = []

    code = check_providers.main([], out=lines.append)
    text = "\n".join(lines)

    assert code == 0, text
    assert "[PASS] openai_model_listed" in text and "[PASS] openai_structured_generation" in text
    assert len(openai.requests) == 2 and openai.bodies()[0]["response_format"]["type"] == "json_schema"
    assert TEST_KEY not in text


def test_check_providers_fails_on_an_unlisted_model_and_a_rejected_key(
    keys: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    groq = MockGroq(HttpError(401, error_type="invalid_api_key"), model_ids=("llama-3.3-70b-versatile",))
    cohere = MockCohere(known_models=())
    code, text = _check(monkeypatch, tmp_path, groq, cohere)
    assert code == 1
    assert "[FAIL] groq_model_listed" in text and "[FAIL] groq_structured_generation" in text
    assert "auth" in text and "[FAIL] cohere_model" in text
    assert TEST_KEY not in text


def test_check_providers_needs_both_keys(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("GROQ_API_KEY", TEST_KEY)
    monkeypatch.setenv("COHERE_API_KEY", "")
    groq, cohere = MockGroq(), MockCohere()
    code, text = _check(monkeypatch, tmp_path, groq, cohere)
    assert code == 2 and "COHERE_API_KEY" in text and "GROQ_API_KEY" not in text
    assert groq.requests == [] and cohere.requests == []  # nothing is sent without both keys


# --------------------------------------------------------------------------- reembed


def test_validate_vectors_rejects_wrong_count_dimension_nan_and_zero() -> None:
    good = [1.0] + [0.0] * 767
    assert reembed.validate_vectors([good, good], 2, 768) == []
    problems = reembed.validate_vectors([good, [1.0] * 10, [float("nan")] * 768, [0.0] * 768], 5, 768)
    assert problems == [
        "4 vectors for 5 chunks",
        "vector 1: 10 dimensions, expected 768",
        "vector 2: non-finite value",
        "vector 3: zero vector",
    ]


@pytest.fixture
def stored(store: sessionmaker[Session]) -> Iterator[sessionmaker[Session]]:  # noqa: F811
    """The test corpus loaded, then its Cohere vectors removed and one legacy vector set."""
    _load_all(store, embedder_for())
    with store() as db:
        db.execute(ChunkEmbedding.__table__.delete())
        first = db.scalars(select(KnowledgeChunk.chunk_id).order_by(KnowledgeChunk.chunk_id)).first()
        db.execute(
            update(KnowledgeChunk)
            .where(KnowledgeChunk.chunk_id == first)
            .values(embedding=[0.5] * 768, embedding_model="gemini-embedding-2", embedding_dim=768)
        )
        db.commit()
    yield store


def _reembed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, migrated_db: URL, api: MockCohere, *argv: str
) -> tuple[int, str]:
    settings = settings_for(migrated_db, cohere_api_key=TEST_KEY, cohere_retry_initial_delay_s=0)
    monkeypatch.setattr(reembed, "Settings", lambda: settings)

    def embedder(s: Settings) -> CohereEmbedder:  # no disk cache in tests
        return CohereEmbedder(s, transport=api.transport, cache_path=None, sleep=lambda _s: None)

    monkeypatch.setattr(reembed, "CohereEmbedder", embedder)
    monkeypatch.setattr(reembed, "RESULTS_DIR", tmp_path)
    lines: list[str] = []
    code = reembed.main(list(argv), out=lines.append)
    return code, "\n".join(lines)


def _counts(factory: sessionmaker[Session]) -> tuple[int, int, int]:
    with factory() as db:
        chunks = db.scalar(select(func.count()).select_from(KnowledgeChunk)) or 0
        vectors = db.scalar(
            select(func.count()).select_from(ChunkEmbedding).where(ChunkEmbedding.embedding_model == MODEL)
        )
        legacy = db.scalar(
            select(func.count()).select_from(KnowledgeChunk).where(KnowledgeChunk.embedding.is_not(None))
        )
    return chunks, vectors or 0, legacy or 0


def test_reembed_stores_and_verifies_one_vector_per_chunk(
    stored: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch, tmp_path: Path, migrated_db: URL
) -> None:
    chunks, vectors, legacy = _counts(stored)
    assert chunks > 0 and vectors == 0 and legacy == 1
    with stored() as db:
        before = {
            c.chunk_id: (c.text, c.page_start, c.section, c.content_hash)
            for c in db.scalars(select(KnowledgeChunk))
        }

    api = MockCohere()
    code, text = _reembed(monkeypatch, tmp_path, migrated_db, api)
    assert code == 0, text
    assert _counts(stored) == (chunks, chunks, 1)  # every chunk embedded; the legacy vector kept
    assert all(
        b["input_type"] == "search_document" and b["output_dimension"] == 768 for b in api.embed_bodies()
    )
    assert sum(len(t) for t in api.calls()) == chunks
    with stored() as db:
        after = {
            c.chunk_id: (c.text, c.page_start, c.section, c.content_hash)
            for c in db.scalars(select(KnowledgeChunk))
        }
    assert after == before  # chunk text, IDs, pages and hashes untouched
    report = next(tmp_path.glob("reembed_*.json")).read_text(encoding="utf-8")
    assert '"ok": true' in report and '"legacy_gemini_vectors_kept": 1' in report


def test_reembed_writes_nothing_when_embedding_fails(
    stored: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch, tmp_path: Path, migrated_db: URL
) -> None:
    chunks, _, _ = _counts(stored)
    code, text = _reembed(monkeypatch, tmp_path, migrated_db, MockCohere(drop_one=True))
    assert code == 1 and "EMBEDDING FAILED (bad_response)" in text
    assert _counts(stored) == (chunks, 0, 1)


def test_reembed_dry_run_sends_nothing(
    stored: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch, tmp_path: Path, migrated_db: URL
) -> None:
    api = MockCohere()
    code, text = _reembed(monkeypatch, tmp_path, migrated_db, api, "--dry-run")
    assert code == 0 and api.requests == [] and '"stored_vectors": 0' in text and '"ok": false' in text
    assert list(tmp_path.iterdir()) == []

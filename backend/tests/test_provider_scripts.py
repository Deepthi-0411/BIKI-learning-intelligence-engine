"""The operational scripts: ``scripts.check_providers`` and ``scripts.reembed``.

MOCKED Gemini (``tests.fakes.MockGemini`` passed as the SDK client); the re-embedding runs against
the test database. Reports go to a temporary directory, never to evaluation/results.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import func, select, update
from sqlalchemy.engine import URL
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings
from app.ingestion.embedder import GeminiEmbedder
from app.models import ChunkEmbedding, KnowledgeChunk
from scripts import check_providers, reembed
from tests.conftest import settings_for
from tests.fakes import (
    EMBED_MODEL,
    FALLBACK_MODEL,
    GEN_MODEL,
    TEST_KEY,
    GenResponse,
    HttpError,
    MockGemini,
    unavailable,
)
from tests.test_knowledge_store import _load_all, store  # noqa: F401  (fixture)
from tests.test_tutor import embedder_for

TINY = GenResponse('{"answer": "Every action has an equal and opposite reaction.", "is_physics": true}')

# --------------------------------------------------------------------------- check_providers


def _check(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, api: MockGemini | None) -> tuple[int, str]:
    monkeypatch.setattr(check_providers, "RESULTS_DIR", tmp_path)
    lines: list[str] = []
    code = check_providers.main([], out=lines.append, sdk=api)
    return code, "\n".join(lines)


def test_check_providers_passes_with_both_models_and_embeddings(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    api = MockGemini(script={GEN_MODEL: [TINY], FALLBACK_MODEL: [TINY]})
    code, text = _check(monkeypatch, tmp_path, api)
    assert code == 0, text
    assert text.count("[PASS]") == 6 and "[FAIL]" not in text and "[WARN]" not in text
    assert api.models_sent() == [GEN_MODEL, FALLBACK_MODEL]  # each model checked on its own
    assert all(r["thinking_level"] == "MINIMAL" and r["max_output_tokens"] == 256 for r in api.requests)
    (texts,) = api.calls()  # one uncached embedding request: a document and a query
    assert texts[0].startswith("title: Check | text: ") and texts[1].startswith(
        "task: search result | query: "
    )
    assert api.embed_requests[0]["dims"] == 768
    report = json.loads(next(tmp_path.glob("provider_check_*.json")).read_text(encoding="utf-8"))
    assert report["checks"]["embedding"]["dims"] == [768, 768]
    assert TEST_KEY not in text


def test_a_failing_fallback_model_is_only_a_warning(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    api = MockGemini(script={GEN_MODEL: [TINY], FALLBACK_MODEL: [unavailable()] * 2})
    code, text = _check(monkeypatch, tmp_path, api)
    assert code == 0, text
    assert "[WARN] generation_fallback_structured_json" in text and "unavailable" in text


def test_check_providers_fails_on_an_unlisted_model_and_a_rejected_request(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    api = MockGemini(
        script={GEN_MODEL: [HttpError(403, "PERMISSION_DENIED")], FALLBACK_MODEL: [TINY]},
        model_list={FALLBACK_MODEL: ("generateContent",), EMBED_MODEL: ("embedContent",)},
    )
    code, text = _check(monkeypatch, tmp_path, api)
    assert code == 1
    assert "[FAIL] generation_model_listed" in text and "[FAIL] generation_structured_json" in text
    assert "auth" in text and "[PASS] embedding" in text
    assert len(api.requests) == 2  # the 403 is not retried


def test_check_providers_needs_the_key(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "")
    code, text = _check(monkeypatch, tmp_path, None)
    assert code == 2 and "GEMINI_API_KEY" in text
    assert list(tmp_path.iterdir()) == []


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


def _move_vectors_to_legacy_columns(factory: sessionmaker[Session], *, corrupt_first: bool = False) -> None:
    """Copy each chunk's vector into the legacy knowledge_chunks columns, then empty chunk_embeddings.

    This is the state the real database was in before the migration back to Gemini: the
    gemini-embedding-2 vectors lived only in knowledge_chunks.embedding."""
    with factory() as db:
        for row in db.scalars(select(ChunkEmbedding)):
            vector = [0.5] * 768 if corrupt_first else list(row.embedding)
            corrupt_first = False
            db.execute(
                update(KnowledgeChunk)
                .where(KnowledgeChunk.chunk_id == row.chunk_id)
                .values(embedding=vector, embedding_model=row.embedding_model, embedding_dim=768)
            )
        db.execute(ChunkEmbedding.__table__.delete())
        db.commit()


@pytest.fixture
def stored(store: sessionmaker[Session]) -> Iterator[sessionmaker[Session]]:  # noqa: F811
    """The test corpus loaded, then its chunk_embeddings removed (no vector for the model)."""
    _load_all(store, embedder_for())
    with store() as db:
        db.execute(ChunkEmbedding.__table__.delete())
        db.commit()
    yield store


def _reembed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, migrated_db: URL, api: MockGemini, *argv: str
) -> tuple[int, str]:
    settings = settings_for(migrated_db, gemini_api_key=TEST_KEY, gemini_embedding_retry_initial_delay_s=0)
    monkeypatch.setattr(reembed, "Settings", lambda: settings)
    monkeypatch.setattr(reembed, "RESULTS_DIR", tmp_path)

    def embedder(s: Settings) -> GeminiEmbedder:  # no disk cache in tests
        return GeminiEmbedder(s, client=api, cache_path=None, sleep=lambda _s: None)

    lines: list[str] = []
    code = reembed.main(list(argv), out=lines.append, embedder_factory=embedder)
    return code, "\n".join(lines)


def _counts(factory: sessionmaker[Session]) -> tuple[int, int]:
    with factory() as db:
        chunks = db.scalar(select(func.count()).select_from(KnowledgeChunk)) or 0
        vectors = db.scalar(
            select(func.count())
            .select_from(ChunkEmbedding)
            .where(ChunkEmbedding.embedding_model == EMBED_MODEL)
        )
    return chunks, vectors or 0


def _snapshot(factory: sessionmaker[Session]) -> dict[str, Any]:
    with factory() as db:
        return {
            c.chunk_id: (c.text, c.page_start, c.section, c.content_hash)
            for c in db.scalars(select(KnowledgeChunk))
        }


def test_reembed_stores_and_verifies_one_vector_per_chunk(
    stored: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch, tmp_path: Path, migrated_db: URL
) -> None:
    chunks, vectors = _counts(stored)
    assert chunks > 0 and vectors == 0
    before = _snapshot(stored)

    api = MockGemini()
    code, text = _reembed(monkeypatch, tmp_path, migrated_db, api)
    assert code == 0, text
    assert _counts(stored) == (chunks, chunks)
    assert all(r["model"] == EMBED_MODEL and r["dims"] == 768 for r in api.embed_requests)
    assert sum(len(t) for t in api.calls()) == chunks
    assert all(t.startswith("title: ") for batch in api.calls() for t in batch)  # document prefix
    assert _snapshot(stored) == before  # chunk text, IDs, pages and hashes untouched
    report = next(tmp_path.glob("reembed_*.json")).read_text(encoding="utf-8")
    assert '"ok": true' in report and f'"embedded": {chunks}' in report


def test_reembed_from_legacy_reuses_stored_vectors_after_a_spot_check(
    store: sessionmaker[Session],  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    migrated_db: URL,
) -> None:
    _load_all(store, embedder_for())
    _move_vectors_to_legacy_columns(store)
    chunks, vectors = _counts(store)
    assert vectors == 0

    api = MockGemini()
    code, text = _reembed(monkeypatch, tmp_path, migrated_db, api, "--from-legacy", "--verify-sample", "2")
    assert code == 0, text
    assert _counts(store) == (chunks, chunks)
    assert [len(t) for t in api.calls()] == [2]  # only the spot check reached the API
    report = json.loads(next(tmp_path.glob("reembed_*.json")).read_text(encoding="utf-8"))
    assert report["reused_legacy"] == chunks and report["embedded"] == 0
    assert all(sim >= 0.9999 for sim in report["legacy_spot_check"].values())


def test_reembed_from_legacy_writes_nothing_when_the_spot_check_fails(
    store: sessionmaker[Session],  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    migrated_db: URL,
) -> None:
    _load_all(store, embedder_for())
    _move_vectors_to_legacy_columns(store, corrupt_first=True)
    chunks, _ = _counts(store)
    code, text = _reembed(
        monkeypatch, tmp_path, migrated_db, MockGemini(), "--from-legacy", "--verify-sample", str(chunks)
    )
    assert code == 1 and "SPOT CHECK FAILED" in text
    assert _counts(store) == (chunks, 0)


def test_reembed_writes_nothing_when_embedding_fails(
    stored: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch, tmp_path: Path, migrated_db: URL
) -> None:
    chunks, _ = _counts(stored)
    code, text = _reembed(monkeypatch, tmp_path, migrated_db, MockGemini(drop_one=True))
    assert code == 1 and "EMBEDDING FAILED (bad_response)" in text
    assert _counts(stored) == (chunks, 0)


def test_reembed_dry_run_sends_nothing(
    stored: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch, tmp_path: Path, migrated_db: URL
) -> None:
    api = MockGemini()
    code, text = _reembed(monkeypatch, tmp_path, migrated_db, api, "--dry-run")
    assert code == 0 and api.embed_requests == [] and '"stored_vectors": 0' in text and '"ok": false' in text
    assert list(tmp_path.iterdir()) == []

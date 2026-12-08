"""Loader idempotency and retrieval on the isolated test database, with the mocked Cohere embedder."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from sqlalchemy import delete, func, select, update
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings
from app.ingestion.acquire import Acquisition
from app.ingestion.chunker import Chunk, ChunkConfig, chunk_units
from app.ingestion.db_loader import load_chunks
from app.ingestion.embedder import CohereEmbedder
from app.ingestion.manifest import SourceSpec
from app.ingestion.units import Unit
from app.models import ChunkEmbedding, KnowledgeChunk, Source
from app.retrieval.retriever import EmbeddingConfigMismatch, search
from tests.fakes import TEST_KEY, MockCohere

SRC_NCERT, SRC_NASA = "TEST-NCERT-CH6", "TEST-NASA-ROCKETS"
TEXTS = {
    SRC_NCERT: [
        (
            "6.1",
            "Balanced and unbalanced forces",
            "Unbalanced forces change the speed or direction of motion.",
        ),
        (
            "6.4",
            "Newton's third law",
            "Action and reaction forces are equal and opposite and act on two bodies.",
        ),
        (
            "6.5",
            "Inertia and mass",
            "Inertia is the tendency of a body to resist a change in its state of rest.",
        ),
    ],
    SRC_NASA: [
        (
            "thrust",
            "Rocket thrust",
            "Rocket exhaust gas pushed backward produces thrust in vacuum and space.",
        ),
    ],
}


def _spec(source_id: str) -> SourceSpec:
    ncert = source_id == SRC_NCERT
    return SourceSpec(
        source_id=source_id,
        title="Test chapter" if ncert else "Test rocket page",
        publisher="NCERT" if ncert else "NASA",
        date_basis="not_stated",
        chapter="6" if ncert else None,
        url="https://example.org/x",
        format="pdf" if ncert else "html",
        book_pages="94-95" if ncert else None,
        category="ncert_textbook" if ncert else "supplementary_nasa",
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
        accessed_at="2026-12-07T00:00:00+00:00",
    )


def _chunks(source_id: str, texts: list[tuple[str, str, str]] | None = None) -> list[Chunk]:
    units = [
        Unit(
            kind="paragraph",
            text=(t * 8),
            section=s,
            section_title=title,
            page=94 if source_id == SRC_NCERT else None,
        )
        for s, title, t in (texts or TEXTS[source_id])
    ]
    return chunk_units(source_id, units, ChunkConfig(target_tokens=400, overlap_tokens=0))


def fake_embedder() -> CohereEmbedder:
    settings = Settings(app_env="test", cohere_api_key=TEST_KEY)
    return CohereEmbedder(settings, transport=MockCohere().transport, cache_path=None)


@pytest.fixture
def embedder() -> CohereEmbedder:
    return fake_embedder()


@pytest.fixture
def store(db_factory: sessionmaker[Session]) -> Iterator[sessionmaker[Session]]:
    def wipe() -> None:
        with db_factory() as db:
            db.execute(delete(KnowledgeChunk).where(KnowledgeChunk.source_id.in_([SRC_NCERT, SRC_NASA])))
            db.execute(delete(Source).where(Source.source_id.in_([SRC_NCERT, SRC_NASA])))
            db.commit()

    wipe()
    try:
        yield db_factory
    finally:
        wipe()


def _load_all(store: sessionmaker[Session], embedder: CohereEmbedder) -> None:
    for sid in (SRC_NCERT, SRC_NASA):
        with store() as db:
            load_chunks(db, _spec(sid), _acq(sid), _chunks(sid), embedder)


def test_loader_is_idempotent_and_removes_stale_chunks(
    store: sessionmaker[Session], embedder: CohereEmbedder
) -> None:
    spec, acq = _spec(SRC_NCERT), _acq(SRC_NCERT)
    chunks = _chunks(SRC_NCERT)
    assert len({c.section for c in chunks}) == 3
    with store() as db:
        r1 = load_chunks(db, spec, acq, chunks, embedder)
    assert (r1.inserted, r1.updated, r1.unchanged, r1.deleted) == (len(chunks), 0, 0, 0)
    calls_after_first = embedder.api_calls

    with store() as db:
        r2 = load_chunks(db, spec, acq, _chunks(SRC_NCERT), embedder)
    assert (r2.inserted, r2.updated, r2.unchanged, r2.deleted) == (0, 0, len(chunks), 0)
    assert embedder.api_calls == calls_after_first  # nothing re-embedded

    edited = [*TEXTS[SRC_NCERT][:2]]  # section 6.5 removed, 6.4 text changed
    edited[1] = (
        edited[1][0],
        edited[1][1],
        "Forces always come in pairs: an action force and an equal reaction force.",
    )
    with store() as db:
        r3 = load_chunks(db, spec, acq, _chunks(SRC_NCERT, edited), embedder)
    assert (r3.inserted, r3.updated, r3.unchanged, r3.deleted) == (0, 1, 1, 1)

    with store() as db:
        rows = db.scalars(select(KnowledgeChunk).where(KnowledgeChunk.source_id == SRC_NCERT)).all()
        source = db.get(Source, SRC_NCERT)
        assert sorted(r.section for r in rows) == ["6.1", "6.4"]
        # The legacy Gemini columns are never written; the vectors live in chunk_embeddings.
        assert all(r.embedding is None and r.embedding_model is None for r in rows)
        vectors = db.scalars(
            select(ChunkEmbedding).where(ChunkEmbedding.chunk_id.in_([r.chunk_id for r in rows]))
        ).all()
        assert sorted(v.chunk_id for v in vectors) == sorted(r.chunk_id for r in rows)
        assert all(v.embedding_model == "embed-v5.0-fast" and v.embedding_dim == 768 for v in vectors)
        assert {v.chunk_id: v.content_hash for v in vectors} == {r.chunk_id: r.content_hash for r in rows}
        # Stale chunks took their vectors with them (ON DELETE CASCADE).
        assert db.scalar(select(func.count()).select_from(ChunkEmbedding)) == db.scalar(
            select(func.count()).select_from(KnowledgeChunk)
        )
        assert source is not None and source.source_metadata["book_pages"] == "94-95"
        assert str(source.access_date) == "2026-12-07" and source.publication_date is None


def test_search_ranks_relevant_chunk_first_with_citation_fields(
    store: sessionmaker[Session], embedder: CohereEmbedder
) -> None:
    _load_all(store, embedder)
    q = embedder.embed_query("what is the tendency of a body to resist a change in its state of rest")
    with store() as db:
        result = search(db, q, embedding_model=embedder.model, embedding_dim=768, top_k=3)
    top = result.chunks[0]
    assert top.source_id == SRC_NCERT and top.section == "6.5"
    assert top.page_start == 94 and top.chapter == "6" and top.publisher == "NCERT"
    assert [c.score for c in result.chunks] == sorted((c.score for c in result.chunks), reverse=True)
    diag = result.as_diagnostics()
    assert diag["kept"] == len(result.chunks) and diag["chunks"][0]["chunk_id"] == top.chunk_id


def test_search_filters_and_threshold(store: sessionmaker[Session], embedder: CohereEmbedder) -> None:
    _load_all(store, embedder)
    q = embedder.embed_query("rocket exhaust thrust in vacuum")
    with store() as db:
        only_nasa = search(
            db, q, embedding_model=embedder.model, embedding_dim=768, categories=["supplementary_nasa"]
        )
        strict = search(db, q, embedding_model=embedder.model, embedding_dim=768, min_score=0.999)
    assert {c.source_id for c in only_nasa.chunks} == {SRC_NASA}
    assert strict.chunks == [] and strict.candidates > 0


def test_search_refuses_missing_wrong_or_incomplete_vectors(
    store: sessionmaker[Session], embedder: CohereEmbedder
) -> None:
    _load_all(store, embedder)
    q = embedder.embed_query("force")
    with store() as db:
        with pytest.raises(EmbeddingConfigMismatch, match="no stored vectors"):
            search(db, q, embedding_model="other-model", embedding_dim=768)
        with pytest.raises(EmbeddingConfigMismatch):
            search(db, q[:10], embedding_model=embedder.model, embedding_dim=768)
        nasa = db.scalars(select(KnowledgeChunk.chunk_id).where(KnowledgeChunk.source_id == SRC_NASA)).all()
        db.execute(delete(ChunkEmbedding).where(ChunkEmbedding.chunk_id.in_(nasa)))
        db.commit()
        with pytest.raises(EmbeddingConfigMismatch, match="incomplete"):
            search(db, q, embedding_model=embedder.model, embedding_dim=768)
        assert db.scalar(select(func.count()).select_from(KnowledgeChunk)) >= 4  # chunks untouched


def test_legacy_gemini_vectors_are_never_searched(
    store: sessionmaker[Session], embedder: CohereEmbedder
) -> None:
    """A chunk's old knowledge_chunks.embedding (another model's space) has no effect on ranking."""
    _load_all(store, embedder)
    q = embedder.embed_query("what is the tendency of a body to resist a change in its state of rest")
    with store() as db:
        before = search(db, q, embedding_model=embedder.model, embedding_dim=768, top_k=3)
        # Give a NASA chunk a "legacy" vector identical to the query: if it were read, it would rank first.
        db.execute(
            update(KnowledgeChunk)
            .where(KnowledgeChunk.source_id == SRC_NASA)
            .values(embedding=q, embedding_model="gemini-embedding-2", embedding_dim=768)
        )
        db.commit()
        after = search(db, q, embedding_model=embedder.model, embedding_dim=768, top_k=3)
    assert [(c.chunk_id, round(c.score, 6)) for c in after.chunks] == [
        (c.chunk_id, round(c.score, 6)) for c in before.chunks
    ]
    assert after.chunks[0].source_id == SRC_NCERT

"""Migration round trip on the isolated test database: upgrade head -> downgrade base -> upgrade head."""

from __future__ import annotations

import pytest
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine import URL

import app.models  # noqa: F401
from app.main import create_app
from app.models.base import Base
from tests.conftest import alembic_config, settings_for

LEVEL1_TABLES = {
    "sources",
    "knowledge_chunks",
    "chunk_embeddings",
    "students",
    "sessions",
    "messages",
    "assessment_interactions",
}
# Added by 0004_learning_intelligence (the design's "misconception_observations" became the
# append-only misconception_events: one row per status change, with its supporting evaluations).
LEVEL2_TABLES = {
    "concepts",
    "answer_evaluations",
    "misconception_events",
    "learning_state_snapshots",
    "recommendations",
}


def _state(url: URL) -> tuple[set[str], str | None]:
    engine = create_engine(url)
    try:
        with engine.connect() as conn:
            tables = set(inspect(conn).get_table_names()) - {"alembic_version"}
            ext = conn.execute(text("SELECT extversion FROM pg_extension WHERE extname='vector'")).scalar()
        return tables, ext
    finally:
        engine.dispose()


def test_migration_round_trip(migrated_db: URL) -> None:
    cfg = alembic_config(migrated_db)

    command.downgrade(cfg, "base")
    tables, ext = _state(migrated_db)
    assert tables == set()
    assert ext is None, "downgrade must drop the vector extension the migration owns"

    # Readiness reports the unmigrated database as not ready.
    with TestClient(create_app(settings_for(migrated_db))) as c:
        r = c.get("/health/ready")
    assert r.status_code == 503
    assert r.json()["error"] == "migrations_not_applied"

    command.upgrade(cfg, "head")
    tables, ext = _state(migrated_db)
    assert tables == LEVEL1_TABLES | LEVEL2_TABLES
    assert ext is not None

    # 0004 adds the Level 2 tables only; stepping back to 0003 drops exactly those.
    command.downgrade(cfg, "0003_chunk_embeddings")
    assert _state(migrated_db)[0] == LEVEL1_TABLES
    command.upgrade(cfg, "head")
    assert _state(migrated_db)[0] == LEVEL1_TABLES | LEVEL2_TABLES

    # 0002 adds provenance metadata to sources; stepping back to 0001 removes it again.
    def source_columns() -> set[str]:
        engine = create_engine(migrated_db)
        try:
            with engine.connect() as conn:
                return {c["name"] for c in inspect(conn).get_columns("sources")}
        finally:
            engine.dispose()

    assert "metadata" in source_columns()
    command.downgrade(cfg, "0001_initial")
    assert "metadata" not in source_columns()
    command.upgrade(cfg, "head")

    # 0003 adds chunk_embeddings and makes the legacy Gemini columns nullable; stepping back to
    # 0002 drops the table and restores NOT NULL.
    def legacy_nullable() -> dict[str, bool]:
        engine = create_engine(migrated_db)
        try:
            with engine.connect() as conn:
                cols = inspect(conn).get_columns("knowledge_chunks")
                return {c["name"]: c["nullable"] for c in cols if c["name"].startswith("embedding")}
        finally:
            engine.dispose()

    assert legacy_nullable() == {"embedding": True, "embedding_model": True, "embedding_dim": True}
    command.downgrade(cfg, "0002_source_metadata")
    assert "chunk_embeddings" not in _state(migrated_db)[0]
    assert legacy_nullable() == {"embedding": False, "embedding_model": False, "embedding_dim": False}
    command.upgrade(cfg, "head")
    assert "chunk_embeddings" in _state(migrated_db)[0]


@pytest.mark.parametrize(
    ("table", "index"),
    [
        ("chunk_embeddings", "ix_chunk_embeddings_embedding_hnsw"),  # searched (per-model vector table)
        ("knowledge_chunks", "ix_knowledge_chunks_embedding_hnsw"),  # legacy Gemini vectors, kept
    ],
)
def test_vector_extension_and_hnsw_index_exist(migrated_db: URL, table: str, index: str) -> None:
    engine = create_engine(migrated_db)
    try:
        with engine.connect() as conn:
            assert conn.execute(text("SELECT 1 FROM pg_extension WHERE extname='vector'")).scalar() == 1
            indexdef = conn.execute(
                text("SELECT indexdef FROM pg_indexes WHERE indexname=:i"), {"i": index}
            ).scalar()
            coltype = conn.execute(
                text(
                    "SELECT format_type(atttypid, atttypmod) FROM pg_attribute "
                    "WHERE attrelid=CAST(:t AS regclass) AND attname='embedding'"
                ),
                {"t": table},
            ).scalar()
    finally:
        engine.dispose()
    assert indexdef is not None
    assert "USING hnsw" in indexdef and "vector_cosine_ops" in indexdef
    assert coltype == "vector(768)"


def test_models_match_migration(migrated_db: URL) -> None:
    """Equivalent of `alembic check`: the ORM models and the migrated schema have no drift."""
    engine = create_engine(migrated_db)
    try:
        with engine.connect() as conn:
            ctx = MigrationContext.configure(conn, opts={"compare_type": True})
            diff = compare_metadata(ctx, Base.metadata)
    finally:
        engine.dispose()
    assert diff == []

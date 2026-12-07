"""Initial Level 1 schema: pgvector extension, knowledge base, students, sessions,
messages and imported assessment interactions (TECHNICAL_ARCHITECTURE.md section 7).

Level 2 tables are intentionally not created here.

Revision ID: 0001_initial
Revises:
Create Date: 2026-12-07
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import Vector
from sqlalchemy.dialects import postgresql

revision: str = "0001_initial"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

# Frozen copy of app.core.constants.SCHEMA_EMBEDDING_DIMENSIONS at the time of this migration.
EMBEDDING_DIMENSIONS = 768


def _in(column: str, values: tuple[str, ...]) -> str:
    return f"{column} IN (" + ", ".join(f"'{v}'" for v in values) + ")"


def upgrade() -> None:
    # The migration owns the extension: a fresh database needs no manual setup.
    # Requires a role allowed to create extensions (the local docker superuser is).
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    op.create_table(
        "sources",
        sa.Column("source_id", sa.String(64), nullable=False),
        sa.Column("title", sa.Text(), nullable=False),
        sa.Column("publisher", sa.String(255), nullable=False),
        sa.Column("edition", sa.String(128)),
        sa.Column("publication_date", sa.String(32)),
        sa.Column("chapter", sa.String(32)),
        sa.Column("url", sa.Text(), nullable=False),
        sa.Column("access_date", sa.Date(), nullable=False),
        sa.Column("category", sa.String(32), nullable=False),
        sa.Column("license_note", sa.Text()),
        sa.Column("sha256", sa.String(64)),
        sa.Column("curriculum_topic", sa.String(128)),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.PrimaryKeyConstraint("source_id", name="pk_sources"),
        sa.CheckConstraint(
            _in(
                "category",
                (
                    "ncert_textbook",
                    "curriculum",
                    "supplementary_nasa",
                    "supplementary_isro",
                    "supplementary_other",
                ),
            ),
            name="ck_sources_category_allowed",
        ),
    )

    op.create_table(
        "knowledge_chunks",
        sa.Column("chunk_id", sa.String(128), nullable=False),
        sa.Column("source_id", sa.String(64), nullable=False),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("chapter", sa.String(32)),
        sa.Column("section", sa.String(32)),
        sa.Column("section_title", sa.Text()),
        sa.Column("page_start", sa.Integer()),
        sa.Column("page_end", sa.Integer()),
        sa.Column("token_count", sa.Integer()),
        sa.Column("embedding", Vector(EMBEDDING_DIMENSIONS), nullable=False),
        sa.Column("embedding_model", sa.String(128), nullable=False),
        sa.Column("embedding_dim", sa.Integer(), nullable=False),
        sa.Column("metadata", postgresql.JSONB(), server_default="{}", nullable=False),
        sa.Column("content_hash", sa.String(64), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.PrimaryKeyConstraint("chunk_id", name="pk_knowledge_chunks"),
        sa.ForeignKeyConstraint(
            ["source_id"],
            ["sources.source_id"],
            name="fk_knowledge_chunks_source_id_sources",
            ondelete="CASCADE",
        ),
        sa.CheckConstraint(
            "page_start IS NULL OR page_end IS NULL OR page_end >= page_start",
            name="ck_knowledge_chunks_page_range",
        ),
    )
    op.create_index("ix_knowledge_chunks_source_id", "knowledge_chunks", ["source_id"])
    op.create_index(
        "ix_knowledge_chunks_embedding_hnsw",
        "knowledge_chunks",
        ["embedding"],
        postgresql_using="hnsw",
        postgresql_ops={"embedding": "vector_cosine_ops"},
    )

    op.create_table(
        "students",
        sa.Column("student_id", sa.String(32), nullable=False),
        sa.Column("grade", sa.Integer(), nullable=False),
        sa.Column("display_name", sa.String(128)),
        sa.Column("is_synthetic", sa.Boolean(), server_default=sa.text("true"), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.PrimaryKeyConstraint("student_id", name="pk_students"),
    )

    op.create_table(
        "sessions",
        sa.Column("session_id", sa.String(64), nullable=False),
        sa.Column("student_id", sa.String(32), nullable=False),
        sa.Column("origin", sa.String(16), nullable=False),
        sa.Column("topic", sa.String(128)),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column(
            "last_activity_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.Column("status", sa.String(16), server_default="active", nullable=False),
        sa.Column("parent_session_id", sa.String(64)),
        sa.PrimaryKeyConstraint("session_id", name="pk_sessions"),
        sa.ForeignKeyConstraint(
            ["student_id"],
            ["students.student_id"],
            name="fk_sessions_student_id_students",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["parent_session_id"],
            ["sessions.session_id"],
            name="fk_sessions_parent_session_id_sessions",
            ondelete="SET NULL",
        ),
        sa.CheckConstraint(_in("origin", ("imported", "live")), name="ck_sessions_origin_allowed"),
        sa.CheckConstraint(
            _in("status", ("active", "closed", "read_only")), name="ck_sessions_status_allowed"
        ),
    )
    op.create_index("ix_sessions_student_id_last_activity_at", "sessions", ["student_id", "last_activity_at"])

    op.create_table(
        "messages",
        sa.Column("message_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("session_id", sa.String(64), nullable=False),
        sa.Column("role", sa.String(16), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("mode", sa.String(16), nullable=False),
        sa.Column("status", sa.String(32), nullable=False),
        sa.Column("client_message_id", sa.String(64)),
        sa.Column("citations", postgresql.JSONB()),
        sa.Column("diagnostics", postgresql.JSONB()),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.PrimaryKeyConstraint("message_id", name="pk_messages"),
        sa.ForeignKeyConstraint(
            ["session_id"],
            ["sessions.session_id"],
            name="fk_messages_session_id_sessions",
            ondelete="CASCADE",
        ),
        sa.UniqueConstraint(
            "session_id", "client_message_id", name="uq_messages_session_id_client_message_id"
        ),
        sa.CheckConstraint(_in("role", ("student", "tutor")), name="ck_messages_role_allowed"),
        sa.CheckConstraint(_in("mode", ("learn", "challenge", "research")), name="ck_messages_mode_allowed"),
        sa.CheckConstraint(
            _in(
                "status",
                (
                    "pending",
                    "complete",
                    "answered",
                    "clarification_needed",
                    "insufficient_evidence",
                    "out_of_scope",
                    "provider_error",
                    "invalid_output",
                ),
            ),
            name="ck_messages_status_allowed",
        ),
    )
    op.create_index("ix_messages_session_id_created_at", "messages", ["session_id", "created_at"])

    op.create_table(
        "assessment_interactions",
        sa.Column("session_id", sa.String(64), nullable=False),
        sa.Column("turn_id", sa.Integer(), nullable=False),
        sa.Column("student_id", sa.String(32), nullable=False),
        sa.Column("grade", sa.Integer(), nullable=False),
        sa.Column("timestamp", sa.DateTime(timezone=True), nullable=False),
        sa.Column("topic", sa.String(128), nullable=False),
        sa.Column("question", sa.Text(), nullable=False),
        sa.Column("student_response", sa.Text(), nullable=False),
        sa.Column("tutor_response", sa.Text(), nullable=False),
        sa.Column("self_reported_confidence", sa.String(16), nullable=False),
        sa.Column("dataset_version", sa.String(32), nullable=False),
        sa.Column("source_file_sha256", sa.String(64), nullable=False),
        sa.Column("imported_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.PrimaryKeyConstraint("session_id", "turn_id", name="pk_assessment_interactions"),
        sa.ForeignKeyConstraint(
            ["session_id"],
            ["sessions.session_id"],
            name="fk_assessment_interactions_session_id_sessions",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["student_id"],
            ["students.student_id"],
            name="fk_assessment_interactions_student_id_students",
            ondelete="CASCADE",
        ),
        sa.CheckConstraint(
            _in("self_reported_confidence", ("low", "medium", "high")),
            name="ck_assessment_interactions_confidence_allowed",
        ),
        sa.CheckConstraint("turn_id >= 1", name="ck_assessment_interactions_turn_id_positive"),
    )
    op.create_index(
        "ix_assessment_interactions_student_id_timestamp",
        "assessment_interactions",
        ["student_id", "timestamp"],
    )


def downgrade() -> None:
    op.drop_index("ix_assessment_interactions_student_id_timestamp", table_name="assessment_interactions")
    op.drop_table("assessment_interactions")
    op.drop_index("ix_messages_session_id_created_at", table_name="messages")
    op.drop_table("messages")
    op.drop_index("ix_sessions_student_id_last_activity_at", table_name="sessions")
    op.drop_table("sessions")
    op.drop_table("students")
    op.drop_index("ix_knowledge_chunks_embedding_hnsw", table_name="knowledge_chunks")
    op.drop_index("ix_knowledge_chunks_source_id", table_name="knowledge_chunks")
    op.drop_table("knowledge_chunks")
    op.drop_table("sources")
    op.execute("DROP EXTENSION IF EXISTS vector")

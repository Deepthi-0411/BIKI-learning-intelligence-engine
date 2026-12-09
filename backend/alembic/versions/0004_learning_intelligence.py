"""Add the Level 2 (adaptive learning intelligence) tables.

New tables only; no existing table or row is changed:

* ``concepts``: the concept taxonomy, synced from ``app/learning/concepts.yaml``.
* ``answer_evaluations``: one row per evaluated student answer (an imported dataset interaction or a
  live student message) and evaluator version. Append-only.
* ``misconception_events``, ``learning_state_snapshots``, ``recommendations``: the append-only
  history derived from the evaluations. A changed diagnosis is a new row naming the previous
  status, so earlier diagnoses stay auditable.

Downgrade drops these five tables (and with them every evaluation); Level 1 data is untouched.

Revision ID: 0004_learning_intelligence
Revises: 0003_chunk_embeddings
Create Date: 2026-12-09
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0004_learning_intelligence"
down_revision: str | None = "0003_chunk_embeddings"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "concepts",
        sa.Column("concept_id", sa.String(length=64), nullable=False),
        sa.Column("topic", sa.String(length=128), nullable=False),
        sa.Column("name", sa.String(length=256), nullable=False),
        sa.Column("ncert_sections", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("key_ideas", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("taxonomy_version", sa.Integer(), nullable=False),
        sa.PrimaryKeyConstraint("concept_id", name=op.f("pk_concepts")),
    )
    op.create_table(
        "answer_evaluations",
        sa.Column("evaluation_id", sa.UUID(), nullable=False),
        sa.Column("student_id", sa.String(length=32), nullable=False),
        sa.Column("session_id", sa.String(length=64), nullable=False),
        sa.Column("source", sa.String(length=16), nullable=False),
        sa.Column("turn_id", sa.Integer(), nullable=True),
        sa.Column("message_id", sa.UUID(), nullable=True),
        sa.Column("occurred_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("concept_id", sa.String(length=64), nullable=False),
        sa.Column("concept_source", sa.String(length=16), nullable=False),
        sa.Column("question", sa.Text(), nullable=False),
        sa.Column("student_answer", sa.Text(), nullable=False),
        sa.Column("self_reported_confidence", sa.String(length=16), nullable=True),
        sa.Column("verdict", sa.String(length=32), nullable=False),
        sa.Column("reasoning", sa.String(length=16), nullable=False),
        sa.Column("error_type", sa.String(length=32), nullable=False),
        sa.Column("misconception_code", sa.String(length=64), nullable=True),
        sa.Column("uncertainty", sa.String(length=16), nullable=False),
        sa.Column("result", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("evidence", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("numeric_check", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("evaluator_version", sa.String(length=64), nullable=False),
        sa.Column("diagnostics", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.CheckConstraint(
            "(source = 'imported' AND turn_id IS NOT NULL AND message_id IS NULL) OR (source = 'live' AND message_id IS NOT NULL AND turn_id IS NULL)",  # noqa: E501
            name=op.f("ck_answer_evaluations_source_reference"),
        ),
        sa.CheckConstraint(
            "error_type IN ('none', 'misconception', 'careless_wording', 'numerical_error', 'incomplete', 'missing_evidence')",  # noqa: E501
            name=op.f("ck_answer_evaluations_error_type_allowed"),
        ),
        sa.CheckConstraint(
            "source IN ('imported', 'live')", name=op.f("ck_answer_evaluations_source_allowed")
        ),
        sa.CheckConstraint(
            "verdict IN ('correct', 'partially_correct', 'incorrect', 'correct_flawed_reasoning', 'insufficient_evidence')",  # noqa: E501
            name=op.f("ck_answer_evaluations_verdict_allowed"),
        ),
        sa.ForeignKeyConstraint(
            ["concept_id"], ["concepts.concept_id"], name=op.f("fk_answer_evaluations_concept_id_concepts")
        ),
        sa.ForeignKeyConstraint(
            ["message_id"],
            ["messages.message_id"],
            name=op.f("fk_answer_evaluations_message_id_messages"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["session_id", "turn_id"],
            ["assessment_interactions.session_id", "assessment_interactions.turn_id"],
            name="fk_answer_evaluations_interaction",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["session_id"],
            ["sessions.session_id"],
            name=op.f("fk_answer_evaluations_session_id_sessions"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["student_id"],
            ["students.student_id"],
            name=op.f("fk_answer_evaluations_student_id_students"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("evaluation_id", name=op.f("pk_answer_evaluations")),
    )
    op.create_index(
        "ix_answer_evaluations_student_occurred",
        "answer_evaluations",
        ["student_id", "occurred_at"],
        unique=False,
    )
    op.create_index(
        "uq_answer_evaluations_imported",
        "answer_evaluations",
        ["session_id", "turn_id", "evaluator_version"],
        unique=True,
        postgresql_where="source = 'imported'",
    )
    op.create_index(
        "uq_answer_evaluations_live",
        "answer_evaluations",
        ["message_id", "evaluator_version"],
        unique=True,
        postgresql_where="source = 'live'",
    )
    op.create_table(
        "learning_state_snapshots",
        sa.Column("snapshot_id", sa.UUID(), nullable=False),
        sa.Column("student_id", sa.String(length=32), nullable=False),
        sa.Column("concept_id", sa.String(length=64), nullable=False),
        sa.Column("state", sa.String(length=16), nullable=False),
        sa.Column("previous_state", sa.String(length=16), nullable=True),
        sa.Column("rule", sa.Text(), nullable=False),
        sa.Column("evidence_evaluation_ids", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("counts", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("evaluation_id", sa.UUID(), nullable=False),
        sa.Column("occurred_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.CheckConstraint(
            "state IN ('no_evidence', 'emerging', 'developing', 'secure')",
            name=op.f("ck_learning_state_snapshots_state_allowed"),
        ),
        sa.ForeignKeyConstraint(
            ["concept_id"],
            ["concepts.concept_id"],
            name=op.f("fk_learning_state_snapshots_concept_id_concepts"),
        ),
        sa.ForeignKeyConstraint(
            ["evaluation_id"],
            ["answer_evaluations.evaluation_id"],
            name=op.f("fk_learning_state_snapshots_evaluation_id_answer_evaluations"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["student_id"],
            ["students.student_id"],
            name=op.f("fk_learning_state_snapshots_student_id_students"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("snapshot_id", name=op.f("pk_learning_state_snapshots")),
        sa.UniqueConstraint(
            "evaluation_id", "concept_id", name="uq_learning_state_snapshots_evaluation_concept"
        ),
    )
    op.create_index(
        "ix_learning_state_snapshots_student_concept",
        "learning_state_snapshots",
        ["student_id", "concept_id", "occurred_at"],
        unique=False,
    )
    op.create_table(
        "misconception_events",
        sa.Column("event_id", sa.UUID(), nullable=False),
        sa.Column("student_id", sa.String(length=32), nullable=False),
        sa.Column("misconception_code", sa.String(length=64), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("previous_status", sa.String(length=32), nullable=True),
        sa.Column("rule", sa.Text(), nullable=False),
        sa.Column("evaluation_id", sa.UUID(), nullable=False),
        sa.Column("supporting_evaluation_ids", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("counter_evaluation_ids", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("occurred_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.CheckConstraint(
            "status IN ('suspected', 'confirmed', 'needs_more_evidence', 'resolved')",
            name=op.f("ck_misconception_events_status_allowed"),
        ),
        sa.ForeignKeyConstraint(
            ["evaluation_id"],
            ["answer_evaluations.evaluation_id"],
            name=op.f("fk_misconception_events_evaluation_id_answer_evaluations"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["student_id"],
            ["students.student_id"],
            name=op.f("fk_misconception_events_student_id_students"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("event_id", name=op.f("pk_misconception_events")),
        sa.UniqueConstraint(
            "evaluation_id", "misconception_code", name="uq_misconception_events_evaluation_code"
        ),
    )
    op.create_index(
        "ix_misconception_events_student_occurred",
        "misconception_events",
        ["student_id", "occurred_at"],
        unique=False,
    )
    op.create_table(
        "recommendations",
        sa.Column("recommendation_id", sa.UUID(), nullable=False),
        sa.Column("student_id", sa.String(length=32), nullable=False),
        sa.Column("topic", sa.String(length=128), nullable=False),
        sa.Column("concept_id", sa.String(length=64), nullable=False),
        sa.Column("activity", sa.String(length=32), nullable=False),
        sa.Column("rule", sa.String(length=64), nullable=False),
        sa.Column("rationale", sa.Text(), nullable=False),
        sa.Column("task_prompt", sa.Text(), nullable=False),
        sa.Column("evidence_evaluation_ids", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("textbook_refs", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("evaluation_id", sa.UUID(), nullable=False),
        sa.Column("occurred_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.CheckConstraint(
            "activity IN ('revisit_concept', 'clarifying_question', 'simpler_question', 'conceptual_question', 'numerical_problem', 'challenge_question')",  # noqa: E501
            name=op.f("ck_recommendations_activity_allowed"),
        ),
        sa.ForeignKeyConstraint(
            ["concept_id"], ["concepts.concept_id"], name=op.f("fk_recommendations_concept_id_concepts")
        ),
        sa.ForeignKeyConstraint(
            ["evaluation_id"],
            ["answer_evaluations.evaluation_id"],
            name=op.f("fk_recommendations_evaluation_id_answer_evaluations"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["student_id"],
            ["students.student_id"],
            name=op.f("fk_recommendations_student_id_students"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("recommendation_id", name=op.f("pk_recommendations")),
        sa.UniqueConstraint("evaluation_id", "topic", name="uq_recommendations_evaluation_topic"),
    )
    op.create_index(
        "ix_recommendations_student_topic",
        "recommendations",
        ["student_id", "topic", "occurred_at"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index("ix_recommendations_student_topic", table_name="recommendations")
    op.drop_table("recommendations")
    op.drop_index("ix_misconception_events_student_occurred", table_name="misconception_events")
    op.drop_table("misconception_events")
    op.drop_index("ix_learning_state_snapshots_student_concept", table_name="learning_state_snapshots")
    op.drop_table("learning_state_snapshots")
    op.drop_index(
        "uq_answer_evaluations_live", table_name="answer_evaluations", postgresql_where="source = 'live'"
    )
    op.drop_index(
        "uq_answer_evaluations_imported",
        table_name="answer_evaluations",
        postgresql_where="source = 'imported'",
    )
    op.drop_index("ix_answer_evaluations_student_occurred", table_name="answer_evaluations")
    op.drop_table("answer_evaluations")
    op.drop_table("concepts")

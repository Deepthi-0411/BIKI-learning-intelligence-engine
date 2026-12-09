"""Level 2 tables: concepts, answer evaluations and the append-only learning history.

Every table except ``concepts`` is append-only. A new evaluation never edits an older one; a
changed diagnosis or learning state is a new row that names the previous status and the
evaluations it was derived from. That is how a later answer revises an earlier diagnosis without
destroying the evidence history (architecture §7, Level 2 tables).

Evaluations point at their source: an imported dataset interaction ``(session_id, turn_id)`` or a
live student message (``message_id``). All rows carry ``student_id`` and every query filters on it.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column

from app.models.base import Base

VERDICTS = ("correct", "partially_correct", "incorrect", "correct_flawed_reasoning", "insufficient_evidence")
ERROR_TYPES = (
    "none",
    "misconception",
    "careless_wording",
    "numerical_error",
    "incomplete",
    "missing_evidence",
)
MISCONCEPTION_STATUSES = ("suspected", "confirmed", "needs_more_evidence", "resolved")
LEARNING_STATES = ("no_evidence", "emerging", "developing", "secure")
ACTIVITIES = (
    "revisit_concept",
    "clarifying_question",
    "simpler_question",
    "conceptual_question",
    "numerical_problem",
    "challenge_question",
)


def _in(column: str, values: tuple[str, ...]) -> str:
    return f"{column} IN (" + ", ".join(f"'{v}'" for v in values) + ")"


class Concept(Base):
    """Synced from ``app/learning/concepts.yaml`` (curriculum structure, not student data)."""

    __tablename__ = "concepts"

    concept_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    topic: Mapped[str] = mapped_column(String(128), nullable=False)
    name: Mapped[str] = mapped_column(String(256), nullable=False)
    ncert_sections: Mapped[list[str]] = mapped_column(JSONB, nullable=False)
    key_ideas: Mapped[list[str]] = mapped_column(JSONB, nullable=False)
    taxonomy_version: Mapped[int] = mapped_column(Integer, nullable=False)


class AnswerEvaluation(Base):
    __tablename__ = "answer_evaluations"
    __table_args__ = (
        CheckConstraint(_in("source", ("imported", "live")), name="source_allowed"),
        CheckConstraint(_in("verdict", VERDICTS), name="verdict_allowed"),
        CheckConstraint(_in("error_type", ERROR_TYPES), name="error_type_allowed"),
        CheckConstraint(
            "(source = 'imported' AND turn_id IS NOT NULL AND message_id IS NULL)"
            " OR (source = 'live' AND message_id IS NOT NULL AND turn_id IS NULL)",
            name="source_reference",
        ),
        ForeignKeyConstraint(
            ["session_id", "turn_id"],
            ["assessment_interactions.session_id", "assessment_interactions.turn_id"],
            name="fk_answer_evaluations_interaction",
            ondelete="CASCADE",
        ),
        # One evaluation per answer and evaluator version: re-running the history is idempotent.
        Index(
            "uq_answer_evaluations_imported",
            "session_id",
            "turn_id",
            "evaluator_version",
            unique=True,
            postgresql_where="source = 'imported'",
        ),
        Index(
            "uq_answer_evaluations_live",
            "message_id",
            "evaluator_version",
            unique=True,
            postgresql_where="source = 'live'",
        ),
        Index("ix_answer_evaluations_student_occurred", "student_id", "occurred_at"),
    )

    evaluation_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    student_id: Mapped[str] = mapped_column(
        ForeignKey("students.student_id", ondelete="CASCADE"), nullable=False
    )
    session_id: Mapped[str] = mapped_column(
        ForeignKey("sessions.session_id", ondelete="CASCADE"), nullable=False
    )
    source: Mapped[str] = mapped_column(String(16), nullable=False)
    turn_id: Mapped[int | None] = mapped_column(Integer)
    message_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("messages.message_id", ondelete="CASCADE")
    )
    occurred_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )  # when the student answered
    concept_id: Mapped[str] = mapped_column(ForeignKey("concepts.concept_id"), nullable=False)
    concept_source: Mapped[str] = mapped_column(String(16), nullable=False)  # taxonomy_item | model
    question: Mapped[str] = mapped_column(Text, nullable=False)
    student_answer: Mapped[str] = mapped_column(Text, nullable=False)  # verbatim copy for audit
    self_reported_confidence: Mapped[str | None] = mapped_column(String(16))  # context only
    verdict: Mapped[str] = mapped_column(String(32), nullable=False)
    reasoning: Mapped[str] = mapped_column(String(16), nullable=False)  # sound | flawed | absent
    error_type: Mapped[str] = mapped_column(String(32), nullable=False)
    misconception_code: Mapped[str | None] = mapped_column(String(64))
    uncertainty: Mapped[str] = mapped_column(String(16), nullable=False)  # low | medium | high
    result: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)  # points, missing ideas, follow-up
    evidence: Mapped[list[dict[str, Any]]] = mapped_column(JSONB, nullable=False)  # cited chunks (validated)
    numeric_check: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    evaluator_version: Mapped[str] = mapped_column(String(64), nullable=False)
    diagnostics: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False
    )  # model, latency, tokens, warnings
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )


class MisconceptionEvent(Base):
    """A change of a misconception's status for one student. Append-only."""

    __tablename__ = "misconception_events"
    __table_args__ = (
        CheckConstraint(_in("status", MISCONCEPTION_STATUSES), name="status_allowed"),
        UniqueConstraint(
            "evaluation_id", "misconception_code", name="uq_misconception_events_evaluation_code"
        ),
        Index("ix_misconception_events_student_occurred", "student_id", "occurred_at"),
    )

    event_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    student_id: Mapped[str] = mapped_column(
        ForeignKey("students.student_id", ondelete="CASCADE"), nullable=False
    )
    misconception_code: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    previous_status: Mapped[str | None] = mapped_column(String(32))
    rule: Mapped[str] = mapped_column(Text, nullable=False)  # which update rule fired, in words
    evaluation_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("answer_evaluations.evaluation_id", ondelete="CASCADE"), nullable=False
    )  # the evaluation that triggered the change
    supporting_evaluation_ids: Mapped[list[str]] = mapped_column(JSONB, nullable=False)
    counter_evaluation_ids: Mapped[list[str]] = mapped_column(JSONB, nullable=False)
    occurred_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )


class LearningStateSnapshot(Base):
    """A student's state on one concept after an evaluation. Append-only; the latest row is current."""

    __tablename__ = "learning_state_snapshots"
    __table_args__ = (
        CheckConstraint(_in("state", LEARNING_STATES), name="state_allowed"),
        UniqueConstraint(
            "evaluation_id", "concept_id", name="uq_learning_state_snapshots_evaluation_concept"
        ),
        Index("ix_learning_state_snapshots_student_concept", "student_id", "concept_id", "occurred_at"),
    )

    snapshot_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    student_id: Mapped[str] = mapped_column(
        ForeignKey("students.student_id", ondelete="CASCADE"), nullable=False
    )
    concept_id: Mapped[str] = mapped_column(ForeignKey("concepts.concept_id"), nullable=False)
    state: Mapped[str] = mapped_column(String(16), nullable=False)
    previous_state: Mapped[str | None] = mapped_column(String(16))
    rule: Mapped[str] = mapped_column(Text, nullable=False)
    evidence_evaluation_ids: Mapped[list[str]] = mapped_column(JSONB, nullable=False)
    counts: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    evaluation_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("answer_evaluations.evaluation_id", ondelete="CASCADE"), nullable=False
    )
    occurred_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )


class Recommendation(Base):
    """The next activity for one student and topic after an evaluation. Append-only."""

    __tablename__ = "recommendations"
    __table_args__ = (
        CheckConstraint(_in("activity", ACTIVITIES), name="activity_allowed"),
        UniqueConstraint("evaluation_id", "topic", name="uq_recommendations_evaluation_topic"),
        Index("ix_recommendations_student_topic", "student_id", "topic", "occurred_at"),
    )

    recommendation_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    student_id: Mapped[str] = mapped_column(
        ForeignKey("students.student_id", ondelete="CASCADE"), nullable=False
    )
    topic: Mapped[str] = mapped_column(String(128), nullable=False)
    concept_id: Mapped[str] = mapped_column(ForeignKey("concepts.concept_id"), nullable=False)
    activity: Mapped[str] = mapped_column(String(32), nullable=False)
    rule: Mapped[str] = mapped_column(String(64), nullable=False)
    rationale: Mapped[str] = mapped_column(Text, nullable=False)
    task_prompt: Mapped[str] = mapped_column(Text, nullable=False)  # what "Start this activity" sends
    evidence_evaluation_ids: Mapped[list[str]] = mapped_column(JSONB, nullable=False)
    textbook_refs: Mapped[list[dict[str, Any]]] = mapped_column(JSONB, nullable=False)
    evaluation_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("answer_evaluations.evaluation_id", ondelete="CASCADE"), nullable=False
    )
    occurred_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

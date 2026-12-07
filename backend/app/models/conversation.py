"""Students, sessions and live conversation messages (architecture §7)."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.models.base import Base, CreatedAtMixin

SESSION_ORIGINS = ("imported", "live")
SESSION_STATUSES = ("active", "closed", "read_only")
MESSAGE_ROLES = ("student", "tutor")
LEARNING_MODES = ("learn", "challenge", "research")
MESSAGE_STATUSES = (
    # student messages
    "pending",
    "complete",
    # tutor messages (TutorResponse.status)
    "answered",
    "clarification_needed",
    "insufficient_evidence",
    "out_of_scope",
    "provider_error",
    "invalid_output",
)


def _in(column: str, values: tuple[str, ...]) -> str:
    return f"{column} IN (" + ", ".join(f"'{v}'" for v in values) + ")"


class Student(CreatedAtMixin, Base):
    __tablename__ = "students"

    student_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    grade: Mapped[int] = mapped_column(Integer, nullable=False)
    display_name: Mapped[str | None] = mapped_column(String(128))
    is_synthetic: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default=text("true"))

    sessions: Mapped[list[LearningSession]] = relationship(back_populates="student")


class LearningSession(Base):
    """A tutoring session.

    ``origin='imported'`` sessions come from the assessment dataset and are read-only.
    """

    __tablename__ = "sessions"
    __table_args__ = (
        CheckConstraint(_in("origin", SESSION_ORIGINS), name="origin_allowed"),
        CheckConstraint(_in("status", SESSION_STATUSES), name="status_allowed"),
        Index("ix_sessions_student_id_last_activity_at", "student_id", "last_activity_at"),
    )

    session_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    student_id: Mapped[str] = mapped_column(
        ForeignKey("students.student_id", ondelete="CASCADE"), nullable=False
    )
    origin: Mapped[str] = mapped_column(String(16), nullable=False)
    topic: Mapped[str | None] = mapped_column(String(128))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    last_activity_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    status: Mapped[str] = mapped_column(String(16), nullable=False, server_default="active")
    parent_session_id: Mapped[str | None] = mapped_column(
        ForeignKey("sessions.session_id", ondelete="SET NULL")
    )

    student: Mapped[Student] = relationship(back_populates="sessions")
    messages: Mapped[list[Message]] = relationship(back_populates="session")


class Message(CreatedAtMixin, Base):
    __tablename__ = "messages"
    __table_args__ = (
        CheckConstraint(_in("role", MESSAGE_ROLES), name="role_allowed"),
        CheckConstraint(_in("mode", LEARNING_MODES), name="mode_allowed"),
        CheckConstraint(_in("status", MESSAGE_STATUSES), name="status_allowed"),
        # Idempotent retries: a client_message_id can be used once per session (NULLs are distinct).
        UniqueConstraint("session_id", "client_message_id"),
        Index("ix_messages_session_id_created_at", "session_id", "created_at"),
    )

    message_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    session_id: Mapped[str] = mapped_column(
        ForeignKey("sessions.session_id", ondelete="CASCADE"), nullable=False
    )
    role: Mapped[str] = mapped_column(String(16), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    mode: Mapped[str] = mapped_column(String(16), nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    client_message_id: Mapped[str | None] = mapped_column(String(64))
    citations: Mapped[list[dict[str, Any]] | None] = mapped_column(JSONB)
    diagnostics: Mapped[dict[str, Any] | None] = mapped_column(JSONB)

    session: Mapped[LearningSession] = relationship(back_populates="messages")

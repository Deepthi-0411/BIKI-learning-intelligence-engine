"""Imported records from data/reference/02_Student_Interactions.json (architecture §7).

Kept separate from live ``messages`` and never embedded into the knowledge base.
Field names mirror the dataset; ``question`` is the *tutor's* prompt.
"""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import CheckConstraint, DateTime, ForeignKey, Index, Integer, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column

from app.models.base import Base

CONFIDENCE_VALUES = ("low", "medium", "high")


class AssessmentInteraction(Base):
    __tablename__ = "assessment_interactions"
    __table_args__ = (
        CheckConstraint(
            "self_reported_confidence IN (" + ", ".join(f"'{v}'" for v in CONFIDENCE_VALUES) + ")",
            name="confidence_allowed",
        ),
        CheckConstraint("turn_id >= 1", name="turn_id_positive"),
        Index("ix_assessment_interactions_student_id_timestamp", "student_id", "timestamp"),
    )

    session_id: Mapped[str] = mapped_column(
        ForeignKey("sessions.session_id", ondelete="CASCADE"), primary_key=True
    )
    turn_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    student_id: Mapped[str] = mapped_column(
        ForeignKey("students.student_id", ondelete="CASCADE"), nullable=False
    )
    grade: Mapped[int] = mapped_column(Integer, nullable=False)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    topic: Mapped[str] = mapped_column(String(128), nullable=False)
    question: Mapped[str] = mapped_column(Text, nullable=False)
    student_response: Mapped[str] = mapped_column(Text, nullable=False)
    tutor_response: Mapped[str] = mapped_column(Text, nullable=False)
    self_reported_confidence: Mapped[str] = mapped_column(String(16), nullable=False)
    dataset_version: Mapped[str] = mapped_column(String(32), nullable=False)
    source_file_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    imported_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

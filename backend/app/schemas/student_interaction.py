"""Pydantic models for data/reference/02_Student_Interactions.json (the supplied assessment dataset).

Field meanings, as stated in the dataset's own description:

* ``question`` is the *tutor's* prompt, not something the student asked.
* ``student_response`` is the student's raw answer.
* ``tutor_response`` is the historical tutor follow-up. It is dialogue, not a gold answer.
* ``self_reported_confidence`` is what the student said about themselves. It is not a correctness label.

The dataset carries no correctness, misconception, mastery or recommendation labels, and these
models deliberately have no fields for them.

Record-level rules live here. Rules that need the whole file (counts, duplicates, ordering)
live in ``app.ingestion.student_dataset_loader``.
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

STUDENT_ID_PATTERN = r"^STU_\d{3}$"
# Imported sessions are named <student_id>_S<nn>, e.g. STU_003_S02.
IMPORTED_SESSION_ID_PATTERN = r"^(STU_\d{3})_S(\d{2})$"

SelfReportedConfidence = Literal["low", "medium", "high"]


class StudentInteraction(BaseModel):
    """One dataset record: tutor prompt -> student response -> historical tutor follow-up."""

    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=False)

    student_id: str = Field(pattern=STUDENT_ID_PATTERN)
    session_id: str = Field(pattern=IMPORTED_SESSION_ID_PATTERN)
    turn_id: int = Field(ge=1, strict=True)
    grade: int = Field(ge=1, le=12, strict=True)
    timestamp: datetime
    topic: str = Field(min_length=1, max_length=128)
    question: str = Field(min_length=1, description="The tutor's prompt (not a student question).")
    student_response: str = Field(min_length=1, description="The student's raw answer.")
    tutor_response: str = Field(
        min_length=1, description="Historical tutor follow-up. Not a verified or gold-standard answer."
    )
    self_reported_confidence: SelfReportedConfidence = Field(
        description="Self-reported by the student. Never a correctness signal."
    )

    @field_validator("timestamp")
    @classmethod
    def _timestamp_has_offset(cls, v: datetime) -> datetime:
        # A naive timestamp cannot be ordered against the others reliably.
        if v.tzinfo is None or v.utcoffset() is None:
            raise ValueError("timestamp must include a UTC offset (e.g. +05:30)")
        return v

    @field_validator("topic", "question", "student_response", "tutor_response")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("must not be blank")
        return v  # stored verbatim, no stripping

    @model_validator(mode="after")
    def _session_belongs_to_student(self) -> StudentInteraction:
        match = re.match(IMPORTED_SESSION_ID_PATTERN, self.session_id)
        assert match is not None  # guaranteed by the field pattern
        if match.group(1) != self.student_id:
            raise ValueError(
                f"session_id {self.session_id!r} does not belong to student_id {self.student_id!r}"
            )
        return self


class StudentInteractionDataset(BaseModel):
    """The whole file: header metadata plus the interaction records."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    dataset_name: str = Field(min_length=1)
    version: str = Field(min_length=1, max_length=32)
    synthetic: bool
    description: str
    student_count: int = Field(ge=0, strict=True)
    interactions_per_student: int = Field(ge=0, strict=True)
    total_interactions: int = Field(ge=0, strict=True)
    interactions: list[StudentInteraction]


def imported_session_number(session_id: str) -> int | None:
    """``STU_003_S02`` -> 2. ``None`` for anything that is not an imported session ID."""
    match = re.match(IMPORTED_SESSION_ID_PATTERN, session_id)
    return int(match.group(2)) if match else None

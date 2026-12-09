"""API schemas for students, sessions and the unified conversation timeline (architecture §7-8)."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.student_interaction import STUDENT_ID_PATTERN, SelfReportedConfidence

SessionOrigin = Literal["imported", "live"]
SessionStatus = Literal["active", "closed", "read_only"]
LearningMode = Literal["learn", "challenge", "research"]
Role = Literal["student", "tutor"]


class StudentOut(BaseModel):
    student_id: str
    grade: int
    display_name: str | None = Field(
        default=None, description="Not supplied by the dataset; null unless set explicitly."
    )
    is_synthetic: bool
    session_count: int = Field(description="Imported + live sessions")


class SessionOut(BaseModel):
    session_id: str
    student_id: str
    origin: SessionOrigin
    status: SessionStatus
    topic: str | None
    label: str = Field(description="Human-readable name, e.g. 'Session 02' for STU_003_S02")
    created_at: datetime
    last_activity_at: datetime
    item_count: int = Field(description="Imported interactions, or live messages")
    writable: bool = Field(description="False for imported (read-only) sessions")


class CreateSessionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    student_id: str = Field(pattern=STUDENT_ID_PATTERN, examples=["STU_003"])
    topic: str | None = Field(
        default=None, min_length=1, max_length=128, examples=["Force and Laws of Motion"]
    )


class TimelineItem(BaseModel):
    """One bubble in the conversation view.

    Imported records expand into three items in their logical order:
    ``tutor_prompt`` (the dataset's ``question``), ``student_response`` and ``tutor_followup``
    (the historical ``tutor_response``, which is not a verified answer). Live messages use
    ``kind='message'``.
    """

    item_id: str
    origin: SessionOrigin
    kind: Literal["tutor_prompt", "student_response", "tutor_followup", "message"]
    role: Role
    content: str
    timestamp: datetime
    turn_id: int | None = Field(default=None, description="Original dataset turn_id (imported only)")
    self_reported_confidence: SelfReportedConfidence | None = Field(
        default=None, description="Imported student responses only. Self-reported, not correctness."
    )
    mode: LearningMode | None = None
    status: str | None = None
    citations: list[dict[str, Any]] | None = None
    awaiting_student_attempt: bool | None = Field(
        default=None,
        description="Live tutor messages: Challenge mode is waiting for the student's attempt",
    )
    hint_level: int | None = Field(
        default=None, description="Live tutor messages: Challenge hints given so far"
    )


class SessionTimeline(BaseModel):
    session: SessionOut
    items: list[TimelineItem]


class ErrorDetail(BaseModel):
    code: str
    message: str
    request_id: str | None = None
    details: list[dict[str, Any]] | None = None


class ErrorResponse(BaseModel):
    error: ErrorDetail

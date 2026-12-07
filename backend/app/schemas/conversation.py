"""API schemas for live conversation (M6): posting a message, stored diagnostics, source provenance."""

from __future__ import annotations

import uuid
from datetime import date, datetime

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.schemas.sessions import LearningMode
from app.schemas.student_interaction import STUDENT_ID_PATTERN
from app.schemas.tutor import TutorAnswer, TutorDiagnostics

CLIENT_MESSAGE_ID_PATTERN = r"^[A-Za-z0-9._:-]{1,64}$"
MAX_CONTENT_CHARS = 2000


class PostMessageRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    student_id: str = Field(pattern=STUDENT_ID_PATTERN, examples=["STU_003"])
    content: str = Field(min_length=1, max_length=MAX_CONTENT_CHARS, examples=["Why does a rocket move up?"])
    mode: LearningMode = "learn"
    client_message_id: str = Field(
        pattern=CLIENT_MESSAGE_ID_PATTERN,
        description="Idempotency key chosen by the client (e.g. a UUID). Resending the same key with the "
        "same content never creates a second message: a completed reply is returned again, a failed one "
        "is retried.",
        examples=["4f1c2b9e-6a1d-4c55-9f0e-2d7a1b3c4d5e"],
    )

    @field_validator("content")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("content must not be blank")
        return v.strip()


class TutorResponse(TutorAnswer):
    message_id: uuid.UUID = Field(description="The tutor message")
    student_message_id: uuid.UUID
    session_id: str
    client_message_id: str
    created_at: datetime
    replayed: bool = Field(
        default=False,
        description="True when this is the stored reply to an earlier request with the same key",
    )


class MessageDiagnostics(BaseModel):
    message_id: uuid.UUID
    session_id: str
    mode: LearningMode
    status: str
    created_at: datetime
    diagnostics: TutorDiagnostics


class SourceOut(BaseModel):
    source_id: str
    title: str
    publisher: str
    edition: str | None
    publication_date: str | None = Field(description="Exactly as the source states it, or null")
    date_basis: str | None = Field(
        description="Where the date comes from: imprint_page, stated_on_page, page_metadata or not_stated"
    )
    chapter: str | None
    url: str
    access_date: date
    category: str
    license_note: str | None
    curriculum_topic: str | None
    chunk_count: int

"""Session creation, metadata, the conversation timeline, live messages and their diagnostics."""

from __future__ import annotations

import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.api.deps import get_conversation_service
from app.database.session import get_db
from app.schemas.conversation import MessageDiagnostics, PostMessageRequest, TutorResponse
from app.schemas.sessions import CreateSessionRequest, ErrorResponse, SessionOut, SessionTimeline
from app.schemas.student_interaction import STUDENT_ID_PATTERN
from app.services import conversation_service, session_service
from app.services.conversation_service import ConversationService

router = APIRouter(prefix="/sessions", tags=["sessions"])
Db = Annotated[Session, Depends(get_db)]
OwnerQuery = Annotated[
    str | None,
    Query(
        pattern=STUDENT_ID_PATTERN,
        description="If given, the session must belong to this student (403 otherwise).",
    ),
]


@router.post(
    "",
    response_model=SessionOut,
    status_code=201,
    summary="Start a new live session for a student (no history is inherited)",
    responses={404: {"model": ErrorResponse}, 422: {"model": ErrorResponse}},
)
def create_session(body: CreateSessionRequest, db: Db) -> SessionOut:
    return session_service.create_live_session(db, body.student_id, body.topic)


@router.get(
    "/{session_id}",
    response_model=SessionOut,
    summary="Session metadata",
    responses={403: {"model": ErrorResponse}, 404: {"model": ErrorResponse}},
)
def get_session(session_id: str, db: Db, student_id: OwnerQuery = None) -> SessionOut:
    return session_service.session_out(db, session_service.get_session(db, session_id, student_id))


@router.get(
    "/{session_id}/messages",
    response_model=SessionTimeline,
    summary="The session's conversation timeline",
    description=(
        "Imported sessions: each dataset record becomes three items in order, tutor_prompt "
        "(the dataset's `question`), student_response, tutor_followup (historical, not verified). "
        "Live sessions: the stored messages in order. Only this session's rows are ever returned."
    ),
    responses={403: {"model": ErrorResponse}, 404: {"model": ErrorResponse}},
)
def get_session_messages(session_id: str, db: Db, student_id: OwnerQuery = None) -> SessionTimeline:
    session = session_service.get_session(db, session_id, student_id)
    return session_service.build_timeline(db, session)


@router.post(
    "/{session_id}/messages",
    response_model=TutorResponse,
    summary="Send a student message and get the tutor's grounded reply",
    description=(
        "Stores the student message, answers it from this session's history and the curated sources, "
        "and stores the reply. Model failures return 200 with status `provider_error` (the message is "
        "kept); resend with the same `client_message_id` to retry without duplicating it. A completed "
        "reply is returned again for a repeated key (`replayed: true`)."
    ),
    responses={
        403: {"model": ErrorResponse},
        404: {"model": ErrorResponse},
        409: {"model": ErrorResponse, "description": "Read-only session, key reused, or still in progress"},
        422: {"model": ErrorResponse},
        503: {"model": ErrorResponse, "description": "Tutor model not configured on the server"},
    },
)
def post_message(
    session_id: str,
    body: PostMessageRequest,
    db: Db,
    service: Annotated[ConversationService, Depends(get_conversation_service)],
) -> TutorResponse:
    return service.post_message(db, session_id, body)


@router.get(
    "/{session_id}/diagnostics",
    response_model=MessageDiagnostics,
    summary="Diagnostics of the latest tutor reply in the session (or of ?message_id=)",
    responses={403: {"model": ErrorResponse}, 404: {"model": ErrorResponse}},
)
def get_diagnostics(
    session_id: str, db: Db, student_id: OwnerQuery = None, message_id: uuid.UUID | None = None
) -> MessageDiagnostics:
    return conversation_service.message_diagnostics(db, session_id, student_id, message_id)

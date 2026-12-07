"""Session creation, metadata and the conversation timeline.

``POST /sessions/{id}/messages`` and ``GET /sessions/{id}/diagnostics`` arrive in Milestone 6.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.database.session import get_db
from app.schemas.sessions import CreateSessionRequest, ErrorResponse, SessionOut, SessionTimeline
from app.schemas.student_interaction import STUDENT_ID_PATTERN
from app.services import session_service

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

"""Level 2 endpoints: answer evaluation, learning state and the Learning Intelligence Report."""

from __future__ import annotations

import threading
import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, Path, Request
from sqlalchemy.orm import Session

from app.core.errors import ApiError
from app.database.session import get_db
from app.learning.evaluator import AnswerEvaluator, EvaluationFailed
from app.learning.service import LearningService
from app.learning.taxonomy import load_taxonomy
from app.schemas.learning import (
    EvaluateMessageRequest,
    EvaluateMessageResponse,
    LearningReport,
    LearningStateResponse,
)
from app.schemas.sessions import ErrorResponse
from app.schemas.student_interaction import STUDENT_ID_PATTERN

router = APIRouter(tags=["learning"])
Db = Annotated[Session, Depends(get_db)]
StudentId = Annotated[str, Path(pattern=STUDENT_ID_PATTERN, examples=["STU_003"])]
_lock = threading.Lock()


def get_learning_reader(request: Request) -> LearningService:
    """Reads need no model: they work without GEMINI_API_KEY."""
    state = request.app.state
    reader: LearningService | None = getattr(state, "learning_reader", None)
    if reader is None:
        reader = LearningService(load_taxonomy())
        state.learning_reader = reader
    return reader


def get_learning_service(request: Request) -> LearningService:
    """Evaluation shares the tutor's embedder, retriever settings, router, breakers and rate limiter."""
    from app.api.deps import get_conversation_service

    state = request.app.state
    service: LearningService | None = getattr(state, "learning_service", None)
    if service is not None:
        return service
    tutor = get_conversation_service(request).tutor
    with _lock:
        if getattr(state, "learning_service", None) is None:
            taxonomy = load_taxonomy()
            state.learning_service = LearningService(
                taxonomy, AnswerEvaluator(state.settings, tutor, taxonomy)
            )
    return state.learning_service


@router.get(
    "/students/{student_id}/learning-state",
    response_model=LearningStateResponse,
    summary="Evaluations, concept states, misconceptions and the current recommendation per topic",
    responses={404: {"model": ErrorResponse}},
)
def learning_state(
    student_id: StudentId, db: Db, reader: Annotated[LearningService, Depends(get_learning_reader)]
) -> LearningStateResponse:
    return reader.learning_state(db, student_id)


@router.get(
    "/students/{student_id}/learning-report",
    response_model=LearningReport,
    summary="Learning Intelligence Report: progression, patterns, misconceptions, next steps",
    responses={404: {"model": ErrorResponse}},
)
def learning_report(
    student_id: StudentId, db: Db, reader: Annotated[LearningService, Depends(get_learning_reader)]
) -> LearningReport:
    return reader.report(db, student_id)


@router.post(
    "/sessions/{session_id}/messages/{message_id}/evaluation",
    response_model=EvaluateMessageResponse,
    summary="Evaluate a student's answer to the tutor's previous question and update the learning state",
    description=(
        "Evaluates the student message as an answer to the tutor message before it (Challenge mode), "
        "stores the evaluation, re-derives misconception statuses, concept states and the "
        "recommendation, and returns them. Repeating the call returns the stored evaluation "
        "(`created: false`)."
    ),
    responses={
        403: {"model": ErrorResponse},
        404: {"model": ErrorResponse},
        422: {"model": ErrorResponse, "description": "Not a student message, or no tutor question before it"},
        503: {"model": ErrorResponse, "description": "Model not configured or unavailable"},
    },
)
def evaluate_message(
    session_id: str,
    message_id: uuid.UUID,
    body: EvaluateMessageRequest,
    db: Db,
    service: Annotated[LearningService, Depends(get_learning_service)],
) -> EvaluateMessageResponse:
    try:
        row, created = service.evaluate_message(db, session_id, message_id, body.student_id)
    except EvaluationFailed as exc:
        db.rollback()
        hint = " Try again in a minute." if exc.retryable else ""
        raise ApiError(
            503, f"evaluation_{exc.kind}", f"The answer could not be evaluated ({exc.kind}).{hint}"
        ) from exc
    return EvaluateMessageResponse(
        created=created,
        evaluation=service.evaluation_out(row),
        learning_state=service.learning_state(db, body.student_id),
    )

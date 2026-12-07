"""Students and their sessions."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Path
from sqlalchemy.orm import Session

from app.database.session import get_db
from app.schemas.sessions import ErrorResponse, SessionOut, StudentOut
from app.schemas.student_interaction import STUDENT_ID_PATTERN
from app.services import session_service

router = APIRouter(prefix="/students", tags=["students"])
Db = Annotated[Session, Depends(get_db)]
StudentId = Annotated[str, Path(pattern=STUDENT_ID_PATTERN, examples=["STU_003"])]


@router.get("", response_model=list[StudentOut], summary="All students (the 5 synthetic dataset students)")
def list_students(db: Db) -> list[StudentOut]:
    return session_service.list_students(db)


@router.get(
    "/{student_id}/sessions",
    response_model=list[SessionOut],
    summary="A student's imported and live sessions, most recent activity first",
    responses={404: {"model": ErrorResponse}},
)
def list_student_sessions(student_id: StudentId, db: Db) -> list[SessionOut]:
    return session_service.list_student_sessions(db, student_id)

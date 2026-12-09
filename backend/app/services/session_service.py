"""Student and session access, with ownership checks enforced against the database.

Every lookup that names both a student and a session verifies that the session belongs to that
student (403 otherwise), so one student's history can never be read or written through another
student's ID. Timeline queries always filter on ``session_id``.
"""

from __future__ import annotations

import secrets
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import case, func, select
from sqlalchemy.orm import Session

from app.core.errors import ApiError, not_found
from app.models import AssessmentInteraction, LearningSession, Message, Student
from app.schemas.sessions import SessionOut, SessionTimeline, StudentOut, TimelineItem
from app.schemas.student_interaction import imported_session_number


def get_student(db: Session, student_id: str) -> Student:
    student = db.get(Student, student_id)
    if student is None:
        raise not_found("student", student_id)
    return student


def get_session(db: Session, session_id: str, student_id: str | None = None) -> LearningSession:
    """Load a session. If ``student_id`` is given, it must own the session (403 otherwise)."""
    session = db.get(LearningSession, session_id)
    if session is None:
        raise not_found("session", session_id)
    if student_id is not None and session.student_id != student_id:
        raise ApiError(403, "session_student_mismatch", "This session does not belong to the given student.")
    return session


def get_writable_session(db: Session, session_id: str, student_id: str) -> LearningSession:
    """For writes (used by POST /sessions/{id}/messages in M6): owned, live and active."""
    session = get_session(db, session_id, student_id)
    if session.origin == "imported" or session.status == "read_only":
        raise ApiError(
            409,
            "session_read_only",
            "Imported historical sessions are read-only. Create a new session to continue.",
        )
    if session.status != "active":
        raise ApiError(409, "session_closed", "This session is closed.")
    return session


def new_live_session_id(student_id: str, now: datetime | None = None) -> str:
    now = now or datetime.now(UTC)
    return f"{student_id}_L{now:%Y%m%d%H%M%S}{secrets.token_hex(2)}"


def session_label(session: LearningSession) -> str:
    number = imported_session_number(session.session_id) if session.origin == "imported" else None
    if number is not None:
        return f"Session {number:02d}"
    created = session.created_at.astimezone(UTC)
    return f"Live session · {created:%Y-%m-%d %H:%M} UTC"


def _item_counts(db: Session, sessions: list[LearningSession]) -> dict[str, int]:
    ids = [s.session_id for s in sessions]
    if not ids:
        return {}
    counts: dict[str, int] = dict.fromkeys(ids, 0)
    for model in (AssessmentInteraction, Message):
        rows = db.execute(
            select(model.session_id, func.count()).where(model.session_id.in_(ids)).group_by(model.session_id)
        )
        for sid, n in rows:
            counts[sid] += n
    return counts


def to_session_out(session: LearningSession, item_count: int) -> SessionOut:
    return SessionOut(
        session_id=session.session_id,
        student_id=session.student_id,
        origin=session.origin,  # type: ignore[arg-type]
        status=session.status,  # type: ignore[arg-type]
        topic=session.topic,
        label=session_label(session),
        created_at=session.created_at,
        last_activity_at=session.last_activity_at,
        item_count=item_count,
        writable=session.origin == "live" and session.status == "active",
    )


def list_students(db: Session) -> list[StudentOut]:
    rows = db.execute(
        select(Student, func.count(LearningSession.session_id))
        .outerjoin(LearningSession, LearningSession.student_id == Student.student_id)
        .group_by(Student.student_id)
        .order_by(Student.student_id)
    )
    return [
        StudentOut(
            student_id=s.student_id,
            grade=s.grade,
            display_name=s.display_name,
            is_synthetic=s.is_synthetic,
            session_count=n,
        )
        for s, n in rows
    ]


def list_student_sessions(db: Session, student_id: str) -> list[SessionOut]:
    get_student(db, student_id)
    sessions = list(
        db.scalars(
            select(LearningSession)
            .where(LearningSession.student_id == student_id)
            .order_by(LearningSession.last_activity_at.desc(), LearningSession.session_id.desc())
        )
    )
    counts = _item_counts(db, sessions)
    return [to_session_out(s, counts[s.session_id]) for s in sessions]


def _challenge_state(m: Message) -> dict[str, Any]:
    """Challenge state of a stored tutor reply (from its stored answer), so a reloaded page knows it."""
    if m.role != "tutor":
        return {}
    answer = (m.diagnostics or {}).get("answer") or {}
    return {
        "awaiting_student_attempt": bool(answer.get("awaiting_student_attempt", False)),
        "hint_level": int(answer.get("hint_level") or 0),
    }


def create_live_session(db: Session, student_id: str, topic: str | None) -> SessionOut:
    get_student(db, student_id)
    session = LearningSession(
        session_id=new_live_session_id(student_id),
        student_id=student_id,
        origin="live",
        status="active",
        topic=topic,
    )
    db.add(session)
    db.commit()
    db.refresh(session)
    return to_session_out(session, 0)


def session_out(db: Session, session: LearningSession) -> SessionOut:
    return to_session_out(session, _item_counts(db, [session])[session.session_id])


def build_timeline(db: Session, session: LearningSession) -> SessionTimeline:
    items: list[TimelineItem] = []
    if session.origin == "imported":
        records = list(
            db.scalars(
                select(AssessmentInteraction)
                .where(AssessmentInteraction.session_id == session.session_id)
                .order_by(AssessmentInteraction.timestamp, AssessmentInteraction.turn_id)
            )
        )
        item_count = len(records)
        for r in records:
            base = {"origin": "imported", "timestamp": r.timestamp, "turn_id": r.turn_id}
            prefix = f"{r.session_id}:{r.turn_id}"
            items += [
                TimelineItem(
                    item_id=f"{prefix}:tutor_prompt",
                    kind="tutor_prompt",
                    role="tutor",
                    content=r.question,
                    **base,
                ),
                TimelineItem(
                    item_id=f"{prefix}:student_response",
                    kind="student_response",
                    role="student",
                    content=r.student_response,
                    self_reported_confidence=r.self_reported_confidence,  # type: ignore[arg-type]
                    **base,
                ),
                TimelineItem(
                    item_id=f"{prefix}:tutor_followup",
                    kind="tutor_followup",
                    role="tutor",
                    content=r.tutor_response,
                    **base,
                ),
            ]
    else:
        # Student before tutor when two messages share a timestamp.
        role_order = case((Message.role == "student", 0), else_=1)
        messages = db.scalars(
            select(Message)
            .where(Message.session_id == session.session_id)
            .order_by(Message.created_at, role_order, Message.message_id)
        )
        items = [
            TimelineItem(
                item_id=str(m.message_id),
                origin="live",
                kind="message",
                role=m.role,  # type: ignore[arg-type]
                content=m.content,
                timestamp=m.created_at,
                mode=m.mode,  # type: ignore[arg-type]
                status=m.status,
                citations=m.citations,
                **_challenge_state(m),
            )
            for m in messages
        ]
        item_count = len(items)
    return SessionTimeline(session=to_session_out(session, item_count), items=items)

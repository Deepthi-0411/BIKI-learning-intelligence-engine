"""Live conversation turns: ``POST /sessions/{id}/messages`` (architecture §4).

One call:

1. Ownership and writability (403 / 404 / 409 for imported or closed sessions).
2. The student message is stored and committed first (``pending``), keyed by the client's
   ``client_message_id``, so a failure never loses the input and a resend never duplicates it.
3. That row is locked (``SELECT ... FOR UPDATE NOWAIT``) for the rest of the turn, so two
   requests with the same key can never generate twice: the second gets 409
   ``message_in_progress`` and can resend later.
4. If a final reply already exists, it is returned again (``replayed``) without any model call.
5. History of this session only, query rewrite, then ``TutorService`` with one shared deadline.
6. The tutor reply is stored (or, after an earlier failed attempt, updated in place: one reply per
   student message), the student message is marked ``complete`` when the reply is final, and
   the session's ``last_activity_at`` is updated. One commit.

A ``provider_error`` / ``invalid_output`` reply is stored too (for diagnostics and the UI's retry
button) but leaves the student message ``pending``; resending the same key retries it.
"""

from __future__ import annotations

import logging
import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import func, select, update
from sqlalchemy.exc import IntegrityError, OperationalError
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.errors import ApiError, not_found
from app.models import LearningSession, Message
from app.schemas.conversation import MessageDiagnostics, PostMessageRequest, TutorResponse
from app.schemas.tutor import RewriteDiagnostics, TutorAnswer, TutorDiagnostics
from app.services.history_service import FINAL_TUTOR_STATUSES, load_history, open_question
from app.services.query_rewriter import QueryRewriter
from app.services.session_service import get_session, get_writable_session
from app.services.tutor_service import TutorService

logger = logging.getLogger(__name__)
LOCK_NOT_AVAILABLE = "55P03"


class ConversationService:
    def __init__(self, settings: Settings, tutor: TutorService, rewriter: QueryRewriter) -> None:
        self.settings = settings
        self.tutor = tutor
        self.rewriter = rewriter

    # ------------------------------------------------------------------ POST /messages
    def post_message(self, db: Session, session_id: str, req: PostMessageRequest) -> TutorResponse:
        get_writable_session(db, session_id, req.student_id)
        student = self._store_student_message(db, session_id, req)
        self._lock(db, student.message_id)

        reply = self._reply_to(db, session_id, student.message_id)
        if reply is not None and reply.status in FINAL_TUTOR_STATUSES:
            db.rollback()
            self._log(req, student, reply, replayed=True)
            return self._response(student, reply, replayed=True)

        deadline = self.tutor.new_deadline()
        history = load_history(
            db, session_id, before=student.created_at, settings=self.settings, mode=student.mode
        )
        asked = open_question(history, self.settings.history_max_messages)
        if asked is not None:
            # The message answers BIKI's open Challenge question. An answer ("500 m/s because I
            # multiplied") names no topic, so the question itself is what to search for; the
            # student's words are searched next to it, and no rewrite call is needed (D52).
            rewrite = RewriteDiagnostics(method="open_question", original=student.content, query=asked.query)
        else:
            rewrite = self.rewriter.rewrite(student.content, history, deadline)
        answer = self.tutor.answer(
            db,
            student.content,
            student.mode,  # type: ignore[arg-type]
            history,
            retrieval_query=rewrite.query,
            deadline=deadline,
            rewrite=rewrite,
        )

        payload: dict[str, Any] = {
            "in_reply_to": str(student.message_id),
            "answer": answer.model_dump(mode="json"),
        }
        citations = [c.model_dump(mode="json") for c in answer.citations]
        if reply is None:
            reply = Message(
                session_id=session_id,
                role="tutor",
                content=answer.answer,
                mode=student.mode,
                status=answer.status,
                citations=citations,
                diagnostics=payload,
            )
            db.add(reply)
        else:  # an earlier attempt failed: replace it, keep a record of the failure
            previous = (reply.diagnostics or {}).get("answer", {}).get("diagnostics", {})
            payload["previous_failures"] = [
                *(reply.diagnostics or {}).get("previous_failures", []),
                {
                    "status": reply.status,
                    "error_category": previous.get("error_category"),
                    "failed_stage": previous.get("failed_stage"),
                },
            ]
            reply.content, reply.status, reply.citations, reply.diagnostics = (
                answer.answer,
                answer.status,
                citations,
                payload,
            )
        student.status = "complete" if answer.status in FINAL_TUTOR_STATUSES else "pending"
        db.execute(
            update(LearningSession)
            .where(LearningSession.session_id == session_id)
            .values(last_activity_at=func.now())
        )
        db.commit()
        db.refresh(reply)
        self._log(req, student, reply, replayed=False)
        return self._response(student, reply, replayed=False)

    def _store_student_message(self, db: Session, session_id: str, req: PostMessageRequest) -> Message:
        existing = self._by_key(db, session_id, req.client_message_id)
        if existing is None:
            message = Message(
                session_id=session_id,
                role="student",
                content=req.content,
                mode=req.mode,
                status="pending",
                client_message_id=req.client_message_id,
            )
            db.add(message)
            try:
                db.commit()
            except IntegrityError:  # the same key was stored concurrently
                db.rollback()
                existing = self._by_key(db, session_id, req.client_message_id)
                if existing is None:
                    raise
            else:
                db.refresh(message)
                return message
        if existing.content != req.content or existing.mode != req.mode:
            raise ApiError(
                409,
                "client_message_id_conflict",
                "This client_message_id was already used for a different message in this session.",
            )
        return existing

    @staticmethod
    def _by_key(db: Session, session_id: str, client_message_id: str) -> Message | None:
        return db.scalar(
            select(Message).where(
                Message.session_id == session_id,
                Message.role == "student",
                Message.client_message_id == client_message_id,
            )
        )

    @staticmethod
    def _lock(db: Session, message_id: uuid.UUID) -> None:
        try:
            db.execute(
                select(Message.message_id)
                .where(Message.message_id == message_id)
                .with_for_update(nowait=True)
            )
        except OperationalError as exc:
            db.rollback()
            if getattr(exc.orig, "sqlstate", None) == LOCK_NOT_AVAILABLE:
                raise ApiError(
                    409,
                    "message_in_progress",
                    "This message is still being answered. Resend the same client_message_id shortly.",
                ) from exc
            raise

    @staticmethod
    def _reply_to(db: Session, session_id: str, student_message_id: uuid.UUID) -> Message | None:
        return db.scalar(
            select(Message).where(
                Message.session_id == session_id,
                Message.role == "tutor",
                Message.diagnostics["in_reply_to"].astext == str(student_message_id),
            )
        )

    @staticmethod
    def _response(student: Message, reply: Message, *, replayed: bool) -> TutorResponse:
        answer = TutorAnswer.model_validate((reply.diagnostics or {})["answer"])
        return TutorResponse(
            **answer.model_dump(),
            message_id=reply.message_id,
            student_message_id=student.message_id,
            session_id=reply.session_id,
            client_message_id=student.client_message_id or "",
            created_at=reply.created_at,
            replayed=replayed,
        )

    @staticmethod
    def _log(req: PostMessageRequest, student: Message, reply: Message, *, replayed: bool) -> None:
        answer = (reply.diagnostics or {}).get("answer", {})
        d = answer.get("diagnostics", {})
        logger.info(
            "conversation turn",
            extra={
                "event": "conversation_turn",
                "student_id": req.student_id,
                "session_id": reply.session_id,
                "message_id": str(reply.message_id),
                "mode": reply.mode,
                "status": reply.status,
                "replayed": replayed,
                "rewrite": (d.get("rewrite") or {}).get("method"),
                "history_turns": d.get("history_turns"),
                "failed_stage": d.get("failed_stage"),
                "chunk_ids": [e.get("chunk_id") for e in answer.get("evidence", [])],
            },
        )


# ------------------------------------------------------------------ GET /diagnostics


def message_diagnostics(
    db: Session, session_id: str, student_id: str | None, message_id: uuid.UUID | None
) -> MessageDiagnostics:
    """Diagnostics of the latest tutor message of the session, or of ``message_id`` in it."""
    get_session(db, session_id, student_id)
    query = select(Message).where(Message.session_id == session_id, Message.role == "tutor")
    if message_id is not None:
        query = query.where(Message.message_id == message_id)
    message = db.scalar(query.order_by(Message.created_at.desc(), Message.message_id.desc()).limit(1))
    if message is None or not (message.diagnostics or {}).get("answer"):
        raise (
            not_found("message", str(message_id))
            if message_id is not None
            else ApiError(
                404, "diagnostics_not_found", "This session has no tutor replies with diagnostics yet."
            )
        )
    stored = message.diagnostics["answer"]["diagnostics"]  # type: ignore[index]
    return MessageDiagnostics(
        message_id=message.message_id,
        session_id=session_id,
        mode=message.mode,  # type: ignore[arg-type]
        status=message.status,
        created_at=message.created_at or datetime.now(UTC),
        diagnostics=TutorDiagnostics.model_validate(stored),
    )

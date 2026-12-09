"""Conversation history for one live session (architecture §4 step 4, "Context strategy").

* Only messages of the given session are read (``WHERE session_id = :id``), never another
  session's or student's, and only those created before the message being answered.
* Only completed exchanges count: student messages marked ``complete`` and tutor replies with a
  final status. A failed reply (``provider_error`` / ``invalid_output``) and the unanswered
  student message it belongs to are left out, so a retry never sees its own failed attempt.
* The last ``HISTORY_MAX_MESSAGES`` messages are kept. Tutor turns other than the most recent
  one are shortened to ``HISTORY_COMPRESSED_CHARS`` characters.
* Tutor turns carry their mode, hint level and whether they were waiting for the student's
  attempt, so Challenge mode can continue across turns.
"""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import case, select
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.models import Message
from app.services.prompt_builder import Turn

FINAL_TUTOR_STATUSES = ("answered", "clarification_needed", "insufficient_evidence", "out_of_scope")


def _shorten(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def load_history(
    db: Session, session_id: str, before: datetime, settings: Settings, mode: str | None = None
) -> list[Turn]:
    """The session's earlier completed turns, oldest first.

    With ``mode``, only that mode's turns: one session holds a separate Learn, Challenge and
    Research conversation (owner request, 2026-12-09), and each keeps its own context.
    """
    limit = settings.history_max_messages
    if limit == 0:
        return []
    role_order = case((Message.role == "student", 0), else_=1)
    rows = list(
        db.scalars(
            select(Message)
            .where(
                Message.session_id == session_id,
                Message.created_at < before,
                (Message.mode == mode) if mode is not None else True,
                ((Message.role == "student") & (Message.status == "complete"))
                | ((Message.role == "tutor") & Message.status.in_(FINAL_TUTOR_STATUSES)),
            )
            .order_by(Message.created_at.desc(), role_order.desc(), Message.message_id.desc())
            .limit(limit)
        )
    )
    rows.reverse()
    last_tutor = max((i for i, m in enumerate(rows) if m.role == "tutor"), default=None)
    turns: list[Turn] = []
    for i, m in enumerate(rows):
        if m.role == "student":
            turns.append(Turn("student", m.content, mode=m.mode))
            continue
        answer = (m.diagnostics or {}).get("answer", {})
        text = m.content if i == last_tutor else _shorten(m.content, settings.history_compressed_chars)
        turns.append(
            Turn(
                "tutor",
                text,
                mode=m.mode,
                hint_level=answer.get("hint_level"),
                awaiting_student_attempt=answer.get("awaiting_student_attempt"),
            )
        )
    return turns

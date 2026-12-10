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

import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

from sqlalchemy import case, select
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.models import Message
from app.services.prompt_builder import Turn

FINAL_TUTOR_STATUSES = ("answered", "clarification_needed", "insufficient_evidence", "out_of_scope")

EVIDENCE_MARKER = re.compile(r"\s*\[E\d+(?:\s*,\s*E\d+)*\]")
NOW_YOU_TRY = "**Now you try:**"  # the label before the question in a teaching reply (mode_challenge.md)
OPEN_QUESTION_TUTOR_CHARS = 300  # the question is at the end of a longer reply


@dataclass(frozen=True)
class OpenQuestion:
    """The Challenge question the student is working on (its last tutor turn waits for an attempt)."""

    opening: str | None  # the student's message that started it, e.g. their own textbook problem
    tutor_text: str
    hint_level: int

    @property
    def query(self) -> str:
        """What to search for while this question is open."""
        tail = self.tutor_text
        if len(tail) > OPEN_QUESTION_TUTOR_CHARS:
            tail = tail[-OPEN_QUESTION_TUTOR_CHARS:].split(" ", 1)[-1]
        return " ".join(part for part in (self.opening, tail) if part)

    @property
    def question(self) -> str:
        """The question in plain words: the student's problem, then what BIKI last asked about it."""
        asked = self.tutor_text.rsplit(NOW_YOU_TRY, 1)[-1].replace("**", "").strip()
        return f"{self.opening}\n\nBIKI: {asked}" if self.opening else asked


def open_question(turns: Sequence[Turn], window: int) -> OpenQuestion | None:
    """The open Challenge question at the end of these turns, or ``None``.

    ``window`` is the number of turns that were asked for: when that many came back, the start of
    the question may be cut off, and an earlier attempt must not be taken for the question.
    """
    if not turns:
        return None
    last = turns[-1]
    if last.role != "tutor" or last.mode != "challenge" or not last.awaiting_student_attempt:
        return None
    start = len(turns) - 1
    while start >= 2 and turns[start - 2].role == "tutor" and turns[start - 2].awaiting_student_attempt:
        start -= 2
    # A refusal in between ("that is off-topic") keeps the question open but is not the question.
    asked = next(
        (t for t in reversed(turns[start:]) if t.role == "tutor" and t.status in (None, "answered")), last
    )
    cut_off = start - 1 <= 0 and len(turns) >= window
    has_opening = start >= 1 and turns[start - 1].role == "student" and not cut_off
    return OpenQuestion(
        opening=turns[start - 1].text if has_opening else None,
        tutor_text=EVIDENCE_MARKER.sub("", asked.text).strip(),
        hint_level=last.hint_level or 0,
    )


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
                status=m.status,
            )
        )
    return turns

"""Level 2 orchestration: evaluate an answer, persist it, rebuild the derived history, read it back.

Flow for one answer (imported dataset turn or live Challenge-mode message):

    answer -> AnswerEvaluator (concept, numeric check, retrieval, Gemini, server checks)
           -> answer_evaluations (append-only)
           -> tracker.replay over the student's evaluations
           -> misconception_events / learning_state_snapshots / recommendations (insert-if-absent)

Everything is filtered on ``student_id``; one student's rows never feed another's rules.
Reads (``learning_state``, ``report``) need no model and work without GEMINI_API_KEY.
"""

from __future__ import annotations

import logging
import re
import uuid
from collections import Counter, defaultdict
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from app.core.errors import ApiError, not_found
from app.learning.evaluator import AnswerEvaluator, AnswerInput, EvaluationRun, evaluator_version
from app.learning.taxonomy import Taxonomy
from app.learning.tracker import Fact, replay
from app.models import (
    AnswerEvaluation,
    AssessmentInteraction,
    Concept,
    KnowledgeChunk,
    LearningSession,
    LearningStateSnapshot,
    Message,
    MisconceptionEvent,
    Recommendation,
    Source,
)
from app.schemas import learning as api
from app.schemas.student_interaction import imported_session_number
from app.services.history_service import load_history, open_question
from app.services.session_service import get_session, get_student

logger = logging.getLogger(__name__)
_NS = uuid.UUID("6f1d3c52-6a0e-4c7e-9a8e-2b6f3b9b1e10")
MAX_TUTOR_QUESTION_CHARS = 1200
# A message that only asks for help ("Can I have a hint, please?", "Show me the answer") is not an
# attempt. Found live on 2026-12-09: the old "Show the answer" button's text was evaluated as an
# answer and stored as insufficient_evidence. "I don't know" is NOT matched: it is evidence.
HELP_REQUEST = re.compile(
    r"^\W*(?:(?:can|could|may) (?:i|you) (?:have|get|give me|show me)|give me|show me|i want|i need|"
    r"please)?\s*(?:a |another |one more |the |some )?(?:hint|clue|answer|solution)s?"
    r"(?:\W+(?:please|pls|now|for this|for me|to this))*\W*$",
    re.I,
)


def is_help_request(text: str) -> bool:
    return bool(HELP_REQUEST.match(text.strip()))


LIMITATIONS = [
    "Each verdict comes from one model judgement checked by server rules (quotes, citations, consistency, "
    "numbers); it is evidence for a teacher, not a grade.",
    "Concepts with one or two questions give limited evidence; 'secure' needs two explained correct answers.",
    "The numeric check finds expected values anywhere in the answer; it does not parse units or steps.",
    "Self-reported confidence is shown as context and never counts as evidence of understanding.",
    "Expected outcomes used to benchmark this method were written by the developer, not supplied by BIKI.",
]


def turn_label(e: AnswerEvaluation) -> str:
    if e.source == "imported":
        return f"S{imported_session_number(e.session_id) or 0:02d} t{e.turn_id}"
    return f"live {e.occurred_at.astimezone(UTC):%d %b %H:%M}"


class LearningService:
    def __init__(self, taxonomy: Taxonomy, evaluator: AnswerEvaluator | None = None) -> None:
        self.taxonomy = taxonomy
        self.evaluator = evaluator
        self.version = evaluator.version if evaluator else evaluator_version(taxonomy)

    # ------------------------------------------------------------------ taxonomy
    def sync_taxonomy(self, db: Session) -> None:
        rows = [
            {
                "concept_id": c.id,
                "topic": c.topic,
                "name": c.name,
                "ncert_sections": list(c.ncert_sections),
                "key_ideas": list(c.key_ideas),
                "taxonomy_version": self.taxonomy.version,
            }
            for c in self.taxonomy.concepts
        ]
        stmt = insert(Concept).values(rows)
        db.execute(
            stmt.on_conflict_do_update(
                index_elements=[Concept.concept_id],
                set_={
                    k: stmt.excluded[k]
                    for k in ("topic", "name", "ncert_sections", "key_ideas", "taxonomy_version")
                },
            )
        )

    # ------------------------------------------------------------------ evaluation
    def _require_evaluator(self) -> AnswerEvaluator:
        if self.evaluator is None:
            raise ApiError(
                503, "model_not_configured", "GEMINI_API_KEY must be configured to evaluate answers."
            )
        return self.evaluator

    def _store(self, db: Session, item: AnswerInput, run: EvaluationRun) -> AnswerEvaluation:
        c = run.checked
        row = AnswerEvaluation(
            evaluation_id=uuid.uuid4(),
            student_id=item.student_id,
            session_id=item.session_id,
            source=item.source,
            turn_id=item.turn_id,
            message_id=item.message_id,
            occurred_at=item.occurred_at,
            concept_id=c.concept_id,
            concept_source=c.concept_source,
            question=item.question,
            student_answer=item.answer,
            self_reported_confidence=item.confidence,
            verdict=c.verdict,
            reasoning=c.reasoning,
            error_type=c.error_type,
            misconception_code=c.misconception_code,
            uncertainty=c.uncertainty,
            result=c.result(),
            evidence=c.evidence,
            numeric_check=run.numeric.model_dump(mode="json"),
            evaluator_version=self.version,
            diagnostics=run.diagnostics,
        )
        db.add(row)
        db.flush()
        return row

    def find_imported(self, db: Session, session_id: str, turn_id: int) -> AnswerEvaluation | None:
        return db.scalar(
            select(AnswerEvaluation).where(
                AnswerEvaluation.source == "imported",
                AnswerEvaluation.session_id == session_id,
                AnswerEvaluation.turn_id == turn_id,
                AnswerEvaluation.evaluator_version == self.version,
            )
        )

    def evaluate_interaction(self, db: Session, ia: AssessmentInteraction) -> tuple[AnswerEvaluation, bool]:
        """Evaluate one dataset answer (idempotent per evaluator version). Commits."""
        existing = self.find_imported(db, ia.session_id, ia.turn_id)
        if existing is not None:
            return existing, False
        evaluator = self._require_evaluator()
        self.sync_taxonomy(db)
        earlier = db.scalars(
            select(AssessmentInteraction)
            .where(
                AssessmentInteraction.session_id == ia.session_id, AssessmentInteraction.turn_id < ia.turn_id
            )
            .order_by(AssessmentInteraction.turn_id)
        ).all()
        item = AnswerInput(
            student_id=ia.student_id,
            session_id=ia.session_id,
            source="imported",
            occurred_at=ia.timestamp,
            question=ia.question,
            answer=ia.student_response,
            turn_id=ia.turn_id,
            confidence=ia.self_reported_confidence,
            earlier_turns=tuple((e.question, e.student_response) for e in earlier),
        )
        run = evaluator.evaluate(db, item)
        row = self._store(db, item, run)
        self.rebuild(db, ia.student_id)
        db.commit()
        return row, True

    def evaluate_message(
        self, db: Session, session_id: str, message_id: uuid.UUID, student_id: str
    ) -> tuple[AnswerEvaluation, bool]:
        """Evaluate a live student message as an answer to the tutor message before it. Commits."""
        session = get_session(db, session_id, student_id)
        message = db.get(Message, message_id)
        if message is None or message.session_id != session.session_id:
            raise not_found("message", str(message_id))
        if message.role != "student":
            raise ApiError(422, "not_a_student_answer", "Only a student's message can be evaluated.")
        if is_help_request(message.content):
            raise ApiError(
                422, "not_an_attempt", "A request for a hint or the answer is not an attempt to evaluate."
            )
        existing = db.scalar(
            select(AnswerEvaluation).where(
                AnswerEvaluation.message_id == message_id, AnswerEvaluation.evaluator_version == self.version
            )
        )
        if existing is not None:
            return existing, False
        history = db.scalars(
            select(Message)
            .where(Message.session_id == session_id, Message.created_at < message.created_at)
            .order_by(Message.created_at)
        ).all()
        tutor_before = [m for m in history if m.role == "tutor" and m.content.strip()]
        if not tutor_before:
            raise ApiError(
                422, "no_question", "There is no tutor question before this message, so it is not an answer."
            )
        evaluator = self._require_evaluator()
        self.sync_taxonomy(db)
        pairs: list[tuple[str, str]] = []
        last_tutor: str | None = None
        for m in history:
            if m.role == "tutor":
                last_tutor = m.content
            elif last_tutor is not None:
                pairs.append((last_tutor[:400], m.content))
                last_tutor = None
        # The problem the student brought ("100 metres in 5 seconds") is part of the question: without
        # it the judge cannot tell whether a number is right (D52).
        settings = evaluator.settings
        turns = load_history(db, session_id, before=message.created_at, settings=settings, mode=message.mode)
        asked = open_question(turns, settings.history_max_messages)
        question = tutor_before[-1].content
        if asked is not None:
            question = asked.question
        item = AnswerInput(
            student_id=student_id,
            session_id=session_id,
            source="live",
            occurred_at=message.created_at,
            question=question[:MAX_TUTOR_QUESTION_CHARS],
            answer=message.content,
            message_id=message.message_id,
            earlier_turns=tuple(pairs),
        )
        run = evaluator.evaluate(db, item)
        row = self._store(db, item, run)
        self.rebuild(db, student_id)
        db.commit()
        return row, True

    # ------------------------------------------------------------------ derived history
    def _evaluations(self, db: Session, student_id: str) -> list[AnswerEvaluation]:
        """The student's evaluations for this evaluator version, oldest first.

        A help request that was evaluated before help requests were refused (one live record on
        2026-12-09: "Show me the answer, please.") is left out. The row stays in the table
        (append-only), but it is not evidence of understanding, so it feeds no state, misconception
        or recommendation: every derived row shown is filtered to these evaluations.
        """
        rows = db.scalars(
            select(AnswerEvaluation)
            .where(
                AnswerEvaluation.student_id == student_id,
                AnswerEvaluation.evaluator_version == self.version,
            )
            .order_by(AnswerEvaluation.occurred_at, AnswerEvaluation.evaluation_id)
        )
        return [e for e in rows if not (e.source == "live" and is_help_request(e.student_answer))]

    def _textbook_refs(self, db: Session, concept_id: str) -> list[dict[str, Any]]:
        sections = list(self.taxonomy.concept(concept_id).ncert_sections)
        rows = db.execute(
            select(KnowledgeChunk, Source.url)
            .join(Source, Source.source_id == KnowledgeChunk.source_id)
            .where(Source.category == "ncert_textbook", KnowledgeChunk.section.in_(sections))
            .order_by(KnowledgeChunk.page_start, KnowledgeChunk.chunk_id)
        ).all()
        refs: list[dict[str, Any]] = []
        for section in sections:  # first chunk of each section, in taxonomy order
            hit = next((r for r in rows if r[0].section == section), None)
            if hit is not None:
                chunk, url = hit
                refs.append(
                    {
                        "chunk_id": chunk.chunk_id,
                        "source_id": chunk.source_id,
                        "section": chunk.section,
                        "section_title": chunk.section_title,
                        "page_start": chunk.page_start,
                        "page_end": chunk.page_end,
                        "url": url,
                    }
                )
        return refs

    def rebuild(self, db: Session, student_id: str) -> None:
        """Replay this student's evaluations and add any derived rows not stored yet."""
        evals = self._evaluations(db, student_id)
        facts = [
            Fact(
                evaluation_id=str(e.evaluation_id),
                occurred_at=e.occurred_at,
                turn_label=turn_label(e),
                concept_id=e.concept_id,
                verdict=e.verdict,
                reasoning=e.reasoning,
                error_type=e.error_type,
                misconception_code=e.misconception_code,
                confidence=e.self_reported_confidence,
            )
            for e in evals
        ]
        r = replay(facts, self.taxonomy)
        mis = [
            {
                "event_id": uuid.uuid5(_NS, f"mc:{m.evaluation_id}:{m.code}"),
                "student_id": student_id,
                "misconception_code": m.code,
                "status": m.status,
                "previous_status": m.previous_status,
                "rule": m.rule,
                "evaluation_id": uuid.UUID(m.evaluation_id),
                "supporting_evaluation_ids": m.supporting,
                "counter_evaluation_ids": m.counter,
                "occurred_at": m.occurred_at,
            }
            for m in r.misconceptions
        ]
        states = [
            {
                "snapshot_id": uuid.uuid5(_NS, f"st:{s.evaluation_id}:{s.concept_id}"),
                "student_id": student_id,
                "concept_id": s.concept_id,
                "state": s.state,
                "previous_state": s.previous_state,
                "rule": s.rule,
                "evidence_evaluation_ids": s.evidence,
                "counts": s.counts,
                "evaluation_id": uuid.UUID(s.evaluation_id),
                "occurred_at": s.occurred_at,
            }
            for s in r.states
        ]
        refs: dict[str, list[dict[str, Any]]] = {}
        recs = []
        for rec in r.recommendations:
            if rec.concept_id not in refs:
                refs[rec.concept_id] = self._textbook_refs(db, rec.concept_id)
            recs.append(
                {
                    "recommendation_id": uuid.uuid5(_NS, f"rec:{rec.evaluation_id}:{rec.topic}"),
                    "student_id": student_id,
                    "topic": rec.topic,
                    "concept_id": rec.concept_id,
                    "activity": rec.activity,
                    "rule": rec.rule,
                    "rationale": rec.rationale,
                    "task_prompt": rec.task_prompt,
                    "evidence_evaluation_ids": rec.evidence,
                    "textbook_refs": refs[rec.concept_id] if rec.activity == "revisit_concept" else [],
                    "evaluation_id": uuid.UUID(rec.evaluation_id),
                    "occurred_at": rec.occurred_at,
                }
            )
        # Ids are derived from (triggering evaluation, code / concept / topic), so a replay re-creates
        # the same ids and insert-if-absent adds only rows that a new evaluation triggered.
        for model, rows in (
            (MisconceptionEvent, mis),
            (LearningStateSnapshot, states),
            (Recommendation, recs),
        ):
            if rows:
                db.execute(insert(model).values(rows).on_conflict_do_nothing())
        logger.info(
            "learning history rebuilt",
            extra={
                "event": "learning_rebuild",
                "student_id": student_id,
                "evaluations": len(evals),
                "misconception_events": len(mis),
            },
        )

    # ------------------------------------------------------------------ reads
    def _ref(self, e: AnswerEvaluation) -> api.TurnRef:
        return api.TurnRef(
            evaluation_id=e.evaluation_id,
            turn_label=turn_label(e),
            session_id=e.session_id,
            turn_id=e.turn_id,
            message_id=e.message_id,
            verdict=e.verdict,  # type: ignore[arg-type]
            occurred_at=e.occurred_at,
        )

    def evaluation_out(self, e: AnswerEvaluation) -> api.EvaluationOut:
        res = e.result or {}
        return api.EvaluationOut(
            evaluation_id=e.evaluation_id,
            source=e.source,  # type: ignore[arg-type]
            session_id=e.session_id,
            turn_id=e.turn_id,
            message_id=e.message_id,
            turn_label=turn_label(e),
            occurred_at=e.occurred_at,
            concept_id=e.concept_id,
            concept_name=self.taxonomy.concept(e.concept_id).name,
            concept_source=e.concept_source,  # type: ignore[arg-type]
            question=e.question,
            student_answer=e.student_answer,
            self_reported_confidence=e.self_reported_confidence,
            verdict=e.verdict,  # type: ignore[arg-type]
            reasoning=e.reasoning,  # type: ignore[arg-type]
            error_type=e.error_type,
            misconception_code=e.misconception_code,
            uncertainty=e.uncertainty,  # type: ignore[arg-type]
            uncertainty_reason=res.get("uncertainty_reason", ""),
            correct_points=[api.QuotedPointOut(**p) for p in res.get("correct_points", [])],
            incorrect_points=[api.QuotedPointOut(**p) for p in res.get("incorrect_points", [])],
            missing_ideas=res.get("missing_ideas", []),
            follow_up_question=res.get("follow_up_question", ""),
            feedback=res.get("feedback", ""),
            evidence=[api.EvidenceRef(**c) for c in e.evidence],
            numeric_check=e.numeric_check,
            model=(e.diagnostics or {}).get("model"),
            warnings=(e.diagnostics or {}).get("warnings", []),
            evaluator_version=e.evaluator_version,
            created_at=e.created_at,
        )

    def learning_state(self, db: Session, student_id: str) -> api.LearningStateResponse:
        get_student(db, student_id)
        evals = self._evaluations(db, student_id)
        by_id = {str(e.evaluation_id): e for e in evals}

        def refs(ids: list[str]) -> list[api.TurnRef]:
            return [self._ref(by_id[i]) for i in ids if i in by_id]

        def label_of(evaluation_id: uuid.UUID) -> str:
            e = by_id.get(str(evaluation_id))
            return turn_label(e) if e else "earlier evaluator version"

        current_ids = set(by_id)
        snapshots = [
            s
            for s in db.scalars(
                select(LearningStateSnapshot)
                .where(LearningStateSnapshot.student_id == student_id)
                .order_by(LearningStateSnapshot.occurred_at, LearningStateSnapshot.created_at)
            )
            if str(s.evaluation_id) in current_ids
        ]
        concepts: list[api.ConceptStateOut] = []
        per_concept: dict[str, list[LearningStateSnapshot]] = defaultdict(list)
        for s in snapshots:
            per_concept[s.concept_id].append(s)
        for c in self.taxonomy.concepts:
            hist = per_concept.get(c.id)
            if not hist:
                continue
            last = hist[-1]
            concepts.append(
                api.ConceptStateOut(
                    concept_id=c.id,
                    name=c.name,
                    topic=c.topic,
                    ncert_sections=list(c.ncert_sections),
                    state=last.state,  # type: ignore[arg-type]
                    rule=last.rule,
                    counts=last.counts,
                    evidence=refs(last.evidence_evaluation_ids),
                    history=[
                        api.StateHistoryItem(
                            state=h.state,  # type: ignore[arg-type]
                            previous_state=h.previous_state,  # type: ignore[arg-type]
                            rule=h.rule,
                            evaluation_id=h.evaluation_id,
                            turn_label=label_of(h.evaluation_id),
                            occurred_at=h.occurred_at,
                        )
                        for h in hist
                    ],
                )
            )

        events = [
            ev
            for ev in db.scalars(
                select(MisconceptionEvent)
                .where(MisconceptionEvent.student_id == student_id)
                .order_by(MisconceptionEvent.occurred_at, MisconceptionEvent.created_at)
            )
            if str(ev.evaluation_id) in current_ids
        ]
        per_code: dict[str, list[MisconceptionEvent]] = defaultdict(list)
        for ev in events:
            per_code[ev.misconception_code].append(ev)
        misconceptions = []
        for code, hist in per_code.items():
            last = hist[-1]
            m = self.taxonomy.misconception(code)
            misconceptions.append(
                api.MisconceptionOut(
                    code=code,
                    description=m.description,
                    concepts=list(m.concepts),
                    status=last.status,  # type: ignore[arg-type]
                    changed=len({h.status for h in hist}) > 1,
                    supporting=refs(last.supporting_evaluation_ids),
                    counter=refs(last.counter_evaluation_ids),
                    history=[
                        api.MisconceptionHistoryItem(
                            status=h.status,  # type: ignore[arg-type]
                            previous_status=h.previous_status,  # type: ignore[arg-type]
                            rule=h.rule,
                            evaluation_id=h.evaluation_id,
                            turn_label=label_of(h.evaluation_id),
                            occurred_at=h.occurred_at,
                            supporting=refs(h.supporting_evaluation_ids),
                            counter=refs(h.counter_evaluation_ids),
                        )
                        for h in hist
                    ],
                )
            )
        order = {"confirmed": 0, "suspected": 1, "needs_more_evidence": 2, "resolved": 3}
        misconceptions.sort(key=lambda m: (order[m.status], m.code))

        recs_all = [
            r
            for r in db.scalars(
                select(Recommendation)
                .where(Recommendation.student_id == student_id)
                .order_by(Recommendation.occurred_at, Recommendation.created_at)
            )
            if str(r.evaluation_id) in current_ids
        ]
        per_topic: dict[str, list[Recommendation]] = defaultdict(list)
        for r in recs_all:
            per_topic[r.topic].append(r)
        current_topic = self.taxonomy.concept(evals[-1].concept_id).topic if evals else None
        recommendations = []
        for topic in sorted(per_topic, key=lambda t: (t != current_topic, t)):
            hist = per_topic[topic]
            last = hist[-1]
            recommendations.append(
                api.RecommendationOut(
                    topic=topic,
                    concept_id=last.concept_id,
                    concept_name=self.taxonomy.concept(last.concept_id).name,
                    activity=last.activity,  # type: ignore[arg-type]
                    rule=last.rule,
                    rationale=last.rationale,
                    task_prompt=last.task_prompt,
                    evidence=refs(last.evidence_evaluation_ids),
                    textbook_refs=[api.TextbookRef(**t) for t in last.textbook_refs],
                    based_on=label_of(last.evaluation_id),
                    occurred_at=last.occurred_at,
                    previous=[
                        api.PreviousRecommendation(
                            activity=h.activity,  # type: ignore[arg-type]
                            concept_id=h.concept_id,
                            rule=h.rule,
                            turn_label=label_of(h.evaluation_id),
                            occurred_at=h.occurred_at,
                        )
                        for h in hist[:-1]
                    ],
                )
            )

        imported_total = db.scalar(
            select(func.count())
            .select_from(AssessmentInteraction)
            .where(AssessmentInteraction.student_id == student_id)
        )
        imported_done = sum(1 for e in evals if e.source == "imported")
        return api.LearningStateResponse(
            student_id=student_id,
            evaluator_version=self.version,
            taxonomy_version=self.taxonomy.version,
            evaluated_answers=len(evals),
            unevaluated_imported_answers=max(0, (imported_total or 0) - imported_done),
            current_topic=current_topic,
            evaluations=[self.evaluation_out(e) for e in evals],
            concepts=concepts,
            misconceptions=misconceptions,
            recommendations=recommendations,
        )

    def report(self, db: Session, student_id: str) -> api.LearningReport:
        state = self.learning_state(db, student_id)
        evals = self._evaluations(db, student_id)
        by_id = {str(e.evaluation_id): e for e in evals}

        sessions: dict[str, list[AnswerEvaluation]] = defaultdict(list)
        for e in evals:
            sessions[e.session_id].append(e)
        session_rows = {
            s.session_id: s
            for s in db.scalars(select(LearningSession).where(LearningSession.session_id.in_(list(sessions))))
        }
        progression: list[api.SessionProgress] = []
        end_states: list[dict[str, str]] = []
        for sid, es in sorted(sessions.items(), key=lambda kv: kv[1][0].occurred_at):
            end = es[-1].occurred_at
            states_at_end: dict[str, str] = {}
            for c in state.concepts:
                before = [h for h in c.history if h.occurred_at <= end]
                if before:
                    states_at_end[c.concept_id] = before[-1].state
            end_states.append(states_at_end)
            row = session_rows.get(sid)
            number = imported_session_number(sid)
            progression.append(
                api.SessionProgress(
                    session_id=sid,
                    label=f"Session {number:02d}"
                    if number
                    else f"Live session {es[0].occurred_at:%d %b %H:%M}",
                    topic=row.topic if row else None,
                    answers=len(es),
                    verdicts=dict(Counter(e.verdict for e in es)),
                    concept_states=states_at_end,  # type: ignore[arg-type]
                )
            )

        changes: list[api.ReportStatement] = []
        for c in state.concepts:
            moves = [h for h in c.history if h.previous_state and h.previous_state != h.state]
            for h in moves:
                e = by_id.get(str(h.evaluation_id))
                changes.append(
                    api.ReportStatement(
                        text=f"{c.name}: {h.previous_state} → {h.state} after {h.turn_label}. {h.rule}.",
                        evidence=[self._ref(e)] if e else [],
                    )
                )

        def pattern(label: str, keep: Any) -> api.PatternOut:
            chosen = [e for e in evals if keep(e)]
            return api.PatternOut(label=label, count=len(chosen), evidence=[self._ref(e) for e in chosen])

        patterns = [
            pattern("Correct and explained", lambda e: e.verdict == "correct" and e.reasoning == "sound"),
            pattern(
                "Correct result without a reason",
                lambda e: e.verdict == "correct" and e.reasoning == "absent",
            ),
            pattern("Correct result, flawed reasoning", lambda e: e.verdict == "correct_flawed_reasoning"),
            pattern("Partially correct", lambda e: e.verdict == "partially_correct"),
            pattern("Incorrect", lambda e: e.verdict == "incorrect"),
            pattern("Answer showed a misconception", lambda e: e.error_type == "misconception"),
            pattern("Numerical slip", lambda e: e.error_type == "numerical_error"),
            pattern("Too unclear to judge", lambda e: e.verdict == "insufficient_evidence"),
            pattern(
                "High confidence on an incorrect answer (context only)",
                lambda e: e.self_reported_confidence == "high" and e.verdict == "incorrect",
            ),
        ]
        return api.LearningReport(
            student_id=student_id,
            generated_at=datetime.now(UTC),
            evaluator_version=self.version,
            answers_evaluated=len(evals),
            verdicts=dict(Counter(e.verdict for e in evals)),
            progression=progression,
            changes=changes,
            patterns=[p for p in patterns if p.count],
            concepts=state.concepts,
            open_misconceptions=[m for m in state.misconceptions if m.status != "resolved"],
            resolved_misconceptions=[m for m in state.misconceptions if m.status == "resolved"],
            recommendations=state.recommendations,
            limitations=LIMITATIONS,
        )

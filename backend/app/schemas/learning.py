"""API models for Level 2: answer evaluations, learning state, recommendations and the report.

Every value comes from stored evaluations and the rows derived from them; nothing is computed in
the browser. Each conclusion carries the evaluations (and through them the turns and passages)
it rests on.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.schemas.student_interaction import STUDENT_ID_PATTERN

Verdict = Literal[
    "correct", "partially_correct", "incorrect", "correct_flawed_reasoning", "insufficient_evidence"
]
MisconceptionStatus = Literal["suspected", "confirmed", "needs_more_evidence", "resolved"]
ConceptState = Literal["no_evidence", "emerging", "developing", "secure"]
Activity = Literal[
    "revisit_concept",
    "clarifying_question",
    "simpler_question",
    "conceptual_question",
    "numerical_problem",
    "challenge_question",
]


class TurnRef(BaseModel):
    """Where a piece of evidence came from: an imported turn or a live message."""

    evaluation_id: uuid.UUID
    turn_label: str = Field(examples=["S01 t3"])
    session_id: str
    turn_id: int | None
    message_id: uuid.UUID | None
    verdict: Verdict
    occurred_at: datetime


class QuotedPointOut(BaseModel):
    quote: str
    explanation: str
    error_type: str | None = None


class EvidenceRef(BaseModel):
    chunk_id: str
    source_id: str
    title: str
    category: str
    section: str | None
    section_title: str | None
    page_start: int | None
    page_end: int | None
    url: str
    publication_date: str | None
    score: float | None = None


class EvaluationOut(BaseModel):
    evaluation_id: uuid.UUID
    source: Literal["imported", "live"]
    session_id: str
    turn_id: int | None
    message_id: uuid.UUID | None
    turn_label: str
    occurred_at: datetime
    concept_id: str
    concept_name: str
    concept_source: Literal["taxonomy_item", "model"]
    question: str
    student_answer: str
    self_reported_confidence: str | None = Field(description="Context only; never used as evidence")
    verdict: Verdict
    reasoning: Literal["sound", "flawed", "absent"]
    error_type: str
    misconception_code: str | None
    uncertainty: Literal["low", "medium", "high"]
    uncertainty_reason: str
    correct_points: list[QuotedPointOut]
    incorrect_points: list[QuotedPointOut]
    missing_ideas: list[str]
    follow_up_question: str
    feedback: str
    evidence: list[EvidenceRef]
    numeric_check: dict[str, Any]
    model: str | None
    warnings: list[str]
    evaluator_version: str
    created_at: datetime


class StateHistoryItem(BaseModel):
    state: ConceptState
    previous_state: ConceptState | None
    rule: str
    evaluation_id: uuid.UUID
    turn_label: str
    occurred_at: datetime


class ConceptStateOut(BaseModel):
    concept_id: str
    name: str
    topic: str
    ncert_sections: list[str]
    state: ConceptState
    rule: str
    counts: dict[str, int]
    evidence: list[TurnRef]
    history: list[StateHistoryItem]


class MisconceptionHistoryItem(BaseModel):
    status: MisconceptionStatus
    previous_status: MisconceptionStatus | None
    rule: str
    evaluation_id: uuid.UUID
    turn_label: str
    occurred_at: datetime
    supporting: list[TurnRef]
    counter: list[TurnRef]


class MisconceptionOut(BaseModel):
    code: str
    description: str
    concepts: list[str]
    status: MisconceptionStatus
    changed: bool = Field(description="True when the status has changed at least once")
    supporting: list[TurnRef] = Field(description="Answers showing it since it last opened")
    counter: list[TurnRef] = Field(description="Explained correct answers that contradict it")
    history: list[MisconceptionHistoryItem]


class TextbookRef(BaseModel):
    chunk_id: str
    source_id: str
    section: str | None
    section_title: str | None
    page_start: int | None
    page_end: int | None
    url: str


class PreviousRecommendation(BaseModel):
    activity: Activity
    concept_id: str
    rule: str
    turn_label: str
    occurred_at: datetime


class RecommendationOut(BaseModel):
    topic: str
    concept_id: str
    concept_name: str
    activity: Activity
    rule: str
    rationale: str
    task_prompt: str = Field(description="What 'Start this activity' sends to Challenge mode")
    evidence: list[TurnRef]
    textbook_refs: list[TextbookRef]
    based_on: str = Field(description="Turn label of the evaluation that produced it")
    occurred_at: datetime
    previous: list[PreviousRecommendation] = Field(description="Earlier recommendations for this topic")


class LearningStateResponse(BaseModel):
    student_id: str
    evaluator_version: str
    taxonomy_version: int
    evaluated_answers: int
    unevaluated_imported_answers: int = Field(
        description="Dataset answers not evaluated yet (run scripts.process_learning_history)"
    )
    current_topic: str | None
    evaluations: list[EvaluationOut]
    concepts: list[ConceptStateOut]
    misconceptions: list[MisconceptionOut]
    recommendations: list[RecommendationOut]


class EvaluateMessageRequest(BaseModel):
    student_id: str = Field(pattern=STUDENT_ID_PATTERN)


class EvaluateMessageResponse(BaseModel):
    created: bool = Field(description="False when this answer had already been evaluated")
    evaluation: EvaluationOut
    learning_state: LearningStateResponse


class PatternOut(BaseModel):
    label: str
    count: int
    evidence: list[TurnRef]


class SessionProgress(BaseModel):
    session_id: str
    label: str
    topic: str | None
    answers: int
    verdicts: dict[str, int]
    concept_states: dict[str, ConceptState] = Field(
        description="State of each concept at the end of this session"
    )


class ReportStatement(BaseModel):
    text: str
    evidence: list[TurnRef]


class LearningReport(BaseModel):
    student_id: str
    generated_at: datetime
    evaluator_version: str
    answers_evaluated: int
    verdicts: dict[str, int]
    progression: list[SessionProgress]
    changes: list[ReportStatement] = Field(description="How concept states changed across sessions")
    patterns: list[PatternOut]
    concepts: list[ConceptStateOut]
    open_misconceptions: list[MisconceptionOut]
    resolved_misconceptions: list[MisconceptionOut]
    recommendations: list[RecommendationOut]
    limitations: list[str]

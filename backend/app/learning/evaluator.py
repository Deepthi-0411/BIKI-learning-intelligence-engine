"""Student answer evaluation: one structured Gemini call, then deterministic server checks.

Method (README "Adaptive learning intelligence"):

1. **Concept.** A known curriculum item (the ten dataset prompts in ``concepts.yaml``) gives the
   concept directly; any other question is mapped by the model to one taxonomy concept (enum).
2. **Numeric check.** For numeric items the server compares the answer's numbers with the correct
   values (``taxonomy.numeric_check``). This separates a calculation slip from a wrong method.
3. **Evidence.** The question (and, for known items, the concept's key ideas) is embedded and
   searched with the existing hybrid retriever and tau gate; up to four passages go to the model
   as ``<evidence>`` blocks, the same untrusted-data format the tutor uses.
4. **Judgement.** The model returns a verdict, quoted correct and incorrect points with error
   types, missing key ideas, a misconception code, its uncertainty and a follow-up question
   (strict JSON schema, through the existing ``GenerationRouter``: retries, rate limits, fallback).
5. **Server checks** (``check_output``): quotes must be exact substrings of the answer; evidence
   ids must be ones that were sent; a negative verdict needs a quoted error; a misconception code
   needs a quoted misconception; verdict, reasoning and the numeric check must agree; a follow-up
   question is always present when evidence is insufficient or the reasoning is absent.

Self-reported confidence is stored with the evaluation as context and never sent to the model,
so it cannot influence a verdict.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime
from html import escape
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.ingestion.embedder import EmbeddingError
from app.learning.taxonomy import TAXONOMY_PATH, Concept, NumericCheck, Taxonomy, normalise, numeric_check
from app.retrieval.retriever import RetrievedChunk
from app.services.deadline import Deadline, RequestBudget
from app.services.prompt_builder import PROMPTS_DIR, evidence_block, load_template
from app.services.provider_http import ProviderError

logger = logging.getLogger(__name__)

PROMPT_NAME = "evaluate_answer.md"
MAX_EVIDENCE = 4
MAX_EARLIER_TURNS = 4
EVALUATION_MAX_TOKENS = 1536
# One answer request plus one spare for the router's fallback model.
EVALUATION_REQUEST_BUDGET = 2

Verdict = Literal[
    "correct", "partially_correct", "incorrect", "correct_flawed_reasoning", "insufficient_evidence"
]
Reasoning = Literal["sound", "flawed", "absent"]
PointError = Literal["misconception", "careless_wording", "numerical_error", "incomplete", "missing_evidence"]
Uncertainty = Literal["low", "medium", "high"]
VERDICTS: tuple[str, ...] = Verdict.__args__  # type: ignore[attr-defined]
POINT_ERRORS: tuple[str, ...] = PointError.__args__  # type: ignore[attr-defined]
# Evaluation-level error type: the most serious kind among the quoted incorrect points.
ERROR_PRIORITY = ("misconception", "numerical_error", "incomplete", "careless_wording", "missing_evidence")


def evaluator_version(taxonomy: Taxonomy) -> str:
    """Changes whenever the prompt or the taxonomy changes, so a re-run makes new rows, never edits."""
    digest = hashlib.sha256(
        (PROMPTS_DIR / PROMPT_NAME).read_bytes() + TAXONOMY_PATH.read_bytes()
    ).hexdigest()[:10]
    return f"v1-t{taxonomy.version}-{digest}"


def output_schema(taxonomy: Taxonomy) -> dict[str, Any]:
    point = {
        "type": "object",
        "properties": {
            "quote": {"type": "string", "description": "Exact substring of the student's answer"},
            "explanation": {"type": "string"},
        },
        "required": ["quote", "explanation"],
    }
    wrong = {
        "type": "object",
        "properties": {**point["properties"], "error_type": {"type": "string", "enum": list(POINT_ERRORS)}},
        "required": ["quote", "explanation", "error_type"],
    }
    return {
        "type": "object",
        "properties": {
            "concept_id": {"type": "string", "enum": taxonomy.concept_ids},
            "verdict": {"type": "string", "enum": list(VERDICTS)},
            "reasoning": {"type": "string", "enum": ["sound", "flawed", "absent"]},
            "correct_points": {"type": "array", "items": point},
            "incorrect_points": {"type": "array", "items": wrong},
            "missing_ideas": {"type": "array", "items": {"type": "string"}},
            "misconception_code": {"type": "string", "enum": [*taxonomy.codes, "none"]},
            "uncertainty": {"type": "string", "enum": ["low", "medium", "high"]},
            "uncertainty_reason": {"type": "string"},
            "follow_up_question": {"type": "string"},
            "evidence_ids": {"type": "array", "items": {"type": "string"}},
            "feedback": {"type": "string"},
        },
        "required": [
            "concept_id",
            "verdict",
            "reasoning",
            "correct_points",
            "incorrect_points",
            "missing_ideas",
            "misconception_code",
            "uncertainty",
            "uncertainty_reason",
            "follow_up_question",
            "evidence_ids",
            "feedback",
        ],
    }


# ---------------------------------------------------------------------------- model output


class QuotedPoint(BaseModel):
    quote: str
    explanation: str


class QuotedError(QuotedPoint):
    error_type: PointError


class ModelEvaluation(BaseModel):
    """The model's raw judgement, as the schema allows it. Checked by ``check_output``."""

    concept_id: str
    verdict: Verdict
    reasoning: Reasoning
    correct_points: list[QuotedPoint] = Field(default_factory=list)
    incorrect_points: list[QuotedError] = Field(default_factory=list)
    missing_ideas: list[str] = Field(default_factory=list)
    misconception_code: str = "none"
    uncertainty: Uncertainty = "medium"
    uncertainty_reason: str = ""
    follow_up_question: str = ""
    evidence_ids: list[str] = Field(default_factory=list)
    feedback: str = ""


class CheckedEvaluation(BaseModel):
    """What is stored: the model's judgement after every server check."""

    concept_id: str
    concept_source: Literal["taxonomy_item", "model"]
    verdict: Verdict
    reasoning: Reasoning
    error_type: str
    misconception_code: str | None
    uncertainty: Uncertainty
    correct_points: list[QuotedPoint]
    incorrect_points: list[QuotedError]
    missing_ideas: list[str]
    follow_up_question: str
    feedback: str
    uncertainty_reason: str
    evidence: list[dict[str, Any]]
    warnings: list[str]

    def result(self) -> dict[str, Any]:
        return {
            "correct_points": [p.model_dump() for p in self.correct_points],
            "incorrect_points": [p.model_dump() for p in self.incorrect_points],
            "missing_ideas": self.missing_ideas,
            "follow_up_question": self.follow_up_question,
            "feedback": self.feedback,
            "uncertainty_reason": self.uncertainty_reason,
        }


def _evidence_record(c: RetrievedChunk) -> dict[str, Any]:
    return {
        "chunk_id": c.chunk_id,
        "source_id": c.source_id,
        "title": c.title,
        "category": c.category,
        "section": c.section,
        "section_title": c.section_title,
        "page_start": c.page_start,
        "page_end": c.page_end,
        "url": c.url,
        "publication_date": c.publication_date,
        "score": round(c.score, 4),
    }


def check_output(
    raw: ModelEvaluation,
    *,
    answer: str,
    evidence_map: dict[str, RetrievedChunk],
    taxonomy: Taxonomy,
    concept_hint: str | None,
    numeric: NumericCheck,
) -> CheckedEvaluation:
    """Apply the server rules to the model's judgement. Pure: no I/O, so every rule is unit-tested."""
    warnings: list[str] = []
    answer_n = normalise(answer)

    # Concept: a known curriculum item wins; the model's choice is recorded when it differs.
    if concept_hint is not None:
        concept_id, concept_source = concept_hint, "taxonomy_item"
        if raw.concept_id != concept_hint:
            warnings.append(f"model_concept_differs: {raw.concept_id}")
    elif raw.concept_id in taxonomy.concept_ids:
        concept_id, concept_source = raw.concept_id, "model"
    else:  # the enum makes this unreachable for a schema-following model
        raise ValueError(f"unknown concept {raw.concept_id!r}")
    concept = taxonomy.concept(concept_id)

    # Quotes must be the student's own words.
    def quoted(points: list[Any], kind: str) -> list[Any]:
        kept = []
        for p in points:
            q = normalise(p.quote).strip(" .,;:\"'")
            if q and q in answer_n:
                kept.append(p)
            else:
                warnings.append(f"{kind}_quote_not_in_answer: {p.quote[:60]!r}")
        return kept

    correct_points = quoted(raw.correct_points, "correct")
    incorrect_points = quoted(raw.incorrect_points, "incorrect")

    # Evidence ids must be ones that were sent.
    evidence: list[dict[str, Any]] = []
    for eid in dict.fromkeys(raw.evidence_ids):
        chunk = evidence_map.get(eid)
        if chunk is None:
            warnings.append(f"unknown_evidence_id: {eid}")
        else:
            evidence.append(_evidence_record(chunk))

    verdict: str = raw.verdict
    reasoning: str = raw.reasoning
    # Careless wording, and a numerical slip the student corrected (the expected values are in the
    # answer), do not make a right answer wrong; they are still recorded as the error type.
    serious = [
        p
        for p in incorrect_points
        if p.error_type != "careless_wording"
        and not (p.error_type == "numerical_error" and numeric.outcome == "match")
    ]

    # A negative judgement needs the student's words behind it.
    if verdict == "incorrect" and not incorrect_points:
        verdict = "insufficient_evidence"
        warnings.append("incorrect_without_quoted_error: verdict set to insufficient_evidence")
    if verdict == "partially_correct" and not incorrect_points and not raw.missing_ideas:
        verdict = "insufficient_evidence"
        warnings.append("partial_without_quoted_error_or_missing_idea: verdict set to insufficient_evidence")
    if verdict == "correct_flawed_reasoning" and not incorrect_points:
        verdict = "correct"
        reasoning = "absent" if reasoning == "flawed" else reasoning
        warnings.append("flawed_reasoning_without_quote: verdict set to correct")
    # Internal consistency.
    if verdict == "correct" and serious:
        verdict = "partially_correct"
        warnings.append("correct_with_quoted_errors: verdict set to partially_correct")
    if verdict == "correct" and reasoning == "flawed":
        verdict = "correct_flawed_reasoning"
    if verdict == "correct" and numeric.outcome == "mismatch":
        verdict = "partially_correct"
        warnings.append(f"numeric_mismatch: expected {', '.join(numeric.missing)} not found in the answer")

    # A misconception code needs a quoted misconception.
    code: str | None = raw.misconception_code if raw.misconception_code != "none" else None
    if code is not None and code not in taxonomy.codes:
        warnings.append(f"unknown_misconception_code: {code}")
        code = None
    if code is not None and not any(p.error_type == "misconception" for p in incorrect_points):
        warnings.append(f"misconception_without_quoted_evidence: {code} dropped")
        code = None
    if code is not None and verdict == "insufficient_evidence":
        code = None

    kinds = {p.error_type for p in incorrect_points}
    error_type = next((k for k in ERROR_PRIORITY if k in kinds), "none")
    if verdict == "insufficient_evidence" and error_type == "none":
        error_type = "missing_evidence"

    follow_up = raw.follow_up_question.strip()
    if not follow_up and verdict == "insufficient_evidence":
        follow_up = f"Could you say more about {concept.name.lower()}: what is your answer, and why?"
        warnings.append("follow_up_added_by_server")
    elif not follow_up and reasoning == "absent":
        follow_up = f"Can you explain, in your own words, why that is true? ({concept.name})"
        warnings.append("follow_up_added_by_server")

    return CheckedEvaluation(
        concept_id=concept_id,
        concept_source=concept_source,  # type: ignore[arg-type]
        verdict=verdict,  # type: ignore[arg-type]
        reasoning=reasoning,  # type: ignore[arg-type]
        error_type=error_type,
        misconception_code=code,
        uncertainty=raw.uncertainty,
        correct_points=correct_points,
        incorrect_points=incorrect_points,
        missing_ideas=[m.strip() for m in raw.missing_ideas if m.strip()],
        follow_up_question=follow_up,
        feedback=raw.feedback.strip(),
        uncertainty_reason=raw.uncertainty_reason.strip(),
        evidence=evidence,
        warnings=warnings,
    )


# ---------------------------------------------------------------------------- the evaluator


@dataclass(frozen=True)
class AnswerInput:
    student_id: str
    session_id: str
    source: Literal["imported", "live"]
    occurred_at: datetime
    question: str
    answer: str
    turn_id: int | None = None
    message_id: Any = None
    confidence: str | None = None
    earlier_turns: tuple[tuple[str, str], ...] = ()  # (question, answer), oldest first


@dataclass
class EvaluationRun:
    checked: CheckedEvaluation
    numeric: NumericCheck
    diagnostics: dict[str, Any] = field(default_factory=dict)


class EvaluationFailed(Exception):
    def __init__(self, kind: str, message: str, retryable: bool = True) -> None:
        super().__init__(message)
        self.kind = kind
        self.retryable = retryable


def _concept_block(concept: Concept | None, taxonomy: Taxonomy) -> str:
    if concept is None:
        options = "\n".join(f"- {c.id}: {c.name} ({c.topic})" for c in taxonomy.concepts)
        codes = "\n".join(f"- {m.code}: {m.description}" for m in taxonomy.misconceptions)
        return (
            "<concept>choose</concept>\n<concept_options>\n"
            f"{options}\n</concept_options>\n<misconception_codes>\n{codes}\n</misconception_codes>"
        )
    ideas = "\n".join(f"- {i}" for i in concept.key_ideas)
    codes = "\n".join(
        f"- {m.code}: {m.description}" for m in taxonomy.misconceptions if concept.id in m.concepts
    )
    others = ", ".join(c for c in taxonomy.codes if c not in taxonomy.codes_for_concept(concept.id))
    return (
        f'<concept id="{concept.id}" name="{escape(concept.name)}">\nKey ideas:\n{ideas}\n'
        f"Known misconceptions for this concept:\n{codes or '- none listed'}\n"
        f"Other codes you may use: {others}\n</concept>"
    )


def build_contents(
    item: AnswerInput,
    concept: Concept | None,
    taxonomy: Taxonomy,
    numeric: NumericCheck,
    evidence_map: dict[str, RetrievedChunk],
) -> str:
    earlier = "\n".join(
        f"<turn><question>{escape(q)}</question><answer>{escape(a)}</answer></turn>"
        for q, a in item.earlier_turns[-MAX_EARLIER_TURNS:]
    )
    if numeric.outcome == "not_applicable":
        numeric_text = "not_applicable"
    else:
        expected = ", ".join(f"{e.label} = {e.value:g} {e.unit}" for e in numeric.expected)
        numeric_text = f"{numeric.outcome} (expected {expected}; numbers found: {numeric.found or 'none'})"
    parts = [
        _concept_block(concept, taxonomy),
        f"<question>{escape(item.question)}</question>",
        f"<earlier_turns>\n{earlier}\n</earlier_turns>" if earlier else "<earlier_turns></earlier_turns>",
        f"<student_answer>{escape(item.answer)}</student_answer>",
        f"<numeric_check>{numeric_text}</numeric_check>",
        *(evidence_block(eid, c) for eid, c in evidence_map.items()),
    ]
    return "\n\n".join(parts)


class AnswerEvaluator:
    """Evaluates one answer with the tutor's embedder, retriever settings and generation router."""

    def __init__(self, settings: Settings, tutor: Any, taxonomy: Taxonomy) -> None:
        self.settings = settings
        self.tutor = tutor  # TutorService: .embedder, .llm, ._select(db, variants)
        self.taxonomy = taxonomy
        self.version = evaluator_version(taxonomy)
        self.schema = output_schema(taxonomy)

    def _retrieve(
        self, db: Session, queries: list[str], deadline: Deadline, warnings: list[str]
    ) -> dict[str, RetrievedChunk]:
        try:
            vectors = self.tutor.embedder.embed_queries(queries, deadline)
            selection = self.tutor._select(db, list(zip(queries, vectors, strict=True)))
        except EmbeddingError as exc:
            # Judge without passages rather than fail: the verdict is about the student's words.
            warnings.append(f"retrieval_failed: {exc.kind}")
            return {}
        return {f"E{i}": c for i, c in enumerate(selection.kept[:MAX_EVIDENCE], start=1)}

    def evaluate(self, db: Session, item: AnswerInput) -> EvaluationRun:
        started = time.perf_counter()
        deadline = Deadline(
            self.settings.tutor_request_deadline_s, requests=RequestBudget(EVALUATION_REQUEST_BUDGET)
        )
        warnings: list[str] = []
        known = self.taxonomy.item_for(item.question)
        concept = self.taxonomy.concept(known.concept) if known else None
        numeric = numeric_check(known, item.answer)

        queries = [item.question]
        queries.append(f"{concept.name}. {' '.join(concept.key_ideas)}" if concept else item.answer)
        evidence_map = self._retrieve(db, queries, deadline, warnings)

        contents = build_contents(item, concept, self.taxonomy, numeric, evidence_map)
        try:
            gen = self.tutor.llm.generate_json(
                system_instruction=load_template(PROMPT_NAME),
                contents=contents,
                response_json_schema=self.schema,
                deadline=deadline,
                schema_name="answer_evaluation",
                max_completion_tokens=EVALUATION_MAX_TOKENS,
            )
        except ProviderError as exc:
            logger.warning(
                "answer evaluation failed: %s",
                exc.kind,
                extra={"event": "evaluation_failed", "student_id": item.student_id, "kind": exc.kind},
            )
            retryable = exc.kind not in {
                "auth",
                "model_not_found",
                "bad_request",
                "quota_exhausted",
                "not_configured",
            }
            raise EvaluationFailed(exc.kind, str(exc), retryable=retryable) from exc
        try:
            raw = ModelEvaluation.model_validate(json.loads(gen.text))
            checked = check_output(
                raw,
                answer=item.answer,
                evidence_map=evidence_map,
                taxonomy=self.taxonomy,
                concept_hint=known.concept if known else None,
                numeric=numeric,
            )
        except (json.JSONDecodeError, ValidationError, ValueError) as exc:
            raise EvaluationFailed("invalid_output", f"evaluator output failed validation: {exc}") from exc
        checked.warnings[:0] = warnings

        diagnostics = {
            "evaluator_version": self.version,
            "model": gen.model_used,
            "model_requested": gen.model_requested,
            "provider_fallback_reason": gen.provider_fallback_reason,
            "latency_ms": round((time.perf_counter() - started) * 1000, 1),
            "generation_latency_ms": round(gen.latency_ms, 1),
            "attempts": len(gen.attempts),
            "tokens": {
                "input": gen.usage.input_tokens,
                "output": gen.usage.output_tokens,
                "thoughts": gen.usage.thoughts_tokens,
            },
            "retrieval": {
                "queries": len(queries),
                "chunks": [
                    {"chunk_id": c.chunk_id, "score": round(c.score, 4)} for c in evidence_map.values()
                ],
                "tau": self.settings.retrieval_min_score,
            },
            "model_verdict": raw.verdict,
            "warnings": checked.warnings,
        }
        logger.info(
            "answer evaluated: %s / %s",
            checked.concept_id,
            checked.verdict,
            extra={
                "event": "answer_evaluated",
                "student_id": item.student_id,
                "concept_id": checked.concept_id,
                "verdict": checked.verdict,
                "warnings": len(checked.warnings),
            },
        )
        return EvaluationRun(checked=checked, numeric=numeric, diagnostics=diagnostics)

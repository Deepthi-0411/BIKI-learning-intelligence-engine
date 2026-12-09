"""Offline stand-ins for the Level 2 evaluator's model and retriever (mocked tests, not model evidence).

``ScriptedTutor`` has the three things ``AnswerEvaluator`` uses from ``TutorService``: an embedder,
``_select`` and ``llm``. The scripted model answers with a judgement chosen by a function of the
student answer and the concept named in the prompt, so the real evaluator code (prompt building,
JSON parsing, server checks) runs unchanged.
"""

from __future__ import annotations

import html
import json
import re
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import yaml

from app.ingestion.student_dataset_loader import load_dataset
from app.retrieval.retriever import RetrievedChunk
from app.services.generation_types import GenerationResult, Usage
from app.services.provider_http import ProviderError

EXPECTED_PATH = (
    Path(__file__).resolve().parents[1] / "evaluation" / "fixtures" / "level2_dataset_expected.yaml"
)

CHUNK = RetrievedChunk(
    chunk_id="NCERT-9SCI-2026-CH06-s6.4-001",
    source_id="NCERT-9SCI-2026-CH06",
    score=0.81,
    text="An object continues in its state of rest or of uniform motion unless acted upon by a net force.",
    section="6.4",
    section_title="Newton's First Law of Motion",
    page_start=100,
    page_end=100,
    category="ncert_textbook",
    title="Exploration: Textbook of Science for Grade 9 - Chapter 6",
    publisher="NCERT",
    url="https://ncert.nic.in/textbook/pdf/iesc106.pdf",
    publication_date="2026-04",
    chapter="6",
)


def judgement(
    verdict: str,
    reasoning: str = "sound",
    *,
    concept_id: str = "force.first_law_inertia",
    correct: list[tuple[str, str]] | None = None,
    incorrect: list[tuple[str, str, str]] | None = None,
    code: str = "none",
    missing: list[str] | None = None,
    follow_up: str = "",
    evidence_ids: list[str] | None = None,
    uncertainty: str = "low",
) -> dict[str, Any]:
    return {
        "concept_id": concept_id,
        "verdict": verdict,
        "reasoning": reasoning,
        "correct_points": [{"quote": q, "explanation": e} for q, e in (correct or [])],
        "incorrect_points": [
            {"quote": q, "explanation": e, "error_type": t} for q, e, t in (incorrect or [])
        ],
        "missing_ideas": missing or [],
        "misconception_code": code,
        "uncertainty": uncertainty,
        "uncertainty_reason": "",
        "follow_up_question": follow_up,
        "evidence_ids": evidence_ids if evidence_ids is not None else ["E1"],
        "feedback": "Scripted judgement.",
    }


def answer_in(contents: str) -> str:
    match = re.search(r"<student_answer>(.*?)</student_answer>", contents, re.S)
    return html.unescape(match.group(1)) if match else ""


def concept_in(contents: str) -> str | None:
    match = re.search(r'<concept id="([^"]+)"', contents)
    return match.group(1) if match else None


class ScriptedLLM:
    model = "scripted-model"

    def __init__(self, decide: Callable[[str, str | None], dict[str, Any]]) -> None:
        self.decide = decide
        self.calls: list[str] = []
        self.fail_with: ProviderError | None = None

    def generate_json(self, **kwargs: Any) -> GenerationResult:
        self.calls.append(kwargs["contents"])
        if self.fail_with is not None:
            raise self.fail_with
        contents = kwargs["contents"]
        out = self.decide(answer_in(contents), concept_in(contents))
        return GenerationResult(
            text=json.dumps(out),
            model_requested=self.model,
            model_used=self.model,
            model_version=None,
            response_id=None,
            finish_reason="STOP",
            usage=Usage(100, 50, 0),
            latency_ms=5.0,
            attempts=[],
        )


class ScriptedTutor:
    def __init__(self, decide: Callable[[str, str | None], dict[str, Any]]) -> None:
        self.llm = ScriptedLLM(decide)
        self.embedder = SimpleNamespace(
            embed_queries=lambda queries, deadline=None: [[0.1] * 768 for _ in queries]
        )

    def _select(self, db: Any, variants: Any) -> Any:
        return SimpleNamespace(kept=[CHUNK])


def expected_outcomes() -> dict[str, list[str]]:
    """student_response -> [verdict, reasoning, error, code] from the developer-authored fixture."""
    exp = yaml.safe_load(EXPECTED_PATH.read_text(encoding="utf-8"))["answers"]
    out: dict[str, list[str]] = {}
    for r in load_dataset().interactions:
        key = f"S{r.session_id[-2:]} t{r.turn_id}"
        out[r.student_response] = exp[r.student_id][key]
    return out


def dataset_decider() -> Callable[[str, str | None], dict[str, Any]]:
    """A scripted 'model' that judges each dataset answer as the expected-outcomes fixture says."""
    table = expected_outcomes()

    def decide(answer: str, concept: str | None) -> dict[str, Any]:
        verdict, reasoning, error, code = table[answer]
        concept_id = concept or "force.first_law_inertia"
        if verdict == "insufficient_evidence":
            return judgement(verdict, reasoning, concept_id=concept_id, evidence_ids=[])
        if error == "none":
            return judgement(
                verdict, reasoning, concept_id=concept_id, correct=[(answer, "Matches the key idea.")]
            )
        return judgement(
            verdict,
            reasoning,
            concept_id=concept_id,
            incorrect=[(answer, "Scripted error.", error)],
            code=code,
        )

    return decide

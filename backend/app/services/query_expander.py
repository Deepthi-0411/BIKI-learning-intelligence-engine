"""Concept query for everyday-language questions (retrieval only).

"Why do passengers lurch forward when a bus stops suddenly?" shares no words, and little meaning
in embedding space, with the passages that explain it (inertia, Newton's first law): the best
cosine similarity is below tau and the bus passages that do match are about acceleration. One small
Gemini call (JSON, one attempt) names the textbook concepts behind the question; that concept query
is searched next to the student's words (vector and full-text) and must pass the same tau gate.

* Used only when the student's own words retrieve weakly (best cosine below
  ``RETRIEVAL_EXPANSION_BELOW``) and no conversation rewrite already formed the query.
* Out-of-scope questions (``in_scope: false``) get no concept query, so a question about Ohm's
  law is not stretched into motion vocabulary.
* Any failure (provider error, deadline, invalid output) means no concept query: retrieval goes on
  with the student's words alone and the reason is recorded. Nothing is guessed.
* The concept query only chooses which stored chunks are searched; it adds no evidence and no
  citations, and the answer is still generated from the student's own words.
"""

from __future__ import annotations

import json
import logging
import time

from app.core.config import Settings
from app.schemas.tutor import ExpansionDiagnostics
from app.services.deadline import Deadline
from app.services.generation_router import GenerationProvider
from app.services.prompt_builder import EXPANSION_SCHEMA, escape, load_template
from app.services.provider_http import ProviderError

logger = logging.getLogger(__name__)
MAX_QUERY_CHARS = 200
MAX_QUESTION_CHARS = 1000


def build_expansion_prompt(question: str) -> tuple[str, str]:
    contents = f"<question>\n{escape(question[:MAX_QUESTION_CHARS])}\n</question>"
    return load_template("query_expand.md"), contents


class QueryExpander:
    def __init__(self, settings: Settings, llm: GenerationProvider) -> None:
        self.settings = settings
        self.llm = llm

    def expand(self, question: str, best_score: float | None, deadline: Deadline) -> ExpansionDiagnostics:
        started = time.perf_counter()
        trigger = self.settings.retrieval_expansion_below
        base = {"trigger_below": trigger, "best_score_before": best_score}

        def done(**fields: object) -> ExpansionDiagnostics:
            result = ExpansionDiagnostics(
                **base,  # type: ignore[arg-type]
                latency_ms=round((time.perf_counter() - started) * 1000, 1),
                **fields,  # type: ignore[arg-type]
            )
            logger.info(
                "query expansion %s",
                result.method,
                extra={
                    "event": "query_expansion",
                    "method": result.method,
                    "reason": result.reason,
                    "attempts": result.attempts,
                    "latency_ms": result.latency_ms,
                },
            )
            return result

        if not deadline.requests.allows_helper():
            return done(method="failed", reason="request_budget")  # keep a request for the answer
        budget = deadline.child(self.settings.rewrite_budget_s)
        system, contents = build_expansion_prompt(question)
        try:
            gen = self.llm.generate_json(
                system_instruction=system,
                contents=contents,
                response_json_schema=dict(EXPANSION_SCHEMA),
                deadline=budget,
                schema_name="concept_query",
                max_attempts=1,
                max_completion_tokens=512,
                thinking_level=self.settings.gemini_helper_thinking_level,
            )
        except ProviderError as exc:
            return done(
                method="failed",
                reason=f"provider_error: {exc.kind}",
                attempts=len(exc.attempts),
                model_used=exc.model_used,
                attempt_log=[a.as_dict() for a in exc.attempts],
            )
        meta = {
            "attempts": len(gen.attempts),
            "model_used": gen.model_used,
            "input_tokens": gen.usage.input_tokens,
            "output_tokens": gen.usage.output_tokens,
            "attempt_log": [a.as_dict() for a in gen.attempts],
        }
        try:
            data = json.loads(gen.text)
        except json.JSONDecodeError:
            return done(method="failed", reason="invalid_output: not JSON", **meta)
        in_scope = data.get("in_scope") if isinstance(data, dict) else None
        query = data.get("query") if isinstance(data, dict) else None
        if not isinstance(in_scope, bool) or not isinstance(query, str):
            return done(method="failed", reason="invalid_output: schema mismatch", **meta)
        query = " ".join(query.split())
        if not in_scope:
            return done(method="out_of_scope", **meta)
        if not query:
            return done(method="failed", reason="invalid_output: empty query", **meta)
        if len(query) > MAX_QUERY_CHARS:
            return done(method="failed", reason="invalid_output: query too long", **meta)
        return done(method="expanded", query=query, **meta)

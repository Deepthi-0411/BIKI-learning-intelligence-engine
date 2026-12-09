"""Turn a follow-up message into a standalone retrieval query (architecture §4 step 5).

"How can it work without air?" after a turn about rockets must retrieve rocket-propulsion
evidence, not generic "air" chunks. With history, one small Gemini call (JSON) returns either
``self_contained`` (use the message as it is) or a rewritten query. The answer itself is still
generated from the student's original words.

* No history: no call (``not_needed``).
* The call gets ``REWRITE_BUDGET_S`` of the request deadline, so at most one attempt; any failure
  (provider error, deadline, invalid or empty output) falls back to the previous student turn +
  the new message (``fallback``, with the reason). Nothing is ever guessed silently.
* The rewriter's query is used only for retrieval; it can add no evidence and no citations.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Sequence

from app.core.config import Settings
from app.schemas.tutor import RewriteDiagnostics
from app.services.deadline import Deadline
from app.services.generation_router import GenerationProvider
from app.services.prompt_builder import REWRITE_SCHEMA, Turn, build_rewrite_prompt
from app.services.provider_http import ProviderError

logger = logging.getLogger(__name__)
MAX_QUERY_CHARS = 300


class QueryRewriter:
    def __init__(self, settings: Settings, llm: GenerationProvider) -> None:
        self.settings = settings
        self.llm = llm

    def rewrite(self, question: str, history: Sequence[Turn], deadline: Deadline) -> RewriteDiagnostics:
        if not history:
            return RewriteDiagnostics(method="not_needed", original=question, query=question)
        previous = next((t.text for t in reversed(history) if t.role == "student"), "")
        fallback_query = f"{previous} {question}".strip()[: MAX_QUERY_CHARS * 2]
        started = time.perf_counter()

        def fallback(reason: str, **extra: object) -> RewriteDiagnostics:
            result = RewriteDiagnostics(
                method="fallback",
                original=question,
                query=fallback_query,
                fallback_reason=reason,
                latency_ms=round((time.perf_counter() - started) * 1000, 1),
                **extra,  # type: ignore[arg-type]
            )
            self._log(result)
            return result

        if not deadline.requests.allows_helper():
            # The turn's request budget would leave the answer nothing: use the fallback query.
            return fallback("request_budget")
        budget = deadline.child(self.settings.rewrite_budget_s)
        system, contents = build_rewrite_prompt(question, history)
        try:
            gen = self.llm.generate_json(
                system_instruction=system,
                contents=contents,
                response_json_schema=dict(REWRITE_SCHEMA),
                deadline=budget,
                schema_name="retrieval_query",
                max_attempts=1,
                max_completion_tokens=512,
                thinking_level=self.settings.gemini_helper_thinking_level,
            )
        except ProviderError as exc:
            return fallback(
                f"provider_error: {exc.kind}", attempts=len(exc.attempts), model_used=exc.model_used
            )

        usage = {"input_tokens": gen.usage.input_tokens, "output_tokens": gen.usage.output_tokens}
        meta = {"attempts": len(gen.attempts), "model_used": gen.model_used, **usage}
        try:
            data = json.loads(gen.text)
        except json.JSONDecodeError:
            return fallback("invalid_output: not JSON", **meta)
        query = data.get("query") if isinstance(data, dict) else None
        self_contained = data.get("self_contained") if isinstance(data, dict) else None
        if not isinstance(self_contained, bool) or not isinstance(query, str):
            return fallback("invalid_output: schema mismatch", **meta)
        query = " ".join(query.split())
        if not self_contained and not query:
            return fallback("invalid_output: empty query", **meta)
        if len(query) > MAX_QUERY_CHARS:
            return fallback("invalid_output: query too long", **meta)
        result = RewriteDiagnostics(
            method="self_contained" if self_contained else "rewritten",
            original=question,
            query=question if self_contained else query,
            latency_ms=round((time.perf_counter() - started) * 1000, 1),
            **meta,  # type: ignore[arg-type]
        )
        self._log(result)
        return result

    def _log(self, r: RewriteDiagnostics) -> None:
        logger.info(
            "query rewrite %s",
            r.method,
            extra={
                "event": "query_rewrite",
                "method": r.method,
                "fallback_reason": r.fallback_reason,
                "attempts": r.attempts,
                "latency_ms": r.latency_ms,
            },
        )

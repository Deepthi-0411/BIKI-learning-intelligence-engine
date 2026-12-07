"""One grounded tutor answer: retrieve -> gate on tau -> prompt -> generate -> validate.

Single turn in M5. ``history`` is accepted so M6 can add session context without changing this
pipeline; query rewriting and persistence also arrive in M6.

Guarantees, whatever the model returns:

* ``answered`` is only possible when at least one chunk scored >= tau; otherwise the status is
  forced to ``insufficient_evidence`` and the model's text is not shown.
* Citations are resolved from this request's evidence map only; anything else is removed.
* A provider failure gives ``provider_error`` and an invalid output (after one repair attempt)
  gives ``invalid_output``. Neither shows model text.
* Every diagnostic value is measured or taken from the API response; missing values are null.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence

from sqlalchemy.orm import Session

from app.core.config import Settings
from app.ingestion.embedder import EmbeddingError, GeminiEmbedder
from app.retrieval.retriever import RetrievedChunk, search
from app.schemas.tutor import (
    LLM_OUTPUT_JSON_SCHEMA,
    EvidenceItem,
    Mode,
    RetrievalDiagnostics,
    TokenCounts,
    TutorAnswer,
    TutorDiagnostics,
    TutorLLMOutput,
)
from app.services.citation_validator import validate_citations
from app.services.gemini_client import GeminiClient, GenerationResult, ProviderError, Usage
from app.services.prompt_builder import Turn, build_prompt, build_repair_prompt, prompt_version
from app.services.response_validator import parse_output

logger = logging.getLogger(__name__)

EXCERPT_CHARS = 300
MESSAGES = {
    "provider_error": "The tutor model is busy or unavailable right now, so this question was not "
    "answered. Please try again in a moment.",
    "invalid_output": "The tutor's reply could not be checked, so it is not shown. Please try again.",
    "insufficient_evidence": "I couldn't find anything in the textbook chapters or the supporting "
    "sources that answers this, so I won't guess. Try asking about motion, forces or Newton's laws.",
}


class TutorService:
    def __init__(self, settings: Settings, embedder: GeminiEmbedder, llm: GeminiClient) -> None:
        self.settings = settings
        self.embedder = embedder
        self.llm = llm

    def answer(
        self, db: Session, question: str, mode: Mode = "learn", history: Sequence[Turn] = ()
    ) -> TutorAnswer:
        started = time.perf_counter()
        latency: dict[str, float | None] = {
            "embedding": None,
            "retrieval": None,
            "generation": None,
            "repair": None,
            "total": None,
        }
        usage = Usage()
        warnings: list[str] = []
        retrieval = RetrievalDiagnostics(
            query=question,
            top_k=self.settings.retrieval_top_k,
            threshold=self.settings.retrieval_min_score,
            best_score=None,
            candidates=0,
            kept=0,
            grounded=False,
        )

        def finish(
            status: str,
            *,
            output: TutorLLMOutput | None = None,
            evidence: dict[str, RetrievedChunk] | None = None,
            calls: Sequence[GenerationResult] = (),
            error: ProviderError | None = None,
            repair_attempted: bool = False,
        ) -> TutorAnswer:
            latency["total"] = round((time.perf_counter() - started) * 1000, 1)
            evidence = evidence or {}
            answer_text = MESSAGES.get(status, "")
            citations = []
            premise = connection = None
            if output is not None and status not in ("provider_error", "invalid_output"):
                check = validate_citations(output, evidence)
                warnings.extend(check.warnings)
                citations = check.citations
                premise, connection = check.premise_correction, check.contemporary_connection
                if status != "insufficient_evidence" or retrieval.grounded:
                    answer_text = check.answer
                # A Challenge-mode question that withholds the answer states no facts to cite.
                guiding_question = mode == "challenge" and output.awaiting_student_attempt
                if status == "answered" and not citations and not guiding_question:
                    warnings.append("answer_without_valid_citations")
            cited = {c.evidence_id for c in citations}
            attempts = [a for c in calls for a in c.attempts] + (error.attempts if error else [])
            logical_calls = len(calls) + (1 if error and error.attempts else 0)
            last = calls[-1] if calls else None
            result = TutorAnswer(
                mode=mode,
                status=status,  # type: ignore[arg-type]
                answer=answer_text,
                premise_correction=premise if citations else None,
                clarification_question=output.clarification_question if output else None,
                contemporary_connection=connection if citations else None,
                hint_level=output.hint_level if output else 0,
                awaiting_student_attempt=output.awaiting_student_attempt if output else False,
                citations=citations,
                evidence=[
                    EvidenceItem(
                        evidence_id=eid,
                        chunk_id=c.chunk_id,
                        source_id=c.source_id,
                        category=c.category,
                        score=round(c.score, 4),
                        excerpt=c.text[:EXCERPT_CHARS],
                        cited=eid in cited,
                    )
                    for eid, c in evidence.items()
                ],
                diagnostics=TutorDiagnostics(
                    model_requested=self.llm.model,
                    model_used=(error.model_used if error else None) or (last.model_used if last else None),
                    fallback_used=any(c.fallback_used for c in calls)
                    or bool(error and error.model_used and error.model_used != self.llm.model),
                    model_version=last.model_version if last else None,
                    response_id=last.response_id if last and not error else None,
                    http_status=attempts[-1].status if attempts else None,
                    attempts=len(attempts),
                    attempt_log=[a.as_dict() for a in attempts],
                    server_timing=next(
                        (a.server_timing for a in reversed(attempts) if a.server_timing), None
                    ),
                    error_category=error.kind if error else None,
                    retry_after_s=error.retry_after_s if error else None,
                    embedding_model=self.embedder.model,
                    latency_ms=latency,
                    tokens=TokenCounts(
                        input=usage.input_tokens, output=usage.output_tokens, thoughts=usage.thoughts_tokens
                    ),
                    retrieval=retrieval,
                    prompt_version=prompt_version(),
                    repair_attempted=repair_attempted,
                    retries=max(0, len(attempts) - logical_calls),
                    provider_error=f"{error.kind}: {error}" if error else None,
                    finish_reason=last.finish_reason if last else None,
                    warnings=warnings,
                ),
            )
            logger.info(
                "tutor answer",
                extra={
                    "event": "tutor_answer",
                    "mode": mode,
                    "status": status,
                    "kept": retrieval.kept,
                    "best_score": retrieval.best_score,
                    "latency_ms": latency["total"],
                    "model_used": result.diagnostics.model_used,
                    "attempts": len(attempts),
                    "error_category": error.kind if error else None,
                    "warnings": warnings,
                },
            )
            return result

        # 1. Retrieve
        t = time.perf_counter()
        try:
            query_vector = self.embedder.embed_query(question)
        except EmbeddingError as exc:
            warnings.append("embedding_failed")
            return finish("provider_error", error=ProviderError("unavailable", f"embedding failed: {exc}"))
        latency["embedding"] = round((time.perf_counter() - t) * 1000, 1)
        t = time.perf_counter()
        found = search(
            db,
            query_vector,
            embedding_model=self.embedder.model,
            embedding_dim=self.embedder.dimensions,
            top_k=self.settings.retrieval_top_k,
        )
        latency["retrieval"] = round((time.perf_counter() - t) * 1000, 1)
        kept = [c for c in found.chunks if c.score >= self.settings.retrieval_min_score]
        retrieval.candidates = len(found.chunks)
        retrieval.best_score = round(found.chunks[0].score, 4) if found.chunks else None
        retrieval.kept = len(kept)
        retrieval.grounded = bool(kept)

        # 2. Generate
        prompt = build_prompt(mode, question, kept, history)
        try:
            gen = self.llm.generate_json(
                system_instruction=prompt.system_instruction,
                contents=prompt.contents,
                response_json_schema=LLM_OUTPUT_JSON_SCHEMA,
            )
        except ProviderError as exc:
            return finish("provider_error", evidence=prompt.evidence, error=exc)
        usage = usage.add(gen.usage)
        latency["generation"] = round(gen.latency_ms, 1)

        # 3. Validate, with one format repair
        parsed = parse_output(gen.text)
        repair_attempted = False
        if parsed.output is None:
            repair_attempted = True
            warnings.append(f"format_repair: {parsed.error}")
            system, contents = build_repair_prompt(gen.text, parsed.error or "")
            try:
                repaired = self.llm.generate_json(
                    system_instruction=system, contents=contents, response_json_schema=LLM_OUTPUT_JSON_SCHEMA
                )
            except ProviderError as exc:
                return finish(
                    "provider_error", evidence=prompt.evidence, calls=[gen], error=exc, repair_attempted=True
                )
            usage = usage.add(repaired.usage)
            latency["repair"] = round(repaired.latency_ms, 1)
            parsed = parse_output(repaired.text)
            if parsed.output is None:
                warnings.append(f"repair_failed: {parsed.error}")
                return finish(
                    "invalid_output", evidence=prompt.evidence, calls=[gen, repaired], repair_attempted=True
                )

        calls = [gen, repaired] if repair_attempted else [gen]
        output = parsed.output
        status = output.status
        if status == "answered" and not retrieval.grounded:
            warnings.append("ungrounded_answer_blocked")
            status = "insufficient_evidence"
        return finish(
            status, output=output, evidence=prompt.evidence, calls=calls, repair_attempted=repair_attempted
        )

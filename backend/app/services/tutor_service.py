"""One grounded tutor answer: retrieve -> gate on tau -> prompt -> generate -> validate.

One turn. Session history, the rewritten retrieval query and the shared request deadline are
supplied by ``ConversationService`` (M6); called without them it answers a single question.

Guarantees, whatever the model returns:

* ``answered`` is only possible when at least one chunk scored >= tau; otherwise the status is
  forced to ``insufficient_evidence`` and the model's text is not shown.
* Citations are resolved from this request's evidence map only; anything else is removed.
* A provider failure gives ``provider_error`` and an invalid output (after one repair attempt)
  gives ``invalid_output``. Neither shows model text.
* One time budget (``TUTOR_REQUEST_DEADLINE_S``) covers embedding, generation and the repair.
  Each call fits its attempts into what is left; when too little is left a call is not started
  (``deadline_exceeded``) and the repair is skipped (``invalid_output``). Only the failing call
  is retried, never the whole pipeline.
* Every diagnostic value is measured or taken from the API response; missing values are null.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta

from sqlalchemy.orm import Session

from app.core.config import Settings
from app.ingestion.embedder import CohereEmbedder, EmbedCallInfo, EmbeddingError
from app.retrieval.retriever import EvidenceSelection, FusionConfig, RetrievedChunk, select_evidence
from app.schemas.tutor import (
    LLM_OUTPUT_JSON_SCHEMA,
    EmbeddingDiagnostics,
    EvidenceItem,
    Mode,
    RequestCounts,
    RetrievalDiagnostics,
    RewriteDiagnostics,
    TokenCounts,
    TutorAnswer,
    TutorDiagnostics,
    TutorLLMOutput,
)
from app.services.citation_validator import validate_citations
from app.services.deadline import Deadline
from app.services.generation_router import GenerationProvider
from app.services.groq_client import GenerationResult, Usage
from app.services.prompt_builder import Turn, build_prompt, build_repair_prompt, prompt_version
from app.services.provider_http import ProviderError
from app.services.query_expander import QueryExpander
from app.services.response_validator import parse_output

logger = logging.getLogger(__name__)

EXCERPT_CHARS = 300
MESSAGES = {
    "provider_error": "The tutor model is busy or unavailable right now, so this question was not "
    "answered. Please try again in a moment.",
    "invalid_output": "The tutor's reply could not be checked, so it is not shown. Please try again.",
    "out_of_scope": "That question is outside what I can help with here: Class 9 physics, motion and "
    "force and Newton's laws of motion (NCERT), with NASA and ISRO examples. Try asking about one of those.",
    "insufficient_evidence": "I couldn't find anything in the textbook chapters or the supporting "
    "sources that answers this, so I won't guess. Try asking about motion, forces or Newton's laws.",
}


class TutorService:
    def __init__(self, settings: Settings, embedder: CohereEmbedder, llm: GenerationProvider) -> None:
        self.settings = settings
        self.embedder = embedder
        self.llm = llm
        self.expander = QueryExpander(settings, llm)
        self.fusion = FusionConfig(
            candidates=settings.retrieval_candidates,
            rrf_k=settings.retrieval_rrf_k,
            vector_weight=settings.retrieval_vector_weight,
            fts_weight=settings.retrieval_fts_weight,
            use_fts=settings.retrieval_hybrid,
        )

    def _select(self, db: Session, variants: Sequence[tuple[str, Sequence[float]]]) -> EvidenceSelection:
        return select_evidence(
            db,
            variants,
            embedding_model=self.embedder.model,
            embedding_dim=self.embedder.dimensions,
            config=self.fusion,
            min_score=self.settings.retrieval_min_score,
            top_k=self.settings.retrieval_top_k,
            min_primary=self.settings.retrieval_min_primary,
        )

    def _generate_on(self, provider: str | None = None, **arguments: object) -> GenerationResult:
        """Pin repairs to the provider that produced the output when using the router."""
        direct = getattr(self.llm, "generate_json_on", None)
        if provider is not None and callable(direct):
            return direct(provider, **arguments)
        return self.llm.generate_json(**arguments)  # type: ignore[arg-type]

    def _alternate_after_repair(
        self, failed_provider: str, *, request_deadline: Deadline, **arguments: object
    ) -> tuple[GenerationResult | None, ProviderError | None]:
        """After one failed repair, try the other configured provider once, within the deadline."""
        alternate = getattr(self.llm, "alternate_provider", None)
        direct = getattr(self.llm, "generate_json_on", None)
        provider = alternate(failed_provider) if callable(alternate) else None
        if not provider or not callable(direct) or not request_deadline.can_start_attempt():
            return None, None
        try:
            result = direct(provider, **arguments)
        except ProviderError as error:
            error.provider_fallback_reason = "repair_failed"
            return None, error
        result.provider_fallback_reason = "repair_failed"
        result.model_requested = self.llm.model
        return result, None

    def _should_expand(
        self, rewrite: RewriteDiagnostics | None, own_best: float | None, own_kept: int | None = None
    ) -> bool:
        """Only a first or self-contained question whose own words retrieve weakly: a low best
        score, or too few chunks past tau to explain anything (``retrieval_expansion_min_kept``)."""
        # An empty candidate set is also weak evidence: let the scope check distinguish an
        # unsupported topic from an in-scope question whose wording needs a concept query.
        weak = own_best is None or own_best < self.settings.retrieval_expansion_below or (
            own_kept is not None and own_kept < self.settings.retrieval_expansion_min_kept
        )
        return (
            self.settings.retrieval_expansion
            and (rewrite is None or rewrite.method in ("not_needed", "self_contained"))
            and weak
        )

    def answer(
        self,
        db: Session,
        question: str,
        mode: Mode = "learn",
        history: Sequence[Turn] = (),
        *,
        retrieval_query: str | None = None,
        deadline: Deadline | None = None,
        rewrite: RewriteDiagnostics | None = None,
    ) -> TutorAnswer:
        """``question`` goes to the model; ``retrieval_query`` (default: the question) is embedded."""
        started = time.perf_counter()
        deadline = deadline or Deadline(self.settings.tutor_request_deadline_s)
        query = retrieval_query or question
        failed_stage: list[str] = []  # set once, read by finish()
        latency: dict[str, float | None] = {
            "embedding": None,
            "retrieval": None,
            "expansion": None,
            "generation": None,
            "repair": None,
            "total": None,
        }
        usage = Usage()
        warnings: list[str] = []
        embed_calls: list[EmbedCallInfo] = []  # one per embedding request of this answer
        retrieval = RetrievalDiagnostics(
            query=query,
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
            failed: Sequence[ProviderError] = (),
            repair_attempted: bool = False,
        ) -> TutorAnswer:
            latency["total"] = round((time.perf_counter() - started) * 1000, 1)
            evidence = evidence or {}
            embed_info = embed_calls or [self.embedder.last_call]
            answer_text = MESSAGES.get(status, "")
            citations = []
            premise = connection = clarification = None
            if output is not None and status not in ("provider_error", "invalid_output"):
                check = validate_citations(output, evidence)
                warnings.extend(check.warnings)
                citations = check.citations
                premise, connection = check.premise_correction, check.contemporary_connection
                clarification = check.clarification_question
                if status != "insufficient_evidence" or retrieval.grounded:
                    answer_text = check.answer
                # A Challenge-mode question that withholds the answer states no facts to cite.
                guiding_question = mode == "challenge" and output.awaiting_student_attempt
                if status == "answered" and not citations and not guiding_question:
                    warnings.append("answer_without_valid_citations")
            cited = {c.evidence_id for c in citations}
            # In order: rejected calls (repaired), successful calls, the call that failed last.
            prior_failures = [f for f in failed if f is not error]
            attempts = (
                [a for f in prior_failures for a in f.attempts]
                + [a for c in calls for a in c.attempts]
                + (error.attempts if error else [])
            )
            logical_calls = len(prior_failures) + len(calls) + (1 if error and error.attempts else 0)
            coded = error or (prior_failures[-1] if prior_failures else None)
            last = calls[-1] if calls else None
            primary_provider = getattr(self.llm, "primary_provider", "groq")
            fallback_configured = bool(getattr(self.llm, "fallback_configured", False))
            provider = (
                getattr(error, "provider", None)
                if error is not None
                else getattr(last, "provider", primary_provider)
            ) or primary_provider
            fallback_reason = (
                getattr(error, "provider_fallback_reason", None)
                if error is not None
                else getattr(last, "provider_fallback_reason", None)
            )
            retry_after = error.retry_after_s if error else None
            if status == "provider_error" and error is not None:
                retryable: bool | None = error.kind in TRANSIENT_ERRORS or retry_after is not None
            else:
                retryable = True if status == "invalid_output" else None
            counts = RequestCounts(
                embedding=sum(c.attempts for c in embed_info),
                rewrite=rewrite.attempts if rewrite else 0,
                expansion=retrieval.expansion.attempts if retrieval.expansion else 0,
                answer=len(attempts),
                generation=0,
            )
            counts.generation = counts.rewrite + counts.expansion + counts.answer
            result = TutorAnswer(
                mode=mode,
                status=status,  # type: ignore[arg-type]
                answer=answer_text,
                premise_correction=premise if citations else None,
                clarification_question=clarification,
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
                    model_version=last.model_version if last else None,
                    response_id=last.response_id if last and not error else None,
                    request_id=last.request_id if last and not error else None,
                    http_status=attempts[-1].status if attempts else None,
                    attempts=len(attempts),
                    attempt_log=[a.as_dict() for a in attempts],
                    server_timing=next(
                        (a.server_timing for a in reversed(attempts) if a.server_timing), None
                    ),
                    error_category=error.kind if error else None,
                    failed_stage=(failed_stage[0] if failed_stage else "generation") if error else None,  # type: ignore[arg-type]
                    retry_after_s=retry_after,
                    retry_at=(
                        datetime.now(UTC) + timedelta(seconds=retry_after)
                        if retry_after is not None
                        else None
                    ),
                    retryable=retryable,
                    provider=provider,
                    provider_fallback=(
                        "used"
                        if fallback_reason and fallback_reason != "not_configured"
                        else ("not_used" if fallback_configured else "not_configured")
                    ),
                    provider_fallback_reason=fallback_reason,
                    generation_sent=bool(attempts),
                    requests=counts,
                    embedding_model=self.embedder.model,
                    embedding=EmbeddingDiagnostics(
                        model=self.embedder.model,
                        cache_hit=all(c.cache_hit for c in embed_info),
                        attempts=sum(c.attempts for c in embed_info),
                        error_category=embed_info[-1].error_category,
                        status_code=embed_info[-1].status_code,
                        breaker_state=self.embedder.breaker.state,
                    ),
                    rewrite=rewrite,
                    history_turns=len(history),
                    deadline_s=self.settings.tutor_request_deadline_s,
                    latency_ms=latency,
                    tokens=TokenCounts(
                        input=usage.input_tokens, output=usage.output_tokens, thoughts=usage.thoughts_tokens
                    ),
                    retrieval=retrieval,
                    prompt_version=prompt_version(),
                    repair_attempted=repair_attempted,
                    retries=max(0, len(attempts) - logical_calls),
                    retry_wait_s=round(sum(a.waited_s or 0 for a in attempts), 3),
                    provider_error=f"{error.kind}: {error}" if error else None,
                    error_code=coded.error_code if coded else None,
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
                    "failed_stage": failed_stage[0] if failed_stage else None,
                    "embedding_attempts": sum(c.attempts for c in embed_info),
                    "generation_requests": counts.generation,
                    "expansion": retrieval.expansion.method if retrieval.expansion else None,
                    "embedding_breaker": self.embedder.breaker.state,
                    "warnings": warnings,
                },
            )
            return result

        # 1. Retrieve
        # With a rewritten query, the student's own words are searched too (one batched embedding
        # request). Each query is searched by cosine similarity and full-text search (fused by
        # reciprocal rank), gated on tau by its own cosine, and the kept lists are interleaved by
        # rank, not merged by raw score: the rewrite carries the conversation's topic and usually
        # scores higher, so a global top-k would push out what the message itself names ("ISRO").
        queries = [query] if query == question else [query, question]
        retrieval.queries = queries
        t = time.perf_counter()
        try:
            query_vectors = self.embedder.embed_queries(queries, deadline)
        except EmbeddingError as exc:
            warnings.append("embedding_failed")
            failed_stage.append("embedding")
            error = ProviderError(exc.kind, f"embedding failed: {exc}", exc.status_code, exc.retry_after_s)  # type: ignore[arg-type]
            return finish("provider_error", error=error)
        embed_calls.append(self.embedder.last_call)
        latency["embedding"] = round((time.perf_counter() - t) * 1000, 1)
        t = time.perf_counter()
        variants = list(zip(queries, query_vectors, strict=True))
        selection = self._select(db, variants)
        latency["retrieval"] = round((time.perf_counter() - t) * 1000, 1)

        # 1b. Concept query: the student's own words (the last query) match weakly and no rewrite
        # formed the query, e.g. an everyday description of inertia. One small call, then the same
        # hybrid search and tau gate for the concept query; a failure only means it is not used.
        own_best = selection.best_score(len(queries) - 1)
        own_kept = len(selection.results[-1].kept(self.settings.retrieval_min_score))
        if self._should_expand(rewrite, own_best, own_kept):
            expansion = self.expander.expand(question, own_best, deadline)
            retrieval.expansion = expansion
            latency["expansion"] = expansion.latency_ms
            if expansion.method == "expanded" and expansion.query:
                t = time.perf_counter()
                try:
                    concept_vector = self.embedder.embed_query(expansion.query, deadline)
                except EmbeddingError:
                    warnings.append("expansion_embedding_failed")
                    concept_vector = None
                embed_calls.append(self.embedder.last_call)
                latency["embedding"] = round(
                    (latency["embedding"] or 0) + (time.perf_counter() - t) * 1000, 1
                )
                if concept_vector is not None:
                    t = time.perf_counter()
                    variants.append((expansion.query, concept_vector))
                    retrieval.queries = [*queries, expansion.query]
                    selection = self._select(db, variants)
                    latency["retrieval"] = round(
                        (latency["retrieval"] or 0) + (time.perf_counter() - t) * 1000, 1
                    )
            elif expansion.method == "failed":
                warnings.append(f"expansion_failed: {expansion.reason}")

        kept = selection.kept
        best = selection.best_score()
        retrieval.method = "hybrid" if self.fusion.use_fts and self.fusion.fts_weight > 0 else "vector"
        retrieval.candidates = selection.candidates
        retrieval.fts_candidates = selection.fts_candidates
        retrieval.gated_out = selection.gated_out
        retrieval.best_score = round(best, 4) if best is not None else None
        retrieval.chunks = selection.details
        retrieval.kept = len(kept)
        retrieval.grounded = bool(kept)

        # 2. Generate. With no evidence past tau the model could only refuse, so no request is sent:
        # the server refuses (out_of_scope when the concept query judged the question outside the
        # knowledge base, otherwise insufficient_evidence).
        prompt = build_prompt(mode, question, kept, history)
        if not kept and not self.settings.generate_without_evidence:
            judged_out = retrieval.expansion is not None and retrieval.expansion.method == "out_of_scope"
            warnings.append("generation_skipped: no evidence passed the threshold")
            return finish("out_of_scope" if judged_out else "insufficient_evidence", evidence={})
        rejected: list[ProviderError] = []  # a structured-output rejection that was repaired
        repair_errors: list[ProviderError] = []
        repair_attempted = False
        try:
            gen = self.llm.generate_json(
                system_instruction=prompt.system_instruction,
                contents=prompt.contents,
                response_json_schema=LLM_OUTPUT_JSON_SCHEMA,
                deadline=deadline,
                schema_name="tutor_output",
            )
        except ProviderError as exc:
            if not is_schema_rejection(exc):
                failed_stage.append("generation")
                if exc.kind == "rate_limited" and not exc.attempts:
                    warnings.append("generation_not_sent: rate_limit_cooldown")
                return finish("provider_error", evidence=prompt.evidence, error=exc)
            # Groq rejected the model's own output (HTTP 400 json_validate_failed): the request
            # was fine, the generation did not match the schema. One controlled repair, below.
            warnings.append(f"generation_rejected: {exc.error_code} ({exc.status_code})")
            rejected.append(exc)
            latency["generation"] = round(sum(a.latency_ms or 0 for a in exc.attempts), 1)
        if rejected:
            exc = rejected[0]
            if not deadline.can_start_attempt():
                warnings.append("repair_skipped: request deadline")
                return finish("invalid_output", evidence=prompt.evidence, failed=rejected)
            repair_attempted = True
            if exc.failed_generation:
                warnings.append("schema_repair: failed_generation")
                system, contents = build_repair_prompt(
                    exc.failed_generation,
                    f"{exc.error_code}: {exc.error_message or 'schema validation failed'}",
                )
            else:  # Groq returned no failed output to repair: generate once more
                warnings.append("schema_repair: regenerate")
                system, contents = prompt.system_instruction, prompt.contents
            repair_provider = getattr(exc, "provider", None)
            try:
                gen = self._generate_on(
                    repair_provider,
                    system_instruction=system,
                    contents=contents,
                    response_json_schema=LLM_OUTPUT_JSON_SCHEMA,
                    deadline=deadline,
                    schema_name="tutor_output",
                )
            except ProviderError as exc2:
                failed_stage.append("generation")
                repair_errors.append(exc2)
                fallback_gen, fallback_error = self._alternate_after_repair(
                    getattr(exc2, "provider", None) or repair_provider or "groq",
                    request_deadline=deadline,
                    system_instruction=system,
                    contents=contents,
                    response_json_schema=LLM_OUTPUT_JSON_SCHEMA,
                    deadline=deadline,
                    schema_name="tutor_output",
                )
                if fallback_gen is None:
                    error = fallback_error or exc2
                    status = "invalid_output" if is_schema_rejection(error) else "provider_error"
                    return finish(
                        status,
                        evidence=prompt.evidence,
                        error=error,
                        failed=[*rejected, *repair_errors],
                        repair_attempted=True,
                    )
                gen = fallback_gen
            latency["repair"] = round(gen.latency_ms, 1)
        else:
            latency["generation"] = round(gen.latency_ms, 1)
        usage = usage.add(gen.usage)

        # 3. Validate, with one format repair (not a second one after a schema repair)
        parsed = parse_output(gen.text)
        repaired: GenerationResult | None = None
        repair_calls: list[GenerationResult] = []
        if parsed.output is None:
            warnings.append(f"format_repair: {parsed.error}")
            if repair_attempted:
                warnings.append("repair_failed: output still invalid after the schema repair")
                if gen.provider_fallback_reason != "repair_failed":
                    fallback_system, fallback_contents = build_repair_prompt(gen.text, parsed.error or "")
                    fallback_gen, fallback_error = self._alternate_after_repair(
                        gen.provider,
                        request_deadline=deadline,
                        system_instruction=fallback_system,
                        contents=fallback_contents,
                        response_json_schema=LLM_OUTPUT_JSON_SCHEMA,
                        deadline=deadline,
                        schema_name="tutor_output",
                    )
                    if fallback_gen is not None:
                        usage = usage.add(fallback_gen.usage)
                        repaired = fallback_gen
                        repair_calls.append(fallback_gen)
                        parsed = parse_output(repaired.text)
                        if parsed.output is None:
                            return finish(
                                "invalid_output",
                                evidence=prompt.evidence,
                                calls=[gen, *repair_calls],
                                failed=[*rejected, *repair_errors],
                                repair_attempted=True,
                            )
                    elif fallback_error is not None:
                        return finish(
                            "provider_error",
                            evidence=prompt.evidence,
                            calls=[gen],
                            error=fallback_error,
                            failed=[*rejected, *repair_errors],
                            repair_attempted=True,
                        )
                if parsed.output is None:
                    return finish(
                        "invalid_output",
                        evidence=prompt.evidence,
                        calls=[gen],
                        failed=[*rejected, *repair_errors],
                        repair_attempted=True,
                    )
            if not deadline.can_start_attempt():
                warnings.append("repair_skipped: request deadline")
                return finish("invalid_output", evidence=prompt.evidence, calls=[gen])
            repair_attempted = True
            system, contents = build_repair_prompt(gen.text, parsed.error or "")
            repair_provider = gen.provider
            try:
                repaired = self._generate_on(
                    repair_provider,
                    system_instruction=system,
                    contents=contents,
                    response_json_schema=LLM_OUTPUT_JSON_SCHEMA,
                    deadline=deadline,
                    schema_name="tutor_output",
                )
            except ProviderError as exc:
                failed_stage.append("generation")
                repair_errors.append(exc)
                repaired, fallback_error = self._alternate_after_repair(
                    getattr(exc, "provider", None) or repair_provider,
                    request_deadline=deadline,
                    system_instruction=system,
                    contents=contents,
                    response_json_schema=LLM_OUTPUT_JSON_SCHEMA,
                    deadline=deadline,
                    schema_name="tutor_output",
                )
                if repaired is None:
                    error = fallback_error or exc
                    status = "invalid_output" if is_schema_rejection(error) else "provider_error"
                    return finish(
                        status,
                        evidence=prompt.evidence,
                        calls=[gen],
                        error=error,
                        failed=repair_errors,
                        repair_attempted=True,
                    )
            usage = usage.add(repaired.usage)
            repair_calls.append(repaired)
            latency["repair"] = round(repaired.latency_ms, 1)
            parsed = parse_output(repaired.text)
            if parsed.output is None:
                warnings.append(f"repair_failed: {parsed.error}")
                if repaired.provider_fallback_reason != "repair_failed":
                    fallback_system, fallback_contents = build_repair_prompt(
                        repaired.text, parsed.error or ""
                    )
                    fallback_gen, fallback_error = self._alternate_after_repair(
                        repaired.provider,
                        request_deadline=deadline,
                        system_instruction=fallback_system,
                        contents=fallback_contents,
                        response_json_schema=LLM_OUTPUT_JSON_SCHEMA,
                        deadline=deadline,
                        schema_name="tutor_output",
                    )
                    if fallback_gen is not None:
                        repaired = fallback_gen
                        repair_calls.append(fallback_gen)
                        usage = usage.add(repaired.usage)
                        parsed = parse_output(repaired.text)
                    elif fallback_error is not None:
                        return finish(
                            "provider_error",
                            evidence=prompt.evidence,
                            calls=[gen, *repair_calls],
                            error=fallback_error,
                            failed=repair_errors,
                            repair_attempted=True,
                        )
                if parsed.output is None:
                    return finish(
                        "invalid_output",
                        evidence=prompt.evidence,
                        calls=[gen, *repair_calls],
                        failed=repair_errors,
                        repair_attempted=True,
                    )

        calls = [gen, *repair_calls]
        output = parsed.output
        status = output.status
        if status == "answered" and not retrieval.grounded:
            warnings.append("ungrounded_answer_blocked")
            status = "insufficient_evidence"
        return finish(
            status,
            output=output,
            evidence=prompt.evidence,
            calls=calls,
            failed=[*rejected, *repair_errors],
            repair_attempted=repair_attempted,
        )


# Error kinds that a later resend of the same message can get past.
TRANSIENT_ERRORS = frozenset(
    {"timeout", "unavailable", "server_error", "rate_limited", "deadline_exceeded", "circuit_open", "empty"}
)

# Groq answers HTTP 400 with this code when the model's output does not match the requested JSON
# schema (structured outputs). The request itself was valid, so one repair is reasonable; every
# other 400 is a malformed request and is never retried.
SCHEMA_REJECTION_CODES = frozenset({"json_validate_failed"})


def is_schema_rejection(error: ProviderError) -> bool:
    return error.status_code == 400 and error.error_code in SCHEMA_REJECTION_CODES

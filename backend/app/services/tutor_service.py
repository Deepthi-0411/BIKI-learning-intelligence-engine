"""One grounded tutor answer: retrieve -> gate on tau -> prompt -> generate -> validate.

One turn. Session history, the rewritten retrieval query and the shared request deadline are
supplied by ``ConversationService`` (M6); called without them it answers a single question.

Guarantees, whatever the model returns:

* ``answered`` is only possible when at least one chunk scored >= tau; otherwise the status is
  forced to ``insufficient_evidence`` and the model's text is not shown.
* Citations are resolved from this request's evidence map only; anything else is removed.
* A provider failure (after the fallback model, when configured) gives ``provider_error`` and an
  invalid output (after one repair attempt)
  gives ``invalid_output``. Neither shows model text.
* One time budget (``TUTOR_REQUEST_DEADLINE_S``) covers embedding, generation and the repair.
  Each call fits its attempts into what is left; when too little is left a call is not started
  (``deadline_exceeded``) and the repair is skipped (``invalid_output``). Only the failing call
  is retried, never the whole pipeline.
* One request budget (``TUTOR_MAX_GENERATION_REQUESTS``) caps the Gemini generation requests of
  the turn, retries, fallback and repair included; a helper call (rewrite, concept query) only
  runs when it leaves the answer a request, and a retry, fallback or repair is not started once
  the budget is spent (``repair_skipped: request budget``).
* Every diagnostic value is measured or taken from the API response; missing values are null.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta

from sqlalchemy.orm import Session

from app.core.config import Settings
from app.ingestion.embedder import EmbedCallInfo, EmbeddingError, GeminiEmbedder
from app.retrieval.retriever import (
    PRIMARY_CATEGORY,
    EvidenceSelection,
    FusionConfig,
    RetrievedChunk,
    select_evidence,
)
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
from app.services.deadline import Deadline, RequestBudget
from app.services.generation_router import GenerationProvider
from app.services.generation_types import GenerationResult, Usage
from app.services.grounding_check import check_grounding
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
# Instead of the two refusals above, when the message answers BIKI's open Challenge question.
ATTEMPT_NOT_CHECKED = (
    "I couldn't find the textbook passage I need to check that answer, so I won't guess whether it is "
    "right. Tell me the rule or idea you used, or ask for a hint."
)
REFUSALS = frozenset({"out_of_scope", "insufficient_evidence", "clarification_needed"})


def honest_hint_level(
    mode: str, output: TutorLLMOutput | None, history: Sequence[Turn], max_hints: int, warnings: list[str]
) -> int:
    """The hint count shown to the student: at most one more than the previous Challenge turn's.

    The model sometimes jumped the count (live: 3 after two exchanges, so a correct answer looked
    like "hints used up"). A new question starts from 0; the count never exceeds the limit.
    """
    if output is None or mode != "challenge":
        return 0
    previous = next((t for t in reversed(history) if t.role == "tutor"), None)
    open_question = (
        previous is not None and previous.mode == "challenge" and bool(previous.awaiting_student_attempt)
    )
    base = (previous.hint_level or 0) if open_question and previous is not None else 0
    level = min(output.hint_level, base + 1, max_hints)
    if level != output.hint_level:
        warnings.append(f"hint_level_adjusted: {output.hint_level} -> {level}")
    return level


def closed_without_correct_attempt(
    mode: str, output: TutorLLMOutput | None, history: Sequence[Turn], answer: str
) -> bool:
    """A Challenge question was open and this reply closes it without a "Correct." verdict.

    BIKI never gives the answer away (D44): a question closes only after a correct attempt. The
    text cannot be un-sent, so this is a warning in the diagnostics that makes a reveal measurable.
    """
    if output is None or mode != "challenge" or output.awaiting_student_attempt:
        return False
    previous = next((t for t in reversed(history) if t.role == "tutor"), None)
    was_open = (
        previous is not None and previous.mode == "challenge" and bool(previous.awaiting_student_attempt)
    )
    return was_open and not answer.lstrip().lower().startswith("**correct")


class TutorService:
    def __init__(self, settings: Settings, embedder: GeminiEmbedder, llm: GenerationProvider) -> None:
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

    def _generate_on(self, model: str | None = None, **arguments: object) -> GenerationResult:
        """Pin a repair to the model that produced the output when the router is used."""
        direct = getattr(self.llm, "generate_json_on", None)
        if model is not None and callable(direct):
            return direct(model, **arguments)
        return self.llm.generate_json(**arguments)  # type: ignore[arg-type]

    def _alternate_after_repair(
        self, failed_model: str | None, *, request_deadline: Deadline, **arguments: object
    ) -> tuple[GenerationResult | None, ProviderError | None]:
        """After one failed repair, try the other configured Gemini model once, within the deadline."""
        alternate = getattr(self.llm, "alternate_model", None)
        direct = getattr(self.llm, "generate_json_on", None)
        model = alternate(failed_model) if callable(alternate) else None
        if (
            not model
            or not callable(direct)
            or not request_deadline.can_start_attempt()
            or request_deadline.requests.exhausted()
        ):
            return None, None
        try:
            result = direct(model, **arguments)
        except ProviderError as error:
            error.provider_fallback_reason = "repair_failed"
            return None, error
        result.provider_fallback_reason = "repair_failed"
        return result, None

    def new_deadline(self) -> Deadline:
        """The time and request budget of one turn (``TUTOR_REQUEST_DEADLINE_S``,
        ``TUTOR_MAX_GENERATION_REQUESTS``), shared by its rewrite, concept query and answer."""
        return Deadline(
            self.settings.tutor_request_deadline_s,
            requests=RequestBudget(self.settings.tutor_max_generation_requests),
        )

    def _should_expand(
        self,
        rewrite: RewriteDiagnostics | None,
        own_best: float | None,
        own_kept: int | None = None,
        own_primary_best: float | None = None,
    ) -> bool:
        """Only a question no rewrite formed (first, self-contained, or the rewrite fell back) whose
        own words retrieve weakly: a low best
        score, too few chunks past tau to explain anything (``retrieval_expansion_min_kept``), or
        no strong textbook match (``retrieval_expansion_primary_below``; ``own_primary_best`` is
        the best NCERT cosine, ``None`` when it was not measured)."""
        # An empty candidate set is also weak evidence: let the scope check distinguish an
        # unsupported topic from an in-scope question whose wording needs a concept query.
        weak = (
            own_best is None
            or own_best < self.settings.retrieval_expansion_below
            or (own_kept is not None and own_kept < self.settings.retrieval_expansion_min_kept)
            or (
                own_primary_best is not None
                and own_primary_best < self.settings.retrieval_expansion_primary_below
            )
        )
        return (
            self.settings.retrieval_expansion
            # A fallback query (previous message + this one, after a failed rewrite) is mechanical,
            # not the model's reading of the question: the student's own words still decide
            # (answer_quality_20261208T153941Z Q2: the rewrite timed out, the fallback pulled in
            # third-law evidence and the bus question was refused for lack of the first law).
            and (rewrite is None or rewrite.method in ("not_needed", "self_contained", "fallback"))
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
        force_expand: bool = False,
    ) -> TutorAnswer:
        """``question`` goes to the model; ``retrieval_query`` (default: the question) is embedded."""
        started = time.perf_counter()
        deadline = deadline or self.new_deadline()
        query = retrieval_query or question
        # The message answers BIKI's open Challenge question; ``query`` is that question (D52).
        answering = rewrite is not None and rewrite.method == "open_question"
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
            if answering and output is None and status in REFUSALS:
                answer_text = ATTEMPT_NOT_CHECKED
            # A refusal does not close the question: the student's next message still answers it.
            still_open = answering and status in REFUSALS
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
                if status == "answered":
                    warnings.extend(
                        check_grounding(
                            mode=mode,
                            answer=check.answer,
                            connection=connection,
                            citations=citations,
                            evidence=evidence,
                            awaiting_student_attempt=output.awaiting_student_attempt,
                        )
                    )
            cited = {c.evidence_id for c in citations}
            # In order: failed repair calls, successful calls, the call that failed last.
            prior_failures = [f for f in failed if f is not error]
            attempts = (
                [a for f in prior_failures for a in f.attempts]
                + [a for c in calls for a in c.attempts]
                + (error.attempts if error else [])
            )
            logical_calls = len(prior_failures) + len(calls) + (1 if error and error.attempts else 0)
            coded = error or (prior_failures[-1] if prior_failures else None)
            last = calls[-1] if calls else None
            primary_provider = getattr(self.llm, "primary_provider", "gemini")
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
            if (
                deadline.requests.exhausted()
                and status in ("provider_error", "invalid_output")
                and "request_budget_exhausted" not in warnings
            ):
                warnings.append("request_budget_exhausted")
            if not still_open and closed_without_correct_attempt(mode, output, history, answer_text):
                warnings.append("challenge_closed_without_correct_attempt")
            hint_level = honest_hint_level(mode, output, history, self.settings.challenge_max_hints, warnings)
            if still_open:
                hint_level = history[-1].hint_level or 0
            result = TutorAnswer(
                mode=mode,
                status=status,  # type: ignore[arg-type]
                answer=answer_text,
                premise_correction=premise if citations else None,
                clarification_question=clarification,
                contemporary_connection=connection if citations else None,
                hint_level=hint_level,
                awaiting_student_attempt=still_open or (output.awaiting_student_attempt if output else False),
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
                    model_requested=self.llm.model,  # the configured primary; model_used shows who answered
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
                    request_budget=deadline.requests.limit,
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
        own_primary = [
            f.chunk.score for f in selection.results[-1].fused if f.chunk.category == PRIMARY_CATEGORY
        ]
        own_primary_best = max(own_primary) if own_primary else -1.0  # no NCERT candidate at all
        # An attempt's own words are weak by nature ("500 m/s"), so for an attempt the open question
        # decides: a concept query runs only when that found nothing, and it is about the question.
        weak = self._should_expand(rewrite, own_best, own_kept, own_primary_best) or (
            answering and not selection.kept and self.settings.retrieval_expansion
        )
        if (force_expand and self.settings.retrieval_expansion) or weak:
            expansion = self.expander.expand(query if answering else question, own_best, deadline)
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
            elif expansion.reason == "request_budget":
                warnings.append("expansion_skipped: request budget")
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
        prompt = build_prompt(mode, question, kept, history, max_hints=self.settings.challenge_max_hints)
        if not kept and not self.settings.generate_without_evidence:
            judged_out = (
                not answering  # an answer to BIKI's own question is never off-topic
                and retrieval.expansion is not None
                and retrieval.expansion.method == "out_of_scope"
            )
            warnings.append("generation_skipped: no evidence passed the threshold")
            return finish("out_of_scope" if judged_out else "insufficient_evidence", evidence={})
        repair_errors: list[ProviderError] = []
        repair_attempted = False
        schema = {
            "response_json_schema": LLM_OUTPUT_JSON_SCHEMA,
            "deadline": deadline,
            "schema_name": "tutor_output",
        }
        try:
            gen = self.llm.generate_json(
                system_instruction=prompt.system_instruction, contents=prompt.contents, **schema
            )
        except ProviderError as exc:
            failed_stage.append("generation")
            if exc.kind in NOT_SENT_DEFAULT_CODES and not exc.attempts:
                warnings.append(f"generation_not_sent: {exc.error_code or NOT_SENT_DEFAULT_CODES[exc.kind]}")
            return finish("provider_error", evidence=prompt.evidence, error=exc)
        latency["generation"] = round(gen.latency_ms, 1)
        usage = usage.add(gen.usage)

        # 3. Validate, with one format repair on the model that produced the output; if the repair
        # itself fails, the other configured Gemini model gets one attempt (deadline permitting).
        parsed = parse_output(gen.text)
        repaired: GenerationResult | None = None
        repair_calls: list[GenerationResult] = []
        if parsed.output is None:
            warnings.append(f"format_repair: {parsed.error}")
            if not deadline.can_start_attempt():
                warnings.append("repair_skipped: request deadline")
                return finish("invalid_output", evidence=prompt.evidence, calls=[gen])
            if deadline.requests.exhausted():
                warnings.append("repair_skipped: request budget")
                return finish("invalid_output", evidence=prompt.evidence, calls=[gen])
            repair_attempted = True
            system, contents = build_repair_prompt(gen.text, parsed.error or "")
            try:
                repaired = self._generate_on(
                    gen.model_requested, system_instruction=system, contents=contents, **schema
                )
            except ProviderError as exc:
                failed_stage.append("generation")
                repair_errors.append(exc)
                repaired, fallback_error = self._alternate_after_repair(
                    exc.model_requested or gen.model_requested,
                    request_deadline=deadline,
                    system_instruction=system,
                    contents=contents,
                    **schema,
                )
                if repaired is None:
                    return finish(
                        "provider_error",
                        evidence=prompt.evidence,
                        calls=[gen],
                        error=fallback_error or exc,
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
                        repaired.model_requested,
                        request_deadline=deadline,
                        system_instruction=fallback_system,
                        contents=fallback_contents,
                        **schema,
                    )
                    if fallback_gen is not None:
                        repaired = fallback_gen
                        repair_calls.append(fallback_gen)
                        usage = usage.add(fallback_gen.usage)
                        parsed = parse_output(fallback_gen.text)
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
        first = finish(
            status,
            output=output,
            evidence=prompt.evidence,
            calls=calls,
            failed=repair_errors,
            repair_attempted=repair_attempted,
        )

        # 4. Second chance (D48). The model refused although evidence passed tau and no concept query
        # was tried: the student's everyday words found passages near the topic but not the one that
        # explains it (live 2026-12-09: "A passenger standing inside a moving bus falls forward ..."
        # retrieved 6.6, 6.5 and 6.3 at 0.686, just above the 0.68 expansion trigger, but not 6.4,
        # Newton's first law, and was refused). One concept query in textbook terms, the same search
        # and one more answer; the refusal stands if the retry does not answer.
        if (
            status == "insufficient_evidence"
            and retrieval.grounded
            and retrieval.expansion is None
            and not force_expand
            and self.settings.retrieval_expansion
            # as for the first concept query: a rewritten follow-up already is the model's reading
            and (
                rewrite is None
                or rewrite.method in ("not_needed", "self_contained", "fallback", "open_question")
            )
            and deadline.can_start_attempt()
            and deadline.requests.allows_helper()
        ):
            second = self.answer(
                db,
                question,
                mode,
                history,
                retrieval_query=retrieval_query,
                deadline=deadline,
                rewrite=rewrite,
                force_expand=True,
            )
            if second.status == "answered":
                d, f = second.diagnostics, first.diagnostics
                d.warnings.insert(0, "second_chance_after_refusal: concept query retried")
                d.tokens.input = (d.tokens.input or 0) + (f.tokens.input or 0)
                d.tokens.output = (d.tokens.output or 0) + (f.tokens.output or 0)
                d.requests.answer += f.requests.answer
                d.requests.generation += f.requests.answer
                d.latency_ms["total"] = round((time.perf_counter() - started) * 1000, 1)
                return second
            first.diagnostics.warnings.append(f"second_chance_failed: {second.status}")
        return first


# Error kinds that a later resend of the same message can get past (a resend is a new turn with a
# new time and request budget).
TRANSIENT_ERRORS = frozenset(
    {
        "timeout",
        "unavailable",
        "server_error",
        "rate_limited",
        "deadline_exceeded",
        "request_budget_exhausted",
        "circuit_open",
        "empty",
    }
)
# A generation refused locally (nothing sent): the warning's code when the error carries none.
NOT_SENT_DEFAULT_CODES = {
    "rate_limited": "rate_limit_cooldown",
    "quota_exhausted": "quota_cooldown",
    "request_budget_exhausted": "turn_request_budget",
}

"""Ask the tutor one question through the configured generation provider and Cohere retrieval.

Usage (from backend/):
    uv run python -m scripts.ask "Why does a rocket move forward?"
    uv run python -m scripts.ask "Explain inertia" --mode challenge
    uv run python -m scripts.ask "..." --json          # the full TutorAnswer as JSON

Single turn, nothing is stored. Exit codes: 0 a response was produced (any tutor status,
including provider_error) · 2 configuration error.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import Settings
from app.database.session import build_engine, build_session_factory
from app.ingestion.embedder import CohereEmbedder, EmbeddingError
from app.retrieval.retriever import EmbeddingConfigMismatch
from app.schemas.tutor import TutorAnswer
from app.services.gemini_provider import GeminiClient
from app.services.generation_router import GenerationProvider, GenerationRouter
from app.services.groq_client import GroqClient
from app.services.openai_client import OpenAIClient
from app.services.provider_http import ProviderError
from app.services.tutor_service import TutorService


def render(a: TutorAnswer) -> str:
    d = a.diagnostics
    lines = [f"status: {a.status}   mode: {a.mode}", "", a.answer]
    if a.mode == "challenge":
        lines += ["", f"hint level {a.hint_level}, awaiting student attempt: {a.awaiting_student_attempt}"]
    if a.premise_correction:
        lines += ["", f"premise correction: {a.premise_correction}"]
    if a.clarification_question:
        lines += ["", f"clarification: {a.clarification_question}"]
    if a.contemporary_connection:
        lines += ["", f"real-world connection: {a.contemporary_connection}"]
    if a.citations:
        lines += ["", "citations:"]
        for c in a.citations:
            where = f"section {c.section}" if c.category == "ncert_textbook" else c.section_title
            pages = (
                f", p. {c.page_start}" + (f"-{c.page_end}" if c.page_end not in (None, c.page_start) else "")
                if c.page_start
                else ""
            )
            lines.append(
                f"  [{c.evidence_id}] {c.title} ({c.publisher}), {where}{pages} | {c.chunk_id} | {c.claim}"
            )
    lines += [
        "",
        f"evidence kept {d.retrieval.kept}/{d.retrieval.candidates} "
        f"(best {d.retrieval.best_score}, tau {d.retrieval.threshold})",
        f"model requested {d.model_requested}, used {d.model_used} (reported version {d.model_version}"
        f"{', FALLBACK' if d.fallback_used else ''}), response {d.response_id}",
        f"http {d.http_status}, attempts {d.attempts}, retries {d.retries}, finish {d.finish_reason}, "
        f"repair {d.repair_attempted}, server-timing {d.server_timing}",
        f"embedding {d.embedding.model if d.embedding else d.embedding_model}: "
        f"cache hit {d.embedding.cache_hit if d.embedding else None}, "
        f"attempts {d.embedding.attempts if d.embedding else None}, "
        f"breaker {d.embedding.breaker_state if d.embedding else None} | deadline {d.deadline_s} s"
        + (f" | FAILED at {d.failed_stage}: {d.error_category}" if d.failed_stage else ""),
        f"tokens in {d.tokens.input} out {d.tokens.output} thoughts {d.tokens.thoughts} "
        f"| latency ms {d.latency_ms}",
        f"prompt {d.prompt_version} | warnings {d.warnings}"
        + (f" | provider error {d.provider_error}" if d.provider_error else ""),
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None, out: Callable[[str], None] = print) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("question")
    parser.add_argument("--mode", choices=["learn", "challenge", "research"], default="learn")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    settings = Settings()
    try:
        providers: dict[str, GenerationProvider] = {}
        if settings.groq_api_key is not None:
            providers["groq"] = GroqClient(settings)
        if settings.openai_key_configured:
            providers["openai"] = OpenAIClient(settings)
        if settings.gemini_key_configured:
            providers["gemini"] = GeminiClient(settings)
        service = TutorService(settings, CohereEmbedder(settings), GenerationRouter(settings, providers))
    except (EmbeddingError, ProviderError) as exc:
        out(f"CONFIG ERROR: {exc}")
        return 2
    engine = build_engine(settings)
    try:
        with build_session_factory(engine)() as db:
            answer = service.answer(db, args.question, args.mode)
    except EmbeddingConfigMismatch as exc:
        out(f"CONFIG ERROR: {exc}")
        return 2
    finally:
        engine.dispose()
    out(answer.model_dump_json(indent=2) if args.json else render(answer))
    return 0


if __name__ == "__main__":
    sys.exit(main())

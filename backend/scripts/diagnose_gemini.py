"""Isolated live diagnostic of Gemini generation models (one controlled request per stage).

Usage (from backend/):
    uv run python -m scripts.diagnose_gemini                       # GEMINI_MODEL and GEMINI_CANDIDATE_MODEL
    uv run python -m scripts.diagnose_gemini --models gemini-3.5-flash-lite
    uv run python -m scripts.diagnose_gemini --stages minimal structured streaming

Every model gets the same API key, SDK, endpoint and prompts. Stages are independent, so a
failure in one never hides or causes a result in another:

1. minimal     plain text generation, tiny fixed prompt
2. structured  JSON output with response_json_schema, fixed evidence snippet
3. streaming   generate_content_stream, time to first chunk
4. rag         the application pipeline (retrieval + prompt + generation + citation validation)
               on a fixed curriculum question, using the ingested index

Stages 1-3 call the SDK directly with its retries switched off, so each stage is exactly one
HTTP request and the raw provider behaviour is visible. Stage 4 uses the application's client
and its configured retry policy. Nothing is retried in a loop and no student data is sent.

Recorded per stage: model requested, model ID actually sent (from the request URL), UTC time,
HTTP status, error category, sanitized provider message, latency, attempts/retries, response
ID, token usage and the Server-Timing header. The API key is never printed or stored. A JSON
report is written to evaluation/results/.

Exit codes: 0 every model passed every stage · 1 some stage failed · 2 configuration error.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import BACKEND_DIR, Settings
from app.services.gemini_client import classify
from app.services.http_trace import Trace, traced_httpx_client, tracing
from scripts.check_gemini import redact

RESULTS_DIR = BACKEND_DIR / "evaluation" / "results"
STAGES = ("minimal", "structured", "streaming", "rag")
MINIMAL_PROMPT = "Reply with the single word OK"
STRUCTURED_PROMPT = (
    'Evidence E1: "A force is a push or a pull on an object."\n'
    "Question: What is a force? Answer in one sentence and cite E1."
)
STRUCTURED_SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string"}, "citations": {"type": "array", "items": {"type": "string"}}},
    "required": ["answer", "citations"],
}
RAG_QUESTION = "Why does a rocket move upward when it fires its engine?"


def _client(settings: Settings) -> Any:
    from google import genai
    from google.genai import types

    assert settings.gemini_api_key is not None
    return genai.Client(
        api_key=settings.gemini_api_key.get_secret_value(),
        http_options=types.HttpOptions(
            timeout=settings.gemini_timeout_s * 1000,
            retry_options=types.HttpRetryOptions(attempts=1),  # one request per stage
            httpx_client=traced_httpx_client(),
        ),
    )


def _usage(u: Any) -> dict[str, int | None]:
    return {
        "input": getattr(u, "prompt_token_count", None),
        "output": getattr(u, "candidates_token_count", None),
        "thoughts": getattr(u, "thoughts_token_count", None),
    }


def _record(model: str, stage: str, trace: Trace, started: float, **extra: Any) -> dict[str, Any]:
    return {
        "model_requested": model,
        "model_sent": trace.model_sent,
        "stage": stage,
        "utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "latency_ms": round((time.perf_counter() - started) * 1000, 1),
        "http_status": trace.last_status,
        "attempts": len(trace.attempts),
        "retries": max(0, len(trace.attempts) - 1),
        "server_timing": trace.server_timing,
        **extra,
    }


def _failure(exc: BaseException, key: str | None) -> dict[str, Any]:
    error = classify(exc)
    return {
        "ok": False,
        "error_category": error.kind,
        "http_status_reported": error.status_code,
        "provider_message": redact(str(exc), key)[:300],
    }


def run_stage(settings: Settings, model: str, stage: str, client: Any) -> dict[str, Any]:
    from google.genai import types

    key = settings.gemini_api_key.get_secret_value() if settings.gemini_api_key else None
    started = time.perf_counter()
    with tracing() as trace:
        try:
            if stage == "minimal":
                r = client.models.generate_content(
                    model=model,
                    contents=MINIMAL_PROMPT,
                    config=types.GenerateContentConfig(max_output_tokens=256),
                )
                text = (r.text or "").strip()
                result = {"ok": bool(text), "reply_chars": len(text)}
            elif stage == "structured":
                r = client.models.generate_content(
                    model=model,
                    contents=STRUCTURED_PROMPT,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_json_schema=STRUCTURED_SCHEMA,
                        max_output_tokens=1024,
                    ),
                )
                data = json.loads(r.text or "")
                result = {
                    "ok": isinstance(data.get("answer"), str) and "E1" in data.get("citations", []),
                    "valid_json": True,
                    "cited": data.get("citations"),
                }
            else:  # streaming
                first_chunk_ms = None
                chunks = 0
                r = None
                for piece in client.models.generate_content_stream(
                    model=model,
                    contents=MINIMAL_PROMPT,
                    config=types.GenerateContentConfig(max_output_tokens=256),
                ):
                    r = piece  # the last chunk carries the usage metadata
                    if first_chunk_ms is None:
                        first_chunk_ms = round((time.perf_counter() - started) * 1000, 1)
                    chunks += 1
                result = {"ok": chunks > 0, "chunks": chunks, "first_chunk_ms": first_chunk_ms}
        except Exception as exc:
            return _record(model, stage, trace, started, **_failure(exc, key))
        finish = r.candidates[0].finish_reason if r is not None and r.candidates else None
        return _record(
            model,
            stage,
            trace,
            started,
            **result,
            error_category=None,
            response_id=getattr(r, "response_id", None),
            model_version=getattr(r, "model_version", None),
            finish_reason=getattr(finish, "name", None),
            tokens=_usage(getattr(r, "usage_metadata", None)),
        )


def run_rag(settings: Settings, model: str) -> dict[str, Any]:
    from app.database.session import build_engine, build_session_factory
    from app.ingestion.embedder import GeminiEmbedder
    from app.services.gemini_client import GeminiClient
    from app.services.tutor_service import TutorService

    model_settings = settings.model_copy(update={"gemini_model": model})
    started = time.perf_counter()
    engine = build_engine(settings)
    try:
        service = TutorService(model_settings, GeminiEmbedder(settings), GeminiClient(model_settings))
        with build_session_factory(engine)() as db:
            a = service.answer(db, RAG_QUESTION, "learn")
    finally:
        engine.dispose()
    d = a.diagnostics
    return {
        "model_requested": model,
        "model_sent": d.model_used,
        "stage": "rag",
        "utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "latency_ms": round((time.perf_counter() - started) * 1000, 1),
        "http_status": d.http_status,
        "attempts": d.attempts,
        "retries": d.retries,
        "server_timing": d.server_timing,
        "ok": a.status == "answered" and bool(a.citations),
        "tutor_status": a.status,
        "error_category": d.error_category,
        "provider_message": d.provider_error,
        "response_id": d.response_id,
        "model_version": d.model_version,
        "tokens": d.tokens.model_dump(),
        "evidence_kept": d.retrieval.kept,
        "citations": [f"{c.evidence_id}:{c.chunk_id}" for c in a.citations],
        "citation_warnings": d.warnings,
        "latency_breakdown_ms": d.latency_ms,
    }


def main(argv: list[str] | None = None, out: Callable[[str], None] = print) -> int:
    settings = Settings()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--stages", nargs="+", choices=STAGES, default=list(STAGES))
    parser.add_argument("--pause-s", type=float, default=2.0, help="pause between requests")
    args = parser.parse_args(argv)
    if settings.gemini_api_key is None:
        out("CONFIG ERROR: GEMINI_API_KEY is not set (backend/.env)")
        return 2
    models = args.models or [m for m in (settings.gemini_model, settings.gemini_candidate_model) if m]
    out(f"models: {models} | stages: {args.stages} | timeout {settings.gemini_timeout_s}s")

    client = _client(settings)
    results: list[dict[str, Any]] = []
    for model in models:
        for stage in args.stages:
            r = run_rag(settings, model) if stage == "rag" else run_stage(settings, model, stage, client)
            results.append(r)
            status = "OK  " if r.get("ok") else "FAIL"
            detail = r.get("error_category") or r.get("tutor_status") or ""
            out(
                f"[{status}] {model:<24} {stage:<10} sent={r['model_sent']} http={r['http_status']} "
                f"{r['latency_ms']:>8} ms attempts={r['attempts']} {detail} "
                f"tokens={r.get('tokens')} response_id={r.get('response_id')} "
                f"server_timing={r.get('server_timing')}"
            )
            if not r.get("ok") and r.get("provider_message"):
                out(f"       provider: {r['provider_message'][:200]}")
            time.sleep(args.pause_s)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    path = RESULTS_DIR / f"gemini_diagnostics_{stamp}.json"
    path.write_text(
        json.dumps({"generated_at": stamp, "sdk": _sdk_version(), "results": results}, indent=2),
        encoding="utf-8",
    )
    out(f"report: evaluation/results/{path.name}")
    return 0 if all(r.get("ok") for r in results) else 1


def _sdk_version() -> str:
    import google.genai

    return google.genai.__version__


if __name__ == "__main__":
    sys.exit(main())

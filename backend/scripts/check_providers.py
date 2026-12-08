"""Check the Gemini key, the configured models and the embedding dimension with real requests.

Usage (from backend/, with GEMINI_API_KEY in backend/.env):
    uv run python -m scripts.check_providers

Requests (one key, few requests):

1. ``models.list``: GEMINI_MODEL, GEMINI_FALLBACK_MODEL (when set) and GEMINI_EMBEDDING_MODEL are
   available to this key and support generateContent / embedContent.
2. One tiny structured-JSON generation per generation model (the primary and the fallback are
   checked separately, without routing, so each model's own state is reported).
3. One uncached ``embed_content`` with a document and a query text: two vectors of
   EMBEDDING_DIMENSIONS values.

A listed model can still be temporarily unavailable (503); such a failure is reported with its
error kind, never retried in a loop. A JSON report goes to evaluation/results/provider_check_*.json.
Exit codes: 0 all pass (the fallback may fail if the primary passes) · 1 a required check failed ·
2 configuration error.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import BACKEND_DIR, Settings
from app.ingestion.embedder import EmbeddingError, GeminiEmbedder, document_text, query_text
from app.services.deadline import Deadline
from app.services.gemini_provider import GeminiClient, build_sdk_client
from app.services.model_check import check_models
from app.services.provider_http import ProviderError

RESULTS_DIR = BACKEND_DIR / "evaluation" / "results"
TINY_SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string"}, "is_physics": {"type": "boolean"}},
    "required": ["answer", "is_physics"],
}


def main(argv: list[str] | None = None, out: Callable[[str], None] = print, sdk: Any | None = None) -> int:
    settings = Settings()
    if settings.gemini_api_key is None and sdk is None:
        out("CONFIG ERROR: GEMINI_API_KEY not set (backend/.env)")
        return 2
    sdk = sdk if sdk is not None else build_sdk_client(settings)
    checks: dict[str, dict[str, Any]] = {}

    for c in check_models(settings, sdk):
        checks[f"{c.role}_model_listed"] = {"ok": c.ok, "model": c.model_id, "error": c.error}

    for role, model in (
        ("generation", settings.gemini_model),
        ("generation_fallback", settings.gemini_fallback_model),
    ):
        if not model:
            continue
        try:
            result = GeminiClient(settings, model, client=sdk).generate_json(
                system_instruction="Answer in JSON.",
                contents="In one short sentence: what does Newton's third law say?",
                response_json_schema=TINY_SCHEMA,
                deadline=Deadline(settings.tutor_request_deadline_s),
                max_completion_tokens=256,
                thinking_level=settings.gemini_helper_thinking_level,
            )
            parsed = json.loads(result.text)
            checks[f"{role}_structured_json"] = {
                "ok": isinstance(parsed, dict) and set(TINY_SCHEMA["required"]) <= set(parsed),
                "model": model,
                "model_used": result.model_used,
                "latency_ms": round(result.latency_ms, 1),
                "attempts": len(result.attempts),
                "tokens": result.usage.__dict__,
            }
        except (ProviderError, ValueError) as exc:
            kind = exc.kind if isinstance(exc, ProviderError) else "invalid_json"
            checks[f"{role}_structured_json"] = {"ok": False, "model": model, "error": f"{kind}: {exc}"}

    try:
        embedder = GeminiEmbedder(settings, client=sdk, cache_path=None)
        doc, query = embedder.embed_uncached(
            [
                document_text("Check", "A force can change the state of motion of a body."),
                query_text("What can a force do to a moving object?"),
            ]
        )
        checks["embedding"] = {
            "ok": len(doc) == len(query) == settings.embedding_dimensions,
            "model": embedder.model,
            "dims": [len(doc), len(query)],
            "expected_dims": settings.embedding_dimensions,
            "api_calls": embedder.api_calls,
        }
    except EmbeddingError as exc:
        checks["embedding"] = {"ok": False, "error": f"{exc.kind}: {exc}"}

    # The fallback model is optional: the run passes when every other check passes.
    optional = {"generation_fallback_model_listed", "generation_fallback_structured_json"}
    for name, c in checks.items():
        label = "PASS" if c["ok"] else ("WARN" if name in optional else "FAIL")
        out(f"[{label}] {name}: " + json.dumps({k: v for k, v in c.items() if k != "ok"}))
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"provider_check_{stamp}.json"
    path.write_text(json.dumps({"generated_at": stamp, "checks": checks}, indent=2), encoding="utf-8")
    out(f"report: evaluation/results/{path.name}")
    required_ok = all(c["ok"] for n, c in checks.items() if n not in optional)
    return 0 if required_ok else 1


if __name__ == "__main__":
    sys.exit(main())

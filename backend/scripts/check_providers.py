"""Check configured generation providers and the Cohere embedding key with real requests.

Usage (from backend/, with GROQ_API_KEY and COHERE_API_KEY in backend/.env):
    uv run python -m scripts.check_providers

Requests (Groq and Cohere are required; OpenAI is checked when configured):

1. Groq ``GET /openai/v1/models``: the key works and GROQ_GENERATION_MODEL is listed.
2. Groq ``POST /chat/completions``: one tiny strict-JSON generation with the configured model.
3. OpenAI ``GET /v1/models`` and one tiny strict-JSON generation when ``OPENAI_API_KEY`` is set.
4. Cohere ``GET /v1/models/{COHERE_EMBEDDING_MODEL}``: the key works, the model exists, supports embed.
5. Cohere ``POST /v2/embed`` twice: one ``search_document`` and one ``search_query`` text; both
   vectors must have COHERE_EMBEDDING_DIMENSIONS values.

Keys are never printed. A JSON record goes to evaluation/results/provider_check_<UTC>.json.
Exit codes: 0 every check passed · 1 a check failed · 2 a key is not configured.
"""

from __future__ import annotations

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
from app.ingestion.embedder import CohereEmbedder, EmbeddingError
from app.services.groq_client import GroqClient
from app.services.model_check import check_embedding, check_generation, check_openai_generation
from app.services.openai_client import OpenAIClient
from app.services.provider_http import ProviderError

RESULTS_DIR = BACKEND_DIR / "evaluation" / "results"
TINY_SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string"}, "is_physics": {"type": "boolean"}},
    "required": ["answer", "is_physics"],
}


def main(argv: list[str] | None = None, out: Callable[[str], None] = print) -> int:
    settings = Settings()
    missing = [
        k
        for k, v in (("GROQ_API_KEY", settings.groq_api_key), ("COHERE_API_KEY", settings.cohere_api_key))
        if v is None
    ]
    if missing:
        out(f"CONFIG ERROR: {', '.join(missing)} not set (backend/.env)")
        return 2
    checks: dict[str, dict[str, Any]] = {}

    gen = check_generation(settings)
    checks["groq_model_listed"] = {"ok": gen.ok, "model": gen.model_id, "error": gen.error}

    started = time.perf_counter()
    try:
        result = GroqClient(settings).generate_json(
            system_instruction="Reply with JSON only.",
            contents="In one short sentence: what is inertia? Set is_physics accordingly.",
            response_json_schema=TINY_SCHEMA,
            schema_name="check",
        )
        parsed = json.loads(result.text)
        checks["groq_structured_generation"] = {
            "ok": isinstance(parsed, dict) and set(parsed) == {"answer", "is_physics"},
            "model_requested": result.model_requested,
            "model_used": result.model_used,
            "finish_reason": result.finish_reason,
            "attempts": len(result.attempts),
            "latency_ms": round(result.latency_ms, 1),
            "tokens": result.usage.__dict__,
            "output": parsed,
        }
    except (ProviderError, json.JSONDecodeError) as exc:
        kind = getattr(exc, "kind", "invalid_json")
        checks["groq_structured_generation"] = {
            "ok": False,
            "error": f"{kind}: {exc}",
            "attempts": len(getattr(exc, "attempts", []) or []),
            "latency_ms": round((time.perf_counter() - started) * 1000, 1),
        }

    if settings.openai_key_configured:
        openai_model = check_openai_generation(settings)
        checks["openai_model_listed"] = {
            "ok": openai_model.ok,
            "model": openai_model.model_id,
            "error": openai_model.error,
        }
        started = time.perf_counter()
        try:
            result = OpenAIClient(settings).generate_json(
                system_instruction="Reply with JSON only.",
                contents="In one short sentence: what is inertia? Set is_physics accordingly.",
                response_json_schema=TINY_SCHEMA,
                schema_name="check",
            )
            parsed = json.loads(result.text)
            checks["openai_structured_generation"] = {
                "ok": isinstance(parsed, dict) and set(parsed) == {"answer", "is_physics"},
                "model_requested": result.model_requested,
                "model_used": result.model_used,
                "finish_reason": result.finish_reason,
                "attempts": len(result.attempts),
                "latency_ms": round(result.latency_ms, 1),
                "tokens": result.usage.__dict__,
                "output": parsed,
            }
        except (ProviderError, json.JSONDecodeError) as exc:
            kind = getattr(exc, "kind", "invalid_json")
            checks["openai_structured_generation"] = {
                "ok": False,
                "error": f"{kind}: {exc}",
                "attempts": len(getattr(exc, "attempts", []) or []),
                "latency_ms": round((time.perf_counter() - started) * 1000, 1),
            }
    else:
        skipped = "OPENAI_API_KEY is not configured"
        checks["openai_model_listed"] = {"ok": True, "skipped": skipped}
        checks["openai_structured_generation"] = {"ok": True, "skipped": skipped}
    emb = check_embedding(settings)
    checks["cohere_model"] = {
        "ok": emb.ok,
        "model": emb.model_id,
        "resolved_name": emb.resolved_name,
        "endpoints": emb.supported_actions,
        "error": emb.error,
    }
    try:
        embedder = CohereEmbedder(settings, cache_path=None)
        doc = embedder.embed_documents([("Check", "A force can change the state of motion of a body.")])[0]
        query = embedder.embed_query("What can a force do to a moving object?")
        checks["cohere_embedding"] = {
            "ok": len(doc) == len(query) == settings.cohere_embedding_dimensions,
            "document_dims": len(doc),
            "query_dims": len(query),
            "expected_dims": settings.cohere_embedding_dimensions,
            "cosine_document_query": round(sum(a * b for a, b in zip(doc, query, strict=True)), 4),
            "api_calls": embedder.api_calls,
            "billed_input_tokens": embedder.input_tokens,
        }
    except EmbeddingError as exc:
        checks["cohere_embedding"] = {"ok": False, "error": f"{exc.kind}: {exc}"}

    for name, c in checks.items():
        label = "SKIP" if c.get("skipped") else "PASS" if c["ok"] else "FAIL"
        out(
            f"[{label}] {name}: "
            + json.dumps({k: v for k, v in c.items() if k != "ok"})
        )
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"provider_check_{stamp}.json"
    path.write_text(json.dumps({"generated_at": stamp, "checks": checks}, indent=2), encoding="utf-8")
    out(f"report: evaluation/results/{path.name}")
    return 0 if all(c["ok"] for c in checks.values() if not c.get("skipped")) else 1


if __name__ == "__main__":
    sys.exit(main())

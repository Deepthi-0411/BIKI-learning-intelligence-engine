"""Gemini connection and embedding-dimension check (no RAG, no database access).

Usage (from backend/):
    uv run python -m scripts.check_gemini

Reads only GEMINI_API_KEY, GEMINI_GENERATION_MODEL, GEMINI_EMBEDDING_MODEL and
EMBEDDING_DIMENSIONS from the application settings, then:

1. models.get for the generation and the embedding model (exists? supported actions?)
2. one tiny embedding call at the configured dimension (prints the returned length)
3. one tiny generation call

It prints model names, supported actions, the returned dimension, latency and token
counts. It never prints the API key, request headers or request config. Errors are
printed as ``<exception class>: <message>`` with the key redacted.

Exit codes: 0 all checks passed · 1 a check failed · 2 configuration missing/invalid.
"""

from __future__ import annotations

import logging
import re
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

if __package__ in (None, ""):  # allow `python scripts/check_gemini.py` as well as `-m`
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

EXIT_OK, EXIT_CHECK_FAILED, EXIT_CONFIG = 0, 1, 2
REQUEST_TIMEOUT_MS = 30_000
EMBED_SAMPLE = "Newton's third law: every action has an equal and opposite reaction."
GENERATE_PROMPT = "Reply with the single word OK"
# Keep the cap generous: thinking models spend output budget before the visible reply.
GENERATE_MAX_OUTPUT_TOKENS = 256
REQUIRED_ACTION = {"generation": "generateContent", "embedding": "embedContent"}

_GOOGLE_KEY_PATTERN = re.compile(r"AIza[0-9A-Za-z_\-]{10,}")
_KEY_PARAM_PATTERN = re.compile(r"(?i)(key=)[^&\s\"']+")


@dataclass(frozen=True)
class GeminiCheckConfig:
    api_key: str | None
    generation_model: str
    embedding_model: str
    dimensions: int


Output = Callable[[str], None]
ClientFactory = Callable[[str], Any]


def redact(text: str, api_key: str | None) -> str:
    if api_key:
        text = text.replace(api_key, "[REDACTED]")
    text = _GOOGLE_KEY_PATTERN.sub("[REDACTED]", text)
    return _KEY_PARAM_PATTERN.sub(r"\1[REDACTED]", text)


def describe_error(exc: BaseException, api_key: str | None) -> str:
    cls = type(exc)
    return f"{cls.__module__}.{cls.__qualname__}: {redact(str(exc), api_key)}"


def _ms(start: float) -> int:
    return round((time.perf_counter() - start) * 1000)


def _token_summary(usage: Any) -> str:
    if usage is None:
        return "tokens: not provided"
    fields = (
        ("prompt", "prompt_token_count"),
        ("output", "candidates_token_count"),
        ("thoughts", "thoughts_token_count"),
        ("total", "total_token_count"),
    )
    parts = [
        f"{label}={getattr(usage, attr)}" for label, attr in fields if getattr(usage, attr, None) is not None
    ]
    return "tokens: " + (" ".join(parts) if parts else "not provided")


def run_checks(config: GeminiCheckConfig, client_factory: ClientFactory, out: Output = print) -> int:
    out("Gemini connection check")
    out(f"  generation model (GEMINI_GENERATION_MODEL): {config.generation_model}")
    out(f"  embedding model  (GEMINI_EMBEDDING_MODEL):  {config.embedding_model}")
    out(f"  embedding dimensions (EMBEDDING_DIMENSIONS): {config.dimensions}")

    if not config.api_key:
        out(
            "ERROR: GEMINI_API_KEY is not set. Add it to backend/.env (git-ignored), "
            "then re-run: uv run python -m scripts.check_gemini"
        )
        return EXIT_CONFIG

    key = config.api_key
    try:
        client = client_factory(key)
    except Exception as exc:
        out(f"[FAIL] create client: {describe_error(exc, key)}")
        return EXIT_CHECK_FAILED

    failures = 0
    available: dict[str, bool] = {}

    # 1. models.get
    for role, model_id in (("generation", config.generation_model), ("embedding", config.embedding_model)):
        start = time.perf_counter()
        try:
            model = client.models.get(model=model_id)
        except Exception as exc:
            failures += 1
            available[role] = False
            out(
                f"[FAIL] models.get {role} model {model_id!r} after {_ms(start)} ms: "
                f"{describe_error(exc, key)}"
            )
            continue
        elapsed = _ms(start)
        actions = list(getattr(model, "supported_actions", None) or [])
        actions_text = ", ".join(actions) if actions else "not reported"
        required = REQUIRED_ACTION[role]
        if actions and required not in actions:
            failures += 1
            available[role] = False
            out(
                f"[FAIL] models.get {role} model {model_id!r} -> {getattr(model, 'name', None)} "
                f"does not list {required} | supported: {actions_text} | {elapsed} ms"
            )
            continue
        available[role] = True
        out(
            f"[OK]   models.get {role} model {model_id!r} -> {getattr(model, 'name', None)} "
            f"| supported: {actions_text} | {elapsed} ms"
        )

    # 2. embedding at the configured dimension
    if available.get("embedding"):
        from google.genai import types

        start = time.perf_counter()
        try:
            response = client.models.embed_content(
                model=config.embedding_model,
                contents=EMBED_SAMPLE,
                config=types.EmbedContentConfig(output_dimensionality=config.dimensions),
            )
            elapsed = _ms(start)
            embeddings = getattr(response, "embeddings", None) or []
            length = len(embeddings[0].values or []) if embeddings else 0
            usage = getattr(response, "usage_metadata", None)
            status = "OK" if length == config.dimensions else "FAIL"
            if status == "FAIL":
                failures += 1
            out(
                f"[{status}]{' ' * (4 - len(status))} embed_content {config.embedding_model} -> "
                f"returned dimension {length} (requested {config.dimensions}) | {elapsed} ms | "
                f"{_token_summary(usage)}"
            )
        except Exception as exc:
            failures += 1
            out(
                f"[FAIL] embed_content {config.embedding_model} after {_ms(start)} ms: "
                f"{describe_error(exc, key)}"
            )
    else:
        out("[SKIP] embed_content: embedding model not available")

    # 3. tiny generation
    if available.get("generation"):
        from google.genai import types

        start = time.perf_counter()
        try:
            response = client.models.generate_content(
                model=config.generation_model,
                contents=GENERATE_PROMPT,
                config=types.GenerateContentConfig(max_output_tokens=GENERATE_MAX_OUTPUT_TOKENS),
            )
            elapsed = _ms(start)
            text = (getattr(response, "text", None) or "").strip()
            usage = getattr(response, "usage_metadata", None)
            if text:
                out(
                    f"[OK]   generate_content {config.generation_model} -> reply received "
                    f"({len(text)} chars) | {elapsed} ms | {_token_summary(usage)}"
                )
            else:
                failures += 1
                out(
                    f"[FAIL] generate_content {config.generation_model} -> empty reply | {elapsed} ms | "
                    f"{_token_summary(usage)}"
                )
        except Exception as exc:
            failures += 1
            out(
                f"[FAIL] generate_content {config.generation_model} after {_ms(start)} ms: "
                f"{describe_error(exc, key)}"
            )
    else:
        out("[SKIP] generate_content: generation model not available")

    out("Result: all checks passed" if failures == 0 else f"Result: {failures} check(s) failed")
    return EXIT_OK if failures == 0 else EXIT_CHECK_FAILED


def _real_client_factory(api_key: str) -> Any:
    from google import genai
    from google.genai import types

    return genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=REQUEST_TIMEOUT_MS))


def main() -> int:
    # Request logs are not needed here; keep HTTP client loggers quiet.
    for name in ("httpx", "httpx2", "httpcore", "httpcore2", "google_genai", "google.genai", "urllib3"):
        logging.getLogger(name).setLevel(logging.WARNING)

    from pydantic import ValidationError

    from app.core.config import Settings

    try:
        settings = Settings()
    except ValidationError as exc:
        # Settings hide input values in errors, so this cannot echo secrets.
        print(f"ERROR: configuration is invalid:\n{exc}")
        return EXIT_CONFIG

    config = GeminiCheckConfig(
        api_key=settings.gemini_api_key.get_secret_value() if settings.gemini_api_key else None,
        generation_model=settings.gemini_generation_model,
        embedding_model=settings.gemini_embedding_model,
        dimensions=settings.embedding_dimensions,
    )
    return run_checks(config, _real_client_factory)


if __name__ == "__main__":
    sys.exit(main())

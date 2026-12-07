"""Unit tests for scripts/check_gemini.py with a fake client: no network, no API key."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from google.genai import errors

from scripts.check_gemini import (
    EXIT_CHECK_FAILED,
    EXIT_CONFIG,
    EXIT_OK,
    GeminiCheckConfig,
    redact,
    run_checks,
)

FAKE_KEY = "AIzaFAKE-unit-test-key-0123456789"
GEN, EMB = "gen-model-x", "emb-model-y"


class FakeModels:
    def __init__(
        self,
        known: dict[str, list[str]],
        returned_dimension: int | None = None,
        embed_error: Exception | None = None,
    ) -> None:
        self.known = known
        self.returned_dimension = returned_dimension
        self.embed_error = embed_error
        self.embed_config: Any = None

    def get(self, *, model: str) -> Any:
        if model not in self.known:
            raise errors.ClientError(
                404,
                {
                    "error": {
                        "code": 404,
                        "message": f"models/{model} is not found for API version v1beta",
                        "status": "NOT_FOUND",
                    }
                },
            )
        return SimpleNamespace(name=f"models/{model}", supported_actions=self.known[model])

    def embed_content(self, *, model: str, contents: str, config: Any) -> Any:
        if self.embed_error:
            raise self.embed_error
        self.embed_config = config
        dim = self.returned_dimension or config.output_dimensionality
        return SimpleNamespace(embeddings=[SimpleNamespace(values=[0.1] * dim)], usage_metadata=None)

    def generate_content(self, *, model: str, contents: str, config: Any) -> Any:
        usage = SimpleNamespace(
            prompt_token_count=7, candidates_token_count=1, thoughts_token_count=None, total_token_count=8
        )
        return SimpleNamespace(text="OK", usage_metadata=usage)


def make_factory(models: FakeModels, seen: list[str]):
    def factory(api_key: str) -> Any:
        seen.append(api_key)
        return SimpleNamespace(models=models)

    return factory


def config(api_key: str | None = FAKE_KEY, dims: int = 768) -> GeminiCheckConfig:
    return GeminiCheckConfig(api_key=api_key, generation_model=GEN, embedding_model=EMB, dimensions=dims)


def run(cfg: GeminiCheckConfig, models: FakeModels) -> tuple[int, str, list[str]]:
    lines: list[str] = []
    seen: list[str] = []
    code = run_checks(cfg, make_factory(models, seen), out=lines.append)
    return code, "\n".join(lines), seen


ALL_MODELS = {GEN: ["generateContent", "countTokens"], EMB: ["embedContent"]}


def test_success_reports_dimension_latency_and_tokens() -> None:
    models = FakeModels(ALL_MODELS)
    code, output, seen = run(config(), models)
    assert code == EXIT_OK
    assert seen == [FAKE_KEY]  # key reaches the client factory ...
    assert FAKE_KEY not in output  # ... and never the output
    assert models.embed_config.output_dimensionality == 768
    assert "returned dimension 768 (requested 768)" in output
    assert "supported: generateContent, countTokens" in output
    assert "tokens: prompt=7 output=1 total=8" in output
    assert " ms" in output
    assert output.endswith("Result: all checks passed")


@pytest.mark.parametrize("empty", [None, ""])
def test_empty_key_is_a_clear_config_error(empty: str | None) -> None:
    code, output, seen = run(config(api_key=empty), FakeModels(ALL_MODELS))
    assert code == EXIT_CONFIG
    assert seen == []  # no client is created without a key
    assert "ERROR: GEMINI_API_KEY is not set" in output
    assert "Traceback" not in output


def test_model_not_found_reports_exact_error_and_continues() -> None:
    models = FakeModels({EMB: ["embedContent"]})  # generation model unknown
    code, output, _ = run(config(), models)
    assert code == EXIT_CHECK_FAILED
    assert (
        f"[FAIL] models.get generation model '{GEN}' after " in output
        and "ms: google.genai.errors.ClientError: 404 NOT_FOUND" in output
    )
    assert f"models/{GEN} is not found" in output
    assert "[OK]   models.get embedding model" in output
    assert "returned dimension 768" in output  # other checks still ran
    assert "[SKIP] generate_content" in output
    assert FAKE_KEY not in output
    assert "Result: 1 check(s) failed" in output


def test_errors_are_redacted_even_if_they_contain_the_key() -> None:
    models = FakeModels(
        ALL_MODELS, embed_error=RuntimeError(f"rejected key {FAKE_KEY} at url?key={FAKE_KEY}")
    )
    code, output, _ = run(config(), models)
    assert code == EXIT_CHECK_FAILED
    assert "builtins.RuntimeError: rejected key [REDACTED]" in output
    assert FAKE_KEY not in output


def test_dimension_mismatch_fails() -> None:
    code, output, _ = run(config(), FakeModels(ALL_MODELS, returned_dimension=3072))
    assert code == EXIT_CHECK_FAILED
    assert "[FAIL] embed_content" in output
    assert "returned dimension 3072 (requested 768)" in output


def test_missing_required_action_fails() -> None:
    code, output, _ = run(config(), FakeModels({GEN: ["countTokens"], EMB: ["embedContent"]}))
    assert code == EXIT_CHECK_FAILED
    assert "does not list generateContent" in output


def test_redact_patterns() -> None:
    assert redact(f"x {FAKE_KEY} y", None) == "x [REDACTED] y"  # Google-key shape, even unknown key
    assert redact("https://h/v1?key=abc123&x=1", None) == "https://h/v1?key=[REDACTED]&x=1"
    assert redact("token secret-value", "secret-value") == "token [REDACTED]"

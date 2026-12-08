"""Mocked OpenAI chat-completions contract and generation routing tests."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from app.core.config import Settings
from app.services.deadline import Deadline
from app.services.generation_router import GenerationRouter
from app.services.groq_client import GenerationResult, Usage
from app.services.model_check import check_openai_generation
from app.services.openai_client import OpenAIClient
from app.services.provider_http import Attempt, ProviderError
from tests.fakes import TEST_KEY, MockOpenAI

MODEL = "gpt-6-luna"
SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string"}},
    "required": ["answer"],
}


def _settings(**overrides: Any) -> Settings:
    return Settings(
        _env_file=None,
        app_env="test",
        postgres_db="test",
        postgres_user="test",
        postgres_password="test",
        openai_api_key=TEST_KEY,
        openai_max_attempts=1,
        openai_retry_initial_delay_s=0,
        openai_retry_max_delay_s=0,
        openai_retry_jitter_s=0,
        **overrides,
    )


def _response() -> dict[str, Any]:
    return {
        "id": "chatcmpl-openai-test",
        "model": f"{MODEL}-2026-11-01",
        "system_fingerprint": "fp_openai_test",
        "choices": [
            {
                "message": {"role": "assistant", "content": '{"answer":"Inertia resists change."}'},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 31,
            "completion_tokens": 12,
            "completion_tokens_details": {"reasoning_tokens": 4},
        },
    }


def test_openai_client_sends_strict_json_schema_and_reports_actual_usage() -> None:
    requests: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json=_response(), headers={"x-request-id": "req-openai-test"})

    settings = _settings()
    client = OpenAIClient(settings, transport=httpx.MockTransport(handle), sleep=lambda _: None)
    result = client.generate_json(
        system_instruction="You are a physics tutor.",
        contents="What is inertia?",
        response_json_schema=SCHEMA,
        schema_name="tutor_output",
    )

    body = json.loads(requests[0].content)
    assert str(requests[0].url) == "https://api.openai.com/v1/chat/completions"
    assert requests[0].headers["authorization"] == f"Bearer {TEST_KEY}"
    assert body["model"] == MODEL and body["max_completion_tokens"] == 2048
    assert body["response_format"]["json_schema"]["strict"] is True
    assert body["response_format"]["json_schema"]["name"] == "tutor_output"
    assert body["response_format"]["json_schema"]["schema"]["additionalProperties"] is False
    assert result.provider == "openai" and result.model_requested == MODEL
    assert result.model_used == f"{MODEL}-2026-11-01" and result.response_id == "chatcmpl-openai-test"
    assert result.request_id is None
    assert (result.usage.input_tokens, result.usage.output_tokens, result.usage.thoughts_tokens) == (
        31,
        12,
        4,
    )


def test_openai_model_check_uses_the_configured_project_model_list() -> None:
    settings = _settings()
    api = MockOpenAI(model_ids=(MODEL, "another-model"))
    check = check_openai_generation(settings, httpx.Client(transport=api.transport))
    assert check.ok and check.provider == "openai" and check.resolved_name == MODEL

    missing = check_openai_generation(
        settings.model_copy(update={"openai_generation_model": "not-in-this-project"}),
        httpx.Client(transport=MockOpenAI(model_ids=(MODEL,)).transport),
    )
    assert not missing.ok and "not listed" in (missing.error or "")


class StubProvider:
    def __init__(self, model: str, value: GenerationResult | ProviderError) -> None:
        self.model = model
        self.value = value
        self.calls = 0

    def generate_json(self, **_arguments: Any) -> GenerationResult:
        self.calls += 1
        if isinstance(self.value, ProviderError):
            self.value.attempts = [Attempt(self.model, "chat.completions", status=429)]
            raise self.value
        return self.value


def _result(model: str, provider: str) -> GenerationResult:
    return GenerationResult(
        text='{"answer":"ok"}',
        model_requested=model,
        model_used=model,
        model_version=None,
        response_id="response-1",
        finish_reason="stop",
        usage=Usage(1, 1, None),
        latency_ms=1,
        attempts=[Attempt(model, "chat.completions", status=200)],
        provider=provider,
    )


def test_router_falls_back_on_transient_error_and_records_reason() -> None:
    settings = _settings(
        groq_api_key=TEST_KEY,
        generation_primary_provider="groq",
        generation_fallback_provider="openai",
    )
    primary = StubProvider("groq-model", ProviderError("rate_limited", "429"))
    fallback = StubProvider("openai-model", _result("openai-model", "openai"))
    router = GenerationRouter(settings, {"groq": primary, "openai": fallback})

    result = router.generate_json(
        system_instruction="s", contents="q", response_json_schema=SCHEMA, deadline=Deadline(90)
    )

    assert primary.calls == fallback.calls == 1
    assert result.provider == "openai" and result.provider_fallback_reason == "rate_limited"
    assert result.model_requested == settings.groq_generation_model
    assert [attempt.status for attempt in result.attempts] == [429, 200]


def test_router_does_not_fallback_on_permanent_request_errors() -> None:
    settings = _settings(groq_api_key=TEST_KEY)
    primary = StubProvider("groq-model", ProviderError("bad_request", "invalid schema", status_code=400))
    fallback = StubProvider("openai-model", _result("openai-model", "openai"))
    router = GenerationRouter(settings, {"groq": primary, "openai": fallback})

    with pytest.raises(ProviderError, match="invalid schema"):
        router.generate_json(system_instruction="s", contents="q", response_json_schema=SCHEMA)

    assert primary.calls == 1 and fallback.calls == 0


def test_router_skips_fallback_when_request_deadline_is_spent() -> None:
    settings = _settings(groq_api_key=TEST_KEY)
    primary = StubProvider("groq-model", ProviderError("timeout", "timed out"))
    fallback = StubProvider("openai-model", _result("openai-model", "openai"))
    router = GenerationRouter(settings, {"groq": primary, "openai": fallback})

    with pytest.raises(ProviderError) as caught:
        router.generate_json(
            system_instruction="s", contents="q", response_json_schema=SCHEMA, deadline=Deadline(0)
        )

    assert caught.value.provider_fallback_reason == "deadline_exceeded"
    assert primary.calls == 1 and fallback.calls == 0

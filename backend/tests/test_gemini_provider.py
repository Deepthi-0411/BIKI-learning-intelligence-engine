"""Offline tests for Gemini generation and the existing tutor/router contract."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from google.genai.errors import APIError
from pydantic import SecretStr

from app.core.config import Settings
from app.ingestion.embedder import CohereEmbedder
from app.retrieval import retriever
from app.retrieval.retriever import RetrievalResult
from app.services.gemini_provider import GeminiClient
from app.services.generation_router import GenerationRouter
from app.services.groq_client import GroqClient
from app.services.model_check import check_gemini_generation
from app.services.provider_http import ProviderError
from app.services.tutor_service import TutorService
from tests.fakes import TEST_KEY, GenResponse, MockCohere, MockGroq
from tests.test_tutor import _chunk, _llm_json, fake_retrieval

MODEL = "gemini-3.5-flash-lite"


class FakeModels:
    def __init__(self, *script: Any) -> None:
        self.script = list(script)
        self.calls: list[dict[str, Any]] = []

    def generate_content(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if not self.script:
            raise AssertionError("Fake Gemini script exhausted")
        item = self.script.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item

    def list(self) -> list[Any]:
        return [SimpleNamespace(name=f"models/{MODEL}", supported_actions=["generateContent"])]


class FakeGemini:
    def __init__(self, *script: Any) -> None:
        self.models = FakeModels(*script)


def _response(text: str) -> Any:
    return SimpleNamespace(
        text=text,
        candidates=[SimpleNamespace(finish_reason="STOP")],
        usage_metadata=SimpleNamespace(
            prompt_token_count=123,
            candidates_token_count=51,
            thoughts_token_count=3,
        ),
        model_version=MODEL,
        response_id="gemini-response-1",
        sdk_http_response=None,
    )


def _settings(**overrides: Any) -> Settings:
    base: dict[str, Any] = {
        "postgres_db": "test_db",
        "postgres_user": "test_user",
        "postgres_password": "test_password",
        "provider_startup_check": False,
        "groq_api_key": None,
        "openai_api_key": None,
        "gemini_api_key": SecretStr(TEST_KEY),
        "cohere_api_key": SecretStr(TEST_KEY),
        "llm_provider": "gemini",
        "gemini_model": MODEL,
        "gemini_max_attempts": 2,
        "gemini_retry_initial_delay_s": 0,
        "gemini_retry_max_delay_s": 0,
        "gemini_retry_jitter_s": 0,
        "generation_fallback_provider": None,
        "retrieval_expansion": False,
        "retrieval_min_score": 0.5,
    }
    base.update(overrides)
    return Settings(**base)


def _api_error(code: int, *, status: str = "", message: str = "provider error") -> APIError:
    return APIError(code, {"error": {"status": status, "message": message}})


def test_gemini_api_key_and_model_load_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", TEST_KEY)
    monkeypatch.setenv("GEMINI_MODEL", "account-model-id")
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    settings = Settings(
        postgres_db="test_db",
        postgres_user="test_user",
        postgres_password="test_password",
        provider_startup_check=False,
        groq_api_key=None,
        openai_api_key=None,
        cohere_api_key=None,
    )

    assert settings.gemini_key_configured
    assert settings.gemini_model == "account-model-id"
    assert settings.primary_generation_provider == "gemini"
    assert TEST_KEY not in repr(settings) and TEST_KEY not in str(settings)


def test_missing_gemini_key_is_a_safe_not_configured_error() -> None:
    with pytest.raises(ProviderError) as caught:
        GeminiClient(_settings(gemini_api_key=None))
    assert caught.value.kind == "not_configured"
    assert "GEMINI_API_KEY" in str(caught.value)


def test_startup_check_confirms_model_is_available_for_generation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "app.services.model_check.GeminiClient",
        lambda _settings: SimpleNamespace(list_models=lambda: [(MODEL, ["generateContent"])]),
    )

    check = check_gemini_generation(_settings())

    assert check.ok and check.provider == "gemini" and check.model_id == MODEL
    assert check.supported_actions == ["generateContent"]


def test_invalid_key_is_not_retried_or_echoed() -> None:
    secret = "private-gemini-test-key"
    settings = _settings(gemini_api_key=SecretStr(secret))
    api = FakeGemini(_api_error(401, status="UNAUTHENTICATED", message=secret))
    client = GeminiClient(settings, client=api, sleep=lambda _seconds: None)

    with pytest.raises(ProviderError) as caught:
        client.generate_json(
            system_instruction="system",
            contents="question",
            response_json_schema={"type": "object", "properties": {}, "required": []},
        )

    assert caught.value.kind == "auth" and len(caught.value.attempts) == 1
    assert secret not in str(caught.value)
    assert len(api.models.calls) == 1


def test_success_sends_same_prompts_and_schema_and_reports_real_usage() -> None:
    settings = _settings()
    api = FakeGemini(_response('{"answer":"Inertia"}'))
    client = GeminiClient(settings, client=api)
    schema = {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"]}

    result = client.generate_json(
        system_instruction="keep this system instruction",
        contents="evidence and learner question",
        response_json_schema=schema,
        schema_name="tutor_output",
    )

    call = api.models.calls[0]
    assert call["model"] == MODEL and call["contents"] == "evidence and learner question"
    config = call["config"]
    assert config.system_instruction == "keep this system instruction"
    assert config.response_mime_type == "application/json"
    assert config.response_json_schema["additionalProperties"] is False
    assert config.max_output_tokens == settings.gemini_max_output_tokens
    assert config.http_options.retry_options.attempts == 1
    assert result.text == '{"answer":"Inertia"}' and result.provider == "gemini"
    assert result.model_requested == result.model_used == MODEL
    assert (result.usage.input_tokens, result.usage.output_tokens, result.usage.thoughts_tokens) == (
        123,
        51,
        3,
    )
    assert len(result.attempts) == 1


def test_malformed_json_is_returned_to_existing_tutor_repair_path(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = _settings()
    malformed = "{not json"
    api = FakeGemini(_response(malformed), _response(_llm_json()))
    router = GenerationRouter(settings, {"gemini": GeminiClient(settings, client=api)})
    chunks = [_chunk(1, 0.8)]
    fake_retrieval(monkeypatch, chunks)
    service = TutorService(
        settings,
        CohereEmbedder(settings, transport=MockCohere().transport, cache_path=None, sleep=lambda _s: None),
        router,
    )

    answer = service.answer(None, "What is force?", mode="learn")  # type: ignore[arg-type]

    assert answer.status == "answered" and answer.diagnostics.repair_attempted
    assert answer.diagnostics.provider == "gemini" and len(api.models.calls) == 2


def test_missing_required_fields_trigger_the_existing_format_repair(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = _settings()
    found = [_chunk(1, 0.8)]

    def fake_search(_db: Any, _vector: Any, **kw: Any) -> RetrievalResult:
        return RetrievalResult(found, kw["top_k"], None, None, 1, 0.8)

    monkeypatch.setattr(retriever, "search", fake_search)
    monkeypatch.setattr(retriever, "fts_search", lambda *args, **kw: [])
    incomplete = json.dumps({"status": "answered", "answer_markdown": "Force changes motion."})
    api = FakeGemini(_response(incomplete), _response(_llm_json()))
    router = GenerationRouter(settings, {"gemini": GeminiClient(settings, client=api)})
    service = TutorService(
        settings,
        CohereEmbedder(settings, transport=MockCohere().transport, cache_path=None, sleep=lambda _s: None),
        router,
    )

    answer = service.answer(None, "What is force?", mode="learn")  # type: ignore[arg-type]

    assert answer.status == "answered" and answer.diagnostics.repair_attempted
    assert any("missing required fields" in warning for warning in answer.diagnostics.warnings)
    assert len(api.models.calls) == 2


def test_gemini_rate_limit_uses_bounded_retry_and_timeout_retries_once() -> None:
    settings = _settings()
    sleeps: list[float] = []
    rate_limited = _api_error(429, status="RESOURCE_EXHAUSTED", message="request rate limit")
    api = FakeGemini(rate_limited, _response("{}"))
    client = GeminiClient(settings, client=api, sleep=sleeps.append)
    result = client.generate_json(
        system_instruction="system",
        contents="question",
        response_json_schema={"type": "object", "properties": {}, "required": []},
    )
    assert len(api.models.calls) == 2 and len(result.attempts) == 2
    assert result.attempts[0].status == 429 and sleeps == [0.0]

    timeout_api = FakeGemini(httpx.ReadTimeout("slow"), _response("{}"))
    timeout_client = GeminiClient(settings, client=timeout_api, sleep=lambda _s: None)
    timeout_result = timeout_client.generate_json(
        system_instruction="system",
        contents="question",
        response_json_schema={"type": "object", "properties": {}, "required": []},
    )
    assert len(timeout_result.attempts) == 2 and timeout_result.attempts[0].error == "ReadTimeout"


def test_quota_exhaustion_uses_router_fallback_without_retry() -> None:
    settings = _settings(groq_api_key=SecretStr(TEST_KEY), generation_fallback_provider="groq")
    gemini = FakeGemini(
        _api_error(
            429,
            status="RESOURCE_EXHAUSTED",
            message="You exceeded your current quota",
        )
    )
    groq = MockGroq(GenResponse(_llm_json()))
    router = GenerationRouter(
        settings,
        {
            "gemini": GeminiClient(settings, client=gemini),
            "groq": GroqClient(settings, transport=groq.transport, sleep=lambda _s: None),
        },
    )

    result = router.generate_json(
        system_instruction="system",
        contents="question",
        response_json_schema={"type": "object", "properties": {}, "required": []},
    )

    assert result.provider == "groq" and result.provider_fallback_reason == "quota_exhausted"
    assert len(gemini.models.calls) == 1 and len(groq.requests) == 1


@pytest.mark.parametrize("mode", ["learn", "challenge", "research"])
def test_tutor_modes_keep_citations_grounded_with_gemini(
    mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings()
    found = [_chunk(1, 0.8, "An unbalanced force changes an object's motion.")]

    def fake_search(_db: Any, _vector: Any, **kw: Any) -> RetrievalResult:
        return RetrievalResult(found, kw["top_k"], None, None, 1, 0.8)

    monkeypatch.setattr(retriever, "search", fake_search)
    monkeypatch.setattr(retriever, "fts_search", lambda *args, **kw: [])
    output = json.loads(_llm_json())
    output["citations"] = [
        {"evidence_id": "E1", "claim": "unbalanced force"},
        {"evidence_id": "E99", "claim": "not retrieved"},
    ]
    api = FakeGemini(_response(json.dumps(output)))
    router = GenerationRouter(settings, {"gemini": GeminiClient(settings, client=api)})
    service = TutorService(
        settings,
        CohereEmbedder(settings, transport=MockCohere().transport, cache_path=None, sleep=lambda _s: None),
        router,
    )

    answer = service.answer(None, "How does a force change motion?", mode=mode)  # type: ignore[arg-type]

    assert answer.mode == mode and answer.status == "answered"
    assert answer.diagnostics.provider == "gemini" and answer.diagnostics.model_used == MODEL
    assert len(answer.citations) == 1 and answer.citations[0].chunk_id == found[0].chunk_id
    assert "<evidence id=\"E1\"" in api.models.calls[0]["contents"]

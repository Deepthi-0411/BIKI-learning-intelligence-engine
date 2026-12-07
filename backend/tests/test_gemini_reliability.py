"""Gemini reliability remediation: model configuration, retry policy, error classes, fallback and
diagnostics. MOCKED tests: the real google-genai SDK runs against a scripted HTTP transport
(``tests.fakes.MockGemini``), so retries, backoff settings and error parsing are the SDK's own,
but no request reaches Google. They do not verify any real model; tests/live/ does that.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from typing import Any

import httpx
import pytest
from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings
from app.ingestion.embedder import GeminiEmbedder
from app.models import Message
from app.services.gemini_client import GeminiClient, ProviderError, build_sdk_client
from app.services.prompt_builder import Turn
from app.services.tutor_service import TutorService
from tests.fakes import (
    INVALID_KEY,
    FakeGenaiClient,
    FakeModels,
    GenResponse,
    HttpError,
    MockGemini,
    quota_failure,
    retry_info,
)
from tests.test_knowledge_store import _load_all, store  # noqa: F401  (fixture)
from tests.test_tutor import SETTINGS, _llm_json, _service, chunks  # noqa: F401  (fixture)

DUMMY_KEY = "test-key-not-real"
SCHEMA = {"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"]}


def _client(*script: Any, **overrides: Any) -> tuple[GeminiClient, MockGemini, list[float]]:
    api = MockGemini(*script)
    sleeps: list[float] = []
    settings = SETTINGS.model_copy(update=overrides)
    return GeminiClient(settings, transport=api.transport, sleep=sleeps.append), api, sleeps


def _generate(client: GeminiClient) -> Any:
    return client.generate_json(system_instruction="s", contents="q", response_json_schema=SCHEMA)


def _fails(client: GeminiClient) -> ProviderError:
    with pytest.raises(ProviderError) as info:
        _generate(client)
    return info.value


# --------------------------------------------------------------------------- 1-2 model config


def test_flash_lite_is_the_default_and_the_candidate_is_never_sent() -> None:
    client, api, _ = _client(GenResponse('{"a": "x"}'))
    r = _generate(client)
    assert SETTINGS.gemini_model == "gemini-3.5-flash-lite"
    assert SETTINGS.gemini_candidate_model == "gemini-3.8-flash"
    assert api.models_sent() == ["gemini-3.5-flash-lite"]
    assert r.model_requested == r.model_used == "gemini-3.5-flash-lite" and not r.fallback_used
    assert json.loads(r.text) == {"a": "x"}


def test_model_ids_and_retry_policy_come_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_MODEL", "env-model-a")
    monkeypatch.setenv("GEMINI_CANDIDATE_MODEL", "env-candidate")
    monkeypatch.setenv("GEMINI_FALLBACK_MODEL", "env-fallback")
    monkeypatch.setenv("GEMINI_MAX_ATTEMPTS", "4")
    monkeypatch.setenv("GEMINI_RETRY_INITIAL_DELAY_S", "0.5")
    monkeypatch.setenv("GEMINI_RETRY_MAX_DELAY_S", "6")
    monkeypatch.setenv("GEMINI_RETRY_JITTER_S", "0.25")
    monkeypatch.setenv("GEMINI_TIMEOUT_S", "30")
    s = Settings(app_env="test", gemini_api_key=DUMMY_KEY)
    assert (s.gemini_model, s.gemini_candidate_model, s.gemini_fallback_model) == (
        "env-model-a",
        "env-candidate",
        "env-fallback",
    )
    options = build_sdk_client(s)._api_client._http_options
    r = options.retry_options
    assert (r.attempts, r.initial_delay, r.max_delay, r.exp_base, r.jitter) == (4, 0.5, 6.0, 2.0, 0.25)
    assert r.http_status_codes == [502, 503, 504]  # 429 is handled by the client, not the SDK
    assert options.timeout == 30_000

    api = MockGemini(GenResponse('{"a": "x"}'))
    _generate(GeminiClient(s, transport=api.transport))
    assert api.models_sent() == ["env-model-a"]


def test_retries_are_bounded_by_configuration() -> None:
    with pytest.raises(ValueError):
        Settings(app_env="test", gemini_max_attempts=0)
    with pytest.raises(ValueError):
        Settings(app_env="test", gemini_max_attempts=6)


# --------------------------------------------------------------------------- 3-4 transient errors


def test_503_is_retried_with_bounded_attempts_then_fails() -> None:
    client, api, _ = _client(*[HttpError(503)] * 5, gemini_max_attempts=3)
    e = _fails(client)
    assert e.kind == "unavailable" and e.status_code == 503
    assert len(api.requests) == 3 and len(api.script) == 2  # stopped after 3 attempts
    assert [a.status for a in e.attempts] == [503, 503, 503] and e.retries == 2


def test_503_then_success_recovers_within_the_same_call() -> None:
    client, _api, _ = _client(HttpError(503), HttpError(502), GenResponse('{"a": "x"}'))
    r = _generate(client)
    assert [a.status for a in r.attempts] == [503, 502, 200] and r.retries == 2
    assert r.http_status == 200 and r.response_id == "resp-3"


@pytest.mark.parametrize("failure", [HttpError(504), httpx.ReadTimeout("slow"), httpx.ConnectError("down")])
def test_timeouts_and_transport_errors_are_retried(failure: Any) -> None:
    client, api, _ = _client(failure, GenResponse('{"a": "x"}'))
    r = _generate(client)
    assert len(api.requests) == 2 and r.retries == 1
    assert r.attempts[0].status == (504 if isinstance(failure, HttpError) else None)
    assert r.attempts[0].error == (None if isinstance(failure, HttpError) else "no_response")


def test_persistent_504_is_a_timeout_error() -> None:
    client, api, _ = _client(*[HttpError(504)] * 3)
    e = _fails(client)
    assert e.kind == "timeout" and e.status_code == 504 and len(api.requests) == 3


def test_500_is_not_retried() -> None:
    client, api, _ = _client(HttpError(500))
    e = _fails(client)
    assert e.kind == "server_error" and len(api.requests) == 1


# --------------------------------------------------------------------------- 5 rate limits / quota


def test_429_with_short_retry_info_waits_once_then_succeeds() -> None:
    client, api, sleeps = _client(HttpError(429, [retry_info(2)]), GenResponse('{"a": "x"}'))
    r = _generate(client)
    assert sleeps == [2.0] and len(api.requests) == 2 and r.http_status == 200


def test_429_twice_fails_after_one_wait() -> None:
    client, api, sleeps = _client(HttpError(429, [retry_info(1)]), HttpError(429, [retry_info(1)]))
    e = _fails(client)
    assert e.kind == "rate_limited" and sleeps == [1.0] and len(api.requests) == 2


def test_429_with_long_retry_delay_fails_at_once_with_retry_after() -> None:
    client, api, sleeps = _client(HttpError(429, [retry_info(45)]))
    e = _fails(client)
    assert e.kind == "rate_limited" and e.retry_after_s == 45.0
    assert sleeps == [] and len(api.requests) == 1


def test_daily_quota_is_not_retried() -> None:
    details = [quota_failure("GenerateRequestsPerDayPerProjectPerModel-FreeTier"), retry_info(3)]
    client, api, sleeps = _client(HttpError(429, details))
    e = _fails(client)
    assert e.kind == "quota_exhausted" and e.status_code == 429
    assert sleeps == [] and len(api.requests) == 1


# --------------------------------------------------------------------------- 6-7 permanent errors


@pytest.mark.parametrize("failure", [INVALID_KEY, HttpError(401), HttpError(403)])
def test_invalid_api_key_is_auth_and_not_retried(failure: HttpError, caplog: Any) -> None:
    client, api, _ = _client(failure, GenResponse('{"a": "x"}'))
    with caplog.at_level(logging.DEBUG):
        e = _fails(client)
    assert e.kind == "auth" and len(api.requests) == 1
    assert DUMMY_KEY not in caplog.text and DUMMY_KEY not in str(e)


def test_unknown_model_id_is_model_not_found_and_not_retried() -> None:
    client, api, _ = _client(HttpError(404), gemini_model="gemini-does-not-exist")
    e = _fails(client)
    assert e.kind == "model_not_found" and len(api.requests) == 1
    assert e.model_requested == e.model_used == "gemini-does-not-exist"


def test_malformed_request_is_not_retried() -> None:
    client, api, _ = _client(HttpError(400))
    e = _fails(client)
    assert e.kind == "bad_request" and len(api.requests) == 1


# --------------------------------------------------------------------------- 8 fallback / recovery


def test_no_fallback_unless_configured() -> None:
    client, api, _ = _client(*[HttpError(503)] * 3)
    _fails(client)
    assert set(api.models_sent()) == {"gemini-3.5-flash-lite"}  # never the 3.8 candidate


def test_configured_fallback_is_used_once_after_transient_failure_and_reported() -> None:
    client, api, _ = _client(
        *[HttpError(503)] * 3, GenResponse('{"a": "x"}'), gemini_fallback_model="fb-model"
    )
    r = _generate(client)
    assert api.models_sent() == ["gemini-3.5-flash-lite"] * 3 + ["fb-model"]
    assert r.model_requested == "gemini-3.5-flash-lite" and r.model_used == "fb-model" and r.fallback_used
    assert r.model_version == "fb-model"


@pytest.mark.parametrize("failure", [INVALID_KEY, HttpError(404), HttpError(400)])
def test_fallback_is_not_used_for_permanent_errors(failure: HttpError) -> None:
    client, api, _ = _client(failure, gemini_fallback_model="fb-model")
    _fails(client)
    assert api.models_sent() == ["gemini-3.5-flash-lite"]


def test_fallback_failure_reports_both_models() -> None:
    client, api, _ = _client(*[HttpError(503)] * 6, gemini_fallback_model="fb-model")
    e = _fails(client)
    assert e.model_requested == "gemini-3.5-flash-lite" and e.model_used == "fb-model"
    assert len(e.attempts) == 6 and len(api.requests) == 6


def test_tutor_diagnostics_distinguish_requested_and_used_model(chunks: list) -> None:  # noqa: F811
    settings = SETTINGS.model_copy(update={"gemini_fallback_model": "fb-model"})
    service, _ = _service(*[HttpError(503)] * 3, GenResponse(_llm_json()), settings=settings)
    a = service.answer(None, "What is Newton's second law?")  # type: ignore[arg-type]
    d = a.diagnostics
    assert a.status == "answered"
    assert d.model_requested == "gemini-3.5-flash-lite" and d.model_used == "fb-model" and d.fallback_used
    assert d.attempts == 4 and d.retries == 3


# --------------------------------------------------------------------------- 9-10 output checks


def test_structured_output_with_wrong_types_gets_one_repair(chunks: list) -> None:  # noqa: F811
    wrong = _llm_json(hint_level="two", citations="E1")
    service, api = _service(GenResponse(wrong), GenResponse(_llm_json()))
    a = service.answer(None, "What is Newton's second law?")  # type: ignore[arg-type]
    assert a.status == "answered" and a.diagnostics.repair_attempted and len(api.requests) == 2
    assert any(w.startswith("format_repair: schema mismatch") for w in a.diagnostics.warnings)


def test_citations_are_validated_after_a_retried_generation(chunks: list) -> None:  # noqa: F811
    out = _llm_json(
        answer_markdown="Force causes acceleration [E1]. Invented fact [E9].",
        citations=[{"evidence_id": "E1", "claim": "a"}, {"evidence_id": "E9", "claim": "b"}],
    )
    service, _ = _service(HttpError(503), GenResponse(out))
    a = service.answer(None, "What is Newton's second law?")  # type: ignore[arg-type]
    assert a.status == "answered" and a.diagnostics.retries == 1
    assert [c.evidence_id for c in a.citations] == ["E1"] and "E9" not in a.answer
    assert "unknown_citation_removed:E9" in a.diagnostics.warnings


# --------------------------------------------------------------------------- 11 no duplicates


@pytest.fixture
def loaded(store: sessionmaker[Session]) -> Iterator[sessionmaker[Session]]:  # noqa: F811
    _load_all(store, GeminiEmbedder(SETTINGS, client=FakeGenaiClient(FakeModels()), cache_path=None))
    yield store


def test_failed_generation_retries_only_generation_and_writes_nothing(
    loaded: sessionmaker[Session],
) -> None:
    settings = SETTINGS.model_copy(update={"retrieval_min_score": 0.3})
    embed_calls = FakeModels()
    api = MockGemini(*[HttpError(503)] * 3)
    service = TutorService(
        settings,
        GeminiEmbedder(settings, client=FakeGenaiClient(embed_calls), cache_path=None),
        GeminiClient(settings, transport=api.transport),
    )
    history = [Turn("student", "What is inertia?"), Turn("tutor", "Inertia is ...")]
    question = "tendency of a body to resist a change in its state of rest"
    with loaded() as db:
        before = db.scalar(select(func.count()).select_from(Message))
        a = service.answer(db, question, "learn", history)
        after = db.scalar(select(func.count()).select_from(Message))
    assert a.status == "provider_error" and a.diagnostics.attempts == 3
    assert before == after  # nothing persisted for a failed turn
    assert len(embed_calls.calls) == 1  # retrieval ran once; only generation was retried
    bodies = api.bodies()
    assert bodies[0] == bodies[1] == bodies[2]  # every retry sends the identical request
    text = bodies[0]["contents"][0]["parts"][0]["text"]
    assert text.count("<student_question>") == 1 and text.count("<turn ") == 2
    assert f"<student_question>\n{question}\n</student_question>" in text
    assert [t.text for t in history] == ["What is inertia?", "Inertia is ..."]  # caller's history untouched


# --------------------------------------------------------------------------- 12 diagnostics


def test_diagnostics_report_measured_attempt_details(chunks: list, caplog: Any) -> None:  # noqa: F811
    service, _ = _service(HttpError(503), GenResponse(_llm_json(), usage=(321, 45, 6)))
    with caplog.at_level(logging.INFO):
        a = service.answer(None, "What is Newton's second law?")  # type: ignore[arg-type]
    d = a.diagnostics
    assert d.model_requested == d.model_used == "gemini-3.5-flash-lite" and not d.fallback_used
    assert d.http_status == 200 and d.response_id == "resp-2" and d.server_timing == "gfet4t7; dur=42"
    assert d.attempts == 2 and d.retries == 1 and d.error_category is None
    assert [(x["status"], x["model"], x["method"]) for x in d.attempt_log] == [
        (503, "gemini-3.5-flash-lite", "generateContent"),
        (200, "gemini-3.5-flash-lite", "generateContent"),
    ]
    assert all(x["latency_ms"] is not None for x in d.attempt_log)
    assert (d.tokens.input, d.tokens.output, d.tokens.thoughts) == (321, 45, 6)
    assert d.latency_ms["retrieval"] is not None and d.latency_ms["generation"] is not None
    event = next(r for r in caplog.records if getattr(r, "event", None) == "gemini_generation")
    assert event.attempts == 2 and event.http_statuses == [503, 200]  # type: ignore[attr-defined]
    assert DUMMY_KEY not in caplog.text and DUMMY_KEY not in a.model_dump_json()


def test_failure_diagnostics_report_category_status_and_retry_after(chunks: list) -> None:  # noqa: F811
    service, _ = _service(HttpError(429, [retry_info(40)]))
    a = service.answer(None, "What is Newton's second law?")  # type: ignore[arg-type]
    d = a.diagnostics
    assert a.status == "provider_error" and d.error_category == "rate_limited"
    assert d.http_status == 429 and d.retry_after_s == 40.0 and d.attempts == 1 and d.retries == 0
    assert d.model_used == "gemini-3.5-flash-lite"

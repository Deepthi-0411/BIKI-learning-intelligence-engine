"""Embedding retries, circuit breaker and the per-request deadline. MOCKED tests.

The embedder runs against the real google-genai SDK with a scripted HTTP transport, built the same
way as in production (timeout, no retry options), so the request counts below are what the SDK
really sends. Model and dimensions are unchanged (gemini-embedding-2, 768). No request reaches Google.
"""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from app.ingestion.embedder import EmbeddingError, GeminiEmbedder
from app.services import tutor_service
from app.services.circuit_breaker import CircuitBreaker
from app.services.deadline import Deadline
from app.services.gemini_client import GeminiClient, ProviderError
from tests.fakes import INVALID_KEY, GenResponse, HttpError, MockGemini, quota_failure, retry_info
from tests.test_tutor import SETTINGS, _llm_json, _service, chunks  # noqa: F401  (fixture)

SCHEMA = {"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"]}


class Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


class MockEmbedAPI:
    """Scripted batchEmbedContents endpoint: "ok", an HttpError or a transport exception per request."""

    def __init__(self, *script: Any) -> None:
        self.script = list(script)
        self.requests: list[httpx.Request] = []
        self.transport = httpx.MockTransport(self._handle)

    def _handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        item = self.script.pop(0)
        if isinstance(item, BaseException):
            raise item
        if isinstance(item, HttpError):
            return item.response()
        n = len(json.loads(request.content)["requests"])
        return httpx.Response(200, json={"embeddings": [{"values": [1.0] + [0.0] * 767}] * n})

    def server_timeouts(self) -> list[str | None]:
        return [r.headers.get("x-server-timeout") for r in self.requests]


def _embedder(
    api: MockEmbedAPI, clock: Clock | None = None, **overrides: Any
) -> tuple[GeminiEmbedder, list[float]]:
    from google import genai
    from google.genai import types

    settings = SETTINGS.model_copy(update=overrides)
    client = genai.Client(  # exactly how GeminiEmbedder builds it, plus the scripted transport
        api_key="test-key-not-real",
        http_options=types.HttpOptions(
            timeout=settings.gemini_embedding_timeout_s * 1000,
            httpx_client=httpx.Client(transport=api.transport),
        ),
    )
    sleeps: list[float] = []
    breaker = CircuitBreaker(
        "gemini_embedding",
        settings.embedding_breaker_failure_threshold,
        settings.embedding_breaker_reset_s,
        clock=clock or Clock(),
    )
    e = GeminiEmbedder(settings, client=client, cache_path=None, sleep=sleeps.append, breaker=breaker)
    return e, sleeps


def _fails(e: GeminiEmbedder, query: str = "force", deadline: Deadline | None = None) -> EmbeddingError:
    with pytest.raises(EmbeddingError) as info:
        e.embed_query(query, deadline)
    return info.value


# --------------------------------------------------------------------------- retry policy


def test_sdk_adds_no_retries_so_attempts_equal_the_configured_maximum() -> None:
    api = MockEmbedAPI(*[HttpError(503)] * 6)
    e, sleeps = _embedder(api)
    err = _fails(e)
    assert err.kind == "unavailable" and err.attempts == 4 and len(api.requests) == 4
    assert sleeps == [2.0, 4.0, 8.0]  # exponential backoff, capped at 8 s
    assert api.server_timeouts() == ["30"] * 4
    assert e.last_call.attempts == 4 and e.last_call.error_category == "unavailable"


@pytest.mark.parametrize("failure", [httpx.ReadTimeout("slow"), httpx.ConnectError("down"), HttpError(504)])
def test_timeouts_and_connection_errors_are_now_retried(failure: Any) -> None:
    api = MockEmbedAPI(failure, "ok")
    e, sleeps = _embedder(api)
    assert len(e.embed_query("force")) == 768
    assert len(api.requests) == 2 and sleeps == [2.0] and e.last_call.attempts == 2


@pytest.mark.parametrize(
    ("failure", "kind"),
    [
        (HttpError(429, [quota_failure("EmbedContentRequestsPerDayPerProjectPerModel")]), "quota_exhausted"),
        (INVALID_KEY, "auth"),
        (HttpError(403), "auth"),
        (HttpError(404), "model_not_found"),
        (HttpError(400), "bad_request"),
    ],
)
def test_permanent_errors_are_not_retried(failure: HttpError, kind: str) -> None:
    api = MockEmbedAPI(failure, "ok")
    e, sleeps = _embedder(api)
    err = _fails(e)
    assert err.kind == kind and len(api.requests) == 1 and sleeps == []
    assert "test-key-not-real" not in str(err)


def test_rate_limit_waits_for_the_longer_of_backoff_and_retry_info() -> None:
    api = MockEmbedAPI(HttpError(429, [retry_info(5)]), "ok")
    e, sleeps = _embedder(api)
    e.embed_query("force")
    assert sleeps == [5.0] and len(api.requests) == 2


def test_rate_limit_with_a_long_retry_delay_fails_at_once() -> None:
    api = MockEmbedAPI(HttpError(429, [retry_info(40)]), "ok")
    e, sleeps = _embedder(api)
    err = _fails(e)
    assert (
        err.kind == "rate_limited" and err.retry_after_s == 40.0 and sleeps == [] and len(api.requests) == 1
    )


def test_cache_hit_sends_nothing() -> None:
    api = MockEmbedAPI("ok")
    e, _ = _embedder(api)
    e.embed_query("force")
    assert e.last_call.cache_hit is False and e.last_call.attempts == 1
    e.embed_query("force")
    assert e.last_call.cache_hit is True and e.last_call.attempts == 0 and len(api.requests) == 1


# --------------------------------------------------------------------------- deadline


def test_attempt_timeout_is_cut_to_the_time_left() -> None:
    clock = Clock()
    deadline = Deadline(15, clock=clock)
    api = MockEmbedAPI("ok")
    e, _ = _embedder(api, clock)
    e.embed_query("force", deadline)
    assert api.server_timeouts() == ["15"]


def test_no_attempt_starts_with_less_than_ten_seconds_left() -> None:
    clock = Clock()
    deadline = Deadline(30, clock=clock)
    clock.t += 22  # 8 s left
    api = MockEmbedAPI("ok")
    e, _ = _embedder(api, clock)
    err = _fails(e, deadline=deadline)
    assert err.kind == "deadline_exceeded" and api.requests == []
    assert e.breaker.state == "closed"  # running out of time says nothing about the API


def test_retries_stop_when_the_wait_would_overrun_the_deadline() -> None:
    clock = Clock()
    deadline = Deadline(
        20, clock=clock
    )  # 20 s left: a 2 s wait leaves 18 >= 10, a 4 s wait after 9 s does not
    api = MockEmbedAPI(HttpError(503), HttpError(503), "ok")
    e, sleeps = _embedder(api, clock)

    def sleep(seconds: float) -> None:
        sleeps.append(seconds)
        clock.t += seconds + 7  # the wait plus a slow attempt

    e._sleep = sleep
    err = _fails(e, deadline=deadline)
    assert err.kind == "unavailable" and "request deadline" in str(err)
    assert len(api.requests) == 2 and sleeps == [2.0]


def test_deadline_plan_fits_attempts_and_waits() -> None:
    clock = Clock()
    d = Deadline(90, clock=clock)
    plan = d.plan(20, 3, 9)
    assert plan is not None and (plan.timeout_s, plan.attempts) == (20, 3)  # 3*20 + 2*9 = 78 <= 90
    clock.t += 30  # 60 left
    plan = d.plan(20, 3, 9)
    assert plan is not None and plan.attempts == 2  # 2*20 + 9 = 49 <= 60 < 78
    clock.t += 45  # 15 left
    plan = d.plan(20, 3, 9)
    assert plan is not None and (plan.timeout_s, plan.attempts) == (15, 1)
    clock.t += 6  # 9 left
    assert d.plan(20, 3, 9) is None


# --------------------------------------------------------------------------- circuit breaker


def test_breaker_opens_after_repeated_failures_and_then_sends_nothing() -> None:
    clock = Clock()
    api = MockEmbedAPI(*[HttpError(503)] * 3, "ok")
    e, _ = _embedder(api, clock, gemini_embedding_max_attempts=1, embedding_breaker_failure_threshold=3)
    for i in range(3):
        assert _fails(e, f"q{i}").kind == "unavailable"
    assert e.breaker.state == "open"
    err = _fails(e, "q3")
    assert err.kind == "circuit_open" and err.retry_after_s == 30.0
    assert len(api.requests) == 3  # the fourth call sent nothing

    clock.t += 30  # half-open: one trial call
    assert len(e.embed_query("q4")) == 768 and e.breaker.state == "closed"


def test_failed_half_open_trial_reopens_the_breaker() -> None:
    clock = Clock()
    api = MockEmbedAPI(HttpError(503), HttpError(503))
    e, _ = _embedder(api, clock, gemini_embedding_max_attempts=1, embedding_breaker_failure_threshold=1)
    _fails(e, "a")
    clock.t += 30
    _fails(e, "b")  # the trial
    assert e.breaker.state == "open" and _fails(e, "c").kind == "circuit_open" and len(api.requests) == 2


def test_non_availability_errors_do_not_open_the_breaker() -> None:
    api = MockEmbedAPI(*[HttpError(400)] * 5)
    e, _ = _embedder(api, embedding_breaker_failure_threshold=2)
    for i in range(5):
        _fails(e, f"q{i}")
    assert e.breaker.state == "closed" and len(api.requests) == 5


def test_half_open_allows_exactly_one_trial() -> None:
    clock = Clock()
    b = CircuitBreaker("x", 1, 10, clock=clock)
    b.record_failure()
    assert not b.allow()
    clock.t += 10
    assert b.state == "half_open" and b.allow() and not b.allow()
    b.record_success()
    assert b.state == "closed" and b.allow()


# --------------------------------------------------------------------------- generation deadline


def _gen_client(api: MockGemini) -> GeminiClient:
    return GeminiClient(SETTINGS, transport=api.transport)


def _generate(client: GeminiClient, deadline: Deadline) -> Any:
    return client.generate_json(
        system_instruction="s", contents="q", response_json_schema=SCHEMA, deadline=deadline
    )


def test_generation_attempts_are_cut_to_fit_the_deadline() -> None:
    clock = Clock()
    api = MockGemini(*[HttpError(503)] * 3)
    with pytest.raises(ProviderError) as info:
        _generate(_gen_client(api), Deadline(25, clock=clock))  # one 20 s attempt fits, two do not
    assert info.value.kind == "unavailable" and len(api.requests) == 1
    assert api.requests[0].headers["x-server-timeout"] == "20"
    assert api.requests[0].headers.get("x-goog-api-key")  # per-request options keep authentication


def test_generation_timeout_is_cut_to_the_time_left() -> None:
    clock = Clock()
    api = MockGemini(GenResponse('{"a": "x"}'))
    r = _generate(_gen_client(api), Deadline(14, clock=clock))
    assert r.http_status == 200 and api.requests[0].headers["x-server-timeout"] == "14"


def test_generation_is_not_started_without_ten_seconds_left() -> None:
    clock = Clock()
    d = Deadline(20, clock=clock)
    clock.t += 11
    api = MockGemini(GenResponse('{"a": "x"}'))
    with pytest.raises(ProviderError) as info:
        _generate(_gen_client(api), d)
    assert info.value.kind == "deadline_exceeded" and api.requests == []


def test_without_a_deadline_the_configured_policy_applies() -> None:
    api = MockGemini(*[HttpError(503)] * 3)
    with pytest.raises(ProviderError):
        _gen_client(api).generate_json(system_instruction="s", contents="q", response_json_schema=SCHEMA)
    assert len(api.requests) == 3 and api.requests[0].headers["x-server-timeout"] == "20"


# --------------------------------------------------------------------------- tutor pipeline


def test_embedding_failure_reports_stage_category_and_breaker(chunks: list) -> None:  # noqa: F811
    service, gen_api = _service()
    embed_api = MockEmbedAPI(*[HttpError(503)] * 4)
    service.embedder, _ = _embedder(embed_api)
    a = service.answer(None, "What is inertia?")  # type: ignore[arg-type]
    d = a.diagnostics
    assert a.status == "provider_error" and gen_api.requests == []
    assert d.failed_stage == "embedding" and d.error_category == "unavailable"
    assert d.embedding is not None and d.embedding.attempts == 4 and d.embedding.breaker_state == "closed"
    assert d.attempts == 0 and d.model_used is None and "embedding_failed" in d.warnings


def test_open_embedding_breaker_fails_fast_without_requests(chunks: list) -> None:  # noqa: F811
    service, gen_api = _service()
    embed_api = MockEmbedAPI()
    service.embedder, _ = _embedder(embed_api, embedding_breaker_failure_threshold=1)
    service.embedder.breaker.record_failure()
    a = service.answer(None, "What is inertia?")  # type: ignore[arg-type]
    assert a.status == "provider_error" and a.diagnostics.error_category == "circuit_open"
    assert a.diagnostics.embedding is not None and a.diagnostics.embedding.breaker_state == "open"
    assert embed_api.requests == [] and gen_api.requests == []


def test_answer_diagnostics_include_embedding_and_deadline(chunks: list) -> None:  # noqa: F811
    service, _ = _service(GenResponse(_llm_json()))
    a = service.answer(None, "What is Newton's second law?")  # type: ignore[arg-type]
    d = a.diagnostics
    assert a.status == "answered" and d.failed_stage is None and d.deadline_s == 90.0
    assert d.embedding is not None and d.embedding.model == "gemini-embedding-2"
    assert d.embedding.attempts == 1 and not d.embedding.cache_hit and d.embedding.breaker_state == "closed"


def test_repair_is_skipped_when_the_deadline_is_nearly_spent(
    chunks: list,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = Clock()
    monkeypatch.setattr(tutor_service, "Deadline", lambda budget: Deadline(budget, clock=clock))
    service, api = _service(GenResponse("not json"), GenResponse(_llm_json()))
    real = service.llm.generate_json

    def slow_generate(**kw: Any) -> Any:
        result = real(**kw)
        clock.t += 85  # the first call used most of the 90 s budget
        return result

    service.llm.generate_json = slow_generate  # type: ignore[method-assign]
    a = service.answer(None, "What is Newton's second law?")  # type: ignore[arg-type]
    assert a.status == "invalid_output" and not a.diagnostics.repair_attempted
    assert "repair_skipped: request deadline" in a.diagnostics.warnings and len(api.requests) == 1

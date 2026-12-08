"""GeminiClient: request contract, bounded retries, 429 handling, cooldown and local pacing. MOCKED.

The real client runs against ``tests.fakes.MockGemini`` (the SDK surface); scripted failures are
the SDK's own ``APIError`` subclasses carrying Google's ``RetryInfo`` / ``QuotaFailure`` details.
"""

from __future__ import annotations

import httpx
import pytest

from app.services.gemini_provider import GeminiClient, build_sdk_client, classify, http_options, list_models
from app.services.generation_types import strict_schema
from app.services.provider_http import ProviderError
from tests.fakes import (
    EMBED_MODEL,
    GEN_MODEL,
    PER_DAY_QUOTA,
    TEST_KEY,
    GenResponse,
    HttpError,
    MockGemini,
    daily_quota_exhausted,
    rate_limited,
    unavailable,
)
from tests.test_tutor import SETTINGS

SCHEMA = {"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"]}
OK = GenResponse('{"a": "x"}')


class Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


def _client(api: MockGemini, clock: Clock | None = None, **overrides: object) -> GeminiClient:
    """Sleeping advances the clock, so cooldowns and pacing windows really pass."""
    clock = clock or Clock()

    def sleep(seconds: float) -> None:
        api.sleeps.append(seconds)
        clock.t += seconds

    return GeminiClient(SETTINGS.model_copy(update=overrides), client=api, sleep=sleep, clock=clock)


def _generate(client: GeminiClient, **kw: object):
    return client.generate_json(system_instruction="sys", contents="q", response_json_schema=SCHEMA, **kw)


def _fails(client: GeminiClient, **kw: object) -> ProviderError:
    with pytest.raises(ProviderError) as info:
        _generate(client, **kw)
    return info.value


# --------------------------------------------------------------------------- request contract


def test_success_sends_the_contract_and_reports_measured_values() -> None:
    api = MockGemini(script=[GenResponse('{"a": "x"}', usage=(120, 30, 8))])
    r = _generate(_client(api))
    body = api.requests[0]
    assert body["model"] == GEN_MODEL and body["system"] == "sys" and body["contents"] == "q"
    assert body["schema"] == {**SCHEMA, "additionalProperties": False}
    assert body["max_output_tokens"] == 2048 and body["thinking_level"] == "LOW"
    assert body["timeout_s"] == SETTINGS.gemini_timeout_s
    assert r.text == '{"a": "x"}' and r.provider == "gemini" and r.finish_reason == "STOP"
    assert r.model_requested == r.model_used == GEN_MODEL
    assert (r.response_id, r.request_id) == ("resp-1", "req-1")
    assert (r.usage.input_tokens, r.usage.output_tokens, r.usage.thoughts_tokens) == (120, 30, 8)
    assert r.http_status == 200 and r.retries == 0


def test_thinking_level_and_token_cap_can_be_set_per_call() -> None:
    api = MockGemini(script=[OK, OK])
    client = _client(api)
    _generate(client, thinking_level="minimal", max_completion_tokens=512)
    assert api.requests[0]["thinking_level"] == "MINIMAL" and api.requests[0]["max_output_tokens"] == 512
    _generate(client, max_completion_tokens=100_000)  # never above GEMINI_MAX_OUTPUT_TOKENS
    assert api.requests[1]["max_output_tokens"] == 2048


def test_blank_thinking_level_sends_no_thinking_config() -> None:
    api = MockGemini(script=[OK])
    _generate(_client(api, gemini_thinking_level=None))
    assert api.requests[0]["thinking_level"] is None


def test_strict_schema_requires_every_property() -> None:
    with pytest.raises(ValueError, match="every property required"):
        strict_schema({"type": "object", "properties": {"a": {"type": "string"}}, "required": []})


def test_sdk_client_needs_a_key_and_has_sdk_retries_disabled() -> None:
    with pytest.raises(ProviderError) as info:
        build_sdk_client(SETTINGS.model_copy(update={"gemini_api_key": None}))
    assert info.value.kind == "not_configured"
    options = http_options(12.5)
    assert options.timeout == 12500 and options.retry_options.attempts == 1
    assert build_sdk_client(SETTINGS) is not None  # builds offline; nothing is sent


def test_list_models_strips_the_models_prefix() -> None:
    models = dict(list_models(SETTINGS, MockGemini()))
    assert GEN_MODEL in models and "embedContent" in models[EMBED_MODEL]


# --------------------------------------------------------------------------- errors and retries


@pytest.mark.parametrize(
    ("error", "kind"),
    [
        (httpx.ReadTimeout("slow"), "timeout"),
        (httpx.ConnectError("down"), "unavailable"),
        (HttpError(504, "DEADLINE_EXCEEDED").exception(), "timeout"),
        (unavailable().exception(), "unavailable"),
        (HttpError(500, "INTERNAL").exception(), "server_error"),
        (rate_limited(5).exception(), "rate_limited"),
        (daily_quota_exhausted().exception(), "quota_exhausted"),
        (HttpError(401, "UNAUTHENTICATED").exception(), "auth"),
        (HttpError(404, "NOT_FOUND").exception(), "model_not_found"),
        (HttpError(400, "INVALID_ARGUMENT").exception(), "bad_request"),
        (ValueError("odd"), "bad_response"),
    ],
)
def test_errors_are_classified_without_echoing_provider_text(error: Exception, kind: str) -> None:
    classified, _ = classify(error)
    assert classified.kind == kind
    assert "scripted error" not in str(classified) and str(classified) != "rate limit"


def test_transient_errors_are_retried_up_to_the_attempt_limit() -> None:
    api = MockGemini(script=[unavailable(), OK])
    r = _generate(_client(api))
    assert len(api.requests) == 2 and [a.status for a in r.attempts] == [503, 200] and r.retries == 1

    api = MockGemini(script=[unavailable()] * 3)
    err = _fails(_client(api))
    assert err.kind == "unavailable" and len(api.requests) == SETTINGS.gemini_max_attempts == 2
    assert err.provider == "gemini" and err.model_requested == GEN_MODEL and len(err.attempts) == 2


def test_permanent_errors_are_not_retried() -> None:
    for failure, kind in (
        (HttpError(401, "UNAUTHENTICATED"), "auth"),
        (HttpError(400, "INVALID_ARGUMENT"), "bad_request"),
        (HttpError(404, "NOT_FOUND"), "model_not_found"),
    ):
        api = MockGemini(script=[failure])
        err = _fails(_client(api))
        assert err.kind == kind and len(api.requests) == 1 and api.sleeps == []
        assert TEST_KEY not in str(err) and "scripted error" not in str(err)


def test_short_retry_delay_is_waited_then_retried() -> None:
    api = MockGemini(script=[rate_limited(3), OK])
    r = _generate(_client(api))
    assert api.sleeps == [3.0] and len(api.requests) == 2  # max(backoff 0, retryDelay 3)
    assert r.attempts[0].rate_limit == {
        "retry-after": "3.0",
        "quota_ids": "GenerateRequestsPerMinutePerProjectPerModel-FreeTier",
    }
    assert r.attempts[1].waited_s == 3.0


def test_long_retry_delay_fails_at_once_and_cools_the_model_down() -> None:
    clock = Clock()
    api = MockGemini(script=[rate_limited(30), OK])
    client = _client(api, clock)
    err = _fails(client)
    assert err.kind == "rate_limited" and err.retry_after_s == 30 and len(api.requests) == 1
    assert client.cooldown_remaining() == 30

    refused = _fails(client)  # inside the cooldown: refused locally, nothing sent
    assert refused.kind == "rate_limited" and refused.attempts == [] and len(api.requests) == 1

    clock.t += 22  # 8 s of cooldown left: within GEMINI_RATE_LIMIT_MAX_WAIT_S, so it waits
    r = _generate(client)
    assert api.sleeps == [8.0] and r.attempts[0].waited_s == 8.0 and len(api.requests) == 2


def test_daily_quota_is_not_retried_and_cools_the_model_down() -> None:
    clock = Clock()
    api = MockGemini(script=[daily_quota_exhausted(), OK])  # retryDelay 3600 s in the scripted 429
    client = _client(api, clock)
    err = _fails(client)
    assert err.kind == "quota_exhausted" and len(api.requests) == 1 and api.sleeps == []
    assert err.error_code == PER_DAY_QUOTA[:64] and client.cooldown_remaining() == 3600

    refused = _fails(client)  # no doomed request while the quota is out; the kind is kept
    assert refused.kind == "quota_exhausted" and refused.attempts == [] and len(api.requests) == 1


def test_daily_quota_with_a_short_retry_delay_still_cools_down_for_the_minimum() -> None:
    from app.services.gemini_provider import QUOTA_EXHAUSTED_COOLDOWN_S

    api = MockGemini(script=[HttpError(429, "RESOURCE_EXHAUSTED", "quota", 20.0, (PER_DAY_QUOTA,))])
    client = _client(api)
    assert _fails(client).kind == "quota_exhausted"
    assert client.cooldown_remaining() == QUOTA_EXHAUSTED_COOLDOWN_S


# --------------------------------------------------------------------------- local pacing


def test_requests_per_minute_budget_waits_or_refuses_without_sending() -> None:
    clock = Clock()
    api = MockGemini(script=[OK] * 4)
    client = _client(api, clock, gemini_requests_per_minute=2)
    _generate(client)
    _generate(client)
    err = _fails(client)  # third request in the same minute: a 60 s wait is above the 10 s cap
    assert err.kind == "rate_limited" and err.error_code == "local_rpm_budget" and err.attempts == []
    assert err.retry_after_s == 60.0 and len(api.requests) == 2

    clock.t += 55  # the oldest slot frees in 5 s: waited, then sent
    r = _generate(client)
    assert api.sleeps == [5.0] and r.attempts[0].waited_s == 5.0 and len(api.requests) == 3

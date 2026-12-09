"""GenerationRouter: primary Gemini model, then the fallback model; per-model breakers. MOCKED."""

from __future__ import annotations

from typing import Any

import pytest

from app.core.config import Settings
from app.services.deadline import Deadline
from app.services.gemini_provider import GeminiClient
from app.services.generation_router import GenerationRouter
from app.services.provider_http import ProviderError
from app.services.rate_limiter import RequestRateLimiter
from tests.fakes import (
    FALLBACK_MODEL,
    GEN_MODEL,
    GenResponse,
    HttpError,
    MockGemini,
    rate_limited,
    unavailable,
)
from tests.test_tutor import SETTINGS

SCHEMA = {"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"]}
OK = GenResponse('{"a": "x"}')
ROUTER_SETTINGS = SETTINGS.model_copy(update={"gemini_fallback_model": FALLBACK_MODEL})


class Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


def _router(
    script: dict[str, list[Any]], settings: Settings = ROUTER_SETTINGS, **client_kw: Any
) -> tuple[GenerationRouter, MockGemini]:
    api = MockGemini(script=script)
    clients = [
        GeminiClient(settings, m, client=api, sleep=api.sleeps.append, **client_kw)
        for m in settings.generation_models
    ]
    return GenerationRouter(settings, clients), api


def _generate(router: GenerationRouter, **kw: Any):
    return router.generate_json(system_instruction="s", contents="q", response_json_schema=SCHEMA, **kw)


def _fails(router: GenerationRouter, **kw: Any) -> ProviderError:
    with pytest.raises(ProviderError) as info:
        _generate(router, **kw)
    return info.value


def test_primary_answers_without_touching_the_fallback() -> None:
    router, api = _router({GEN_MODEL: [OK]})
    r = _generate(router)
    assert api.models_sent() == [GEN_MODEL] and r.model_requested == GEN_MODEL
    assert r.provider == "gemini" and r.provider_fallback_reason is None
    assert router.fallback_configured and router.breaker_states() == {
        GEN_MODEL: "closed",
        FALLBACK_MODEL: "closed",
    }


@pytest.mark.parametrize(
    ("primary", "reason"),
    [
        ([unavailable()] * 2, "unavailable"),
        ([rate_limited(30)], "rate_limited"),
        (
            [HttpError(429, "RESOURCE_EXHAUSTED", quota_ids=("GenerateRequestsPerDay-FreeTier",))],
            "quota_exhausted",
        ),
        ([HttpError(500, "INTERNAL")] * 2, "server_error"),
    ],
)
def test_transient_primary_failures_go_to_the_fallback_model(primary: list, reason: str) -> None:
    n = len(primary)  # the mock consumes the script
    router, api = _router({GEN_MODEL: primary, FALLBACK_MODEL: [OK]})
    r = _generate(router)
    assert api.models_sent() == [GEN_MODEL] * n + [FALLBACK_MODEL]
    assert r.model_requested == FALLBACK_MODEL and r.provider_fallback_reason == reason
    assert len(r.attempts) == n + 1  # both models' attempts are reported


@pytest.mark.parametrize("failure", [HttpError(400, "INVALID_ARGUMENT"), HttpError(403, "PERMISSION_DENIED")])
def test_request_and_key_errors_do_not_switch_models(failure: HttpError) -> None:
    router, api = _router({GEN_MODEL: [failure], FALLBACK_MODEL: [OK]})
    err = _fails(router)
    assert err.kind in {"bad_request", "auth"} and api.models_sent() == [GEN_MODEL]
    assert router.breaker_states()[GEN_MODEL] == "closed"


def test_when_both_models_fail_the_error_carries_both_attempts() -> None:
    router, _ = _router({GEN_MODEL: [unavailable()] * 2, FALLBACK_MODEL: [rate_limited(30)]})
    err = _fails(router)
    assert err.kind == "rate_limited" and err.model_requested == FALLBACK_MODEL
    assert err.primary_error_kind == "unavailable" and err.provider_fallback_reason == "unavailable"
    assert [a.status for a in err.attempts] == [503, 503, 429]


def test_open_primary_breaker_sends_turns_straight_to_the_fallback() -> None:
    # Threshold 2: two turns with a failing primary open its breaker; the third skips it.
    router, api = _router({GEN_MODEL: [unavailable()] * 4, FALLBACK_MODEL: [OK] * 3})
    _generate(router)
    _generate(router)
    assert router.breaker_states()[GEN_MODEL] == "open"
    sent = len(api.requests)
    r = _generate(router)
    assert api.models_sent()[sent:] == [FALLBACK_MODEL]  # the primary was not tried
    assert r.provider_fallback_reason == "primary_breaker_open"


def test_a_local_refusal_does_not_trip_the_breaker() -> None:
    clock = Clock()
    api = MockGemini(script={GEN_MODEL: [OK], FALLBACK_MODEL: [OK] * 3})
    primary = GeminiClient(
        ROUTER_SETTINGS, GEN_MODEL, client=api, clock=clock, limiter=RequestRateLimiter(1, clock)
    )
    fallback = GeminiClient(ROUTER_SETTINGS, FALLBACK_MODEL, client=api, clock=clock)
    router = GenerationRouter(ROUTER_SETTINGS, [primary, fallback])
    _generate(router)  # primary uses its one request this minute
    for _ in range(3):
        r = _generate(router)  # primary refused locally (nothing sent), fallback answers
        assert r.model_requested == FALLBACK_MODEL and r.provider_fallback_reason == "rate_limited"
    assert api.models_sent() == [GEN_MODEL, FALLBACK_MODEL, FALLBACK_MODEL, FALLBACK_MODEL]
    assert router.breaker_states()[GEN_MODEL] == "closed"


def test_an_exhausted_daily_quota_sends_later_turns_to_the_fallback_without_requests() -> None:
    quota = HttpError(429, "RESOURCE_EXHAUSTED", quota_ids=("GenerateRequestsPerDay-FreeTier",))
    router, api = _router({GEN_MODEL: [quota], FALLBACK_MODEL: [OK] * 3})
    for _ in range(3):
        r = _generate(router)
        assert r.model_requested == FALLBACK_MODEL and r.provider_fallback_reason == "quota_exhausted"
    # One request reached the exhausted primary; its cooldown refused the next two locally.
    assert api.models_sent() == [GEN_MODEL, FALLBACK_MODEL, FALLBACK_MODEL, FALLBACK_MODEL]


def test_a_fallback_out_for_the_day_does_not_hide_a_briefly_busy_primary() -> None:
    quota = HttpError(429, "RESOURCE_EXHAUSTED", quota_ids=("GenerateRequestsPerDay-FreeTier",))
    router, api = _router({GEN_MODEL: [unavailable()] * 4 + [OK], FALLBACK_MODEL: [quota]})
    for _ in range(2):  # the second turn's fallback is refused locally (its quota cooldown)
        err = _fails(router)
        assert err.kind == "unavailable" and err.model_requested == GEN_MODEL
        assert err.retry_after_s is None  # not the fallback's hours-long wait
    assert [a.status for a in err.attempts] == [503, 503]
    # The primary's breaker is now open, but nothing else can answer today: it is still tried.
    assert router.breaker_states()[GEN_MODEL] == "open"
    assert _generate(router).model_requested == GEN_MODEL
    assert api.models_sent().count(FALLBACK_MODEL) == 1


def test_no_fallback_when_the_deadline_is_spent() -> None:
    clock = Clock()

    def slow(_call: dict[str, Any]) -> None:
        clock.t += 20

    settings = ROUTER_SETTINGS.model_copy(update={"gemini_max_attempts": 1})
    api = MockGemini(script={GEN_MODEL: [unavailable()], FALLBACK_MODEL: [OK]}, on_request=slow)
    router = GenerationRouter(
        settings, [GeminiClient(settings, m, client=api) for m in settings.generation_models]
    )
    err = _fails(router, deadline=Deadline(25, clock=clock))
    assert err.kind == "unavailable" and err.provider_fallback_reason == "deadline_exceeded"
    assert api.models_sent() == [GEN_MODEL]


def test_single_model_routing_and_alternates() -> None:
    settings = SETTINGS.model_copy(update={"gemini_fallback_model": None})
    router, api = _router({GEN_MODEL: [unavailable()] * 2}, settings)
    assert not router.fallback_configured and router.alternate_model(GEN_MODEL) is None
    assert _fails(router).kind == "unavailable" and api.models_sent() == [GEN_MODEL] * 2

    two, _ = _router({})
    assert (
        two.alternate_model(GEN_MODEL) == FALLBACK_MODEL and two.alternate_model(FALLBACK_MODEL) == GEN_MODEL
    )
    assert two.alternate_model("other") is None


def test_model_override_pins_one_model_and_unknown_models_are_not_configured() -> None:
    router, api = _router({FALLBACK_MODEL: [OK]})
    r = _generate(router, model_override=FALLBACK_MODEL)
    assert api.models_sent() == [FALLBACK_MODEL] and r.model_requested == FALLBACK_MODEL
    err = _fails(router, model_override="gemini-unknown")
    assert err.kind == "not_configured" and err.model_requested == "gemini-unknown"

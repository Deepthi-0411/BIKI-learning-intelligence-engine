"""Per-turn generation request budget (TUTOR_MAX_GENERATION_REQUESTS). MOCKED Gemini.

Each layer is checked on its own: the budget object, the client (no first request and no retry
without budget), the router (no fallback without budget), the helpers (rewrite and concept query
run only when the answer keeps a request) and the tutor (no repair without budget; the worst
case of a turn stays within the cap).
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from app.core.config import Settings
from app.services.deadline import Deadline, RequestBudget
from app.services.gemini_provider import GeminiClient
from app.services.generation_router import GenerationRouter
from app.services.prompt_builder import Turn
from app.services.provider_http import ProviderError
from app.services.query_expander import QueryExpander
from app.services.query_rewriter import QueryRewriter
from app.services.rate_limiter import RequestRateLimiter
from tests.fakes import FALLBACK_MODEL, GEN_MODEL, GenResponse, MockGemini, unavailable
from tests.test_tutor import SETTINGS, _ask, _llm_json, _routed, _service, chunks  # noqa: F401

SCHEMA = {"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"]}
OK = GenResponse('{"a": "x"}')
ROUTER_SETTINGS = SETTINGS.model_copy(update={"gemini_fallback_model": FALLBACK_MODEL})


def _budget(limit: int | None, used: int = 0) -> Deadline:
    return Deadline(90, requests=RequestBudget(limit, used))


def _generate(llm: Any, deadline: Deadline) -> Any:
    return llm.generate_json(
        system_instruction="s", contents="q", response_json_schema=SCHEMA, deadline=deadline
    )


def _router(script: dict[str, list[Any]]) -> tuple[GenerationRouter, MockGemini]:
    api = MockGemini(script=script)
    clients = [
        GeminiClient(ROUTER_SETTINGS, m, client=api, sleep=api.sleeps.append)
        for m in ROUTER_SETTINGS.generation_models
    ]
    return GenerationRouter(ROUTER_SETTINGS, clients), api


# --------------------------------------------------------------------------- budget object


def test_budget_books_requests_until_the_limit() -> None:
    b = RequestBudget(2)
    assert b.left() == 2 and b.allows_helper()
    assert b.take() and b.left() == 1 and not b.allows_helper()  # a helper would leave nothing
    assert b.take() and b.exhausted() and b.left() == 0
    assert not b.take() and b.used == 2  # a refused take books nothing


def test_unlimited_budget_never_refuses() -> None:
    b = RequestBudget()
    assert all(b.take() for _ in range(50)) and b.left() is None and b.allows_helper()


def test_child_deadline_is_shorter_and_shares_the_request_budget() -> None:
    clock_t = [0.0]
    parent = Deadline(90, clock=lambda: clock_t[0], requests=RequestBudget(4))
    clock_t[0] = 80.0
    child = parent.child(20)
    assert child.remaining() == 10.0  # never past the parent
    assert child.requests is parent.requests
    child.requests.take()
    assert parent.requests.used == 1


# A database URL of its own: with _env_file=None nothing else configures one (a fresh clone has no
# database variables in the environment).
NO_ENV = {"_env_file": None, "database_url": "postgresql+psycopg://user:pw@localhost:5432/db"}


def test_setting_is_bounded_and_defaults_to_four() -> None:
    assert Settings(**NO_ENV).tutor_max_generation_requests == 4  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        Settings(**NO_ENV, tutor_max_generation_requests=0)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- client


def test_client_sends_nothing_when_the_turn_budget_is_spent() -> None:
    api = MockGemini(script=[OK])
    client = GeminiClient(SETTINGS, client=api, sleep=api.sleeps.append)
    with pytest.raises(ProviderError) as info:
        _generate(client, _budget(2, used=2))
    err = info.value
    assert err.kind == "request_budget_exhausted" and err.error_code == "turn_request_budget"
    assert err.attempts == [] and api.requests == []


def test_client_does_not_retry_past_the_budget() -> None:
    api = MockGemini(script=[unavailable(), OK])
    deadline = _budget(1)
    with pytest.raises(ProviderError) as info:
        _generate(GeminiClient(SETTINGS, client=api, sleep=api.sleeps.append), deadline)
    assert info.value.kind == "unavailable"  # the real error, not a budget error
    assert len(api.requests) == 1 and api.sleeps == [] and deadline.requests.used == 1


def test_each_sent_request_spends_one_unit_and_a_local_refusal_none() -> None:
    api = MockGemini(script=[unavailable(), OK, OK])
    deadline = _budget(4)
    _generate(GeminiClient(SETTINGS, client=api, sleep=api.sleeps.append), deadline)
    assert deadline.requests.used == 2  # one retry

    t = [0.0]
    limited = GeminiClient(
        SETTINGS, client=api, clock=lambda: t[0], limiter=RequestRateLimiter(1, lambda: t[0])
    )
    _generate(limited, deadline)
    with pytest.raises(ProviderError) as info:  # RPM budget refuses locally: nothing sent
        _generate(limited, deadline)
    assert info.value.error_code == "local_rpm_budget" and deadline.requests.used == 3


# --------------------------------------------------------------------------- router


def test_router_does_not_fall_back_without_budget() -> None:
    router, api = _router({GEN_MODEL: [unavailable()] * 2, FALLBACK_MODEL: [OK]})
    with pytest.raises(ProviderError) as info:
        _generate(router, _budget(2))
    assert info.value.kind == "unavailable" and info.value.provider_fallback_reason == "request_budget"
    assert api.models_sent() == [GEN_MODEL, GEN_MODEL]


def test_router_falls_back_when_one_request_is_left() -> None:
    router, api = _router({GEN_MODEL: [unavailable()] * 2, FALLBACK_MODEL: [OK]})
    r = _generate(router, _budget(3))
    assert r.model_requested == FALLBACK_MODEL and api.models_sent() == [GEN_MODEL, GEN_MODEL, FALLBACK_MODEL]


def test_a_budget_refusal_does_not_trip_the_breaker() -> None:
    router, _ = _router({})
    for _ in range(3):
        with pytest.raises(ProviderError) as info:
            _generate(router, _budget(1, used=1))
        assert info.value.kind == "request_budget_exhausted"
    assert router.breaker_states() == {GEN_MODEL: "closed", FALLBACK_MODEL: "closed"}


# --------------------------------------------------------------------------- helpers


def test_rewrite_is_skipped_when_it_would_leave_the_answer_nothing() -> None:
    api = MockGemini(script=[GenResponse('{"self_contained": false, "query": "x"}')])
    rewriter = QueryRewriter(SETTINGS, GeminiClient(SETTINGS, client=api))
    history = [Turn("student", "What is inertia?"), Turn("tutor", "Inertia is ...")]
    r = rewriter.rewrite("and mass?", history, _budget(1))
    assert r.method == "fallback" and r.fallback_reason == "request_budget"
    assert r.query == "What is inertia? and mass?" and api.requests == []


def test_concept_query_is_skipped_when_it_would_leave_the_answer_nothing() -> None:
    api = MockGemini(script=[GenResponse('{"in_scope": true, "query": "inertia"}')])
    expander = QueryExpander(SETTINGS, GeminiClient(SETTINGS, client=api))
    e = expander.expand("why do I lurch forward when the bus brakes?", 0.4, _budget(4, used=3))
    assert e.method == "failed" and e.reason == "request_budget" and api.requests == []


def test_helpers_spend_the_turn_budget() -> None:
    api = MockGemini(script=[GenResponse('{"self_contained": false, "query": "mass and inertia"}')])
    rewriter = QueryRewriter(SETTINGS, GeminiClient(SETTINGS, client=api))
    deadline = _budget(4)
    r = rewriter.rewrite("and mass?", [Turn("student", "What is inertia?")], deadline)
    assert r.method == "rewritten" and deadline.requests.used == 1


# --------------------------------------------------------------------------- tutor


def test_repair_is_skipped_when_the_budget_is_spent(chunks: list) -> None:  # noqa: F811
    service, api = _service(GenResponse("not json"), GenResponse(_llm_json()))
    a = _ask(service, deadline=_budget(1))
    assert a.status == "invalid_output" and len(api.requests) == 1
    w = a.diagnostics.warnings
    assert "repair_skipped: request budget" in w and "request_budget_exhausted" in w
    assert a.diagnostics.request_budget == 1


def test_default_turn_reports_its_budget(chunks: list) -> None:  # noqa: F811
    service, _ = _service(GenResponse(_llm_json()))
    d = _ask(service).diagnostics
    assert d.request_budget == SETTINGS.tutor_max_generation_requests == 4
    assert d.requests is not None and d.requests.generation == 1


def test_worst_case_turn_stays_within_the_cap(chunks: list) -> None:  # noqa: F811
    # Unbounded this turn sends 5: primary 503 x2, fallback (bad JSON), repair (bad schema), then the
    # other model once. With the default cap of 4 the last one is not sent.
    bad_schema = json.dumps({"status": "maybe", "answer_markdown": "x"})
    script = {
        GEN_MODEL: [unavailable()] * 2 + [GenResponse(_llm_json())],
        FALLBACK_MODEL: [GenResponse("not json"), GenResponse(bad_schema)],
    }
    service, api = _routed(script)
    a = _ask(service)
    assert len(api.requests) == 4 == a.diagnostics.requests.generation  # type: ignore[union-attr]
    assert api.models_sent() == [GEN_MODEL, GEN_MODEL, FALLBACK_MODEL, FALLBACK_MODEL]
    assert a.status == "invalid_output" and "request_budget_exhausted" in a.diagnostics.warnings

    roomy = SETTINGS.model_copy(update={"tutor_max_generation_requests": 5})
    service, api = _routed(
        {
            GEN_MODEL: [unavailable()] * 2 + [GenResponse(_llm_json())],
            FALLBACK_MODEL: [GenResponse("not json"), GenResponse(bad_schema)],
        },
        roomy,
    )
    a = _ask(service)
    assert a.status == "answered" and len(api.requests) == 5  # the alternate model rescued it

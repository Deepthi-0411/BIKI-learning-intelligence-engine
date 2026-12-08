"""Groq generation: model configuration, request shape, retry policy, error classes and
diagnostics. MOCKED tests: the real ``GroqClient`` runs against a scripted HTTP transport
(``tests.fakes.MockGroq``), so retries, backoff and error parsing are the client's own, but no
request reaches Groq. They do not verify any real model; tests/live/ does that.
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
from app.models import Message
from app.services.groq_client import GroqClient, strict_schema
from app.services.prompt_builder import Turn
from app.services.provider_http import ProviderError
from app.services.tutor_service import TutorService
from tests.fakes import (
    TEST_KEY,
    GenResponse,
    HttpError,
    MockCohere,
    MockGroq,
    contents_of,
    rate_limited,
    schema_rejected,
)
from tests.test_knowledge_store import _load_all, store  # noqa: F401  (fixture)
from tests.test_tutor import MODEL, SETTINGS, _llm_json, _service, chunks, embedder_for  # noqa: F401

SCHEMA = {"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"]}


def _client(*script: Any, **overrides: Any) -> tuple[GroqClient, MockGroq, list[float]]:
    api = MockGroq(*script)
    settings = SETTINGS.model_copy(update=overrides)
    return GroqClient(settings, transport=api.transport, sleep=api.sleeps.append), api, api.sleeps


def _generate(client: GroqClient, **kw: Any) -> Any:
    return client.generate_json(system_instruction="s", contents="q", response_json_schema=SCHEMA, **kw)


def _fails(client: GroqClient, **kw: Any) -> ProviderError:
    with pytest.raises(ProviderError) as info:
        _generate(client, **kw)
    return info.value


# --------------------------------------------------------------------------- model and request


def test_gpt_oss_120b_is_the_default_and_the_only_model_sent() -> None:
    client, api, _ = _client(GenResponse('{"a": "x"}'))
    r = _generate(client)
    assert SETTINGS.groq_generation_model == MODEL == "openai/gpt-oss-120b"
    assert api.models_sent() == [MODEL]
    assert r.model_requested == r.model_used == MODEL and json.loads(r.text) == {"a": "x"}
    assert r.model_version == "fp_test" and r.response_id == "chatcmpl-1" and r.request_id == "req_1"


def test_request_body_is_strict_structured_output() -> None:
    client, api, _ = _client(GenResponse('{"a": "x"}'))
    _generate(client, schema_name="tutor_output")
    body = api.bodies()[0]
    assert body["messages"] == [{"role": "system", "content": "s"}, {"role": "user", "content": "q"}]
    fmt = body["response_format"]
    assert fmt["type"] == "json_schema" and fmt["json_schema"]["name"] == "tutor_output"
    assert fmt["json_schema"]["strict"] is True
    assert fmt["json_schema"]["schema"]["additionalProperties"] is False
    assert body["max_completion_tokens"] == 2048 and body["reasoning_effort"] == "low"
    assert "temperature" not in body and "stream" not in body and "tools" not in body
    assert api.requests[0].url == "https://api.groq.com/openai/v1/chat/completions"
    assert api.requests[0].headers["authorization"] == f"Bearer {TEST_KEY}"


def test_per_call_completion_cap_can_reduce_but_not_raise_the_configured_cap() -> None:
    for requested, expected in ((512, 512), (4096, 2048)):
        client, api, _ = _client(GenResponse('{"a": "x"}'))
        _generate(client, max_completion_tokens=requested)
        assert api.bodies()[0]["max_completion_tokens"] == expected


def test_strict_schema_closes_nested_objects_and_needs_every_property_required() -> None:
    nested = {
        "type": "object",
        "properties": {"c": {"type": "array", "items": SCHEMA}},
        "required": ["c"],
    }
    out = strict_schema(nested)
    assert (
        out["additionalProperties"] is False
        and out["properties"]["c"]["items"]["additionalProperties"] is False
    )
    assert "additionalProperties" not in SCHEMA  # the input is not changed
    with pytest.raises(ValueError, match="required"):
        strict_schema({"type": "object", "properties": {"a": {"type": "string"}}, "required": []})


def test_model_ids_and_retry_policy_come_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name, value in {
        "GROQ_GENERATION_MODEL": "env-model-a",
        "GROQ_MAX_ATTEMPTS": "4",
        "GROQ_RETRY_INITIAL_DELAY_S": "0.5",
        "GROQ_RETRY_MAX_DELAY_S": "6",
        "GROQ_RETRY_JITTER_S": "0",
        "GROQ_TIMEOUT_S": "40",
        "GROQ_REASONING_EFFORT": "low",
        "GROQ_TEMPERATURE": "0.2",
    }.items():
        monkeypatch.setenv(name, value)
    s = Settings(app_env="test", groq_api_key=TEST_KEY)
    api = MockGroq(*[HttpError(503)] * 4)
    client = GroqClient(s, transport=api.transport, sleep=api.sleeps.append)
    p = client.policy
    assert (p.max_attempts, p.initial_delay_s, p.max_delay_s, p.timeout_s) == (4, 0.5, 6.0, 40)
    with pytest.raises(ProviderError):
        _generate(client)
    assert api.models_sent() == ["env-model-a"] * 4 and api.sleeps == [0.5, 1.0, 2.0]
    assert api.bodies()[0]["reasoning_effort"] == "low" and api.bodies()[0]["temperature"] == 0.2


def test_retries_are_bounded_by_configuration() -> None:
    with pytest.raises(ValueError):
        Settings(app_env="test", groq_max_attempts=0)
    with pytest.raises(ValueError):
        Settings(app_env="test", groq_max_attempts=6)


def test_a_missing_key_is_not_configured() -> None:
    with pytest.raises(ProviderError) as info:
        GroqClient(Settings(app_env="test", groq_api_key=None))
    assert info.value.kind == "not_configured"


# --------------------------------------------------------------------------- transient errors


def test_503_is_retried_with_bounded_attempts_then_fails() -> None:
    client, api, _ = _client(*[HttpError(503)] * 5, groq_max_attempts=3)
    e = _fails(client)
    assert e.kind == "unavailable" and e.status_code == 503
    assert len(api.requests) == 3 and len(api.script) == 2  # stopped after 3 attempts
    assert [a.status for a in e.attempts] == [503, 503, 503] and e.retries == 2


def test_503_then_success_recovers_within_the_same_call() -> None:
    client, _api, _ = _client(HttpError(503), HttpError(502), GenResponse('{"a": "x"}'))
    r = _generate(client)
    assert [a.status for a in r.attempts] == [503, 502, 200] and r.retries == 2
    assert r.http_status == 200 and r.response_id == "chatcmpl-3"


@pytest.mark.parametrize(
    "failure",
    [HttpError(504), HttpError(500), HttpError(498), httpx.ReadTimeout("slow"), httpx.ConnectError("down")],
)
def test_timeouts_5xx_flex_capacity_and_transport_errors_are_retried(failure: Any) -> None:
    client, api, _ = _client(failure, GenResponse('{"a": "x"}'))
    r = _generate(client)
    assert len(api.requests) == 2 and r.retries == 1
    assert r.attempts[0].status == (failure.code if isinstance(failure, HttpError) else None)
    assert r.attempts[0].error == (None if isinstance(failure, HttpError) else type(failure).__name__)


def test_persistent_504_is_a_timeout_error() -> None:
    client, api, _ = _client(*[HttpError(504)] * 3)
    e = _fails(client)
    assert e.kind == "timeout" and e.status_code == 504 and len(api.requests) == 3


def test_backoff_is_exponential_and_capped() -> None:
    client, _, sleeps = _client(
        *[HttpError(503)] * 3,
        groq_retry_initial_delay_s=1,
        groq_retry_max_delay_s=1.5,
        groq_retry_jitter_s=0,
    )
    _fails(client)
    assert sleeps == [1.0, 1.5]


def test_max_attempts_argument_can_only_lower_the_attempt_count() -> None:
    client, api, _ = _client(*[HttpError(503)] * 5)
    _fails(client, max_attempts=1)
    assert len(api.requests) == 1
    _fails(client, max_attempts=9)
    assert len(api.requests) == 1 + 3


# --------------------------------------------------------------------------- rate limits


def test_429_with_short_retry_after_waits_then_succeeds() -> None:
    client, api, sleeps = _client(rate_limited(2), GenResponse('{"a": "x"}'))
    r = _generate(client)
    assert sleeps == [2.0] and len(api.requests) == 2 and r.http_status == 200


def test_429_records_the_documented_rate_limit_headers() -> None:
    client, _, _ = _client(
        rate_limited(1, **{"x-ratelimit-reset-tokens": "7.66s", "x-ratelimit-limit-tokens": "8000"}),
        GenResponse('{"a": "x"}'),
    )
    r = _generate(client)
    assert r.attempts[0].rate_limit == {
        "retry-after": "1",
        "x-ratelimit-limit-tokens": "8000",
        "x-ratelimit-remaining-requests": "0",
        "x-ratelimit-reset-tokens": "7.66s",
    }
    assert r.attempts[1].rate_limit is None


def test_429_until_the_attempts_run_out_is_rate_limited() -> None:
    client, api, sleeps = _client(*[rate_limited(1)] * 3)
    e = _fails(client)
    assert e.kind == "rate_limited" and sleeps == [1.0, 1.0] and len(api.requests) == 3


def test_429_with_long_retry_after_fails_at_once_with_retry_after() -> None:
    client, api, sleeps = _client(rate_limited(45))
    e = _fails(client)
    assert e.kind == "rate_limited" and e.retry_after_s == 45.0
    assert sleeps == [] and len(api.requests) == 1


# --------------------------------------------------------------------------- permanent errors


def _clocked(*script: Any, **overrides: Any) -> tuple[GroqClient, MockGroq, list[float]]:
    """A client on a fake clock that advances when it sleeps."""
    api = MockGroq(*script)
    now = [0.0]

    def sleep(seconds: float) -> None:
        api.sleeps.append(seconds)
        now[0] += seconds

    settings = SETTINGS.model_copy(update=overrides)
    client = GroqClient(settings, transport=api.transport, sleep=sleep, clock=lambda: now[0])
    return client, api, now


def test_a_long_429_starts_a_cooldown_and_the_next_call_sends_nothing() -> None:
    client, api, now = _clocked(rate_limited(20), GenResponse('{"a": "x"}'))
    first = _fails(client)
    assert first.kind == "rate_limited" and first.retry_after_s == 20 and len(api.requests) == 1
    now[0] += 5  # 15 s of the cooldown left: more than GROQ_RATE_LIMIT_MAX_WAIT_S (10)
    second = _fails(client)
    assert second.kind == "rate_limited" and second.attempts == [] and second.status_code is None
    assert second.retry_after_s == 15.0 and "no request sent" in str(second)
    assert len(api.requests) == 1 and api.sleeps == []  # nothing sent, nothing slept


def test_a_short_remaining_cooldown_is_waited_once_then_the_call_is_sent() -> None:
    client, api, now = _clocked(rate_limited(20), GenResponse('{"a": "x"}'))
    _fails(client)
    now[0] += 14  # 6 s left: within the 10 s maximum wait
    r = _generate(client)
    assert r.text == '{"a": "x"}' and api.sleeps == [6.0] and len(api.requests) == 2
    assert r.attempts[0].waited_s == 6.0  # recorded on the attempt it delayed


def test_an_expired_cooldown_does_not_delay_the_next_call() -> None:
    client, api, now = _clocked(rate_limited(20), GenResponse('{"a": "x"}'))
    _fails(client)
    now[0] += 21
    r = _generate(client)
    assert api.sleeps == [] and r.attempts[0].waited_s is None and client.cooldown_remaining() == 0


def test_a_cooldown_wait_that_would_overrun_the_deadline_is_not_started() -> None:
    from app.services.deadline import Deadline

    client, api, now = _clocked(rate_limited(20), GenResponse('{"a": "x"}'))
    _fails(client)
    now[0] += 14  # 6 s left, but the request has only 12 s: 6 + 10 (one attempt) does not fit
    e = _fails(client, deadline=Deadline(12, clock=lambda: now[0]))
    assert e.kind == "rate_limited" and e.attempts == [] and len(api.requests) == 1


def test_a_429_without_retry_after_starts_no_cooldown() -> None:
    client, _, _ = _clocked(rate_limited(None), GenResponse('{"a": "x"}'), groq_max_attempts=1)
    _fails(client)
    assert client.cooldown_remaining() == 0 and _generate(client).text == '{"a": "x"}'


def test_rate_limit_headers_are_recorded_on_successful_responses_too() -> None:
    headers = {"x-ratelimit-remaining-tokens": "4321", "x-ratelimit-reset-tokens": "7.66s", "x-other": "1"}
    client, _, _ = _client(GenResponse('{"a": "x"}', headers=headers))
    r = _generate(client)
    assert r.attempts[0].rate_limit == {
        "x-ratelimit-remaining-tokens": "4321",
        "x-ratelimit-reset-tokens": "7.66s",
    }


def test_the_tutor_does_not_send_a_generation_during_a_cooldown(chunks: list) -> None:  # noqa: F811
    service, api = _service(GenResponse(_llm_json()))
    service.llm._start_cooldown(25)
    a = service.answer(None, "What is Newton's second law?")  # type: ignore[arg-type]
    d = a.diagnostics
    assert a.status == "provider_error" and api.requests == []
    assert d.error_category == "rate_limited" and d.retry_after_s is not None and 20 < d.retry_after_s <= 25
    assert "generation_not_sent: rate_limit_cooldown" in d.warnings and d.attempts == 0


@pytest.mark.parametrize("failure", [HttpError(401, error_type="invalid_api_key"), HttpError(403)])
def test_invalid_api_key_is_auth_and_not_retried(failure: HttpError, caplog: Any) -> None:
    client, api, _ = _client(failure, GenResponse('{"a": "x"}'))
    with caplog.at_level(logging.DEBUG):
        e = _fails(client)
    assert e.kind == "auth" and len(api.requests) == 1
    assert TEST_KEY not in caplog.text and TEST_KEY not in str(e)
    assert failure.error_type in str(e) and "scripted error" not in str(e)  # type, never body text


def test_unknown_model_id_is_model_not_found_and_not_retried() -> None:
    client, api, _ = _client(
        HttpError(404, error_type="model_not_found"), groq_generation_model="no-such-model"
    )
    e = _fails(client)
    assert e.kind == "model_not_found" and len(api.requests) == 1
    assert e.model_requested == e.model_used == "no-such-model"


@pytest.mark.parametrize("code", [400, 413, 422])
def test_malformed_request_is_not_retried(code: int) -> None:
    client, api, _ = _client(HttpError(code))
    e = _fails(client)
    assert e.kind == "bad_request" and len(api.requests) == 1


def test_error_body_is_captured_safely() -> None:
    """Code, type, param and a redacted, truncated message: never the key or the model output."""
    failed = '{"status": "answered", "answer_markdown": "secret model output"'
    key_echo = HttpError(
        400,
        error_type="invalid_request_error",
        error_code="json_validate_failed",
        message="Bad output for key gsk_ABCDEFGHIJKLMNOP1234 " + "x" * 400,
        failed_generation=failed,
    )
    client, api, _ = _client(key_echo)
    e = _fails(client)
    body = e.attempts[0].error_body
    assert body is not None and len(api.requests) == 1
    assert (body["type"], body["code"], body["failed_generation_chars"]) == (
        "invalid_request_error",
        "json_validate_failed",
        len(failed),
    )
    assert "gsk_" not in body["message"] and "[redacted]" in body["message"] and len(body["message"]) <= 300
    assert "secret model output" not in str(e.attempts[0].as_dict()) and "secret model output" not in str(e)
    assert e.failed_generation == failed  # kept in memory for the repair only
    assert (e.error_code, e.error_type) == ("json_validate_failed", "invalid_request_error")
    assert "(400, json_validate_failed)" in str(e)


def test_the_organisation_id_in_a_tokens_per_day_429_is_redacted() -> None:
    """Groq's TPD 429 message names the account's organisation; it must not reach diagnostics."""
    tpd = HttpError(
        429,
        headers={"retry-after": "900"},
        error_type="tokens",
        error_code="rate_limit_exceeded",
        message=(
            "Rate limit reached for model `openai/gpt-oss-120b` in organization `org_01abcdefghTEST` "
            "service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 199000, Requested 2800."
        ),
    )
    client, _, _ = _client(tpd)
    e = _fails(client)
    body = e.attempts[0].error_body
    assert e.kind == "rate_limited" and body is not None
    assert "org_01abcdefghTEST" not in str(e.attempts[0].as_dict()) and "org_" not in body["message"]
    assert "tokens per day (TPD): Limit 200000" in body["message"]  # the useful part stays


def test_error_body_summary_keeps_only_safe_fields() -> None:
    client, _, _ = _client(HttpError(502))
    e = _fails(client, max_attempts=1)
    assert e.attempts[0].error_body == {"type": "scripted_error", "message": "scripted error"}


def test_a_schema_rejection_is_a_bad_request_and_not_retried_by_the_client() -> None:
    client, api, _ = _client(schema_rejected("{}"), GenResponse('{"a": "x"}'))
    e = _fails(client)
    assert e.kind == "bad_request" and e.status_code == 400 and len(api.requests) == 1


def test_no_other_model_is_ever_tried() -> None:
    client, api, _ = _client(*[HttpError(503)] * 3)
    _fails(client)
    assert set(api.models_sent()) == {MODEL}  # no multi-provider or multi-model fallback


# --------------------------------------------------------------------------- empty / blocked


@pytest.mark.parametrize(
    ("finish", "kind"), [("stop", "empty"), ("length", "empty"), ("content_filter", "blocked")]
)
def test_empty_content_is_an_error_not_an_answer(finish: str, kind: str) -> None:
    client, api, _ = _client(GenResponse("", finish_reason=finish))
    e = _fails(client)
    assert e.kind == kind and len(api.requests) == 1 and e.status_code == 200
    assert finish in str(e)


def test_usage_includes_reasoning_tokens_when_reported() -> None:
    client, _, _ = _client(GenResponse('{"a": "x"}', usage=(321, 45, None)))
    r = _generate(client)
    assert (r.usage.input_tokens, r.usage.output_tokens, r.usage.thoughts_tokens) == (321, 45, None)


# --------------------------------------------------------------------------- tutor output checks


def test_structured_output_with_wrong_types_gets_one_repair(chunks: list) -> None:  # noqa: F811
    wrong = _llm_json(hint_level="two", citations="E1")
    service, api = _service(GenResponse(wrong), GenResponse(_llm_json()))
    a = service.answer(None, "What is Newton's second law?")  # type: ignore[arg-type]
    assert a.status == "answered" and a.diagnostics.repair_attempted and len(api.requests) == 2
    assert any(w.startswith("format_repair: schema mismatch") for w in a.diagnostics.warnings)


def test_schema_rejection_gets_one_repair_from_the_failed_generation(chunks: list) -> None:  # noqa: F811
    failed = _llm_json(hint_level="two")  # what the model produced, rejected by Groq's validator
    service, api = _service(schema_rejected(failed), GenResponse(_llm_json()))
    a = service.answer(None, "Will a moving object keep going forever?")  # type: ignore[arg-type]
    d = a.diagnostics
    assert a.status == "answered" and d.repair_attempted and len(api.requests) == 2
    assert "generation_rejected: json_validate_failed (400)" in d.warnings
    assert "schema_repair: failed_generation" in d.warnings
    assert d.error_code == "json_validate_failed" and d.provider_error is None
    assert [x["status"] for x in d.attempt_log] == [400, 200] and d.attempts == 2 and d.retries == 0
    assert d.attempt_log[0]["error_body"]["code"] == "json_validate_failed"
    repair = contents_of(api.bodies()[1])
    assert '"hint_level": "two"' in repair and "json_validate_failed" in repair  # the repair prompt
    assert [c.evidence_id for c in a.citations] == ["E1", "E2"]  # citations still checked


@pytest.mark.parametrize("failed", ["", None])  # "" is what Groq sent live; None: field absent
def test_schema_rejection_without_failed_output_regenerates_once(
    chunks: list,  # noqa: F811
    failed: str | None,
) -> None:
    service, api = _service(schema_rejected(failed), GenResponse(_llm_json()))
    a = service.answer(None, "What is Newton's second law?")  # type: ignore[arg-type]
    assert a.status == "answered" and "schema_repair: regenerate" in a.diagnostics.warnings
    first, second = api.bodies()
    assert contents_of(first) == contents_of(second)  # the same tutor prompt, sent once more


def test_a_second_schema_rejection_is_invalid_output_without_a_third_call(chunks: list) -> None:  # noqa: F811
    service, api = _service(schema_rejected("{"), schema_rejected("{"), GenResponse(_llm_json()))
    a = service.answer(None, "What is Newton's second law?")  # type: ignore[arg-type]
    assert a.status == "invalid_output" and len(api.requests) == 2
    assert a.citations == [] and a.evidence and a.answer.startswith("The tutor's reply could not be checked")
    assert a.diagnostics.attempts == 2 and a.diagnostics.error_code == "json_validate_failed"


def test_repaired_output_that_still_fails_parsing_gets_no_second_repair(chunks: list) -> None:  # noqa: F811
    service, api = _service(schema_rejected("{"), GenResponse("not json"), GenResponse(_llm_json()))
    a = service.answer(None, "What is Newton's second law?")  # type: ignore[arg-type]
    assert a.status == "invalid_output" and len(api.requests) == 2
    assert "repair_failed: output still invalid after the schema repair" in a.diagnostics.warnings


@pytest.mark.parametrize(
    "failure",
    [
        HttpError(400, error_type="invalid_request_error", error_code="context_length_exceeded"),
        HttpError(400, error_type="invalid_request_error"),
        HttpError(422, error_type="invalid_request_error", error_code="json_validate_failed"),
        HttpError(413),
    ],
)
def test_other_client_errors_are_not_repaired_or_retried(chunks: list, failure: HttpError) -> None:  # noqa: F811
    service, api = _service(failure, GenResponse(_llm_json()))
    a = service.answer(None, "What is Newton's second law?")  # type: ignore[arg-type]
    assert a.status == "provider_error" and len(api.requests) == 1 and not a.diagnostics.repair_attempted
    assert a.diagnostics.error_category == "bad_request"


def test_schema_repair_is_skipped_when_the_deadline_is_spent(
    chunks: list,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.services.deadline import Deadline

    clock = [0.0]

    def advance(request: Any) -> None:
        clock[0] += 85.0  # the rejected generation used almost the whole 90 s budget

    service, api = _service(schema_rejected("{}"), GenResponse(_llm_json()))
    api.on_request = advance
    deadline = Deadline(90.0, clock=lambda: clock[0])
    a = service.answer(None, "What is Newton's second law?", deadline=deadline)  # type: ignore[arg-type]
    assert a.status == "invalid_output" and len(api.requests) == 1
    assert "repair_skipped: request deadline" in a.diagnostics.warnings
    assert a.diagnostics.attempts == 1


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


# --------------------------------------------------------------------------- no duplicates


@pytest.fixture
def loaded(store: sessionmaker[Session]) -> Iterator[sessionmaker[Session]]:  # noqa: F811
    _load_all(store, embedder_for())
    yield store


def test_failed_generation_retries_only_generation_and_writes_nothing(
    loaded: sessionmaker[Session],
) -> None:
    settings = SETTINGS.model_copy(update={"retrieval_min_score": 0.3})
    embed_api = MockCohere()
    api = MockGroq(*[HttpError(503)] * 3)
    service = TutorService(
        settings,
        embedder_for(settings, embed_api),
        GroqClient(settings, transport=api.transport, sleep=api.sleeps.append),
    )
    history = [Turn("student", "What is inertia?"), Turn("tutor", "Inertia is ...")]
    question = "tendency of a body to resist a change in its state of rest"
    with loaded() as db:
        before = db.scalar(select(func.count()).select_from(Message))
        a = service.answer(db, question, "learn", history)
        after = db.scalar(select(func.count()).select_from(Message))
    assert a.status == "provider_error" and a.diagnostics.attempts == 3
    assert before == after  # nothing persisted for a failed turn
    assert len(embed_api.embed_bodies()) == 1  # retrieval ran once; only generation was retried
    bodies = api.bodies()
    assert bodies[0] == bodies[1] == bodies[2]  # every retry sends the identical request
    text = contents_of(bodies[0])
    assert text.count("<student_question>") == 1 and text.count("<turn ") == 2
    assert f"<student_question>\n{question}\n</student_question>" in text
    assert [t.text for t in history] == ["What is inertia?", "Inertia is ..."]  # caller's history untouched


# --------------------------------------------------------------------------- diagnostics


def test_diagnostics_report_measured_attempt_details(chunks: list, caplog: Any) -> None:  # noqa: F811
    service, _ = _service(HttpError(503), GenResponse(_llm_json(), usage=(321, 45, 6)))
    with caplog.at_level(logging.INFO):
        a = service.answer(None, "What is Newton's second law?")  # type: ignore[arg-type]
    d = a.diagnostics
    assert d.model_requested == d.model_used == MODEL
    assert d.http_status == 200 and d.response_id == "chatcmpl-2" and d.request_id == "req_2"
    assert d.attempts == 2 and d.retries == 1 and d.error_category is None
    assert [(x["status"], x["model"], x["method"]) for x in d.attempt_log] == [
        (503, MODEL, "chat.completions"),
        (200, MODEL, "chat.completions"),
    ]
    assert all(x["latency_ms"] is not None for x in d.attempt_log)
    assert (d.tokens.input, d.tokens.output, d.tokens.thoughts) == (321, 45, 6)
    assert d.latency_ms["retrieval"] is not None and d.latency_ms["generation"] is not None
    event = next(r for r in caplog.records if getattr(r, "event", None) == "groq_generation")
    assert event.attempts == 2 and event.http_statuses == [503, 200]  # type: ignore[attr-defined]
    assert TEST_KEY not in caplog.text and TEST_KEY not in a.model_dump_json()


def test_failure_diagnostics_report_category_status_and_retry_after(chunks: list) -> None:  # noqa: F811
    service, _ = _service(rate_limited(40))
    a = service.answer(None, "What is Newton's second law?")  # type: ignore[arg-type]
    d = a.diagnostics
    assert a.status == "provider_error" and d.error_category == "rate_limited"
    assert d.http_status == 429 and d.retry_after_s == 40.0 and d.attempts == 1 and d.retries == 0
    assert d.model_used == MODEL
    assert d.attempt_log[0]["rate_limit"]["retry-after"] == "40"

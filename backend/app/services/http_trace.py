"""Record every HTTP attempt the Gemini SDK makes, including the SDK's own retries.

The SDK sends each attempt through the ``httpx.Client`` given in ``HttpOptions.httpx_client``
(google-genai 3.7: ``build_request`` + ``send``). Event hooks on that client see every request
and response, so the application knows, per logical call:

* the model ID actually sent (parsed from the request URL, not taken from configuration),
* how many attempts were made (retries = attempts - 1),
* each attempt's HTTP status, latency and ``Server-Timing`` header.

Nothing else is recorded: no headers that could carry the API key, no request or response bodies.
Records are collected in a context variable, so concurrent calls in different threads or tasks
never mix.
"""

from __future__ import annotations

import re
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field
from typing import Any

import httpx

_MODEL_IN_URL = re.compile(r"/models/([^/:?]+):([A-Za-z]+)")


@dataclass
class Attempt:
    model: str | None
    method: str | None
    status: int | None = None
    latency_ms: float | None = None
    server_timing: str | None = None
    error: str | None = None  # transport error class, when no response arrived

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Trace:
    attempts: list[Attempt] = field(default_factory=list)
    _started: dict[int, float] = field(default_factory=dict)

    @property
    def model_sent(self) -> str | None:
        return self.attempts[-1].model if self.attempts else None

    @property
    def last_status(self) -> int | None:
        return self.attempts[-1].status if self.attempts else None

    @property
    def server_timing(self) -> str | None:
        return next((a.server_timing for a in reversed(self.attempts) if a.server_timing), None)


_current: ContextVar[Trace | None] = ContextVar("gemini_http_trace", default=None)


@contextmanager
def tracing() -> Iterator[Trace]:
    """Collect the attempts of the SDK calls made inside this block."""
    trace = Trace()
    token = _current.set(trace)
    try:
        yield trace
    finally:
        # Requests that never got a response (timeouts, connection errors) are still attempts.
        for attempt in trace.attempts:
            if attempt.status is None and attempt.error is None:
                attempt.error = "no_response"
        _current.reset(token)


def _on_request(request: httpx.Request) -> None:
    trace = _current.get()
    if trace is None:
        return
    match = _MODEL_IN_URL.search(request.url.path)
    trace.attempts.append(
        Attempt(model=match.group(1) if match else None, method=match.group(2) if match else None)
    )
    trace._started[id(request)] = time.perf_counter()


def _on_response(response: httpx.Response) -> None:
    trace = _current.get()
    if trace is None or not trace.attempts:
        return
    started = trace._started.pop(id(response.request), None)
    attempt = trace.attempts[-1]
    attempt.status = response.status_code
    attempt.latency_ms = round((time.perf_counter() - started) * 1000, 1) if started else None
    attempt.server_timing = response.headers.get("server-timing")


def traced_httpx_client(**kwargs: Any) -> httpx.Client:
    """An ``httpx.Client`` for ``HttpOptions.httpx_client`` that records attempts."""
    return httpx.Client(event_hooks={"request": [_on_request], "response": [_on_response]}, **kwargs)

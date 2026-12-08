"""A small in-process circuit breaker for one dependency.

Used for the Gemini embedding API and for each Gemini generation model in the router.

* closed: calls go through. Each failed *logical call* (after its own retries) counts; a success
  resets the count. ``failure_threshold`` consecutive failures open the breaker.
* open: calls are refused at once, without any HTTP request, for ``reset_after_s`` seconds.
* half-open: after that, exactly one trial call is allowed. Success closes the breaker; failure
  opens it again for another ``reset_after_s``.

State lives in this process only: with several API workers each has its own breaker. Thread-safe.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from typing import Any, Literal

BreakerState = Literal["closed", "open", "half_open"]


class CircuitBreaker:
    def __init__(
        self,
        name: str,
        failure_threshold: int,
        reset_after_s: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if failure_threshold < 1:
            raise ValueError("failure_threshold must be at least 1")
        self.name = name
        self.failure_threshold = failure_threshold
        self.reset_after_s = reset_after_s
        self._clock = clock
        self._lock = threading.Lock()
        self._failures = 0
        self._opened_at: float | None = None
        self._trial_in_flight = False

    @property
    def state(self) -> BreakerState:
        with self._lock:
            return self._state()

    def _state(self) -> BreakerState:
        if self._opened_at is None:
            return "closed"
        if self._clock() - self._opened_at >= self.reset_after_s:
            return "half_open"
        return "open"

    def allow(self) -> bool:
        """Whether a call may start now. In half-open state only one trial call is allowed."""
        with self._lock:
            state = self._state()
            if state == "closed":
                return True
            if state == "half_open" and not self._trial_in_flight:
                self._trial_in_flight = True
                return True
            return False

    def retry_after_s(self) -> float | None:
        with self._lock:
            if self._opened_at is None:
                return None
            return max(0.0, self.reset_after_s - (self._clock() - self._opened_at))

    def record_success(self) -> None:
        with self._lock:
            self._failures = 0
            self._opened_at = None
            self._trial_in_flight = False

    def record_failure(self) -> None:
        with self._lock:
            self._failures += 1
            if self._trial_in_flight or self._failures >= self.failure_threshold:
                self._opened_at = self._clock()
            self._trial_in_flight = False

    def release(self) -> None:
        """End a call that neither succeeded nor failed for availability reasons (e.g. a bad request)."""
        with self._lock:
            self._trial_in_flight = False

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "name": self.name,
                "state": self._state(),
                "consecutive_failures": self._failures,
                "failure_threshold": self.failure_threshold,
                "reset_after_s": self.reset_after_s,
            }

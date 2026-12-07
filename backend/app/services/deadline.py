"""A per-request time budget shared by the embedding and generation calls of one tutor answer.

Every Gemini HTTP attempt carries its timeout to the server as ``X-Server-Timeout``, and the
server rejects values under 10 s (verified 2026-12-07). So an attempt is only started when at
least ``SERVER_MIN_TIMEOUT_S`` remain, and its timeout is cut to the time left.

The httpx timeout applies per phase (connect, write, read, pool), so one attempt can in theory
run past its timeout; the server-side deadline sent with it bounds the normal case. The budget
is checked again before every retry and every wait, so no new work starts after it is spent.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field

SERVER_MIN_TIMEOUT_S = 10.0


@dataclass(frozen=True)
class AttemptPlan:
    timeout_s: float  # per attempt
    attempts: int  # including the first


@dataclass
class Deadline:
    budget_s: float
    clock: Callable[[], float] = time.monotonic
    started: float = field(init=False)

    def __post_init__(self) -> None:
        self.started = self.clock()

    def remaining(self) -> float:
        return max(0.0, self.budget_s - (self.clock() - self.started))

    def elapsed(self) -> float:
        return self.clock() - self.started

    def can_start_attempt(self) -> bool:
        return self.remaining() >= SERVER_MIN_TIMEOUT_S

    def plan(self, timeout_s: float, max_attempts: int, max_wait_s: float) -> AttemptPlan | None:
        """The largest number of attempts (at most ``max_attempts``) whose worst case fits.

        Worst case of n attempts: n * timeout + (n - 1) * max_wait. ``None`` when not even one
        attempt of at least ``SERVER_MIN_TIMEOUT_S`` fits.
        """
        left = self.remaining()
        if left < SERVER_MIN_TIMEOUT_S:
            return None
        timeout = min(float(timeout_s), left)
        fits = math.floor((left + max_wait_s) / (timeout + max_wait_s)) if timeout + max_wait_s > 0 else 1
        return AttemptPlan(timeout, max(1, min(max_attempts, fits)))

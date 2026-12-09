"""A per-request time budget shared by the rewrite, embedding and generation calls of one answer.

An HTTP attempt is only started when at least ``MIN_ATTEMPT_S`` remain (an attempt with less time
than that would rarely finish a generation), and its timeout is cut to the time left.

The httpx timeout applies per phase (connect, write, read, pool), so one attempt can in theory
run somewhat past its timeout. The budget is checked again before every retry and every wait,
so no new work starts after it is spent.

``Deadline.requests`` is the second budget of a turn: the number of generation requests (HTTP
calls to Gemini ``generate_content``, retries and fallbacks included) the turn may send
(``TUTOR_MAX_GENERATION_REQUESTS``). Time alone does not bound it: on the free tier, each request
spends one slot of a per-minute and per-day quota, and a turn that rewrites, expands, retries,
falls back and repairs could otherwise send up to 10. ``child`` derives a shorter time budget
for a helper call that shares the parent's request budget.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field

MIN_ATTEMPT_S = 10.0


@dataclass(frozen=True)
class AttemptPlan:
    timeout_s: float  # per attempt
    attempts: int  # including the first


@dataclass
class RequestBudget:
    """How many generation requests one turn may still send. ``limit=None``: unlimited."""

    limit: int | None = None
    used: int = 0

    def left(self) -> int | None:
        return None if self.limit is None else max(0, self.limit - self.used)

    def exhausted(self) -> bool:
        return self.limit is not None and self.used >= self.limit

    def take(self) -> bool:
        """Book one request; ``False`` (nothing booked) when the budget is spent."""
        if self.exhausted():
            return False
        self.used += 1
        return True

    def allows_helper(self) -> bool:
        """A helper call (rewrite, concept query) may run only if the answer keeps a request."""
        left = self.left()
        return left is None or left >= 2


@dataclass
class Deadline:
    budget_s: float
    clock: Callable[[], float] = time.monotonic
    requests: RequestBudget = field(default_factory=RequestBudget)
    started: float = field(init=False)

    def __post_init__(self) -> None:
        self.started = self.clock()

    def remaining(self) -> float:
        return max(0.0, self.budget_s - (self.clock() - self.started))

    def elapsed(self) -> float:
        return self.clock() - self.started

    def child(self, budget_s: float) -> Deadline:
        """A shorter time budget (never past this one) that spends the same request budget."""
        return Deadline(min(budget_s, self.remaining()), clock=self.clock, requests=self.requests)

    def can_start_attempt(self) -> bool:
        return self.remaining() >= MIN_ATTEMPT_S

    def plan(self, timeout_s: float, max_attempts: int, max_wait_s: float) -> AttemptPlan | None:
        """The largest number of attempts (at most ``max_attempts``) whose worst case fits.

        Worst case of n attempts: n * timeout + (n - 1) * max_wait. ``None`` when not even one
        attempt of at least ``MIN_ATTEMPT_S`` fits.
        """
        left = self.remaining()
        if left < MIN_ATTEMPT_S:
            return None
        timeout = min(float(timeout_s), left)
        fits = math.floor((left + max_wait_s) / (timeout + max_wait_s)) if timeout + max_wait_s > 0 else 1
        return AttemptPlan(timeout, max(1, min(max_attempts, fits)))

"""Client-side request pacing for one Gemini model (sliding 60-second window).

The Gemini API enforces requests-per-minute per model and project; going over it returns 429
and, on the free tier, can also burn the per-day request quota on rejected calls. This limiter
keeps the process under a configured ``GEMINI_REQUESTS_PER_MINUTE`` *before* a request is sent:

* A request may start when fewer than ``rpm`` requests started in the last 60 s.
* Otherwise the caller learns how long until a slot frees. ``GeminiClient`` waits for it when
  the wait fits its rate-limit cap and the request deadline, else fails as ``rate_limited``
  **without sending a request** (and the UI shows when to retry).
* ``rpm = 0`` disables pacing.

State is per process (one limiter per model client, shared by the tutor, the query rewriter and
the concept query through the router). Thread-safe.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable

WINDOW_S = 60.0


class RequestRateLimiter:
    def __init__(self, requests_per_minute: int, clock: Callable[[], float] = time.monotonic) -> None:
        if requests_per_minute < 0:
            raise ValueError("requests_per_minute must be >= 0")
        self.rpm = requests_per_minute
        self._clock = clock
        self._starts: deque[float] = deque()
        self._lock = threading.Lock()

    @property
    def enabled(self) -> bool:
        return self.rpm > 0

    def _prune(self, now: float) -> None:
        while self._starts and now - self._starts[0] >= WINDOW_S:
            self._starts.popleft()

    def reserve(self, max_wait_s: float) -> tuple[bool, float]:
        """Reserve a request slot.

        Returns ``(True, wait)``: the slot is booked at ``now + wait`` and the caller must sleep
        ``wait`` seconds before sending. Returns ``(False, wait)`` when the wait would exceed
        ``max_wait_s``: nothing is booked, ``wait`` says when a slot frees.
        """
        if not self.enabled:
            return True, 0.0
        with self._lock:
            now = self._clock()
            self._prune(now)
            if len(self._starts) < self.rpm:
                self._starts.append(now)
                return True, 0.0
            # The slot frees when the oldest start among the last `rpm` leaves the window.
            wait = self._starts[-self.rpm] + WINDOW_S - now
            if wait > max_wait_s:
                return False, round(wait, 1)
            self._starts.append(now + wait)
            return True, round(wait, 3)

    def in_window(self) -> int:
        with self._lock:
            self._prune(self._clock())
            return len(self._starts)

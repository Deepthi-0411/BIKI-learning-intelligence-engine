"""RequestRateLimiter: sliding 60-second window per Gemini model."""

from __future__ import annotations

import pytest

from app.services.rate_limiter import RequestRateLimiter


class Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


def test_zero_disables_pacing() -> None:
    limiter = RequestRateLimiter(0)
    assert not limiter.enabled
    assert all(limiter.reserve(0) == (True, 0.0) for _ in range(100))


def test_negative_budget_is_rejected() -> None:
    with pytest.raises(ValueError):
        RequestRateLimiter(-1)


def test_requests_within_the_budget_start_at_once() -> None:
    clock = Clock()
    limiter = RequestRateLimiter(3, clock)
    assert [limiter.reserve(0) for _ in range(3)] == [(True, 0.0)] * 3
    assert limiter.in_window() == 3


def test_over_budget_is_refused_without_booking_when_the_wait_is_too_long() -> None:
    clock = Clock()
    limiter = RequestRateLimiter(2, clock)
    limiter.reserve(0)
    clock.t = 10
    limiter.reserve(0)
    assert limiter.reserve(max_wait_s=30) == (False, 50.0)  # the 0 s slot frees at 60 s
    assert limiter.in_window() == 2  # nothing booked


def test_over_budget_books_a_future_slot_when_the_wait_fits() -> None:
    clock = Clock()
    limiter = RequestRateLimiter(1, clock)
    limiter.reserve(0)
    clock.t = 55
    assert limiter.reserve(max_wait_s=10) == (True, 5.0)  # booked at t = 60
    assert limiter.reserve(max_wait_s=10) == (False, 65.0)  # the next frees at 120


def test_the_window_slides() -> None:
    clock = Clock()
    limiter = RequestRateLimiter(1, clock)
    limiter.reserve(0)
    clock.t = 60
    assert limiter.reserve(0) == (True, 0.0) and limiter.in_window() == 1

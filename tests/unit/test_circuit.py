"""Unit tests for the CircuitBreaker mechanism."""

from __future__ import annotations

import asyncio
import pytest

from jarvis.llm.circuit import CircuitBreaker, CircuitState


@pytest.mark.asyncio
async def test_circuit_breaker_starts_closed() -> None:
    """Circuit breaker initializes in CLOSED state and allows execution."""
    cb = CircuitBreaker("test_provider", failure_threshold=3, cooldown_seconds=1.0)
    assert cb.state == CircuitState.CLOSED
    assert await cb.can_execute() is True


@pytest.mark.asyncio
async def test_circuit_breaker_trips_after_threshold_failures() -> None:
    """3 consecutive failures trip the breaker into OPEN state."""
    cb = CircuitBreaker("test_provider", failure_threshold=3, cooldown_seconds=1.0)

    await cb.record_failure(qualifies_for_trip=True)
    assert cb.state == CircuitState.CLOSED
    assert await cb.can_execute() is True

    await cb.record_failure(qualifies_for_trip=True)
    assert cb.state == CircuitState.CLOSED
    assert await cb.can_execute() is True

    await cb.record_failure(qualifies_for_trip=True)
    # Reached threshold
    assert cb.state == CircuitState.OPEN
    assert await cb.can_execute() is False


@pytest.mark.asyncio
async def test_non_qualifying_failures_do_not_trip_breaker() -> None:
    """Non-qualifying errors (like 400 bad requests) do not increment failure count."""
    cb = CircuitBreaker("test_provider", failure_threshold=2, cooldown_seconds=1.0)

    await cb.record_failure(qualifies_for_trip=False)
    await cb.record_failure(qualifies_for_trip=False)
    await cb.record_failure(qualifies_for_trip=False)

    assert cb.state == CircuitState.CLOSED
    assert await cb.can_execute() is True


@pytest.mark.asyncio
async def test_circuit_breaker_cooldown_and_half_open_probe() -> None:
    """Breaker transitions to HALF_OPEN after cooldown and permits a single probe."""
    cb = CircuitBreaker("test_provider", failure_threshold=2, cooldown_seconds=0.1)

    await cb.record_failure()
    await cb.record_failure()
    assert cb.state == CircuitState.OPEN
    assert await cb.can_execute() is False

    # Wait for cooldown to expire
    await asyncio.sleep(0.15)
    assert cb.state == CircuitState.HALF_OPEN

    # First probe should be allowed
    assert await cb.can_execute() is True

    # Concurrent request while probe is in flight should be rejected
    assert await cb.can_execute() is False

    # Probe succeeds -> resets to CLOSED
    await cb.record_success()
    assert cb.state == CircuitState.CLOSED
    assert await cb.can_execute() is True


@pytest.mark.asyncio
async def test_circuit_breaker_failed_probe_reopens() -> None:
    """A failed probe in HALF_OPEN state immediately re-opens the circuit."""
    cb = CircuitBreaker("test_provider", failure_threshold=1, cooldown_seconds=0.1)

    await cb.record_failure()
    assert cb.state == CircuitState.OPEN

    await asyncio.sleep(0.15)
    assert cb.state == CircuitState.HALF_OPEN

    # Execute canary probe
    assert await cb.can_execute() is True

    # Probe fails
    await cb.record_failure()
    assert cb.state == CircuitState.OPEN
    assert await cb.can_execute() is False

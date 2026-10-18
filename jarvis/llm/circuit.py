"""Circuit breaker implementation for cloud LLM providers.

Protects against cascading failures and excessive retries during provider outages.
"""

from __future__ import annotations

import asyncio
import time
from enum import Enum

from jarvis.core.logger import get_logger

logger = get_logger("jarvis.circuit")


class CircuitState(str, Enum):
    """Circuit breaker states."""

    CLOSED = "CLOSED"        # Normal operational state
    OPEN = "OPEN"            # Service tripping; calls rejected immediately
    HALF_OPEN = "HALF_OPEN"  # Single canary probe permitted


class CircuitBreaker:
    """Per-provider circuit breaker tracking failure thresholds and cooldowns."""

    def __init__(
        self,
        provider_name: str,
        failure_threshold: int = 3,
        cooldown_seconds: float = 60.0,
    ) -> None:
        self.provider_name = provider_name
        self.failure_threshold = failure_threshold
        self.cooldown_seconds = cooldown_seconds

        self._state = CircuitState.CLOSED
        self._consecutive_failures = 0
        self._last_state_change = time.time()
        self._probe_in_flight = False
        self._lock = asyncio.Lock()

    @property
    def state(self) -> CircuitState:
        """Current state, accounting for cooldown expiration."""
        if self._state == CircuitState.OPEN:
            elapsed = time.time() - self._last_state_change
            if elapsed >= self.cooldown_seconds:
                return CircuitState.HALF_OPEN
        return self._state

    async def can_execute(self) -> bool:
        """Check if a request is allowed to proceed through the breaker."""
        async with self._lock:
            curr_state = self.state

            if curr_state == CircuitState.CLOSED:
                return True

            if curr_state == CircuitState.HALF_OPEN:
                if not self._probe_in_flight:
                    self._probe_in_flight = True
                    self._state = CircuitState.HALF_OPEN
                    logger.info(
                        f"[CIRCUIT] Provider '{self.provider_name}' entering HALF_OPEN probe test."
                    )
                    return True
                return False

            # OPEN state
            return False

    async def record_success(self) -> None:
        """Record a successful provider interaction."""
        async with self._lock:
            if self._state in (CircuitState.HALF_OPEN, CircuitState.OPEN):
                logger.info(
                    f"[CIRCUIT] Provider '{self.provider_name}' canary probe SUCCEEDED. Resetting to CLOSED."
                )
            self._state = CircuitState.CLOSED
            self._consecutive_failures = 0
            self._probe_in_flight = False
            self._last_state_change = time.time()

    async def record_failure(self, qualifies_for_trip: bool = True) -> None:
        """Record a provider failure."""
        if not qualifies_for_trip:
            return

        async with self._lock:
            self._probe_in_flight = False
            self._consecutive_failures += 1

            if self._state == CircuitState.HALF_OPEN:
                # Probe failed; reopen immediately
                self._state = CircuitState.OPEN
                self._last_state_change = time.time()
                logger.warning(
                    f"[CIRCUIT] Provider '{self.provider_name}' probe FAILED. Re-opening for {self.cooldown_seconds}s."
                )
            elif self._consecutive_failures >= self.failure_threshold:
                if self._state != CircuitState.OPEN:
                    self._state = CircuitState.OPEN
                    self._last_state_change = time.time()
                    logger.warning(
                        f"[CIRCUIT] Provider '{self.provider_name}' reached {self._consecutive_failures} consecutive failures. "
                        f"Circuit OPENED for {self.cooldown_seconds}s."
                    )

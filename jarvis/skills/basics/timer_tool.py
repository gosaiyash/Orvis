"""Countdown timer tool for Jarvis."""

from __future__ import annotations

import threading
import time
from typing import NamedTuple

from jarvis.core.logger import get_logger
from jarvis.core.registry import tool

logger = get_logger("jarvis.timer")


class ActiveTimer(NamedTuple):
    """Metadata for a running countdown timer."""

    timer_id: int
    label: str
    duration_seconds: int
    start_time: float


_TIMER_LOCK = threading.Lock()
_TIMER_COUNTER = 0
_ACTIVE_TIMERS: dict[int, ActiveTimer] = {}


def _timer_callback(timer_id: int, label: str, duration: int) -> None:
    """Invoked when timer finishes."""
    with _TIMER_LOCK:
        _ACTIVE_TIMERS.pop(timer_id, None)
    logger.info(f"[TIMER ALERT] Timer '{label}' ({duration}s) has expired!")


@tool(
    description="Set a countdown timer for a specified duration in seconds.",
    risk="safe",
    triggers=[r"\bset a timer for\b", r"\bset timer\b", r"\btimer for\b"],
)
def set_timer(seconds: int, label: str = "Timer") -> str:
    """Create and start a countdown timer.

    Args:
        seconds: Duration of the timer in seconds (must be positive).
        label: Descriptive label for the timer.
    """
    global _TIMER_COUNTER

    if seconds <= 0:
        return "Error: Timer duration must be greater than 0 seconds."

    clean_label = label.strip() or "Timer"

    with _TIMER_LOCK:
        _TIMER_COUNTER += 1
        timer_id = _TIMER_COUNTER
        active = ActiveTimer(
            timer_id=timer_id,
            label=clean_label,
            duration_seconds=seconds,
            start_time=time.time(),
        )
        _ACTIVE_TIMERS[timer_id] = active

    # Launch daemon timer thread
    t = threading.Timer(seconds, _timer_callback, args=[timer_id, clean_label, seconds])
    t.daemon = True
    t.start()

    # Friendly human-readable duration description
    if seconds >= 60:
        mins, secs = divmod(seconds, 60)
        dur_str = f"{mins} minute{'s' if mins != 1 else ''}"
        if secs:
            dur_str += f" {secs} second{'s' if secs != 1 else ''}"
    else:
        dur_str = f"{seconds} second{'s' if seconds != 1 else ''}"

    return f"Timer set for {dur_str} ({clean_label})."

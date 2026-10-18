"""Basic date and time tools for Jarvis."""

from __future__ import annotations

import datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from jarvis.core.registry import tool


@tool(
    description="Return the current local system time.",
    risk="safe",
    triggers=[r"\bwhat time is it\b", r"\bcurrent time\b", r"\bwhat is the time\b"],
)
def get_time(timezone: str = "") -> str:
    """Return the current local system time in 12-hour format with timezone name.

    Args:
        timezone: Optional IANA timezone identifier (e.g. 'Asia/Kolkata', 'UTC').
            Defaults to the local system timezone.
    """
    if timezone and timezone.strip():
        try:
            tz = ZoneInfo(timezone.strip())
            now = datetime.datetime.now(tz)
        except ZoneInfoNotFoundError:
            return f"Error: Unknown timezone '{timezone}'."
    else:
        now = datetime.datetime.now().astimezone()

    tz_name = now.tzname() or "Local"
    return f"The current time is {now.strftime('%I:%M:%S %p')} ({tz_name})."


@tool(
    description="Return the current local calendar date.",
    risk="safe",
    triggers=[r"\bwhat is today's date\b", r"\btoday's date\b", r"\bwhat date is it\b"],
)
def get_date(timezone: str = "") -> str:
    """Return the current calendar date in formatted text.

    Args:
        timezone: Optional IANA timezone identifier. Defaults to local system timezone.
    """
    if timezone and timezone.strip():
        try:
            tz = ZoneInfo(timezone.strip())
            now = datetime.datetime.now(tz)
        except ZoneInfoNotFoundError:
            return f"Error: Unknown timezone '{timezone}'."
    else:
        now = datetime.datetime.now().astimezone()

    return f"Today is {now.strftime('%A, %B %d, %Y')}."

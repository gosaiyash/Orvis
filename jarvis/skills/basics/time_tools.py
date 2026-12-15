"""Basic date and time tools for Jarvis."""

from __future__ import annotations

import datetime
import re
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from jarvis.core.registry import tool

# Values small models send when they mean "the user's own time zone".
_LOCAL_TZ_WORDS = {"", "auto", "local", "system", "current", "default", "here", "my timezone", "local time"}
_UTC_OFFSET = re.compile(r"^(?:UTC|GMT)?\s*([+-])(\d{1,2})(?::?(\d{2}))?$", re.IGNORECASE)


def _now_in(timezone: str) -> datetime.datetime | str:
    """Current time in ``timezone``: an IANA name, a UTC offset like '+05:30', or local for ''/'auto'/'local'.

    Returns an error string for names that are not known time zones.
    """
    name = (timezone or "").strip()
    if name.lower() in _LOCAL_TZ_WORDS:
        return datetime.datetime.now().astimezone()
    offset = _UTC_OFFSET.match(name)
    if offset:
        sign, hours, minutes = offset.group(1), int(offset.group(2)), int(offset.group(3) or 0)
        if hours > 14 or minutes > 59:
            return f"Error: Unknown timezone '{timezone}'."
        delta = datetime.timedelta(hours=hours, minutes=minutes) * (-1 if sign == "-" else 1)
        return datetime.datetime.now(datetime.timezone(delta))
    try:
        return datetime.datetime.now(ZoneInfo(name))
    except (ZoneInfoNotFoundError, ValueError):
        return f"Error: Unknown timezone '{timezone}'."


@tool(
    description="Return the current local system time.",
    risk="safe",
    triggers=[r"\bwhat time is it\b", r"\bcurrent time\b", r"\bwhat is the time\b"],
)
def get_time(timezone: str = "") -> str:
    """Return the current local system time in 12-hour format with timezone name.

    Args:
        timezone: Optional IANA timezone (e.g. 'Asia/Kolkata', 'UTC') or UTC offset (e.g. '+05:30').
            Leave empty for the local system timezone.
    """
    now = _now_in(timezone)
    if isinstance(now, str):
        return now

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
    now = _now_in(timezone)
    if isinstance(now, str):
        return now

    return f"Today is {now.strftime('%A, %B %d, %Y')}."

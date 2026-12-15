"""Unit tests for the basic tools and minimal open_app tool."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from jarvis.skills.basics.calc_tool import calculator
from jarvis.skills.basics.time_tools import get_date, get_time
from jarvis.skills.basics.timer_tool import set_timer
from jarvis.skills.system.app_tool import open_app


def test_get_time_default() -> None:
    """get_time returns formatted time and timezone."""
    res = get_time()
    assert "The current time is" in res
    assert ":" in res


def test_get_time_specific_timezone() -> None:
    """get_time returns time for explicit timezone."""
    res = get_time(timezone="UTC")
    assert "The current time is" in res
    assert "UTC" in res


def test_get_time_invalid_timezone() -> None:
    """get_time handles invalid timezone cleanly without crashing."""
    res = get_time(timezone="Invalid/Nonexistent")
    assert "Error: Unknown timezone" in res


def test_get_date_default() -> None:
    """get_date returns formatted calendar date."""
    res = get_date()
    assert "Today is" in res


def test_get_date_specific_timezone() -> None:
    """get_date returns date for explicit timezone."""
    res = get_date(timezone="UTC")
    assert "Today is" in res


def test_calculator_basic_operations() -> None:
    """calculator computes standard mathematical expressions."""
    assert calculator("25 * 14") == "25 * 14 = 350"
    assert calculator("100 / 4") == "100 / 4 = 25"
    assert calculator("2 ** 8") == "2 ** 8 = 256"
    assert calculator("50 + 25 - 10") == "50 + 25 - 10 = 65"
    assert calculator("(10 + 5) * 2") == "(10 + 5) * 2 = 30"


def test_calculator_division_by_zero() -> None:
    """calculator handles zero division safely."""
    res = calculator("10 / 0")
    assert "Cannot divide by zero" in res


def test_calculator_disallow_code_execution() -> None:
    """calculator rejects code execution, function calls, imports, and variables."""
    res1 = calculator("__import__('os').system('calc')")
    assert "Error:" in res1
    assert "Disallowed" in res1 or "disallowed" in res1

    res2 = calculator("open('file.txt').read()")
    assert "Error:" in res2

    res3 = calculator("x + 1")
    assert "Error:" in res3


def test_calculator_disallow_huge_exponents() -> None:
    """calculator prevents exponential denial-of-service."""
    res = calculator("2 ** 999999")
    assert "exceeds safe limit" in res


def test_set_timer_valid() -> None:
    """set_timer successfully schedules a timer."""
    res = set_timer(seconds=10, label="Pasta")
    assert "Timer set for 10 seconds" in res
    assert "Pasta" in res


def test_set_timer_minutes_formatting() -> None:
    """set_timer formats minutes cleanly."""
    res = set_timer(seconds=120, label="Meeting")
    assert "Timer set for 2 minutes" in res


def test_set_timer_negative_duration_rejected() -> None:
    """set_timer rejects zero or negative seconds."""
    res = set_timer(seconds=-5)
    assert "Error: Timer duration must be greater than 0" in res


def test_open_app_allowlisted_mocked() -> None:
    """open_app launches an allowlisted application using shell=False."""
    with patch("subprocess.Popen") as mock_popen:
        with patch("jarvis.skills.system.app_tool._resolve_executable", return_value="C:\\fake\\chrome.exe"):
            res = open_app("chrome")
            assert "launched successfully" in res
            mock_popen.assert_called_once_with(["C:\\fake\\chrome.exe"], shell=False)


def test_open_app_unallowlisted_rejected() -> None:
    """open_app strictly rejects applications not in the allowlist."""
    with patch("subprocess.Popen") as mock_popen:
        res = open_app("malicious_cmd")
        assert "is not in the allowlist" in res
        mock_popen.assert_not_called()


@pytest.mark.parametrize("value", ["", "auto", "Local", "system"])
def test_time_tools_treat_auto_and_local_as_local_time(value: str) -> None:
    """Small models pass 'auto' or 'local' when they mean the user's own time zone."""
    assert get_time(timezone=value).startswith("The current time is")
    assert get_date(timezone=value).startswith("Today is")


@pytest.mark.parametrize(("value", "label"), [("+05:30", "UTC+05:30"), ("UTC-4", "UTC-04:00"), ("GMT+1", "UTC+01:00")])
def test_time_tools_accept_utc_offsets(value: str, label: str) -> None:
    assert f"({label})" in get_time(timezone=value)
    assert get_date(timezone=value).startswith("Today is")


@pytest.mark.parametrize("value", ["+25:00", "Mars/Olympus"])
def test_time_tools_still_reject_unknown_zones(value: str) -> None:
    assert get_time(timezone=value).startswith("Error: Unknown timezone")

"""End-to-end integration tests verifying Phase 1 exit criteria."""

from __future__ import annotations

from unittest.mock import patch

from jarvis.core.registry import default_registry
from jarvis.core.router import RuleRouter
from jarvis.skills import load_all_skills


def test_phase1_exit_criteria_all_five_tools_registered() -> None:
    """Exit criterion: Phase 1 tools (4 basic tools + minimal open_app) are registered."""
    load_all_skills()
    tool_names = set(t.name for t in default_registry.list_tools())
    expected = {"get_time", "get_date", "calculator", "set_timer", "open_app"}
    assert expected.issubset(tool_names)
    assert len(tool_names) >= 5


def test_phase1_exit_criteria_e2e_commands() -> None:
    """Exit criterion: All 5 required command phrases execute without LLM."""
    load_all_skills()
    router = RuleRouter()

    # 1. "What time is it?" calls get_time
    d1 = router.route_and_execute("What time is it?")
    assert d1.matched is True
    assert d1.tool_name == "get_time"
    assert d1.llm_used is False
    assert "The current time is" in str(d1.result)

    # 2. "What is today's date?" calls get_date
    d2 = router.route_and_execute("What is today's date?")
    assert d2.matched is True
    assert d2.tool_name == "get_date"
    assert d2.llm_used is False
    assert "Today is" in str(d2.result)

    # 3. "Calculate 25 * 14" calls calculator
    d3 = router.route_and_execute("Calculate 25 * 14")
    assert d3.matched is True
    assert d3.tool_name == "calculator"
    assert d3.llm_used is False
    assert "25 * 14 = 350" in str(d3.result)

    # 4. "Set a timer for 10 seconds" creates and handles the timer
    d4 = router.route_and_execute("Set a timer for 10 seconds")
    assert d4.matched is True
    assert d4.tool_name == "set_timer"
    assert d4.llm_used is False
    assert d4.arguments["seconds"] == 10
    assert "Timer set for 10 seconds" in str(d4.result)

    # 5. "Open Chrome" launches Chrome only if configured in allowlist
    with patch("jarvis.skills.system.app_tool._resolve_executable", return_value="C:\\fake\\chrome.exe"):
        with patch("subprocess.Popen") as mock_popen:
            d5 = router.route_and_execute("Open Chrome")
            assert d5.matched is True
            assert d5.tool_name == "open_app"
            assert d5.llm_used is False
            assert "launched successfully" in str(d5.result)
            mock_popen.assert_called_once_with(["C:\\fake\\chrome.exe"], shell=False)

    # 6. Invalid arguments / unallowlisted apps are rejected
    d6 = router.route_and_execute("Open UnauthorizedBinary")
    assert d6.matched is True
    assert d6.tool_name == "open_app"
    assert "not in the allowlist" in str(d6.result)

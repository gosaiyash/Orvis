"""Unit tests for the RuleRouter and deterministic command dispatch."""

from __future__ import annotations

from unittest.mock import patch

from jarvis.core.router import RuleRouter
from jarvis.skills import load_all_skills


def test_rule_router_time_query() -> None:
    """'What time is it?' routes to get_time without invoking an LLM."""
    load_all_skills()
    router = RuleRouter()

    decision = router.route_and_execute("What time is it?")
    assert decision.matched is True
    assert decision.layer == "rule_router"
    assert decision.tool_name == "get_time"
    assert decision.llm_used is False
    assert decision.confidence == 1.0
    assert decision.latency_ms >= 0.0
    assert "The current time is" in str(decision.result)


def test_rule_router_date_query() -> None:
    """'What is today's date?' routes to get_date without invoking an LLM."""
    load_all_skills()
    router = RuleRouter()

    decision = router.route_and_execute("What is today's date?")
    assert decision.matched is True
    assert decision.layer == "rule_router"
    assert decision.tool_name == "get_date"
    assert decision.llm_used is False
    assert "Today is" in str(decision.result)


def test_rule_router_calculator_direct() -> None:
    """'Calculate 25 * 14' routes to calculator with correct arguments."""
    load_all_skills()
    router = RuleRouter()

    decision = router.route_and_execute("Calculate 25 * 14")
    assert decision.matched is True
    assert decision.tool_name == "calculator"
    assert decision.llm_used is False
    assert decision.arguments == {"expression": "25 * 14"}
    assert "25 * 14 = 350" in str(decision.result)


def test_rule_router_calculator_verbal() -> None:
    """'What is 25 multiplied by 14?' translates verbal math and routes to calculator."""
    load_all_skills()
    router = RuleRouter()

    decision = router.route_and_execute("What is 25 multiplied by 14?")
    assert decision.matched is True
    assert decision.tool_name == "calculator"
    assert decision.llm_used is False
    assert "25 * 14 = 350" in str(decision.result)


def test_rule_router_timer_query() -> None:
    """'Set a timer for 10 seconds' routes to set_timer with normalized seconds."""
    load_all_skills()
    router = RuleRouter()

    decision = router.route_and_execute("Set a timer for 10 seconds")
    assert decision.matched is True
    assert decision.tool_name == "set_timer"
    assert decision.arguments == {"seconds": 10, "label": "Timer"}
    assert decision.llm_used is False
    assert "Timer set for 10 seconds" in str(decision.result)


def test_rule_router_open_app_chrome() -> None:
    """'Open Chrome' routes to open_app with app_name='chrome'."""
    load_all_skills()
    router = RuleRouter()

    with patch("jarvis.skills.system.app_tool._resolve_executable", return_value="C:\\fake\\chrome.exe"):
        with patch("subprocess.Popen"):
            decision = router.route_and_execute("Open Chrome")
            assert decision.matched is True
            assert decision.tool_name == "open_app"
            assert decision.arguments == {"app_name": "chrome"}
            assert decision.llm_used is False
            assert "launched successfully" in str(decision.result)


def test_rule_router_unmatched_query() -> None:
    """Ambiguous or complex queries return matched=False and llm_used=False."""
    load_all_skills()
    router = RuleRouter()

    decision = router.route_and_execute("Can you write a poem about the sunrise?")
    assert decision.matched is False
    assert decision.tool_name is None
    assert decision.llm_used is False
    assert decision.confidence == 0.0

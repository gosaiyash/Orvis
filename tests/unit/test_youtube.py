"""Tests for play_youtube and the rule-router phrases that reach it (no network, no browser)."""

from __future__ import annotations

from unittest.mock import patch

import httpx
import pytest

from jarvis.core.router import RuleRouter
from jarvis.skills import load_all_skills
from jarvis.skills.web.web_tools import play_youtube

RESULTS_HTML = (
    'var ytInitialData = {"contents":[{"videoRenderer":{"videoId":"GG1_DsScm6U","thumbnail":{},'
    '"title":{"runs":[{"text":"VAARI JAAVAN (Full Video)"}]}}},'
    '{"videoRenderer":{"videoId":"abcdefghijk","title":{"runs":[{"text":"Second"}]}}}]};'
)


def fake_get(html: str, status: int = 200):
    request = httpx.Request("GET", "https://www.youtube.com/results")
    return patch("httpx.Client.get", return_value=httpx.Response(status, text=html, request=request))


def test_play_youtube_opens_top_result_with_title() -> None:
    with fake_get(RESULTS_HTML), patch("webbrowser.open") as browser:
        out = play_youtube("vari java song")
    browser.assert_called_once_with("https://www.youtube.com/watch?v=GG1_DsScm6U")
    assert out == "Playing 'VAARI JAAVAN (Full Video)' on YouTube: https://www.youtube.com/watch?v=GG1_DsScm6U"


def test_play_youtube_falls_back_to_results_page() -> None:
    with fake_get("<html>consent page</html>"), patch("webbrowser.open") as browser:
        out = play_youtube("vari java song")
    browser.assert_called_once_with("https://www.youtube.com/results?search_query=vari+java+song")
    assert out.startswith("Opened YouTube search results for 'vari java song' (I couldn't pick")


def test_play_youtube_network_error_falls_back() -> None:
    with patch("httpx.Client.get", side_effect=httpx.ConnectError("offline")), patch("webbrowser.open") as browser:
        out = play_youtube("lofi")
    browser.assert_called_once_with("https://www.youtube.com/results?search_query=lofi")
    assert "search results" in out


def test_play_youtube_without_autoplay_does_not_fetch() -> None:
    with patch("httpx.Client.get") as get, patch("webbrowser.open") as browser:
        out = play_youtube("python tutorial", autoplay=False)
    get.assert_not_called()
    browser.assert_called_once_with("https://www.youtube.com/results?search_query=python+tutorial")
    assert out == "Opened YouTube search results for 'python tutorial': https://www.youtube.com/results?search_query=python+tutorial"


def test_play_youtube_needs_a_query() -> None:
    with patch("webbrowser.open") as browser:
        assert play_youtube("   ").startswith("Error")
    browser.assert_not_called()


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("open youtube and play vari java song", ("play_youtube", {"query": "vari java song"})),
        ("openchrome and serach youtube and play vari java song", ("play_youtube", {"query": "vari java song"})),
        ("open chrome and serach youtube and play vari java song", ("play_youtube", {"query": "vari java song"})),
        ("play lofi study music on youtube", ("play_youtube", {"query": "lofi study music"})),
        ("search youtube for python tutorial", ("play_youtube", {"query": "python tutorial", "autoplay": False})),
        ("find arijit singh songs on youtube", ("play_youtube", {"query": "arijit singh songs", "autoplay": False})),
    ],
)
def test_router_sends_youtube_requests_to_play_youtube(text: str, expected) -> None:
    load_all_skills()
    router = RuleRouter()
    assert router._match_youtube(router._normalize_text(text)) == expected


def test_router_open_youtube_and_open_app() -> None:
    load_all_skills()
    router = RuleRouter()
    assert router._match_web("open youtube") == ("open_url", {"url": "https://www.youtube.com"})
    # whole sentences are no longer taken as an application name
    assert router._match_open_app("open chrome and search youtube for songs") is None
    assert router._match_open_app("open google chrome") == ("open_app", {"app_name": "google chrome"})


def test_full_route_plays_through_the_gate(tmp_path) -> None:
    from jarvis.core.audit import AuditLogger
    from jarvis.core.executor import ToolExecutor
    from jarvis.core.gate import CallbackConfirmationHandler, SafetyGate

    load_all_skills()
    gate = SafetyGate(confirmation_handler=CallbackConfirmationHandler(lambda *_: False),
                      audit_logger=AuditLogger(tmp_path / "audit.log"))
    router = RuleRouter(executor=ToolExecutor(gate=gate))
    with fake_get(RESULTS_HTML), patch("webbrowser.open") as browser:
        decision = router.route_and_execute("open youtube and play vari java song")
    assert decision.tool_name == "play_youtube"
    assert decision.error is None
    browser.assert_called_once_with("https://www.youtube.com/watch?v=GG1_DsScm6U")

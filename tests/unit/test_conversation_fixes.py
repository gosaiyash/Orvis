"""Tests for the local-first default and the conversation fixes found in a real UI session:
needless document searches, lost name corrections, empty tool arguments and raw list replies."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
import yaml
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from jarvis.core.audit import AuditLogger
from jarvis.core.config import ConfigurationError, GraphConfig, load_config
from jarvis.core.executor import ToolExecutor
from jarvis.core.gate import CallbackConfirmationHandler, SafetyGate
from jarvis.core.registry import ToolRegistry, tool
from jarvis.core.semantic_router import SemanticRouter, SemanticToolRetriever
from jarvis.graph.builder import (
    build_orvis_graph,
    format_tool_result,
    is_name_statement,
    latest_stated_name,
)
from jarvis.graph.runner import OrvisRunner
from jarvis.lc.prompts import SYSTEM_PROMPT, TOOL_USE_RULE
from jarvis.llm.messages import LLMMessage, LLMResponse, ToolCall


# --------------------------------------------------------------------------- local-first default
def test_repo_settings_are_local_first() -> None:
    cfg = load_config("jarvis/config/settings.yaml")
    enabled = {name: p.enabled for name, p in cfg.llm.providers.items()}
    assert enabled == {"openai": False, "openrouter": False, "ollama": True}
    assert cfg.llm.local_fallback == "ollama"


def test_failover_only_creates_enabled_providers() -> None:
    from jarvis.llm.failover import FailoverLLM

    llm = FailoverLLM(load_config("jarvis/config/settings.yaml"))
    assert sorted(llm.providers) == ["ollama"]


def test_config_needs_at_least_one_enabled_provider(tmp_path: Path) -> None:
    data = yaml.safe_load(Path("jarvis/config/settings.yaml").read_text(encoding="utf-8"))
    for p in data["llm"]["providers"].values():
        p["enabled"] = False
    bad = tmp_path / "settings.yaml"
    bad.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(ConfigurationError, match="At least one provider"):
        load_config(bad)


# --------------------------------------------------------------------------- prompt
def test_system_prompt_has_tool_use_rule() -> None:
    assert TOOL_USE_RULE in SYSTEM_PROMPT
    assert "search_documents" in TOOL_USE_RULE
    assert "corrected version" in TOOL_USE_RULE


# --------------------------------------------------------------------------- name statements
@pytest.mark.parametrize(
    ("turns", "expected"),
    [
        (["My name is Yash", "What is my name?"], "Yash"),
        (["My name is Yash", "no my name is Gosai Yash", "What is mt name?"], "Gosai Yash"),
        (["my name is Yash and I am building Orvis"], "Yash"),
        (["call me Riya."], "Riya"),
        (["my name is not Bob"], None),
        (["what is my name?"], None),
    ],
)
def test_latest_stated_name(turns: list[str], expected: str | None) -> None:
    assert latest_stated_name([HumanMessage(content=t) for t in turns]) == expected


def test_is_name_statement() -> None:
    assert is_name_statement("no my name is Gosai Yash")
    assert not is_name_statement("my name is Yash, what time is it?")
    assert not is_name_statement("what is my name")


# --------------------------------------------------------------------------- graph behaviour
def say(text: str) -> LLMResponse:
    return LLMResponse(message=LLMMessage.assistant(text), finish_reason="stop")


def call(name: str, **args: Any) -> LLMResponse:
    return LLMResponse(message=LLMMessage.assistant(None, tool_calls=[ToolCall(id=f"c_{name}", name=name, arguments=args)]),
                       finish_reason="tool_calls")


@pytest.fixture
def searched() -> list[str]:
    return []


@pytest.fixture
def registry(searched: list[str]) -> ToolRegistry:
    reg = ToolRegistry()

    @tool(description="Get the current system clock time", risk="safe", registry=reg)
    def get_time() -> str:
        return "10:00"

    @tool(description="Search the user's notes and documents", risk="safe", registry=reg)
    def search_documents(query: str, k: int = 4) -> list:
        searched.append(query)
        return [{"source": "trip.md", "text": "Hotel: Sea Breeze Residency"}]

    @tool(description="List all saved reminders", risk="safe", registry=reg)
    def list_reminders() -> list:
        return []

    return reg


def runner_for(registry: ToolRegistry, tmp_path: Path, llm: Any, semantic: bool = False) -> OrvisRunner:
    gate = SafetyGate(confirmation_handler=CallbackConfirmationHandler(lambda *_: False),
                      audit_logger=AuditLogger(tmp_path / "audit.log"))
    cfg = GraphConfig(always_tools=["get_time", "search_documents"])
    graph = build_orvis_graph(
        registry=registry, executor=ToolExecutor(registry=registry, gate=gate), graph_config=cfg, llm=llm,
        semantic_router=SemanticRouter(retriever=SemanticToolRetriever(registry=registry), enabled=semantic,
                                       confidence_threshold=0.2),
        checkpointer=InMemorySaver(),
    )
    return OrvisRunner(graph, cfg)


@pytest.mark.asyncio
async def test_name_statement_gets_no_tools_and_correction_wins(registry, tmp_path) -> None:
    llm = MagicMock()
    llm.generate = AsyncMock(side_effect=[say("Nice to meet you, Yash!"), say("Got it, Gosai Yash."),
                                          say("Your name is Gosai Yash.")])
    runner = runner_for(registry, tmp_path, llm)

    await runner.ask("My name is Yash", "t")
    await runner.ask("no my name is Gosai Yash", "t")
    res = await runner.ask("What is mt name?", "t")

    first, second, third = llm.generate.call_args_list
    assert first.kwargs["tools"] is None and second.kwargs["tools"] is None  # no tool offered for name statements
    assert [t.name for t in third.kwargs["tools"]] == ["get_time", "search_documents"]
    facts = [m.content for m in third.kwargs["messages"] if m.role == "system" and "is named" in (m.content or "")]
    assert len(facts) == 1 and "named Gosai Yash;" in facts[0]
    assert res.final_text == "Your name is Gosai Yash."


@pytest.mark.asyncio
async def test_search_called_without_query_uses_the_users_message(registry, tmp_path, searched) -> None:
    llm = MagicMock()
    llm.generate = AsyncMock(side_effect=[call("search_documents"), say("You booked Sea Breeze Residency.")])
    runner = runner_for(registry, tmp_path, llm)

    res = await runner.ask("From my notes: which hotel did I book in Goa?", "t")

    assert searched == ["From my notes: which hotel did I book in Goa?"]
    tool_reply = llm.generate.call_args_list[1].kwargs["messages"][-1]
    assert "Sea Breeze Residency" in tool_reply.content
    assert res.final_text == "You booked Sea Breeze Residency."


@pytest.mark.asyncio
async def test_empty_fast_path_result_is_friendly(registry, tmp_path) -> None:
    runner = runner_for(registry, tmp_path, llm=None, semantic=True)
    res = await runner.ask("list all saved reminders", "t")
    assert res.layer_used == "semantic_router"
    assert res.final_text == "You have no reminders."


def test_format_tool_result() -> None:
    assert format_tool_result("get_time", "10:00") == "10:00"
    assert format_tool_result("list_reminders", []) == "You have no reminders."
    assert format_tool_result("other_tool", []) == "Nothing found."
    assert format_tool_result("list_folder", ["[FILE] a.txt", "[DIR] docs"]) == "- [FILE] a.txt\n- [DIR] docs"
    assert format_tool_result("list_reminders", [{"id": 1, "message": "Pay rent", "notes": None}]) == "- id: 1, message: Pay rent"
    assert format_tool_result("get_weather", {"city": "Pune", "temp": 30, "x": ""}) == "city: Pune\ntemp: 30"


# --------------------------------------------------------------------------- UI rendering
def test_ui_shows_text_literally_with_line_breaks() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from jarvis.io.ui import JarvisMainWindow, _as_html

    assert _as_html("<b>x</b>\nline 2") == "&lt;b&gt;x&lt;/b&gt;<br>line 2"
    app = QApplication.instance() or QApplication(["-platform", "offscreen"])
    window = JarvisMainWindow(query_handler=lambda q: q)
    window.on_response_ready('<document source="a.md">text</document>\n- item', "idle")
    shown = window.transcript_area.toPlainText()
    assert '<document source="a.md">text</document>' in shown
    assert "- item" in shown

"""Wiring tests for Phase 2: eval engines, config defaults, BackgroundRunner and CLI flags."""

from __future__ import annotations

import threading
from unittest.mock import AsyncMock, MagicMock

import pytest

from jarvis.core.config import GraphConfig, load_config
from jarvis.core.gate import CallbackConfirmationHandler, SafetyGate
from jarvis.core.registry import ToolRegistry, default_registry, tool
from jarvis.graph.runner import BackgroundRunner
from jarvis.llm.messages import LLMMessage, LLMResponse
from jarvis.skills import load_all_skills


@pytest.mark.asyncio
async def test_eval_rule_and_semantic_routing_identical_between_engines(monkeypatch) -> None:
    """Golden commands route identically through HybridBrain and the graph.

    Every registered tool is stubbed so the benchmark makes no network calls and opens nothing.
    """
    from evals.runner import compare_engines, run_evaluations

    load_all_skills()
    for tool_def in default_registry.list_tools():
        monkeypatch.setattr(tool_def, "func", MagicMock(return_value=f"stub {tool_def.name}"))

    brain = await run_evaluations("./evals/commands.yaml", engine="brain")
    graph = await run_evaluations("./evals/commands.yaml", engine="graph")

    assert brain.total_cases == graph.total_cases > 0
    assert compare_engines(brain, graph) == []
    assert graph.rule_router_matches == brain.rule_router_matches > 0
    assert graph.semantic_router_matches == brain.semantic_router_matches
    assert graph.correct_tool_predictions == brain.correct_tool_predictions


def test_old_yaml_without_graph_section_gets_defaults(sample_valid_config_yaml) -> None:
    cfg = load_config(sample_valid_config_yaml)
    assert cfg.graph == GraphConfig()
    assert cfg.graph.max_steps == 6
    assert cfg.graph.total_timeout_seconds == 60
    assert cfg.graph.max_tools == 8
    assert cfg.graph.always_tools == ["get_time", "search_documents"]
    assert cfg.graph.history_max_messages == 16
    assert cfg.graph.checkpoint_path == "./workspace/checkpoints.db"


def test_repo_settings_include_graph_section() -> None:
    cfg = load_config("jarvis/config/settings.yaml")
    assert cfg.graph.max_steps == 6


def test_background_runner_keeps_memory_across_worker_threads(tmp_path, sample_valid_config_yaml) -> None:
    """The UI calls the runner from Qt worker threads; turns share one loop and one SQLite checkpoint."""
    cfg = load_config(sample_valid_config_yaml)
    cfg = cfg.model_copy(update={"graph": GraphConfig(checkpoint_path=str(tmp_path / "ui" / "checkpoints.db"))})

    reg = ToolRegistry()

    @tool(description="Get the current system clock time", risk="safe", registry=reg)
    def get_time() -> str:
        return "10:00"

    llm = MagicMock()
    llm.generate = AsyncMock(side_effect=[
        LLMResponse(message=LLMMessage.assistant("Hi Yash.")),
        LLMResponse(message=LLMMessage.assistant("You are Yash.")),
    ])
    gate = SafetyGate(confirmation_handler=CallbackConfirmationHandler(lambda *_: False), safe_only_mode=True)
    background = BackgroundRunner(cfg, gate=gate, llm=llm, registry=reg)
    results = []
    try:
        for text in ("my name is Yash", "who am I"):
            worker = threading.Thread(target=lambda t=text: results.append(background.ask(t, "ui-thread", source="ui")))
            worker.start()
            worker.join(timeout=30)
    finally:
        background.close()

    assert [r.final_text for r in results] == ["Hi Yash.", "You are Yash."]
    second_call = [m.content for m in llm.generate.call_args_list[1].kwargs["messages"]]
    assert "my name is Yash" in second_call
    assert (tmp_path / "ui" / "checkpoints.db").exists()


def test_cli_flags() -> None:
    from main import build_parser

    parser = build_parser()
    ask = parser.parse_args(["ask", "hello", "--thread", "work"])
    assert ask.thread == "work"
    assert parser.parse_args(["ask", "hello"]).thread is None
    assert parser.parse_args(["eval"]).engine == "graph"
    assert parser.parse_args(["eval", "--engine", "brain"]).engine == "brain"
    assert parser.parse_args(["eval", "--compare"]).compare is True
    with pytest.raises(SystemExit):
        parser.parse_args(["eval", "--engine", "other"])

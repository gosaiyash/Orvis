"""Regression tests for the gate bypasses and crashes fixed in Phase 0.

1. RuleRouter ran tools through registry.execute() without the SafetyGate.
2. HybridBrain's semantic tier ran tool_def.func() without validation or the gate.
3. HybridBrain's LLM tier read AgentResult.final_answer (it is final_text).
4. The scheduler ran tool_def.func(**arguments) with no validation and no audit event.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock
from zoneinfo import ZoneInfo

import pytest

from jarvis.core.agent import AgentLoop
from jarvis.core.audit import AuditLogger
from jarvis.core.brain import HybridBrain
from jarvis.core.executor import ToolExecutor
from jarvis.core.gate import CallbackConfirmationHandler, SafetyGate
from jarvis.core.registry import ToolRegistry, default_registry
from jarvis.core.router import RuleRouter
from jarvis.core.scheduler import ProactiveScheduler, ScheduledTask
from jarvis.core.semantic_router import SemanticRouter
from jarvis.llm.messages import LLMMessage, LLMResponse
from jarvis.skills import load_all_skills


@pytest.fixture(autouse=True)
def _skills() -> None:
    load_all_skills()


def _gate(audit_path: Path, approve: bool, **kwargs) -> tuple[SafetyGate, MagicMock]:
    callback = MagicMock(return_value=approve)
    gate = SafetyGate(
        confirmation_handler=CallbackConfirmationHandler(callback),
        audit_logger=AuditLogger(audit_path),
        **kwargs,
    )
    return gate, callback


def _spy_tool(monkeypatch: pytest.MonkeyPatch, name: str) -> MagicMock:
    """Replace a real registered tool's function so nothing touches the OS."""
    tool_def = default_registry.get(name)
    assert tool_def is not None, f"{name} must be registered"
    spy = MagicMock(return_value=f"{name} ran")
    monkeypatch.setattr(tool_def, "func", spy)
    return spy


def _audit(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


# --------------------------------------------------------------------------- 1. rule router
def test_rule_router_write_note_asks_and_does_not_run_when_declined(tmp_path, monkeypatch) -> None:
    spy = _spy_tool(monkeypatch, "write_note")
    gate, callback = _gate(tmp_path / "audit.log", approve=False)
    router = RuleRouter(gate=gate)

    decision = router.route_and_execute("write note buy milk")

    assert decision.matched is True
    assert decision.tool_name == "write_note"
    callback.assert_called_once()
    assert callback.call_args.args[0] == "write_note"
    spy.assert_not_called()
    assert decision.result is None
    assert decision.error.startswith("Safety Gate: ")
    event = _audit(tmp_path / "audit.log")[-1]
    assert event["source"] == "user_direct"
    assert event["confirmation_result"] == "rejected"


def test_rule_router_write_note_runs_when_approved(tmp_path, monkeypatch) -> None:
    spy = _spy_tool(monkeypatch, "write_note")
    gate, callback = _gate(tmp_path / "audit.log", approve=True)
    router = RuleRouter(gate=gate)

    decision = router.route_and_execute("write note buy milk")

    callback.assert_called_once()
    spy.assert_called_once_with(title="buy_milk", content="buy milk")
    assert decision.error is None
    assert decision.result == "write_note ran"


def test_open_chrome_is_auto_approved_through_user_direct_and_audited(tmp_path, monkeypatch) -> None:
    spy = _spy_tool(monkeypatch, "open_app")
    gate, callback = _gate(tmp_path / "audit.log", approve=False)
    router = RuleRouter(gate=gate)

    decision = router.route_and_execute("open chrome")

    assert decision.tool_name == "open_app"
    callback.assert_not_called()
    spy.assert_called_once_with(app_name="chrome")
    assert decision.result == "open_app ran"
    event = _audit(tmp_path / "audit.log")[-1]
    assert event["tool_name"] == "open_app"
    assert event["source"] == "user_direct"
    assert event["confirmation_result"] == "auto_approved_direct_command"
    assert event["execution_status"] == "success"


# --------------------------------------------------------------------------- 2. semantic tier
@pytest.mark.asyncio
@pytest.mark.parametrize("approve", [False, True])
async def test_semantic_tier_cannot_run_sensitive_tool_without_confirmation(tmp_path, monkeypatch, approve) -> None:
    spy = _spy_tool(monkeypatch, "lock_screen")
    gate, callback = _gate(tmp_path / "audit.log", approve=approve)
    brain = HybridBrain(
        rule_router=RuleRouter(gate=gate),
        semantic_router=SemanticRouter(confidence_threshold=0.25),
    )

    decision = await brain.decide_and_execute("please lock the workstation screen")

    assert decision.layer_used == "semantic_router"
    assert decision.tool_name == "lock_screen"
    callback.assert_called_once()
    assert callback.call_args.args[0] == "lock_screen"
    event = _audit(tmp_path / "audit.log")[-1]
    assert event["source"] == "semantic"
    if approve:
        spy.assert_called_once_with()
        assert decision.result == "lock_screen ran"
    else:
        spy.assert_not_called()
        assert str(decision.result).startswith("Error: Safety Gate: ")


# --------------------------------------------------------------------------- 3. LLM tier
@pytest.mark.asyncio
async def test_hybrid_brain_llm_tier_returns_final_text() -> None:
    mock_llm = MagicMock()
    mock_llm.generate = AsyncMock(
        return_value=LLMResponse(message=LLMMessage.assistant("Here is a short poem."), finish_reason="stop")
    )
    brain = HybridBrain(
        rule_router=RuleRouter(),
        semantic_router=SemanticRouter(enabled=False),
        agent_loop=AgentLoop(llm=mock_llm),
    )

    decision = await brain.decide_and_execute("Can you write a poem about the sunrise?")

    assert decision.layer_used == "llm_agent"
    assert decision.result == "Here is a short poem."


# --------------------------------------------------------------------------- 4. scheduler
def test_scheduler_validates_arguments_and_audits(tmp_path) -> None:
    reg = ToolRegistry()
    ran: list[str] = []

    from jarvis.core.registry import tool

    @tool(description="Echo text", risk="safe", registry=reg)
    def echo(text: str) -> str:
        ran.append(text)
        return text

    gate, _ = _gate(tmp_path / "audit.log", approve=True)
    scheduler = ProactiveScheduler(registry=reg, executor=ToolExecutor(registry=reg, gate=gate))
    day = datetime(2026, 10, 18, 12, 0, tzinfo=ZoneInfo("Asia/Kolkata"))

    bad = scheduler.execute_task(ScheduledTask("bad", "Bad", "echo", {"text": 5}), current_dt=day)
    assert bad["status"] == "error"
    assert "Argument validation failed" in bad["reason"]
    assert ran == []

    unknown_arg = scheduler.execute_task(ScheduledTask("bad2", "Bad2", "echo", {"txt": "x"}), current_dt=day)
    assert unknown_arg["status"] == "error"
    assert "Unexpected argument 'txt'" in unknown_arg["reason"]

    good = scheduler.execute_task(ScheduledTask("good", "Good", "echo", {"text": "hi"}), current_dt=day)
    assert good == {"status": "success", "result": "hi"}
    event = _audit(tmp_path / "audit.log")[-1]
    assert event["source"] == "scheduler"
    assert event["execution_status"] == "success"
    assert event["tool_name"] == "echo"

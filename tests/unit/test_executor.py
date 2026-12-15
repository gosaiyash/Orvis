"""Unit tests for ToolExecutor and the source-based SafetyGate policy."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from jarvis.core.audit import AuditLogger
from jarvis.core.executor import ToolExecutor
from jarvis.core.gate import CallbackConfirmationHandler, SafetyGate
from jarvis.core.registry import ToolRegistry, tool
from jarvis.core.schemas import ToolDefinition


def _read_audit(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


@pytest.fixture
def audit_path(tmp_path: Path) -> Path:
    return tmp_path / "audit.log"


@pytest.fixture
def calls() -> list[str]:
    return []


@pytest.fixture
def registry(calls: list[str]) -> ToolRegistry:
    reg = ToolRegistry()

    @tool(description="Add two integers", risk="safe", registry=reg)
    def add(a: int, b: int) -> int:
        calls.append("add")
        return a + b

    @tool(description="Async greeting", risk="safe", registry=reg)
    async def greet(name: str) -> str:
        calls.append("greet")
        await asyncio.sleep(0)
        return f"hello {name}"

    @tool(description="Sleeps too long", risk="safe", registry=reg)
    def slow() -> str:
        time.sleep(1.0)
        calls.append("slow")
        return "done"

    @tool(description="Async sleeps too long", risk="safe", registry=reg)
    async def slow_async() -> str:
        await asyncio.sleep(1.0)
        calls.append("slow_async")
        return "done"

    @tool(description="Always raises", risk="safe", registry=reg)
    def boom() -> str:
        raise RuntimeError("kaboom")

    @tool(description="Sensitive action", risk="sensitive", registry=reg)
    def sensitive_action() -> str:
        calls.append("sensitive_action")
        return "sensitive ran"

    @tool(description="Launch app", risk="sensitive", registry=reg)
    def open_app(app_name: str) -> str:
        calls.append("open_app")
        return f"Launched {app_name}"

    reg.register(
        ToolDefinition(
            name="wipe_disk",
            description="Dangerous",
            risk="dangerous",
            parameters_schema={"type": "object", "properties": {}, "required": []},
            func=lambda: calls.append("wipe_disk"),
        )
    )
    return reg


def _executor(
    registry: ToolRegistry,
    audit_path: Path,
    approve: bool = False,
    timeout: float = 5.0,
    **gate_kwargs,
) -> tuple[ToolExecutor, MagicMock]:
    callback = MagicMock(return_value=approve)
    gate = SafetyGate(
        confirmation_handler=CallbackConfirmationHandler(callback),
        audit_logger=AuditLogger(audit_path),
        **gate_kwargs,
    )
    return ToolExecutor(registry=registry, gate=gate, per_tool_timeout_seconds=timeout), callback


# --------------------------------------------------------------------------- executor basics
def test_executor_runs_safe_tool_and_audits_success(registry, audit_path, calls) -> None:
    executor, _ = _executor(registry, audit_path)
    res = executor.execute("add", {"a": 2, "b": 3}, source="agent", interaction_id="i-1")
    assert res.success is True
    assert res.result == 5
    events = _read_audit(audit_path)
    assert events[-1]["tool_name"] == "add"
    assert events[-1]["execution_status"] == "success"
    assert events[-1]["source"] == "agent"
    assert events[-1]["interaction_id"] == "i-1"


def test_executor_unknown_tool_returns_error(registry, audit_path) -> None:
    executor, _ = _executor(registry, audit_path)
    res = executor.execute("does_not_exist", {}, source="agent")
    assert res.success is False
    assert "Unknown tool 'does_not_exist'" in res.error


def test_executor_validation_error_returns_error(registry, audit_path, calls) -> None:
    executor, _ = _executor(registry, audit_path)
    res = executor.execute("add", {"a": "two", "b": 3}, source="agent")
    assert res.success is False
    assert res.error.startswith("Argument validation failed for 'add'")
    res2 = executor.execute("add", {"a": 1, "b": 2, "c": 3}, source="agent")
    assert res2.success is False
    assert "Unexpected argument 'c'" in res2.error
    assert calls == []


def test_executor_tool_exception_is_returned_not_raised(registry, audit_path) -> None:
    executor, _ = _executor(registry, audit_path)
    res = executor.execute("boom", {}, source="agent")
    assert res.success is False
    assert "kaboom" in res.error
    assert _read_audit(audit_path)[-1]["error_category"] == "RuntimeError"


def test_executor_sync_timeout(registry, audit_path, calls) -> None:
    executor, _ = _executor(registry, audit_path, timeout=0.1)
    start = time.perf_counter()
    res = executor.execute("slow", {}, source="agent")
    assert time.perf_counter() - start < 0.9  # did not wait for the tool to finish
    assert res.success is False
    assert "timed out after 0.1s" in res.error
    event = _read_audit(audit_path)[-1]
    assert event["execution_status"] == "failed"
    assert event["error_category"] == "TimeoutError"


@pytest.mark.asyncio
async def test_executor_async_timeout(registry, audit_path, calls) -> None:
    executor, _ = _executor(registry, audit_path, timeout=0.1)
    res = await executor.aexecute("slow_async", {}, source="agent")
    assert res.success is False
    assert "timed out after 0.1s" in res.error
    assert "slow_async" not in calls


@pytest.mark.asyncio
async def test_executor_aexecute_awaits_async_tool(registry, audit_path) -> None:
    executor, _ = _executor(registry, audit_path)
    res = await executor.aexecute("greet", {"name": "Yash"}, source="agent", call_id="call-7")
    assert res.success is True
    assert res.result == "hello Yash"
    assert res.call_id == "call-7"


def test_executor_sync_execute_runs_async_tool(registry, audit_path) -> None:
    executor, _ = _executor(registry, audit_path)
    res = executor.execute("greet", {"name": "sync"}, source="agent")
    assert res.success is True
    assert res.result == "hello sync"


@pytest.mark.asyncio
async def test_executor_sync_execute_inside_running_loop(registry, audit_path) -> None:
    """The sync API is used by RuleRouter, which HybridBrain calls from async code."""
    executor, _ = _executor(registry, audit_path)
    res = executor.execute("greet", {"name": "nested"}, source="user_direct")
    assert res.success is True
    assert res.result == "hello nested"


# --------------------------------------------------------------------------- gate policy by source
def test_unknown_source_is_blocked(registry, audit_path, calls) -> None:
    executor, callback = _executor(registry, audit_path, approve=True)
    res = executor.execute("add", {"a": 1, "b": 1}, source="plugin")  # type: ignore[arg-type]
    assert res.success is False
    assert res.error.startswith("Safety Gate: ")
    assert "Unknown execution source 'plugin'" in res.error
    assert calls == []
    callback.assert_not_called()
    event = _read_audit(audit_path)[-1]
    assert event["error_category"] == "UnknownSource"
    assert event["source"] == "plugin"


@pytest.mark.parametrize("source", ["user_direct", "semantic", "agent", "scheduler", "mcp"])
def test_dangerous_tool_blocked_for_every_source(registry, audit_path, calls, source) -> None:
    executor, callback = _executor(registry, audit_path, approve=True)
    res = executor.execute("wipe_disk", {}, source=source)
    assert res.success is False
    assert "dangerous" in res.error
    assert calls == []
    callback.assert_not_called()


@pytest.mark.parametrize("source", ["user_direct", "semantic", "agent", "scheduler", "mcp"])
def test_safe_tool_runs_for_every_source(registry, audit_path, source) -> None:
    executor, callback = _executor(registry, audit_path)
    res = executor.execute("add", {"a": 1, "b": 1}, source=source)
    assert res.success is True
    callback.assert_not_called()


@pytest.mark.parametrize("source", ["user_direct", "semantic", "agent", "mcp"])
@pytest.mark.parametrize("approve", [True, False])
def test_sensitive_tool_asks_handler(registry, audit_path, calls, source, approve) -> None:
    executor, callback = _executor(registry, audit_path, approve=approve)
    res = executor.execute("sensitive_action", {}, source=source)
    callback.assert_called_once()
    assert callback.call_args.args[0] == "sensitive_action"
    assert res.success is approve
    assert (calls == ["sensitive_action"]) is approve
    event = _read_audit(audit_path)[-1]
    assert event["source"] == source
    assert event["confirmation_result"] == ("approved" if approve else "rejected")


def test_scheduler_source_blocks_sensitive_without_prompt(registry, audit_path, calls) -> None:
    executor, callback = _executor(registry, audit_path, approve=True)
    res = executor.execute("sensitive_action", {}, source="scheduler")
    assert res.success is False
    assert res.error.startswith("Safety Gate: ")
    callback.assert_not_called()
    assert calls == []
    assert _read_audit(audit_path)[-1]["error_category"] == "SchedulerSensitiveBlocked"


def test_user_direct_auto_approve_list(registry, audit_path, calls) -> None:
    """open_app is auto-approved for direct commands only; other sources still ask."""
    executor, callback = _executor(registry, audit_path, approve=False)

    res = executor.execute("open_app", {"app_name": "notepad"}, source="user_direct")
    assert res.success is True
    callback.assert_not_called()
    event = _read_audit(audit_path)[-1]
    assert event["confirmation_result"] == "auto_approved_direct_command"
    assert event["source"] == "user_direct"
    assert event["execution_status"] == "success"

    res_agent = executor.execute("open_app", {"app_name": "notepad"}, source="agent")
    assert res_agent.success is False
    callback.assert_called_once()
    assert calls == ["open_app"]


def test_auto_approve_list_is_configurable(registry, audit_path, calls) -> None:
    executor, callback = _executor(registry, audit_path, approve=False, direct_command_auto_approve=[])
    res = executor.execute("open_app", {"app_name": "notepad"}, source="user_direct")
    assert res.success is False
    callback.assert_called_once()
    assert calls == []


def test_safe_only_mode_blocks_sensitive_without_prompt(registry, audit_path, calls) -> None:
    executor, callback = _executor(registry, audit_path, approve=True, safe_only_mode=True)
    for source in ("semantic", "agent", "mcp"):
        res = executor.execute("sensitive_action", {}, source=source)
        assert res.success is False
        assert "safe_only_mode" in res.error
    callback.assert_not_called()
    assert calls == []


def test_evaluate_and_confirm_defaults_to_agent_source(audit_path) -> None:
    """Old callers that do not pass source keep the previous (agent) behaviour."""
    callback = MagicMock(return_value=False)
    gate = SafetyGate(confirmation_handler=CallbackConfirmationHandler(callback), audit_logger=AuditLogger(audit_path))
    tool_def = ToolDefinition(
        name="open_app", description="d", risk="sensitive",
        parameters_schema={"type": "object", "properties": {}},
    )
    approved, reason = gate.evaluate_and_confirm(tool_def, {})
    assert approved is False
    callback.assert_called_once()
    assert _read_audit(audit_path)[-1]["source"] == "agent"

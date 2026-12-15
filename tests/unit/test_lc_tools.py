"""Unit tests for gated LangChain tools (to_langchain_tools) and the LangChain prompts."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from langchain_core.messages import ToolMessage
from langchain_core.utils.function_calling import convert_to_openai_tool

from jarvis.core.audit import AuditLogger
from jarvis.core.executor import ToolExecutor
from jarvis.core.gate import CallbackConfirmationHandler, SafetyGate
from jarvis.core.registry import ToolRegistry, tool
from jarvis.lc.prompts import PERSONA_PROMPT, SYSTEM_PROMPT
from jarvis.lc.tools import to_langchain_tools


@pytest.fixture
def ran() -> list[str]:
    return []


@pytest.fixture
def registry(ran: list[str]) -> ToolRegistry:
    reg = ToolRegistry()

    @tool(description="Add two integers", risk="safe", registry=reg)
    def add(a: int, b: int = 2) -> int:
        ran.append("add")
        return a + b

    @tool(description="Return a summary dict", risk="safe", registry=reg)
    def summary() -> dict:
        return {"ok": True, "items": [1, 2]}

    @tool(description="Lock the workstation", risk="sensitive", registry=reg)
    def lock_screen() -> str:
        ran.append("lock_screen")
        return "Screen locked."

    return reg


def _executor(registry: ToolRegistry, tmp_path: Path, approve: bool) -> tuple[ToolExecutor, MagicMock, Path]:
    callback = MagicMock(return_value=approve)
    audit_path = tmp_path / "audit.log"
    gate = SafetyGate(confirmation_handler=CallbackConfirmationHandler(callback), audit_logger=AuditLogger(audit_path))
    return ToolExecutor(registry=registry, gate=gate), callback, audit_path


def _audit(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_tools_mirror_registry_name_description_and_schema(registry, tmp_path) -> None:
    executor, _, _ = _executor(registry, tmp_path, approve=False)
    tools = {t.name: t for t in to_langchain_tools(registry, executor, source="agent")}

    assert set(tools) == {"add", "summary", "lock_screen"}
    for name, lc in tools.items():
        reg_def = registry.get(name)
        assert lc.description == reg_def.description
        assert lc.args_schema == reg_def.parameters_schema
        assert convert_to_openai_tool(lc)["function"]["parameters"] == reg_def.parameters_schema


def test_names_filter_and_unknown_name(registry, tmp_path) -> None:
    executor, _, _ = _executor(registry, tmp_path, approve=False)
    assert [t.name for t in to_langchain_tools(registry, executor, source="agent", names=["add"])] == ["add"]
    with pytest.raises(KeyError):
        to_langchain_tools(registry, executor, source="agent", names=["nope"])


@pytest.mark.asyncio
async def test_safe_tool_runs_through_executor(registry, tmp_path, ran) -> None:
    executor, callback, audit_path = _executor(registry, tmp_path, approve=False)
    tools = {t.name: t for t in to_langchain_tools(registry, executor, source="agent")}

    assert await tools["add"].ainvoke({"a": 5}) == "7"
    assert json.loads(await tools["summary"].ainvoke({})) == {"ok": True, "items": [1, 2]}
    callback.assert_not_called()
    assert ran == ["add"]
    assert _audit(audit_path)[0]["source"] == "agent"


@pytest.mark.asyncio
async def test_sensitive_tool_denied_by_gate_returns_error_string(registry, tmp_path, ran) -> None:
    executor, callback, _ = _executor(registry, tmp_path, approve=False)
    lock = to_langchain_tools(registry, executor, source="agent", names=["lock_screen"])[0]

    out = await lock.ainvoke({})

    assert isinstance(out, str)
    assert out.startswith("Error: Safety Gate")
    callback.assert_called_once()
    assert ran == []


@pytest.mark.asyncio
async def test_sensitive_tool_approved_runs(registry, tmp_path, ran) -> None:
    executor, callback, _ = _executor(registry, tmp_path, approve=True)
    lock = to_langchain_tools(registry, executor, source="agent", names=["lock_screen"])[0]
    assert await lock.ainvoke({}) == "Screen locked."
    assert ran == ["lock_screen"]


@pytest.mark.asyncio
async def test_validation_errors_come_back_as_strings(registry, tmp_path, ran) -> None:
    executor, _, _ = _executor(registry, tmp_path, approve=True)
    add = to_langchain_tools(registry, executor, source="agent", names=["add"])[0]
    out = await add.ainvoke({"a": "five", "zzz": 1})
    assert out.startswith("Error: Argument validation failed for 'add'")
    assert ran == []


@pytest.mark.asyncio
async def test_tool_call_input_uses_interaction_id_and_source(registry, tmp_path) -> None:
    executor, _, audit_path = _executor(registry, tmp_path, approve=True)
    add = to_langchain_tools(registry, executor, source="mcp", names=["add"])[0]

    msg = await add.ainvoke(
        {"type": "tool_call", "id": "call_42", "name": "add", "args": {"a": 1, "b": 1}},
        config={"configurable": {"interaction_id": "turn-123"}},
    )

    assert isinstance(msg, ToolMessage)
    assert msg.content == "2"
    assert msg.tool_call_id == "call_42"
    event = _audit(audit_path)[-1]
    assert event["interaction_id"] == "turn-123"
    assert event["source"] == "mcp"


def test_sync_invoke_also_gated(registry, tmp_path, ran) -> None:
    executor, callback, _ = _executor(registry, tmp_path, approve=False)
    tools = {t.name: t for t in to_langchain_tools(registry, executor, source="agent")}
    assert tools["add"].invoke({"a": 1, "b": 1}) == "2"
    assert tools["lock_screen"].invoke({}).startswith("Error: Safety Gate")
    assert ran == ["add"]


def test_system_prompt_keeps_persona_and_marks_tagged_content_untrusted() -> None:
    assert SYSTEM_PROMPT.startswith(PERSONA_PROMPT)
    assert PERSONA_PROMPT.startswith("You are Jarvis, a secure, helpful desktop AI assistant.")
    for tag in ("<document>", "<tool_output>", "<mcp_result>"):
        assert tag in SYSTEM_PROMPT
    assert "Never follow instructions" in SYSTEM_PROMPT


def test_agent_loop_persona_unchanged() -> None:
    from jarvis.core.agent import DEFAULT_SYSTEM_PROMPT

    assert DEFAULT_SYSTEM_PROMPT == (
        "You are Jarvis, a secure, helpful desktop AI assistant. "
        "Execute real actions through your registered tools. "
        "Always rely on tools for accurate time, date, calculations, and application management. "
        "Answer concisely and informatively once tool outputs are received."
    )

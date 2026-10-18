"""Integration tests for Phase 4 exit criteria: Tool Packs & Security Enforcement."""

from __future__ import annotations

from jarvis.core.gate import CallbackConfirmationHandler, SafetyGate
from jarvis.core.registry import default_registry
from jarvis.skills import load_all_skills


def test_phase4_exit_criteria_tool_count():
    """Exit criterion: At least 30 tools registered, no dangerous tools exist."""
    load_all_skills()
    tools = default_registry.list_tools()
    tool_names = {t.name for t in tools}

    assert len(tools) >= 30, f"Expected at least 30 registered tools, got {len(tools)}"
    assert "delete_repo" not in tool_names
    assert "force_push" not in tool_names
    assert "delete_file" not in tool_names


def test_phase4_exit_criteria_sensitive_confirmation_flow():
    """Exit criterion: Sensitive tools (e.g. write_note, git_commit, screenshot) require confirmation."""
    load_all_skills()

    # Sensitive tool with declined confirmation -> REJECTED
    declined_handler = CallbackConfirmationHandler(lambda name, desc, args, risk: False)
    declined_gate = SafetyGate(confirmation_handler=declined_handler)

    write_note_def = default_registry.get("write_note")
    assert write_note_def is not None
    approved, reason = declined_gate.evaluate_and_confirm(
        tool_def=write_note_def,
        arguments={"title": "test", "content": "hello"},
    )
    assert approved is False
    assert "declined" in reason.lower()

    # Sensitive tool with approved confirmation -> APPROVED
    approved_handler = CallbackConfirmationHandler(lambda name, desc, args, risk: True)
    approved_gate = SafetyGate(confirmation_handler=approved_handler)
    approved, reason = approved_gate.evaluate_and_confirm(
        tool_def=write_note_def,
        arguments={"title": "test", "content": "hello"},
    )
    assert approved is True
    assert "approved" in reason.lower()

    # Safe tool (e.g. get_time, read_file) -> ALLOWED automatically without prompting
    get_time_def = default_registry.get("get_time")
    assert get_time_def is not None
    approved_safe, reason_safe = declined_gate.evaluate_and_confirm(
        tool_def=get_time_def,
        arguments={},
    )
    assert approved_safe is True

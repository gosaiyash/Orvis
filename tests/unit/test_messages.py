"""Unit tests for neutral LLM message structures."""

from __future__ import annotations

import json

from jarvis.llm.messages import (
    GenerationSettings,
    LLMMessage,
    LLMResponse,
    Role,
    ToolCall,
    ToolResult,
    UsageMetrics,
)


def test_tool_call_from_raw_string() -> None:
    """ToolCall parses raw JSON argument string safely."""
    tc = ToolCall.from_raw("call_1", "calculator", '{"expression": "25 * 14"}')
    assert tc.id == "call_1"
    assert tc.name == "calculator"
    assert tc.arguments == {"expression": "25 * 14"}


def test_tool_call_from_raw_dict() -> None:
    """ToolCall accepts pre-parsed argument dictionary."""
    tc = ToolCall.from_raw("call_2", "get_time", {"timezone": "UTC"})
    assert tc.arguments == {"timezone": "UTC"}


def test_tool_call_from_malformed_json() -> None:
    """ToolCall handles malformed JSON without raising an exception."""
    tc = ToolCall.from_raw("call_3", "calc", "{broken json")
    assert "__raw_unparsed__" in tc.arguments


def test_tool_result_content_formatting() -> None:
    """ToolResult formats success results and errors cleanly."""
    res_str = ToolResult(call_id="c1", name="t1", result="Success text")
    assert res_str.to_content_string() == "Success text"

    res_json = ToolResult(call_id="c2", name="t2", result={"key": "val"})
    assert json.loads(res_json.to_content_string()) == {"key": "val"}

    res_err = ToolResult(call_id="c3", name="t3", error="Denied by gate", success=False)
    assert res_err.to_content_string() == "Error: Denied by gate"


def test_llm_message_constructors() -> None:
    """LLMMessage factory methods produce valid typed messages."""
    sys_msg = LLMMessage.system("System prompt")
    assert sys_msg.role == Role.SYSTEM
    assert sys_msg.content == "System prompt"

    usr_msg = LLMMessage.user("Hello")
    assert usr_msg.role == Role.USER

    tool_call = ToolCall(id="tc1", name="calc", arguments={"expression": "1+1"})
    asst_msg = LLMMessage.assistant("Thinking...", tool_calls=[tool_call])
    assert asst_msg.role == Role.ASSISTANT
    assert asst_msg.tool_calls is not None
    assert len(asst_msg.tool_calls) == 1

    tool_res = ToolResult(call_id="tc1", name="calc", result="2")
    res_msg = LLMMessage.tool_result(tool_res)
    assert res_msg.role == Role.TOOL
    assert res_msg.tool_call_id == "tc1"
    assert res_msg.content == "2"


def test_llm_response_tool_calls_detection() -> None:
    """LLMResponse correctly flags whether tool calls are present."""
    msg_plain = LLMMessage.assistant("Done")
    resp_plain = LLMResponse(message=msg_plain, finish_reason="stop")
    assert resp_plain.has_tool_calls() is False

    tc = ToolCall(id="c1", name="get_time", arguments={})
    msg_tools = LLMMessage.assistant(content=None, tool_calls=[tc])
    resp_tools = LLMResponse(message=msg_tools, finish_reason="tool_calls")
    assert resp_tools.has_tool_calls() is True

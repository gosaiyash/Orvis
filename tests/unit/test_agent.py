"""Unit tests for the central AgentLoop with multi-step tool chaining and safety controls."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from jarvis.core.agent import AgentLoop, AgentResult
from jarvis.core.gate import SafetyGate
from jarvis.core.registry import ToolRegistry, tool
from jarvis.llm.messages import LLMMessage, LLMResponse, Role, ToolCall


@pytest.fixture
def agent_test_registry() -> ToolRegistry:
    """Create isolated registry for agent unit testing."""
    reg = ToolRegistry()

    @tool(description="Get current system time", risk="safe", registry=reg)
    def get_time(timezone: str = "UTC") -> str:
        return "12:00:00 PM UTC"

    @tool(description="Get current calendar date", risk="safe", registry=reg)
    def get_date() -> str:
        return "Sunday, October 18, 2026"

    @tool(description="Calculate math expression", risk="safe", registry=reg)
    def calculator(expression: str) -> str:
        return f"{expression} = 500"

    @tool(description="Launch application", risk="sensitive", registry=reg)
    def open_app(app_name: str) -> str:
        return f"Launched {app_name}"

    return reg


@pytest.mark.asyncio
async def test_agent_single_turn_no_tools(agent_test_registry: ToolRegistry) -> None:
    """Agent returns immediate final answer when no tool calls are needed."""
    mock_llm = MagicMock()
    mock_llm.generate = AsyncMock(
        return_value=LLMResponse(
            message=LLMMessage.assistant("I am Jarvis, ready to assist."),
            finish_reason="stop",
        )
    )

    agent = AgentLoop(llm=mock_llm, registry=agent_test_registry)
    result = await agent.run("Who are you?")

    assert result.completed is True
    assert result.final_text == "I am Jarvis, ready to assist."
    assert result.steps_taken == 1
    assert result.tool_calls_count == 0


@pytest.mark.asyncio
async def test_agent_single_tool_execution(agent_test_registry: ToolRegistry) -> None:
    """Agent detects tool call, validates and executes tool, then receives final response."""
    mock_llm = MagicMock()

    # Turn 1: Model requests get_time
    resp_step1 = LLMResponse(
        message=LLMMessage.assistant(
            content=None,
            tool_calls=[ToolCall(id="call_t1", name="get_time", arguments={"timezone": "UTC"})],
        ),
        finish_reason="tool_calls",
    )

    # Turn 2: Model gives final answer incorporating tool result
    resp_step2 = LLMResponse(
        message=LLMMessage.assistant("The current time is 12:00:00 PM UTC."),
        finish_reason="stop",
    )

    mock_llm.generate = AsyncMock(side_effect=[resp_step1, resp_step2])

    agent = AgentLoop(llm=mock_llm, registry=agent_test_registry)
    result = await agent.run("What time is it in UTC?")

    assert result.completed is True
    assert result.steps_taken == 2
    assert result.tool_calls_count == 1
    assert result.tools_used == ["get_time"]
    assert "12:00:00 PM UTC" in result.final_text


@pytest.mark.asyncio
async def test_agent_two_step_tool_chain(agent_test_registry: ToolRegistry) -> None:
    """Agent handles a multi-step tool chain across consecutive LLM turns."""
    mock_llm = MagicMock()

    # Step 1: Model requests get_date
    resp1 = LLMResponse(
        message=LLMMessage.assistant(
            tool_calls=[ToolCall(id="c1", name="get_date", arguments={})],
        ),
        finish_reason="tool_calls",
    )

    # Step 2: Model requests calculator
    resp2 = LLMResponse(
        message=LLMMessage.assistant(
            tool_calls=[ToolCall(id="c2", name="calculator", arguments={"expression": "50 * 10"})],
        ),
        finish_reason="tool_calls",
    )

    # Step 3: Model produces final combined response
    resp3 = LLMResponse(
        message=LLMMessage.assistant("Today is Sunday, October 18, 2026, and 50 * 10 is 500."),
        finish_reason="stop",
    )

    mock_llm.generate = AsyncMock(side_effect=[resp1, resp2, resp3])

    agent = AgentLoop(llm=mock_llm, registry=agent_test_registry)
    result = await agent.run("What is today's date and calculate 50 * 10?")

    assert result.completed is True
    assert result.steps_taken == 3
    assert result.tool_calls_count == 2
    assert result.tools_used == ["get_date", "calculator"]
    assert "October 18, 2026" in result.final_text
    assert "500" in result.final_text


@pytest.mark.asyncio
async def test_agent_safety_gate_blocks_sensitive_tool_in_phase2(agent_test_registry: ToolRegistry) -> None:
    """Provisional Phase 2 safety gate blocks sensitive tool calls and informs model."""
    mock_llm = MagicMock()

    # Step 1: Model requests sensitive tool 'open_app'
    resp1 = LLMResponse(
        message=LLMMessage.assistant(
            tool_calls=[ToolCall(id="c_app", name="open_app", arguments={"app_name": "chrome"})],
        ),
        finish_reason="tool_calls",
    )

    # Step 2: Model receives rejection from safety gate and reports refusal to user
    resp2 = LLMResponse(
        message=LLMMessage.assistant("I cannot launch Chrome because sensitive actions are restricted in safe-only mode."),
        finish_reason="stop",
    )

    mock_llm.generate = AsyncMock(side_effect=[resp1, resp2])

    # SafetyGate configured in safe_only_mode
    gate = SafetyGate(safe_only_mode=True)
    agent = AgentLoop(llm=mock_llm, registry=agent_test_registry, gate=gate)

    result = await agent.run("Please open Chrome")

    assert result.completed is True
    assert result.steps_taken == 2
    # Verify rejection message was provided in conversation history
    tool_res_msg = [m for m in result.messages if m.role == Role.TOOL][0]
    assert "Safety Gate" in str(tool_res_msg.content)
    assert "requires human confirmation" in str(tool_res_msg.content)


@pytest.mark.asyncio
async def test_agent_invalid_arguments_handled_gracefully(agent_test_registry: ToolRegistry) -> None:
    """Invalid tool arguments fail schema validation and return error without crashing the loop."""
    mock_llm = MagicMock()

    # Model sends unexpected argument 'invalid_param' to calculator
    resp1 = LLMResponse(
        message=LLMMessage.assistant(
            tool_calls=[ToolCall(id="bad_call", name="calculator", arguments={"invalid_param": 123})],
        ),
        finish_reason="tool_calls",
    )

    # Model recovers
    resp2 = LLMResponse(
        message=LLMMessage.assistant("Calculation failed due to bad parameter."),
        finish_reason="stop",
    )

    mock_llm.generate = AsyncMock(side_effect=[resp1, resp2])

    agent = AgentLoop(llm=mock_llm, registry=agent_test_registry)
    result = await agent.run("Calculate bad param")

    assert result.completed is True
    assert result.steps_taken == 2
    tool_res_msg = [m for m in result.messages if m.role == Role.TOOL][0]
    assert "Argument validation failed" in str(tool_res_msg.content)


@pytest.mark.asyncio
async def test_agent_step_limit_reached(agent_test_registry: ToolRegistry) -> None:
    """Agent terminates with informative outcome when max tool step limit is reached."""
    mock_llm = MagicMock()
    # Endless tool loop
    resp_loop = LLMResponse(
        message=LLMMessage.assistant(
            tool_calls=[ToolCall(id="loop_call", name="get_date", arguments={})],
        ),
        finish_reason="tool_calls",
    )
    mock_llm.generate = AsyncMock(return_value=resp_loop)

    agent = AgentLoop(llm=mock_llm, registry=agent_test_registry, max_steps=3)
    result = await agent.run("Loop forever")

    assert result.completed is False
    assert result.steps_taken == 3
    assert "maximum tool step limit" in result.final_text

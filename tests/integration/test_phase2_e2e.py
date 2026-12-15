"""End-to-end integration tests verifying all Phase 2 exit criteria."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from jarvis.core.agent import AgentLoop
from jarvis.core.config import JarvisConfig, load_config
from jarvis.core.gate import SafetyGate
from jarvis.core.registry import default_registry
from jarvis.llm.api.openai_compatible import OpenAICompatibleProvider
from jarvis.llm.failover import FailoverLLM
from jarvis.llm.factory import ProviderFactory
from jarvis.llm.messages import LLMMessage, LLMResponse, Role, ToolCall
from jarvis.skills import load_all_skills


@pytest.fixture(autouse=True)
def init_all_skills() -> None:
    load_all_skills()


@pytest.mark.asyncio
async def test_exit_criterion_provider_selection_via_configuration() -> None:
    """Exit criterion 1: OpenAI and OpenRouter can be selected through configuration."""
    cfg = load_config("jarvis/config/settings.yaml")
    # Cloud providers are disabled by default (local-first); selecting them means enabling them in config.
    cfg.llm.providers["openai"].enabled = True
    cfg.llm.providers["openrouter"].enabled = True

    # Select OpenAI as primary
    cfg.llm.primary_provider = "openai"
    providers = ProviderFactory.create_all_providers(cfg)
    assert "openai" in providers
    assert providers["openai"].get_name() == "openai"

    # Select OpenRouter as primary
    cfg.llm.primary_provider = "openrouter"
    assert "openrouter" in providers
    assert providers["openrouter"].get_name() == "openrouter"


@pytest.mark.asyncio
async def test_exit_criterion_compatible_endpoint_without_modifying_agent() -> None:
    """Exit criterion 2: A compatible endpoint can be added without modifying the agent loop."""
    custom_compatible = OpenAICompatibleProvider(
        name="custom_vllm",
        model="deepseek-v3",
        base_url="http://192.168.1.50:8000/v1",
        api_key="token-123",
    )

    custom_compatible.generate = AsyncMock(
        return_value=LLMResponse(
            message=LLMMessage.assistant("Response from custom compatible endpoint."),
            finish_reason="stop",
        )
    )

    cfg = load_config("jarvis/config/settings.yaml")
    orchestrator = FailoverLLM(config=cfg, providers={"custom_vllm": custom_compatible})
    orchestrator.execution_order = ["custom_vllm"]

    agent = AgentLoop(llm=orchestrator, registry=default_registry)
    result = await agent.run("Hello custom endpoint")

    assert result.completed is True
    assert result.final_text == "Response from custom compatible endpoint."


@pytest.mark.asyncio
async def test_exit_criterion_two_step_tool_chain() -> None:
    """Exit criterion 4: A two-step tool chain works correctly in the agent loop."""
    mock_llm = MagicMock()

    # Step 1: Model calls get_date
    r1 = LLMResponse(
        message=LLMMessage.assistant(
            tool_calls=[ToolCall(id="c1", name="get_date", arguments={})],
        ),
        finish_reason="tool_calls",
    )

    # Step 2: Model calls calculator
    r2 = LLMResponse(
        message=LLMMessage.assistant(
            tool_calls=[ToolCall(id="c2", name="calculator", arguments={"expression": "100 * 5"})],
        ),
        finish_reason="tool_calls",
    )

    # Step 3: Model finishes with final summary
    r3 = LLMResponse(
        message=LLMMessage.assistant("Date checked, and 100 * 5 is 500."),
        finish_reason="stop",
    )

    mock_llm.generate = AsyncMock(side_effect=[r1, r2, r3])

    agent = AgentLoop(llm=mock_llm, registry=default_registry)
    result = await agent.run("Check the date and calculate 100 * 5")

    assert result.completed is True
    assert result.steps_taken == 3
    assert result.tool_calls_count == 2
    assert "calculator" in result.tools_used
    assert "get_date" in result.tools_used


@pytest.mark.asyncio
async def test_exit_criterion_history_survives_provider_switch_via_neutral_format() -> None:
    """Exit criterion 5: Conversation history survives a provider switch through the neutral message format."""
    # Provider 1 (OpenAI) executes tool call get_time
    mock_p1 = MagicMock()
    mock_p1.generate = AsyncMock(
        return_value=LLMResponse(
            message=LLMMessage.assistant(
                tool_calls=[ToolCall(id="p1_call", name="get_time", arguments={})],
            ),
            finish_reason="tool_calls",
            provider="openai",
        )
    )

    # Provider 2 (OpenRouter) receives conversation with previous tool result and completes
    mock_p2 = MagicMock()
    mock_p2.generate = AsyncMock(
        return_value=LLMResponse(
            message=LLMMessage.assistant("Switched to OpenRouter: The time is verified."),
            finish_reason="stop",
            provider="openrouter",
        )
    )

    cfg = load_config("jarvis/config/settings.yaml")
    orchestrator = FailoverLLM(config=cfg, providers={"openai": mock_p1, "openrouter": mock_p2})

    # Mock FailoverLLM to switch provider between turn 1 and turn 2
    orchestrator.generate = AsyncMock(side_effect=[
        mock_p1.generate.return_value,
        mock_p2.generate.return_value,
    ])

    agent = AgentLoop(llm=orchestrator, registry=default_registry)
    result = await agent.run("Tell me the time")

    assert result.completed is True
    assert "Switched to OpenRouter" in result.final_text
    # Verify tool result from turn 1 exists in conversation history
    tool_msg = [m for m in result.messages if m.role == Role.TOOL][0]
    assert tool_msg.tool_call_id == "p1_call"
    assert "current time" in str(tool_msg.content).lower()


@pytest.mark.asyncio
async def test_exit_criterion_local_degraded_mode_completion() -> None:
    """Exit criterion 6: When cloud access is disabled, assistant completes task via local model."""
    mock_ollama = MagicMock()
    mock_ollama.generate = AsyncMock(
        return_value=LLMResponse(
            message=LLMMessage.assistant("Local model completion: Task complete offline."),
            finish_reason="stop",
            provider="ollama",
        )
    )

    cfg = load_config("jarvis/config/settings.yaml")
    cfg.llm.primary_provider = "ollama"
    cfg.llm.cloud_fallback_order = []

    orchestrator = FailoverLLM(config=cfg, providers={"ollama": mock_ollama})
    agent = AgentLoop(llm=orchestrator, registry=default_registry)
    result = await agent.run("Local offline task")

    assert result.completed is True
    assert "offline" in result.final_text.lower()


@pytest.mark.asyncio
async def test_exit_criterion_fail_closed_safe_only_policy() -> None:
    """Exit criterion 8: Non-safe actions fail closed under provisional safe-only execution policy."""
    mock_llm = MagicMock()
    # Model requests sensitive open_app
    mock_llm.generate = AsyncMock(
        return_value=LLMResponse(
            message=LLMMessage.assistant(
                tool_calls=[ToolCall(id="c_launch", name="open_app", arguments={"app_name": "calc"})],
            ),
            finish_reason="tool_calls",
        )
    )

    agent = AgentLoop(llm=mock_llm, registry=default_registry, gate=SafetyGate(safe_only_mode=True), max_steps=1)
    result = await agent.run("Launch calculator")

    # Safety gate must have blocked the tool execution
    tool_msg = [m for m in result.messages if m.role == Role.TOOL][0]
    assert "Safety Gate" in str(tool_msg.content)
    assert "Execution blocked" in str(tool_msg.content)

"""Unit tests for FailoverLLM multi-provider orchestrator."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from jarvis.core.config import JarvisConfig, load_config
from jarvis.llm.circuit import CircuitState
from jarvis.llm.errors import (
    AuthenticationError,
    NonRetryableError,
    ProviderUnavailableError,
    TransientError,
)
from jarvis.llm.failover import FailoverLLM
from jarvis.llm.messages import LLMMessage, LLMResponse, Role


@pytest.mark.asyncio
async def test_failover_primary_success() -> None:
    """Primary provider succeeds on first attempt without failover."""
    cfg = load_config("jarvis/config/settings.yaml")

    mock_openai = MagicMock()
    mock_openai.generate = AsyncMock(
        return_value=LLMResponse(message=LLMMessage.assistant("Primary answer"), provider="openai")
    )

    mock_openrouter = MagicMock()
    mock_ollama = MagicMock()

    providers = {
        "openai": mock_openai,
        "openrouter": mock_openrouter,
        "ollama": mock_ollama,
    }

    orchestrator = FailoverLLM(config=cfg, providers=providers)
    res = await orchestrator.generate([LLMMessage.user("Hello")])

    assert res.message.content == "Primary answer"
    assert res.provider == "openai"
    mock_openai.generate.assert_called_once()
    mock_openrouter.generate.assert_not_called()
    mock_ollama.generate.assert_not_called()


@pytest.mark.asyncio
async def test_failover_on_transient_failure() -> None:
    """Primary transient failure exhausts retries and fails over to secondary cloud provider."""
    cfg = load_config("jarvis/config/settings.yaml")

    mock_openai = MagicMock()
    mock_openai.generate = AsyncMock(
        side_effect=TransientError("Connection timed out", provider="openai")
    )

    mock_openrouter = MagicMock()
    mock_openrouter.generate = AsyncMock(
        return_value=LLMResponse(message=LLMMessage.assistant("Fallback answer"), provider="openrouter")
    )

    mock_ollama = MagicMock()

    providers = {
        "openai": mock_openai,
        "openrouter": mock_openrouter,
        "ollama": mock_ollama,
    }

    orchestrator = FailoverLLM(config=cfg, providers=providers)
    res = await orchestrator.generate([LLMMessage.user("Hello")])

    assert res.message.content == "Fallback answer"
    assert res.provider == "openrouter"
    # Primary attempted + 1 retry = 2 calls
    assert mock_openai.generate.call_count == 2
    mock_openrouter.generate.assert_called_once()


@pytest.mark.asyncio
async def test_failover_on_auth_failure() -> None:
    """Auth error on primary (401/403) does not retry same provider and fails over."""
    cfg = load_config("jarvis/config/settings.yaml")

    mock_openai = MagicMock()
    mock_openai.generate = AsyncMock(
        side_effect=AuthenticationError("Invalid API key", provider="openai", status_code=401)
    )

    mock_openrouter = MagicMock()
    mock_openrouter.generate = AsyncMock(
        return_value=LLMResponse(message=LLMMessage.assistant("OpenRouter response"), provider="openrouter")
    )

    providers = {"openai": mock_openai, "openrouter": mock_openrouter}
    orchestrator = FailoverLLM(config=cfg, providers=providers)
    res = await orchestrator.generate([LLMMessage.user("Hello")])

    assert res.provider == "openrouter"
    # Zero retries on auth error
    assert mock_openai.generate.call_count == 1
    mock_openrouter.generate.assert_called_once()


@pytest.mark.asyncio
async def test_failover_non_retryable_raises_immediately() -> None:
    """Non-retryable error (HTTP 400 bad request) raises immediately and does not fail over."""
    cfg = load_config("jarvis/config/settings.yaml")

    mock_openai = MagicMock()
    mock_openai.generate = AsyncMock(
        side_effect=NonRetryableError("Invalid parameter", provider="openai", status_code=400)
    )

    mock_openrouter = MagicMock()

    providers = {"openai": mock_openai, "openrouter": mock_openrouter}
    orchestrator = FailoverLLM(config=cfg, providers=providers)

    with pytest.raises(NonRetryableError, match="Invalid parameter"):
        await orchestrator.generate([LLMMessage.user("Hello")])

    mock_openrouter.generate.assert_not_called()


@pytest.mark.asyncio
async def test_failover_skips_open_circuit_breaker() -> None:
    """Provider with OPEN circuit is skipped immediately without sending requests."""
    cfg = load_config("jarvis/config/settings.yaml")

    mock_openai = MagicMock()
    mock_openrouter = MagicMock()
    mock_openrouter.generate = AsyncMock(
        return_value=LLMResponse(message=LLMMessage.assistant("Recovered via openrouter"), provider="openrouter")
    )

    providers = {"openai": mock_openai, "openrouter": mock_openrouter}
    orchestrator = FailoverLLM(config=cfg, providers=providers)

    # Force trip OpenAI circuit breaker
    breaker = orchestrator.circuit_breakers["openai"]
    for _ in range(3):
        await breaker.record_failure(qualifies_for_trip=True)
    assert breaker.state == CircuitState.OPEN

    res = await orchestrator.generate([LLMMessage.user("Hello")])
    assert res.provider == "openrouter"
    mock_openai.generate.assert_not_called()


@pytest.mark.asyncio
async def test_all_providers_failing_raises_provider_unavailable() -> None:
    """When all configured providers fail, ProviderUnavailableError is raised."""
    cfg = load_config("jarvis/config/settings.yaml")

    mock_openai = MagicMock()
    mock_openai.generate = AsyncMock(side_effect=TransientError("OpenAI down", provider="openai"))

    mock_openrouter = MagicMock()
    mock_openrouter.generate = AsyncMock(side_effect=TransientError("OpenRouter down", provider="openrouter"))

    mock_ollama = MagicMock()
    mock_ollama.generate = AsyncMock(side_effect=TransientError("Ollama down", provider="ollama"))

    providers = {"openai": mock_openai, "openrouter": mock_openrouter, "ollama": mock_ollama}
    orchestrator = FailoverLLM(config=cfg, providers=providers)

    with pytest.raises(ProviderUnavailableError, match="All configured LLM providers failed"):
        await orchestrator.generate([LLMMessage.user("Hello")])

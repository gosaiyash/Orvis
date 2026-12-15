"""Unit tests for individual LLM provider adapters."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from jarvis.core.schemas import generate_json_schema
from jarvis.llm.api.local_provider import LocalProvider
from jarvis.llm.api.openai_compatible import OpenAICompatibleProvider
from jarvis.llm.api.openai_provider import OpenAIProvider
from jarvis.llm.api.openrouter_provider import OpenRouterProvider
from jarvis.llm.errors import (
    AuthenticationError,
    ModelNotFoundError,
    NonRetryableError,
    TransientError,
)
from jarvis.llm.messages import LLMMessage, Role, ToolCall


@pytest.mark.asyncio
async def test_openai_provider_tool_call_generation() -> None:
    """OpenAIProvider translates tool calls from OpenAI completion format."""
    mock_tc = MagicMock()
    mock_tc.id = "call_abc123"
    mock_tc.function.name = "get_time"
    mock_tc.function.arguments = '{"timezone": "UTC"}'

    mock_msg = MagicMock()
    mock_msg.content = None
    mock_msg.tool_calls = [mock_tc]

    mock_choice = MagicMock()
    mock_choice.message = mock_msg
    mock_choice.finish_reason = "tool_calls"

    mock_resp = MagicMock()
    mock_resp.choices = [mock_choice]
    mock_resp.usage = None
    mock_resp.model = "gpt-4o-mini"

    provider = OpenAIProvider(model="gpt-4o-mini", api_key="sk-fake-valid-key-999")
    with patch.object(provider._client.chat.completions, "create", new_callable=AsyncMock) as mock_create:
        mock_create.return_value = mock_resp

        messages = [LLMMessage.user("What time is it?")]
        response = await provider.generate(messages)

        assert response.has_tool_calls() is True
        assert len(response.message.tool_calls) == 1
        assert response.message.tool_calls[0].name == "get_time"
        assert response.message.tool_calls[0].arguments == {"timezone": "UTC"}


@pytest.mark.asyncio
async def test_openai_provider_missing_key_raises_auth_error() -> None:
    """OpenAIProvider raises AuthenticationError when API key is missing."""
    with patch("jarvis.llm.api.openai_provider.get_credential", return_value=None):
        provider = OpenAIProvider(api_key=None)
        with pytest.raises(AuthenticationError, match="OpenAI API key missing"):
            await provider.generate([LLMMessage.user("Hello")])


@pytest.mark.asyncio
async def test_openrouter_provider_generation() -> None:
    """OpenRouterProvider parses OpenRouter responses and formats headers."""
    provider = OpenRouterProvider(
        model="meta-llama/llama-3.3-70b-instruct",
        api_key="sk-or-v1-fakekey999",
    )

    fake_response_data = {
        "model": "meta-llama/llama-3.3-70b-instruct",
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": "Hello from OpenRouter!",
                },
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }

    mock_httpx_resp = MagicMock()
    mock_httpx_resp.status_code = 200
    mock_httpx_resp.json.return_value = fake_response_data

    with patch("httpx.AsyncClient.post", new_callable=AsyncMock) as mock_post:
        mock_post.return_value = mock_httpx_resp

        messages = [LLMMessage.user("Hi")]
        response = await provider.generate(messages)

        assert response.message.content == "Hello from OpenRouter!"
        assert response.finish_reason == "stop"
        assert response.usage.total_tokens == 15

        # Verify application headers
        call_kwargs = mock_post.call_args[1]
        assert "Authorization" in call_kwargs["headers"]
        assert "X-Title" in call_kwargs["headers"]


@pytest.mark.asyncio
async def test_openai_compatible_provider_custom_endpoint() -> None:
    """OpenAICompatibleProvider supports arbitrary compatible services like Groq/vLLM."""
    provider = OpenAICompatibleProvider(
        name="groq",
        model="llama3-70b",
        base_url="https://api.groq.com/openai/v1",
        api_key="gsk-fake-key",
    )

    fake_resp = {
        "choices": [{"message": {"role": "assistant", "content": "Groq response"}, "finish_reason": "stop"}]
    }
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = fake_resp

    with patch("httpx.AsyncClient.post", new_callable=AsyncMock) as mock_post:
        mock_post.return_value = mock_resp

        res = await provider.generate([LLMMessage.user("Hello")])
        assert res.message.content == "Groq response"
        assert res.provider == "groq"


@pytest.mark.asyncio
async def test_local_provider_ollama_generation() -> None:
    """LocalProvider communicates with Ollama without external network requests."""
    provider = LocalProvider(model="qwen2.5:3b", base_url="http://127.0.0.1:11434")

    fake_ollama_resp = {
        "model": "qwen2.5:3b",
        "message": {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "function": {
                        "name": "calculator",
                        "arguments": {"expression": "25 * 14"},
                    }
                }
            ],
        },
        "done": True,
        "done_reason": "stop",
    }
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = fake_ollama_resp

    with patch("httpx.AsyncClient.post", new_callable=AsyncMock) as mock_post:
        mock_post.return_value = mock_resp

        messages = [LLMMessage.user("Multiply 25 by 14")]
        response = await provider.generate(messages)

        assert response.has_tool_calls() is True
        assert response.message.tool_calls[0].name == "calculator"
        assert response.message.tool_calls[0].arguments == {"expression": "25 * 14"}


@pytest.mark.asyncio
async def test_local_provider_model_not_found_raises_error() -> None:
    """LocalProvider raises ModelNotFoundError when Ollama returns 404."""
    provider = LocalProvider(model="missing-model:latest")

    mock_resp = MagicMock()
    mock_resp.status_code = 404
    mock_resp.text = "model 'missing-model' not found"

    with patch("httpx.AsyncClient.post", new_callable=AsyncMock) as mock_post:
        mock_post.return_value = mock_resp

        with pytest.raises(ModelNotFoundError, match="is not installed in Ollama"):
            await provider.generate([LLMMessage.user("Hi")])


# --------------------------------------------------------------------------- HTTP 404 -> ModelNotFoundError
@pytest.mark.asyncio
async def test_openai_provider_model_not_found_raises_model_not_found() -> None:
    """A 404 from an OpenAI-API server (unknown model) is ModelNotFoundError, not a retryable error."""
    import httpx
    import openai

    provider = OpenAIProvider(model="no-such-model", api_key="sk-test-key")
    request = httpx.Request("POST", "http://127.0.0.1:11434/v1/chat/completions")
    not_found = openai.NotFoundError(
        "model 'no-such-model' not found",
        response=httpx.Response(404, request=request),
        body={"error": {"message": "model 'no-such-model' not found"}},
    )
    provider._client = MagicMock()
    provider._client.chat.completions.create = AsyncMock(side_effect=not_found)

    with pytest.raises(ModelNotFoundError, match="no-such-model") as info:
        await provider.generate([LLMMessage.user("Hi")])
    assert info.value.status_code == 404
    assert info.value.provider == "openai"


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["compatible", "openrouter"])
async def test_http_providers_map_404_to_model_not_found(kind: str) -> None:
    if kind == "compatible":
        provider = OpenAICompatibleProvider(name="localopenai", model="no-such-model",
                                            base_url="http://127.0.0.1:11434/v1", api_key="local")
    else:
        provider = OpenRouterProvider(model="no-such/model", api_key="sk-or-test")

    mock_resp = MagicMock()
    mock_resp.status_code = 404
    mock_resp.text = '{"error": "model not found"}'
    with patch("httpx.AsyncClient.post", new_callable=AsyncMock, return_value=mock_resp):
        with pytest.raises(ModelNotFoundError) as info:
            await provider.generate([LLMMessage.user("Hi")])
    assert info.value.status_code == 404


@pytest.mark.asyncio
async def test_failover_skips_missing_model_without_retry() -> None:
    """FailoverLLM moves to the next provider at once on ModelNotFoundError (no backoff retries)."""
    from jarvis.core.config import load_config
    from jarvis.llm.failover import FailoverLLM
    from jarvis.llm.messages import LLMResponse

    cfg = load_config("jarvis/config/settings.yaml")
    primary = MagicMock()
    primary.generate = AsyncMock(side_effect=ModelNotFoundError("missing", provider="openai", status_code=404))
    fallback = MagicMock()
    fallback.generate = AsyncMock(return_value=LLMResponse(message=LLMMessage.assistant("from fallback"), provider="openrouter"))

    llm = FailoverLLM(cfg, providers={"openai": primary, "openrouter": fallback, "ollama": MagicMock()})
    res = await llm.generate([LLMMessage.user("Hi")])

    assert res.message.content == "from fallback"
    primary.generate.assert_called_once()  # max_retries_per_provider is 1, so a retry would make this 2

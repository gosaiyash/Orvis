"""OpenRouter Provider Adapter for Jarvis.

Uses OpenRouter's OpenAI-compatible completions API with routing headers.
Translates neutral messages and maps provider exceptions.
"""

from __future__ import annotations

import json
from typing import Any

import httpx

from jarvis.core.credentials import get_credential
from jarvis.core.health import HealthResult, check_openrouter_health
from jarvis.core.logger import get_logger
from jarvis.core.schemas import ToolDefinition
from jarvis.llm.api.openai_provider import _neutral_to_openai_message
from jarvis.llm.base import ProviderCapabilities
from jarvis.llm.errors import (
    AuthenticationError,
    ContextLimitError,
    ModelNotFoundError,
    NonRetryableError,
    TransientError,
)
from jarvis.llm.messages import (
    GenerationSettings,
    LLMMessage,
    LLMResponse,
    Role,
    ToolCall,
    UsageMetrics,
)

logger = get_logger("jarvis.llm.openrouter")


class OpenRouterProvider:
    """OpenRouter provider adapter."""

    def __init__(
        self,
        model: str = "meta-llama/llama-3.3-70b-instruct",
        base_url: str = "https://openrouter.ai/api/v1",
        api_key: str | None = None,
        timeout_seconds: float = 30.0,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self._api_key = api_key or get_credential("openrouter", "OPENROUTER_API_KEY")

    def get_name(self) -> str:
        return "openrouter"

    def get_capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(
            supports_tools=True,
            supports_streaming=False,
            supports_system_message=True,
            max_context_window=131072,
        )

    async def health_check(self) -> HealthResult:
        return check_openrouter_health(
            api_key=self._api_key,
            base_url=self.base_url,
            model=self.model,
            timeout_seconds=5.0,
        )

    async def generate(
        self,
        messages: list[LLMMessage],
        tools: list[ToolDefinition] | None = None,
        settings: GenerationSettings | None = None,
    ) -> LLMResponse:
        """Execute chat completion request with OpenRouter."""
        if not self._api_key:
            raise AuthenticationError(
                "OpenRouter API key missing. Configure via 'python main.py set-key openrouter' or OPENROUTER_API_KEY.",
                provider="openrouter",
            )

        gen_settings = settings or GenerationSettings()
        wire_messages = [_neutral_to_openai_message(m) for m in messages]

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": wire_messages,
            "temperature": gen_settings.temperature,
            "max_tokens": gen_settings.max_output_tokens,
        }

        if tools:
            payload["tools"] = [t.to_openai_schema() for t in tools]
            payload["tool_choice"] = "auto"

        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/jarvis-assistant",
            "X-Title": "Jarvis Desktop Assistant",
        }

        url = f"{self.base_url}/chat/completions"

        try:
            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                resp = await client.post(url, headers=headers, json=payload)
        except (httpx.ConnectError, httpx.ConnectTimeout, httpx.ReadTimeout) as exc:
            raise TransientError(f"OpenRouter connection/timeout error: {exc}", provider="openrouter") from exc
        except Exception as exc:
            raise TransientError(f"Unexpected error communicating with OpenRouter: {exc}", provider="openrouter") from exc

        if resp.status_code == 401 or resp.status_code == 403:
            raise AuthenticationError(
                f"OpenRouter authentication failed (HTTP {resp.status_code}): {resp.text}",
                provider="openrouter",
                status_code=resp.status_code,
            )
        elif resp.status_code == 429:
            raise TransientError(
                f"OpenRouter rate limit or quota exceeded: {resp.text}",
                provider="openrouter",
                status_code=429,
            )
        elif resp.status_code == 400:
            err_text = resp.text.lower()
            if "context" in err_text and ("length" in err_text or "token" in err_text):
                raise ContextLimitError(f"OpenRouter context limit exceeded: {resp.text}", provider="openrouter", status_code=400)
            raise NonRetryableError(f"OpenRouter bad request: {resp.text}", provider="openrouter", status_code=400)
        elif resp.status_code >= 500:
            raise TransientError(f"OpenRouter server error (HTTP {resp.status_code}): {resp.text}", provider="openrouter", status_code=resp.status_code)
        elif resp.status_code == 404:
            raise ModelNotFoundError(
                f"OpenRouter model '{self.model}' was not found (HTTP 404): {resp.text}", provider="openrouter", status_code=404
            )
        elif resp.status_code != 200:
            raise TransientError(f"OpenRouter returned unexpected status {resp.status_code}: {resp.text}", provider="openrouter", status_code=resp.status_code)

        data = resp.json()
        choice = data["choices"][0]
        msg_data = choice["message"]

        tool_calls: list[ToolCall] = []
        if "tool_calls" in msg_data and msg_data["tool_calls"]:
            for tc in msg_data["tool_calls"]:
                call_id = tc["id"]
                fn_name = tc["function"]["name"]
                fn_args = tc["function"]["arguments"]
                tool_calls.append(ToolCall.from_raw(call_id, fn_name, fn_args))

        neutral_msg = LLMMessage(
            role=Role.ASSISTANT,
            content=msg_data.get("content"),
            tool_calls=tool_calls if tool_calls else None,
        )

        usage = None
        if "usage" in data:
            usage = UsageMetrics(
                prompt_tokens=data["usage"].get("prompt_tokens", 0),
                completion_tokens=data["usage"].get("completion_tokens", 0),
                total_tokens=data["usage"].get("total_tokens", 0),
            )

        return LLMResponse(
            message=neutral_msg,
            finish_reason=choice.get("finish_reason"),
            usage=usage,
            provider="openrouter",
            model=data.get("model", self.model),
            raw=data,
        )

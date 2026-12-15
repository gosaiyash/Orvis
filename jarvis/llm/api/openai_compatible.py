"""OpenAI-Compatible Generic Provider Adapter for Jarvis.

Enables integration with Groq, Together AI, DeepSeek, Mistral, vLLM, and any
OpenAI-wire-compatible chat completions endpoint without modifying the agent core.
"""

from __future__ import annotations

import json
from typing import Any

import httpx

from jarvis.core.credentials import get_credential
from jarvis.core.health import HealthResult, HealthStatus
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

logger = get_logger("jarvis.llm.compatible")


class OpenAICompatibleProvider:
    """Generic OpenAI-compatible provider adapter."""

    def __init__(
        self,
        name: str,
        model: str,
        base_url: str,
        api_key_env: str | None = None,
        api_key: str | None = None,
        timeout_seconds: float = 30.0,
        custom_headers: dict[str, str] | None = None,
        supports_tools: bool = True,
    ) -> None:
        self.name = name
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.custom_headers = custom_headers or {}
        self.supports_tools = supports_tools

        key_env = api_key_env or f"{name.upper()}_API_KEY"
        self._api_key = api_key or get_credential(name, key_env)

    def get_name(self) -> str:
        return self.name

    def get_capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(
            supports_tools=self.supports_tools,
            supports_streaming=False,
            supports_system_message=True,
            max_context_window=32768,
        )

    async def health_check(self) -> HealthResult:
        if not self._api_key:
            return HealthResult(
                service=self.name,
                status=HealthStatus.NOT_CONFIGURED,
                message=f"Credential for '{self.name}' is missing.",
            )
        try:
            headers = {"Authorization": f"Bearer {self._api_key}", **self.custom_headers}
            url = f"{self.base_url}/models"
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.get(url, headers=headers)
            if resp.status_code == 200:
                return HealthResult(
                    service=self.name,
                    status=HealthStatus.HEALTHY,
                    message=f"Compatible endpoint '{self.name}' verified.",
                )
            elif resp.status_code in (401, 403):
                return HealthResult(
                    service=self.name,
                    status=HealthStatus.UNHEALTHY,
                    message=f"Authentication failed for '{self.name}'.",
                )
            return HealthResult(
                service=self.name,
                status=HealthStatus.DEGRADED,
                message=f"Endpoint '{self.name}' returned status {resp.status_code}.",
            )
        except Exception as exc:
            return HealthResult(
                service=self.name,
                status=HealthStatus.UNHEALTHY,
                message=f"Could not reach '{self.name}': {exc}",
            )

    async def generate(
        self,
        messages: list[LLMMessage],
        tools: list[ToolDefinition] | None = None,
        settings: GenerationSettings | None = None,
    ) -> LLMResponse:
        gen_settings = settings or GenerationSettings()
        wire_messages = [_neutral_to_openai_message(m) for m in messages]

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": wire_messages,
            "temperature": gen_settings.temperature,
            "max_tokens": gen_settings.max_output_tokens,
        }

        if tools and self.supports_tools:
            payload["tools"] = [t.to_openai_schema() for t in tools]
            payload["tool_choice"] = "auto"

        headers = {
            "Content-Type": "application/json",
            **self.custom_headers,
        }
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        url = f"{self.base_url}/chat/completions"

        try:
            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                resp = await client.post(url, headers=headers, json=payload)
        except (httpx.ConnectError, httpx.ConnectTimeout, httpx.ReadTimeout) as exc:
            raise TransientError(f"{self.name} connection/timeout error: {exc}", provider=self.name) from exc
        except Exception as exc:
            raise TransientError(f"Unexpected error with {self.name}: {exc}", provider=self.name) from exc

        if resp.status_code in (401, 403):
            raise AuthenticationError(
                f"{self.name} authentication failed (HTTP {resp.status_code})",
                provider=self.name,
                status_code=resp.status_code,
            )
        elif resp.status_code == 429:
            raise TransientError(f"{self.name} rate limit exceeded", provider=self.name, status_code=429)
        elif resp.status_code == 400:
            if "context" in resp.text.lower():
                raise ContextLimitError(f"{self.name} context limit exceeded", provider=self.name, status_code=400)
            raise NonRetryableError(f"{self.name} bad request: {resp.text}", provider=self.name, status_code=400)
        elif resp.status_code >= 500:
            raise TransientError(f"{self.name} server error (HTTP {resp.status_code})", provider=self.name, status_code=resp.status_code)
        elif resp.status_code == 404:
            raise ModelNotFoundError(
                f"{self.name}: model '{self.model}' was not found (HTTP 404)", provider=self.name, status_code=404
            )
        elif resp.status_code != 200:
            raise TransientError(f"{self.name} unexpected status {resp.status_code}", provider=self.name, status_code=resp.status_code)

        data = resp.json()
        choice = data["choices"][0]
        msg_data = choice["message"]

        tool_calls: list[ToolCall] = []
        if "tool_calls" in msg_data and msg_data["tool_calls"]:
            for tc in msg_data["tool_calls"]:
                call_id = tc.get("id", "call_generic")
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
            provider=self.name,
            model=data.get("model", self.model),
            raw=data,
        )

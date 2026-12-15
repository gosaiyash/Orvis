"""OpenAI Provider Adapter for Jarvis using the official AsyncOpenAI SDK.

Translates between neutral LLM models and OpenAI's chat completions format.
Maps OpenAI SDK exceptions into typed ProviderErrors.
"""

from __future__ import annotations

import json
from typing import Any

import openai
from openai import AsyncOpenAI

from jarvis.core.credentials import get_credential
from jarvis.core.health import HealthResult, check_openai_health
from jarvis.core.logger import get_logger
from jarvis.core.schemas import ToolDefinition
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

logger = get_logger("jarvis.llm.openai")


def _neutral_to_openai_message(msg: LLMMessage) -> dict[str, Any]:
    """Convert an internal LLMMessage into an OpenAI message dictionary."""
    out: dict[str, Any] = {"role": msg.role.value if isinstance(msg.role, Role) else str(msg.role)}

    if msg.content is not None:
        out["content"] = msg.content
    else:
        out["content"] = ""

    if msg.role == Role.ASSISTANT and msg.tool_calls:
        out["tool_calls"] = [
            {
                "id": tc.id,
                "type": "function",
                "function": {
                    "name": tc.name,
                    "arguments": json.dumps(tc.arguments) if isinstance(tc.arguments, dict) else str(tc.arguments),
                },
            }
            for tc in msg.tool_calls
        ]

    if msg.role == Role.TOOL:
        out["tool_call_id"] = msg.tool_call_id or "call_unknown"

    return out


class OpenAIProvider:
    """Native OpenAI provider adapter."""

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        api_key: str | None = None,
        timeout_seconds: float = 30.0,
    ) -> None:
        self.model = model
        self.timeout_seconds = timeout_seconds
        self._api_key = api_key or get_credential("openai", "OPENAI_API_KEY")
        self._client: AsyncOpenAI | None = None

        if self._api_key:
            self._client = AsyncOpenAI(api_key=self._api_key, timeout=timeout_seconds)

    def get_name(self) -> str:
        return "openai"

    def get_capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(
            supports_tools=True,
            supports_streaming=True,
            supports_system_message=True,
            max_context_window=128000,
        )

    async def health_check(self) -> HealthResult:
        return check_openai_health(api_key=self._api_key, model=self.model, timeout_seconds=5.0)

    async def generate(
        self,
        messages: list[LLMMessage],
        tools: list[ToolDefinition] | None = None,
        settings: GenerationSettings | None = None,
    ) -> LLMResponse:
        """Execute chat completion request with OpenAI."""
        if not self._api_key or not self._client:
            raise AuthenticationError(
                "OpenAI API key missing. Configure via 'python main.py set-key openai' or OPENAI_API_KEY.",
                provider="openai",
            )

        gen_settings = settings or GenerationSettings()
        openai_messages = [_neutral_to_openai_message(m) for m in messages]

        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": openai_messages,
            "temperature": gen_settings.temperature,
            "max_tokens": gen_settings.max_output_tokens,
        }

        if tools:
            kwargs["tools"] = [t.to_openai_schema() for t in tools]
            kwargs["tool_choice"] = "auto"

        try:
            raw_resp = await self._client.chat.completions.create(**kwargs)
        except openai.AuthenticationError as exc:
            raise AuthenticationError(f"OpenAI authentication failed: {exc}", provider="openai", status_code=401) from exc
        except openai.RateLimitError as exc:
            raise TransientError(f"OpenAI rate limit exceeded: {exc}", provider="openai", status_code=429) from exc
        except openai.BadRequestError as exc:
            if "context_length_exceeded" in str(exc).lower():
                raise ContextLimitError(f"OpenAI context limit exceeded: {exc}", provider="openai", status_code=400) from exc
            raise NonRetryableError(f"OpenAI bad request: {exc}", provider="openai", status_code=400) from exc
        except openai.NotFoundError as exc:
            raise ModelNotFoundError(
                f"OpenAI model '{self.model}' was not found (HTTP 404): {exc}", provider="openai", status_code=404
            ) from exc
        except (openai.APITimeoutError, openai.APIConnectionError) as exc:
            raise TransientError(f"OpenAI network/timeout error: {exc}", provider="openai") from exc
        except openai.InternalServerError as exc:
            raise TransientError(f"OpenAI server error: {exc}", provider="openai", status_code=500) from exc
        except Exception as exc:
            raise TransientError(f"Unexpected OpenAI error: {exc}", provider="openai") from exc

        # Translate response into neutral structure
        choice = raw_resp.choices[0]
        msg = choice.message

        tool_calls: list[ToolCall] = []
        if msg.tool_calls:
            for tc in msg.tool_calls:
                call_id = tc.id
                func_name = tc.function.name
                func_args = tc.function.arguments
                tool_calls.append(ToolCall.from_raw(call_id, func_name, func_args))

        neutral_msg = LLMMessage(
            role=Role.ASSISTANT,
            content=msg.content,
            tool_calls=tool_calls if tool_calls else None,
        )

        usage = None
        if raw_resp.usage:
            usage = UsageMetrics(
                prompt_tokens=raw_resp.usage.prompt_tokens,
                completion_tokens=raw_resp.usage.completion_tokens,
                total_tokens=raw_resp.usage.total_tokens,
            )

        return LLMResponse(
            message=neutral_msg,
            finish_reason=choice.finish_reason,
            usage=usage,
            provider="openai",
            model=raw_resp.model,
        )

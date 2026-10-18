"""Local Ollama Provider Adapter for Jarvis.

Operates purely offline against the local Ollama daemon.
Never initiates cloud API requests. Supports local function calling where the model supports it.
"""

from __future__ import annotations

import json
from typing import Any

import httpx

from jarvis.core.health import HealthResult, check_ollama_health
from jarvis.core.logger import get_logger
from jarvis.core.schemas import ToolDefinition
from jarvis.llm.base import ProviderCapabilities
from jarvis.llm.errors import (
    ContextLimitError,
    ModelNotFoundError,
    NonRetryableError,
    ProviderUnavailableError,
    TransientError,
)
from jarvis.llm.messages import (
    GenerationSettings,
    LLMMessage,
    LLMResponse,
    Role,
    ToolCall,
)

logger = get_logger("jarvis.llm.local")


class LocalProvider:
    """Local Ollama provider adapter."""

    def __init__(
        self,
        model: str = "qwen2.5:3b",
        base_url: str = "http://127.0.0.1:11434",
        timeout_seconds: float = 60.0,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds

    def get_name(self) -> str:
        return "ollama"

    def get_capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(
            supports_tools=True,
            supports_streaming=False,
            supports_system_message=True,
            max_context_window=32768,
        )

    async def health_check(self) -> HealthResult:
        return check_ollama_health(
            base_url=self.base_url,
            target_model=self.model,
            timeout_seconds=2.0,
        )

    def _neutral_to_ollama_message(self, msg: LLMMessage) -> dict[str, Any]:
        """Convert neutral LLMMessage to Ollama chat message."""
        role_str = msg.role.value if isinstance(msg.role, Role) else str(msg.role)
        out: dict[str, Any] = {"role": role_str, "content": msg.content or ""}

        if msg.role == Role.ASSISTANT and msg.tool_calls:
            out["tool_calls"] = [
                {
                    "function": {
                        "name": tc.name,
                        "arguments": tc.arguments,
                    }
                }
                for tc in msg.tool_calls
            ]

        return out

    async def generate(
        self,
        messages: list[LLMMessage],
        tools: list[ToolDefinition] | None = None,
        settings: GenerationSettings | None = None,
    ) -> LLMResponse:
        """Execute chat request against local Ollama instance."""
        gen_settings = settings or GenerationSettings()
        ollama_messages = [self._neutral_to_ollama_message(m) for m in messages]

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": ollama_messages,
            "stream": False,
            "options": {
                "temperature": gen_settings.temperature,
                "num_predict": gen_settings.max_output_tokens,
            },
        }

        if tools:
            payload["tools"] = [t.to_openai_schema() for t in tools]

        url = f"{self.base_url}/api/chat"

        try:
            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                resp = await client.post(url, json=payload)
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            raise ProviderUnavailableError(
                f"Local Ollama is offline or unreachable at {self.base_url}. Start via 'ollama serve'.",
                provider="ollama",
            ) from exc
        except httpx.ReadTimeout as exc:
            raise TransientError(
                f"Local model '{self.model}' timed out after {self.timeout_seconds}s.",
                provider="ollama",
            ) from exc
        except Exception as exc:
            raise TransientError(f"Unexpected error communicating with local Ollama: {exc}", provider="ollama") from exc

        if resp.status_code == 404:
            raise ModelNotFoundError(
                f"Model '{self.model}' is not installed in Ollama. Pull it via 'ollama pull {self.model}'.",
                provider="ollama",
                status_code=404,
            )
        elif resp.status_code != 200:
            raise NonRetryableError(
                f"Ollama returned HTTP {resp.status_code}: {resp.text}",
                provider="ollama",
                status_code=resp.status_code,
            )

        data = resp.json()
        msg_data = data.get("message", {})

        tool_calls: list[ToolCall] = []
        raw_tcs = msg_data.get("tool_calls", [])
        if raw_tcs:
            for i, tc in enumerate(raw_tcs):
                fn = tc.get("function", {})
                fn_name = fn.get("name", "")
                fn_args = fn.get("arguments", {})
                call_id = f"ollama_call_{i+1}"
                tool_calls.append(ToolCall.from_raw(call_id, fn_name, fn_args))

        neutral_msg = LLMMessage(
            role=Role.ASSISTANT,
            content=msg_data.get("content"),
            tool_calls=tool_calls if tool_calls else None,
        )

        return LLMResponse(
            message=neutral_msg,
            finish_reason=data.get("done_reason", "stop"),
            provider="ollama",
            model=data.get("model", self.model),
            raw=data,
        )

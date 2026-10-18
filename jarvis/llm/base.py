"""Provider-independent LLMProvider protocol and capability specifications."""

from __future__ import annotations

from typing import Protocol, runtime_checkable
from pydantic import BaseModel

from jarvis.core.health import HealthResult
from jarvis.core.schemas import ToolDefinition
from jarvis.llm.messages import GenerationSettings, LLMMessage, LLMResponse


class ProviderCapabilities(BaseModel):
    """Declared capabilities of a specific LLM provider or model."""

    supports_tools: bool = True
    supports_streaming: bool = False
    supports_system_message: bool = True
    max_context_window: int = 8192


@runtime_checkable
class LLMProvider(Protocol):
    """Internal interface implemented by all provider adapters."""

    async def generate(
        self,
        messages: list[LLMMessage],
        tools: list[ToolDefinition] | None = None,
        settings: GenerationSettings | None = None,
    ) -> LLMResponse:
        """Generate a completion from neutral conversation state."""
        ...

    async def health_check(self) -> HealthResult:
        """Perform provider connectivity and credential verification."""
        ...

    def get_capabilities(self) -> ProviderCapabilities:
        """Return provider and model capability flags."""
        ...

    def get_name(self) -> str:
        """Return canonical provider name."""
        ...

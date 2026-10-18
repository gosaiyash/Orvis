"""Provider factory to instantiate LLM adapters from YAML configuration."""

from __future__ import annotations

from jarvis.core.config import JarvisConfig, ProviderConfig
from jarvis.llm.api.local_provider import LocalProvider
from jarvis.llm.api.openai_compatible import OpenAICompatibleProvider
from jarvis.llm.api.openai_provider import OpenAIProvider
from jarvis.llm.api.openrouter_provider import OpenRouterProvider
from jarvis.llm.base import LLMProvider


class ProviderFactory:
    """Factory creating LLMProvider instances from validated configuration."""

    @classmethod
    def create_provider(cls, name: str, cfg: ProviderConfig, timeout_seconds: float = 30.0) -> LLMProvider:
        """Instantiate the appropriate provider adapter."""
        clean_name = name.lower().strip()

        if clean_name == "openai":
            return OpenAIProvider(
                model=cfg.model,
                timeout_seconds=timeout_seconds,
            )
        elif clean_name == "openrouter":
            base_url = cfg.base_url or "https://openrouter.ai/api/v1"
            return OpenRouterProvider(
                model=cfg.model,
                base_url=base_url,
                timeout_seconds=timeout_seconds,
            )
        elif clean_name == "ollama":
            base_url = cfg.base_url or "http://127.0.0.1:11434"
            return LocalProvider(
                model=cfg.model,
                base_url=base_url,
                timeout_seconds=timeout_seconds,
            )
        else:
            # Fallback to OpenAI-compatible provider
            base_url = cfg.base_url or "http://127.0.0.1:8000/v1"
            return OpenAICompatibleProvider(
                name=clean_name,
                model=cfg.model,
                base_url=base_url,
                api_key_env=cfg.api_key_env,
                timeout_seconds=timeout_seconds,
            )

    @classmethod
    def create_all_providers(cls, config: JarvisConfig) -> dict[str, LLMProvider]:
        """Create all enabled provider adapters defined in config."""
        timeout = float(config.llm.request_timeout_seconds)
        providers: dict[str, LLMProvider] = {}

        for name, p_cfg in config.llm.providers.items():
            if p_cfg.enabled:
                providers[name] = cls.create_provider(name, p_cfg, timeout_seconds=timeout)

        return providers

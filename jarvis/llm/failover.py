"""FailoverLLM orchestrator managing multi-provider execution, retries, and circuit breaking.

Enforces provider ordering (primary -> cloud fallbacks -> local offline fallback).
Handles error classification, circuit trip transitions, and degraded offline operation.
"""

from __future__ import annotations

import asyncio
import random
import time
from typing import Any

from jarvis.core.config import JarvisConfig
from jarvis.core.logger import get_logger
from jarvis.core.schemas import ToolDefinition
from jarvis.llm.base import LLMProvider
from jarvis.llm.circuit import CircuitBreaker
from jarvis.llm.errors import (
    AuthenticationError,
    ContextLimitError,
    NonRetryableError,
    ProviderError,
    ProviderUnavailableError,
    TransientError,
)
from jarvis.llm.factory import ProviderFactory
from jarvis.llm.messages import GenerationSettings, LLMMessage, LLMResponse

logger = get_logger("jarvis.llm.failover")


class FailoverLLM:
    """Orchestrates multi-provider execution with circuit breaking and fallback."""

    def __init__(
        self,
        config: JarvisConfig,
        providers: dict[str, LLMProvider] | None = None,
    ) -> None:
        self.config = config
        self.providers = providers or ProviderFactory.create_all_providers(config)

        # Build execution order: Primary -> Cloud Fallbacks -> Local Fallback
        order: list[str] = [config.llm.primary_provider]
        for fb in config.llm.cloud_fallback_order:
            if fb not in order:
                order.append(fb)

        if config.llm.local_fallback and config.llm.local_fallback not in order:
            order.append(config.llm.local_fallback)

        self.execution_order = order

        # Initialize circuit breaker for each provider
        cb_cfg = config.llm.circuit_breaker
        self.circuit_breakers: dict[str, CircuitBreaker] = {
            name: CircuitBreaker(
                provider_name=name,
                failure_threshold=cb_cfg.failure_threshold,
                cooldown_seconds=float(cb_cfg.cooldown_seconds),
            )
            for name in self.execution_order
        }

    async def generate(
        self,
        messages: list[LLMMessage],
        tools: list[ToolDefinition] | None = None,
        settings: GenerationSettings | None = None,
    ) -> LLMResponse:
        """Execute completion request with automatic retry, circuit breaker checks, and failover."""
        last_error: Exception | None = None
        gen_settings = settings or GenerationSettings(
            temperature=self.config.llm.generation.temperature,
            max_output_tokens=self.config.llm.generation.max_output_tokens,
        )

        for provider_name in self.execution_order:
            provider = self.providers.get(provider_name)
            if not provider:
                continue

            breaker = self.circuit_breakers.get(provider_name)
            if breaker and not (await breaker.can_execute()):
                logger.warning(
                    f"[FAILOVER] Skipping provider '{provider_name}': circuit is currently {breaker.state.value}."
                )
                continue

            is_local = (provider_name == self.config.llm.local_fallback)
            if is_local and provider_name != self.config.llm.primary_provider:
                logger.info(
                    "[FAILOVER] All cloud providers unavailable. Operating in local degraded mode."
                )

            # Try generating with up to 1 retry for transient errors
            max_retries = self.config.llm.max_retries_per_provider
            attempts = 0

            while attempts <= max_retries:
                attempts += 1
                start_time = time.perf_counter()
                try:
                    logger.debug(f"[LLM] Dispatching request to provider '{provider_name}' (attempt {attempts}).")
                    response = await provider.generate(messages, tools, gen_settings)
                    latency = (time.perf_counter() - start_time) * 1000.0

                    if breaker:
                        await breaker.record_success()

                    logger.info(
                        f"[LLM] Provider '{provider_name}' completed successfully in {latency:.1f}ms."
                    )
                    return response

                except TransientError as exc:
                    latency = (time.perf_counter() - start_time) * 1000.0
                    last_error = exc
                    if attempts <= max_retries:
                        # Bounded exponential backoff with jitter
                        delay = (2 ** attempts) * 0.2 + random.uniform(0.05, 0.15)
                        logger.warning(
                            f"[LLM] Provider '{provider_name}' transient error ({exc.message}). Retrying in {delay:.2f}s..."
                        )
                        await asyncio.sleep(delay)
                    else:
                        if breaker:
                            await breaker.record_failure(qualifies_for_trip=True)
                        logger.warning(
                            f"[FAILOVER] Provider '{provider_name}' exhausted {max_retries} retries ({latency:.1f}ms). Failing over to next provider."
                        )
                        break

                except AuthenticationError as exc:
                    # Do not retry same provider on auth error
                    last_error = exc
                    if breaker:
                        await breaker.record_failure(qualifies_for_trip=False)
                    logger.error(
                        f"[FAILOVER] Authentication failure for provider '{provider_name}'. Check credentials. Failing over..."
                    )
                    break

                except NonRetryableError as exc:
                    # Non-retryable request error (HTTP 400) - do not silently retry across providers
                    if breaker:
                        await breaker.record_failure(qualifies_for_trip=False)
                    logger.error(f"[LLM] Non-retryable request error on '{provider_name}': {exc.message}")
                    raise

                except ContextLimitError as exc:
                    last_error = exc
                    logger.error(f"[LLM] Context limit exceeded on '{provider_name}': {exc.message}")
                    break

                except Exception as exc:
                    last_error = exc
                    if breaker:
                        await breaker.record_failure(qualifies_for_trip=True)
                    logger.error(f"[FAILOVER] Unexpected error on '{provider_name}': {exc}")
                    break

        raise ProviderUnavailableError(
            f"All configured LLM providers failed. Last error: {last_error}",
            provider="failover",
        )

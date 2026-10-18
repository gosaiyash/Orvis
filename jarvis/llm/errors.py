"""Normalized typed exception hierarchy for LLM providers."""

from __future__ import annotations


class ProviderError(Exception):
    """Base class for all provider-related errors."""

    def __init__(self, message: str, provider: str = "", status_code: int | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.provider = provider
        self.status_code = status_code


class TransientError(ProviderError):
    """Temporary failure (e.g. timeout, rate limit 429, server 5xx, network error).

    Qualifies for bounded retry and failover to next provider.
    """


class AuthenticationError(ProviderError):
    """Authentication or authorization failure (HTTP 401/403).

    Should not be retried with the same credentials.
    """


class NonRetryableError(ProviderError):
    """Client-side or request-level failure (HTTP 400, invalid parameters).

    Must not be retried across other providers automatically.
    """


class ContextLimitError(ProviderError):
    """Request exceeds the model's supported context window."""


class ProviderUnavailableError(ProviderError):
    """Provider is offline, disabled, or circuit breaker is currently open."""


class ModelNotFoundError(ProviderError):
    """Configured model is not installed or not available on the provider."""

"""Live environment integration tests for Jarvis providers.

These tests probe the actual live runtime environment.
Marked with @pytest.mark.live so they can be run specifically to verify
live external infrastructure or credentials.
"""

from __future__ import annotations

import os
import pytest

from jarvis.core.config import load_config
from jarvis.core.credentials import get_credential
from jarvis.core.health import (
    HealthResult,
    HealthStatus,
    check_ollama_health,
    check_openai_health,
    check_openrouter_health,
)


@pytest.mark.live
def test_live_ollama_status() -> None:
    """Probe the actual local Ollama endpoint if running, or verify clear failure result."""
    res = check_ollama_health()
    assert isinstance(res, HealthResult)
    assert res.service == "ollama"
    # Status must be one of the normalized categories
    assert res.status in (HealthStatus.HEALTHY, HealthStatus.DEGRADED, HealthStatus.UNHEALTHY)
    # Never leaks sensitive data
    assert "sk-" not in res.message


@pytest.mark.live
def test_live_openai_credential_or_safe_missing_message() -> None:
    """Probe live OpenAI status or verify safe missing-credential response."""
    key = get_credential("openai", "OPENAI_API_KEY")
    res = check_openai_health(api_key=key)
    assert isinstance(res, HealthResult)
    assert res.service == "openai"
    if not key:
        assert res.status == HealthStatus.NOT_CONFIGURED
        assert "OPENAI_API_KEY" in res.message
    else:
        assert res.status in (HealthStatus.HEALTHY, HealthStatus.UNHEALTHY, HealthStatus.DEGRADED)


@pytest.mark.live
def test_live_openrouter_credential_or_safe_missing_message() -> None:
    """Probe live OpenRouter status or verify safe missing-credential response."""
    key = get_credential("openrouter", "OPENROUTER_API_KEY")
    res = check_openrouter_health(api_key=key)
    assert isinstance(res, HealthResult)
    assert res.service == "openrouter"
    if not key:
        assert res.status == HealthStatus.NOT_CONFIGURED
        assert "OPENROUTER_API_KEY" in res.message
    else:
        assert res.status in (HealthStatus.HEALTHY, HealthStatus.UNHEALTHY, HealthStatus.DEGRADED)

"""Unit tests for provider health checks and smoke tests."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import httpx
import pytest

from jarvis.core.config import JarvisConfig, load_config
from jarvis.core.health import (
    HealthStatus,
    check_config_health,
    check_ollama_health,
    check_openai_health,
    check_openrouter_health,
    run_all_health_checks,
)


def test_config_health_status() -> None:
    """Valid configuration returns HEALTHY status."""
    cfg = load_config("jarvis/config/settings.yaml")
    res = check_config_health(cfg)
    assert res.status == HealthStatus.HEALTHY
    assert res.is_operational() is True
    assert "configuration" in res.service.lower()


def test_ollama_health_healthy() -> None:
    """Ollama online with configured model returns HEALTHY."""
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "models": [{"name": "qwen2.5:3b"}, {"name": "llama3.2:1b"}]
    }

    with patch("httpx.Client.get", return_value=mock_resp):
        res = check_ollama_health(target_model="qwen2.5:3b")
        assert res.status == HealthStatus.HEALTHY
        assert res.is_operational() is True
        assert "available" in res.message


def test_ollama_health_model_missing() -> None:
    """Ollama online but configured model is not installed returns DEGRADED."""
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "models": [{"name": "mistral:7b"}]
    }

    with patch("httpx.Client.get", return_value=mock_resp):
        res = check_ollama_health(target_model="qwen2.5:3b")
        assert res.status == HealthStatus.DEGRADED
        assert "ollama pull qwen2.5:3b" in res.message


def test_ollama_health_unreachable() -> None:
    """Ollama connection refused returns UNHEALTHY with actionable message."""
    with patch("httpx.Client.get", side_effect=httpx.ConnectError("Connection refused")):
        res = check_ollama_health()
        assert res.status == HealthStatus.UNHEALTHY
        assert res.is_operational() is False
        assert "ollama serve" in res.message


def test_openai_health_not_configured() -> None:
    """OpenAI with missing key returns NOT_CONFIGURED with setup command."""
    with patch("jarvis.core.health.get_credential", return_value=None):
        res = check_openai_health(api_key=None)
        assert res.status == HealthStatus.NOT_CONFIGURED
        assert "python main.py set-key openai" in res.message


def test_openai_health_verified_healthy() -> None:
    """OpenAI with valid key returning 200 returns HEALTHY."""
    mock_resp = MagicMock()
    mock_resp.status_code = 200

    with patch("httpx.Client.get", return_value=mock_resp):
        res = check_openai_health(api_key="sk-test-valid-key-1234567890")
        assert res.status == HealthStatus.HEALTHY
        assert res.is_operational() is True


def test_openai_health_auth_failure() -> None:
    """OpenAI returning 401 returns UNHEALTHY without exposing the key."""
    mock_resp = MagicMock()
    mock_resp.status_code = 401

    with patch("httpx.Client.get", return_value=mock_resp):
        res = check_openai_health(api_key="sk-test-invalid-key-1234567890")
        assert res.status == HealthStatus.UNHEALTHY
        assert "authentication failed" in res.message.lower()
        # Verify secret was not included in plain text
        assert "sk-test-invalid-key" not in res.message


def test_openai_health_rate_limited() -> None:
    """OpenAI returning 429 returns DEGRADED."""
    mock_resp = MagicMock()
    mock_resp.status_code = 429

    with patch("httpx.Client.get", return_value=mock_resp):
        res = check_openai_health(api_key="sk-test-valid-key-1234567890")
        assert res.status == HealthStatus.DEGRADED
        assert "rate limit" in res.message.lower()


def test_openrouter_health_not_configured() -> None:
    """OpenRouter with missing key returns NOT_CONFIGURED."""
    with patch("jarvis.core.health.get_credential", return_value=None):
        res = check_openrouter_health(api_key=None)
        assert res.status == HealthStatus.NOT_CONFIGURED
        assert "python main.py set-key openrouter" in res.message


def test_openrouter_health_verified_healthy() -> None:
    """OpenRouter with valid key returning 200 returns HEALTHY."""
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "data": {"label": "dev-key", "usage": 0.5, "limit": None}
    }

    with patch("httpx.Client.get", return_value=mock_resp):
        res = check_openrouter_health(api_key="sk-or-v1-validkey1234567890")
        assert res.status == HealthStatus.HEALTHY
        assert "verified" in res.message.lower()


def test_run_all_health_checks_aggregates() -> None:
    """run_all_health_checks checks all configured providers in settings."""
    cfg = load_config("jarvis/config/settings.yaml")
    with patch("httpx.Client.get", side_effect=httpx.ConnectError("offline")):
        with patch("jarvis.core.health.get_credential", return_value=None):
            results = run_all_health_checks(cfg)
            assert "configuration" in results
            assert "ollama" in results
            assert "openai" in results
            assert "openrouter" in results
            assert results["configuration"].status == HealthStatus.HEALTHY
            assert results["ollama"].status == HealthStatus.UNHEALTHY
            assert results["openai"].status == HealthStatus.NOT_CONFIGURED
            assert results["openrouter"].status == HealthStatus.NOT_CONFIGURED

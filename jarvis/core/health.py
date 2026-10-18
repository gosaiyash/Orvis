"""Provider-independent health check scaffolding and smoke testing.

Performs connectivity, authentication, and model availability checks for
local Ollama, OpenAI, and OpenRouter endpoints.
"""

from __future__ import annotations

import time
from enum import Enum
from typing import Any

import httpx
from pydantic import BaseModel

from jarvis.core.config import JarvisConfig
from jarvis.core.credentials import get_credential, mask_credential
from jarvis.core.logger import get_logger

logger = get_logger("jarvis.health")


class HealthStatus(str, Enum):
    """Health check status categories."""

    HEALTHY = "HEALTHY"
    DEGRADED = "DEGRADED"
    UNHEALTHY = "UNHEALTHY"
    NOT_CONFIGURED = "NOT_CONFIGURED"


class HealthResult(BaseModel):
    """Normalized health check result."""

    service: str
    status: HealthStatus
    latency_ms: float = 0.0
    message: str
    details: dict[str, Any] = {}

    def is_operational(self) -> bool:
        """True if the service is either fully healthy or degraded but usable."""
        return self.status in (HealthStatus.HEALTHY, HealthStatus.DEGRADED)


def check_config_health(config: JarvisConfig) -> HealthResult:
    """Validate loaded configuration health."""
    return HealthResult(
        service="configuration",
        status=HealthStatus.HEALTHY,
        latency_ms=0.0,
        message=f"Configuration v{config.version} loaded and validated successfully.",
        details={
            "primary_provider": config.llm.primary_provider,
            "cloud_fallback": config.llm.cloud_fallback_order,
            "local_fallback": config.llm.local_fallback,
            "configured_providers": list(config.llm.providers.keys()),
        },
    )


def check_ollama_health(
    base_url: str = "http://127.0.0.1:11434",
    target_model: str = "qwen2.5:3b",
    timeout_seconds: float = 2.0,
) -> HealthResult:
    """Check connectivity to the local Ollama instance and verify model availability.

    Args:
        base_url: Base URL where Ollama daemon listens.
        target_model: Model name configured for local inference.
        timeout_seconds: Connection timeout in seconds.
    """
    clean_url = base_url.rstrip("/")
    tags_endpoint = f"{clean_url}/api/tags"

    start_time = time.perf_counter()
    try:
        with httpx.Client(timeout=timeout_seconds) as client:
            resp = client.get(tags_endpoint)
        latency = (time.perf_counter() - start_time) * 1000.0

        if resp.status_code != 200:
            return HealthResult(
                service="ollama",
                status=HealthStatus.UNHEALTHY,
                latency_ms=round(latency, 2),
                message=f"Ollama returned HTTP status {resp.status_code}.",
                details={"endpoint": tags_endpoint},
            )

        data = resp.json()
        models = data.get("models", [])
        available_model_names = [m.get("name", "") for m in models]

        # Check if the target model matches exact name or with ':latest' tag
        target_clean = target_model.lower().split(":")[0]
        model_found = any(
            target_model.lower() == name.lower()
            or name.lower().startswith(f"{target_clean}:")
            or name.lower() == target_clean
            for name in available_model_names
        )

        if model_found:
            return HealthResult(
                service="ollama",
                status=HealthStatus.HEALTHY,
                latency_ms=round(latency, 2),
                message=f"Ollama is online at {clean_url}; model '{target_model}' is available.",
                details={
                    "endpoint": clean_url,
                    "target_model": target_model,
                    "installed_models": available_model_names,
                },
            )
        else:
            return HealthResult(
                service="ollama",
                status=HealthStatus.DEGRADED,
                latency_ms=round(latency, 2),
                message=(
                    f"Ollama is running at {clean_url}, but target model '{target_model}' "
                    f"is not installed. Run: 'ollama pull {target_model}'"
                ),
                details={
                    "endpoint": clean_url,
                    "target_model": target_model,
                    "installed_models": available_model_names,
                },
            )

    except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
        latency = (time.perf_counter() - start_time) * 1000.0
        return HealthResult(
            service="ollama",
            status=HealthStatus.UNHEALTHY,
            latency_ms=round(latency, 2),
            message=(
                f"Cannot connect to Ollama at {clean_url}. "
                "Ensure Ollama is installed and running ('ollama serve')."
            ),
            details={"error": type(exc).__name__, "endpoint": clean_url},
        )
    except Exception as exc:
        latency = (time.perf_counter() - start_time) * 1000.0
        return HealthResult(
            service="ollama",
            status=HealthStatus.UNHEALTHY,
            latency_ms=round(latency, 2),
            message=f"Ollama health check encountered an unexpected error: {type(exc).__name__}",
            details={"error": str(exc)},
        )


def check_openai_health(
    api_key: str | None = None,
    model: str = "gpt-4o-mini",
    timeout_seconds: float = 5.0,
) -> HealthResult:
    """Check OpenAI API credential validity and connectivity.

    Args:
        api_key: OpenAI API key. If None, checks OS keyring/environment.
        model: Configured model identifier.
        timeout_seconds: Request timeout in seconds.
    """
    key = api_key or get_credential("openai", "OPENAI_API_KEY")
    if not key:
        return HealthResult(
            service="openai",
            status=HealthStatus.NOT_CONFIGURED,
            latency_ms=0.0,
            message=(
                "OpenAI credential missing. "
                "Set OPENAI_API_KEY environment variable or run 'python main.py set-key openai'."
            ),
            details={"configured_model": model},
        )

    # Perform minimal authentication probe
    start_time = time.perf_counter()
    headers = {
        "Authorization": f"Bearer {key}",
        "User-Agent": "Jarvis-Desktop-Assistant/0.1.0",
    }
    url = "https://api.openai.com/v1/models"

    try:
        with httpx.Client(timeout=timeout_seconds) as client:
            resp = client.get(url, headers=headers)
        latency = (time.perf_counter() - start_time) * 1000.0

        if resp.status_code == 200:
            return HealthResult(
                service="openai",
                status=HealthStatus.HEALTHY,
                latency_ms=round(latency, 2),
                message="OpenAI API connectivity and credential successfully verified.",
                details={"model": model, "key_fingerprint": mask_credential(key)},
            )
        elif resp.status_code in (401, 403):
            return HealthResult(
                service="openai",
                status=HealthStatus.UNHEALTHY,
                latency_ms=round(latency, 2),
                message=(
                    f"OpenAI authentication failed (HTTP {resp.status_code}). "
                    "The configured API key is invalid or lacks necessary permissions."
                ),
                details={"status_code": resp.status_code, "key_fingerprint": mask_credential(key)},
            )
        elif resp.status_code == 429:
            return HealthResult(
                service="openai",
                status=HealthStatus.DEGRADED,
                latency_ms=round(latency, 2),
                message="OpenAI rate limit or quota exceeded (HTTP 429).",
                details={"status_code": 429},
            )
        else:
            return HealthResult(
                service="openai",
                status=HealthStatus.UNHEALTHY,
                latency_ms=round(latency, 2),
                message=f"OpenAI models probe returned unexpected HTTP status: {resp.status_code}",
                details={"status_code": resp.status_code},
            )

    except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
        latency = (time.perf_counter() - start_time) * 1000.0
        return HealthResult(
            service="openai",
            status=HealthStatus.UNHEALTHY,
            latency_ms=round(latency, 2),
            message="Network error connecting to OpenAI API.",
            details={"error": type(exc).__name__},
        )
    except Exception as exc:
        latency = (time.perf_counter() - start_time) * 1000.0
        return HealthResult(
            service="openai",
            status=HealthStatus.UNHEALTHY,
            latency_ms=round(latency, 2),
            message=f"OpenAI health check error: {type(exc).__name__}",
            details={"error": str(exc)},
        )


def check_openrouter_health(
    api_key: str | None = None,
    base_url: str = "https://openrouter.ai/api/v1",
    model: str = "meta-llama/llama-3.3-70b-instruct",
    timeout_seconds: float = 5.0,
) -> HealthResult:
    """Check OpenRouter API credential validity and connectivity.

    Args:
        api_key: OpenRouter API key. If None, checks OS keyring/environment.
        base_url: OpenRouter base URL.
        model: Configured model identifier.
        timeout_seconds: Request timeout in seconds.
    """
    key = api_key or get_credential("openrouter", "OPENROUTER_API_KEY")
    if not key:
        return HealthResult(
            service="openrouter",
            status=HealthStatus.NOT_CONFIGURED,
            latency_ms=0.0,
            message=(
                "OpenRouter credential missing. "
                "Set OPENROUTER_API_KEY environment variable or run 'python main.py set-key openrouter'."
            ),
            details={"configured_model": model},
        )

    clean_base = base_url.rstrip("/")
    # OpenRouter exposes /auth/key for inspecting token validity and rate limits
    url = f"{clean_base}/auth/key"
    headers = {
        "Authorization": f"Bearer {key}",
        "HTTP-Referer": "https://github.com/jarvis-assistant",
        "X-Title": "Jarvis Desktop Assistant",
    }

    start_time = time.perf_counter()
    try:
        with httpx.Client(timeout=timeout_seconds) as client:
            resp = client.get(url, headers=headers)
        latency = (time.perf_counter() - start_time) * 1000.0

        if resp.status_code == 200:
            key_data = resp.json().get("data", {})
            label = key_data.get("label", "unnamed")
            usage = key_data.get("usage", 0)
            limit = key_data.get("limit")
            return HealthResult(
                service="openrouter",
                status=HealthStatus.HEALTHY,
                latency_ms=round(latency, 2),
                message="OpenRouter API connection and key verified successfully.",
                details={
                    "model": model,
                    "label": label,
                    "usage": usage,
                    "limit": limit,
                    "key_fingerprint": mask_credential(key),
                },
            )
        elif resp.status_code in (401, 403):
            return HealthResult(
                service="openrouter",
                status=HealthStatus.UNHEALTHY,
                latency_ms=round(latency, 2),
                message=(
                    f"OpenRouter authentication failed (HTTP {resp.status_code}). "
                    "The configured API key is invalid."
                ),
                details={"status_code": resp.status_code, "key_fingerprint": mask_credential(key)},
            )
        else:
            return HealthResult(
                service="openrouter",
                status=HealthStatus.UNHEALTHY,
                latency_ms=round(latency, 2),
                message=f"OpenRouter auth probe returned unexpected HTTP status {resp.status_code}.",
                details={"status_code": resp.status_code},
            )

    except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
        latency = (time.perf_counter() - start_time) * 1000.0
        return HealthResult(
            service="openrouter",
            status=HealthStatus.UNHEALTHY,
            latency_ms=round(latency, 2),
            message="Network error connecting to OpenRouter API.",
            details={"error": type(exc).__name__},
        )
    except Exception as exc:
        latency = (time.perf_counter() - start_time) * 1000.0
        return HealthResult(
            service="openrouter",
            status=HealthStatus.UNHEALTHY,
            latency_ms=round(latency, 2),
            message=f"OpenRouter health check error: {type(exc).__name__}",
            details={"error": str(exc)},
        )


def run_all_health_checks(config: JarvisConfig) -> dict[str, HealthResult]:
    """Execute health checks for all enabled providers defined in the configuration."""
    results: dict[str, HealthResult] = {}

    # Configuration check
    results["configuration"] = check_config_health(config)

    # Provider checks
    for name, provider_cfg in config.llm.providers.items():
        if not provider_cfg.enabled:
            results[name] = HealthResult(
                service=name,
                status=HealthStatus.NOT_CONFIGURED,
                message=f"Provider '{name}' is explicitly disabled in settings.",
            )
            continue

        if name == "ollama":
            base_url = provider_cfg.base_url or "http://127.0.0.1:11434"
            results[name] = check_ollama_health(
                base_url=base_url,
                target_model=provider_cfg.model,
                timeout_seconds=2.0,
            )
        elif name == "openai":
            results[name] = check_openai_health(
                model=provider_cfg.model,
                timeout_seconds=float(min(5, config.llm.request_timeout_seconds)),
            )
        elif name == "openrouter":
            base_url = provider_cfg.base_url or "https://openrouter.ai/api/v1"
            results[name] = check_openrouter_health(
                base_url=base_url,
                model=provider_cfg.model,
                timeout_seconds=float(min(5, config.llm.request_timeout_seconds)),
            )
        else:
            results[name] = HealthResult(
                service=name,
                status=HealthStatus.NOT_CONFIGURED,
                message=f"Provider '{name}' health check adapter is scheduled for a future phase.",
            )

    return results

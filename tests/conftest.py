"""Test configuration and reusable fixtures for Jarvis tests."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Generator

import pytest

from jarvis.core.config import JarvisConfig, load_config


@pytest.fixture
def sample_valid_config_yaml(tmp_path: Path) -> Path:
    """Create a temporary valid settings.yaml file."""
    yaml_content = """
version: "1.0"

llm:
  primary_provider: "openai"
  cloud_fallback_order:
    - "openrouter"
  local_fallback: "ollama"
  request_timeout_seconds: 15
  max_retries_per_provider: 1
  generation:
    temperature: 0.2
    max_output_tokens: 512
  circuit_breaker:
    failure_threshold: 3
    cooldown_seconds: 30
  providers:
    openai:
      enabled: true
      model: "gpt-4o-mini"
      api_key_env: "OPENAI_API_KEY"
    openrouter:
      enabled: true
      base_url: "https://openrouter.ai/api/v1"
      model: "meta-llama/llama-3.3-70b-instruct"
      api_key_env: "OPENROUTER_API_KEY"
    ollama:
      enabled: true
      base_url: "http://127.0.0.1:11434"
      model: "qwen2.5:3b"

logging:
  level: "DEBUG"
  log_dir: "logs"
  diagnostic_file: "test_jarvis.log"
  audit_file: "test_audit.log"
  redact_secrets: true

security:
  allowed_fs_roots:
    - "./workspace"
  app_allowlist:
    - "chrome"
    - "notepad"
  require_confirmation_for_sensitive: true
"""
    cfg_file = tmp_path / "settings.yaml"
    cfg_file.write_text(yaml_content, encoding="utf-8")
    return cfg_file


@pytest.fixture
def clean_env() -> Generator[dict[str, str], None, None]:
    """Temporarily clear provider credential environment variables during tests."""
    saved = {}
    keys_to_clean = ["OPENAI_API_KEY", "OPENROUTER_API_KEY", "JARVIS_CONFIG_PATH"]
    for k in keys_to_clean:
        if k in os.environ:
            saved[k] = os.environ.pop(k)

    yield os.environ

    for k, v in saved.items():
        os.environ[k] = v

"""Unit tests for configuration loading and validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from jarvis.core.config import (
    ConfigurationError,
    JarvisConfig,
    load_config,
)


def test_load_default_config() -> None:
    """Default settings.yaml loads cleanly and passes all validation."""
    cfg = load_config("jarvis/config/settings.yaml")
    assert isinstance(cfg, JarvisConfig)
    assert cfg.version == "1.0"
    assert cfg.llm.primary_provider == "openai"
    assert "openrouter" in cfg.llm.cloud_fallback_order
    assert cfg.llm.local_fallback == "ollama"
    assert cfg.llm.generation.temperature == 0.1
    assert "openai" in cfg.llm.providers
    assert "ollama" in cfg.llm.providers


def test_load_valid_custom_config(sample_valid_config_yaml: Path) -> None:
    """Custom YAML config with valid values loads correctly."""
    cfg = load_config(sample_valid_config_yaml)
    assert cfg.llm.request_timeout_seconds == 15
    assert cfg.llm.generation.temperature == 0.2
    assert cfg.llm.generation.max_output_tokens == 512
    assert cfg.logging.level == "DEBUG"


def test_missing_config_file_raises_error(tmp_path: Path) -> None:
    """Non-existent config file path raises ConfigurationError."""
    missing_path = tmp_path / "does_not_exist.yaml"
    with pytest.raises(ConfigurationError, match="Configuration file not found"):
        load_config(missing_path)


def test_malformed_yaml_raises_error(tmp_path: Path) -> None:
    """Syntax errors in YAML raise ConfigurationError."""
    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("llm: [unclosed list", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="Malformed YAML"):
        load_config(bad_yaml)


def test_non_dict_root_raises_error(tmp_path: Path) -> None:
    """A YAML file containing a list or scalar at root raises ConfigurationError."""
    bad_yaml = tmp_path / "scalar.yaml"
    bad_yaml.write_text("- item1\n- item2", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="Expected a YAML mapping/dictionary"):
        load_config(bad_yaml)


def test_missing_primary_provider_in_providers_map(tmp_path: Path) -> None:
    """Primary provider not configured under providers map raises error."""
    bad_yaml = tmp_path / "invalid_ref.yaml"
    bad_yaml.write_text(
        """
version: "1.0"
llm:
  primary_provider: "anthropic"
  providers:
    openai:
      model: "gpt-4o-mini"
""",
        encoding="utf-8",
    )
    with pytest.raises(ConfigurationError, match="primary_provider 'anthropic' is not defined"):
        load_config(bad_yaml)


def test_invalid_temperature_raises_error(tmp_path: Path) -> None:
    """Temperature outside 0.0 - 2.0 range raises ConfigurationError."""
    bad_yaml = tmp_path / "invalid_temp.yaml"
    bad_yaml.write_text(
        """
version: "1.0"
llm:
  primary_provider: "openai"
  generation:
    temperature: 3.5
  providers:
    openai:
      model: "gpt-4o-mini"
""",
        encoding="utf-8",
    )
    with pytest.raises(ConfigurationError, match="validation failed"):
        load_config(bad_yaml)


def test_reject_hardcoded_secrets_in_yaml(tmp_path: Path) -> None:
    """Placing literal API keys or tokens in YAML is blocked for security."""
    leak_yaml = tmp_path / "leak.yaml"
    leak_yaml.write_text(
        """
version: "1.0"
llm:
  primary_provider: "openai"
  providers:
    openai:
      model: "gpt-4o-mini"
      api_key: "sk-proj-1234567890abcdef1234567890abcdef"
""",
        encoding="utf-8",
    )
    with pytest.raises(ConfigurationError, match="Found literal secret in configuration"):
        load_config(leak_yaml)

"""Unit tests for credential resolution and OS keyring management."""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import patch

import pytest

from jarvis.core.credentials import (
    KEYRING_SERVICE,
    MissingCredentialError,
    get_credential,
    load_env_file_if_present,
    mask_credential,
    require_credential,
    set_keyring_credential,
)


def test_mask_credential_varieties() -> None:
    """Mask credential produces safe, non-revealing outputs."""
    assert mask_credential(None) == "[NOT CONFIGURED]"
    assert mask_credential("") == "[NOT CONFIGURED]"
    assert mask_credential("short") == "****"
    assert mask_credential("12345678") == "****"

    long_key = "sk-proj-abcdef1234567890xyz"
    masked = mask_credential(long_key)
    assert masked.startswith("sk-p...")
    assert masked.endswith("0xyz")
    assert "abcdef" not in masked


def test_get_credential_keyring_priority(clean_env: dict[str, str]) -> None:
    """OS Keyring has priority over environment variables."""
    with patch("jarvis.core.credentials.keyring.get_password") as mock_get_pwd:
        mock_get_pwd.return_value = "keyring-secret-value-123"
        clean_env["OPENAI_API_KEY"] = "env-secret-value-456"

        result = get_credential("openai", "OPENAI_API_KEY")
        assert result == "keyring-secret-value-123"
        mock_get_pwd.assert_called_once_with(KEYRING_SERVICE, "openai")


def test_get_credential_env_fallback(clean_env: dict[str, str]) -> None:
    """Falls back to environment variable when keyring returns None."""
    with patch("jarvis.core.credentials.keyring.get_password") as mock_get_pwd:
        mock_get_pwd.return_value = None
        clean_env["OPENAI_API_KEY"] = "env-secret-value-789"

        result = get_credential("openai", "OPENAI_API_KEY")
        assert result == "env-secret-value-789"


def test_get_credential_missing_returns_none(clean_env: dict[str, str]) -> None:
    """Returns None when neither Keyring nor Environment variable is present."""
    with patch("jarvis.core.credentials.keyring.get_password") as mock_get_pwd:
        mock_get_pwd.return_value = None
        result = get_credential("openai", "OPENAI_API_KEY")
        assert result is None


def test_require_credential_raises_actionable_error(clean_env: dict[str, str]) -> None:
    """require_credential raises MissingCredentialError with setup instructions."""
    with patch("jarvis.core.credentials.keyring.get_password") as mock_get_pwd:
        mock_get_pwd.return_value = None
        with pytest.raises(MissingCredentialError, match="python main.py set-key openai"):
            require_credential("openai", "OPENAI_API_KEY")


def test_set_keyring_credential_calls_keyring() -> None:
    """set_keyring_credential delegates to keyring.set_password."""
    with patch("jarvis.core.credentials.keyring.set_password") as mock_set_pwd:
        set_keyring_credential("openai", "new-secret-val-999")
        mock_set_pwd.assert_called_once_with(KEYRING_SERVICE, "openai", "new-secret-val-999")


def test_load_env_file_if_present(tmp_path: Path, clean_env: dict[str, str]) -> None:
    """Loads environment variables from .env file without overwriting existing."""
    env_file = tmp_path / ".env"
    env_file.write_text("TEST_KEY_ONE=val1\nTEST_KEY_TWO=val2\n# Comment\n", encoding="utf-8")

    clean_env["TEST_KEY_ONE"] = "existing_val"

    loaded = load_env_file_if_present(env_file)
    assert loaded is True
    assert clean_env["TEST_KEY_ONE"] == "existing_val"  # Preserved existing
    assert clean_env["TEST_KEY_TWO"] == "val2"         # Loaded new

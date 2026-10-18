"""OS Keyring and Environment Variable Credential Management for Jarvis.

Enforces strict resolution order:
1. OS Keyring (service='jarvis', username=provider)
2. Provider-specific environment variable
3. Explicit error / None if not found

Never prints or logs secret values.
Automatically registers retrieved credentials with the logger's secret redactor.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

try:
    import keyring
    import keyring.errors
    _KEYRING_AVAILABLE = True
except ImportError:
    _KEYRING_AVAILABLE = False

from jarvis.core.logger import get_logger, register_secret_to_redact

logger = get_logger("jarvis.credentials")

KEYRING_SERVICE = "jarvis"


class MissingCredentialError(Exception):
    """Raised when an explicit credential requirement is not met."""


def mask_credential(secret: str | None) -> str:
    """Return a safe, non-revealing fingerprint of a credential."""
    if not secret:
        return "[NOT CONFIGURED]"
    clean = secret.strip()
    if len(clean) <= 8:
        return "****"
    return f"{clean[:4]}...{clean[-4:]}"


def set_keyring_credential(provider: str, secret: str) -> None:
    """Store a secret for the given provider in the OS Keyring."""
    if not _KEYRING_AVAILABLE:
        raise RuntimeError("The 'keyring' package is not installed or available.")

    provider_key = provider.strip().lower()
    clean_secret = secret.strip()
    if not clean_secret:
        raise ValueError("Secret cannot be empty.")

    try:
        keyring.set_password(KEYRING_SERVICE, provider_key, clean_secret)
        # Register with redactor immediately
        register_secret_to_redact(clean_secret)
        logger.info(f"Credential for provider '{provider_key}' securely saved to OS keyring.")
    except Exception as exc:
        raise RuntimeError(f"Failed to store credential in OS keyring: {exc}") from exc


def delete_keyring_credential(provider: str) -> bool:
    """Remove a secret from the OS Keyring."""
    if not _KEYRING_AVAILABLE:
        return False

    provider_key = provider.strip().lower()
    try:
        keyring.delete_password(KEYRING_SERVICE, provider_key)
        logger.info(f"Credential for provider '{provider_key}' deleted from OS keyring.")
        return True
    except Exception:
        return False


def get_credential(provider: str, env_var: str | None = None) -> str | None:
    """Resolve a provider credential following the non-negotiable resolution order.

    Resolution order:
    1. OS Keyring (service='jarvis', username=provider.lower())
    2. Provider-specific environment variable (env_var or '{PROVIDER}_API_KEY')
    3. None if not found.

    Args:
        provider: Provider identifier (e.g. 'openai', 'openrouter').
        env_var: Name of the environment variable to check as fallback.

    Returns:
        The secret string if found, or None.
    """
    provider_key = provider.strip().lower()

    # 1. Check OS Keyring
    if _KEYRING_AVAILABLE:
        try:
            stored_pwd = keyring.get_password(KEYRING_SERVICE, provider_key)
            if stored_pwd and stored_pwd.strip():
                secret = stored_pwd.strip()
                register_secret_to_redact(secret)
                return secret
        except Exception as exc:
            logger.debug(f"OS Keyring check for '{provider_key}' raised: {exc}")

    # 2. Check Environment Variable
    env_name = env_var or f"{provider.upper()}_API_KEY"
    env_val = os.environ.get(env_name)
    if env_val and env_val.strip():
        secret = env_val.strip()
        register_secret_to_redact(secret)
        return secret

    return None


def require_credential(provider: str, env_var: str | None = None) -> str:
    """Resolve credential or raise an actionable MissingCredentialError."""
    cred = get_credential(provider, env_var)
    if not cred:
        env_name = env_var or f"{provider.upper()}_API_KEY"
        raise MissingCredentialError(
            f"Missing credential for provider '{provider}'. "
            f"Please store it in the OS Keyring via 'python main.py set-key {provider}' "
            f"or set the '{env_name}' environment variable."
        )
    return cred


def load_env_file_if_present(env_path: str | Path = ".env") -> bool:
    """Optionally load simple KEY=VALUE pairs from a development .env file if present.

    Note: Does not overwrite existing environment variables.
    """
    path = Path(env_path)
    if not path.is_file():
        return False

    loaded_any = False
    try:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                if "=" in line:
                    key, val = line.split("=", 1)
                    key = key.strip()
                    val = val.strip().strip("'\"")
                    if key and key not in os.environ:
                        os.environ[key] = val
                        loaded_any = True
    except Exception as exc:
        logger.warning(f"Could not read .env file at '{path}': {exc}")
    return loaded_any

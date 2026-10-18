"""Structured logging and secret redaction for Jarvis.

Ensures no API keys, credentials, or sensitive headers appear in console output,
diagnostic log files, or audit trails.
"""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import Any

# Global registry of known secret values to redact
_REGISTERED_SECRETS: set[str] = set()

# Built-in regex patterns for detecting common secret structures
_SECRET_PATTERNS = [
    re.compile(r"sk-[A-Za-z0-9_-]{10,}"),
    re.compile(r"sk-or-v1-[A-Za-z0-9_-]{10,}"),
    re.compile(r"Bearer\s+[A-Za-z0-9._~+/-]+=*", re.IGNORECASE),
    re.compile(r"(?i)(authorization|api[-_]?key|password|secret|token)\s*[:=]\s*['\"]?([A-Za-z0-9._~+/-]{6,})['\"]?"),
]


def register_secret_to_redact(secret: str | None) -> None:
    """Register a known secret value so the logger will replace it with [REDACTED]."""
    if secret and len(secret.strip()) >= 4:
        _REGISTERED_SECRETS.add(secret.strip())


def redact_text(text: str) -> str:
    """Sanitize text by replacing all known secrets and secret patterns with [REDACTED]."""
    if not text:
        return text

    sanitized = text

    # Redact known registered secrets first
    for secret in _REGISTERED_SECRETS:
        if secret in sanitized:
            sanitized = sanitized.replace(secret, "[REDACTED]")

    # Redact pattern matches
    for pattern in _SECRET_PATTERNS:
        sanitized = pattern.sub("[REDACTED]", sanitized)

    return sanitized


class SecretRedactionFilter(logging.Filter):
    """Logging filter that sanitizes messages, arguments, and exceptions."""

    def filter(self, record: logging.LogRecord) -> bool:
        # Sanitize message
        if isinstance(record.msg, str):
            record.msg = redact_text(record.msg)
        elif record.msg:
            record.msg = redact_text(str(record.msg))

        # Sanitize arguments
        if record.args:
            if isinstance(record.args, dict):
                sanitized_args: dict[str, Any] = {}
                for k, v in record.args.items():
                    sanitized_args[k] = redact_text(str(v)) if isinstance(v, (str, bytes)) else v
                record.args = sanitized_args
            elif isinstance(record.args, (list, tuple)):
                sanitized_list = [
                    redact_text(str(arg)) if isinstance(arg, (str, bytes)) else arg
                    for arg in record.args
                ]
                record.args = tuple(sanitized_list)

        # Sanitize formatted message or exception if already evaluated
        if record.exc_text:
            record.exc_text = redact_text(record.exc_text)

        return True


class RedactingFormatter(logging.Formatter):
    """Logging formatter that ensures formatted strings are fully sanitized."""

    def format(self, record: logging.LogRecord) -> str:
        formatted = super().format(record)
        return redact_text(formatted)


def setup_logging(
    level: str = "INFO",
    log_dir: str | Path = "logs",
    diagnostic_file: str = "jarvis.log",
    audit_file: str = "audit.log",
    redact_secrets: bool = True,
) -> tuple[logging.Logger, logging.Logger]:
    """Configure structured diagnostic and audit loggers.

    Args:
        level: Logging level ('DEBUG', 'INFO', 'WARNING', 'ERROR').
        log_dir: Directory where log files are stored.
        diagnostic_file: Filename for general system diagnostics.
        audit_file: Filename for append-only audit records.
        redact_secrets: Whether to enforce secret redaction filter.

    Returns:
        A tuple of (diagnostic_logger, audit_logger).
    """
    log_path = Path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)

    numeric_level = getattr(logging, level.upper(), logging.INFO)

    # 1. Main diagnostic logger
    diag_logger = logging.getLogger("jarvis")
    diag_logger.setLevel(numeric_level)
    diag_logger.propagate = False

    # Clear existing handlers to avoid duplicates
    if diag_logger.hasHandlers():
        diag_logger.handlers.clear()

    redaction_filter = SecretRedactionFilter()

    # Console Handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(numeric_level)
    console_formatter = RedactingFormatter(
        "%(asctime)s [%(levelname)s] [%(name)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    console_handler.setFormatter(console_formatter)
    if redact_secrets:
        console_handler.addFilter(redaction_filter)
    diag_logger.addHandler(console_handler)

    # File Handler for diagnostic logs
    diag_file_path = log_path / diagnostic_file
    file_handler = logging.FileHandler(diag_file_path, encoding="utf-8")
    file_handler.setLevel(numeric_level)
    file_formatter = RedactingFormatter(
        "%(asctime)s [%(levelname)s] [%(name)s] %(filename)s:%(lineno)d - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    file_handler.setFormatter(file_formatter)
    if redact_secrets:
        file_handler.addFilter(redaction_filter)
    diag_logger.addHandler(file_handler)

    # 2. Audit logger (append-only)
    audit_logger = logging.getLogger("jarvis.audit")
    audit_logger.setLevel(logging.INFO)
    audit_logger.propagate = False

    if audit_logger.hasHandlers():
        audit_logger.handlers.clear()

    audit_file_path = log_path / audit_file
    audit_handler = logging.FileHandler(audit_file_path, encoding="utf-8")
    audit_handler.setLevel(logging.INFO)
    audit_formatter = RedactingFormatter(
        "%(asctime)s [AUDIT] %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S%z",
    )
    audit_handler.setFormatter(audit_formatter)
    if redact_secrets:
        audit_handler.addFilter(redaction_filter)
    audit_logger.addHandler(audit_handler)

    return diag_logger, audit_logger


def get_logger(name: str = "jarvis") -> logging.Logger:
    """Get a logger under the jarvis namespace."""
    return logging.getLogger(name)


def get_audit_logger() -> logging.Logger:
    """Get the dedicated audit logger."""
    return logging.getLogger("jarvis.audit")

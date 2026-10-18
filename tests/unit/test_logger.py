"""Unit tests for structured logging and secret redaction."""

from __future__ import annotations

import logging
from pathlib import Path

from jarvis.core.logger import (
    SecretRedactionFilter,
    redact_text,
    register_secret_to_redact,
    setup_logging,
)


def test_redact_registered_secret() -> None:
    """Explicitly registered secrets are replaced with [REDACTED]."""
    test_secret = "super_secret_token_xyz_9988"
    register_secret_to_redact(test_secret)

    sample_msg = f"Connecting using key: {test_secret} for authentication."
    sanitized = redact_text(sample_msg)
    assert test_secret not in sanitized
    assert "[REDACTED]" in sanitized


def test_redact_openai_key_pattern() -> None:
    """Strings matching sk-... key patterns are automatically redacted."""
    raw_key = "sk-proj-abc1234567890def1234567890"
    sample_msg = f"Failed with header: Authorization: Bearer {raw_key}"
    sanitized = redact_text(sample_msg)
    assert raw_key not in sanitized
    assert "[REDACTED]" in sanitized


def test_redact_openrouter_key_pattern() -> None:
    """Strings matching OpenRouter keys are automatically redacted."""
    raw_key = "sk-or-v1-abcdef1234567890abcdef1234567890"
    sample_msg = f"Request error with token: {raw_key}"
    sanitized = redact_text(sample_msg)
    assert raw_key not in sanitized
    assert "[REDACTED]" in sanitized


def test_secret_redaction_filter_record_modification() -> None:
    """Logging filter sanitizes record.msg and record.args."""
    flt = SecretRedactionFilter()
    secret = "sk-secret123456789012345"

    record = logging.LogRecord(
        name="test",
        level=logging.INFO,
        pathname="test.py",
        lineno=10,
        msg="Error connecting with key: %s",
        args=(secret,),
        exc_info=None,
    )

    flt.filter(record)
    assert secret not in str(record.args)
    assert "[REDACTED]" in str(record.args)


def test_setup_logging_creates_sanitized_files(tmp_path: Path) -> None:
    """setup_logging produces log files and writes sanitized records."""
    log_dir = tmp_path / "logs"
    secret_key = "sk-proj-99998888777766665555"

    diag_logger, audit_logger = setup_logging(
        level="DEBUG",
        log_dir=log_dir,
        diagnostic_file="diag.log",
        audit_file="audit.log",
        redact_secrets=True,
    )

    diag_logger.info("Diagnostics message with secret: %s", secret_key)
    audit_logger.info("Audit entry with key: %s", secret_key)

    # Force flush handlers
    for h in diag_logger.handlers:
        h.flush()
    for h in audit_logger.handlers:
        h.flush()

    diag_content = (log_dir / "diag.log").read_text(encoding="utf-8")
    audit_content = (log_dir / "audit.log").read_text(encoding="utf-8")

    assert secret_key not in diag_content
    assert "[REDACTED]" in diag_content

    assert secret_key not in audit_content
    assert "[REDACTED]" in audit_content

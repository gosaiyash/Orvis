"""Unit tests for the append-only audit logger and secret redaction in audit records."""

from __future__ import annotations

import json
from pathlib import Path

from jarvis.core.audit import AuditEvent, AuditLogger


def test_audit_logger_creates_jsonl_record(tmp_path: Path) -> None:
    """AuditLogger writes structured JSON Lines to log file."""
    log_file = tmp_path / "test_audit.log"
    logger = AuditLogger(log_file)

    event = AuditEvent(
        interaction_id="session-001",
        tool_name="get_time",
        risk_level="safe",
        arguments={"timezone": "UTC"},
        confirmation_result="not_required",
        execution_status="success",
        latency_ms=1.5,
    )

    logger.log_event(event)

    content = log_file.read_text(encoding="utf-8").strip()
    parsed = json.loads(content)

    assert parsed["interaction_id"] == "session-001"
    assert parsed["tool_name"] == "get_time"
    assert parsed["risk_level"] == "safe"
    assert parsed["execution_status"] == "success"
    assert parsed["latency_ms"] == 1.5


def test_audit_logger_records_blocked_actions(tmp_path: Path) -> None:
    """AuditLogger records blocked dangerous actions."""
    log_file = tmp_path / "test_audit.log"
    logger = AuditLogger(log_file)

    event = AuditEvent(
        interaction_id="session-002",
        tool_name="delete_repo",
        risk_level="dangerous",
        arguments={"repo": "owner/repo"},
        confirmation_result="blocked",
        execution_status="blocked",
        error_category="DangerousActionBlocked",
    )

    logger.log_event(event)

    content = log_file.read_text(encoding="utf-8").strip()
    parsed = json.loads(content)
    assert parsed["confirmation_result"] == "blocked"
    assert parsed["execution_status"] == "blocked"


def test_audit_logger_redacts_secrets_in_arguments(tmp_path: Path) -> None:
    """Any secret appearing in tool arguments is redacted from the audit record."""
    log_file = tmp_path / "test_audit.log"
    logger = AuditLogger(log_file)

    raw_secret_key = "sk-proj-supersecretkey1234567890abcdef"
    event = AuditEvent(
        interaction_id="session-003",
        tool_name="git_clone",
        risk_level="sensitive",
        arguments={"url": f"https://{raw_secret_key}@github.com/org/repo.git"},
        confirmation_result="approved",
        execution_status="success",
    )

    logger.log_event(event)

    raw_text = log_file.read_text(encoding="utf-8")
    assert raw_secret_key not in raw_text
    assert "[REDACTED]" in raw_text

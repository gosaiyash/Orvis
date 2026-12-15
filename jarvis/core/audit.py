"""Append-only audit logging for Jarvis tool execution and safety gate decisions.

Records structured metadata for all attempted, approved, rejected, and blocked actions.
Enforces zero secret leaks in audit trails.
"""

from __future__ import annotations

import datetime
import json
from pathlib import Path
from typing import Any
from pydantic import BaseModel, Field

from jarvis.core.logger import get_logger, redact_text

logger = get_logger("jarvis.audit")


class AuditEvent(BaseModel):
    """Structured audit record representing a tool execution attempt."""

    timestamp: str = Field(default_factory=lambda: datetime.datetime.now(datetime.timezone.utc).isoformat())
    interaction_id: str
    tool_name: str
    risk_level: str
    provider: str | None = None
    model: str | None = None
    arguments: dict[str, Any] = Field(default_factory=dict)
    validation_result: bool = True
    confirmation_result: str = "not_required"  # "not_required", "approved", "auto_approved_direct_command", "rejected", "blocked"
    execution_status: str = "success"          # "success", "failed", "blocked", "aborted"
    latency_ms: float = 0.0
    error_category: str | None = None
    source: str = "agent"                      # "user_direct", "semantic", "agent", "scheduler", "mcp"

    def to_json_line(self) -> str:
        """Serialize audit record as a single sanitized JSON string."""
        raw_dict = self.model_dump()
        json_str = json.dumps(raw_dict, ensure_ascii=False)
        return redact_text(json_str)


class AuditLogger:
    """Manages append-only file persistence for audit records."""

    def __init__(self, log_path: str | Path = "logs/audit.log") -> None:
        # The folder is created on first write, not here: the global default logger is built at
        # import time, before `mcp-server` switches to the repo root.
        self.log_path = Path(log_path)

    def log_event(self, event: AuditEvent) -> None:
        """Append an audit event to the audit log file."""
        json_line = event.to_json_line()
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json_line + "\n")
        except Exception as exc:
            logger.error(f"Failed to write audit event: {exc}")


# Global default audit logger
default_audit_logger = AuditLogger()

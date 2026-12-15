"""Comprehensive Python-enforced Safety Gate and Human Confirmation Flow.

Enforces risk-level authorization independently of the LLM.
Treats all model output and tool observations as untrusted data.
Logs every attempted action to the append-only audit trail.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Protocol

from jarvis.core.audit import AuditEvent, AuditLogger, default_audit_logger
from jarvis.core.logger import get_logger, redact_text
from jarvis.core.schemas import ToolDefinition

logger = get_logger("jarvis.gate")


class ConfirmationHandler(Protocol):
    """Protocol for requesting human confirmation on sensitive actions."""

    def request_confirmation(
        self,
        tool_name: str,
        description: str,
        arguments: dict[str, Any],
        risk: str,
    ) -> bool:
        """Prompt user for explicit authorization. Returns True if approved, False if denied."""
        ...


class ConsoleConfirmationHandler:
    """CLI terminal prompt requesting explicit human confirmation."""

    def request_confirmation(
        self,
        tool_name: str,
        description: str,
        arguments: dict[str, Any],
        risk: str,
    ) -> bool:
        print("\n" + "=" * 65)
        print("  [CONFIRMATION REQUIRED] SENSITIVE ACTION PROPOSED")
        print("=" * 65)
        print(f"  Tool Name:   {tool_name}")
        print(f"  Risk Level:  {risk.upper()}")
        print(f"  Description: {description}")
        print(f"  Arguments:   {arguments}")
        print("=" * 65)

        try:
            choice = input("  Authorize this action? [y/N]: ").strip().lower()
            return choice in ("y", "yes")
        except (KeyboardInterrupt, EOFError):
            print("\n  Confirmation aborted by user.")
            return False


class CallbackConfirmationHandler:
    """Callback-driven confirmation handler for automated tests and GUI integration."""

    def __init__(self, callback: Callable[[str, str, dict[str, Any], str], bool]) -> None:
        self.callback = callback

    def request_confirmation(
        self,
        tool_name: str,
        description: str,
        arguments: dict[str, Any],
        risk: str,
    ) -> bool:
        return bool(self.callback(tool_name, description, arguments, risk))


# Every caller that can request a tool run identifies itself with one of these sources.
# Anything else fails closed.
KNOWN_SOURCES = frozenset({"user_direct", "semantic", "agent", "scheduler", "mcp"})

# Sensitive tools that a direct, explicit user command (rule router) may run without a prompt.
DEFAULT_DIRECT_COMMAND_AUTO_APPROVE: tuple[str, ...] = ("open_app",)


@dataclass(frozen=True)
class GateDecision:
    """Outcome of a gate evaluation."""

    approved: bool
    reason: str
    # Value to record as AuditEvent.confirmation_result when the tool then runs.
    confirmation_result: str = "not_required"


class SafetyGate:
    """Independent security gate evaluating every tool execution attempt."""

    def __init__(
        self,
        confirmation_handler: ConfirmationHandler | None = None,
        audit_logger: AuditLogger | None = None,
        safe_only_mode: bool = False,
        direct_command_auto_approve: Iterable[str] | None = None,
    ) -> None:
        self.confirmation_handler = confirmation_handler or ConsoleConfirmationHandler()
        self.audit_logger = audit_logger or default_audit_logger
        self.safe_only_mode = safe_only_mode
        self.direct_command_auto_approve = frozenset(
            DEFAULT_DIRECT_COMMAND_AUTO_APPROVE
            if direct_command_auto_approve is None
            else direct_command_auto_approve
        )

    def _block(
        self,
        tool_def: ToolDefinition,
        arguments: dict[str, Any],
        session_id: str,
        source: str,
        reason: str,
        error_category: str,
        *,
        confirmation_result: str = "blocked",
        execution_status: str = "blocked",
        validation_result: bool = True,
        level: str = "warning",
    ) -> GateDecision:
        getattr(logger, level)(f"[SAFETY_GATE] {reason}")
        self.audit_logger.log_event(
            AuditEvent(
                interaction_id=session_id,
                tool_name=tool_def.name,
                risk_level=str(tool_def.risk),
                arguments=arguments,
                validation_result=validation_result,
                confirmation_result=confirmation_result,
                execution_status=execution_status,
                error_category=error_category,
                source=source,
            )
        )
        return GateDecision(False, reason, confirmation_result)

    def evaluate(
        self,
        tool_def: ToolDefinition,
        arguments: dict[str, Any],
        interaction_id: str | None = None,
        source: str = "agent",
    ) -> GateDecision:
        """Evaluate authorization for one tool run from the given source.

        Policy (risk x source):
          - unknown source: blocked
          - dangerous: blocked
          - sensitive: scheduler -> blocked without prompt; user_direct and tool in
            direct_command_auto_approve -> run without prompt; otherwise blocked when
            safe_only_mode is on, else the confirmation handler decides
          - safe: run
        """
        session_id = interaction_id or str(uuid.uuid4())

        # 0. Unknown callers fail closed
        if source not in KNOWN_SOURCES:
            return self._block(
                tool_def, arguments, session_id, str(source),
                f"Execution blocked: Unknown execution source '{source}' for tool '{tool_def.name}'.",
                "UnknownSource",
                level="error",
            )

        # 1. Dangerous tools are unconditionally rejected
        if tool_def.risk == "dangerous":
            return self._block(
                tool_def, arguments, session_id, source,
                f"Execution blocked: Tool '{tool_def.name}' is classified as dangerous and cannot be executed.",
                "DangerousActionBlocked",
            )

        # 2. Sensitive tools require explicit human approval
        if tool_def.risk == "sensitive":
            if source == "scheduler":
                return self._block(
                    tool_def, arguments, session_id, source,
                    f"Execution blocked: Tool '{tool_def.name}' is sensitive and cannot run from a proactive scheduled task.",
                    "SchedulerSensitiveBlocked",
                )

            if source == "user_direct" and tool_def.name in self.direct_command_auto_approve:
                logger.info(f"[SAFETY_GATE] Auto-approved direct user command for sensitive tool '{tool_def.name}'.")
                return GateDecision(
                    True,
                    f"Approved: Direct user command for '{tool_def.name}' is auto-approved by configuration.",
                    "auto_approved_direct_command",
                )

            if self.safe_only_mode:
                return self._block(
                    tool_def, arguments, session_id, source,
                    f"Execution blocked: Tool '{tool_def.name}' is sensitive and requires human confirmation "
                    "(safe_only_mode is active).",
                    "SafeOnlyModeEnforced",
                )

            # Request explicit confirmation
            approved = self.confirmation_handler.request_confirmation(
                tool_name=tool_def.name,
                description=tool_def.description,
                arguments=arguments,
                risk=tool_def.risk,
            )

            if not approved:
                return self._block(
                    tool_def, arguments, session_id, source,
                    f"Execution rejected: Human confirmation declined for sensitive tool '{tool_def.name}'.",
                    "ConfirmationDeclined",
                    confirmation_result="rejected",
                    execution_status="aborted",
                    level="info",
                )

            # Approved by human
            return GateDecision(True, f"Approved by user confirmation for tool '{tool_def.name}'.", "approved")

        # 3. Safe tools execute automatically
        if tool_def.risk == "safe":
            return GateDecision(True, f"Approved: Tool '{tool_def.name}' is classified as safe.", "not_required")

        # Fail closed on unrecognized risk classification
        return self._block(
            tool_def, arguments, session_id, source,
            f"Execution blocked: Unknown risk level '{tool_def.risk}' for tool '{tool_def.name}'.",
            "InvalidRiskLevel",
            validation_result=False,
            level="error",
        )

    def evaluate_and_confirm(
        self,
        tool_def: ToolDefinition,
        arguments: dict[str, Any],
        interaction_id: str | None = None,
        source: str = "agent",
    ) -> tuple[bool, str]:
        """Evaluate action authorization and prompt for confirmation when required.

        Args:
            tool_def: Definition of the tool being executed.
            arguments: Validated arguments dict.
            interaction_id: Unique identifier for tracking user session.
            source: Who is asking for the run (see KNOWN_SOURCES). Defaults to "agent".

        Returns:
            Tuple of (approved: bool, reason: str).
        """
        decision = self.evaluate(tool_def, arguments, interaction_id=interaction_id, source=source)
        return decision.approved, decision.reason

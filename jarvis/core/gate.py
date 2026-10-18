"""Comprehensive Python-enforced Safety Gate and Human Confirmation Flow.

Enforces risk-level authorization independently of the LLM.
Treats all model output and tool observations as untrusted data.
Logs every attempted action to the append-only audit trail.
"""

from __future__ import annotations

import uuid
from typing import Any, Callable, Protocol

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


class SafetyGate:
    """Independent security gate evaluating every tool execution attempt."""

    def __init__(
        self,
        confirmation_handler: ConfirmationHandler | None = None,
        audit_logger: AuditLogger | None = None,
        safe_only_mode: bool = False,
    ) -> None:
        self.confirmation_handler = confirmation_handler or ConsoleConfirmationHandler()
        self.audit_logger = audit_logger or default_audit_logger
        self.safe_only_mode = safe_only_mode

    def evaluate_and_confirm(
        self,
        tool_def: ToolDefinition,
        arguments: dict[str, Any],
        interaction_id: str | None = None,
    ) -> tuple[bool, str]:
        """Evaluate action authorization and prompt for confirmation when required.

        Args:
            tool_def: Definition of the tool being executed.
            arguments: Validated arguments dict.
            interaction_id: Unique identifier for tracking user session.

        Returns:
            Tuple of (approved: bool, reason: str).
        """
        session_id = interaction_id or str(uuid.uuid4())

        # 1. Dangerous tools are unconditionally rejected
        if tool_def.risk == "dangerous":
            reason = f"Execution blocked: Tool '{tool_def.name}' is classified as dangerous and cannot be executed."
            logger.warning(f"[SAFETY_GATE] {reason}")
            self.audit_logger.log_event(
                AuditEvent(
                    interaction_id=session_id,
                    tool_name=tool_def.name,
                    risk_level=tool_def.risk,
                    arguments=arguments,
                    validation_result=True,
                    confirmation_result="blocked",
                    execution_status="blocked",
                    error_category="DangerousActionBlocked",
                )
            )
            return False, reason

        # 2. Sensitive tools require explicit human approval
        if tool_def.risk == "sensitive":
            if self.safe_only_mode:
                reason = (
                    f"Execution blocked: Tool '{tool_def.name}' is sensitive and requires human confirmation "
                    "(safe_only_mode is active)."
                )
                logger.warning(f"[SAFETY_GATE] {reason}")
                self.audit_logger.log_event(
                    AuditEvent(
                        interaction_id=session_id,
                        tool_name=tool_def.name,
                        risk_level=tool_def.risk,
                        arguments=arguments,
                        validation_result=True,
                        confirmation_result="blocked",
                        execution_status="blocked",
                        error_category="SafeOnlyModeEnforced",
                    )
                )
                return False, reason

            # Request explicit confirmation
            approved = self.confirmation_handler.request_confirmation(
                tool_name=tool_def.name,
                description=tool_def.description,
                arguments=arguments,
                risk=tool_def.risk,
            )

            if not approved:
                reason = f"Execution rejected: Human confirmation declined for sensitive tool '{tool_def.name}'."
                logger.info(f"[SAFETY_GATE] {reason}")
                self.audit_logger.log_event(
                    AuditEvent(
                        interaction_id=session_id,
                        tool_name=tool_def.name,
                        risk_level=tool_def.risk,
                        arguments=arguments,
                        validation_result=True,
                        confirmation_result="rejected",
                        execution_status="aborted",
                        error_category="ConfirmationDeclined",
                    )
                )
                return False, reason

            # Approved by human
            return True, f"Approved by user confirmation for tool '{tool_def.name}'."

        # 3. Safe tools execute automatically
        if tool_def.risk == "safe":
            return True, f"Approved: Tool '{tool_def.name}' is classified as safe."

        # Fail closed on unrecognized risk classification
        reason = f"Execution blocked: Unknown risk level '{tool_def.risk}' for tool '{tool_def.name}'."
        logger.error(f"[SAFETY_GATE] {reason}")
        self.audit_logger.log_event(
            AuditEvent(
                interaction_id=session_id,
                tool_name=tool_def.name,
                risk_level=str(tool_def.risk),
                arguments=arguments,
                validation_result=False,
                confirmation_result="blocked",
                execution_status="blocked",
                error_category="InvalidRiskLevel",
            )
        )
        return False, reason

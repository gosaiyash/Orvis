"""Single gated execution path for every tool run in Jarvis.

Every caller (rule router, semantic tier, agent, scheduler, MCP) runs tools through
ToolExecutor: look up -> validate arguments -> SafetyGate(source) -> run with a
timeout -> audit. Tool errors come back as ToolResult(success=False), never raised.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import inspect
import time
import uuid
from typing import Any, Literal

from jarvis.core.audit import AuditEvent, AuditLogger
from jarvis.core.gate import GateDecision, SafetyGate
from jarvis.core.logger import get_logger
from jarvis.core.registry import ToolRegistry, default_registry
from jarvis.core.schemas import ToolDefinition, ToolValidationError
from jarvis.llm.messages import ToolResult

logger = get_logger("jarvis.executor")

ExecutionSource = Literal["user_direct", "semantic", "agent", "scheduler", "mcp"]


class _Prepared:
    """A tool run that passed lookup, validation and the gate."""

    def __init__(self, tool_def: ToolDefinition, arguments: dict[str, Any], decision: GateDecision) -> None:
        self.tool_def = tool_def
        self.arguments = arguments
        self.decision = decision


class ToolExecutor:
    """Runs registered tools through validation, the safety gate, a timeout and the audit log."""

    def __init__(
        self,
        registry: ToolRegistry | None = None,
        gate: SafetyGate | None = None,
        per_tool_timeout_seconds: float = 10.0,
        audit_logger: AuditLogger | None = None,
    ) -> None:
        self.registry = registry or default_registry
        self.gate = gate or SafetyGate()
        self.per_tool_timeout_seconds = per_tool_timeout_seconds
        self.audit_logger = audit_logger or self.gate.audit_logger

    # ------------------------------------------------------------------ steps
    def _prepare(
        self,
        name: str,
        arguments: dict[str, Any],
        source: str,
        session_id: str,
        call_id: str,
    ) -> _Prepared | ToolResult:
        tool_def = self.registry.get(name)
        if not tool_def:
            err_msg = f"Unknown tool '{name}'. Tool is not registered."
            logger.warning(f"[EXECUTOR] {err_msg}")
            return ToolResult(call_id=call_id, name=name, error=err_msg, success=False)

        try:
            validated_args = self.registry.validate_arguments(name, arguments or {})
        except ToolValidationError as exc:
            err_msg = f"Argument validation failed for '{name}': {exc}"
            logger.warning(f"[EXECUTOR] {err_msg}")
            return ToolResult(call_id=call_id, name=name, error=err_msg, success=False)

        decision = self.gate.evaluate(tool_def, validated_args, interaction_id=session_id, source=source)
        if not decision.approved:
            logger.warning(f"[EXECUTOR] Safety Gate refused '{name}' (source={source}): {decision.reason}")
            return ToolResult(call_id=call_id, name=name, error=f"Safety Gate: {decision.reason}", success=False)

        return _Prepared(tool_def, validated_args, decision)

    def _audit(
        self,
        prepared: _Prepared,
        session_id: str,
        source: str,
        status: str,
        duration_ms: float,
        error_category: str | None = None,
    ) -> None:
        self.audit_logger.log_event(
            AuditEvent(
                interaction_id=session_id,
                tool_name=prepared.tool_def.name,
                risk_level=prepared.tool_def.risk,
                arguments=prepared.arguments,
                validation_result=True,
                confirmation_result=prepared.decision.confirmation_result,
                execution_status=status,
                latency_ms=round(duration_ms, 2),
                error_category=error_category,
                source=source,
            )
        )

    def _finish(
        self,
        prepared: _Prepared,
        session_id: str,
        source: str,
        call_id: str,
        started: float,
        result: Any = None,
        exc: BaseException | None = None,
    ) -> ToolResult:
        name = prepared.tool_def.name
        duration_ms = (time.perf_counter() - started) * 1000.0
        if exc is None:
            self._audit(prepared, session_id, source, "success", duration_ms)
            return ToolResult(call_id=call_id, name=name, result=result, success=True)

        if isinstance(exc, (asyncio.TimeoutError, concurrent.futures.TimeoutError)):
            err_msg = f"Tool '{name}' timed out after {self.per_tool_timeout_seconds}s."
            category = "TimeoutError"
        else:
            err_msg = f"Tool '{name}' execution failed: {exc}"
            category = type(exc).__name__
        logger.error(f"[EXECUTOR] {err_msg}")
        self._audit(prepared, session_id, source, "failed", duration_ms, category)
        return ToolResult(call_id=call_id, name=name, error=err_msg, success=False)

    # ------------------------------------------------------------------ public API
    async def aexecute(
        self,
        name: str,
        arguments: dict[str, Any],
        *,
        source: ExecutionSource,
        interaction_id: str | None = None,
        call_id: str | None = None,
    ) -> ToolResult:
        """Run a tool from async code. Sync tools run in a worker thread; async tools are awaited."""
        session_id = interaction_id or str(uuid.uuid4())
        call_id = call_id or f"{source}-{uuid.uuid4().hex[:12]}"

        prepared = self._prepare(name, arguments, source, session_id, call_id)
        if isinstance(prepared, ToolResult):
            return prepared

        started = time.perf_counter()
        try:
            if inspect.iscoroutinefunction(prepared.tool_def.func):
                result = await asyncio.wait_for(
                    self.registry.execute(name, prepared.arguments),
                    timeout=self.per_tool_timeout_seconds,
                )
            else:
                result = await asyncio.wait_for(
                    asyncio.to_thread(self.registry.execute, name, prepared.arguments),
                    timeout=self.per_tool_timeout_seconds,
                )
        except Exception as exc:  # tool errors are returned, never raised
            return self._finish(prepared, session_id, source, call_id, started, exc=exc)
        return self._finish(prepared, session_id, source, call_id, started, result=result)

    def execute(
        self,
        name: str,
        arguments: dict[str, Any],
        *,
        source: ExecutionSource,
        interaction_id: str | None = None,
        call_id: str | None = None,
    ) -> ToolResult:
        """Run a tool from sync code (safe to call even while an event loop is running).

        The tool runs in a dedicated worker thread; async tools get their own fresh
        event loop inside that thread, so no loop is ever nested.
        """
        session_id = interaction_id or str(uuid.uuid4())
        call_id = call_id or f"{source}-{uuid.uuid4().hex[:12]}"

        prepared = self._prepare(name, arguments, source, session_id, call_id)
        if isinstance(prepared, ToolResult):
            return prepared

        if inspect.iscoroutinefunction(prepared.tool_def.func):
            def target() -> Any:
                return asyncio.run(self.registry.execute(name, prepared.arguments))
        else:
            def target() -> Any:
                return self.registry.execute(name, prepared.arguments)

        started = time.perf_counter()
        pool = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="jarvis-tool")
        try:
            result = pool.submit(target).result(timeout=self.per_tool_timeout_seconds)
        except Exception as exc:  # tool errors are returned, never raised
            return self._finish(prepared, session_id, source, call_id, started, exc=exc)
        finally:
            # Don't wait for a timed-out tool thread; it is abandoned like asyncio.to_thread would be.
            pool.shutdown(wait=False)
        return self._finish(prepared, session_id, source, call_id, started, result=result)

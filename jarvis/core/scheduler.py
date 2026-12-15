"""Proactive Scheduler and Background Event Engine for Jarvis.

Features:
- Timezone-aware scheduling.
- Quiet hours enforcement (suppresses proactive audible alerts during sleep hours).
- Rate-limiting (bounds proactive triggers per hour).
- Deduplication (prevents duplicate event firing within a time window).
- Mandatory safety gate enforcement (sensitive actions CANNOT run autonomously).
"""

from __future__ import annotations

import hashlib
import time
from datetime import datetime, time as dtime, timezone
from typing import Any, Callable
from zoneinfo import ZoneInfo

from jarvis.core.executor import ToolExecutor
from jarvis.core.gate import SafetyGate
from jarvis.core.logger import get_logger
from jarvis.core.registry import ToolRegistry, default_registry
from jarvis.core.schemas import ToolDefinition

logger = get_logger("jarvis.scheduler")


class ScheduledTask:
    """Definition of a scheduled proactive task."""

    def __init__(
        self,
        task_id: str,
        name: str,
        tool_name: str,
        arguments: dict[str, Any],
        interval_seconds: float = 0.0,
        specific_time: str | None = None,  # "HH:MM"
        quiet_hours_respect: bool = True,
    ) -> None:
        self.task_id = task_id
        self.name = name
        self.tool_name = tool_name
        self.arguments = arguments
        self.interval_seconds = interval_seconds
        self.specific_time = specific_time
        self.quiet_hours_respect = quiet_hours_respect
        self.last_run_timestamp: float = 0.0
        self.run_count: int = 0


class ProactiveScheduler:
    """Timezone-aware proactive scheduler with safety gate and quiet hours enforcement."""

    def __init__(
        self,
        registry: ToolRegistry | None = None,
        safety_gate: SafetyGate | None = None,
        tz_name: str = "Asia/Kolkata",
        quiet_hours_start: dtime = dtime(22, 0),  # 10:00 PM
        quiet_hours_end: dtime = dtime(7, 0),    # 7:00 AM
        max_events_per_hour: int = 15,
        dedup_window_seconds: float = 60.0,
        executor: ToolExecutor | None = None,
    ) -> None:
        self.registry = registry or default_registry
        self.safety_gate = safety_gate or SafetyGate()
        self.executor = executor or ToolExecutor(registry=self.registry, gate=self.safety_gate)
        self.timezone = ZoneInfo(tz_name)
        self.quiet_hours_start = quiet_hours_start
        self.quiet_hours_end = quiet_hours_end
        self.max_events_per_hour = max_events_per_hour
        self.dedup_window_seconds = dedup_window_seconds

        self._tasks: dict[str, ScheduledTask] = {}
        self._recent_events: list[float] = []
        self._dedup_cache: dict[str, float] = {}

    def add_task(self, task: ScheduledTask) -> None:
        """Register a scheduled task."""
        self._tasks[task.task_id] = task
        logger.info(f"Registered scheduled task '{task.name}' ({task.task_id})")

    def remove_task(self, task_id: str) -> bool:
        """Unregister a scheduled task."""
        if task_id in self._tasks:
            del self._tasks[task_id]
            return True
        return False

    def is_in_quiet_hours(self, current_dt: datetime | None = None) -> bool:
        """Check if current time in the configured timezone falls in quiet hours."""
        now = current_dt or datetime.now(self.timezone)
        current_time = now.time()

        if self.quiet_hours_start <= self.quiet_hours_end:
            return self.quiet_hours_start <= current_time <= self.quiet_hours_end
        else:
            # Crosses midnight (e.g. 22:00 to 07:00)
            return current_time >= self.quiet_hours_start or current_time <= self.quiet_hours_end

    def _check_rate_limit(self, now_ts: float) -> bool:
        """Enforce maximum events per hour."""
        cutoff = now_ts - 3600.0
        self._recent_events = [t for t in self._recent_events if t > cutoff]
        return len(self._recent_events) < self.max_events_per_hour

    def _is_duplicate(self, event_key: str, now_ts: float) -> bool:
        """Prevent duplicate events within dedup window."""
        last_seen = self._dedup_cache.get(event_key, 0.0)
        if (now_ts - last_seen) < self.dedup_window_seconds:
            return True
        self._dedup_cache[event_key] = now_ts
        return False

    def execute_task(self, task: ScheduledTask, current_dt: datetime | None = None) -> dict[str, Any]:
        """Execute a scheduled task with quiet hours, rate limits, and safety gate checks."""
        now_dt = current_dt or datetime.now(self.timezone)
        now_ts = now_dt.timestamp()

        # 1. Quiet Hours check
        if task.quiet_hours_respect and self.is_in_quiet_hours(now_dt):
            logger.info(f"Task '{task.name}' suppressed: Quiet hours active ({now_dt.strftime('%H:%M')}).")
            return {"status": "suppressed", "reason": "quiet_hours"}

        # 2. Rate limit check
        if not self._check_rate_limit(now_ts):
            logger.warning(f"Task '{task.name}' rate-limited. Limit: {self.max_events_per_hour}/hr.")
            return {"status": "rate_limited", "reason": "max_events_per_hour_exceeded"}

        # 3. Deduplication check
        event_key = f"{task.task_id}_{task.tool_name}_{sorted(task.arguments.items())}"
        if self._is_duplicate(event_key, now_ts):
            logger.info(f"Task '{task.name}' skipped: duplicate event within dedup window.")
            return {"status": "skipped", "reason": "duplicate_event"}

        # 4. Tool Registry check
        tool_def = self.registry.get(task.tool_name)
        if not tool_def:
            logger.error(f"Task '{task.name}' failed: Tool '{task.tool_name}' not found.")
            return {"status": "error", "reason": f"Tool '{task.tool_name}' not registered"}

        # 5. Mandatory Safety Gate Enforcement
        # Proactive autonomous execution CANNOT run sensitive actions without user confirmation
        if tool_def.risk in ("sensitive", "dangerous"):
            logger.warning(f"Proactive task '{task.name}' blocked: Tool '{task.tool_name}' is {tool_def.risk}.")
            return {
                "status": "blocked",
                "reason": f"SafetyGate policy: Proactive tasks cannot execute sensitive or dangerous actions autonomously.",
            }

        # 6. Execute safe tool (argument validation, gate with source="scheduler", timeout, audit)
        tool_res = self.executor.execute(
            task.tool_name, task.arguments, source="scheduler", interaction_id=f"scheduler-{task.task_id}"
        )
        if tool_res.success:
            task.last_run_timestamp = now_ts
            task.run_count += 1
            self._recent_events.append(now_ts)
            logger.info(f"Proactive task '{task.name}' executed successfully.")
            return {"status": "success", "result": tool_res.result}
        logger.error(f"Proactive task '{task.name}' failed: {tool_res.error}")
        return {"status": "error", "reason": tool_res.error}

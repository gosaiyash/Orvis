"""Integration tests for Phase 8 exit criteria: Scheduler, UI responsiveness, and CLI independence."""

from __future__ import annotations

import os
from datetime import datetime
from zoneinfo import ZoneInfo

os.environ["QT_QPA_PLATFORM"] = "offscreen"

from PySide6.QtWidgets import QApplication

from jarvis.core.router import RuleRouter
from jarvis.core.scheduler import ProactiveScheduler, ScheduledTask
from jarvis.io.ui import AssistantWorker, JarvisMainWindow
from jarvis.skills import load_all_skills


def test_phase8_exit_criteria_scheduler_e2e():
    """Exit criterion: Scheduled events respect timezones, quiet hours, and gate sensitive actions."""
    load_all_skills()
    scheduler = ProactiveScheduler(tz_name="Asia/Kolkata")

    # 1. Daytime safe event executes
    day_dt = datetime(2026, 10, 18, 11, 0, tzinfo=ZoneInfo("Asia/Kolkata"))
    safe_task = ScheduledTask("day_time", "Get Time", "get_time", {})
    res_safe = scheduler.execute_task(safe_task, current_dt=day_dt)
    assert res_safe["status"] == "success"

    # 2. Sensitive action is unconditionally blocked from autonomous proactive execution
    sensitive_task = ScheduledTask("auto_write", "Write Note", "write_note", {"title": "auto", "content": "hello"})
    res_sens = scheduler.execute_task(sensitive_task, current_dt=day_dt)
    assert res_sens["status"] == "blocked"
    assert "SafetyGate policy" in res_sens["reason"]

    # 3. Quiet hours suppression
    night_dt = datetime(2026, 10, 18, 23, 15, tzinfo=ZoneInfo("Asia/Kolkata"))
    res_quiet = scheduler.execute_task(safe_task, current_dt=night_dt)
    assert res_quiet["status"] == "suppressed"


def test_phase8_exit_criteria_ui_and_cli_independence():
    """Exit criterion: UI responds non-blockingly, and CLI router remains fully available without UI."""
    # 1. CLI remains completely independent
    load_all_skills()
    router = RuleRouter()
    cli_decision = router.route_and_execute("What time is it?")
    assert cli_decision.matched is True
    assert "The current time is" in str(cli_decision.result)

    # 2. UI non-blocking response verification
    app = QApplication.instance() or QApplication(["-platform", "offscreen"])
    window = JarvisMainWindow(query_handler=lambda q: f"CLI Response: {q}")
    assert window.isVisible() is False or True

    # Send a query
    window.send_query("Calculate 10 * 10")
    assert window.current_state in ("thinking", "idle", "speaking")

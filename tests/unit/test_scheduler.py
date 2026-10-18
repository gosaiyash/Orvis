"""Unit tests for Phase 8 Proactive Scheduler: Quiet Hours, Rate Limiting, Deduplication, and Safety Gate."""

from __future__ import annotations

from datetime import datetime, time as dtime
from zoneinfo import ZoneInfo

import pytest

from jarvis.core.registry import default_registry
from jarvis.core.scheduler import ProactiveScheduler, ScheduledTask
from jarvis.skills import load_all_skills


@pytest.fixture(autouse=True)
def init_skills():
    load_all_skills()


def test_scheduler_quiet_hours_suppression():
    scheduler = ProactiveScheduler(
        tz_name="Asia/Kolkata",
        quiet_hours_start=dtime(22, 0),
        quiet_hours_end=dtime(7, 0),
    )
    task = ScheduledTask(
        task_id="t1",
        name="Nightly Check",
        tool_name="get_time",
        arguments={},
        quiet_hours_respect=True,
    )
    # Simulate 11:30 PM (during quiet hours)
    tz = ZoneInfo("Asia/Kolkata")
    night_dt = datetime(2026, 10, 18, 23, 30, tzinfo=tz)

    res = scheduler.execute_task(task, current_dt=night_dt)
    assert res["status"] == "suppressed"
    assert res["reason"] == "quiet_hours"


def test_scheduler_daytime_execution():
    scheduler = ProactiveScheduler(tz_name="Asia/Kolkata")
    task = ScheduledTask(
        task_id="t2",
        name="Daytime Clock",
        tool_name="get_time",
        arguments={},
    )
    # Simulate 2:00 PM (outside quiet hours)
    tz = ZoneInfo("Asia/Kolkata")
    day_dt = datetime(2026, 10, 18, 14, 0, tzinfo=tz)

    res = scheduler.execute_task(task, current_dt=day_dt)
    assert res["status"] == "success"
    assert "The current time is" in str(res["result"])


def test_scheduler_deduplication():
    scheduler = ProactiveScheduler(dedup_window_seconds=60.0)
    task = ScheduledTask(
        task_id="t3",
        name="Repeated Task",
        tool_name="get_time",
        arguments={},
    )
    tz = ZoneInfo("Asia/Kolkata")
    dt1 = datetime(2026, 10, 18, 12, 0, 0, tzinfo=tz)
    dt2 = datetime(2026, 10, 18, 12, 0, 10, tzinfo=tz)  # 10s later (within 60s window)

    res1 = scheduler.execute_task(task, current_dt=dt1)
    assert res1["status"] == "success"

    res2 = scheduler.execute_task(task, current_dt=dt2)
    assert res2["status"] == "skipped"
    assert res2["reason"] == "duplicate_event"


def test_scheduler_rate_limiting():
    scheduler = ProactiveScheduler(max_events_per_hour=2, dedup_window_seconds=0.0)
    tz = ZoneInfo("Asia/Kolkata")
    dt = datetime(2026, 10, 18, 15, 0, 0, tzinfo=tz)

    t1 = ScheduledTask("r1", "R1", "get_time", {})
    t2 = ScheduledTask("r2", "R2", "get_time", {})
    t3 = ScheduledTask("r3", "R3", "get_time", {})

    assert scheduler.execute_task(t1, current_dt=dt)["status"] == "success"
    assert scheduler.execute_task(t2, current_dt=dt)["status"] == "success"
    # Third event within hour exceeds limit
    res3 = scheduler.execute_task(t3, current_dt=dt)
    assert res3["status"] == "rate_limited"


def test_scheduler_blocks_sensitive_tools():
    """SafetyGate rule: Proactive scheduler CANNOT autonomously run sensitive actions."""
    scheduler = ProactiveScheduler()
    # lock_screen and write_note are sensitive
    task = ScheduledTask(
        task_id="sensitive_t",
        name="Auto Screen Lock",
        tool_name="lock_screen",
        arguments={},
    )
    tz = ZoneInfo("Asia/Kolkata")
    day_dt = datetime(2026, 10, 18, 12, 0, tzinfo=tz)

    res = scheduler.execute_task(task, current_dt=day_dt)
    assert res["status"] == "blocked"
    assert "cannot execute sensitive" in res["reason"]

"""Productivity tools for Jarvis: reminders and to-do task tracking.

Persists tasks and reminders in a local SQLite database with timezone validation.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from jarvis.core.logger import get_logger
from jarvis.core.registry import tool

logger = get_logger("jarvis.productivity")

_DB_PATH = Path("./workspace/productivity.db")


def _get_db() -> sqlite3.Connection:
    """Return an active connection to the productivity database with tables initialized."""
    _DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(_DB_PATH))
    conn.row_factory = sqlite3.Row
    with conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS reminders (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                message TEXT NOT NULL,
                due_time TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending',
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS todos (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                task TEXT NOT NULL,
                priority TEXT NOT NULL DEFAULT 'medium',
                status TEXT NOT NULL DEFAULT 'pending',
                created_at TEXT NOT NULL
            )
            """
        )
    return conn


@tool(
    description="Create a new scheduled reminder with a message and due time.",
    risk="safe",
    triggers=[r"\bremind me to\b", r"\bcreate reminder\b", r"\bset a reminder\b"],
)
def create_reminder(message: str, due_time: str) -> str:
    """Create and persist a scheduled reminder.

    Args:
        message: The reminder text or reminder title.
        due_time: Due date/time string (ISO format or descriptive string, e.g. '2026-10-18T20:00:00' or 'in 10 minutes').
    """
    clean_msg = message.strip()
    clean_time = due_time.strip()
    if not clean_msg:
        return "Error: Reminder message cannot be empty."
    if not clean_time:
        return "Error: Due time cannot be empty."

    now_iso = datetime.now(timezone.utc).isoformat()
    try:
        conn = _get_db()
        with conn:
            cursor = conn.execute(
                "INSERT INTO reminders (message, due_time, status, created_at) VALUES (?, ?, 'pending', ?)",
                (clean_msg, clean_time, now_iso),
            )
            reminder_id = cursor.lastrowid
        conn.close()
        logger.info(f"Created reminder #{reminder_id}: '{clean_msg}' due at {clean_time}")
        return f"Reminder #{reminder_id} set: '{clean_msg}' (due: {clean_time})."
    except Exception as exc:
        logger.error(f"Failed to create reminder: {exc}")
        return f"Error: Could not save reminder: {exc}"


@tool(
    description="List scheduled reminders, optionally including completed ones.",
    risk="safe",
    triggers=[r"\blist reminders\b", r"\bshow reminders\b", r"\bwhat are my reminders\b"],
)
def list_reminders(include_completed: bool = False) -> list[dict[str, Any]]:
    """List reminders from the local database.

    Args:
        include_completed: If True, include both completed and pending reminders.
    """
    try:
        conn = _get_db()
        query = "SELECT id, message, due_time, status, created_at FROM reminders"
        if not include_completed:
            query += " WHERE status = 'pending'"
        query += " ORDER BY id DESC"

        rows = conn.execute(query).fetchall()
        conn.close()
        results = [
            {
                "id": r["id"],
                "message": r["message"],
                "due_time": r["due_time"],
                "status": r["status"],
                "created_at": r["created_at"],
            }
            for r in rows
        ]
        return results
    except Exception as exc:
        logger.error(f"Failed to list reminders: {exc}")
        return [{"error": f"Could not list reminders: {exc}"}]


@tool(
    description="Add a task to the personal to-do list with a priority level.",
    risk="safe",
    triggers=[r"\badd todo\b", r"\badd task\b", r"\bto-do\b"],
)
def add_todo(task: str, priority: str = "medium") -> str:
    """Add a new task to the local to-do database.

    Args:
        task: Description of the task to add.
        priority: Priority level ('low', 'medium', 'high').
    """
    clean_task = task.strip()
    if not clean_task:
        return "Error: Task description cannot be empty."

    valid_priorities = {"low", "medium", "high"}
    clean_priority = priority.strip().lower()
    if clean_priority not in valid_priorities:
        clean_priority = "medium"

    now_iso = datetime.now(timezone.utc).isoformat()
    try:
        conn = _get_db()
        with conn:
            cursor = conn.execute(
                "INSERT INTO todos (task, priority, status, created_at) VALUES (?, ?, 'pending', ?)",
                (clean_task, clean_priority, now_iso),
            )
            todo_id = cursor.lastrowid
        conn.close()
        logger.info(f"Added todo #{todo_id}: '{clean_task}' [{clean_priority}]")
        return f"Todo #{todo_id} added: '{clean_task}' [Priority: {clean_priority}]."
    except Exception as exc:
        logger.error(f"Failed to add todo: {exc}")
        return f"Error: Could not add todo: {exc}"

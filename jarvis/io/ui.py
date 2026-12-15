"""Modern, Responsive PySide6 Desktop UI for Jarvis AI Assistant.

Features:
- Visual states: IDLE, LISTENING, THINKING, SPEAKING, ERROR.
- Non-blocking asynchronous processing via QThread worker.
- Clean typography, dark palette, and status badges.
- Completely decoupled from core: CLI remains fully independent.
"""

from __future__ import annotations

import html

import asyncio
import sys
from typing import Any, Callable

try:
    from PySide6.QtCore import QObject, QThread, Qt, Signal
    from PySide6.QtGui import QColor, QFont, QIcon
    from PySide6.QtWidgets import (
        QApplication,
        QHBoxLayout,
        QLabel,
        QLineEdit,
        QMainWindow,
        QPushButton,
        QScrollArea,
        QTextEdit,
        QVBoxLayout,
        QWidget,
    )
    PYSIDE_AVAILABLE = True
except ImportError:
    PYSIDE_AVAILABLE = False


def _as_html(text: str) -> str:
    """Show text literally in the HTML transcript (tags escaped, line breaks kept)."""
    return html.escape(str(text)).replace("\n", "<br>")


class AssistantWorker(QThread if PYSIDE_AVAILABLE else object):
    """Background worker thread executing assistant tasks without blocking the UI event loop."""

    if PYSIDE_AVAILABLE:
        response_ready = Signal(str, str)  # (response_text, state)
        state_changed = Signal(str)        # (new_state)

    def __init__(self, query_handler: Callable[[str], str], query: str) -> None:
        if PYSIDE_AVAILABLE:
            super().__init__()
        self.query_handler = query_handler
        self.query = query

    def run(self) -> None:
        """Run task in background thread."""
        if not PYSIDE_AVAILABLE:
            return
        try:
            self.state_changed.emit("thinking")
            result = self.query_handler(self.query)
            self.response_ready.emit(result, "speaking")
        except Exception as exc:
            self.response_ready.emit(f"Error: {exc}", "error")


class JarvisMainWindow(QMainWindow if PYSIDE_AVAILABLE else object):
    """Main desktop application window for Jarvis."""

    STATES = {
        "idle": ("● IDLE", "#64748b"),
        "listening": ("● LISTENING", "#3b82f6"),
        "thinking": ("● THINKING", "#f59e0b"),
        "speaking": ("● SPEAKING", "#10b981"),
        "error": ("● ERROR", "#ef4444"),
    }

    def __init__(self, query_handler: Callable[[str], str] | None = None) -> None:
        if not PYSIDE_AVAILABLE:
            raise RuntimeError("PySide6 is not installed. Install via: pip install PySide6")

        super().__init__()
        self.query_handler = query_handler or (lambda q: f"Echo: {q}")
        self.current_state = "idle"
        self._active_worker: AssistantWorker | None = None

        self.setWindowTitle("Jarvis AI Desktop Assistant")
        self.resize(750, 580)
        self.init_ui()

    def init_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(15)

        # Apply dark theme styling
        self.setStyleSheet("""
            QMainWindow { background-color: #0f172a; }
            QWidget { background-color: #0f172a; color: #f8fafc; font-family: 'Segoe UI', Arial, sans-serif; }
            QTextEdit { background-color: #1e293b; border: 1px solid #334155; border-radius: 8px; padding: 10px; font-size: 14px; }
            QLineEdit { background-color: #1e293b; border: 1px solid #475569; border-radius: 8px; padding: 12px; font-size: 14px; }
            QLineEdit:focus { border: 1px solid #38bdf8; }
            QPushButton { background-color: #2563eb; color: white; border: none; border-radius: 8px; padding: 10px 18px; font-weight: bold; }
            QPushButton:hover { background-color: #1d4ed8; }
            QPushButton:pressed { background-color: #1e40af; }
            QPushButton.quick-btn { background-color: #334155; color: #e2e8f0; font-size: 12px; padding: 6px 12px; }
            QPushButton.quick-btn:hover { background-color: #475569; }
        """)

        # Top Bar: Title & State Badge
        top_layout = QHBoxLayout()
        title_label = QLabel("JARVIS DESKTOP ASSISTANT")
        title_label.setFont(QFont("Segoe UI", 16, QFont.Bold))
        top_layout.addWidget(title_label)
        top_layout.addStretch()

        self.status_badge = QLabel("● IDLE")
        self.status_badge.setStyleSheet(
            "background-color: #1e293b; color: #64748b; border: 1px solid #334155; "
            "border-radius: 12px; padding: 4px 12px; font-weight: bold; font-size: 12px;"
        )
        top_layout.addWidget(self.status_badge)
        layout.addLayout(top_layout)

        # Quick Actions Row
        quick_layout = QHBoxLayout()
        quick_layout.addWidget(QLabel("Quick Actions:"))
        for name, cmd in [
            ("Time", "What time is it?"),
            ("Date", "What is today's date?"),
            ("Reminders", "List my reminders"),
            ("Notes", "List files in workspace"),
        ]:
            btn = QPushButton(name)
            btn.setProperty("class", "quick-btn")
            btn.clicked.connect(lambda checked, c=cmd: self.send_query(c))
            quick_layout.addWidget(btn)
        quick_layout.addStretch()
        layout.addLayout(quick_layout)

        # Conversation Transcript
        self.transcript_area = QTextEdit()
        self.transcript_area.setReadOnly(True)
        layout.addWidget(self.transcript_area)

        # Input Row
        input_layout = QHBoxLayout()
        self.input_field = QLineEdit()
        self.input_field.setPlaceholderText("Type a command or ask a question...")
        self.input_field.returnPressed.connect(self.on_submit)
        input_layout.addWidget(self.input_field)

        self.send_btn = QPushButton("Send")
        self.send_btn.clicked.connect(self.on_submit)
        input_layout.addWidget(self.send_btn)

        layout.addLayout(input_layout)

    def set_state(self, state_name: str) -> None:
        """Update visual state badge."""
        self.current_state = state_name
        label_text, color = self.STATES.get(state_name, ("● UNKNOWN", "#94a3b8"))
        self.status_badge.setText(label_text)
        self.status_badge.setStyleSheet(
            f"background-color: #1e293b; color: {color}; border: 1px solid {color}; "
            f"border-radius: 12px; padding: 4px 12px; font-weight: bold; font-size: 12px;"
        )

    def on_submit(self) -> None:
        text = self.input_field.text().strip()
        if text:
            self.input_field.clear()
            self.send_query(text)

    def send_query(self, query: str) -> None:
        """Send query to background worker thread."""
        self.transcript_area.append(f"<b>You:</b> {_as_html(query)}")
        self.set_state("thinking")

        self._active_worker = AssistantWorker(self.query_handler, query)
        self._active_worker.state_changed.connect(self.set_state)
        self._active_worker.response_ready.connect(self.on_response_ready)
        self._active_worker.start()

    def on_response_ready(self, response: str, new_state: str) -> None:
        """Handle response from background worker."""
        self.transcript_area.append(f"<b>Jarvis:</b> {_as_html(response)}<br>")
        self.set_state(new_state)
        # Reset back to idle after a brief pause
        if new_state in ("speaking", "error"):
            self.set_state("idle")


def launch_ui(query_handler: Callable[[str], str] | None = None) -> None:
    """Launch the Jarvis desktop GUI application."""
    if not PYSIDE_AVAILABLE:
        print("Error: PySide6 is not available. Please install PySide6.")
        return

    app = QApplication.instance() or QApplication(sys.argv)
    window = JarvisMainWindow(query_handler=query_handler)
    window.show()
    sys.exit(app.exec())

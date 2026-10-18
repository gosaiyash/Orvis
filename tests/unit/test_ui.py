"""Unit tests for Phase 8 PySide6 Desktop UI."""

from __future__ import annotations

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

from PySide6.QtWidgets import QApplication

from jarvis.io.ui import AssistantWorker, JarvisMainWindow, PYSIDE_AVAILABLE


def test_ui_components_and_states():
    assert PYSIDE_AVAILABLE is True
    app = QApplication.instance() or QApplication(["-platform", "offscreen"])

    window = JarvisMainWindow(query_handler=lambda q: f"Processed: {q}")
    assert window.windowTitle() == "Jarvis AI Desktop Assistant"
    assert window.current_state == "idle"

    # State transitions
    for state in ["listening", "thinking", "speaking", "error", "idle"]:
        window.set_state(state)
        assert window.current_state == state
        assert state.upper() in window.status_badge.text()


def test_assistant_worker_non_blocking():
    app = QApplication.instance() or QApplication(["-platform", "offscreen"])

    executed = []
    worker = AssistantWorker(lambda q: f"Result for {q}", "test query")

    worker.response_ready.connect(lambda res, state: executed.append((res, state)))
    # Run synchronously in test
    worker.run()

    assert len(executed) == 1
    assert "Result for test query" in executed[0][0]
    assert executed[0][1] == "speaking"

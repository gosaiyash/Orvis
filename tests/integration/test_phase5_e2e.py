"""Integration tests for Phase 5 exit criteria: Memory across sessions, recall, and verified forget."""

from __future__ import annotations

from jarvis.core.memory import SQLiteMemoryStore
from jarvis.skills.memory.memory_tools import forget, recall, remember_fact, set_memory_store


def test_phase5_exit_criteria_cross_session_memory(tmp_path):
    """Exit criterion: Fact remembered in Session 1 is recalled in a separate Session 2 instance."""
    db_file = tmp_path / "persistent_session_memory.db"

    # Session 1: Storing an approved fact
    session1_store = SQLiteMemoryStore(db_path=db_file)
    set_memory_store(session1_store)
    rem_out = remember_fact("The user's default git branch should always be main.", category="git")
    assert "Remembered fact #" in rem_out

    # Session 2: Fresh instance pointing to the same persistent store
    session2_store = SQLiteMemoryStore(db_path=db_file)
    set_memory_store(session2_store)

    recall_results = recall("What should the default git branch be?")
    assert len(recall_results) > 0
    assert "main" in recall_results[0]["content"]

    # Forget operation with verified deletion
    fact_id = recall_results[0]["id"]
    forget_out = forget(fact_id)
    assert "permanently deleted and verified" in forget_out

    # Verified that Session 2 can no longer recall it
    post_forget = recall("What should the default git branch be?")
    assert not any(r.get("id") == fact_id for r in post_forget)

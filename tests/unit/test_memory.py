"""Unit tests for Phase 5 Memory Subsystem: ConversationBuffer, SQLiteMemoryStore, and Memory Tools."""

from __future__ import annotations

import pytest

from jarvis.core.memory import ConversationBuffer, SQLiteMemoryStore
from jarvis.llm.messages import LLMMessage
from jarvis.skills.memory.memory_tools import (
    forget,
    recall,
    remember_fact,
    set_memory_store,
)


def test_conversation_buffer_bounds():
    buf = ConversationBuffer(max_messages=4, max_estimated_tokens=1000)
    buf.add_message(LLMMessage(role="system", content="System instruction"))
    for i in range(6):
        buf.add_message(LLMMessage(role="user", content=f"Message {i}"))

    msgs = buf.get_messages()
    # System message is preserved + last 4 user turns
    assert msgs[0].role == "system"
    assert msgs[0].content == "System instruction"
    assert len(msgs) == 5
    assert msgs[-1].content == "Message 5"


def test_conversation_buffer_token_trimming():
    buf = ConversationBuffer(max_messages=10, max_estimated_tokens=50)
    buf.add_message(LLMMessage(role="system", content="Sys"))
    buf.add_message(LLMMessage(role="user", content="A" * 100))
    buf.add_message(LLMMessage(role="user", content="Small message"))

    msgs = buf.get_messages()
    assert msgs[0].role == "system"
    # Old large message was trimmed
    assert any("Small message" in m.content for m in msgs)


def test_sqlite_memory_store_remember_and_recall(tmp_path):
    db_file = tmp_path / "test_mem.db"
    store = SQLiteMemoryStore(db_path=db_file)

    id1 = store.remember("My favorite programming language is Python.", category="preference")
    id2 = store.remember("The project deploy server is located in Frankfurt.", category="infra")

    assert id1 > 0
    assert id2 > id1

    # Recall Python preference
    results = store.recall("What language do I like to program in?")
    assert len(results) > 0
    assert "Python" in results[0]["content"]

    # Recall infra
    infra_results = store.recall("Frankfurt server")
    assert len(infra_results) > 0
    assert "Frankfurt" in infra_results[0]["content"]


def test_sqlite_memory_store_secret_redaction(tmp_path):
    db_file = tmp_path / "test_mem_secrets.db"
    store = SQLiteMemoryStore(db_path=db_file)

    mem_id = store.remember("My API key is sk-1234567890abcdef1234567890 for testing.")
    results = store.recall("API key")
    assert len(results) > 0
    # Must NOT contain raw API key
    assert "sk-1234567890abcdef1234567890" not in results[0]["content"]
    assert "[REDACTED" in results[0]["content"]


def test_sqlite_memory_store_forget(tmp_path):
    db_file = tmp_path / "test_mem_forget.db"
    store = SQLiteMemoryStore(db_path=db_file)

    mem_id = store.remember("Temporary confidential note.", category="notes")
    assert store.forget(mem_id) is True

    # Verification: should not be found
    results = store.recall("Temporary confidential")
    assert not any(r["id"] == mem_id for r in results)

    # Forgetting non-existent ID returns False
    assert store.forget(9999) is False


def test_memory_tools_end_to_end(tmp_path):
    db_file = tmp_path / "tools_mem.db"
    store = SQLiteMemoryStore(db_path=db_file)
    set_memory_store(store)

    rem_res = remember_fact("The user prefers dark mode in all UI applications.", category="ui")
    assert "Remembered fact #" in rem_res

    rec_res = recall("dark mode preference")
    assert isinstance(rec_res, list)
    assert len(rec_res) > 0
    assert "dark mode" in rec_res[0]["content"]

    mem_id = rec_res[0]["id"]
    del_res = forget(mem_id)
    assert "permanently deleted and verified" in del_res

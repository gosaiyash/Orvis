"""Memory tools for Jarvis: remember facts, recall semantic memories, and forget.

Enforces:
- Secret redaction before persistence.
- Verified deletion for forgotten items.
- Memory retrieval is treated as evidence, never authority to bypass the safety gate.
"""

from __future__ import annotations

from typing import Any

from jarvis.core.logger import get_logger
from jarvis.core.memory import SQLiteMemoryStore
from jarvis.core.registry import tool

logger = get_logger("jarvis.memory_tools")
_default_memory_store = SQLiteMemoryStore()


def get_memory_store() -> SQLiteMemoryStore:
    """Return active memory store instance."""
    return _default_memory_store


def set_memory_store(store: SQLiteMemoryStore) -> None:
    """Override active memory store (for test isolation)."""
    global _default_memory_store
    _default_memory_store = store


@tool(
    description="Save a durable personal fact or preference into long-term memory.",
    risk="safe",
    triggers=[r"\bremember that\b", r"\bremember:\b", r"\bsave fact\b"],
)
def remember_fact(fact: str, category: str = "general") -> str:
    """Store a fact in memory.

    Args:
        fact: The piece of information to remember.
        category: Optional topic or category (e.g. 'work', 'preference', 'tech').
    """
    clean_fact = fact.strip()
    if not clean_fact:
        return "Error: Fact cannot be empty."

    try:
        store = get_memory_store()
        mem_id = store.remember(clean_fact, category=category)
        return f"Remembered fact #{mem_id}: '{clean_fact}' [Category: {category}]."
    except Exception as exc:
        logger.error(f"Failed to remember fact: {exc}")
        return f"Error: Could not save memory: {exc}"


@tool(
    description="Recall relevant facts or memories using semantic search.",
    risk="safe",
    triggers=[r"\brecall\b", r"\bwhat do you remember about\b", r"\bdo you remember\b"],
)
def recall(query: str, limit: int = 5) -> list[dict[str, Any]]:
    """Retrieve memories matching a search query.

    Args:
        query: Search keywords or question.
        limit: Maximum number of relevant memories to return (1 to 10).
    """
    clean_q = query.strip()
    if not clean_q:
        return [{"error": "Search query cannot be empty."}]

    limit = max(1, min(10, limit))
    try:
        store = get_memory_store()
        results = store.recall(clean_q, limit=limit)
        return results if results else [{"message": f"No relevant memories found for '{clean_q}'."}]
    except Exception as exc:
        logger.error(f"Failed to recall memories: {exc}")
        return [{"error": f"Recall failed: {exc}"}]


@tool(
    description="Forget and permanently delete a stored memory by its ID.",
    risk="sensitive",
    triggers=[r"\bforget memory\b", r"\bdelete memory\b", r"\bforget fact\b"],
)
def forget(memory_id: int) -> str:
    """Permanently delete a memory entry with verified confirmation.

    Args:
        memory_id: Integer ID of the memory to delete.
    """
    if memory_id <= 0:
        return f"Error: Invalid memory ID {memory_id}."

    try:
        store = get_memory_store()
        success = store.forget(memory_id)
        if success:
            return f"Memory #{memory_id} has been permanently deleted and verified."
        else:
            return f"Error: Memory #{memory_id} could not be found or was already deleted."
    except Exception as exc:
        logger.error(f"Failed to forget memory #{memory_id}: {exc}")
        return f"Error: Could not delete memory: {exc}"

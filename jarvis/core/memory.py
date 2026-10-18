"""Modular Memory Subsystem for Jarvis: Short-term Buffer, Structured Profile, and Semantic Store.

Features:
- Bounded Short-Term Conversation Window with token/message limits.
- Structured Profile Store (SQLite) for user facts, preferences, and timestamps.
- Long-Term Semantic Vector Store (SQLite + TF-IDF/Cosine Similarity via numpy & scikit-learn).
- Redaction filter preventing secrets from being persisted into memory.
- Verified deletion for the 'forget' operation.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from jarvis.core.logger import get_logger, redact_text
from jarvis.llm.messages import LLMMessage

logger = get_logger("jarvis.memory")


class ConversationBuffer:
    """Maintains a bounded short-term conversation window."""

    def __init__(self, max_messages: int = 20, max_estimated_tokens: int = 4000) -> None:
        self.max_messages = max_messages
        self.max_estimated_tokens = max_estimated_tokens
        self._messages: list[LLMMessage] = []

    def add_message(self, message: LLMMessage) -> None:
        """Append a message and trim history if limits are exceeded."""
        self._messages.append(message)
        self._trim()

    def get_messages(self) -> list[LLMMessage]:
        """Return a copy of active messages."""
        return list(self._messages)

    def clear(self) -> None:
        """Clear conversation buffer."""
        self._messages.clear()

    def _estimate_tokens(self, text: str) -> int:
        """Rough token estimator (~4 chars per token)."""
        return max(1, len(text) // 4)

    def _trim(self) -> None:
        """Preserve system prompt while trimming oldest conversation turns."""
        if not self._messages:
            return

        # Separate system prompt if present
        system_msg = self._messages[0] if self._messages[0].role == "system" else None
        turns = self._messages[1:] if system_msg else self._messages[:]

        # 1. Trim by message count
        if len(turns) > self.max_messages:
            turns = turns[-self.max_messages:]

        # 2. Trim by token estimate
        total_tokens = sum(self._estimate_tokens(m.content) for m in turns)
        if system_msg:
            total_tokens += self._estimate_tokens(system_msg.content)

        while turns and total_tokens > self.max_estimated_tokens:
            removed = turns.pop(0)
            total_tokens -= self._estimate_tokens(removed.content)

        self._messages = [system_msg] + turns if system_msg else turns


class SQLiteMemoryStore:
    """Durable long-term semantic and structured profile memory store."""

    def __init__(self, db_path: str | Path = "./workspace/memory.db") -> None:
        self.db_path = Path(db_path).resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._get_connection() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS structured_facts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    category TEXT NOT NULL,
                    fact TEXT NOT NULL,
                    confidence REAL NOT NULL DEFAULT 1.0,
                    source TEXT NOT NULL DEFAULT 'user',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS semantic_memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    content TEXT NOT NULL,
                    category TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )

    def remember(self, fact: str, category: str = "general", source: str = "user") -> int:
        """Store a fact in both structured and semantic memory with secret redaction."""
        clean_fact = redact_text(fact.strip())
        clean_category = category.strip().lower() or "general"
        now_iso = datetime.now(timezone.utc).isoformat()

        with self._get_connection() as conn:
            cursor = conn.execute(
                """
                INSERT INTO structured_facts (category, fact, confidence, source, created_at, updated_at)
                VALUES (?, ?, 1.0, ?, ?, ?)
                """,
                (clean_category, clean_fact, source, now_iso, now_iso),
            )
            fact_id = cursor.lastrowid
            conn.execute(
                """
                INSERT INTO semantic_memories (id, content, category, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (fact_id, clean_fact, clean_category, now_iso),
            )

        logger.info(f"Stored memory #{fact_id} in category '{clean_category}'")
        return fact_id

    def recall(self, query: str, limit: int = 5) -> list[dict[str, Any]]:
        """Retrieve relevant memories using TF-IDF and cosine similarity ranking."""
        clean_query = query.strip()
        if not clean_query:
            return []

        with self._get_connection() as conn:
            rows = conn.execute("SELECT id, content, category, created_at FROM semantic_memories").fetchall()

        if not rows:
            return []

        corpus = [r["content"] for r in rows]
        # Include query in vectorizer fitting
        all_texts = corpus + [clean_query]

        try:
            vectorizer = TfidfVectorizer(stop_words="english")
            tfidf_matrix = vectorizer.fit_transform(all_texts)
            doc_vectors = tfidf_matrix[:-1]
            query_vector = tfidf_matrix[-1:]

            scores = cosine_similarity(query_vector, doc_vectors).flatten()
            ranked_indices = np.argsort(scores)[::-1]

            results: list[dict[str, Any]] = []
            for idx in ranked_indices:
                score = float(scores[idx])
                if score > 0.05 or len(results) == 0:
                    r = rows[idx]
                    results.append({
                        "id": r["id"],
                        "content": r["content"],
                        "category": r["category"],
                        "similarity": round(score, 4),
                        "created_at": r["created_at"],
                    })
                if len(results) >= limit:
                    break

            return results
        except Exception as exc:
            logger.warning(f"TF-IDF similarity recall failed ({exc}), falling back to SQL LIKE search.")
            # Fallback keyword match
            with self._get_connection() as conn:
                like_rows = conn.execute(
                    "SELECT id, content, category, created_at FROM semantic_memories WHERE content LIKE ? LIMIT ?",
                    (f"%{clean_query}%", limit),
                ).fetchall()
                return [
                    {
                        "id": r["id"],
                        "content": r["content"],
                        "category": r["category"],
                        "similarity": 0.5,
                        "created_at": r["created_at"],
                    }
                    for r in like_rows
                ]

    def forget(self, memory_id: int) -> bool:
        """Delete a memory from both structured and semantic stores and verify deletion."""
        with self._get_connection() as conn:
            cur1 = conn.execute("DELETE FROM structured_facts WHERE id = ?", (memory_id,))
            cur2 = conn.execute("DELETE FROM semantic_memories WHERE id = ?", (memory_id,))
            deleted = (cur1.rowcount > 0 or cur2.rowcount > 0)

        # Verify deletion
        with self._get_connection() as conn:
            rem1 = conn.execute("SELECT id FROM structured_facts WHERE id = ?", (memory_id,)).fetchone()
            rem2 = conn.execute("SELECT id FROM semantic_memories WHERE id = ?", (memory_id,)).fetchone()

        verified = (rem1 is None and rem2 is None)
        if deleted and verified:
            logger.info(f"Verified deletion of memory #{memory_id}.")
            return True
        else:
            logger.warning(f"Failed to find or delete memory #{memory_id}.")
            return False

    def list_all(self) -> list[dict[str, Any]]:
        """List all structured facts."""
        with self._get_connection() as conn:
            rows = conn.execute("SELECT id, category, fact, confidence, created_at FROM structured_facts").fetchall()
            return [
                {
                    "id": r["id"],
                    "category": r["category"],
                    "fact": r["fact"],
                    "confidence": r["confidence"],
                    "created_at": r["created_at"],
                }
                for r in rows
            ]

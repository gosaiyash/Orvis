"""SQLite store for RAG chunks: sqlite-vec (vec0) for vectors, FTS5 for keywords.

Vectors are also kept as float32 blobs in the chunks table, so search still works
(numpy cosine) when this Python's sqlite3 cannot load extensions, and the vec0 index
can be rebuilt from them.
"""

from __future__ import annotations

import functools
import re
import sqlite3
import threading
from pathlib import Path
from typing import Any

import numpy as np

from jarvis.core.logger import get_logger

logger = get_logger("jarvis.rag.store")

_warned_no_vec = False


class EmbedderMismatchError(RuntimeError):
    """The index was built with a different embedder (name or dimension)."""


def _load_sqlite_vec(conn: sqlite3.Connection) -> None:
    """Load the sqlite-vec extension into ``conn`` (raises if not possible)."""
    import sqlite_vec

    conn.enable_load_extension(True)
    try:
        sqlite_vec.load(conn)
    finally:
        conn.enable_load_extension(False)


def fts_query(text: str) -> str:
    """Build a safe FTS5 query: every term double-quoted (quotes escaped), joined with OR.

    Quoting makes FTS5 operators and punctuation in user text plain search terms.
    """
    terms = [t for t in text.split() if re.search(r"\w", t)]
    return " OR ".join('"' + t.replace('"', '""') + '"' for t in terms)


def _locked(method):
    """Serialize access: tools run in executor worker threads, so one connection is shared across threads."""

    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)

    return wrapper


def _blob(vector: list[float]) -> bytes:
    return np.asarray(vector, dtype=np.float32).tobytes()


class RagStore:
    def __init__(self, db_path: str | Path, *, use_vec: bool = True) -> None:
        global _warned_no_vec
        self.db_path = Path(db_path)
        if str(db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        # Shared across threads (tools run in worker threads); every public method holds self._lock.
        self.conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.vec_enabled = False
        if use_vec:
            try:
                _load_sqlite_vec(self.conn)
                self.vec_enabled = True
            except Exception as exc:  # no enable_load_extension, or the load failed
                if not _warned_no_vec:
                    logger.warning(
                        f"[RAG] sqlite-vec could not be loaded ({exc}); falling back to numpy cosine search."
                    )
                    _warned_no_vec = True
        self._create_schema()
        self._sync_vec_index()

    # ------------------------------------------------------------------ schema / meta
    def _create_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS files (
                path TEXT PRIMARY KEY, root TEXT NOT NULL, rel TEXT NOT NULL,
                mtime REAL NOT NULL, sha256 TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                path TEXT NOT NULL, root TEXT NOT NULL, rel TEXT NOT NULL,
                chunk_index INTEGER NOT NULL, text TEXT NOT NULL,
                mtime REAL NOT NULL, sha256 TEXT NOT NULL, embedding BLOB NOT NULL
            );
            CREATE INDEX IF NOT EXISTS chunks_path ON chunks(path);
            CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(text);
            """
        )
        self.conn.commit()

    @_locked
    def get_meta(self, key: str) -> str | None:
        row = self.conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return row["value"] if row else None

    def _set_meta(self, key: str, value: str) -> None:
        self.conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)", (key, value))

    @property
    def embedder_name(self) -> str | None:
        return self.get_meta("embedder")

    @property
    def dim(self) -> int | None:
        value = self.get_meta("dim")
        return int(value) if value else None

    @_locked
    def check_embedder(self, name: str, dim: int | None = None) -> None:
        """Raise EmbedderMismatchError if the index was built with another embedder or dimension."""
        stored = self.embedder_name
        if stored is not None and stored != name:
            raise EmbedderMismatchError(
                f"The document index was built with embedder '{stored}', but '{name}' is configured. "
                "Run: python main.py index --rebuild"
            )
        if dim is not None and self.dim is not None and self.dim != dim:
            raise EmbedderMismatchError(
                f"The document index has {self.dim}-dimensional vectors, but the embedder returned {dim}. "
                "Run: python main.py index --rebuild"
            )

    def _ensure_embedder(self, name: str, dim: int) -> None:
        self.check_embedder(name, dim)
        if self.embedder_name is None:
            self._set_meta("embedder", name)
            self._set_meta("dim", str(dim))
        if self.vec_enabled:
            self.conn.execute(
                f"CREATE VIRTUAL TABLE IF NOT EXISTS vec_chunks USING vec0(embedding float[{dim}] distance_metric=cosine)"
            )

    def _has_vec_table(self) -> bool:
        return self.conn.execute(
            "SELECT 1 FROM sqlite_master WHERE name = 'vec_chunks'"
        ).fetchone() is not None

    @_locked
    def _sync_vec_index(self) -> None:
        """Rebuild vec0 from stored blobs if it is missing rows (e.g. index built without sqlite-vec)."""
        if not self.vec_enabled or self.dim is None:
            return
        self.conn.execute(
            f"CREATE VIRTUAL TABLE IF NOT EXISTS vec_chunks USING vec0(embedding float[{self.dim}] distance_metric=cosine)"
        )
        n_chunks = self.conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        n_vec = self.conn.execute("SELECT COUNT(*) FROM vec_chunks").fetchone()[0]
        if n_chunks != n_vec:
            self.conn.execute("DELETE FROM vec_chunks")
            for row in self.conn.execute("SELECT id, embedding FROM chunks").fetchall():
                self.conn.execute("INSERT INTO vec_chunks(rowid, embedding) VALUES (?, ?)", (row["id"], row["embedding"]))
            self.conn.commit()

    @_locked
    def reset(self) -> None:
        """Delete everything (used by index --rebuild)."""
        if self._has_vec_table():
            self.conn.execute("DROP TABLE vec_chunks")
        self.conn.executescript("DELETE FROM chunks; DELETE FROM files; DELETE FROM meta; DELETE FROM chunks_fts;")
        self.conn.commit()

    # ------------------------------------------------------------------ files and chunks
    @_locked
    def file_sha(self, path: str) -> str | None:
        row = self.conn.execute("SELECT sha256 FROM files WHERE path = ?", (path,)).fetchone()
        return row["sha256"] if row else None

    @_locked
    def known_files(self) -> list[str]:
        return [r["path"] for r in self.conn.execute("SELECT path FROM files").fetchall()]

    @_locked
    def delete_file(self, path: str) -> None:
        ids = [r["id"] for r in self.conn.execute("SELECT id FROM chunks WHERE path = ?", (path,)).fetchall()]
        for chunk_id in ids:
            self.conn.execute("DELETE FROM chunks_fts WHERE rowid = ?", (chunk_id,))
            if self.vec_enabled and self._has_vec_table():
                self.conn.execute("DELETE FROM vec_chunks WHERE rowid = ?", (chunk_id,))
        self.conn.execute("DELETE FROM chunks WHERE path = ?", (path,))
        self.conn.execute("DELETE FROM files WHERE path = ?", (path,))
        self.conn.commit()

    @_locked
    def replace_file(
        self,
        *,
        path: str,
        root: str,
        rel: str,
        mtime: float,
        sha256: str,
        chunks: list[str],
        vectors: list[list[float]],
        embedder_name: str,
    ) -> None:
        """Replace all chunks of one file atomically."""
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length")
        self.delete_file(path)
        if vectors:
            self._ensure_embedder(embedder_name, len(vectors[0]))
        else:
            self.check_embedder(embedder_name)
        for index, (text, vector) in enumerate(zip(chunks, vectors)):
            blob = _blob(vector)
            cur = self.conn.execute(
                "INSERT INTO chunks(path, root, rel, chunk_index, text, mtime, sha256, embedding) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (path, root, rel, index, text, mtime, sha256, blob),
            )
            chunk_id = cur.lastrowid
            self.conn.execute("INSERT INTO chunks_fts(rowid, text) VALUES (?, ?)", (chunk_id, text))
            if self.vec_enabled:
                self.conn.execute("INSERT INTO vec_chunks(rowid, embedding) VALUES (?, ?)", (chunk_id, blob))
        self.conn.execute(
            "INSERT OR REPLACE INTO files(path, root, rel, mtime, sha256) VALUES (?, ?, ?, ?, ?)",
            (path, root, rel, mtime, sha256),
        )
        self.conn.commit()

    @_locked
    def count_chunks(self) -> int:
        return self.conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]

    @_locked
    def get_chunks(self, ids: list[int]) -> dict[int, dict[str, Any]]:
        if not ids:
            return {}
        marks = ",".join("?" for _ in ids)
        rows = self.conn.execute(
            f"SELECT id, path, root, rel, chunk_index, text FROM chunks WHERE id IN ({marks})", ids
        ).fetchall()
        return {r["id"]: dict(r) for r in rows}

    # ------------------------------------------------------------------ search
    @_locked
    def vector_search(self, query_vector: list[float], k: int) -> list[int]:
        """Chunk ids nearest to ``query_vector`` (cosine), best first."""
        if self.dim is None or k <= 0:
            return []
        if self.vec_enabled:
            import sqlite_vec

            rows = self.conn.execute(
                "SELECT rowid FROM vec_chunks WHERE embedding MATCH ? AND k = ? ORDER BY distance",
                (sqlite_vec.serialize_float32(query_vector), k),
            ).fetchall()
            return [r[0] for r in rows]
        rows = self.conn.execute("SELECT id, embedding FROM chunks").fetchall()
        if not rows:
            return []
        matrix = np.vstack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])
        q = np.asarray(query_vector, dtype=np.float32)
        norms = np.linalg.norm(matrix, axis=1) * (np.linalg.norm(q) or 1.0)
        sims = (matrix @ q) / np.where(norms == 0, 1.0, norms)
        order = np.argsort(-sims)[:k]
        return [int(rows[i]["id"]) for i in order]

    @_locked
    def keyword_search(self, query: str, k: int) -> list[int]:
        """Chunk ids ranked by BM25 for ``query`` (terms quoted, so user text cannot break FTS5)."""
        match = fts_query(query)
        if not match or k <= 0:
            return []
        rows = self.conn.execute(
            "SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY bm25(chunks_fts) LIMIT ?",
            (match, k),
        ).fetchall()
        return [r[0] for r in rows]

    @_locked
    def close(self) -> None:
        self.conn.close()

"""RagService: incremental indexing of the configured sources and hybrid search."""

from __future__ import annotations

import hashlib
import html
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from jarvis.core.config import RagConfig
from jarvis.core.logger import get_logger
from jarvis.core.security import PathValidator, SecurityViolationError
from jarvis.rag.embeddings import make_embedder
from jarvis.rag.loaders import SourceFile, Skip, discover_files, read_text
from jarvis.rag.retriever import HybridRetriever
from jarvis.rag.store import RagStore

logger = get_logger("jarvis.rag.service")

MAX_RESULT_CHARS = 1500


@dataclass
class IndexReport:
    indexed: int = 0
    unchanged: int = 0
    skipped: list[tuple[str, str]] = field(default_factory=list)
    removed: int = 0
    chunks: int = 0
    elapsed_seconds: float = 0.0


def wrap_document(source: str, text: str, limit: int = MAX_RESULT_CHARS) -> str:
    """Wrap retrieved text as untrusted <document> data, capped at ``limit`` characters of body."""
    body = text if len(text) <= limit else text[:limit].rstrip() + " ..."
    body = body.replace("</document", "&lt;/document")  # the content cannot close the tag early
    return f'<document source="{html.escape(source, quote=True)}">{body}</document>'


def make_splitter(cfg: RagConfig) -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(chunk_size=cfg.chunk_size, chunk_overlap=cfg.chunk_overlap)


class RagService:
    def __init__(
        self,
        cfg: RagConfig,
        allowed_roots: list[str | Path],
        *,
        embedder: Embeddings | None = None,
        store: RagStore | None = None,
    ) -> None:
        self.cfg = cfg
        self.allowed_roots = list(allowed_roots)
        self.embedder = embedder or make_embedder(cfg.embedder)
        self.embedder_name: str = getattr(self.embedder, "name", type(self.embedder).__name__)
        self.store = store or RagStore(cfg.db_path)
        self.splitter = make_splitter(cfg)
        self.retriever = HybridRetriever(
            store=self.store,
            embedder=self.embedder,
            embedder_name=self.embedder_name,
            top_k=cfg.top_k,
            candidate_k=cfg.candidate_k,
            rrf_k=cfg.rrf_k,
        )

    def _source_roots(self) -> list[Path]:
        validator = PathValidator(allowed_roots=self.allowed_roots)
        return [validator.validate_path(s) for s in self.cfg.sources]

    def index(self, *, rebuild: bool = False, path: str | Path | None = None) -> IndexReport:
        """Index the sources (or one folder inside them). Unchanged files are skipped by sha256."""
        started = time.perf_counter()
        report = IndexReport()
        sources = self._source_roots()

        if path is None:
            scan: list[tuple[Path, Path]] = [(root, root) for root in sources]
        else:
            target = Path(path).resolve()
            owner = next((r for r in sources if target == r or target.is_relative_to(r)), None)
            if owner is None:
                raise SecurityViolationError(
                    f"'{path}' is not inside a configured RAG source: {[str(s) for s in sources]}"
                )
            PathValidator(allowed_roots=self.allowed_roots).validate_path(target)
            scan = [(target, owner)]

        if rebuild:
            self.store.reset()
        self.store.check_embedder(self.embedder_name)

        seen: set[str] = set()
        for item in discover_files(
            scan, allowed_roots=self.allowed_roots, extensions=self.cfg.extensions, max_file_mb=self.cfg.max_file_mb
        ):
            if isinstance(item, Skip):
                report.skipped.append((str(item.path), item.reason))
                continue
            seen.add(str(item.path))
            self._index_file(item, report)

        scanned = [s for s, _ in scan]
        for known in self.store.known_files():
            known_path = Path(known)
            if known not in seen and any(known_path == d or known_path.is_relative_to(d) for d in scanned):
                self.store.delete_file(known)
                report.removed += 1

        report.chunks = self.store.count_chunks()
        report.elapsed_seconds = round(time.perf_counter() - started, 3)
        return report

    def _index_file(self, item: SourceFile, report: IndexReport) -> None:
        data = item.path.read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        if self.store.file_sha(str(item.path)) == sha:
            report.unchanged += 1
            return
        try:
            text = read_text(item.path)
        except Exception as exc:
            logger.warning(f"[RAG] Could not read '{item.path}': {exc}")
            report.skipped.append((str(item.path), f"unreadable: {exc}"))
            return
        chunks = [c for c in self.splitter.split_text(text) if c.strip()]
        vectors = self.embedder.embed_documents(chunks) if chunks else []
        self.store.replace_file(
            path=str(item.path),
            root=str(item.root),
            rel=item.rel,
            mtime=item.path.stat().st_mtime,
            sha256=sha,
            chunks=chunks,
            vectors=vectors,
            embedder_name=self.embedder_name,
        )
        report.indexed += 1

    def search(self, query: str, k: int | None = None) -> list[dict[str, Any]]:
        """Hybrid search. Each result: source (relative to its root), chunk, score, text (<document>-wrapped)."""
        docs = self.retriever.invoke(query, k=k or self.cfg.top_k)
        return [
            {
                "source": d.metadata["source"],
                "chunk": d.metadata["chunk"],
                "score": d.metadata["score"],
                "text": wrap_document(d.metadata["source"], d.page_content),
            }
            for d in docs
        ]

    def close(self) -> None:
        self.store.close()

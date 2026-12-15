"""Hybrid retrieval: vector top-k + BM25 top-k merged with reciprocal rank fusion."""

from __future__ import annotations

from typing import Any

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict

from jarvis.core.logger import get_logger
from jarvis.rag.embeddings import EmbedderError
from jarvis.rag.store import RagStore

logger = get_logger("jarvis.rag.retriever")


def rrf_fuse(rankings: list[list[int]], rrf_k: int) -> list[tuple[int, float]]:
    """Reciprocal rank fusion: score(d) = sum over lists of 1 / (rrf_k + rank), rank starting at 1."""
    scores: dict[int, float] = {}
    first_seen: dict[int, int] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (rrf_k + rank)
            first_seen.setdefault(doc_id, len(first_seen))
    # Ties keep the order in which documents were first seen.
    return sorted(scores.items(), key=lambda item: (-item[1], first_seen[item[0]]))


class HybridRetriever(BaseRetriever):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    store: RagStore
    embedder: Embeddings
    embedder_name: str
    top_k: int = 4
    candidate_k: int = 20
    rrf_k: int = 60

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun | None = None, **kwargs: Any
    ) -> list[Document]:
        if self.store.embedder_name is None:
            return []  # nothing indexed yet
        self.store.check_embedder(self.embedder_name)
        top_k = int(kwargs.get("k") or self.top_k)

        vector_ids: list[int] = []
        try:
            query_vector = self.embedder.embed_query(query)
            self.store.check_embedder(self.embedder_name, len(query_vector))
            vector_ids = self.store.vector_search(query_vector, self.candidate_k)
        except EmbedderError as exc:
            logger.warning(f"[RAG] Query embedding failed, using keyword search only: {exc}")
        keyword_ids = self.store.keyword_search(query, self.candidate_k)

        fused = rrf_fuse([vector_ids, keyword_ids], self.rrf_k)[:top_k]
        rows = self.store.get_chunks([doc_id for doc_id, _ in fused])
        docs: list[Document] = []
        for doc_id, score in fused:
            row = rows.get(doc_id)
            if row is None:
                continue
            docs.append(
                Document(
                    page_content=row["text"],
                    metadata={
                        "source": row["rel"],
                        "path": row["path"],
                        "chunk": row["chunk_index"],
                        "score": round(score, 6),
                        "chunk_id": doc_id,
                    },
                )
            )
        return docs

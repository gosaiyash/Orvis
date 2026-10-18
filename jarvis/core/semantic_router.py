"""Semantic Router and Top-k Tool Retrieval for Jarvis.

Features:
- Fast local semantic similarity matching using TF-IDF and cosine similarity.
- Top-k tool retrieval for ambiguous or natural language requests.
- Confidence thresholding for reliable tool selection without calling LLMs.
- Can be disabled cleanly via configuration without breaking the RuleRouter or AgentLoop.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from jarvis.core.logger import get_logger
from jarvis.core.registry import ToolRegistry, default_registry
from jarvis.core.schemas import ToolDefinition

logger = get_logger("jarvis.semantic_router")


class SemanticToolRetriever:
    """Retrieves top-k relevant tools using semantic similarity over tool descriptions and names."""

    def __init__(self, registry: ToolRegistry | None = None) -> None:
        self.registry = registry or default_registry
        self._vectorizer: TfidfVectorizer | None = None
        self._tool_names: list[str] = []
        self._tool_matrix: Any = None
        self._is_indexed = False

    def index_tools(self) -> None:
        """Build TF-IDF representations for all currently registered tools."""
        tools = self.registry.list_tools()
        if not tools:
            self._is_indexed = False
            return

        self._tool_names = [t.name for t in tools]
        # Build rich semantic representation: name + description + triggers
        descriptions = [
            f"{t.name} {t.description} {' '.join(t.triggers)}"
            for t in tools
        ]

        self._vectorizer = TfidfVectorizer(stop_words="english")
        self._tool_matrix = self._vectorizer.fit_transform(descriptions)
        self._is_indexed = True
        logger.debug(f"Indexed {len(tools)} tools in SemanticToolRetriever.")

    def retrieve_top_k(self, query: str, k: int = 5) -> list[tuple[ToolDefinition, float]]:
        """Retrieve top k tools matching query with cosine similarity scores.

        Args:
            query: User's query text.
            k: Maximum number of tools to return.
        """
        if not self._is_indexed or self._vectorizer is None or self._tool_matrix is None:
            self.index_tools()

        if not self._is_indexed:
            return []

        clean_query = query.strip()
        if not clean_query:
            return []

        try:
            query_vec = self._vectorizer.transform([clean_query])
            similarities = cosine_similarity(query_vec, self._tool_matrix).flatten()

            top_indices = np.argsort(similarities)[::-1][:k]
            results: list[tuple[ToolDefinition, float]] = []

            for idx in top_indices:
                score = float(similarities[idx])
                if score > 0.0:
                    tool_name = self._tool_names[idx]
                    tool_def = self.registry.get(tool_name)
                    if tool_def:
                        results.append((tool_def, round(score, 4)))

            return results
        except Exception as exc:
            logger.warning(f"Semantic tool retrieval error: {exc}")
            return []


class SemanticRouter:
    """Routes ambiguous queries to best-matching tools based on confidence threshold."""

    def __init__(
        self,
        retriever: SemanticToolRetriever | None = None,
        confidence_threshold: float = 0.25,
        enabled: bool = True,
    ) -> None:
        self.retriever = retriever or SemanticToolRetriever()
        self.confidence_threshold = confidence_threshold
        self.enabled = enabled

    def route(self, query: str) -> tuple[ToolDefinition | None, float]:
        """Attempt to route query semantically.

        Returns:
            Tuple of (ToolDefinition or None, confidence_score).
        """
        if not self.enabled:
            return None, 0.0

        matches = self.retriever.retrieve_top_k(query, k=1)
        if not matches:
            return None, 0.0

        best_tool, best_score = matches[0]
        if best_score >= self.confidence_threshold:
            logger.info(f"Semantic match: '{query}' -> '{best_tool.name}' (score={best_score:.3f})")
            return best_tool, best_score

        return None, best_score

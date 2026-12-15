"""Embedders implementing LangChain's Embeddings interface.

- OllamaEmbedder (default): POST {base_url}/api/embed, e.g. bge-m3 (multilingual).
- SentenceTransformerEmbedder: optional CPU model (``rag-local`` extra).
- HashEmbedder: deterministic, no downloads; for tests and offline evals only.

Every embedder exposes ``name`` (stored in the index meta table) and returns
L2-normalised vectors.
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import Any

import httpx
from langchain_core.embeddings import Embeddings

from jarvis.core.config import EmbedderConfig


def _normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    return [v / norm for v in vec] if norm > 0 else list(vec)


class EmbedderError(RuntimeError):
    """The embedding backend failed or is unreachable."""


class OllamaEmbedder(Embeddings):
    def __init__(self, model: str = "bge-m3", base_url: str = "http://127.0.0.1:11434",
                 timeout_seconds: float = 120.0, batch_size: int = 32) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.batch_size = batch_size

    @property
    def name(self) -> str:
        return f"ollama:{self.model}"

    def _embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        with httpx.Client(timeout=self.timeout_seconds) as client:
            for i in range(0, len(texts), self.batch_size):
                batch = texts[i:i + self.batch_size]
                try:
                    resp = client.post(f"{self.base_url}/api/embed", json={"model": self.model, "input": batch})
                    resp.raise_for_status()
                    vectors = resp.json()["embeddings"]
                except (httpx.HTTPError, KeyError, ValueError) as exc:
                    raise EmbedderError(f"Ollama embedding failed ({self.base_url}, model {self.model}): {exc}") from exc
                if len(vectors) != len(batch):
                    raise EmbedderError(f"Ollama returned {len(vectors)} embeddings for {len(batch)} inputs.")
                out.extend(_normalize([float(v) for v in vec]) for vec in vectors)
        return out

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(list(texts)) if texts else []

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text])[0]


class SentenceTransformerEmbedder(Embeddings):
    """CPU sentence-transformers model. e5 models get "query: " / "passage: " prefixes."""

    def __init__(self, model: str = "intfloat/multilingual-e5-small") -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # optional dependency
            raise EmbedderError(
                "sentence-transformers is not installed. Install the optional extra: pip install -e .[rag-local]"
            ) from exc
        self.model = model
        self._model: Any = SentenceTransformer(model, device="cpu")
        self._is_e5 = "e5" in model.lower()

    @property
    def name(self) -> str:
        return f"sentence_transformers:{self.model}"

    def _encode(self, texts: list[str]) -> list[list[float]]:
        vectors = self._model.encode(texts, normalize_embeddings=True)
        return [list(map(float, v)) for v in vectors]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        prefixed = [f"passage: {t}" for t in texts] if self._is_e5 else list(texts)
        return self._encode(prefixed) if prefixed else []

    def embed_query(self, text: str) -> list[float]:
        return self._encode([f"query: {text}" if self._is_e5 else text])[0]


_TOKEN = re.compile(r"\w+", re.UNICODE)


class HashEmbedder(Embeddings):
    """Deterministic bag-of-words hashing embedder (signed feature hashing). Tests only."""

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    @property
    def name(self) -> str:
        return f"hash:{self.dim}"

    def _vec(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for token in _TOKEN.findall(text.lower()):
            digest = hashlib.md5(token.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dim
            vec[idx] += 1.0 if digest[4] & 1 else -1.0
        return _normalize(vec)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


def make_embedder(cfg: EmbedderConfig) -> Embeddings:
    if cfg.provider == "ollama":
        return OllamaEmbedder(model=cfg.model, base_url=cfg.base_url)
    if cfg.provider == "sentence_transformers":
        return SentenceTransformerEmbedder(model=cfg.model)
    if cfg.provider == "hash":
        return HashEmbedder()
    raise ValueError(f"Unknown embedder provider '{cfg.provider}'")

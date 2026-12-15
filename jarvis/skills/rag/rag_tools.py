"""search_documents: hybrid search over the user's indexed notes and workspace files."""

from __future__ import annotations

from typing import Any

from jarvis.core.logger import get_logger
from jarvis.core.registry import tool

logger = get_logger("jarvis.rag_tools")

_service: Any = None
_config: Any = None


def configure_rag(cfg: Any) -> None:
    """Use this JarvisConfig (e.g. from --config) when the service is first built."""
    global _config, _service
    _config = cfg
    _service = None


def get_rag_service() -> Any:
    """Return the active RagService, building it from the configuration on first use."""
    global _service
    if _service is None:
        from jarvis.core.config import load_config
        from jarvis.rag.service import RagService

        cfg = _config or load_config()
        if not cfg.rag.enabled:
            raise RuntimeError("Document search is disabled (rag.enabled is false in settings.yaml).")
        _service = RagService(cfg.rag, cfg.security.allowed_fs_roots)
    return _service


def set_rag_service(service: Any) -> None:
    """Override the active RagService (for tests and for callers that build their own)."""
    global _service
    _service = service


@tool(
    description=(
        "Search the user's own indexed notes and workspace files and return the most relevant passages "
        "with their source file names. Use it only when the user asks about their notes, documents or "
        "files (for example 'from my notes...' or 'what does my plan say'); not for small talk or for "
        "facts the user just told you."
    ),
    risk="safe",
)
def search_documents(query: str, k: int = 4) -> list[dict[str, Any]]:
    """Hybrid (vector + keyword) search over indexed documents.

    Args:
        query: What to look for.
        k: Maximum number of passages to return (1-10).
    """
    k = max(1, min(int(k), 10))
    return get_rag_service().search(query, k=k)

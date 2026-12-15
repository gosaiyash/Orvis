"""Discover and read indexable files under the configured RAG sources.

Text files are read as UTF-8 (with replacement), PDFs with pypdf, and .docx by
reading word/document.xml from the zip. Prohibited names and extensions, files over
the size limit and anything resolving outside the allowed roots are skipped.
"""

from __future__ import annotations

import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator
from xml.etree import ElementTree

from jarvis.core.logger import get_logger
from jarvis.core.security import (
    _PROHIBITED_EXTENSIONS,
    _PROHIBITED_FILENAMES,
    PathValidator,
    SecurityViolationError,
)

logger = get_logger("jarvis.rag.loaders")

_W_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


@dataclass(frozen=True)
class SourceFile:
    """A file found under a source root."""

    path: Path        # resolved absolute path
    root: Path        # resolved source root it was found under
    rel: str          # path relative to its root, POSIX style

    @property
    def size_bytes(self) -> int:
        return self.path.stat().st_size


@dataclass
class Skip:
    path: Path
    reason: str


def is_prohibited(path: Path) -> bool:
    return path.name.lower() in _PROHIBITED_FILENAMES or path.suffix.lower() in _PROHIBITED_EXTENSIONS


def discover_files(
    roots: list[Path | tuple[Path, Path]],
    *,
    allowed_roots: list[str | Path],
    extensions: list[str],
    max_file_mb: float,
) -> Iterator[SourceFile | Skip]:
    """Yield SourceFile for every indexable file under ``roots`` and Skip for the rest.

    Each root is a directory, or a (directory to scan, source root) pair when scanning a
    sub-folder: ``rel`` is always relative to the source root.
    """
    validator = PathValidator(allowed_roots=list(allowed_roots))
    max_bytes = int(max_file_mb * 1024 * 1024)
    wanted = {e.lower() for e in extensions}
    for entry in roots:
        scan_dir, root = entry if isinstance(entry, tuple) else (entry, entry)
        scan_dir, root = Path(scan_dir).resolve(), Path(root).resolve()
        if not scan_dir.is_dir():
            continue
        for candidate in sorted(scan_dir.rglob("*")):
            if candidate.is_dir():
                continue
            if is_prohibited(candidate):
                yield Skip(candidate, "prohibited file name or extension")
                continue
            if candidate.suffix.lower() not in wanted:
                continue  # not a document type we index; not worth reporting
            try:
                resolved = validator.validate_path(candidate)  # rejects symlinks escaping the roots
            except SecurityViolationError:
                yield Skip(candidate, "resolves outside the allowed roots")
                continue
            if is_prohibited(resolved):
                yield Skip(candidate, "links to a prohibited file")
                continue
            try:
                size = resolved.stat().st_size
            except OSError as exc:
                yield Skip(candidate, f"cannot stat: {exc}")
                continue
            if size > max_bytes:
                yield Skip(candidate, f"larger than {max_file_mb} MB")
                continue
            yield SourceFile(path=resolved, root=root, rel=candidate.relative_to(root).as_posix())


def read_text(path: Path) -> str:
    """Extract text from a supported file. Raises on unreadable files."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        return "\n\n".join((page.extract_text() or "") for page in reader.pages)
    if suffix == ".docx":
        return _read_docx(path)
    return path.read_bytes().decode("utf-8", errors="replace")


def _read_docx(path: Path) -> str:
    with zipfile.ZipFile(path) as zf:
        xml_bytes = zf.read("word/document.xml")
    root = ElementTree.fromstring(xml_bytes)
    paragraphs = []
    for para in root.iter(f"{_W_NS}p"):
        texts = [node.text or "" for node in para.iter(f"{_W_NS}t")]
        paragraphs.append("".join(texts))
    return "\n".join(p for p in paragraphs if p.strip())

"""File management tools bounded strictly by filesystem roots and security controls.

Guards against path traversal, symlink escapes, prohibited file reads, and arbitrary deletion.
"""

from __future__ import annotations

import fnmatch
import os
import re
from pathlib import Path

from jarvis.core.logger import get_logger
from jarvis.core.registry import tool
from jarvis.core.security import PathValidator, SecurityViolationError

logger = get_logger("jarvis.file_tools")

# Block reading known sensitive files directly through read_file
_PROHIBITED_FILENAMES = {
    ".env",
    "id_rsa",
    "id_ed25519",
    "id_ecdsa",
    "id_dsa",
    "credentials.json",
    "service_account.json",
}

_PROHIBITED_EXTENSIONS = {
    ".pem",
    ".key",
    ".pfx",
    ".p12",
}


def _get_validator() -> PathValidator:
    """Return a PathValidator configured for the workspace and notes directories."""
    return PathValidator(
        allowed_roots=[
            Path("./workspace").resolve(),
            Path("./notes").resolve(),
        ]
    )


@tool(
    description="Search for files matching a wildcard pattern inside an allowed root directory.",
    risk="safe",
    triggers=[r"\bfind files?\b", r"\bsearch files?\b"],
)
def find_file(pattern: str = "*.*", root_dir: str = "./workspace") -> list[str]:
    """Search for files matching a glob/wildcard pattern.

    Args:
        pattern: Wildcard pattern (e.g. '*.txt', 'report*.*', default '*.*').
        root_dir: Target root directory within allowed roots.
    """
    validator = _get_validator()
    try:
        resolved_root = validator.validate_path(root_dir)
    except SecurityViolationError as err:
        return [f"Error: {err}"]

    if not resolved_root.is_dir():
        return [f"Error: Directory '{root_dir}' does not exist."]

    matches: list[str] = []
    clean_pattern = pattern.strip()
    try:
        for root, dirs, files in os.walk(resolved_root):
            for file in files:
                if fnmatch.fnmatch(file.lower(), clean_pattern.lower()):
                    full_p = Path(root) / file
                    try:
                        valid_p = validator.validate_path(full_p)
                        matches.append(str(valid_p.relative_to(resolved_root)))
                    except SecurityViolationError:
                        continue
    except Exception as exc:
        return [f"Error while searching: {exc}"]

    return sorted(matches)


@tool(
    description="Read text content from a file within an allowed root directory.",
    risk="safe",
    triggers=[r"\bread file\b", r"\bread contents?\b"],
)
def read_file(file_path: str, max_bytes: int = 1000000) -> str:
    """Read bounded content from an allowlisted file path.

    Args:
        file_path: Path to the file.
        max_bytes: Maximum number of bytes to read (default: 1 MB).
    """
    validator = _get_validator()
    try:
        resolved = validator.validate_path(file_path)
    except SecurityViolationError as err:
        return f"Error: {err}"

    if not resolved.is_file():
        return f"Error: File '{file_path}' does not exist or is not a regular file."

    # Guard against prohibited sensitive files
    if resolved.name.lower() in _PROHIBITED_FILENAMES or resolved.suffix.lower() in _PROHIBITED_EXTENSIONS:
        return f"Error: Reading sensitive credential file '{resolved.name}' is prohibited."

    try:
        file_size = resolved.stat().st_size
        if file_size > max_bytes:
            with open(resolved, "r", encoding="utf-8", errors="replace") as f:
                content = f.read(max_bytes)
            return (
                f"[Truncated: File size {file_size} bytes exceeds limit of {max_bytes} bytes]\n"
                f"{content}"
            )
        else:
            return resolved.read_text(encoding="utf-8", errors="replace")
    except Exception as exc:
        logger.error(f"Failed to read file '{file_path}': {exc}")
        return f"Error: Could not read file: {exc}"


def _get_notes_dir() -> Path:
    """Return notes directory path."""
    return Path("./notes").resolve()


@tool(
    description="Save a text note to the notes directory with a safe filename policy.",
    risk="sensitive",
    triggers=[r"\bwrite note\b", r"\btake a note\b", r"\bsave note\b"],
)
def write_note(title: str = "quick_note", content: str = "") -> str:
    """Write a note file to the designated notes directory.

    Args:
        title: Title of the note. Will be sanitized into a safe filename (default: 'quick_note').
        content: Text content of the note.
    """
    # Sanitize title: only allow alphanumeric, underscores, hyphens, and spaces
    safe_title = re.sub(r"[^\w\s-]", "", title).strip()
    safe_title = re.sub(r"[\s]+", "_", safe_title)
    if not safe_title:
        safe_title = "untitled_note"

    filename = f"{safe_title}.txt"
    notes_dir = _get_notes_dir()
    notes_dir.mkdir(parents=True, exist_ok=True)
    target_path = notes_dir / filename

    validator = _get_validator()
    try:
        resolved = validator.validate_path(target_path)
    except SecurityViolationError as err:
        return f"Error: {err}"

    try:
        resolved.write_text(content, encoding="utf-8")
        logger.info(f"Note written to '{resolved}'")
        return f"Note '{resolved.name}' saved successfully in notes directory."
    except Exception as exc:
        logger.error(f"Failed to write note: {exc}")
        return f"Error: Could not save note: {exc}"


@tool(
    description="List files and subdirectories inside an allowed directory.",
    risk="safe",
    triggers=[r"\blist folder\b", r"\blist directory\b", r"\blist files in\b"],
)
def list_folder(folder_path: str = "./workspace") -> list[str]:
    """List directory contents within allowed roots.

    Args:
        folder_path: Path to the directory to list.
    """
    validator = _get_validator()
    try:
        resolved = validator.validate_path(folder_path)
    except SecurityViolationError as err:
        return [f"Error: {err}"]

    if not resolved.is_dir():
        return [f"Error: Path '{folder_path}' is not a directory."]

    try:
        entries = []
        for item in resolved.iterdir():
            prefix = "[DIR] " if item.is_dir() else "[FILE] "
            entries.append(f"{prefix}{item.name}")
        return sorted(entries)
    except Exception as exc:
        logger.error(f"Failed to list folder '{folder_path}': {exc}")
        return [f"Error: Could not list folder: {exc}"]

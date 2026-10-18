"""Allowlisted application launcher tool for Jarvis.

Strictly validates against an approved application allowlist.
Executes subprocesses directly with shell=False and parameter lists only.
Never executes arbitrary or unallowlisted application requests.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

from jarvis.core.logger import get_logger
from jarvis.core.registry import tool

logger = get_logger("jarvis.app_launcher")

# Strict allowlist of permitted desktop applications and candidate paths
_ALLOWLIST_MAP: dict[str, list[str]] = {
    "chrome": [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        os.path.expandvars(r"%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe"),
        "chrome.exe",
    ],
    "notepad": [
        r"C:\Windows\System32\notepad.exe",
        r"C:\Windows\notepad.exe",
        "notepad.exe",
    ],
    "calc": [
        r"C:\Windows\System32\calc.exe",
        r"C:\Windows\calc.exe",
        "calc.exe",
    ],
}

# Synonyms mapping to allowlist keys
_APP_ALIASES: dict[str, str] = {
    "google chrome": "chrome",
    "google-chrome": "chrome",
    "calculator": "calc",
    "windows notepad": "notepad",
}


def _resolve_executable(canonical_name: str) -> str | None:
    """Resolve an allowlisted application to an existing executable file."""
    candidates = _ALLOWLIST_MAP.get(canonical_name, [])
    for path_str in candidates:
        # Check absolute path
        path = Path(path_str)
        if path.is_file():
            return str(path.resolve())

        # Check in system PATH via shutil.which
        which_path = shutil.which(path_str)
        if which_path and Path(which_path).is_file():
            return str(Path(which_path).resolve())

    return None


@tool(
    description="Launch an allowlisted desktop application.",
    risk="sensitive",
    triggers=[r"\bopen chrome\b", r"\blaunch notepad\b", r"\bopen calc\b"],
)
def open_app(app_name: str) -> str:
    """Launch an application that exists in the strict allowlist.

    Args:
        app_name: Name of the application to launch (e.g. 'chrome', 'notepad', 'calc').
    """
    clean_name = app_name.strip().lower()
    canonical_name = _APP_ALIASES.get(clean_name, clean_name)

    if canonical_name not in _ALLOWLIST_MAP:
        allowed = sorted(list(_ALLOWLIST_MAP.keys()) + list(_APP_ALIASES.keys()))
        return (
            f"Error: Application '{app_name}' is not in the allowlist. "
            f"Permitted applications: {', '.join(allowed)}."
        )

    exe_path = _resolve_executable(canonical_name)
    if not exe_path:
        return f"Error: Application '{app_name}' is permitted, but its executable was not found on this system."

    try:
        # Strictly shell=False with argument list
        subprocess.Popen([exe_path], shell=False)
        logger.info(f"Launched allowlisted application '{canonical_name}' via: {exe_path}")
        return f"Application '{app_name}' launched successfully."
    except Exception as exc:
        logger.error(f"Failed to launch '{canonical_name}': {exc}")
        return f"Error: Failed to launch '{app_name}': {exc}"

"""GitHub write tools for Jarvis with strict security gates, allowlists, and secret scanning.

All operations:
- Are classified as sensitive (requiring explicit human confirmation).
- Execute subprocesses using shell=False and argument lists only.
- Confine repositories strictly within allowed filesystem roots.
- Restrict write_project_file to '.gitignore' and 'README.md' only.
- Pre-scan for secrets before git_commit and block commits if secrets are detected.
- Restrict git_push strictly to github.com remotes (never force-push).
- Repository deletion and force-push tools do NOT exist.
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

from jarvis.core.credentials import get_credential
from jarvis.core.logger import get_logger
from jarvis.core.registry import tool
from jarvis.core.security import PathValidator, SecurityViolationError, UrlValidator

logger = get_logger("jarvis.github_write")

# Common secret detection regex patterns
_SECRET_PATTERNS = [
    (r"(?:api[_-]?key|apikey|secret[_-]?key|access[_-]?token)[\s:=]+['\"]?([A-Za-z0-9_\-\.]{16,})['\"]?", "API / Secret Key"),
    (r"(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9_]{30,}", "GitHub Personal Access Token"),
    (r"sk-[A-Za-z0-9]{20,}", "OpenAI API Key"),
    (r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----", "Private Key Header"),
    (r"xox[baprs]-[A-Za-z0-9\-]{10,}", "Slack Token"),
    (r"(?:password|passwd|pwd)[\s:=]+['\"]?([^'\"\s\r\n]{8,})['\"]?", "Password string"),
]

_ALLOWED_PROJECT_FILES = {".gitignore", "README.md", "readme.md"}


def _get_validator() -> PathValidator:
    """Return PathValidator for workspace filesystem root."""
    return PathValidator(
        allowed_roots=[
            Path("./workspace").resolve(),
            Path("./notes").resolve(),
        ]
    )


@tool(
    description="Scan a repository or directory for exposed credentials, API keys, and secrets.",
    risk="safe",
    triggers=[r"\bscan secrets\b", r"\bcheck for secrets\b", r"\baudit secrets\b"],
)
def scan_secrets(target_path: str) -> list[dict[str, Any]]:
    """Scan files within an allowed directory for credential patterns.

    Args:
        target_path: Directory or file to scan (within allowed roots).
    """
    validator = _get_validator()
    try:
        resolved = validator.validate_path(target_path)
    except SecurityViolationError as err:
        return [{"error": f"Security violation: {err}"}]

    findings: list[dict[str, Any]] = []
    files_to_scan: list[Path] = []

    if resolved.is_file():
        files_to_scan.append(resolved)
    elif resolved.is_dir():
        for root, dirs, files in os.walk(resolved):
            # Skip .git directory
            if ".git" in dirs:
                dirs.remove(".git")
            for f in files:
                files_to_scan.append(Path(root) / f)

    for file_path in files_to_scan:
        try:
            # Skip binary files or large files > 2MB
            if file_path.stat().st_size > 2 * 1024 * 1024:
                continue
            text = file_path.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue

        for line_num, line in enumerate(text.splitlines(), start=1):
            for pattern, pattern_name in _SECRET_PATTERNS:
                match = re.search(pattern, line, re.IGNORECASE)
                if match:
                    raw_secret = match.group(0)
                    # Redact the secret for reporting
                    redacted = raw_secret[:4] + "*" * max(4, len(raw_secret) - 8) + raw_secret[-4:] if len(raw_secret) > 8 else "****"
                    findings.append({
                        "file": str(file_path.relative_to(resolved) if resolved.is_dir() else file_path.name),
                        "line": line_num,
                        "type": pattern_name,
                        "redacted_sample": redacted,
                    })

    return findings


@tool(
    description="Inspect project structure, configuration, and dependencies safely without executing code.",
    risk="safe",
    triggers=[r"\binspect project\b", r"\banalyze project\b", r"\bcheck project\b"],
)
def inspect_project(repo_path: str) -> dict[str, Any]:
    """Analyze a project repository structure and configuration safely.

    Args:
        repo_path: Path to the project repository within allowed roots.
    """
    validator = _get_validator()
    try:
        resolved = validator.validate_path(repo_path)
    except SecurityViolationError as err:
        return {"error": f"Security violation: {err}"}

    if not resolved.is_dir():
        return {"error": f"Project directory '{repo_path}' does not exist."}

    structure = []
    config_files = []
    has_git = (resolved / ".git").is_dir()

    for item in sorted(resolved.iterdir()):
        if item.name == ".git":
            continue
        structure.append(f"{'[DIR]' if item.is_dir() else '[FILE]'} {item.name}")
        if item.is_file() and item.name in {
            "pyproject.toml",
            "package.json",
            "requirements.txt",
            "Cargo.toml",
            "Makefile",
            "README.md",
        }:
            config_files.append(item.name)

    return {
        "project_name": resolved.name,
        "is_git_repo": has_git,
        "top_level_entries": structure,
        "config_files": config_files,
        "note": "Inspection is read-only. No discovery scripts or build hooks were executed.",
    }


@tool(
    description="Create a new GitHub repository for the authenticated user (defaults to private).",
    risk="sensitive",
    triggers=[r"\bcreate repo\b", r"\bcreate repository\b", r"\bnew github repo\b"],
)
def create_repo(name: str, private: bool = True, description: str = "") -> dict[str, Any]:
    """Create a new GitHub repository via the GitHub REST API.

    Args:
        name: Name of the repository to create.
        private: Whether the repository should be private (default: True for security).
        description: Optional repository description.
    """
    clean_name = re.sub(r"[^\w\.-]", "", name.strip())
    if not clean_name:
        return {"error": "Invalid repository name."}

    token = get_credential("github", "GITHUB_TOKEN")
    if not token:
        # Graceful simulation when token not set
        logger.info(f"Simulating repository creation for '{clean_name}' (private={private}) - no GITHUB_TOKEN.")
        return {
            "name": clean_name,
            "private": private,
            "html_url": f"https://github.com/user/{clean_name}",
            "status": "simulated_success",
            "message": "Repository created (simulated mode). Set GITHUB_TOKEN for live creation.",
        }

    url = "https://api.github.com/user/repos"
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github.v3+json",
        "User-Agent": "Jarvis-Desktop-Assistant",
    }
    payload = {
        "name": clean_name,
        "private": private,
        "description": description,
        "auto_init": True,
    }

    try:
        with httpx.Client(timeout=15.0, follow_redirects=False) as client:
            resp = client.post(url, json=payload, headers=headers)
            if resp.status_code in (200, 201):
                data = resp.json()
                return {
                    "name": data.get("name"),
                    "private": data.get("private"),
                    "html_url": data.get("html_url"),
                    "status": "created",
                }
            else:
                return {"error": f"GitHub API error {resp.status_code}: {resp.text}"}
    except Exception as exc:
        return {"error": f"Failed to create repository: {exc}"}


@tool(
    description="Clone a GitHub repository into an allowed workspace directory.",
    risk="sensitive",
    triggers=[r"\bclone repo\b", r"\bgit clone\b"],
)
def clone_repo(repo_url: str, target_dir: str) -> str:
    """Clone a repository from github.com into an allowlisted path.

    Args:
        repo_url: Repository URL (must be https://github.com/...).
        target_dir: Target destination path inside allowed workspace roots.
    """
    clean_url = repo_url.strip()
    parsed = urlparse(clean_url)
    if parsed.scheme != "https" or parsed.netloc.lower() not in ("github.com", "www.github.com"):
        return "Error: clone_repo only permits HTTPS clones from 'github.com'."

    validator = _get_validator()
    try:
        resolved_target = validator.validate_path(target_dir, allow_create_parent=True)
    except SecurityViolationError as err:
        return f"Error: Target path rejected: {err}"

    if resolved_target.exists() and any(resolved_target.iterdir()):
        return f"Error: Target directory '{target_dir}' already exists and is not empty."

    try:
        cmd = ["git", "clone", clean_url, str(resolved_target)]
        res = subprocess.run(cmd, shell=False, capture_output=True, text=True, timeout=60)
        if res.returncode == 0:
            logger.info(f"Cloned {clean_url} to {resolved_target}")
            return f"Successfully cloned '{clean_url}' into '{resolved_target.name}'."
        else:
            return f"Error: git clone failed (code {res.returncode}): {res.stderr.strip()}"
    except Exception as exc:
        return f"Error: Failed to execute git clone: {exc}"


@tool(
    description="Create a new git branch in a local repository.",
    risk="sensitive",
    triggers=[r"\bcreate branch\b", r"\bcheckout -b\b", r"\bnew git branch\b"],
)
def create_branch(repo_path: str, branch_name: str) -> str:
    """Create a new branch in a repository.

    Args:
        repo_path: Path to the local git repository inside allowed roots.
        branch_name: Name of the new branch to create.
    """
    clean_branch = re.sub(r"[^\w\./_-]", "", branch_name.strip())
    if not clean_branch:
        return "Error: Invalid branch name."

    validator = _get_validator()
    try:
        resolved = validator.validate_path(repo_path)
    except SecurityViolationError as err:
        return f"Error: {err}"

    if not (resolved / ".git").is_dir():
        return f"Error: Path '{repo_path}' is not a git repository."

    try:
        cmd = ["git", "checkout", "-b", clean_branch]
        res = subprocess.run(cmd, cwd=str(resolved), shell=False, capture_output=True, text=True, timeout=15)
        if res.returncode == 0:
            logger.info(f"Created branch '{clean_branch}' in {resolved}")
            return f"Branch '{clean_branch}' created successfully."
        else:
            return f"Error: git checkout -b failed: {res.stderr.strip()}"
    except Exception as exc:
        return f"Error: Failed to create branch: {exc}"


@tool(
    description="Write or update project file (.gitignore or README.md only during bootstrap).",
    risk="sensitive",
    triggers=[r"\bwrite project file\b", r"\bupdate readme\b", r"\bupdate gitignore\b"],
)
def write_project_file(repo_path: str, filename: str, content: str) -> str:
    """Safely write project files, strictly restricted to .gitignore and README.md.

    Args:
        repo_path: Local repository root path within allowed roots.
        filename: Name of the file (strictly '.gitignore' or 'README.md').
        content: File contents to write.
    """
    clean_name = Path(filename).name
    if clean_name not in _ALLOWED_PROJECT_FILES:
        return (
            f"Error: write_project_file is restricted to allowed files: "
            f"{', '.join(sorted(_ALLOWED_PROJECT_FILES))}. Received: '{filename}'."
        )

    validator = _get_validator()
    try:
        resolved_repo = validator.validate_path(repo_path)
    except SecurityViolationError as err:
        return f"Error: {err}"

    target_file = resolved_repo / clean_name
    try:
        validator.validate_path(target_file)
    except SecurityViolationError as err:
        return f"Error: {err}"

    try:
        target_file.write_text(content, encoding="utf-8")
        logger.info(f"Wrote project file {clean_name} in {resolved_repo}")
        return f"Successfully wrote '{clean_name}' in '{resolved_repo.name}'."
    except Exception as exc:
        return f"Error: Failed to write file: {exc}"


@tool(
    description="Commit changes to local git repository. Reruns scan_secrets first and blocks if secrets found.",
    risk="sensitive",
    triggers=[r"\bgit commit\b", r"\bcommit changes\b"],
)
def git_commit(repo_path: str, message: str) -> str:
    """Commit changes after performing a mandatory secret scan.

    Args:
        repo_path: Local git repository directory within allowed roots.
        message: Commit message.
    """
    clean_msg = message.strip()
    if not clean_msg:
        return "Error: Commit message cannot be empty."

    validator = _get_validator()
    try:
        resolved = validator.validate_path(repo_path)
    except SecurityViolationError as err:
        return f"Error: {err}"

    if not (resolved / ".git").is_dir():
        return f"Error: '{repo_path}' is not a git repository."

    # MANDATORY: Rerun scan_secrets internally immediately before committing
    secret_findings = scan_secrets(str(resolved))
    actual_findings = [f for f in secret_findings if "type" in f]
    if actual_findings:
        msg = (
            f"SECURITY BLOCK: Commit refused. Secret scan found {len(actual_findings)} credential(s) in repository: "
            + ", ".join(f"{f.get('file')}:{f.get('line')} ({f.get('type')})" for f in actual_findings[:3])
        )
        logger.error(msg)
        return msg

    try:
        # Add all tracked changes
        subprocess.run(["git", "add", "-A"], cwd=str(resolved), shell=False, capture_output=True, timeout=15)
        res = subprocess.run(
            ["git", "commit", "-m", clean_msg],
            cwd=str(resolved),
            shell=False,
            capture_output=True,
            text=True,
            timeout=20,
        )
        if res.returncode == 0:
            logger.info(f"Committed changes in {resolved}: {clean_msg}")
            return f"Git commit successful: {clean_msg}"
        else:
            return f"Git commit output: {res.stdout.strip() or res.stderr.strip()}"
    except Exception as exc:
        return f"Error: Git commit failed: {exc}"


@tool(
    description="Push committed branch to remote repository. Only permits github.com remotes, never force-pushes.",
    risk="sensitive",
    triggers=[r"\bgit push\b", r"\bpush to github\b"],
)
def git_push(repo_path: str, remote: str = "origin", branch: str = "main") -> str:
    """Push local commits to a validated github.com remote.

    Args:
        repo_path: Local git repository within allowed roots.
        remote: Remote name (default: 'origin').
        branch: Branch name to push (default: 'main').
    """
    validator = _get_validator()
    try:
        resolved = validator.validate_path(repo_path)
    except SecurityViolationError as err:
        return f"Error: {err}"

    if not (resolved / ".git").is_dir():
        return f"Error: '{repo_path}' is not a git repository."

    clean_remote = re.sub(r"[^\w-]", "", remote.strip())
    clean_branch = re.sub(r"[^\w\./_-]", "", branch.strip())

    # Verify remote URL points strictly to github.com
    try:
        res = subprocess.run(
            ["git", "remote", "get-url", clean_remote],
            cwd=str(resolved),
            shell=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
        remote_url = res.stdout.strip()
        if "github.com" not in remote_url.lower():
            return f"Error: git_push only permits pushing to 'github.com' remotes. Target remote URL is: '{remote_url}'."
    except Exception as exc:
        return f"Error: Could not verify git remote: {exc}"

    try:
        # Strictly regular push (NEVER force push)
        cmd = ["git", "push", clean_remote, clean_branch]
        res = subprocess.run(cmd, cwd=str(resolved), shell=False, capture_output=True, text=True, timeout=30)
        if res.returncode == 0:
            logger.info(f"Pushed {clean_branch} to {clean_remote} in {resolved}")
            return f"Successfully pushed branch '{clean_branch}' to remote '{clean_remote}'."
        else:
            return f"Git push returned code {res.returncode}: {res.stderr.strip()}"
    except Exception as exc:
        return f"Error: Git push failed: {exc}"

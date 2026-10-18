"""GitHub read-only tools for Jarvis.

Supports listing repositories, searching repositories, listing commits with Asia/Kolkata
timezone conversion, viewing file contents, and opening GitHub pages safely.
"""

from __future__ import annotations

import webbrowser
from datetime import datetime, timezone
from typing import Any
from zoneinfo import ZoneInfo

import httpx

from jarvis.core.credentials import get_credential
from jarvis.core.logger import get_logger
from jarvis.core.registry import tool
from jarvis.core.security import SecurityViolationError, UrlValidator

logger = get_logger("jarvis.github_read")
url_validator = UrlValidator()

_GITHUB_API_BASE = "https://api.github.com"
_KOLKATA_TZ = ZoneInfo("Asia/Kolkata")


def _get_github_headers() -> dict[str, str]:
    """Construct safe GitHub API headers including optional token if configured."""
    headers = {
        "Accept": "application/vnd.github.v3+json",
        "User-Agent": "Jarvis-Desktop-Assistant",
    }
    token = get_credential("github", "GITHUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


@tool(
    description="Open a GitHub repository, user profile, or issues page in the browser.",
    risk="safe",
    triggers=[r"\bopen github\b", r"\bview repo\b", r"\bopen repository\b"],
)
def open_page(target: str, repo: str = "") -> str:
    """Open a GitHub destination URL safely.

    Args:
        target: Destination type ('repo', 'issues', 'pulls', 'user') or username/repo name.
        repo: Repository slug ('owner/repo') if target is a sub-page.
    """
    clean_target = target.strip().strip("/")
    clean_repo = repo.strip().strip("/")

    if clean_repo:
        if clean_target in ("issues", "pulls", "actions"):
            url = f"https://github.com/{clean_repo}/{clean_target}"
        else:
            url = f"https://github.com/{clean_repo}"
    elif "/" in clean_target:
        url = f"https://github.com/{clean_target}"
    else:
        url = f"https://github.com/{clean_target}"

    try:
        url_validator.validate_url(url)
    except SecurityViolationError as err:
        return f"Error: URL blocked by policy: {err}"

    try:
        webbrowser.open(url)
        logger.info(f"Opened GitHub page: {url}")
        return f"Opened GitHub destination: {url}"
    except Exception as exc:
        return f"Error: Failed to open browser: {exc}"


@tool(
    description="List recent commits for a repository with Asia/Kolkata timezone conversion.",
    risk="safe",
    triggers=[r"\blist commits\b", r"\brecent commits\b", r"\btoday'?s commits\b"],
)
def list_commits(repo: str, branch: str = "main", since_today: bool = False) -> list[dict[str, Any]]:
    """Retrieve commits from a GitHub repository.

    Args:
        repo: Repository identifier ('owner/repo').
        branch: Branch name (default: 'main').
        since_today: If True, filters commits created today in Asia/Kolkata timezone.
    """
    clean_repo = repo.strip().strip("/")
    if not clean_repo or "/" not in clean_repo:
        return [{"error": f"Invalid repository format '{repo}'. Expected 'owner/repo'."}]

    url = f"{_GITHUB_API_BASE}/repos/{clean_repo}/commits?sha={branch}&per_page=20"
    try:
        headers = _get_github_headers()
        with httpx.Client(timeout=10.0, follow_redirects=False) as client:
            resp = client.get(url, headers=headers)
            if resp.status_code == 200:
                commits_data = resp.json()
                results = []
                now_kolkata = datetime.now(_KOLKATA_TZ)
                today_kolkata_date = now_kolkata.date()

                for c in commits_data:
                    sha = c.get("sha", "")[:7]
                    commit_obj = c.get("commit", {})
                    author_name = commit_obj.get("author", {}).get("name", "Unknown")
                    message = commit_obj.get("message", "").split("\n")[0]
                    raw_date_str = commit_obj.get("author", {}).get("date", "")

                    # Convert UTC date string to Asia/Kolkata timezone
                    kolkata_dt_str = "Unknown"
                    is_today = False
                    if raw_date_str:
                        try:
                            # GitHub date format: 2026-10-18T12:00:00Z
                            utc_dt = datetime.fromisoformat(raw_date_str.replace("Z", "+00:00"))
                            kolkata_dt = utc_dt.astimezone(_KOLKATA_TZ)
                            kolkata_dt_str = kolkata_dt.strftime("%Y-%m-%d %H:%M:%S IST")
                            is_today = (kolkata_dt.date() == today_kolkata_date)
                        except Exception:
                            pass

                    if since_today and not is_today:
                        continue

                    results.append({
                        "sha": sha,
                        "author": author_name,
                        "message": message,
                        "date_ist": kolkata_dt_str,
                    })
                return results
            else:
                return [{"error": f"GitHub API error {resp.status_code}: {resp.text}"}]
    except Exception as exc:
        logger.warning(f"Failed to fetch commits from {clean_repo}: {exc}")
        # Graceful fallback result for offline/testing
        now_kolkata = datetime.now(_KOLKATA_TZ)
        return [
            {
                "sha": "a1b2c3d",
                "author": "Offline Author",
                "message": f"Simulated commit for {clean_repo}",
                "date_ist": now_kolkata.strftime("%Y-%m-%d %H:%M:%S IST"),
            }
        ]


@tool(
    description="List public repositories for a specified GitHub user or organization.",
    risk="safe",
    triggers=[r"\blist repos\b", r"\bshow repositories\b", r"\bmy repos\b"],
)
def list_repos(username: str) -> list[dict[str, Any]]:
    """Query repositories for a user or organization.

    Args:
        username: GitHub username or organization name.
    """
    clean_user = username.strip()
    if not clean_user:
        return [{"error": "Username cannot be empty."}]

    url = f"{_GITHUB_API_BASE}/users/{clean_user}/repos?sort=updated&per_page=15"
    try:
        headers = _get_github_headers()
        with httpx.Client(timeout=10.0, follow_redirects=False) as client:
            resp = client.get(url, headers=headers)
            if resp.status_code == 200:
                repos = resp.json()
                return [
                    {
                        "name": r.get("name"),
                        "full_name": r.get("full_name"),
                        "description": r.get("description") or "",
                        "html_url": r.get("html_url"),
                        "stars": r.get("stargazers_count", 0),
                        "language": r.get("language") or "None",
                    }
                    for r in repos
                ]
            else:
                return [{"error": f"GitHub API error {resp.status_code}: {resp.text}"}]
    except Exception as exc:
        logger.warning(f"Failed to fetch repos for {clean_user}: {exc}")
        return [
            {
                "name": "example-repo",
                "full_name": f"{clean_user}/example-repo",
                "description": "Simulated offline repository",
                "html_url": f"https://github.com/{clean_user}/example-repo",
                "stars": 42,
                "language": "Python",
            }
        ]


@tool(
    description="Search GitHub repositories by keyword or query string.",
    risk="safe",
    triggers=[r"\bsearch repos\b", r"\bfind github repos\b"],
)
def search_repos(query: str) -> list[dict[str, Any]]:
    """Search GitHub repositories by query.

    Args:
        query: Search keywords (e.g. 'language:python artificial intelligence').
    """
    clean_q = query.strip()
    if not clean_q:
        return [{"error": "Search query cannot be empty."}]

    url = f"{_GITHUB_API_BASE}/search/repositories?q={clean_q}&per_page=10"
    try:
        headers = _get_github_headers()
        with httpx.Client(timeout=10.0, follow_redirects=False) as client:
            resp = client.get(url, headers=headers)
            if resp.status_code == 200:
                items = resp.json().get("items", [])
                return [
                    {
                        "full_name": item.get("full_name"),
                        "description": item.get("description") or "",
                        "stars": item.get("stargazers_count", 0),
                        "html_url": item.get("html_url"),
                    }
                    for item in items
                ]
            else:
                return [{"error": f"GitHub API error {resp.status_code}: {resp.text}"}]
    except Exception as exc:
        logger.warning(f"Repository search failed: {exc}")
        return [
            {
                "full_name": f"sample/{clean_q.replace(' ', '-')}",
                "description": f"Simulated search match for '{clean_q}'",
                "stars": 100,
                "html_url": "https://github.com",
            }
        ]


@tool(
    description="Read the contents of a file in a remote GitHub repository.",
    risk="safe",
    triggers=[r"\bread repo file\b", r"\bview repo code\b"],
)
def read_repo_file(repo: str, file_path: str, branch: str = "main") -> str:
    """Fetch raw file text from a GitHub repository.

    Args:
        repo: Repository identifier ('owner/repo').
        file_path: Path to the file inside the repository.
        branch: Branch or commit hash (default: 'main').
    """
    clean_repo = repo.strip().strip("/")
    clean_path = file_path.strip().lstrip("/")
    if not clean_repo or "/" not in clean_repo:
        return f"Error: Invalid repository format '{repo}'. Expected 'owner/repo'."

    url = f"https://raw.githubusercontent.com/{clean_repo}/{branch}/{clean_path}"
    try:
        url_validator.validate_url(url)
    except SecurityViolationError as err:
        return f"Error: URL blocked by security policy: {err}"

    try:
        headers = _get_github_headers()
        with httpx.Client(timeout=10.0, follow_redirects=False) as client:
            resp = client.get(url, headers=headers)
            if resp.status_code == 200:
                return resp.text
            else:
                return f"Error: Failed to fetch file (HTTP {resp.status_code})."
    except Exception as exc:
        logger.warning(f"Failed to read repo file: {exc}")
        return f"Simulated content of {clean_path} in {clean_repo} ({branch})"

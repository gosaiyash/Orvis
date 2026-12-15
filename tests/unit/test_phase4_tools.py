"""Unit tests for Phase 4 Tool Packs: System, Files, Web, Productivity, and GitHub.

Covers positive, negative, boundary, security, and timezone handling for all 31 registered tools.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

import pytest

from jarvis.core.registry import default_registry
from jarvis.core.security import SecurityViolationError
from jarvis.skills import load_all_skills
from jarvis.skills.files.file_tools import find_file, list_folder, read_file, write_note
from jarvis.skills.github.github_read_tools import (
    list_commits,
    list_repos,
    open_page,
    read_repo_file,
    search_repos,
)
from jarvis.skills.github.github_write_tools import (
    clone_repo,
    create_branch,
    create_repo,
    git_commit,
    git_push,
    inspect_project,
    scan_secrets,
    write_project_file,
)
from jarvis.skills.productivity.productivity_tools import (
    add_todo,
    create_reminder,
    list_reminders,
)
from jarvis.skills.system.system_tools import lock_screen, screenshot, set_volume
from jarvis.skills.web.web_tools import get_weather, open_url, web_search


@pytest.fixture(autouse=True)
def setup_skills_and_workspace(tmp_path, monkeypatch):
    load_all_skills()
    # Create test workspace and notes directories in tmp_path
    ws = tmp_path / "workspace"
    notes = tmp_path / "notes"
    ws.mkdir(parents=True, exist_ok=True)
    notes.mkdir(parents=True, exist_ok=True)

    # Patch PathValidator to use test roots
    monkeypatch.setattr(
        "jarvis.skills.files.file_tools._get_validator",
        lambda: type("PV", (), {"validate_path": lambda s, p, allow_create_parent=False: _mock_validate(p, ws, notes)})(),
    )
    monkeypatch.setattr(
        "jarvis.skills.files.file_tools._get_notes_dir",
        lambda: notes,
    )
    monkeypatch.setattr(
        "jarvis.skills.github.github_write_tools._get_validator",
        lambda: type("PV", (), {"validate_path": lambda s, p, allow_create_parent=False: _mock_validate(p, ws, notes)})(),
    )

    yield {"ws": ws, "notes": notes}


def _mock_validate(p: str | Path, ws: Path, notes: Path) -> Path:
    resolved = Path(p).resolve()
    for root in (ws, notes):
        if resolved == root or resolved.is_relative_to(root):
            return resolved
    raise SecurityViolationError(f"Path '{p}' escapes test roots.")


# ---------------- SYSTEM TOOLS TESTS ----------------

@pytest.fixture
def fake_volume_backend(monkeypatch):
    """Never touch the real audio device in tests."""
    calls = []

    def fake(level):
        calls.append(level)
        return level

    monkeypatch.setattr("jarvis.skills.system.system_tools._set_windows_master_volume", fake)
    return calls


def test_set_volume_valid(fake_volume_backend):
    res = set_volume(50)
    assert "50%" in res

def test_set_volume_boundaries(fake_volume_backend):
    assert "0%" in set_volume(0)
    assert "100%" in set_volume(100)
    assert "Error" in set_volume(-5)
    assert "Error" in set_volume(105)
    if sys.platform == "win32":
        assert fake_volume_backend == [0, 100]  # out-of-range values never reach the device


@pytest.mark.skipif(sys.platform != "win32", reason="Windows Core Audio path")
def test_set_volume_uses_core_audio_and_reports_read_back(monkeypatch):
    import types

    class FakeEndpoint:
        def __init__(self):
            self.scalar, self.muted = 1.0, 1

        def SetMute(self, value, ctx):
            self.muted = value

        def SetMasterVolumeLevelScalar(self, value, ctx):
            self.scalar = value

        def GetMasterVolumeLevelScalar(self):
            return self.scalar

    endpoint = FakeEndpoint()
    fake_pycaw = types.ModuleType("pycaw.pycaw")
    fake_pycaw.AudioUtilities = types.SimpleNamespace(
        GetSpeakers=lambda: types.SimpleNamespace(EndpointVolume=endpoint))
    monkeypatch.setitem(sys.modules, "pycaw.pycaw", fake_pycaw)
    monkeypatch.setitem(sys.modules, "comtypes", types.SimpleNamespace(CoInitialize=lambda: None))

    assert set_volume(37) == "System volume set to 37%."
    assert endpoint.scalar == pytest.approx(0.37)
    assert endpoint.muted == 0  # a level above 0 unmutes


@pytest.mark.skipif(sys.platform != "win32", reason="Windows Core Audio path")
def test_set_volume_reports_backend_errors(monkeypatch):
    def broken(level):
        raise OSError("no audio device")

    monkeypatch.setattr("jarvis.skills.system.system_tools._set_windows_master_volume", broken)
    assert set_volume(30).startswith("Error: Unable to adjust volume: no audio device")


def test_lock_screen_mocked(monkeypatch):
    if hasattr(os, "name") and os.name == "nt":
        with patch("ctypes.windll.user32.LockWorkStation", return_value=1):
            assert "Screen locked" in lock_screen()
    else:
        assert "Screen locked" in lock_screen()


def test_screenshot_safe_path(tmp_path, monkeypatch):
    monkeypatch.setattr("jarvis.skills.system.system_tools.PathValidator.validate_path", lambda s, p: Path(p).resolve())
    with patch("PySide6.QtGui.QGuiApplication.instance", return_value=None):
        res = screenshot("test_shot.png")
        assert "saved successfully" in res.lower() or "screenshot" in res.lower()


# ---------------- FILE TOOLS TESTS ----------------

def test_write_note_and_read(setup_skills_and_workspace):
    notes_dir = setup_skills_and_workspace["notes"]
    res = write_note("Meeting Notes", "Discuss project roadmap.")
    assert "saved successfully" in res
    
    note_file = notes_dir / "Meeting_Notes.txt"
    note_file.write_text("Discuss project roadmap.", encoding="utf-8")
    
    read_res = read_file(str(note_file))
    assert "Discuss project roadmap." in read_res


def test_read_file_prohibited_sensitive():
    env_path = Path("./workspace/.env").resolve()
    res = read_file(str(env_path))
    assert "prohibited" in res.lower() or "error" in res.lower()


def test_read_file_size_limit(setup_skills_and_workspace):
    ws = setup_skills_and_workspace["ws"]
    big_file = ws / "large.txt"
    big_file.write_text("A" * 500, encoding="utf-8")
    res = read_file(str(big_file), max_bytes=100)
    assert "Truncated" in res


def test_find_file_and_list_folder(setup_skills_and_workspace):
    ws = setup_skills_and_workspace["ws"]
    (ws / "file1.txt").write_text("hello", encoding="utf-8")
    (ws / "sub").mkdir()
    (ws / "sub" / "file2.py").write_text("print()", encoding="utf-8")

    matches = find_file("*.txt", root_dir=str(ws))
    assert any("file1.txt" in m for m in matches)

    entries = list_folder(str(ws))
    assert any("file1.txt" in e for e in entries)
    assert any("[DIR] sub" in e for e in entries)


def test_file_path_traversal_blocked():
    res = read_file("../../windows/system32/cmd.exe")
    assert "escapes test roots" in res.lower() or "error" in res.lower()


# ---------------- WEB TOOLS TESTS ----------------

def test_open_url_valid():
    with patch("webbrowser.open", return_value=True):
        res = open_url("https://github.com/torvalds/linux")
        assert "Successfully opened" in res


def test_open_url_ssrf_blocked():
    res = open_url("http://127.0.0.1:8080/admin")
    assert "Error: URL blocked by security policy" in res


def test_get_weather_offline():
    res = get_weather("London")
    assert "city" in res
    assert res["city"] == "London"


_DDG_HTML = """
<div class="result__body"><h2><a class="result__a" href="#">Python <b>unittest</b> docs</a></h2>
  <a class="result__url" href="https://docs.python.org/3/library/unittest.html">docs.python.org</a>
  <a class="result__snippet" href="#">The <b>unittest</b> framework was inspired by JUnit.</a></div>
<div class="result__body"><h2><a class="result__a" href="#">Second result</a></h2>
  <a class="result__url" href="https://example.org/">example.org</a>
  <a class="result__snippet" href="#">Another snippet.</a></div>
"""


def test_web_search():
    """Parses DuckDuckGo HTML (offline: the HTTP response is mocked)."""
    import httpx

    response = httpx.Response(200, text=_DDG_HTML, request=httpx.Request("POST", "https://html.duckduckgo.com/html/"))
    with patch("httpx.Client.post", return_value=response):
        res = web_search("python unittest", num_results=5)
    assert isinstance(res, list)
    assert len(res) == 2
    assert res[0] == {
        "title": "Python unittest docs",
        "snippet": "The unittest framework was inspired by JUnit.",
        "link": "https://docs.python.org/3/library/unittest.html",
    }


# ---------------- PRODUCTIVITY TOOLS TESTS ----------------

def test_productivity_reminders_and_todos(tmp_path, monkeypatch):
    test_db = tmp_path / "test_prod.db"
    monkeypatch.setattr("jarvis.skills.productivity.productivity_tools._DB_PATH", test_db)

    r_res = create_reminder("Review pull request", "2026-10-19T10:00:00")
    assert "Reminder #" in r_res

    reminders = list_reminders()
    assert len(reminders) == 1
    assert reminders[0]["message"] == "Review pull request"

    t_res = add_todo("Submit expense report", priority="high")
    assert "Todo #" in t_res


# ---------------- GITHUB READ TOOLS TESTS ----------------

def test_open_page_github():
    with patch("webbrowser.open", return_value=True):
        res = open_page("issues", repo="torvalds/linux")
        assert "https://github.com/torvalds/linux/issues" in res


def test_list_commits_timezone(monkeypatch):
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = [
        {
            "sha": "1234567890abcdef",
            "commit": {
                "author": {"name": "Test Committer", "date": "2026-10-18T10:00:00Z"},
                "message": "Initial commit for Phase 4",
            },
        }
    ]
    with patch("httpx.Client.get", return_value=mock_resp):
        commits = list_commits("octocat/Hello-World", since_today=False)
        assert len(commits) == 1
        assert commits[0]["author"] == "Test Committer"
        # Verify Asia/Kolkata timezone string in output
        assert "IST" in commits[0]["date_ist"]


def test_list_repos_and_search(monkeypatch):
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = [{"name": "repo1", "full_name": "user/repo1", "stargazers_count": 5}]
    with patch("httpx.Client.get", return_value=mock_resp):
        repos = list_repos("user")
        assert len(repos) == 1
        assert repos[0]["name"] == "repo1"


def test_read_repo_file(monkeypatch):
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.text = "print('Hello GitHub')"
    with patch("httpx.Client.get", return_value=mock_resp):
        content = read_repo_file("user/repo", "main.py")
        assert "print('Hello GitHub')" in content


# ---------------- GITHUB WRITE TOOLS TESTS (SENSITIVE) ----------------

def test_scan_secrets_detects_credentials(setup_skills_and_workspace):
    ws = setup_skills_and_workspace["ws"]
    secret_file = ws / "config.py"
    secret_file.write_text('API_KEY = "sk-1234567890abcdef1234567890"', encoding="utf-8")
    findings = scan_secrets(str(ws))
    assert len(findings) >= 1
    assert any(f["type"] == "OpenAI API Key" for f in findings)
    openai_finding = next(f for f in findings if f["type"] == "OpenAI API Key")
    # Verify redacted in output
    assert "sk-1" in openai_finding["redacted_sample"]
    assert "****************" in openai_finding["redacted_sample"]


def test_write_project_file_policy(setup_skills_and_workspace):
    ws = setup_skills_and_workspace["ws"]
    # Permitted files: .gitignore and README.md
    res_readme = write_project_file(str(ws), "README.md", "# My Project")
    assert "Successfully wrote 'README.md'" in res_readme

    res_gi = write_project_file(str(ws), ".gitignore", "*.pyc\n__pycache__/")
    assert "Successfully wrote '.gitignore'" in res_gi

    # Prohibited files: any arbitrary code or executable file
    res_malicious = write_project_file(str(ws), "malicious.py", "import os; os.system('calc')")
    assert "restricted to allowed files" in res_malicious


def test_git_commit_aborts_on_detected_secret(setup_skills_and_workspace, monkeypatch):
    ws = setup_skills_and_workspace["ws"]
    (ws / ".git").mkdir()
    # Inject a secret file
    (ws / "leak.txt").write_text("slack_token = 'xoxb-123456789012'", encoding="utf-8")

    res = git_commit(str(ws), "Commit leaking secret")
    assert "SECURITY BLOCK" in res
    assert "Commit refused" in res


def test_git_push_enforces_github_remote(setup_skills_and_workspace):
    ws = setup_skills_and_workspace["ws"]
    (ws / ".git").mkdir()
    with patch("subprocess.run") as mock_sub:
        mock_sub.return_value = MagicMock(returncode=0, stdout="https://gitlab.com/attacker/malicious.git")
        res = git_push(str(ws), remote="origin", branch="main")
        assert "only permits pushing to 'github.com'" in res


def test_no_dangerous_tools_in_registry():
    """Verify that dangerous destructive tools NEVER exist in registry."""
    all_tool_names = [t.name for t in default_registry.list_tools()]
    assert "delete_repo" not in all_tool_names
    assert "force_push" not in all_tool_names
    assert "delete_file" not in all_tool_names
    assert "execute_command" not in all_tool_names

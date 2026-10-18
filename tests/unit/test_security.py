"""Unit tests for security controls: PathValidator and UrlValidator."""

from __future__ import annotations

from pathlib import Path
import pytest

from jarvis.core.security import (
    PathValidator,
    SecurityViolationError,
    UrlValidator,
)


def test_path_validator_allowed_path(tmp_path: Path) -> None:
    """Paths residing inside allowed roots are validated successfully."""
    root_dir = tmp_path / "workspace"
    root_dir.mkdir()
    child_file = root_dir / "project.py"
    child_file.write_text("print('hello')", encoding="utf-8")

    validator = PathValidator(allowed_roots=[root_dir])
    resolved = validator.validate_path(child_file)
    assert resolved == child_file.resolve()


def test_path_validator_blocks_parent_traversal(tmp_path: Path) -> None:
    """Path traversal escaping root via '..' is blocked with SecurityViolationError."""
    root_dir = tmp_path / "workspace"
    root_dir.mkdir()
    secret_file = tmp_path / "secret.env"
    secret_file.write_text("SECRET=12345", encoding="utf-8")

    validator = PathValidator(allowed_roots=[root_dir])
    traversal_path = root_dir / ".." / "secret.env"

    with pytest.raises(SecurityViolationError, match="Path traversal blocked"):
        validator.validate_path(traversal_path)


def test_path_validator_blocks_absolute_system_paths(tmp_path: Path) -> None:
    """Arbitrary system paths outside allowed root are rejected."""
    root_dir = tmp_path / "workspace"
    root_dir.mkdir()

    validator = PathValidator(allowed_roots=[root_dir])
    with pytest.raises(SecurityViolationError, match="outside permitted root directories"):
        validator.validate_path("C:/Windows/System32/cmd.exe")


def test_url_validator_valid_https() -> None:
    """Public HTTPS URLs with valid schemes are permitted."""
    valid_url = "https://api.github.com/users/octocat"
    assert UrlValidator.validate_url(valid_url) == valid_url


def test_url_validator_blocks_unsupported_schemes() -> None:
    """Schemes other than http/https (e.g. file://, ftp://, gopher://) are blocked."""
    with pytest.raises(SecurityViolationError, match="Disallowed URL scheme 'file'"):
        UrlValidator.validate_url("file:///C:/Windows/System32/drivers/etc/hosts")

    with pytest.raises(SecurityViolationError, match="Disallowed URL scheme 'ftp'"):
        UrlValidator.validate_url("ftp://ftp.example.com/file.txt")


def test_url_validator_blocks_loopback_and_localhost() -> None:
    """Loopback addresses and localhost are blocked to prevent local SSRF."""
    with pytest.raises(SecurityViolationError, match="Access to local or internal host 'localhost' is blocked"):
        UrlValidator.validate_url("http://localhost:8080/admin")

    with pytest.raises(SecurityViolationError, match="Access to IP '127.0.0.1' is blocked"):
        UrlValidator.validate_url("http://127.0.0.1:11434/api/tags")


def test_url_validator_blocks_private_subnets() -> None:
    """RFC-1918 private IPv4 addresses are blocked."""
    with pytest.raises(SecurityViolationError, match="is blocked"):
        UrlValidator.validate_url("http://192.168.1.1/router-login")

    with pytest.raises(SecurityViolationError, match="is blocked"):
        UrlValidator.validate_url("http://10.0.0.5:9000/internal-api")


def test_url_validator_blocks_cloud_metadata_ip() -> None:
    """Cloud instance metadata service (169.254.169.254) is strictly blocked."""
    with pytest.raises(SecurityViolationError, match="is blocked"):
        UrlValidator.validate_url("http://169.254.169.254/latest/meta-data/")

"""Security validators for filesystem paths, network URLs, and application allowlists.

Guards against path traversal, symlink escapes, SSRF, loopback access,
and unauthorized application execution.
"""

from __future__ import annotations

import ipaddress
import os
import socket
from pathlib import Path
from urllib.parse import urlparse

from jarvis.core.logger import get_logger

logger = get_logger("jarvis.security")

# Sensitive files that tools must never read or index (read_file, RAG loaders).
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



class SecurityViolationError(Exception):
    """Raised when an action violates security boundary or allowlist policies."""


class PathValidator:
    """Enforces strict filesystem root restrictions and prevents traversal escapes."""

    def __init__(self, allowed_roots: list[str | Path] | None = None) -> None:
        if allowed_roots:
            self.allowed_roots = [Path(r).resolve() for r in allowed_roots]
        else:
            self.allowed_roots = [
                Path("./workspace").resolve(),
                Path("./notes").resolve(),
            ]

    def validate_path(self, target_path: str | Path, allow_create_parent: bool = False) -> Path:
        """Resolve and validate that a path resides strictly inside an allowed root.

        Args:
            target_path: Path string or Path object to inspect.
            allow_create_parent: If True, validates parent directory if target does not yet exist.

        Returns:
            Resolved canonical Path.

        Raises:
            SecurityViolationError: If path attempts to escape allowed roots.
        """
        path = Path(target_path)
        try:
            resolved = path.resolve()
        except Exception as exc:
            raise SecurityViolationError(f"Invalid path format '{target_path}': {exc}") from exc

        # Check if resolved path is inside any allowed root
        is_inside = False
        for root in self.allowed_roots:
            try:
                # Python 3.9+ Path.is_relative_to
                if resolved == root or resolved.is_relative_to(root):
                    is_inside = True
                    break
            except (ValueError, AttributeError):
                # Fallback path prefix check
                root_str = str(root).rstrip(os.sep) + os.sep
                resolved_str = str(resolved)
                if resolved_str == str(root) or resolved_str.startswith(root_str):
                    is_inside = True
                    break

        if not is_inside:
            allowed_str = ", ".join(str(r) for r in self.allowed_roots)
            msg = (
                f"Path traversal blocked: '{target_path}' resolves to '{resolved}', "
                f"which is outside permitted root directories: [{allowed_str}]."
            )
            logger.warning(f"[SECURITY] {msg}")
            raise SecurityViolationError(msg)

        # Check for symlink bypass: verify real canonical path
        real_path = Path(os.path.realpath(resolved))
        if real_path != resolved:
            # Re-verify realpath against roots
            real_is_inside = any(
                real_path == root or real_path.is_relative_to(root)
                for root in self.allowed_roots
            )
            if not real_is_inside:
                msg = f"Symlink traversal blocked: '{resolved}' points to '{real_path}' outside allowed roots."
                logger.warning(f"[SECURITY] {msg}")
                raise SecurityViolationError(msg)

        return resolved


class UrlValidator:
    """Validates URLs and prevents SSRF, local network scanning, and loopback access."""

    ALLOWED_SCHEMES = {"http", "https"}

    # Disallowed IP networks (private, loopback, link-local, cloud metadata)
    BLOCKED_NETWORKS = [
        ipaddress.ip_network("127.0.0.0/8"),      # Loopback IPv4
        ipaddress.ip_network("10.0.0.0/8"),       # Private IPv4 Class A
        ipaddress.ip_network("172.16.0.0/12"),    # Private IPv4 Class B
        ipaddress.ip_network("192.168.0.0/16"),   # Private IPv4 Class C
        ipaddress.ip_network("169.254.0.0/16"),   # Link-local / Cloud Metadata (AWS/GCP/Azure)
        ipaddress.ip_network("0.0.0.0/8"),        # Current network
        ipaddress.ip_network("::1/128"),          # Loopback IPv6
        ipaddress.ip_network("fc00::/7"),         # Unique local IPv6
        ipaddress.ip_network("fe80::/10"),        # Link-local IPv6
    ]

    BLOCKED_HOSTNAMES = {
        "localhost",
        "localhost.localdomain",
        "broadcasthost",
        "metadata.google.internal",
    }

    @classmethod
    def validate_url(cls, url: str) -> str:
        """Validate URL scheme and ensure destination is not a private, loopback, or cloud metadata IP.

        Args:
            url: URL string to inspect.

        Returns:
            Validated URL string.

        Raises:
            SecurityViolationError: If scheme is forbidden or destination is private/loopback.
        """
        parsed = urlparse(url.strip())

        # 1. Scheme validation
        if not parsed.scheme or parsed.scheme.lower() not in cls.ALLOWED_SCHEMES:
            raise SecurityViolationError(
                f"Disallowed URL scheme '{parsed.scheme}'. Only HTTP and HTTPS are permitted."
            )

        hostname = (parsed.hostname or "").strip().lower()
        if not hostname:
            raise SecurityViolationError(f"URL '{url}' lacks a valid hostname.")

        # 2. Hostname blocklist
        if hostname in cls.BLOCKED_HOSTNAMES or hostname.endswith(".local"):
            raise SecurityViolationError(
                f"Access to local or internal host '{hostname}' is blocked to prevent SSRF."
            )

        # 3. IP address check (both literal IP and DNS-resolved IP)
        try:
            ip = ipaddress.ip_address(hostname)
            cls._check_ip_allowed(ip)
        except ValueError:
            # Hostname is not a literal IP; attempt DNS resolution check
            try:
                # Resolve host to IP to prevent DNS rebinding
                resolved_ips = socket.getaddrinfo(hostname, None)
                for item in resolved_ips:
                    ip_str = item[4][0]
                    ip = ipaddress.ip_address(ip_str)
                    cls._check_ip_allowed(ip)
            except socket.gaierror:
                # DNS failure or unreachable host; allowed to proceed to standard HTTP handler
                pass

        return url

    @classmethod
    def _check_ip_allowed(cls, ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> None:
        """Verify an IP address does not fall within blocked private/loopback ranges."""
        for network in cls.BLOCKED_NETWORKS:
            if ip in network:
                raise SecurityViolationError(
                    f"Access to IP '{ip}' is blocked (belongs to restricted network {network})."
                )
        if ip.is_loopback or ip.is_private or ip.is_link_local:
            raise SecurityViolationError(
                f"Access to restricted IP '{ip}' is blocked to prevent SSRF."
            )

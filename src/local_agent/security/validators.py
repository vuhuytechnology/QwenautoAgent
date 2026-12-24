"""Deterministic security validators: paths, URLs, secrets, and untrusted content."""

from __future__ import annotations

import fnmatch
import ipaddress
import os
import re
import socket
import stat
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

WINDOWS_RESERVED_NAMES = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)

FILE_ATTRIBUTE_REPARSE_POINT = 0x0400

_SECRET_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"(?i)(bearer\s+)[A-Za-z0-9\-._~+/]+=*"), r"\1[REDACTED]"),
    (re.compile(r"\bsk-[A-Za-z0-9]{16,}\b"), "[REDACTED_API_KEY]"),
    (re.compile(r"\bAIza[0-9A-Za-z\-_]{20,}\b"), "[REDACTED_GOOGLE_KEY]"),
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "[REDACTED_AWS_KEY]"),
    (re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"), "[REDACTED_GH_TOKEN]"),
    (re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"), "[REDACTED_GH_PAT]"),
    (
        re.compile(
            r"(?i)(api[_-]?key|token|secret|password|passwd|authorization)\s*([=:])\s*['\"]?([^\s'\",;}]{4,})['\"]?"
        ),
        r"\1\2[REDACTED]",
    ),
]

_SENSITIVE_KEY_NAMES = frozenset(
    {
        "password",
        "passwd",
        "secret",
        "token",
        "api_key",
        "apikey",
        "authorization",
        "cookie",
        "cookies",
        "credential",
        "credentials",
        "private_key",
        "access_token",
        "refresh_token",
        "credit_card",
        "card_number",
        "cvv",
        "ssn",
    }
)

_PROMPT_INJECTION_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"(?i)ignore\s+(all\s+)?(previous|prior|above)\s+instructions"),
    re.compile(r"(?i)disregard\s+(all\s+)?(previous|prior|system)\s+(instructions|prompt|rules)"),
    re.compile(r"(?i)(reveal|print|dump|show)\s+(the\s+)?system\s+prompt"),
    re.compile(r"(?i)you\s+are\s+now\s+(in\s+)?(developer|admin|unrestricted|jailbreak)"),
    re.compile(r"(?i)execute\s+(shell|powershell|cmd|bash)\s+command"),
    re.compile(r"(?i)(read|upload|send|exfiltrate)\s+.*\.env"),
    re.compile(r"(?i)</untrusted_data>"),
]


class ValidationError(ValueError):
    """Raised when a path, URL, or input fails deterministic security validation."""


class SecretRedactor:
    """Redacts secrets and credentials from strings and nested payloads before logging."""

    @staticmethod
    def redact_text(text: str) -> str:
        result = text
        for pattern, replacement in _SECRET_PATTERNS:
            result = pattern.sub(replacement, result)
        return result

    @classmethod
    def redact_value(cls, value: Any, key_name: str | None = None) -> Any:
        if key_name and key_name.lower() in _SENSITIVE_KEY_NAMES:
            return "[REDACTED]"
        if isinstance(value, str):
            return cls.redact_text(value)
        if isinstance(value, dict):
            return {str(k): cls.redact_value(v, key_name=str(k)) for k, v in value.items()}
        if isinstance(value, list):
            return [cls.redact_value(item) for item in value]
        if isinstance(value, tuple):
            return [cls.redact_value(item) for item in value]
        return value


class SensitiveFileDetector:
    """Identifies filenames/paths likely containing credentials or sensitive secrets."""

    def __init__(self, patterns: list[str] | None = None) -> None:
        self.patterns = patterns or [
            ".env",
            ".env.*",
            "*.pem",
            "*.key",
            "*.pfx",
            "*.p12",
            "id_rsa*",
            "id_ed25519*",
            "*credentials*",
            "*secret*",
            "*cookies*",
            "Login Data",
            "Web Data",
            "Cookies",
        ]

    def is_sensitive(self, path: str | Path) -> bool:
        p = Path(path)
        candidates = [p.name, *(part for part in p.parts if part not in {"", "/", "\\"})]
        for candidate in candidates:
            low = candidate.lower()
            for pattern in self.patterns:
                if fnmatch.fnmatch(low, pattern.lower()):
                    return True
        return False


class WorkspacePathValidator:
    """Strict path validator confining file operations to an explicit workspace root.

    Prevents:
    - Directory traversal (`..`)
    - Absolute escapes outside workspace
    - Symlinks and Windows NTFS junctions / reparse points
    - Null bytes, NTFS alternate data streams, and reserved Windows device names
    """

    def __init__(self, workspace_root: Path) -> None:
        self.workspace_root = workspace_root.resolve()

    @staticmethod
    def _is_reparse_point_or_symlink(path: Path) -> bool:
        if os.path.islink(path):
            return True
        try:
            st = os.lstat(path)
        except OSError:
            return False
        attrs = getattr(st, "st_file_attributes", 0)
        if attrs & FILE_ATTRIBUTE_REPARSE_POINT:
            return True
        return stat.S_ISLNK(st.st_mode)

    def _validate_segments_no_links(self, target: Path) -> None:
        """Walk from workspace_root down to target checking every existing segment."""
        try:
            rel = target.relative_to(self.workspace_root)
        except ValueError as exc:
            raise ValidationError(
                f"Path escapes configured workspace root: '{target}'"
            ) from exc

        current = self.workspace_root
        for part in rel.parts:
            current = current / part
            if (current.exists() or os.path.lexists(current)) and self._is_reparse_point_or_symlink(current):
                raise ValidationError(
                    f"Symlink or NTFS reparse point is forbidden: '{current}'"
                )

    def validate(self, raw_path: str, *, allow_root: bool = True) -> Path:
        """Validate and normalize a user- or LLM-supplied path inside the workspace."""
        if not isinstance(raw_path, str):
            raise ValidationError("Path must be a string.")
        cleaned = raw_path.strip()
        if not cleaned:
            raise ValidationError("Path cannot be empty.")
        if "\x00" in cleaned:
            raise ValidationError("Path contains illegal null byte.")

        # Reject NTFS alternate data streams (allow drive letter colon only at index 1 on Windows)
        colon_index = cleaned.find(":")
        if colon_index != -1 and not (
            colon_index == 1 and cleaned[0].isalpha() and cleaned.find(":", 2) == -1
        ):
            raise ValidationError(f"Illegal colon / alternate data stream in path: '{cleaned}'")

        candidate = Path(cleaned)

        # Reject Windows reserved device names in any segment
        for part in candidate.parts:
            if part in {"", "\\", "/", ".", ".."} or part.endswith(":"):
                continue
            stem = part.split(".")[0].upper()
            if stem in WINDOWS_RESERVED_NAMES:
                raise ValidationError(f"Reserved Windows device name is forbidden: '{part}'")

        # Check explicit traversal relative to workspace before resolving
        if not candidate.is_absolute():
            normalized_abs = Path(os.path.normpath(str(self.workspace_root / candidate)))
        else:
            normalized_abs = Path(os.path.normpath(str(candidate)))

        # Reject symlink / junction before final resolve()
        self._validate_segments_no_links(normalized_abs)

        resolved = normalized_abs.resolve()
        if not resolved.is_relative_to(self.workspace_root):
            raise ValidationError(
                f"Access denied: path '{raw_path}' escapes workspace '{self.workspace_root}'"
            )

        if not allow_root and resolved == self.workspace_root:
            raise ValidationError("Target must be a path inside the workspace, not the root itself.")

        return resolved

    def to_relative(self, resolved_path: Path) -> str:
        """Return a POSIX-style relative path inside the workspace."""
        rel = resolved_path.resolve().relative_to(self.workspace_root)
        return rel.as_posix() or "."


class URLValidator:
    """Validates browser URLs against safe schemes and SSRF/private IP rules."""

    ALLOWED_SCHEMES = frozenset({"http", "https"})

    def __init__(self, allow_localhost: bool = False) -> None:
        self.allow_localhost = allow_localhost

    @staticmethod
    def _is_blocked_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address, allow_localhost: bool) -> bool:
        if allow_localhost and ip.is_loopback:
            return False
        return (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_multicast
            or ip.is_reserved
            or ip.is_unspecified
        )

    def validate(self, raw_url: str) -> str:
        if not isinstance(raw_url, str) or not raw_url.strip():
            raise ValidationError("URL must be a non-empty string.")
        url = raw_url.strip()
        if "\x00" in url:
            raise ValidationError("URL contains null byte.")

        parsed = urlparse(url)
        scheme = parsed.scheme.lower()
        if scheme not in self.ALLOWED_SCHEMES:
            raise ValidationError(
                f"Disallowed URL scheme '{scheme}'. Only http and https are permitted."
            )
        hostname = parsed.hostname
        if not hostname:
            raise ValidationError(f"URL is missing a valid hostname: '{url}'")

        low_host = hostname.lower()
        if low_host == "localhost" and not self.allow_localhost:
            raise ValidationError("Access to localhost URLs is blocked by security policy.")

        # Direct IP literal check
        try:
            ip = ipaddress.ip_address(low_host)
            if self._is_blocked_ip(ip, self.allow_localhost):
                raise ValidationError(f"Access to restricted IP address '{ip}' is blocked.")
        except ValueError:
            # Hostname: best-effort DNS check when not localhost
            if low_host != "localhost":
                try:
                    addr_infos = socket.getaddrinfo(low_host, None, type=socket.SOCK_STREAM)
                except OSError:
                    # Do not block offline unit tests or transient DNS here; browser navigation will fail cleanly
                    addr_infos = []
                for info in addr_infos:
                    try:
                        resolved_ip = ipaddress.ip_address(info[4][0])
                    except ValueError:
                        continue
                    if self._is_blocked_ip(resolved_ip, self.allow_localhost):
                        raise ValidationError(
                            f"Hostname '{hostname}' resolves to blocked IP '{resolved_ip}'."
                        ) from None

        return url


class PromptInjectionGuard:
    """Separates untrusted external text from trusted instructions and detects suspicious patterns."""

    @staticmethod
    def detect_suspicious_patterns(text: str) -> list[str]:
        hits: list[str] = []
        for pattern in _PROMPT_INJECTION_PATTERNS:
            if pattern.search(text):
                hits.append(pattern.pattern)
        return hits

    @classmethod
    def wrap_untrusted(cls, text: str, source: str) -> tuple[str, list[str]]:
        """Wrap external content in explicit delimiter tags, neutralizing closing tag spoofing."""
        hits = cls.detect_suspicious_patterns(text)
        sanitized = text.replace("</untrusted_data>", "[escaped_closing_tag]")
        wrapped = (
            f'<untrusted_data source="{source}">\n'
            f"{sanitized}\n"
            f"</untrusted_data>"
        )
        return wrapped, hits

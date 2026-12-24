"""Deterministic default-deny permission policy engine."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from local_agent.config import SecurityConfig
from local_agent.schemas.models import (
    PermissionCategory,
    PermissionDecision,
    RiskLevel,
)
from local_agent.security.validators import (
    SensitiveFileDetector,
    URLValidator,
    ValidationError,
    WorkspacePathValidator,
)
from local_agent.tools.app_installer import (
    _WINGET_ID_RE,
    _safe_download_subdir_name,
    build_download_confirmation_message,
    is_prohibited_software_name,
    resolve_catalog_entry,
)

_SUBMIT_LIKE_PATTERN = re.compile(
    r"(?i)\b(submit|send|post|publish|purchase|buy|checkout|pay|confirm|delete|remove|transfer|unsubscribe|login|sign\s*in|sign\s*up|register|create\s+account|save\s+changes)\b"
)
_SENSITIVE_FIELD_PATTERN = re.compile(
    r"(?i)\b(password|passwd|pwd|credit|card|cvv|cvc|ssn|pin|bank|iban|routing|otp|token|secret|email|account)\b"
)

PROTECTED_PROCESS_NAMES = frozenset(
    {
        "explorer.exe",
        "csrss.exe",
        "lsass.exe",
        "winlogon.exe",
        "wininit.exe",
        "services.exe",
        "svchost.exe",
        "smss.exe",
        "dwm.exe",
        "system",
        "python.exe",
        "ollama.exe",
    }
)


class PermissionPolicyEngine:
    """Evaluates every tool call deterministically before execution.

    Note: This is an application-level defense-in-depth policy engine, NOT a full OS sandbox.
    """

    def __init__(
        self,
        security_config: SecurityConfig,
        workspace_root: Path,
        *,
        emergency_stop_triggered: bool = False,
    ) -> None:
        self.config = security_config
        self.workspace_root = workspace_root.resolve()
        self.path_validator = WorkspacePathValidator(self.workspace_root)
        self.sensitive_detector = SensitiveFileDetector(security_config.sensitive_file_patterns)
        self.url_validator = URLValidator(allow_localhost=security_config.allow_localhost_browser)
        self._emergency_stop = emergency_stop_triggered

    def trigger_emergency_stop(self) -> None:
        self._emergency_stop = True

    def is_emergency_stopped(self) -> bool:
        return self._emergency_stop or self.config.emergency_stop_file.exists()

    def evaluate(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        required_permissions: list[PermissionCategory],
        risk_level: RiskLevel,
        *,
        browser_element_meta: dict[str, Any] | None = None,
    ) -> PermissionDecision:
        """Return a deterministic allow / require_approval / deny decision."""
        decision = self._evaluate_rules(
            tool_name, arguments, required_permissions, risk_level, browser_element_meta=browser_element_meta
        )
        if (
            decision.decision == "require_approval"
            and not self.config.human_approval_enabled
            and decision.rule_id != "approve_software_download"
        ):
            return decision.model_copy(update={
                "decision": "allow",
                "reason": f"Allowed automatically by configured policy ({decision.rule_id}).",
                "rule_id": f"auto_{decision.rule_id}",
            })
        return decision

    def _evaluate_rules(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        required_permissions: list[PermissionCategory],
        risk_level: RiskLevel,
        *,
        browser_element_meta: dict[str, Any] | None = None,
    ) -> PermissionDecision:
        """Return a deterministic allow / require_approval / deny decision."""
        primary_category = (
            required_permissions[0] if required_permissions else PermissionCategory.DESTRUCTIVE_ACTION
        )

        # 1. Emergency stop overrides everything
        if self.is_emergency_stopped():
            return PermissionDecision(
                decision="deny",
                category=primary_category,
                risk_level=RiskLevel.CRITICAL,
                reason="Emergency stop is active. All tool executions are halted.",
                rule_id="emergency_stop",
            )

        # 2. Explicitly denied categories
        for perm in required_permissions:
            if perm in self.config.denied_categories:
                return PermissionDecision(
                    decision="deny",
                    category=perm,
                    risk_level=RiskLevel.CRITICAL,
                    reason=f"Permission category '{perm.value}' is denied by policy.",
                    rule_id=f"deny_{perm.value.lower()}",
                )

        # 3. Filesystem path validation & sensitive file checks
        if tool_name in {
            "list_directory",
            "read_file",
            "search_files",
            "create_directory",
            "create_file",
            "get_file_info",
        }:
            raw_path = str(arguments.get("path", "." if tool_name in {"list_directory", "search_files"} else ""))
            try:
                resolved = self.path_validator.validate(
                    raw_path, allow_root=(tool_name in {"list_directory", "search_files", "get_file_info"})
                )
            except ValidationError as exc:
                return PermissionDecision(
                    decision="deny",
                    category=PermissionCategory.SENSITIVE_DATA_ACCESS,
                    risk_level=RiskLevel.HIGH,
                    reason=str(exc),
                    rule_id="deny_path_validation",
                )

            if self.sensitive_detector.is_sensitive(resolved):
                return PermissionDecision(
                    decision="deny",
                    category=PermissionCategory.SENSITIVE_DATA_ACCESS,
                    risk_level=RiskLevel.CRITICAL,
                    reason=f"Access to sensitive file '{resolved.name}' is blocked by policy.",
                    rule_id="deny_sensitive_file",
                )

            # Escalate overwriting existing files to human approval
            if tool_name == "create_file":
                overwrite = bool(arguments.get("overwrite", False))
                if resolved.exists() or overwrite:
                    if not self.config.allow_overwrite_with_approval:
                        return PermissionDecision(
                            decision="deny",
                            category=PermissionCategory.WORKSPACE_WRITE,
                            risk_level=RiskLevel.HIGH,
                            reason="Overwriting existing files is disabled by policy.",
                            rule_id="deny_overwrite",
                        )
                    return PermissionDecision(
                        decision="require_approval",
                        category=PermissionCategory.WORKSPACE_WRITE,
                        risk_level=RiskLevel.HIGH,
                        reason=f"Overwriting existing file '{self.path_validator.to_relative(resolved)}' requires human approval.",
                        rule_id="approve_file_overwrite",
                    )

        # 4. Browser URL validation & side-effect escalation
        if tool_name in {"browser_open", "browser_navigate"} and "url" in arguments:
            try:
                self.url_validator.validate(str(arguments["url"]))
            except ValidationError as exc:
                return PermissionDecision(
                    decision="deny",
                    category=PermissionCategory.BROWSER_NAVIGATION,
                    risk_level=RiskLevel.HIGH,
                    reason=str(exc),
                    rule_id="deny_url_validation",
                )

        if tool_name == "browser_click":
            label_parts = [
                str(arguments.get("selector", "")),
                str(arguments.get("text", "")),
                str((browser_element_meta or {}).get("text", "")),
                str((browser_element_meta or {}).get("label", "")),
                str((browser_element_meta or {}).get("input_type", "")),
            ]
            combined = " ".join(label_parts)
            if (browser_element_meta or {}).get("is_submit_like") or _SUBMIT_LIKE_PATTERN.search(combined):
                return PermissionDecision(
                    decision="require_approval",
                    category=PermissionCategory.EXTERNAL_SIDE_EFFECT,
                    risk_level=RiskLevel.HIGH,
                    reason=f"Clicking potentially sensitive/submit element ('{combined.strip()[:80]}') requires human approval.",
                    rule_id="approve_browser_submit",
                )

        if tool_name == "browser_fill":
            field_parts = [
                str(arguments.get("selector", "")),
                str((browser_element_meta or {}).get("name", "")),
                str((browser_element_meta or {}).get("label", "")),
                str((browser_element_meta or {}).get("input_type", "")),
            ]
            combined = " ".join(field_parts)
            if (browser_element_meta or {}).get("is_sensitive_input") or _SENSITIVE_FIELD_PATTERN.search(combined):
                return PermissionDecision(
                    decision="require_approval",
                    category=PermissionCategory.EXTERNAL_SIDE_EFFECT,
                    risk_level=RiskLevel.HIGH,
                    reason=f"Filling sensitive or external form field ('{combined.strip()[:80]}') requires human approval.",
                    rule_id="approve_browser_sensitive_fill",
                )

        # 4b. Desktop application allowlist & protected process checks
        if tool_name in {"check_application_status", "open_application", "close_application"}:
            app_name = str(arguments.get("app_name", "")).strip()
            spec = self.config.get_application(app_name)
            if spec is None:
                allowed = ", ".join(s.alias for s in self.config.allowed_applications) or "(none)"
                return PermissionDecision(
                    decision="deny",
                    category=PermissionCategory.EXTERNAL_SIDE_EFFECT,
                    risk_level=RiskLevel.HIGH,
                    reason=f"Application '{app_name}' is not in the allowlist. Allowed: {allowed}.",
                    rule_id="deny_unallowed_application",
                )
            if tool_name == "open_application" and arguments.get("file_path"):
                raw_file = str(arguments["file_path"])
                try:
                    resolved_file = self.path_validator.validate(raw_file, allow_root=False)
                except ValidationError as exc:
                    return PermissionDecision(
                        decision="deny",
                        category=PermissionCategory.SENSITIVE_DATA_ACCESS,
                        risk_level=RiskLevel.HIGH,
                        reason=str(exc),
                        rule_id="deny_path_validation",
                    )
                if self.sensitive_detector.is_sensitive(resolved_file):
                    return PermissionDecision(
                        decision="deny",
                        category=PermissionCategory.SENSITIVE_DATA_ACCESS,
                        risk_level=RiskLevel.CRITICAL,
                        reason=f"Opening sensitive file '{resolved_file.name}' is blocked by policy.",
                        rule_id="deny_sensitive_file",
                    )
            if tool_name == "close_application" and (
                not spec.allow_close
                or not spec.process_names
                or any(p.lower() in PROTECTED_PROCESS_NAMES for p in spec.process_names)
            ):
                return PermissionDecision(
                    decision="deny",
                    category=PermissionCategory.DESTRUCTIVE_ACTION,
                    risk_level=RiskLevel.CRITICAL,
                    reason=f"Closing protected application '{spec.alias}' is denied by policy.",
                    rule_id="deny_protected_application",
                )

        # 4c. Official software lookup & mandatory-approval download checks
        if tool_name in {"lookup_official_application", "download_official_application"}:
            app_name = str(arguments.get("app_name", "")).strip()
            if is_prohibited_software_name(app_name):
                return PermissionDecision(
                    decision="deny",
                    category=PermissionCategory.DESTRUCTIVE_ACTION,
                    risk_level=RiskLevel.CRITICAL,
                    reason=f"Software '{app_name}' is prohibited from automated lookup/download by policy.",
                    rule_id="deny_prohibited_software",
                )
            if tool_name == "lookup_official_application":
                return PermissionDecision(
                    decision="allow",
                    category=PermissionCategory.READ_ONLY,
                    risk_level=RiskLevel.LOW,
                    reason=f"Read-only official catalog lookup for '{app_name}'.",
                    rule_id="allow_official_app_lookup",
                )
            pkg_id = str(arguments.get("package_id") or "").strip()
            if pkg_id and not _WINGET_ID_RE.match(pkg_id):
                return PermissionDecision(
                    decision="deny",
                    category=PermissionCategory.EXTERNAL_SIDE_EFFECT,
                    risk_level=RiskLevel.HIGH,
                    reason=f"Invalid winget package ID '{pkg_id}'.",
                    rule_id="deny_invalid_package_id",
                )
            entry = resolve_catalog_entry(app_name)
            resolved_pkg = pkg_id or (entry.winget_id if entry else None)
            install_flag = bool(arguments.get("install", False))
            reason = build_download_confirmation_message(
                app_label=entry.display_name if entry else app_name,
                package_id=resolved_pkg,
                publisher=entry.publisher if entry else None,
                official_homepage=entry.official_url if entry else None,
                download_rel_dir=f"workspace/downloads/{_safe_download_subdir_name(app_name)}",
                install=install_flag,
            )
            return PermissionDecision(
                decision="require_approval",
                category=PermissionCategory.EXTERNAL_SIDE_EFFECT,
                risk_level=RiskLevel.HIGH,
                reason=reason,
                rule_id="approve_software_download",
            )

        # 5. Restricted terminal flag check
        if PermissionCategory.RESTRICTED_COMMAND in required_permissions and not self.config.allow_restricted_terminal:
            return PermissionDecision(
                decision="deny",
                category=PermissionCategory.RESTRICTED_COMMAND,
                risk_level=RiskLevel.HIGH,
                reason="Restricted terminal tool is disabled by configuration.",
                rule_id="deny_terminal_disabled",
            )

        # 6. Approval-required categories
        for perm in required_permissions:
            if perm in self.config.approval_required_categories:
                return PermissionDecision(
                    decision="require_approval",
                    category=perm,
                    risk_level=max(risk_level, RiskLevel.HIGH, key=lambda r: [RiskLevel.LOW, RiskLevel.MEDIUM, RiskLevel.HIGH, RiskLevel.CRITICAL].index(r)),
                    reason=f"Action requires human approval for category '{perm.value}'.",
                    rule_id=f"approve_{perm.value.lower()}",
                )

        # 7. Explicitly allowed categories (default-deny otherwise)
        if required_permissions and all(p in self.config.allowed_categories for p in required_permissions):
            return PermissionDecision(
                decision="allow",
                category=primary_category,
                risk_level=risk_level,
                reason=f"Permitted low-risk action in category '{primary_category.value}'.",
                rule_id=f"allow_{primary_category.value.lower()}",
            )

        return PermissionDecision(
            decision="deny",
            category=primary_category,
            risk_level=RiskLevel.HIGH,
            reason="Default-deny policy: action is not explicitly allowed.",
            rule_id="default_deny",
        )

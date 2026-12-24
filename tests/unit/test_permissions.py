"""Unit tests for the deterministic default-deny PermissionPolicyEngine."""

from __future__ import annotations

from local_agent.schemas.models import PermissionCategory, RiskLevel
from local_agent.security.permissions import PermissionPolicyEngine


def test_allows_low_risk_workspace_read(isolated_config) -> None:
    engine = PermissionPolicyEngine(isolated_config.security, isolated_config.workspace_dir)
    dec = engine.evaluate("read_file", {"path": "notes.txt"}, [PermissionCategory.READ_ONLY], RiskLevel.LOW)
    assert dec.decision == "allow"


def test_denies_path_traversal(isolated_config) -> None:
    engine = PermissionPolicyEngine(isolated_config.security, isolated_config.workspace_dir)
    dec = engine.evaluate("read_file", {"path": "../../secret.txt"}, [PermissionCategory.READ_ONLY], RiskLevel.LOW)
    assert dec.decision == "deny"
    assert dec.rule_id == "deny_path_validation"


def test_denies_sensitive_file(isolated_config) -> None:
    engine = PermissionPolicyEngine(isolated_config.security, isolated_config.workspace_dir)
    dec = engine.evaluate("read_file", {"path": ".env"}, [PermissionCategory.READ_ONLY], RiskLevel.LOW)
    assert dec.decision == "deny"
    assert dec.rule_id == "deny_sensitive_file"


def test_requires_approval_for_file_overwrite(isolated_config) -> None:
    isolated_config.security.human_approval_enabled = True
    target = isolated_config.workspace_dir / "existing.txt"
    target.write_text("old", encoding="utf-8")
    engine = PermissionPolicyEngine(isolated_config.security, isolated_config.workspace_dir)
    dec = engine.evaluate(
        "create_file",
        {"path": "existing.txt", "content": "new", "overwrite": True},
        [PermissionCategory.WORKSPACE_WRITE],
        RiskLevel.MEDIUM,
    )
    assert dec.decision == "require_approval"
    assert dec.rule_id == "approve_file_overwrite"


def test_requires_approval_for_browser_submit_and_sensitive_fill(isolated_config) -> None:
    isolated_config.security.human_approval_enabled = True
    engine = PermissionPolicyEngine(isolated_config.security, isolated_config.workspace_dir)
    click_dec = engine.evaluate(
        "browser_click",
        {"element_id": "el_1"},
        [PermissionCategory.BROWSER_NAVIGATION],
        RiskLevel.MEDIUM,
        browser_element_meta={"text": "Submit Order", "is_submit_like": True},
    )
    assert click_dec.decision == "require_approval"

    fill_dec = engine.evaluate(
        "browser_fill",
        {"element_id": "el_2", "value": "hunter2"},
        [PermissionCategory.BROWSER_NAVIGATION],
        RiskLevel.MEDIUM,
        browser_element_meta={"name": "password", "input_type": "password", "is_sensitive_input": True},
    )
    assert fill_dec.decision == "require_approval"


def test_denies_destructive_and_emergency_stop(isolated_config) -> None:
    engine = PermissionPolicyEngine(isolated_config.security, isolated_config.workspace_dir)
    dec = engine.evaluate("delete_all", {}, [PermissionCategory.DESTRUCTIVE_ACTION], RiskLevel.CRITICAL)
    assert dec.decision == "deny"

    isolated_config.security.emergency_stop_file.write_text("STOP", encoding="utf-8")
    dec2 = engine.evaluate("list_directory", {"path": "."}, [PermissionCategory.READ_ONLY], RiskLevel.LOW)
    assert dec2.decision == "deny"
    assert dec2.rule_id == "emergency_stop"

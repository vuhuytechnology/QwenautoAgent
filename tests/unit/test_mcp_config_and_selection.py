"""Unit tests for MCP configuration validation, metadata-driven tool selection, and redaction."""

from __future__ import annotations

import pytest
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from local_agent.agent.graph import build_default_registry
from local_agent.config import MCPConfig, MCPServerConfig, MCPToolPolicyConfig, load_config
from local_agent.context.manager import ContextManager, score_tool_relevance
from local_agent.schemas.models import PermissionCategory, RiskLevel, ToolCategory
from local_agent.security.validators import SecretRedactor
from local_agent.tools.base import BaseTool
from local_agent.tools.browser import build_browser_tools
from local_agent.tools.filesystem import build_filesystem_tools
from local_agent.tools.terminal import build_terminal_tools


class _IssuesIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    owner: str = Field(description="Repository owner.")
    repo: str = Field(description="Repository name.")
    state: str = Field(default="open", description="Issue state.")


class _CalendarIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    date: str = Field(description="Meeting date.")


class _DummyOut(BaseModel):
    content: list[dict] = []


def _noop(args, ctx):
    return _DummyOut(), [], False


def test_default_config_disables_mcp_and_keeps_default_tools(
    project_root, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("LOCAL_AGENT_MCP_CONFIG", raising=False)
    monkeypatch.delenv("LOCAL_AGENT_MCP_ENABLED", raising=False)
    cfg = load_config(project_root=project_root, load_env_file=False)
    assert cfg.mcp.enabled is False
    registry = build_default_registry(cfg)
    tools = registry.list_tools()
    assert len(tools) == 23
    assert all(t.source == "local" for t in tools)
    names = {t.name for t in tools}
    assert {
        "check_application_status",
        "open_application",
        "close_application",
        "lookup_official_application",
        "download_official_application",
    }.issubset(names)


def test_mcp_config_validation_rejects_bad_names_and_duplicates() -> None:
    with pytest.raises(ValidationError):
        MCPServerConfig(name="bad__name", command="python")

    with pytest.raises(ValidationError):
        MCPServerConfig(
            name="tracker",
            command="python",
            env_vars=["TOKEN=secret_value"],
        )

    with pytest.raises(ValidationError):
        MCPServerConfig(
            name="tracker",
            command="python",
            allowed_tools=[
                MCPToolPolicyConfig(name="list_issues"),
                MCPToolPolicyConfig(name="list_issues"),
            ],
        )

    with pytest.raises(ValidationError):
        MCPConfig(
            enabled=True,
            servers=[
                MCPServerConfig(name="dup", command="python"),
                MCPServerConfig(name="dup", command="python"),
            ],
        )

    read_policy = MCPToolPolicyConfig(
        name="list_issues",
        required_permissions=[PermissionCategory.READ_ONLY],
        risk_level=RiskLevel.LOW,
    )
    assert read_policy.resolved_idempotent() is True

    write_policy = MCPToolPolicyConfig(
        name="create_issue",
        required_permissions=[PermissionCategory.EXTERNAL_SIDE_EFFECT],
        risk_level=RiskLevel.HIGH,
    )
    assert write_policy.resolved_idempotent() is False


def test_generic_metadata_selection_for_vietnamese_prompt(isolated_config) -> None:
    issues_tool = BaseTool(
        name="tracker__list_issues",
        remote_name="list_issues",
        description="List issues for a repository (owner/repo) filtered by state.",
        input_schema=_IssuesIn,
        output_schema=_DummyOut,
        category=ToolCategory.MCP,
        risk_level=RiskLevel.LOW,
        required_permissions=[PermissionCategory.READ_ONLY],
        timeout_seconds=15.0,
        handler=_noop,
        source="mcp:tracker",
        keywords=["issue", "issues", "repo"],
    )
    calendar_tool = BaseTool(
        name="cal__list_events",
        remote_name="list_events",
        description="List calendar meetings and invites for a date.",
        input_schema=_CalendarIn,
        output_schema=_DummyOut,
        category=ToolCategory.MCP,
        risk_level=RiskLevel.LOW,
        required_permissions=[PermissionCategory.READ_ONLY],
        timeout_seconds=15.0,
        handler=_noop,
        source="mcp:cal",
    )
    all_tools = build_filesystem_tools() + build_browser_tools() + build_terminal_tools() + [
        issues_tool,
        calendar_tool,
    ]
    prompt = "Liệt kê các issue đang mở của repo owner/repo và lưu vào issues.md trong workspace."
    assert score_tool_relevance(issues_tool, prompt) > 0
    assert score_tool_relevance(calendar_tool, prompt) == 0

    cm = ContextManager(isolated_config.model, isolated_config.agent)
    cats = cm.classify_categories(prompt, all_tools=all_tools)
    assert ToolCategory.MCP in cats
    assert ToolCategory.FILESYSTEM in cats
    assert ToolCategory.BROWSER not in cats
    assert ToolCategory.TERMINAL not in cats

    selected = cm.select_tool_names(all_tools, cats, query_text=prompt)
    assert "tracker__list_issues" in selected
    assert "create_file" in selected
    assert "cal__list_events" not in selected
    assert "browser_open" not in selected
    assert "run_restricted_command" not in selected


def test_secret_redactor_scrubs_github_pat_tokens() -> None:
    text = "err token=github_pat_FAKE_SECRET_1234567890abcdef and ghp_abcdefghijklmnopqrstuvwxyz1234"
    redacted = SecretRedactor.redact_text(text)
    assert "FAKE_SECRET" not in redacted
    assert "abcdefghijklmnopqrstuvwxyz1234" not in redacted


def test_context_manager_compacts_bulky_mcp_json_lists_without_losing_later_items(isolated_config) -> None:
    import json

    from local_agent.schemas.models import ToolExecutionResult, ToolStatus

    cm = ContextManager(isolated_config.model, isolated_config.agent)
    bulky_items = [
        {
            "number": i,
            "title": f"Real Issue #{i}",
            "html_url": f"https://example.invalid/owner/repo/issues/{i}",
            "state": "open",
            "node_id": "N" * 400,
            "events_url": "https://example.invalid/events/" + "x" * 400,
            "body": "B" * 2000,
        }
        for i in (101, 102, 103)
    ]
    res = ToolExecutionResult(
        call_id="c1",
        tool_name="tracker__list_issues",
        status=ToolStatus.SUCCESS,
        data={"content": [{"type": "text", "text": json.dumps(bulky_items)}], "is_error": False},
        untrusted_content=True,
    )
    obs, _ = cm.format_tool_observation(res, task_id="t_compact")
    assert "[COMPACTED]" in obs
    for i in (101, 102, 103):
        assert f"Real Issue #{i}" in obs
        assert f"https://example.invalid/owner/repo/issues/{i}" in obs
    assert "node_id" not in obs

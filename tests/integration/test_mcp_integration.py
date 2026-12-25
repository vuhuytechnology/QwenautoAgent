"""Integration tests verifying real stdio MCP integration, allowlists, permissions, and error integrity.

NOTE: These tests launch a REAL stdio MCP subprocess (`tests/fixtures/mock_issues_mcp_server.py`)
using the official `mcp` Python SDK (`2.4.1`). Workflow tests use a scripted `FakeModelProvider`
for deterministic, repeatable execution without requiring a live LLM or real GitHub credentials.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

from local_agent.agent.graph import AgentRunner, build_default_registry
from local_agent.config import (
    MCPConfig,
    MCPServerConfig,
    MCPToolPolicyConfig,
)
from local_agent.mcp.client import MCPConfigurationError, MCPToolAdapter
from local_agent.models.provider import BaseModelProvider
from local_agent.schemas.models import (
    ModelResponse,
    NormalizedToolCall,
    PermissionCategory,
    RiskLevel,
    TaskStatus,
    ToolStatus,
)

MOCK_SERVER = Path(__file__).resolve().parents[1] / "fixtures" / "mock_issues_mcp_server.py"
VIETNAMESE_PROMPT = "Liệt kê các issue đang mở của repo owner/repo và lưu vào issues.md trong workspace."


class FakeModelProvider(BaseModelProvider):
    """Scripted deterministic model provider asserting that expected tools are actually exposed."""

    def __init__(self, config: Any, responses: list[ModelResponse]) -> None:
        super().__init__(config)
        self._responses = list(responses)
        self.calls = 0
        self.seen_tool_names: list[list[str]] = []

    def generate(
        self,
        messages: list[dict[str, Any]],
        *,
        system_prompt: str = "",
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
    ) -> ModelResponse:
        self.seen_tool_names.append(
            [t["function"]["name"] for t in (tools or []) if isinstance(t, dict) and "function" in t]
        )
        if self.calls >= len(self._responses):
            return ModelResponse(content="Done.", model_name="fake")
        resp = self._responses[self.calls]
        self.calls += 1
        return resp

    def health_check(self) -> dict[str, Any]:
        return {"provider": "fake", "server_reachable": True, "model_available": True, "supports_tools": True}


def _write_mcp_yaml(path: Path, data: dict[str, Any]) -> Path:
    path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return path


def _tracker_mcp_config(
    *,
    allowed_tools: list[MCPToolPolicyConfig] | None = None,
    command: str | None = None,
    args: list[str] | None = None,
    env_vars: list[str] | None = None,
) -> MCPConfig:
    return MCPConfig(
        enabled=True,
        servers=[
            MCPServerConfig(
                name="tracker",
                enabled=True,
                transport="stdio",
                command=command or sys.executable,
                args=args if args is not None else [str(MOCK_SERVER)],
                env_vars=env_vars if env_vars is not None else ["MOCK_MCP_MODE"],
                startup_timeout_seconds=15.0,
                allowed_tools=allowed_tools
                if allowed_tools is not None
                else [
                    MCPToolPolicyConfig(
                        name="list_issues",
                        required_permissions=[PermissionCategory.READ_ONLY],
                        risk_level=RiskLevel.LOW,
                        idempotent=True,
                        keywords=["issue", "issues", "repo"],
                    )
                ],
            )
        ],
    )


def test_cli_local_agent_tools_shows_prefixed_allowlisted_mcp_tool(tmp_path: Path, project_root: Path) -> None:
    mcp_yaml = _write_mcp_yaml(
        tmp_path / "mcp_test.yaml",
        {
            "enabled": True,
            "servers": [
                {
                    "name": "tracker",
                    "enabled": True,
                    "transport": "stdio",
                    "command": sys.executable,
                    "args": [str(MOCK_SERVER)],
                    "env_vars": ["MOCK_MCP_MODE"],
                    "allowed_tools": [
                        {
                            "name": "list_issues",
                            "required_permissions": ["READ_ONLY"],
                            "risk_level": "LOW",
                            "idempotent": True,
                        }
                    ],
                }
            ],
        },
    )
    cli_exe = project_root / ".venv" / "Scripts" / "local-agent.exe"
    proc = subprocess.run(
        [str(cli_exe), "tools", "--mcp-config", str(mcp_yaml)],
        cwd=str(project_root),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    assert "tracker__list_issues" in proc.stdout
    assert "source=mcp:tracker" in proc.stdout
    assert "risk=LOW" in proc.stdout
    assert "perms=READ_ONLY" in proc.stdout
    assert "create_issue" not in proc.stdout
    assert "delete_repo" not in proc.stdout


def test_invalid_command_and_invalid_tool_report_server_and_cause(
    isolated_config, tmp_path: Path, project_root: Path
) -> None:
    # 1. Invalid command
    bad_cmd_cfg = isolated_config.model_copy(
        update={"mcp": _tracker_mcp_config(command="nonexistent_mcp_cmd_xyz_12345", args=[])}
    )
    with pytest.raises(MCPConfigurationError) as exc_info:
        build_default_registry(bad_cmd_cfg)
    assert "tracker" in str(exc_info.value)
    assert "nonexistent_mcp_cmd_xyz_12345" in str(exc_info.value)

    # 2. Invalid allowed tool name via CLI
    bad_tool_yaml = _write_mcp_yaml(
        tmp_path / "mcp_bad_tool.yaml",
        {
            "enabled": True,
            "servers": [
                {
                    "name": "tracker",
                    "enabled": True,
                    "transport": "stdio",
                    "command": sys.executable,
                    "args": [str(MOCK_SERVER)],
                    "allowed_tools": [{"name": "does_not_exist_tool"}],
                }
            ],
        },
    )
    cli_exe = project_root / ".venv" / "Scripts" / "local-agent.exe"
    proc = subprocess.run(
        [str(cli_exe), "tools", "--mcp-config", str(bad_tool_yaml)],
        cwd=str(project_root),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 1
    assert "tracker" in proc.stderr
    assert "does_not_exist_tool" in proc.stderr
    assert "list_issues" in proc.stderr


def test_vietnamese_workflow_reads_mcp_issues_and_writes_issues_md(
    isolated_config, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MOCK_MCP_MODE", "default")
    cfg = isolated_config.model_copy(update={"mcp": _tracker_mcp_config()})
    registry = build_default_registry(cfg)

    expected_md = (
        "# Open Issues for owner/repo\n\n"
        "- Fix memory leak in worker pool: https://example.invalid/owner/repo/issues/101\n"
        "- Support Vietnamese prompt filtering: https://example.invalid/owner/repo/issues/102\n"
    )
    provider = FakeModelProvider(
        cfg.model,
        [
            ModelResponse(
                tool_calls=[
                    NormalizedToolCall(
                        call_id="c1",
                        name="tracker__list_issues",
                        arguments={"owner": "owner", "repo": "repo", "state": "open"},
                    )
                ]
            ),
            ModelResponse(
                tool_calls=[
                    NormalizedToolCall(
                        call_id="c2",
                        name="create_file",
                        arguments={"path": "issues.md", "content": expected_md},
                    )
                ]
            ),
            ModelResponse(content="Đã liệt kê 2 issue đang mở và lưu vào issues.md."),
        ],
    )
    runner = AgentRunner(cfg, model_provider=provider, tool_registry=registry, enable_browser=False)
    try:
        state = runner.run(VIETNAMESE_PROMPT, session_id="s_mcp_vi")
    finally:
        runner.close()

    assert state["task_status"] == TaskStatus.COMPLETED.value
    # Verify ContextManager actually exposed both the prefixed MCP tool and create_file
    assert any("tracker__list_issues" in names for names in provider.seen_tool_names)
    assert any("create_file" in names for names in provider.seen_tool_names)
    # Verify browser/terminal tools were filtered out to keep context compact
    assert all("browser_open" not in names for names in provider.seen_tool_names)

    # Verify raw stdio MCP response contained both fixed issues
    mcp_res = next(r for r in state["tool_results"] if r["tool_name"] == "tracker__list_issues")
    assert mcp_res["status"] == ToolStatus.SUCCESS.value
    issues_data = json.loads(mcp_res["data"]["content"][0]["text"])
    assert len(issues_data) == 2

    # Verify output file on disk contains both exact titles & URLs
    issues_file = cfg.workspace_dir / "issues.md"
    assert issues_file.is_file()
    content = issues_file.read_text(encoding="utf-8")
    for issue in issues_data:
        assert issue["title"] in content
        assert issue["url"] in content


def test_natural_issue_count_uses_read_only_mcp_tool(isolated_config) -> None:
    cfg = isolated_config.model_copy(update={"mcp": _tracker_mcp_config()})
    provider = FakeModelProvider(cfg.model, [
        ModelResponse(tool_calls=[NormalizedToolCall(
            call_id="issues", name="tracker__list_issues", arguments={"owner": "owner", "repo": "repo"}
        )]),
        ModelResponse(content="Có 2 issue đang mở."),
    ])
    runner = AgentRunner(cfg, model_provider=provider, enable_browser=False)
    try:
        state = runner.run("Repo owner/repo hiện tại có bao nhiêu issue?")
    finally:
        runner.close()
    assert state["request_intent"] == "lookup"
    assert state["task_status"] == TaskStatus.COMPLETED.value
    assert provider.seen_tool_names[0] == ["tracker__list_issues"]
    assert state["tool_results"][0]["status"] == ToolStatus.SUCCESS.value


@pytest.mark.parametrize("prompt", [
    "3 repo có nhiều star nhất github hiện tại, đưa cho tôi",
    "tìm 3 repo github nhiều sao nhất hiện tại cho tôi",
])
def test_natural_repo_ranking_without_mcp_explains_setup(isolated_config, prompt) -> None:
    provider = FakeModelProvider(isolated_config.model, [])
    runner = AgentRunner(isolated_config, model_provider=provider, enable_browser=False)
    try:
        state = runner.run(prompt)
    finally:
        runner.close()
    assert state["task_status"] == TaskStatus.FAILED.value
    assert "mcp.github.yaml" in state["final_response"]
    assert not provider.seen_tool_names


def test_repo_ranking_with_only_issue_tool_does_not_search_files_or_issues(isolated_config) -> None:
    cfg = isolated_config.model_copy(update={"mcp": _tracker_mcp_config()})
    provider = FakeModelProvider(cfg.model, [])
    runner = AgentRunner(cfg, model_provider=provider, enable_browser=False)
    try:
        state = runner.run("Tìm 3 repo GitHub nhiều sao nhất")
    finally:
        runner.close()
    assert state["request_intent"] == "lookup"
    assert state["task_status"] == TaskStatus.FAILED.value
    assert not state["tool_results"]
    assert not provider.seen_tool_names


@pytest.mark.parametrize(("filtered", "items", "expected_status"), [
    (False, [{"full_name": "demo/z"}, {"full_name": "demo/a"}, {"full_name": "demo/b"}], TaskStatus.COMPLETED),
    (False, [], TaskStatus.FAILED),
    (True, [], TaskStatus.FAILED),
    (False, [{"title": "missing full_name"}], TaskStatus.FAILED),
])
def test_ranked_repo_search_uses_typed_pagination_and_verified_rows(
    isolated_config, filtered, items, expected_status
) -> None:
    registry = build_default_registry(isolated_config)
    calls = []

    def search(name, arguments):
        calls.append(arguments)
        return {"content": [{"type": "text", "text": json.dumps({"items": items, "incomplete_results": False})}]}

    registry.register(MCPToolAdapter.to_base_tool(
        name="github__search_repositories", remote_name="search_repositories", description="Search GitHub repos",
        input_schema={"properties": {"query": {"type": "string"}, "page": {"type": "integer"},
                                     "perPage": {"type": "integer"}}, "required": ["query"]},
        invoker=search, required_permissions=[PermissionCategory.READ_ONLY], idempotent=True,
    ))
    malformed_call = NormalizedToolCall(
        call_id="wrong-pagination", name="github__search_repositories",
        arguments={"query": "language:python sort:stars-desc perPage:3"},
    )
    provider = FakeModelProvider(isolated_config.model, [
        ModelResponse(tool_calls=[malformed_call]), ModelResponse(content="Invented fallback: facebook/react"),
    ])
    runner = AgentRunner(isolated_config, model_provider=provider, tool_registry=registry, enable_browser=False)
    try:
        prompt = "tìm 3 repo nhiều sao nhất trên github cho tôi"
        state = runner.run(prompt + (" dùng Python" if filtered else ""))
    finally:
        runner.close()
    query = "language:python sort:stars-desc" if filtered else "is:public stars:>0 sort:stars-desc"
    assert calls == [{"query": query, "page": 1, "perPage": 3}]
    assert provider.calls == int(filtered)
    assert state["task_status"] == expected_status.value
    assert "facebook/react" not in state["final_response"]
    if expected_status == TaskStatus.COMPLETED:
        names = [item["full_name"] for item in items]
        positions = [state["final_response"].index(name) for name in names]
        assert positions == sorted(positions)
    elif not items:
        assert "0 repository" in state["final_response"]


def test_mcp_permission_guard_requires_approval_for_external_write_and_denies_destructive(
    isolated_config, monkeypatch: pytest.MonkeyPatch
) -> None:
    isolated_config.security.human_approval_enabled = True
    monkeypatch.setenv("MOCK_MCP_MODE", "default")
    cfg = isolated_config.model_copy(
        update={
            "mcp": _tracker_mcp_config(
                allowed_tools=[
                    MCPToolPolicyConfig(
                        name="create_issue",
                        required_permissions=[PermissionCategory.EXTERNAL_SIDE_EFFECT],
                        risk_level=RiskLevel.HIGH,
                        keywords=["create", "issue"],
                    ),
                    MCPToolPolicyConfig(
                        name="delete_repo",
                        required_permissions=[PermissionCategory.DESTRUCTIVE_ACTION],
                        risk_level=RiskLevel.CRITICAL,
                        keywords=["delete", "repo"],
                    ),
                ]
            )
        }
    )
    registry = build_default_registry(cfg)

    # 1. EXTERNAL_SIDE_EFFECT pauses at human_approval and succeeds after resume(approve)
    p_write = FakeModelProvider(
        cfg.model,
        [
            ModelResponse(
                tool_calls=[
                    NormalizedToolCall(
                        call_id="w1",
                        name="tracker__create_issue",
                        arguments={"owner": "owner", "repo": "repo", "title": "New bug"},
                    )
                ]
            ),
            ModelResponse(content="Created issue #999 after approval."),
        ],
    )
    r_write = AgentRunner(cfg, model_provider=p_write, tool_registry=registry, enable_browser=False)
    try:
        paused = r_write.run("Create issue in owner/repo", session_id="s_mcp_write")
        assert paused["task_status"] == TaskStatus.AWAITING_APPROVAL.value
        assert paused["pending_interrupt"]["tool_name"] == "tracker__create_issue"
        done = r_write.resume("s_mcp_write", {"approved": True, "comment": "ok"})
        assert done["task_status"] == TaskStatus.COMPLETED.value
        assert done["tool_results"][-1]["status"] == ToolStatus.SUCCESS.value
    finally:
        r_write.close()

    # 2. DESTRUCTIVE_ACTION is denied by permission_guard
    p_del = FakeModelProvider(
        cfg.model,
        [
            ModelResponse(
                tool_calls=[
                    NormalizedToolCall(
                        call_id="d1",
                        name="tracker__delete_repo",
                        arguments={"owner": "owner", "repo": "repo"},
                    )
                ]
            )
        ],
    )
    r_del = AgentRunner(cfg, model_provider=p_del, tool_registry=registry, enable_browser=False)
    try:
        denied = r_del.run("Delete repo owner/repo", session_id="s_mcp_del")
        assert denied["task_status"] == TaskStatus.FAILED.value
        assert denied["tool_results"][-1]["status"] == ToolStatus.DENIED.value
    finally:
        r_del.close()


def test_empty_list_vs_is_error_true_produce_distinct_outcomes_and_redact_secrets(
    isolated_config, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Sub-case A: Valid empty list (is_error=False) -> SUCCESS / COMPLETED
    monkeypatch.setenv("MOCK_MCP_MODE", "empty")
    cfg_empty = isolated_config.model_copy(update={"mcp": _tracker_mcp_config()})
    reg_empty = build_default_registry(cfg_empty)
    p_empty = FakeModelProvider(
        cfg_empty.model,
        [
            ModelResponse(
                tool_calls=[
                    NormalizedToolCall(
                        call_id="e1",
                        name="tracker__list_issues",
                        arguments={"owner": "owner", "repo": "repo", "state": "open"},
                    )
                ]
            ),
            ModelResponse(content="Repo owner/repo hiện có 0 issue đang mở."),
        ],
    )
    r_empty = AgentRunner(cfg_empty, model_provider=p_empty, tool_registry=reg_empty, enable_browser=False)
    try:
        st_empty = r_empty.run("Liệt kê các issue đang mở của repo owner/repo", session_id="s_mcp_empty")
    finally:
        r_empty.close()

    assert st_empty["task_status"] == TaskStatus.COMPLETED.value
    assert st_empty["tool_results"][0]["status"] == ToolStatus.SUCCESS.value
    assert json.loads(st_empty["tool_results"][0]["data"]["content"][0]["text"]) == []

    # Sub-case B: Server returns is_error=True -> ERROR / FAILED (must NOT report 0 issues, must redact token)
    monkeypatch.setenv("MOCK_MCP_MODE", "error")
    cfg_err = isolated_config.model_copy(update={"mcp": _tracker_mcp_config()})
    reg_err = build_default_registry(cfg_err)
    p_err = FakeModelProvider(
        cfg_err.model,
        [
            ModelResponse(
                tool_calls=[
                    NormalizedToolCall(
                        call_id="x1",
                        name="tracker__list_issues",
                        arguments={"owner": "owner", "repo": "repo", "state": "open"},
                    )
                ]
            ),
            # Even if a model hallucinates "0 issues", result_validator MUST reject it and report the error!
            ModelResponse(content="Repo có 0 issue."),
        ],
    )
    r_err = AgentRunner(cfg_err, model_provider=p_err, tool_registry=reg_err, enable_browser=False)
    try:
        st_err = r_err.run(VIETNAMESE_PROMPT, session_id="s_mcp_err")
    finally:
        r_err.close()

    assert st_err["task_status"] == TaskStatus.FAILED.value
    assert st_err["tool_results"][0]["status"] == ToolStatus.ERROR.value
    assert st_err["tool_results"][0]["error_category"] == "mcp_tool_error"
    assert "503" in st_err["final_response"]
    assert "0 issue" not in st_err["final_response"].lower()
    assert "FAKE_SECRET" not in st_err["final_response"]
    assert "FAKE_SECRET" not in (st_err["tool_results"][0].get("error_message") or "")
    assert not (cfg_err.workspace_dir / "issues.md").exists()

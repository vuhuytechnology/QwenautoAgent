"""Integration tests for Package C: local SQLite productivity MCP server & curated MCP configs."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from frontend.helpers import discover_mcp_configs  # noqa: E402

from local_agent.agent.graph import AgentRunner, build_default_registry  # noqa: E402
from local_agent.config import load_config  # noqa: E402
from local_agent.mcp.client import MCPClientManager  # noqa: E402
from local_agent.models.provider import BaseModelProvider  # noqa: E402
from local_agent.schemas.models import (  # noqa: E402
    ModelResponse,
    NormalizedToolCall,
    TaskStatus,
    ToolStatus,
)
from local_agent.tools.base import ToolContext  # noqa: E402


class _ScriptedProvider(BaseModelProvider):
    def __init__(self, config: Any, responses: list[ModelResponse]) -> None:
        super().__init__(config)
        self._responses = list(responses)
        self.calls = 0

    def generate(
        self,
        messages: list[dict[str, Any]],
        *,
        system_prompt: str = "",
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
    ) -> ModelResponse:
        if self.calls >= len(self._responses):
            return ModelResponse(content="Done.", model_name="scripted")
        resp = self._responses[self.calls]
        self.calls += 1
        return resp

    def health_check(self) -> dict[str, Any]:
        return {"provider": "scripted", "server_reachable": True, "model_available": True, "supports_tools": True}


def test_python_command_resolves_to_current_venv_executable() -> None:
    mgr = MCPClientManager(command="python", args=["-V"], server_name="test_py")
    assert Path(mgr.server_params.command).resolve() == Path(sys.executable).resolve()


def test_curated_mcp_configs_valid_zero_secrets_and_discovered(project_root: Path) -> None:
    expected = (
        "mcp.productivity.yaml",
        "mcp.all_local.yaml",
        "mcp.notion.yaml",
        "mcp.google_workspace.yaml",
    )
    discovered_names = {p.name for p in discover_mcp_configs(project_root)}
    for fname in expected:
        assert fname in discovered_names, f"{fname} not discovered by frontend helper"
        cfg_path = project_root / "configs" / fname
        raw = cfg_path.read_text(encoding="utf-8")
        assert "github_pat_" not in raw
        assert "secret_" not in raw
        assert "ntn_" not in raw
        cfg = load_config(project_root=project_root, load_env_file=False, mcp_config_path=cfg_path)
        assert cfg.mcp.enabled is True
        assert len(cfg.mcp.servers) >= 1


def test_cli_tools_lists_all_productivity_mcp_tools(project_root: Path, tmp_path: Path) -> None:
    cli_exe = project_root / ".venv" / "Scripts" / "local-agent.exe"
    env = dict(os.environ)
    env["LOCAL_AGENT_STORAGE_DIR"] = str(tmp_path / "storage")
    env["LOCAL_AGENT_WORKSPACE_DIR"] = str(tmp_path / "workspace")
    env["LOCAL_AGENT_LOGS_DIR"] = str(tmp_path / "logs")

    proc = subprocess.run(
        [str(cli_exe), "tools", "--mcp-config", "configs/mcp.productivity.yaml"],
        cwd=str(project_root),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    for name in (
        "productivity__list_notes",
        "productivity__search_notes",
        "productivity__add_note",
        "productivity__list_tasks",
        "productivity__add_task",
        "productivity__complete_task",
        "productivity__query_readonly_sql",
    ):
        assert name in proc.stdout
    assert "source=mcp:productivity" in proc.stdout


def test_real_productivity_mcp_notes_tasks_and_readonly_sql_guard(
    project_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    storage_dir = tmp_path / "storage"
    ws_dir = tmp_path / "workspace"
    logs_dir = tmp_path / "logs"
    monkeypatch.setenv("LOCAL_AGENT_STORAGE_DIR", str(storage_dir))
    monkeypatch.setenv("LOCAL_AGENT_WORKSPACE_DIR", str(ws_dir))
    monkeypatch.setenv("LOCAL_AGENT_LOGS_DIR", str(logs_dir))

    cfg = load_config(
        project_root=project_root,
        load_env_file=False,
        mcp_config_path=project_root / "configs" / "mcp.productivity.yaml",
    )
    cfg.agent.enable_llm_planner = False
    cfg.ensure_runtime_dirs()
    reg = build_default_registry(cfg)
    ctx = ToolContext(workspace_root=cfg.workspace_dir, config=cfg)

    # 1. Add note via real stdio MCP & workflow write report
    provider = _ScriptedProvider(
        cfg.model,
        [
            ModelResponse(
                tool_calls=[
                    NormalizedToolCall(
                        call_id="n1",
                        name="productivity__add_note",
                        arguments={"title": "Sprint Plan", "body": "Ship NOTE_TOKEN_8821", "tags": "work"},
                    )
                ]
            ),
            ModelResponse(
                tool_calls=[
                    NormalizedToolCall(
                        call_id="n2",
                        name="productivity__search_notes",
                        arguments={"query": "NOTE_TOKEN_8821"},
                    )
                ]
            ),
            ModelResponse(
                tool_calls=[
                    NormalizedToolCall(
                        call_id="w1",
                        name="create_file",
                        arguments={"path": "notes_report.md", "content": "# Notes\nShip NOTE_TOKEN_8821\n"},
                    )
                ]
            ),
            ModelResponse(content="Đã thêm ghi chú, tìm lại và lưu notes_report.md."),
        ],
    )
    runner = AgentRunner(cfg, model_provider=provider, tool_registry=reg, enable_browser=False)
    try:
        state = runner.run(
            "Thêm ghi chú Sprint Plan rồi tìm ghi chú và lưu vào notes_report.md",
            session_id="s_mcp_prod_notes",
        )
    finally:
        runner.close()

    assert state["task_status"] == TaskStatus.COMPLETED.value
    assert "NOTE_TOKEN_8821" in (ws_dir / "notes_report.md").read_text(encoding="utf-8")

    # 2. Task lifecycle: add -> list -> complete
    r_add = reg.execute("productivity__add_task", {"title": "Review PR", "priority": "high"}, ctx)
    assert r_add.status == ToolStatus.SUCCESS
    task_payload = json.loads(r_add.data["content"][0]["text"])
    tid = task_payload["task"]["id"]

    r_open = reg.execute("productivity__list_tasks", {"status": "open"}, ctx)
    assert r_open.status == ToolStatus.SUCCESS
    assert any(t["id"] == tid for t in json.loads(r_open.data["content"][0]["text"])["tasks"])

    r_done = reg.execute("productivity__complete_task", {"task_id": tid}, ctx)
    assert r_done.status == ToolStatus.SUCCESS
    assert json.loads(r_done.data["content"][0]["text"])["task"]["status"] == "completed"

    # 3. Read-only SQL allows SELECT and blocks destructive SQL
    r_sel = reg.execute(
        "productivity__query_readonly_sql",
        {"sql": "SELECT title FROM notes"},
        ctx,
    )
    assert r_sel.status == ToolStatus.SUCCESS
    sel_data = json.loads(r_sel.data["content"][0]["text"])
    assert sel_data["row_count"] == 1
    assert sel_data["rows"][0]["title"] == "Sprint Plan"

    for bad_sql in ("DROP TABLE notes", "DELETE FROM notes", "SELECT 1; DROP TABLE notes"):
        r_bad = reg.execute("productivity__query_readonly_sql", {"sql": bad_sql}, ctx)
        assert r_bad.status == ToolStatus.ERROR, f"Expected error for SQL: {bad_sql}"

    # Verify table intact after blocked destructive queries
    r_verify = reg.execute("productivity__list_notes", {}, ctx)
    assert r_verify.status == ToolStatus.SUCCESS
    assert json.loads(r_verify.data["content"][0]["text"])["count"] == 1

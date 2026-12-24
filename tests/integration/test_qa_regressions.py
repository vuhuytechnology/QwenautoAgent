"""Comprehensive QA regression suite covering BUG-01 through BUG-10 and all 8 QA areas."""

from __future__ import annotations

import http.server
import json
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from local_agent.agent.graph import AgentRunner, build_default_registry
from local_agent.agent.nodes.planner import _desktop_sequence
from local_agent.config import (
    MCPConfig,
    MCPServerConfig,
    MCPToolPolicyConfig,
    load_config,
)
from local_agent.context.manager import ContextManager
from local_agent.models.provider import BaseModelProvider
from local_agent.schemas.models import (
    ModelResponse,
    NormalizedToolCall,
    PermissionCategory,
    RiskLevel,
    TaskStatus,
    ToolStatus,
)
from local_agent.tools import applications as app_tools
from local_agent.tools.base import ToolContext
from local_agent.tools.browser import BrowserSessionManager, register_browser_tools
from local_agent.tools.filesystem import register_filesystem_tools
from local_agent.tools.registry import ToolRegistry
from local_agent.tools.terminal import register_terminal_tools

MOCK_SERVER = Path(__file__).resolve().parents[1] / "fixtures" / "mock_issues_mcp_server.py"


class ScriptedProvider(BaseModelProvider):
    """Scripted model provider capturing the exact tool list exposed on each turn."""

    def __init__(self, config: Any, responses: list[ModelResponse]) -> None:
        super().__init__(config)
        self._responses = list(responses)
        self.idx = 0
        self.seen_tools: list[list[str]] = []

    def generate(
        self,
        messages: list[dict[str, Any]],
        *,
        system_prompt: str = "",
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
    ) -> ModelResponse:
        self.seen_tools.append(
            [t["function"]["name"] for t in (tools or []) if isinstance(t, dict) and "function" in t]
        )
        if self.idx >= len(self._responses):
            return ModelResponse(content="Done.", model_name="scripted")
        resp = self._responses[self.idx]
        self.idx += 1
        return resp

    def health_check(self) -> dict[str, Any]:
        return {"provider": "scripted", "server_reachable": True, "model_available": True, "supports_tools": True}


class DynamicIssuesWriterProvider(BaseModelProvider):
    """Dynamic model provider reading the real MCP tool output message and writing issues.md."""

    def __init__(self, config: Any) -> None:
        super().__init__(config)
        self.turn = 0

    def generate(
        self,
        messages: list[dict[str, Any]],
        *,
        system_prompt: str = "",
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
    ) -> ModelResponse:
        self.turn += 1
        if self.turn == 1:
            return ModelResponse(
                tool_calls=[
                    NormalizedToolCall(
                        call_id="m1",
                        name="tracker__list_issues",
                        arguments={"owner": "acme", "repo": "demo", "state": "open"},
                    )
                ]
            )
        if self.turn == 2:
            tool_msg = next((m["content"] for m in reversed(messages) if m.get("role") == "tool"), "")
            # Extract JSON payload inside <untrusted_data> block
            start = tool_msg.find("{")
            end = tool_msg.rfind("}")
            outer = json.loads(tool_msg[start : end + 1])
            issues = json.loads(outer["content"][0]["text"])
            lines = ["# Open Issues"]
            for issue in issues:
                lines.append(f"- {issue['title']}: {issue['url']}")
            return ModelResponse(
                tool_calls=[
                    NormalizedToolCall(
                        call_id="w1",
                        name="create_file",
                        arguments={"path": "issues.md", "content": "\n".join(lines) + "\n"},
                    )
                ]
            )
        return ModelResponse(content="Saved dynamic issues report to issues.md.")

    def health_check(self) -> dict[str, Any]:
        return {"provider": "dynamic", "server_reachable": True, "model_available": True, "supports_tools": True}


def test_bug01_and_bug07_env_path_rebasing_and_log_handle_cleanup(
    tmp_path: Path, project_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "ws"
    st = tmp_path / "st"
    lg = tmp_path / "lg"
    monkeypatch.setenv("LOCAL_AGENT_WORKSPACE_DIR", str(ws))
    monkeypatch.setenv("LOCAL_AGENT_STORAGE_DIR", str(st))
    monkeypatch.setenv("LOCAL_AGENT_LOGS_DIR", str(lg))
    cfg = load_config(project_root=project_root, load_env_file=False)
    for derived in (
        cfg.workspace_dir,
        cfg.storage_dir,
        cfg.logs_dir,
        cfg.memory.checkpoint_db_path,
        cfg.memory.state_db_path,
        cfg.memory.artifacts_dir,
        cfg.browser.profile_dir,
        cfg.security.emergency_stop_file,
        cfg.logging.jsonl_log_path,
    ):
        assert derived.resolve().is_relative_to(tmp_path.resolve()), f"{derived} escaped {tmp_path}"

    # Verify AgentRunner logs to its configured temp log path and releases handle on close()
    runner = AgentRunner(
        cfg,
        model_provider=ScriptedProvider(cfg.model, [ModelResponse(content="Hi")]),
        enable_browser=False,
    )
    try:
        runner.run("alo", session_id="s_log_check")
    finally:
        runner.close()
    assert cfg.logging.jsonl_log_path.is_file()
    # Must be deletable immediately on Windows without [WinError 32]
    cfg.logging.jsonl_log_path.unlink()


def test_bug02_negation_prevents_desktop_tool_exposure_and_anti_hallucination(isolated_config) -> None:
    for phrase in ("đừng đóng Steam", "đừng mở Steam", "không đóng discord", "don't close Steam"):
        provider = ScriptedProvider(
            isolated_config.model,
            [ModelResponse(content="Đã hiểu, tôi sẽ không thực hiện thao tác đó.")],
        )
        runner = AgentRunner(isolated_config, model_provider=provider, enable_browser=False)
        try:
            st = runner.run(phrase, session_id=f"neg_{abs(hash(phrase)) % 10000}")
        finally:
            runner.close()
        assert st["task_status"] == TaskStatus.COMPLETED.value
        assert st["iteration_count"] == 1
        assert st["anti_hallucination_rejections"] == 0
        assert st["tool_results"] == []
        assert provider.seen_tools == [[]]


def test_bug03_and_bug09_desktop_sequences_and_intentional_reopen(isolated_config, monkeypatch) -> None:
    aliases = {a.alias for a in isolated_config.security.allowed_applications}
    cases = [
        (
            "mở lại discord lên, sau đó đóng setting đi, tôi đóng steam đi",
            [("open_application", "discord"), ("close_application", "settings"), ("close_application", "steam")],
        ),
        (
            "Mở Discord rồi đóng Settings và đóng Steam",
            [("open_application", "discord"), ("close_application", "settings"), ("close_application", "steam")],
        ),
        (
            "mở Notepad rồi đóng Notepad rồi mở lại Notepad",
            [("open_application", "notepad"), ("close_application", "notepad"), ("open_application", "notepad")],
        ),
        (
            "mở ứng dụng notepad rồi đóng ứng dụng notepad",
            [("open_application", "notepad"), ("close_application", "notepad")],
        ),
    ]
    for prompt, expected in cases:
        seq = _desktop_sequence(prompt, aliases)
        assert seq is not None, f"Failed to parse sequence: {prompt}"
        assert [(s["application_tool"], s["app_name"]) for s in seq] == expected

    # Conditional and negated phrases MUST NOT hit unconditional fast-path
    assert _desktop_sequence("nếu Discord chưa mở thì mở Discord", aliases) is None
    assert _desktop_sequence("đừng đóng Steam rồi đóng Notepad", aliases) is None

    # BUG-03: LLM-driven workflow (non-sequence phrasing) executing open X -> close X -> open X
    reg = build_default_registry(isolated_config)
    calls: list[tuple[str, str]] = []

    def h_open(args, ctx):
        calls.append(("open", args.app_name))
        return app_tools.OpenApplicationOutput(
            app_name=args.app_name, executable="mock", pid=len(calls), launched=True, verified_running=True
        ), [], False

    def h_close(args, ctx):
        calls.append(("close", args.app_name))
        return app_tools.CloseApplicationOutput(
            app_name=args.app_name, process_names=["notepad.exe"], closed=True, was_running=True,
            terminated_pids=[1], remaining_running=False, message="Closed."
        ), [], False

    monkeypatch.setattr(reg.get("open_application"), "handler", h_open)
    monkeypatch.setattr(reg.get("close_application"), "handler", h_close)
    provider = ScriptedProvider(
        isolated_config.model,
        [
            ModelResponse(tool_calls=[NormalizedToolCall(call_id="1", name="open_application", arguments={"app_name": "notepad"})]),
            ModelResponse(tool_calls=[NormalizedToolCall(call_id="2", name="close_application", arguments={"app_name": "notepad"})]),
            ModelResponse(tool_calls=[NormalizedToolCall(call_id="3", name="open_application", arguments={"app_name": "notepad"})]),
            ModelResponse(content="Done."),
        ],
    )
    runner = AgentRunner(isolated_config, tool_registry=reg, model_provider=provider, enable_browser=False)
    try:
        st = runner.run("Hãy mở notepad, kiểm tra xong rồi đóng notepad và mở lại notepad giúp tôi", session_id="s_reopen")
    finally:
        runner.close()
    assert st["task_status"] == TaskStatus.COMPLETED.value
    assert calls == [("open", "notepad"), ("close", "notepad"), ("open", "notepad")]


def test_bug04_mid_sequence_failure_marks_failed_and_skipped(isolated_config, monkeypatch) -> None:
    # 4a: step 2 process remains alive
    reg_a = build_default_registry(isolated_config)
    calls_a: list[tuple[str, str]] = []

    def h_open(args, ctx):
        calls_a.append(("open", args.app_name))
        return app_tools.OpenApplicationOutput(
            app_name=args.app_name, executable="mock", pid=1, launched=True, verified_running=True
        ), [], False

    def h_close_alive(args, ctx):
        calls_a.append(("close", args.app_name))
        return app_tools.CloseApplicationOutput(
            app_name=args.app_name, process_names=["SystemSettings.exe"], closed=False, was_running=True,
            terminated_pids=[], remaining_running=True, message="Process still running: [99]."
        ), [], False

    monkeypatch.setattr(reg_a.get("open_application"), "handler", h_open)
    monkeypatch.setattr(reg_a.get("close_application"), "handler", h_close_alive)
    r_a = AgentRunner(isolated_config, tool_registry=reg_a, model_provider=ScriptedProvider(isolated_config.model, []), enable_browser=False)
    try:
        st_a = r_a.run("mở lại discord lên, sau đó đóng setting đi, tôi đóng steam đi", session_id="s_mid_a")
    finally:
        r_a.close()
    assert st_a["task_status"] == TaskStatus.FAILED.value
    assert calls_a == [("open", "discord"), ("close", "settings")]
    assert [(s["step_id"], s["status"]) for s in st_a["task_plan"]] == [
        (1, "completed"),
        (2, "failed"),
        (3, "skipped"),
    ]
    assert "Completed:" in st_a["final_response"]
    assert "Failed:" in st_a["final_response"]
    assert "Skipped:" in st_a["final_response"]
    assert "still running" in st_a["final_response"].lower()

    # 4b: step 2 raises exception -> retry exhaustion marks step 2 failed & step 3 skipped
    reg_b = build_default_registry(isolated_config)
    calls_b: list[tuple[str, str]] = []

    def h_open_b(args, ctx):
        calls_b.append(("open", args.app_name))
        return app_tools.OpenApplicationOutput(
            app_name=args.app_name, executable="mock", pid=1, launched=True, verified_running=True
        ), [], False

    def h_close_err(args, ctx):
        calls_b.append(("close", args.app_name))
        raise RuntimeError("Access denied terminating process")

    monkeypatch.setattr(reg_b.get("open_application"), "handler", h_open_b)
    monkeypatch.setattr(reg_b.get("close_application"), "handler", h_close_err)
    r_b = AgentRunner(isolated_config, tool_registry=reg_b, model_provider=ScriptedProvider(isolated_config.model, []), enable_browser=False)
    try:
        st_b = r_b.run("mở lại discord lên, sau đó đóng setting đi, tôi đóng steam đi", session_id="s_mid_b")
    finally:
        r_b.close()
    assert st_b["task_status"] == TaskStatus.LIMIT_REACHED.value
    assert calls_b[0] == ("open", "discord")
    assert all(c == ("close", "settings") for c in calls_b[1:])
    assert [(s["step_id"], s["status"]) for s in st_b["task_plan"]] == [
        (1, "completed"),
        (2, "failed"),
        (3, "skipped"),
    ]
    assert "Skipped:" in st_b["final_response"]


def test_bug09_open_application_only_if_not_running(isolated_config, monkeypatch) -> None:
    spawned: list[list[str]] = []
    monkeypatch.setattr(app_tools.shutil, "which", lambda name: r"C:\Windows\System32\notepad.exe")
    monkeypatch.setattr(
        app_tools.subprocess,
        "Popen",
        lambda argv, **kwargs: (spawned.append(argv), SimpleNamespace(pid=777, poll=lambda: None))[1],
    )
    monkeypatch.setattr(app_tools.time, "sleep", lambda _: None)

    reg = build_default_registry(isolated_config)
    ctx = ToolContext(workspace_root=isolated_config.workspace_dir, config=isolated_config)

    # Already running -> skips launch
    monkeypatch.setattr(app_tools, "_find_running_pids", lambda names: [2222])
    r1 = reg.execute("open_application", {"app_name": "notepad", "only_if_not_running": True}, ctx)
    assert r1.status == ToolStatus.SUCCESS
    assert r1.data["launched"] is False
    assert r1.data["already_running"] is True
    assert r1.data["pid"] == 2222
    assert spawned == []

    # Not running -> launches
    monkeypatch.setattr(app_tools, "_find_running_pids", lambda names: [])
    r2 = reg.execute("open_application", {"app_name": "notepad", "only_if_not_running": True}, ctx)
    assert r2.status == ToolStatus.SUCCESS
    assert r2.data["launched"] is True
    assert r2.data["already_running"] is False
    assert len(spawned) == 1


def test_bug05_terminal_list_dependencies_works_in_uv_venv(isolated_config) -> None:
    reg = ToolRegistry()
    register_terminal_tools(reg, default_timeout=15.0)
    ctx = ToolContext(workspace_root=isolated_config.workspace_dir, config=isolated_config)
    res = reg.execute("run_restricted_command", {"action": "list_dependencies"}, ctx)
    assert res.status == ToolStatus.SUCCESS
    assert res.data["exit_code"] == 0
    assert "langgraph==" in res.data["stdout"].lower()


def test_bug06_browser_http_500_and_timeout_statuses(isolated_config) -> None:
    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/500":
                self.send_response(500)
                self.end_headers()
                self.wfile.write(b"Server error")
            elif self.path == "/slow":
                time.sleep(2.5)
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"Late")
            else:
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"<h1>OK</h1>")

        def log_message(self, *args: Any) -> None:
            return

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()

    isolated_config.security.allow_localhost_browser = True
    isolated_config.browser.navigation_timeout_ms = 800
    isolated_config.agent.default_tool_timeout = 1.2
    mgr = BrowserSessionManager(isolated_config.browser, allow_localhost=True)
    reg = ToolRegistry()
    register_browser_tools(reg, default_timeout=2.0)
    ctx = ToolContext(workspace_root=isolated_config.workspace_dir, config=isolated_config, browser_manager=mgr)
    try:
        r500 = reg.execute("browser_navigate", {"url": f"http://127.0.0.1:{port}/500"}, ctx)
        assert r500.status == ToolStatus.ERROR
        assert r500.error_category == "http_error"

        rslow = reg.execute("browser_navigate", {"url": f"http://127.0.0.1:{port}/slow"}, ctx)
        assert rslow.status == ToolStatus.TIMEOUT
        assert rslow.error_category == "timeout"
    finally:
        mgr.shutdown()
        server.shutdown()
        server.server_close()


def test_bug08_and_filesystem_unicode_empty_missing_and_chat_isolation(isolated_config) -> None:
    isolated_config.agent.max_history_messages = 6
    reg = ToolRegistry()
    register_filesystem_tools(reg)
    ctx = ToolContext(workspace_root=isolated_config.workspace_dir, config=isolated_config)

    # Unicode & spaces + empty file + missing file
    r_dir = reg.execute("create_directory", {"path": "thư mục tiếng Việt"}, ctx)
    assert r_dir.status == ToolStatus.SUCCESS
    r_create = reg.execute(
        "create_file",
        {"path": "thư mục tiếng Việt/báo cáo 01.txt", "content": "Mã: UNI-42"},
        ctx,
    )
    assert r_create.status == ToolStatus.SUCCESS
    r_empty = reg.execute("create_file", {"path": "empty.txt", "content": ""}, ctx)
    assert r_empty.status == ToolStatus.SUCCESS
    assert (isolated_config.workspace_dir / "empty.txt").read_text(encoding="utf-8") == ""
    r_missing = reg.execute("read_file", {"path": "missing.txt"}, ctx)
    assert r_missing.status == ToolStatus.ERROR and r_missing.error_category == "not_found"

    # Compaction must not duplicate current user message
    cm = ContextManager(isolated_config.model, isolated_config.agent)
    msgs = [
        {"role": "user", "content": "u1"},
        {"role": "assistant", "content": "a1"},
        {"role": "user", "content": "u2"},
        {"role": "assistant", "content": "", "tool_calls": [{"call_id": "c1", "name": "read_file", "arguments": {}}]},
        {"role": "tool", "tool_call_id": "c1", "name": "read_file", "content": "ok"},
        {"role": "assistant", "content": "a2"},
        {"role": "user", "content": "Xin chào lại nhé"},
    ]
    compacted, budget = cm.compact_messages(
        user_input="Xin chào lại nhé",
        messages=msgs,
        task_plan=[],
        observations=[],
        execution_errors=[],
        generated_artifacts=[],
        tool_schemas=[],
    )
    assert budget["compacted"] is True
    user_occurrences = [
        m for m in compacted if m.get("role") == "user" and m.get("content") == "Xin chào lại nhé"
    ]
    assert len(user_occurrences) == 1


def test_mcp_dynamic_issues_change_between_runs_proving_no_hardcoding(
    isolated_config, monkeypatch: pytest.MonkeyPatch
) -> None:
    mcp_cfg = MCPConfig(
        enabled=True,
        servers=[
            MCPServerConfig(
                name="tracker",
                enabled=True,
                transport="stdio",
                command=sys.executable,
                args=[str(MOCK_SERVER)],
                env_vars=["MOCK_MCP_MODE", "MOCK_MCP_ISSUES_JSON"],
                allowed_tools=[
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
    datasets = [
        [
            {"number": 1, "title": "Dynamic Alpha Issue", "url": "https://example.invalid/a/1", "state": "open"},
            {"number": 2, "title": "Dynamic Beta Issue", "url": "https://example.invalid/a/2", "state": "open"},
        ],
        [
            {"number": 9, "title": "Updated Gamma Issue", "url": "https://example.invalid/b/9", "state": "open"},
        ],
    ]
    for idx, items in enumerate(datasets):
        ws = isolated_config.workspace_dir / f"run_{idx}"
        ws.mkdir(parents=True, exist_ok=True)
        cfg = isolated_config.model_copy(update={"workspace_dir": ws, "mcp": mcp_cfg})
        monkeypatch.setenv("MOCK_MCP_MODE", "default")
        monkeypatch.setenv("MOCK_MCP_ISSUES_JSON", json.dumps(items))
        registry = build_default_registry(cfg)
        runner = AgentRunner(
            cfg,
            tool_registry=registry,
            model_provider=DynamicIssuesWriterProvider(cfg.model),
            enable_browser=False,
        )
        try:
            st = runner.run(
                "Liệt kê các issue đang mở của repo acme/demo và lưu vào issues.md trong workspace.",
                session_id=f"s_dyn_{idx}",
            )
        finally:
            runner.close()
        assert st["task_status"] == TaskStatus.COMPLETED.value
        md = (ws / "issues.md").read_text(encoding="utf-8")
        for item in items:
            assert item["title"] in md
            assert item["url"] in md
        if idx == 1:
            assert "Dynamic Alpha Issue" not in md

"""Unit and workflow tests for allowlist-controlled `open_application` and `close_application` tools."""

from __future__ import annotations

import subprocess
from types import SimpleNamespace
from typing import Any

from local_agent.agent.graph import AgentRunner, build_default_registry
from local_agent.context.manager import ContextManager
from local_agent.models.provider import BaseModelProvider
from local_agent.schemas.models import (
    ModelResponse,
    NormalizedToolCall,
    PermissionCategory,
    RiskLevel,
    TaskStatus,
    ToolCategory,
    ToolStatus,
)
from local_agent.security.permissions import PermissionPolicyEngine
from local_agent.tools import applications as app_tools
from local_agent.tools.base import ToolContext
from local_agent.tools.browser import build_browser_tools
from local_agent.tools.filesystem import build_filesystem_tools
from local_agent.tools.terminal import build_terminal_tools


class _ScriptedProvider(BaseModelProvider):
    def __init__(self, config: Any, responses: list[ModelResponse]) -> None:
        super().__init__(config)
        self._responses = list(responses)
        self._idx = 0

    def generate(
        self,
        messages: list[dict[str, Any]],
        *,
        system_prompt: str = "",
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
    ) -> ModelResponse:
        if self._idx >= len(self._responses):
            return ModelResponse(content="Done.", model_name="fake")
        r = self._responses[self._idx]
        self._idx += 1
        return r

    def health_check(self) -> dict[str, Any]:
        return {"provider": "fake", "server_reachable": True, "model_available": True, "supports_tools": True}


def test_default_registry_includes_application_tools(isolated_config) -> None:
    reg = build_default_registry(isolated_config)
    check_t = reg.get("check_application_status")
    open_t = reg.get("open_application")
    close_t = reg.get("close_application")
    assert check_t is not None and open_t is not None and close_t is not None
    assert check_t.category == ToolCategory.DESKTOP
    assert open_t.category == ToolCategory.DESKTOP
    assert close_t.category == ToolCategory.DESKTOP
    assert check_t.source == "local" and open_t.source == "local" and close_t.source == "local"
    assert check_t.required_permissions == [PermissionCategory.READ_ONLY]
    assert check_t.risk_level == RiskLevel.LOW
    assert check_t.idempotent is True
    assert open_t.required_permissions == [PermissionCategory.EXTERNAL_SIDE_EFFECT]
    assert close_t.required_permissions == [PermissionCategory.EXTERNAL_SIDE_EFFECT]
    assert open_t.risk_level == RiskLevel.MEDIUM
    assert close_t.risk_level == RiskLevel.HIGH


def test_permission_engine_enforces_app_allowlist_and_protection(isolated_config) -> None:
    isolated_config.security.human_approval_enabled = True
    engine = PermissionPolicyEngine(isolated_config.security, isolated_config.workspace_dir)

    # Unallowed apps denied (including check_application_status)
    for bad in ("powershell", "cmd", "regedit"):
        for tool_name, perms, risk in (
            ("check_application_status", [PermissionCategory.READ_ONLY], RiskLevel.LOW),
            ("open_application", [PermissionCategory.EXTERNAL_SIDE_EFFECT], RiskLevel.MEDIUM),
        ):
            dec = engine.evaluate(tool_name, {"app_name": bad}, perms, risk)
            assert dec.decision == "deny"
            assert dec.rule_id == "deny_unallowed_application"

    # Closing protected system app (explorer) denied
    dec_exp = engine.evaluate(
        "close_application",
        {"app_name": "explorer"},
        [PermissionCategory.EXTERNAL_SIDE_EFFECT],
        RiskLevel.HIGH,
    )
    assert dec_exp.decision == "deny"
    assert dec_exp.rule_id == "deny_protected_application"

    # Opening a path outside workspace or sensitive file denied
    dec_trav = engine.evaluate(
        "open_application",
        {"app_name": "notepad", "file_path": "../../Windows/win.ini"},
        [PermissionCategory.EXTERNAL_SIDE_EFFECT],
        RiskLevel.MEDIUM,
    )
    assert dec_trav.decision == "deny"
    assert dec_trav.rule_id == "deny_path_validation"

    dec_env = engine.evaluate(
        "open_application",
        {"app_name": "notepad", "file_path": ".env"},
        [PermissionCategory.EXTERNAL_SIDE_EFFECT],
        RiskLevel.MEDIUM,
    )
    assert dec_env.decision == "deny"
    assert dec_env.rule_id == "deny_sensitive_file"

    # Allowlisted app requires human approval
    dec_ok = engine.evaluate(
        "open_application",
        {"app_name": "notepad"},
        [PermissionCategory.EXTERNAL_SIDE_EFFECT],
        RiskLevel.MEDIUM,
    )
    assert dec_ok.decision == "require_approval"


def test_open_application_launches_without_shell_and_validates_file(
    isolated_config, monkeypatch
) -> None:
    note = isolated_config.workspace_dir / "note.txt"
    note.write_text("hello", encoding="utf-8")

    captured: dict[str, Any] = {}

    def _fake_which(name: str) -> str | None:
        return r"C:\Windows\System32\notepad.exe" if name == "notepad.exe" else None

    def _fake_popen(argv: list[str], **kwargs: Any) -> Any:
        captured["argv"] = argv
        captured["shell"] = kwargs.get("shell")
        return SimpleNamespace(pid=4321, poll=lambda: None)

    monkeypatch.setattr(app_tools.shutil, "which", _fake_which)
    monkeypatch.setattr(app_tools.subprocess, "Popen", _fake_popen)
    monkeypatch.setattr(app_tools, "_find_running_pids", lambda names: [4321])
    monkeypatch.setattr(app_tools.time, "sleep", lambda _: None)

    reg = build_default_registry(isolated_config)
    ctx = ToolContext(workspace_root=isolated_config.workspace_dir, config=isolated_config)
    res = reg.execute("open_application", {"app_name": "notepad", "file_path": "note.txt"}, ctx)
    assert res.status == ToolStatus.SUCCESS
    assert res.data["launched"] is True
    assert res.data["verified_running"] is True
    assert res.data["pid"] == 4321
    assert res.data["file_path"] == "note.txt"
    assert captured["shell"] is False
    assert captured["argv"][0].endswith("notepad.exe")
    assert captured["argv"][1] == str(note.resolve())


def test_close_application_handles_not_running_running_and_mismatched_pid(
    isolated_config, monkeypatch
) -> None:
    reg = build_default_registry(isolated_config)
    ctx = ToolContext(workspace_root=isolated_config.workspace_dir, config=isolated_config)
    monkeypatch.setattr(app_tools.time, "sleep", lambda _: None)

    # 1. Not running -> honest closed=False, was_running=False
    monkeypatch.setattr(app_tools, "_find_running_pids", lambda names: [])
    res_idle = reg.execute("close_application", {"app_name": "notepad"}, ctx)
    assert res_idle.status == ToolStatus.SUCCESS
    assert res_idle.data["was_running"] is False
    assert res_idle.data["closed"] is False

    # 2. Mismatched PID -> denied
    monkeypatch.setattr(app_tools, "_find_running_pids", lambda names: [1111])
    res_bad_pid = reg.execute("close_application", {"app_name": "notepad", "pid": 9999}, ctx)
    assert res_bad_pid.status == ToolStatus.DENIED

    # 3. Running -> taskkill called (no shell), verifies no longer running
    calls = {"count": 0}
    killed_pids: list[tuple[int, bool]] = []

    def _fake_find(names: list[str]) -> list[int]:
        calls["count"] += 1
        return [1111] if calls["count"] == 1 else []

    def _fake_kill(pid: int, *, force: bool = False) -> subprocess.CompletedProcess[str]:
        killed_pids.append((pid, force))
        return subprocess.CompletedProcess(["taskkill"], 0, stdout="SUCCESS", stderr="")

    monkeypatch.setattr(app_tools, "_find_running_pids", _fake_find)
    monkeypatch.setattr(app_tools, "_terminate_pid", _fake_kill)
    res_closed = reg.execute("close_application", {"app_name": "notepad", "force": True}, ctx)
    assert res_closed.status == ToolStatus.SUCCESS
    assert res_closed.data["closed"] is True
    assert res_closed.data["terminated_pids"] == [1111]
    assert res_closed.data["remaining_running"] is False
    assert killed_pids == [(1111, True)]

    # 4. Protected app denied
    res_prot = reg.execute("close_application", {"app_name": "explorer"}, ctx)
    assert res_prot.status == ToolStatus.DENIED


def test_check_status_proxy_launch_polling_and_force_fallback(isolated_config, monkeypatch) -> None:
    reg = build_default_registry(isolated_config)
    ctx = ToolContext(workspace_root=isolated_config.workspace_dir, config=isolated_config)
    monkeypatch.setattr(app_tools.time, "sleep", lambda _: None)

    monkeypatch.setattr(app_tools, "_find_running_pids", lambda names, **_kw: [2222])
    st_on = reg.execute("check_application_status", {"app_name": "calculator"}, ctx)
    assert st_on.status == ToolStatus.SUCCESS
    assert st_on.data["is_running"] is True and st_on.data["pids"] == [2222]

    monkeypatch.setattr(app_tools, "_find_running_pids", lambda names, **_kw: [])
    st_off = reg.execute("check_application_status", {"app_name": "calculator"}, ctx)
    assert st_off.status == ToolStatus.SUCCESS
    assert st_off.data["is_running"] is False and st_off.data["pids"] == []

    polls = {"n": 0}
    captured: dict[str, Any] = {}

    def _fake_find_delayed(names: list[str]) -> list[int]:
        polls["n"] += 1
        return [8888] if polls["n"] >= 3 else []

    isolated_config.security.allowed_applications.append(
        isolated_config.security.allowed_applications[0].model_copy(
            update={
                "alias": "settings_test",
                "executable": "explorer.exe",
                "launch_args": ["ms-settings:"],
                "process_names": ["SystemSettings.exe"],
                "allow_close": True,
            }
        )
    )
    monkeypatch.setattr(app_tools.shutil, "which", lambda name: r"C:\Windows\explorer.exe")
    monkeypatch.setattr(
        app_tools.subprocess,
        "Popen",
        lambda argv, **kwargs: (captured.update({"argv": argv}), SimpleNamespace(pid=100, poll=lambda: 0))[1],
    )
    monkeypatch.setattr(app_tools, "_find_running_pids", _fake_find_delayed)
    res_open = reg.execute("open_application", {"app_name": "settings_test"}, ctx)
    assert res_open.status == ToolStatus.SUCCESS
    assert res_open.data["verified_running"] is True
    assert res_open.data["pid"] == 8888
    assert captured["argv"] == [r"C:\Windows\explorer.exe", "ms-settings:"]

    kill_calls: list[tuple[int, bool]] = []
    state = {"alive": True}

    def _fake_find_close(names: list[str]) -> list[int]:
        return [8888] if state["alive"] else []

    def _fake_kill_escalate(pid: int, *, force: bool = False) -> subprocess.CompletedProcess[str]:
        kill_calls.append((pid, force))
        if force:
            state["alive"] = False
            return subprocess.CompletedProcess(["taskkill"], 0, stdout="SUCCESS", stderr="")
        return subprocess.CompletedProcess(["taskkill"], 128, stdout="", stderr="not supported")

    monkeypatch.setattr(app_tools, "_find_running_pids", _fake_find_close)
    monkeypatch.setattr(app_tools, "_terminate_pid", _fake_kill_escalate)
    res_close = reg.execute("close_application", {"app_name": "settings_test", "force": False}, ctx)
    assert res_close.status == ToolStatus.SUCCESS
    assert res_close.data["closed"] is True
    assert res_close.data["remaining_running"] is False
    assert (8888, False) in kill_calls and (8888, True) in kill_calls
    assert "force close" in res_close.data["message"].lower()

    def _fake_kill_fail(pid: int, *, force: bool = False) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(["taskkill"], 1, stdout="", stderr="Access denied")

    state["alive"] = True
    monkeypatch.setattr(app_tools, "_terminate_pid", _fake_kill_fail)
    res_fail = reg.execute("close_application", {"app_name": "settings_test", "force": False}, ctx)
    assert res_fail.status == ToolStatus.SUCCESS
    assert res_fail.data["closed"] is False
    assert res_fail.data["remaining_running"] is True
    assert "access denied" in res_fail.data["message"].lower()


def test_context_manager_filters_desktop_tools_selectively(isolated_config) -> None:
    cm = ContextManager(isolated_config.model, isolated_config.agent)
    all_tools = (
        build_filesystem_tools()
        + build_browser_tools()
        + build_terminal_tools()
        + app_tools.build_application_tools()
    )

    cats_vi = cm.classify_categories("Mở ứng dụng notepad")
    assert ToolCategory.DESKTOP in cats_vi
    names_vi = cm.select_tool_names(all_tools, cats_vi, query_text="Mở ứng dụng notepad")
    assert "open_application" in names_vi and "close_application" in names_vi

    cats_web = cm.classify_categories("Open https://example.com")
    assert ToolCategory.DESKTOP not in cats_web
    names_web = cm.select_tool_names(all_tools, cats_web, query_text="Open https://example.com")
    assert "open_application" not in names_web

    cats_fs = cm.classify_categories("Read notes.txt")
    assert ToolCategory.DESKTOP not in cats_fs
    names_fs = cm.select_tool_names(all_tools, cats_fs, query_text="Read notes.txt")
    assert "close_application" not in names_fs


def test_workflow_pauses_for_human_approval_on_open_application(
    isolated_config, monkeypatch
) -> None:
    isolated_config.security.human_approval_enabled = True
    monkeypatch.setattr(app_tools.shutil, "which", lambda name: r"C:\Windows\System32\notepad.exe")
    monkeypatch.setattr(
        app_tools.subprocess,
        "Popen",
        lambda argv, **kwargs: SimpleNamespace(pid=5555, poll=lambda: None),
    )
    monkeypatch.setattr(app_tools, "_find_running_pids", lambda names: [5555])
    monkeypatch.setattr(app_tools.time, "sleep", lambda _: None)

    provider = _ScriptedProvider(
        isolated_config.model,
        [
            ModelResponse(
                tool_calls=[
                    NormalizedToolCall(
                        call_id="a1",
                        name="open_application",
                        arguments={"app_name": "notepad"},
                    )
                ]
            ),
            ModelResponse(content="Đã mở notepad (PID 5555) sau khi được duyệt."),
        ],
    )
    runner = AgentRunner(isolated_config, model_provider=provider, enable_browser=False)
    try:
        paused = runner.run("Mở ứng dụng notepad", session_id="s_open_app")
        assert paused["task_status"] == TaskStatus.AWAITING_APPROVAL.value
        assert paused["pending_interrupt"]["tool_name"] == "open_application"
        done = runner.resume("s_open_app", {"approved": True, "comment": "ok"})
        assert done["task_status"] == TaskStatus.COMPLETED.value
        assert done["tool_results"][-1]["status"] == ToolStatus.SUCCESS.value
        assert done["tool_results"][-1]["data"]["verified_running"] is True
    finally:
        runner.close()

def test_ordered_desktop_commands(isolated_config, monkeypatch) -> None:
    registry = build_default_registry(isolated_config)
    calls = []

    def open_app(args, ctx):
        calls.append(("open", args.app_name))
        return app_tools.OpenApplicationOutput(
            app_name=args.app_name, executable="test", pid=42, launched=True, verified_running=True,
        ), [], False

    def close_app(args, ctx):
        calls.append(("close", args.app_name))
        return app_tools.CloseApplicationOutput(
            app_name=args.app_name, process_names=[], closed=True, was_running=True,
            terminated_pids=[42], remaining_running=False, message="Closed.",
        ), [], False

    monkeypatch.setattr(registry.get("open_application"), "handler", open_app)
    monkeypatch.setattr(registry.get("close_application"), "handler", close_app)
    runner = AgentRunner(isolated_config, tool_registry=registry,
                         model_provider=_ScriptedProvider(isolated_config.model, []), enable_browser=False)
    try:
        state = runner.run("mở lại discord lên, sau đó đóng setting đi, tôi đóng steam đi")
        assert calls == [("open", "discord"), ("close", "settings"), ("close", "steam")]
        assert state["task_status"] == TaskStatus.COMPLETED.value
    finally:
        runner.close()

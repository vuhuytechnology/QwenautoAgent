"""Reproduction and regression tests for the 4 verified reliability & safety bugs."""

from __future__ import annotations

import subprocess
import sys
import threading
import time
from typing import Any

import pytest
from pydantic import BaseModel, ConfigDict

from local_agent.agent.graph import AgentRunner, build_default_registry
from local_agent.models.provider import BaseModelProvider
from local_agent.schemas.models import (
    ArtifactRef,
    ModelResponse,
    NormalizedToolCall,
    PermissionCategory,
    RiskLevel,
    TaskStatus,
    ToolCategory,
    ToolStatus,
)
from local_agent.tools import applications as app_tools
from local_agent.tools import terminal as term_tools
from local_agent.tools.base import BaseTool, ToolContext
from local_agent.tools.registry import ToolRegistry


class ScriptedProvider(BaseModelProvider):
    """Deterministic model provider for multi-step and failure-handling tests."""

    def __init__(self, config: Any, responses: list[ModelResponse], *, fallback_text: str = "Done.") -> None:
        super().__init__(config)
        self._responses = list(responses)
        self._fallback_text = fallback_text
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
            return ModelResponse(content=self._fallback_text, model_name="scripted")
        resp = self._responses[self.calls]
        self.calls += 1
        return resp

    def health_check(self) -> dict[str, Any]:
        return {"provider": "scripted", "server_reachable": True, "model_available": True, "supports_tools": True}


class _FakePopen:
    """Minimal Popen double compatible with both `subprocess.run` and `Popen` deadline runners."""

    def __init__(
        self,
        argv: list[str],
        *,
        returncode: int = 0,
        stdout: str = "",
        stderr: str = "",
    ) -> None:
        self.args = argv
        self.pid = 4242
        self.returncode = returncode
        self._stdout = stdout
        self._stderr = stderr

    def __enter__(self) -> _FakePopen:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        return False

    def poll(self) -> int:
        return self.returncode

    def wait(self, timeout: float | None = None) -> int:
        return self.returncode

    def communicate(self, input: Any = None, timeout: float | None = None) -> tuple[str, str]:
        return self._stdout, self._stderr

    def kill(self) -> None:
        return None

    def terminate(self) -> None:
        return None


# ---------------------------------------------------------------------------
# Bug 1: Incomplete multi-step output must NOT return COMPLETED
# ---------------------------------------------------------------------------


def test_bug1_missing_output_not_completed(isolated_config) -> None:
    (isolated_config.workspace_dir / "source.txt").write_text("Revenue token: ALPHA-9042", encoding="utf-8")
    provider = ScriptedProvider(
        isolated_config.model,
        [
            ModelResponse(tool_calls=[NormalizedToolCall(call_id="c1", name="read_file", arguments={"path": "source.txt"})]),
            ModelResponse(content="Done."),
            ModelResponse(content="Done."),
            ModelResponse(content="Done."),
        ],
    )
    runner = AgentRunner(isolated_config, model_provider=provider, enable_browser=False)
    try:
        state = runner.run("Read source.txt and save a summary to report.md", session_id="b1_missing")
    finally:
        runner.close()

    assert state["task_status"] != TaskStatus.COMPLETED.value
    assert not (isolated_config.workspace_dir / "report.md").exists()
    plan = state["task_plan"]
    assert any(s.get("status") == "completed" and "source.txt" in str(s.get("description", "")) for s in plan)
    assert any(s.get("status") == "failed" and "report.md" in str(s.get("description", "")) for s in plan)
    assert "report.md" in state["final_response"].lower()


def test_bug1_wrong_output_filename_not_completed(isolated_config) -> None:
    (isolated_config.workspace_dir / "source.txt").write_text("Revenue token: ALPHA-9042", encoding="utf-8")
    provider = ScriptedProvider(
        isolated_config.model,
        [
            ModelResponse(tool_calls=[NormalizedToolCall(call_id="c1", name="read_file", arguments={"path": "source.txt"})]),
            ModelResponse(
                tool_calls=[
                    NormalizedToolCall(
                        call_id="c2",
                        name="create_file",
                        arguments={"path": "other.md", "content": "wrong target"},
                    )
                ]
            ),
            ModelResponse(content="Done."),
            ModelResponse(content="Done."),
            ModelResponse(content="Done."),
        ],
    )
    runner = AgentRunner(isolated_config, model_provider=provider, enable_browser=False)
    try:
        state = runner.run("Read source.txt and save a summary to report.md", session_id="b1_wrong_file")
    finally:
        runner.close()

    assert state["task_status"] != TaskStatus.COMPLETED.value
    assert not (isolated_config.workspace_dir / "report.md").exists()
    assert (isolated_config.workspace_dir / "other.md").is_file()
    plan = state["task_plan"]
    assert any(s.get("status") == "completed" and "source.txt" in str(s.get("description", "")) for s in plan)
    assert any(s.get("status") == "failed" and "report.md" in str(s.get("description", "")) for s in plan)


def test_bug1_preexisting_target_file_not_written_this_task(isolated_config) -> None:
    (isolated_config.workspace_dir / "source.txt").write_text("Revenue token: ALPHA-9042", encoding="utf-8")
    stale_report = isolated_config.workspace_dir / "report.md"
    stale_report.write_text("PREEXISTING STALE CONTENT", encoding="utf-8")

    provider = ScriptedProvider(
        isolated_config.model,
        [
            ModelResponse(tool_calls=[NormalizedToolCall(call_id="c1", name="read_file", arguments={"path": "source.txt"})]),
            ModelResponse(content="Done."),
            ModelResponse(content="Done."),
            ModelResponse(content="Done."),
        ],
    )
    runner = AgentRunner(isolated_config, model_provider=provider, enable_browser=False)
    try:
        state = runner.run("Read source.txt and save a summary to report.md", session_id="b1_stale")
    finally:
        runner.close()

    assert state["task_status"] != TaskStatus.COMPLETED.value
    assert stale_report.read_text(encoding="utf-8") == "PREEXISTING STALE CONTENT"
    plan = state["task_plan"]
    assert any(s.get("status") == "completed" and "source.txt" in str(s.get("description", "")) for s in plan)
    assert any(s.get("status") == "failed" and "report.md" in str(s.get("description", "")) for s in plan)


def test_bug1_correct_file_created_after_nudge_completes(isolated_config) -> None:
    (isolated_config.workspace_dir / "source.txt").write_text("Revenue token: ALPHA-9042", encoding="utf-8")
    provider = ScriptedProvider(
        isolated_config.model,
        [
            ModelResponse(tool_calls=[NormalizedToolCall(call_id="c1", name="read_file", arguments={"path": "source.txt"})]),
            ModelResponse(content="Done."),  # Premature -> validator must nudge to create report.md
            ModelResponse(
                tool_calls=[
                    NormalizedToolCall(
                        call_id="c2",
                        name="create_file",
                        arguments={"path": "report.md", "content": "# Summary\nRevenue token: ALPHA-9042\n"},
                    )
                ]
            ),
            ModelResponse(content="Done."),
        ],
    )
    runner = AgentRunner(isolated_config, model_provider=provider, enable_browser=False)
    try:
        state = runner.run("Read source.txt and save a summary to report.md", session_id="b1_ok")
    finally:
        runner.close()

    assert state["task_status"] == TaskStatus.COMPLETED.value
    assert all(s.get("status") == "completed" for s in state["task_plan"])
    report_path = isolated_config.workspace_dir / "report.md"
    assert report_path.is_file()
    assert "ALPHA-9042" in report_path.read_text(encoding="utf-8")


def test_bug1_greetings_and_conversational_questions_complete_without_tools(isolated_config) -> None:
    for prompt, sid in (("alo", "g1"), ("Xin chào", "g2"), ("2 + 2 bằng mấy?", "g3")):
        provider = ScriptedProvider(isolated_config.model, [ModelResponse(content="Chào bạn!")])
        runner = AgentRunner(isolated_config, model_provider=provider, enable_browser=False)
        try:
            state = runner.run(prompt, session_id=sid)
        finally:
            runner.close()
        assert state["task_status"] == TaskStatus.COMPLETED.value
        assert state["iteration_count"] == 1
        assert state["tool_results"] == []


# ---------------------------------------------------------------------------
# Bug 2: Real timeout bound + no unsafe retry of indeterminate side effects
# ---------------------------------------------------------------------------


class _WriteIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    payload: str


class _WriteOut(BaseModel):
    model_config = ConfigDict(extra="forbid")
    wrote: bool


def test_bug2_registry_timeout_returns_promptly_and_marks_indeterminate(isolated_config) -> None:
    release = threading.Event()
    started = threading.Event()
    completed_writes: list[str] = []

    def _slow_writer(args: _WriteIn, ctx: ToolContext) -> tuple[_WriteOut, list[ArtifactRef], bool]:
        started.set()
        release.wait(timeout=1.5)
        completed_writes.append(args.payload)
        return _WriteOut(wrote=True), [], False

    reg = ToolRegistry()
    reg.register(
        BaseTool(
            name="slow_writer",
            description="Slow non-idempotent writer",
            input_schema=_WriteIn,
            output_schema=_WriteOut,
            category=ToolCategory.FILESYSTEM,
            risk_level=RiskLevel.MEDIUM,
            required_permissions=[PermissionCategory.WORKSPACE_WRITE],
            timeout_seconds=0.1,
            handler=_slow_writer,  # type: ignore[arg-type]
            idempotent=False,
        )
    )
    ctx = ToolContext(workspace_root=isolated_config.workspace_dir, config=isolated_config)
    try:
        t0 = time.perf_counter()
        res = reg.execute("slow_writer", {"payload": "one"}, ctx)
        elapsed = time.perf_counter() - t0
        assert started.is_set()
        assert res.status == ToolStatus.TIMEOUT
        assert elapsed < 0.6, f"Registry waited too long for timed-out worker: {elapsed:.3f}s"
        assert res.error_category == "timeout_indeterminate"
        assert res.data.get("outcome_uncertain") is True
        assert res.data.get("worker_still_running") is True
    finally:
        release.set()


def test_bug2_subprocess_timeout_terminates_process_and_prevents_late_side_effect(
    isolated_config, monkeypatch: pytest.MonkeyPatch
) -> None:
    marker = isolated_config.workspace_dir / "late_marker.txt"
    script = (
        "import pathlib, time; "
        "time.sleep(2.0); "
        f"pathlib.Path(r'{marker}').write_text('LATE', encoding='utf-8')"
    )
    isolated_config.agent.default_tool_timeout = 0.25
    monkeypatch.setattr(
        term_tools,
        "_build_command",
        lambda action, ctx: ([sys.executable, "-c", script], isolated_config.workspace_dir),
    )

    reg = ToolRegistry()
    term_tools.register_terminal_tools(reg, default_timeout=0.25)
    ctx = ToolContext(workspace_root=isolated_config.workspace_dir, config=isolated_config)

    t0 = time.perf_counter()
    res = reg.execute("run_restricted_command", {"action": "git_status"}, ctx)
    elapsed = time.perf_counter() - t0

    assert res.status == ToolStatus.TIMEOUT
    assert elapsed < 1.2, f"Subprocess timeout did not terminate promptly: {elapsed:.3f}s"
    time.sleep(0.5)
    assert not marker.exists(), "Timed-out subprocess continued running and created late side effect!"


def test_bug2_workflow_does_not_retry_timed_out_side_effect_tool(isolated_config) -> None:
    release = threading.Event()
    call_count = 0
    count_lock = threading.Lock()

    def _slow_writer(args: _WriteIn, ctx: ToolContext) -> tuple[_WriteOut, list[ArtifactRef], bool]:
        nonlocal call_count
        with count_lock:
            call_count += 1
        release.wait(timeout=1.5)
        return _WriteOut(wrote=True), [], False

    reg = build_default_registry(isolated_config)
    reg.register(
        BaseTool(
            name="slow_writer",
            description="Slow non-idempotent writer",
            input_schema=_WriteIn,
            output_schema=_WriteOut,
            category=ToolCategory.GENERAL,
            risk_level=RiskLevel.MEDIUM,
            required_permissions=[PermissionCategory.WORKSPACE_WRITE],
            timeout_seconds=0.1,
            handler=_slow_writer,  # type: ignore[arg-type]
            idempotent=False,
        )
    )
    isolated_config.agent.max_retries = 3
    provider = ScriptedProvider(
        isolated_config.model,
        [
            ModelResponse(tool_calls=[NormalizedToolCall(call_id="w1", name="slow_writer", arguments={"payload": "x"})]),
            ModelResponse(tool_calls=[NormalizedToolCall(call_id="w2", name="slow_writer", arguments={"payload": "x"})]),
            ModelResponse(tool_calls=[NormalizedToolCall(call_id="w3", name="slow_writer", arguments={"payload": "x"})]),
        ],
    )
    runner = AgentRunner(isolated_config, model_provider=provider, tool_registry=reg, enable_browser=False)
    try:
        state = runner.run("Save payload x", session_id="b2_no_retry")
        assert call_count == 1, f"Timed-out side-effect tool was retried ({call_count} calls)!"
        assert state["task_status"] == TaskStatus.FAILED.value
        low = state["final_response"].lower()
        assert "timeout" in low or "uncertain" in low or "indeterminate" in low
    finally:
        release.set()
        runner.close()


# ---------------------------------------------------------------------------
# Bug 3: Process inspection failure must NOT mean "not running"
# ---------------------------------------------------------------------------


def _ensure_discord_spec(cfg: Any) -> None:
    if cfg.security.get_application("discord") is None:
        cfg.security.allowed_applications.append(
            cfg.security.allowed_applications[0].model_copy(
                update={
                    "alias": "discord",
                    "executable": "discord_fake.exe",
                    "process_names": ["Discord.exe"],
                    "allow_close": True,
                }
            )
        )


def test_bug3_check_status_propagates_tasklist_failure(isolated_config, monkeypatch: pytest.MonkeyPatch) -> None:
    _ensure_discord_spec(isolated_config)

    def _fail_popen(argv: list[str], *args: Any, **kwargs: Any) -> _FakePopen:
        return _FakePopen(argv, returncode=1, stdout="", stderr="ERROR: Access denied")

    monkeypatch.setattr(subprocess, "Popen", _fail_popen)
    reg = build_default_registry(isolated_config)
    ctx = ToolContext(workspace_root=isolated_config.workspace_dir, config=isolated_config)

    res = reg.execute("check_application_status", {"app_name": "discord"}, ctx)
    assert res.status == ToolStatus.ERROR
    assert res.error_category == "process_inspection_error"
    assert res.data.get("status") == "unknown"
    assert res.data.get("is_running") is None


def test_bug3_conditional_does_not_open_or_close_when_status_unknown(
    isolated_config, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ensure_discord_spec(isolated_config)
    launched: list[list[str]] = []
    killed: list[int] = []

    def _fail_popen(argv: list[str], *args: Any, **kwargs: Any) -> _FakePopen:
        if argv and "tasklist" in str(argv[0]).lower():
            return _FakePopen(argv, returncode=1, stdout="", stderr="ERROR: tasklist failed")
        launched.append(argv)
        return _FakePopen(argv, returncode=0)

    monkeypatch.setattr(subprocess, "Popen", _fail_popen)
    monkeypatch.setattr(app_tools, "_terminate_pid", lambda pid, force=False: (killed.append(pid), subprocess.CompletedProcess(["taskkill"], 0, "", ""))[1])

    for prompt, sid in (
        ("nếu Discord chưa mở thì mở Discord", "b3_cond_open"),
        ("nếu Discord đang mở thì đóng Discord", "b3_cond_close"),
    ):
        runner = AgentRunner(
            isolated_config,
            model_provider=ScriptedProvider(isolated_config.model, []),
            enable_browser=False,
        )
        try:
            state = runner.run(prompt, session_id=sid)
        finally:
            runner.close()
        assert state["task_status"] == TaskStatus.FAILED.value
        assert state["task_plan"][0]["status"] == "failed"
        assert state["task_plan"][1]["status"] == "skipped"
        assert launched == []
        assert killed == []


def test_bug3_open_and_close_propagate_tasklist_verification_error(
    isolated_config, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ensure_discord_spec(isolated_config)
    launched: list[list[str]] = []
    killed: list[int] = []
    monkeypatch.setattr(app_tools, "_resolve_executable", lambda exe: r"C:\Fake\Discord.exe")
    monkeypatch.setattr(app_tools.time, "sleep", lambda _: None)

    reg = build_default_registry(isolated_config)
    ctx = ToolContext(workspace_root=isolated_config.workspace_dir, config=isolated_config)

    # 1. Pre-check tasklist fails on open(only_if_not_running=True) -> Popen NOT called
    monkeypatch.setattr(subprocess, "Popen", lambda argv, *a, **kw: (_FakePopen(argv, returncode=1, stderr="denied") if "tasklist" in str(argv[0]).lower() else (launched.append(argv), _FakePopen(argv, returncode=0))[1]))
    r_open_pre = reg.execute("open_application", {"app_name": "discord", "only_if_not_running": True}, ctx)
    assert r_open_pre.status == ToolStatus.ERROR
    assert r_open_pre.error_category == "process_inspection_error"
    assert launched == []

    # 2. Proxy launcher exits 0 and post-launch tasklist fails -> ERROR, not fake success
    r_open_post = reg.execute("open_application", {"app_name": "discord"}, ctx)
    assert r_open_post.status == ToolStatus.ERROR
    assert r_open_post.error_category == "process_inspection_error"
    assert len(launched) == 1

    # 3. Pre-check tasklist fails on close -> _terminate_pid NOT called
    monkeypatch.setattr(app_tools, "_terminate_pid", lambda pid, force=False: (killed.append(pid), subprocess.CompletedProcess(["taskkill"], 0, "", ""))[1])
    r_close_pre = reg.execute("close_application", {"app_name": "discord"}, ctx)
    assert r_close_pre.status == ToolStatus.ERROR
    assert r_close_pre.error_category == "process_inspection_error"
    assert killed == []

    # 4. Pre-check succeeds ([1234]), taskkill succeeds, post-close tasklist fails -> ERROR, not closed=True
    tasklist_calls = {"n": 0}

    def _flaky_popen(argv: list[str], *a: Any, **kw: Any) -> _FakePopen:
        tasklist_calls["n"] += 1
        if tasklist_calls["n"] == 1:
            return _FakePopen(argv, returncode=0, stdout='"Discord.exe","1234","Console","1","100 K"\n')
        return _FakePopen(argv, returncode=1, stderr="tasklist unavailable")

    monkeypatch.setattr(subprocess, "Popen", _flaky_popen)
    r_close_post = reg.execute("close_application", {"app_name": "discord"}, ctx)
    assert r_close_post.status == ToolStatus.ERROR
    assert r_close_post.error_category == "process_inspection_error"
    assert killed == [1234]


# ---------------------------------------------------------------------------
# Bug 4: Terminal non-zero exit codes must be reported as ERROR
# ---------------------------------------------------------------------------


def test_bug4_git_status_and_run_tests_nonzero_return_error_with_output(
    isolated_config, monkeypatch: pytest.MonkeyPatch
) -> None:
    reg = ToolRegistry()
    term_tools.register_terminal_tools(reg)
    ctx = ToolContext(workspace_root=isolated_config.workspace_dir, config=isolated_config)

    # git_status exit 128
    monkeypatch.setattr(
        subprocess,
        "Popen",
        lambda argv, *a, **kw: _FakePopen(argv, returncode=128, stdout="", stderr="fatal: not a git repository"),
    )
    r_git = reg.execute("run_restricted_command", {"action": "git_status"}, ctx)
    assert r_git.status == ToolStatus.ERROR
    assert r_git.error_category == "git_command_failed"
    assert r_git.data.get("exit_code") == 128
    assert "not a git repository" in r_git.data.get("stderr", "").lower()
    assert "not a git repository" in (r_git.error_message or "").lower()

    # run_tests exit 1 (pytest ran, tests failed)
    monkeypatch.setattr(
        subprocess,
        "Popen",
        lambda argv, *a, **kw: _FakePopen(argv, returncode=1, stdout="1 failed, 2 passed\nFAILED tests/test_x.py::test_a", stderr=""),
    )
    r_fail = reg.execute("run_restricted_command", {"action": "run_tests"}, ctx)
    assert r_fail.status == ToolStatus.ERROR
    assert r_fail.error_category == "tests_failed"
    assert r_fail.data.get("exit_code") == 1
    assert r_fail.data.get("outcome") == "tests_failed"
    assert "1 failed" in r_fail.data.get("stdout", "").lower()
    assert "1 failed" in (r_fail.error_message or "").lower()

    # run_tests exit 2 (collection / runner error)
    monkeypatch.setattr(
        subprocess,
        "Popen",
        lambda argv, *a, **kw: _FakePopen(argv, returncode=2, stdout="", stderr="ERROR collecting tests/test_bad.py"),
    )
    r_err = reg.execute("run_restricted_command", {"action": "run_tests"}, ctx)
    assert r_err.status == ToolStatus.ERROR
    assert r_err.error_category == "test_runner_error"
    assert r_err.data.get("exit_code") == 2

    # run_tests exit 5 (no tests collected)
    monkeypatch.setattr(
        subprocess,
        "Popen",
        lambda argv, *a, **kw: _FakePopen(argv, returncode=5, stdout="no tests ran", stderr=""),
    )
    r_none = reg.execute("run_restricted_command", {"action": "run_tests"}, ctx)
    assert r_none.status == ToolStatus.ERROR
    assert r_none.error_category == "no_tests_collected"
    assert r_none.data.get("exit_code") == 5


def test_bug4_workflow_reports_test_failure_honestly_and_does_not_retry_identically(
    isolated_config, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = 0

    def _pytest_fail_popen(argv: list[str], *a: Any, **kw: Any) -> _FakePopen:
        nonlocal calls
        calls += 1
        return _FakePopen(
            argv,
            returncode=1,
            stdout="1 failed, 5 passed\nFAILED tests/unit/test_demo.py::test_boom",
            stderr="",
        )

    monkeypatch.setattr(subprocess, "Popen", _pytest_fail_popen)
    provider = ScriptedProvider(
        isolated_config.model,
        [
            ModelResponse(tool_calls=[NormalizedToolCall(call_id="t1", name="run_restricted_command", arguments={"action": "run_tests"})]),
            ModelResponse(content="All tests passed!"),  # Should never mask failure
            ModelResponse(tool_calls=[NormalizedToolCall(call_id="t2", name="run_restricted_command", arguments={"action": "run_tests"})]),
        ],
    )
    runner = AgentRunner(isolated_config, model_provider=provider, enable_browser=False)
    try:
        state = runner.run("Run tests in the workspace", session_id="b4_pytest_fail")
    finally:
        runner.close()

    assert calls == 1, f"Expected run_tests to execute once without futile retry, got {calls}"
    assert state["task_status"] == TaskStatus.FAILED.value
    assert "all tests passed" not in state["final_response"].lower()
    assert "exit_code=1" in state["final_response"] or "1 failed" in state["final_response"].lower()


# ---------------------------------------------------------------------------
# Code Review Bugs 1–6 (4 P1 + 2 P2)
# ---------------------------------------------------------------------------


def test_review_bug1_multi_category_missing_desktop_action_not_completed(
    isolated_config, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ensure_discord_spec(isolated_config)
    (isolated_config.workspace_dir / "source.txt").write_text("Alpha data", encoding="utf-8")
    open_calls: list[str] = []

    reg = build_default_registry(isolated_config)

    def _fake_open(args: Any, ctx: Any) -> Any:
        open_calls.append(args.app_name)
        return (
            app_tools.OpenApplicationOutput(
                app_name=args.app_name,
                executable="fake_discord.exe",
                pid=5555,
                launched=True,
                verified_running=True,
            ),
            [],
            False,
        )

    monkeypatch.setattr(reg.get("open_application"), "handler", _fake_open)
    provider = ScriptedProvider(
        isolated_config.model,
        [
            ModelResponse(tool_calls=[NormalizedToolCall(call_id="r1", name="read_file", arguments={"path": "source.txt"})]),
            ModelResponse(content="Done."),
            ModelResponse(content="Done."),
            ModelResponse(content="Done."),
        ],
    )
    runner = AgentRunner(isolated_config, model_provider=provider, tool_registry=reg, enable_browser=False)
    try:
        state = runner.run("Open Discord and read source.txt", session_id="rb1_missing")
    finally:
        runner.close()

    assert open_calls == []
    assert state["task_status"] != TaskStatus.COMPLETED.value
    plan = state["task_plan"]
    assert len(plan) >= 2
    assert any(s.get("status") == "failed" and s.get("category") == "desktop" for s in plan)
    assert any(s.get("status") == "completed" and s.get("category") == "filesystem" for s in plan)
    assert "discord" in state["final_response"].lower() or "open" in state["final_response"].lower()


def test_review_bug1_multi_category_success_executes_both_in_order(
    isolated_config, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ensure_discord_spec(isolated_config)
    (isolated_config.workspace_dir / "source.txt").write_text("Alpha data", encoding="utf-8")
    open_calls: list[str] = []

    reg = build_default_registry(isolated_config)

    def _fake_open(args: Any, ctx: Any) -> Any:
        open_calls.append(args.app_name)
        return (
            app_tools.OpenApplicationOutput(
                app_name=args.app_name,
                executable="fake_discord.exe",
                pid=5555,
                launched=True,
                verified_running=True,
            ),
            [],
            False,
        )

    monkeypatch.setattr(reg.get("open_application"), "handler", _fake_open)
    provider = ScriptedProvider(
        isolated_config.model,
        [
            ModelResponse(tool_calls=[NormalizedToolCall(call_id="o1", name="open_application", arguments={"app_name": "discord"})]),
            ModelResponse(tool_calls=[NormalizedToolCall(call_id="r1", name="read_file", arguments={"path": "source.txt"})]),
            ModelResponse(content="Opened Discord and read source.txt."),
        ],
    )
    runner = AgentRunner(isolated_config, model_provider=provider, tool_registry=reg, enable_browser=False)
    try:
        state = runner.run("Open Discord and read source.txt", session_id="rb1_ok")
    finally:
        runner.close()

    assert state["task_status"] == TaskStatus.COMPLETED.value
    assert open_calls == ["discord"]
    assert [r["tool_name"] for r in state["tool_results"]] == ["open_application", "read_file"]
    assert len(state["task_plan"]) >= 2
    assert all(s.get("status") == "completed" for s in state["task_plan"])


def test_review_bug2_uncommon_ext_extensionless_and_quoted_spaces(isolated_config) -> None:
    ws = isolated_config.workspace_dir
    (ws / "source.txt").write_text("Key metric: BETA-42", encoding="utf-8")

    # (a) Missing report.rst -> must NOT return COMPLETED
    p_miss = ScriptedProvider(
        isolated_config.model,
        [
            ModelResponse(tool_calls=[NormalizedToolCall(call_id="c1", name="read_file", arguments={"path": "source.txt"})]),
            ModelResponse(content="Done."),
            ModelResponse(content="Done."),
            ModelResponse(content="Done."),
        ],
    )
    r_miss = AgentRunner(isolated_config, model_provider=p_miss, enable_browser=False)
    try:
        st_miss = r_miss.run("Read source.txt and save the summary to report.rst", session_id="rb2_rst_miss")
    finally:
        r_miss.close()
    assert st_miss["task_status"] != TaskStatus.COMPLETED.value
    assert not (ws / "report.rst").exists()
    assert any(s.get("status") == "failed" and "report.rst" in str(s.get("description", "")) for s in st_miss["task_plan"])

    # (b1) Wrong output filename wrong.rst -> must NOT return COMPLETED
    p_wrong = ScriptedProvider(
        isolated_config.model,
        [
            ModelResponse(tool_calls=[NormalizedToolCall(call_id="c1", name="read_file", arguments={"path": "source.txt"})]),
            ModelResponse(tool_calls=[NormalizedToolCall(call_id="c2", name="create_file", arguments={"path": "wrong.rst", "content": "bad"})]),
            ModelResponse(content="Done."),
            ModelResponse(content="Done."),
            ModelResponse(content="Done."),
        ],
    )
    r_wrong = AgentRunner(isolated_config, model_provider=p_wrong, enable_browser=False)
    try:
        st_wrong = r_wrong.run("Read source.txt and save the summary to report.rst", session_id="rb2_rst_wrong")
    finally:
        r_wrong.close()
    assert st_wrong["task_status"] != TaskStatus.COMPLETED.value
    assert not (ws / "report.rst").exists()

    # (b2) Pre-existing stale report.rst not written in this task -> must NOT return COMPLETED
    (ws / "report.rst").write_text("OLD_STALE_RST", encoding="utf-8")
    p_stale = ScriptedProvider(
        isolated_config.model,
        [
            ModelResponse(tool_calls=[NormalizedToolCall(call_id="c1", name="read_file", arguments={"path": "source.txt"})]),
            ModelResponse(content="Done."),
            ModelResponse(content="Done."),
            ModelResponse(content="Done."),
        ],
    )
    r_stale = AgentRunner(isolated_config, model_provider=p_stale, enable_browser=False)
    try:
        st_stale = r_stale.run("Read source.txt and save the summary to report.rst", session_id="rb2_rst_stale")
    finally:
        r_stale.close()
    assert st_stale["task_status"] != TaskStatus.COMPLETED.value
    assert (ws / "report.rst").read_text(encoding="utf-8") == "OLD_STALE_RST"

    # (c) Extensionless target CHANGELOG: missing fails, created succeeds
    p_extless_miss = ScriptedProvider(
        isolated_config.model,
        [
            ModelResponse(tool_calls=[NormalizedToolCall(call_id="c1", name="read_file", arguments={"path": "source.txt"})]),
            ModelResponse(content="Done."),
            ModelResponse(content="Done."),
            ModelResponse(content="Done."),
        ],
    )
    r_em = AgentRunner(isolated_config, model_provider=p_extless_miss, enable_browser=False)
    try:
        st_em = r_em.run("Read source.txt and save the summary to CHANGELOG", session_id="rb2_cl_miss")
    finally:
        r_em.close()
    assert st_em["task_status"] != TaskStatus.COMPLETED.value
    assert not (ws / "CHANGELOG").exists()

    p_extless_ok = ScriptedProvider(
        isolated_config.model,
        [
            ModelResponse(tool_calls=[NormalizedToolCall(call_id="c1", name="read_file", arguments={"path": "source.txt"})]),
            ModelResponse(tool_calls=[NormalizedToolCall(call_id="c2", name="create_file", arguments={"path": "CHANGELOG", "content": "BETA-42"})]),
            ModelResponse(content="Done."),
        ],
    )
    r_eo = AgentRunner(isolated_config, model_provider=p_extless_ok, enable_browser=False)
    try:
        st_eo = r_eo.run("Read source.txt and save the summary to CHANGELOG", session_id="rb2_cl_ok")
    finally:
        r_eo.close()
    assert st_eo["task_status"] == TaskStatus.COMPLETED.value
    assert (ws / "CHANGELOG").read_text(encoding="utf-8") == "BETA-42"

    # (d) Quoted path with spaces "my final report.rst": missing fails, created succeeds
    prompt_sp = 'Read source.txt and save the summary to "my final report.rst"'
    p_sp_miss = ScriptedProvider(
        isolated_config.model,
        [
            ModelResponse(tool_calls=[NormalizedToolCall(call_id="c1", name="read_file", arguments={"path": "source.txt"})]),
            ModelResponse(content="Done."),
            ModelResponse(content="Done."),
            ModelResponse(content="Done."),
        ],
    )
    r_sm = AgentRunner(isolated_config, model_provider=p_sp_miss, enable_browser=False)
    try:
        st_sm = r_sm.run(prompt_sp, session_id="rb2_sp_miss")
    finally:
        r_sm.close()
    assert st_sm["task_status"] != TaskStatus.COMPLETED.value
    assert not (ws / "my final report.rst").exists()

    p_sp_ok = ScriptedProvider(
        isolated_config.model,
        [
            ModelResponse(tool_calls=[NormalizedToolCall(call_id="c1", name="read_file", arguments={"path": "source.txt"})]),
            ModelResponse(tool_calls=[NormalizedToolCall(call_id="c2", name="create_file", arguments={"path": "my final report.rst", "content": "BETA-42"})]),
            ModelResponse(content="Done."),
        ],
    )
    r_so = AgentRunner(isolated_config, model_provider=p_sp_ok, enable_browser=False)
    try:
        st_so = r_so.run(prompt_sp, session_id="rb2_sp_ok")
    finally:
        r_so.close()
    assert st_so["task_status"] == TaskStatus.COMPLETED.value
    assert (ws / "my final report.rst").read_text(encoding="utf-8") == "BETA-42"


def test_review_bug2_conversational_extension_question_does_not_create_file(isolated_config) -> None:
    provider = ScriptedProvider(
        isolated_config.model,
        [ModelResponse(content="Đuôi .rst là định dạng tài liệu reStructuredText.")],
    )
    runner = AgentRunner(isolated_config, model_provider=provider, enable_browser=False)
    try:
        state = runner.run("đuôi .rst nghĩa là gì?", session_id="rb2_chat")
    finally:
        runner.close()
    assert state["task_status"] == TaskStatus.COMPLETED.value
    assert state["iteration_count"] == 1
    assert state["tool_results"] == []
    assert list(isolated_config.workspace_dir.iterdir()) == []


def test_review_bug3_create_then_read_same_file_requires_both_in_order(isolated_config) -> None:
    ws = isolated_config.workspace_dir
    prompt = "Create note.txt then read note.txt"

    # Case A: only create_file -> missing read step must NOT be COMPLETED
    p_miss = ScriptedProvider(
        isolated_config.model,
        [
            ModelResponse(tool_calls=[NormalizedToolCall(call_id="c1", name="create_file", arguments={"path": "note.txt", "content": "V1"})]),
            ModelResponse(content="Done."),
            ModelResponse(content="Done."),
            ModelResponse(content="Done."),
        ],
    )
    r_miss = AgentRunner(isolated_config, model_provider=p_miss, enable_browser=False)
    try:
        st_miss = r_miss.run(prompt, session_id="rb3_cr_miss")
    finally:
        r_miss.close()
    assert st_miss["task_status"] != TaskStatus.COMPLETED.value
    assert [s["status"] for s in st_miss["task_plan"]] == ["completed", "failed"]

    # Case B: create_file then read_file -> COMPLETED with both steps completed
    (ws / "note.txt").unlink(missing_ok=True)
    p_ok = ScriptedProvider(
        isolated_config.model,
        [
            ModelResponse(tool_calls=[NormalizedToolCall(call_id="c1", name="create_file", arguments={"path": "note.txt", "content": "V1"})]),
            ModelResponse(tool_calls=[NormalizedToolCall(call_id="c2", name="read_file", arguments={"path": "note.txt"})]),
            ModelResponse(content="Created and read note.txt (V1)."),
        ],
    )
    r_ok = AgentRunner(isolated_config, model_provider=p_ok, enable_browser=False)
    try:
        st_ok = r_ok.run(prompt, session_id="rb3_cr_ok")
    finally:
        r_ok.close()
    assert st_ok["task_status"] == TaskStatus.COMPLETED.value
    assert [r["tool_name"] for r in st_ok["tool_results"]] == ["create_file", "read_file"]
    assert [s["status"] for s in st_ok["task_plan"]] == ["completed", "completed"]


def test_review_bug3_read_overwrite_read_again_requires_final_read_of_new_content(isolated_config) -> None:
    ws = isolated_config.workspace_dir
    note = ws / "note.txt"
    note.write_text("OLD_V1", encoding="utf-8")
    prompt = "Read note.txt, overwrite note.txt with updated text, then read note.txt again"

    # Case A: omits final read -> must NOT be COMPLETED, step 3 failed
    p_miss = ScriptedProvider(
        isolated_config.model,
        [
            ModelResponse(tool_calls=[NormalizedToolCall(call_id="r1", name="read_file", arguments={"path": "note.txt"})]),
            ModelResponse(tool_calls=[NormalizedToolCall(call_id="w1", name="create_file", arguments={"path": "note.txt", "content": "NEW_V2", "overwrite": True})]),
            ModelResponse(content="Done."),
            ModelResponse(content="Done."),
            ModelResponse(content="Done."),
        ],
    )
    r_miss = AgentRunner(isolated_config, model_provider=p_miss, enable_browser=False)
    try:
        st_miss = r_miss.run(prompt, session_id="rb3_rwr_miss")
    finally:
        r_miss.close()
    assert st_miss["task_status"] != TaskStatus.COMPLETED.value
    assert [s["status"] for s in st_miss["task_plan"]] == ["completed", "completed", "failed"]

    # Case B: read -> overwrite -> read again -> COMPLETED and last read sees NEW_V2
    note.write_text("OLD_V1", encoding="utf-8")
    p_ok = ScriptedProvider(
        isolated_config.model,
        [
            ModelResponse(tool_calls=[NormalizedToolCall(call_id="r1", name="read_file", arguments={"path": "note.txt"})]),
            ModelResponse(tool_calls=[NormalizedToolCall(call_id="w1", name="create_file", arguments={"path": "note.txt", "content": "NEW_V2", "overwrite": True})]),
            ModelResponse(tool_calls=[NormalizedToolCall(call_id="r2", name="read_file", arguments={"path": "note.txt"})]),
            ModelResponse(content="Read OLD_V1, updated to NEW_V2, and verified NEW_V2."),
        ],
    )
    r_ok = AgentRunner(isolated_config, model_provider=p_ok, enable_browser=False)
    try:
        st_ok = r_ok.run(prompt, session_id="rb3_rwr_ok")
    finally:
        r_ok.close()
    assert st_ok["task_status"] == TaskStatus.COMPLETED.value
    assert [r["tool_name"] for r in st_ok["tool_results"]] == ["read_file", "create_file", "read_file"]
    assert [s["status"] for s in st_ok["task_plan"]] == ["completed", "completed", "completed"]
    assert st_ok["tool_results"][-1]["data"]["content"] == "NEW_V2"


def test_review_bug4_wrong_terminal_action_not_completed_and_allows_self_correction(
    isolated_config, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _ok_popen(argv: list[str], *a: Any, **kw: Any) -> _FakePopen:
        cmd_str = " ".join(str(x) for x in argv)
        if "git" in cmd_str:
            return _FakePopen(argv, returncode=0, stdout="M README.md\n", stderr="")
        return _FakePopen(argv, returncode=0, stdout="Python 3.12.13\n", stderr="")

    monkeypatch.setattr(subprocess, "Popen", _ok_popen)

    # Case A: model calls python_version instead of git_status -> NOT COMPLETED
    p_wrong = ScriptedProvider(
        isolated_config.model,
        [
            ModelResponse(tool_calls=[NormalizedToolCall(call_id="t1", name="run_restricted_command", arguments={"action": "python_version"})]),
            ModelResponse(content="Done."),
            ModelResponse(content="Done."),
            ModelResponse(content="Done."),
        ],
    )
    r_wrong = AgentRunner(isolated_config, model_provider=p_wrong, enable_browser=False)
    try:
        st_wrong = r_wrong.run("Run git status", session_id="rb4_wrong")
    finally:
        r_wrong.close()
    assert st_wrong["task_status"] != TaskStatus.COMPLETED.value
    assert any(s.get("status") == "failed" and "git_status" in str(s.get("failure_reason", "") + s.get("description", "")) for s in st_wrong["task_plan"])
    assert "git_status" in st_wrong["final_response"].lower()

    # Case B: model corrects itself after nudge -> COMPLETED
    p_fix = ScriptedProvider(
        isolated_config.model,
        [
            ModelResponse(tool_calls=[NormalizedToolCall(call_id="t1", name="run_restricted_command", arguments={"action": "python_version"})]),
            ModelResponse(content="Done."),
            ModelResponse(tool_calls=[NormalizedToolCall(call_id="t2", name="run_restricted_command", arguments={"action": "git_status"})]),
            ModelResponse(content="git status succeeded: M README.md"),
        ],
    )
    r_fix = AgentRunner(isolated_config, model_provider=p_fix, enable_browser=False)
    try:
        st_fix = r_fix.run("Run git status", session_id="rb4_fix")
    finally:
        r_fix.close()
    assert st_fix["task_status"] == TaskStatus.COMPLETED.value
    assert all(s.get("status") == "completed" for s in st_fix["task_plan"])


def test_review_bug4_two_distinct_terminal_commands(
    isolated_config, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _ok_popen(argv: list[str], *a: Any, **kw: Any) -> _FakePopen:
        cmd_str = " ".join(str(x) for x in argv)
        if "git" in cmd_str:
            return _FakePopen(argv, returncode=0, stdout="clean\n", stderr="")
        return _FakePopen(argv, returncode=0, stdout="Python 3.12.13\n", stderr="")

    monkeypatch.setattr(subprocess, "Popen", _ok_popen)
    prompt = "Check Python version and run git status"

    # Missing git_status -> NOT COMPLETED
    p_miss = ScriptedProvider(
        isolated_config.model,
        [
            ModelResponse(tool_calls=[NormalizedToolCall(call_id="t1", name="run_restricted_command", arguments={"action": "python_version"})]),
            ModelResponse(content="Done."),
            ModelResponse(content="Done."),
            ModelResponse(content="Done."),
        ],
    )
    r_miss = AgentRunner(isolated_config, model_provider=p_miss, enable_browser=False)
    try:
        st_miss = r_miss.run(prompt, session_id="rb4_two_miss")
    finally:
        r_miss.close()
    assert st_miss["task_status"] != TaskStatus.COMPLETED.value
    assert [s["status"] for s in st_miss["task_plan"]] == ["completed", "failed"]

    # Both executed -> COMPLETED
    p_ok = ScriptedProvider(
        isolated_config.model,
        [
            ModelResponse(tool_calls=[NormalizedToolCall(call_id="t1", name="run_restricted_command", arguments={"action": "python_version"})]),
            ModelResponse(tool_calls=[NormalizedToolCall(call_id="t2", name="run_restricted_command", arguments={"action": "git_status"})]),
            ModelResponse(content="Both checks completed."),
        ],
    )
    r_ok = AgentRunner(isolated_config, model_provider=p_ok, enable_browser=False)
    try:
        st_ok = r_ok.run(prompt, session_id="rb4_two_ok")
    finally:
        r_ok.close()
    assert st_ok["task_status"] == TaskStatus.COMPLETED.value
    assert [s["status"] for s in st_ok["task_plan"]] == ["completed", "completed"]


def test_review_bug5_proxy_launcher_alive_with_failed_inspection_is_not_verified_running(
    isolated_config, monkeypatch: pytest.MonkeyPatch
) -> None:
    if isolated_config.security.get_application("settings") is None:
        isolated_config.security.allowed_applications.append(
            isolated_config.security.allowed_applications[0].model_copy(
                update={
                    "alias": "settings",
                    "executable": "explorer.exe",
                    "launch_args": ["ms-settings:"],
                    "process_names": ["SystemSettings.exe"],
                    "allow_close": True,
                }
            )
        )
    monkeypatch.setattr(app_tools, "_resolve_executable", lambda exe: r"C:\Windows\explorer.exe")
    monkeypatch.setattr(app_tools.time, "sleep", lambda _: None)

    class _AliveLauncher:
        def __init__(self) -> None:
            self.pid = 9001

        def poll(self) -> None:
            return None

    monkeypatch.setattr(app_tools.subprocess, "Popen", lambda *a, **kw: _AliveLauncher())
    reg = build_default_registry(isolated_config)
    ctx = ToolContext(workspace_root=isolated_config.workspace_dir, config=isolated_config)

    # (a) Inspection fails while launcher PID 9001 stays alive -> ERROR (unknown), NOT verified_running=True
    def _raise_insp(names: list[str], **_kw: Any) -> list[int]:
        raise app_tools.ProcessInspectionError("tasklist denied")

    monkeypatch.setattr(app_tools, "_find_running_pids", _raise_insp)
    r_err = reg.execute("open_application", {"app_name": "settings"}, ctx)
    assert r_err.status == ToolStatus.ERROR
    assert r_err.error_category == "process_inspection_error"
    assert r_err.data.get("status") == "unknown"
    assert r_err.data.get("is_running") is None

    # (b) Inspection succeeds with [] while launcher stays alive -> verified_running=False, launch_requested, pid=None
    monkeypatch.setattr(app_tools, "_find_running_pids", lambda names, **_kw: [])
    r_req = reg.execute("open_application", {"app_name": "settings"}, ctx)
    assert r_req.status == ToolStatus.SUCCESS
    assert r_req.data["verified_running"] is False
    assert r_req.data["launch_status"] == "launch_requested"
    assert r_req.data["pid"] is None
    assert r_req.data["launcher_pid"] == 9001

    # (c) Inspection finds target PID 7777 -> verified_running=True, pid=7777 (not launcher 9001)
    monkeypatch.setattr(app_tools, "_find_running_pids", lambda names, **_kw: [7777])
    r_ok = reg.execute("open_application", {"app_name": "settings"}, ctx)
    assert r_ok.status == ToolStatus.SUCCESS
    assert r_ok.data["verified_running"] is True
    assert r_ok.data["launch_status"] == "verified_running"
    assert r_ok.data["pid"] == 7777
    assert r_ok.data["launcher_pid"] == 9001


def test_review_bug6_child_process_exits_promptly_after_uncooperative_thread_timeout(tmp_path) -> None:
    import json
    import sys

    late_file = tmp_path / "late_thread.txt"
    child_script = f"""
import json, time
from pathlib import Path
from pydantic import BaseModel, ConfigDict
from local_agent.agent.graph import AgentRunner, build_default_registry
from local_agent.config import load_config
from local_agent.models.provider import BaseModelProvider
from local_agent.schemas.models import ModelResponse, NormalizedToolCall, PermissionCategory, RiskLevel, ToolCategory
from local_agent.tools.base import BaseTool, ToolContext

class In(BaseModel):
    model_config = ConfigDict(extra="forbid")
    x: str
class Out(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ok: bool

calls = 0
def hang(args, ctx):
    global calls
    calls += 1
    time.sleep(6.0)
    Path(r"{late_file}").write_text("LATE", encoding="utf-8")
    return Out(ok=True), [], False

class P(BaseModelProvider):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.i = 0
    def generate(self, messages, *, system_prompt="", tools=None, temperature=None):
        self.i += 1
        return ModelResponse(tool_calls=[NormalizedToolCall(call_id=f"c{{self.i}}", name="hang_writer", arguments={{"x": "1"}})])
    def health_check(self):
        return {{"server_reachable": True, "model_available": True, "supports_tools": True}}

cfg = load_config(Path(r"D:\\local-computer-agent"), load_env_file=False)
cfg.workspace_dir = Path(r"{tmp_path / 'ws'}")
cfg.storage_dir = Path(r"{tmp_path / 'st'}")
cfg.logs_dir = Path(r"{tmp_path / 'lg'}")
cfg.memory.checkpoint_db_path = cfg.storage_dir / "cp.db"
cfg.memory.state_db_path = cfg.storage_dir / "state.db"
cfg.memory.artifacts_dir = cfg.storage_dir / "arts"
cfg.logging.jsonl_log_path = cfg.logs_dir / "agent.jsonl"
cfg.agent.enable_llm_planner = False
cfg.agent.max_retries = 3
cfg.ensure_runtime_dirs()

reg = build_default_registry(cfg)
reg.register(BaseTool(
    name="hang_writer", description="Hangs", input_schema=In, output_schema=Out,
    category=ToolCategory.GENERAL, risk_level=RiskLevel.MEDIUM,
    required_permissions=[PermissionCategory.WORKSPACE_WRITE],
    timeout_seconds=0.1, handler=hang, idempotent=False,
))
runner = AgentRunner(cfg, model_provider=P(cfg.model), tool_registry=reg, enable_browser=False)
try:
    st = runner.run("run hang writer", session_id="s_hang_thread")
finally:
    runner.close()
print(json.dumps({{"task_status": st["task_status"], "calls": calls, "error_category": st["tool_results"][-1].get("error_category")}}))
"""
    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, "-c", child_script],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    elapsed = time.perf_counter() - t0
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload["task_status"] == TaskStatus.FAILED.value
    assert payload["calls"] == 1
    assert payload["error_category"] == "timeout_indeterminate"
    # Handler sleeps 6.0s; exiting under 4.5s proves Python did NOT wait on the daemon worker
    assert elapsed < 4.5, f"Child process hung waiting for uncooperative worker: {elapsed:.2f}s"
    assert not late_file.exists()


def test_review_bug6_process_isolated_handler_hard_killed_no_late_write_and_no_retry(tmp_path) -> None:
    import json
    import sys

    started_file = tmp_path / "started.txt"
    late_file = tmp_path / "late_proc.txt"
    child_script = f"""
import json, time
from pathlib import Path
from local_agent.agent.graph import AgentRunner, build_default_registry
from local_agent.config import load_config
from local_agent.models.provider import BaseModelProvider
from local_agent.schemas.models import ModelResponse, NormalizedToolCall, PermissionCategory, RiskLevel, ToolCategory
from local_agent.tools.base import BaseTool
from tests.fixtures.uncooperative_worker import IsolatedSlowIn, IsolatedSlowOut, uncooperative_slow_handler

class P(BaseModelProvider):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.i = 0
    def generate(self, messages, *, system_prompt="", tools=None, temperature=None):
        self.i += 1
        return ModelResponse(tool_calls=[NormalizedToolCall(
            call_id=f"c{{self.i}}",
            name="iso_slow_writer",
            arguments={{
                "started_file": r"{started_file}",
                "late_file": r"{late_file}",
                "sleep_seconds": 8.0,
            }},
        )])
    def health_check(self):
        return {{"server_reachable": True, "model_available": True, "supports_tools": True}}

cfg = load_config(Path(r"D:\\local-computer-agent"), load_env_file=False)
cfg.workspace_dir = Path(r"{tmp_path / 'ws'}")
cfg.storage_dir = Path(r"{tmp_path / 'st'}")
cfg.logs_dir = Path(r"{tmp_path / 'lg'}")
cfg.memory.checkpoint_db_path = cfg.storage_dir / "cp.db"
cfg.memory.state_db_path = cfg.storage_dir / "state.db"
cfg.memory.artifacts_dir = cfg.storage_dir / "arts"
cfg.logging.jsonl_log_path = cfg.logs_dir / "agent.jsonl"
cfg.agent.enable_llm_planner = False
cfg.agent.max_retries = 3
cfg.ensure_runtime_dirs()

reg = build_default_registry(cfg)
reg.register(BaseTool(
    name="iso_slow_writer", description="Isolated slow writer",
    input_schema=IsolatedSlowIn, output_schema=IsolatedSlowOut,
    category=ToolCategory.GENERAL, risk_level=RiskLevel.MEDIUM,
    required_permissions=[PermissionCategory.WORKSPACE_WRITE],
    timeout_seconds=0.25, handler=uncooperative_slow_handler,
    idempotent=False, execution_mode="process",
))
runner = AgentRunner(cfg, model_provider=P(cfg.model), tool_registry=reg, enable_browser=False)
try:
    st = runner.run("run isolated writer", session_id="s_iso_proc")
    time.sleep(0.5)  # Prove worker was killed immediately, not merely on child exit
finally:
    runner.close()
print(json.dumps({{
    "task_status": st["task_status"],
    "tool_count": len(st["tool_results"]),
    "last_result": st["tool_results"][-1],
}}))
"""
    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, "-c", child_script],
        cwd=r"D:\local-computer-agent",
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    elapsed = time.perf_counter() - t0
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    last_res = payload["last_result"]
    assert payload["task_status"] == TaskStatus.FAILED.value
    assert payload["tool_count"] == 1
    assert last_res["status"] == ToolStatus.TIMEOUT.value
    assert last_res["error_category"] == "timeout_indeterminate"
    assert last_res["data"]["worker_terminated"] is True
    assert last_res["data"]["worker_still_running"] is False
    assert last_res["data"]["outcome_uncertain"] is True
    assert started_file.is_file()
    # Worker sleeps 8.0s; total child+spawn+0.5s wait under 6.0s proves hard kill on timeout
    assert elapsed < 6.0, f"Isolated worker was not killed promptly: {elapsed:.2f}s"
    time.sleep(0.8)
    assert not late_file.exists(), "Killed isolated worker still wrote late_file!"

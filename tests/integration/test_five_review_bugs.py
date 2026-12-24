"""Reproduction and regression tests for the 5 review bugs:

1. Intent classification: guidance (how-to) vs polite action request vs live status query.
2. Cross-target before-after dependencies (`depends_on`) and premature write guard.
3. Decoupled write-intent and destination extraction + unresolved destination handling.
4. Object conjunction (`và`/`and`) verb inheritance + quoted filename protection.
5. Removal of single-clause `app_close` verification bypass.
"""

from __future__ import annotations

import subprocess
from typing import Any

import pytest

from local_agent.agent.graph import AgentRunner, build_default_registry
from local_agent.agent.requirements import extract_verifiable_steps, reconcile_plan_steps
from local_agent.models.provider import BaseModelProvider
from local_agent.schemas.models import (
    ModelResponse,
    NormalizedToolCall,
    TaskStatus,
    ToolStatus,
)
from local_agent.tools import applications as app_tools


class RecordingScriptedProvider(BaseModelProvider):
    """Scripted provider that records every tool schema list exposed to the model."""

    def __init__(
        self,
        config: Any,
        responses: list[ModelResponse],
        *,
        fallback_text: str = "Done.",
    ) -> None:
        super().__init__(config)
        self._responses = list(responses)
        self._fallback_text = fallback_text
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
        names = [
            str(t.get("function", {}).get("name", ""))
            for t in (tools or [])
            if isinstance(t, dict)
        ]
        self.seen_tool_names.append(names)
        if self.calls >= len(self._responses):
            return ModelResponse(content=self._fallback_text, model_name="scripted")
        resp = self._responses[self.calls]
        self.calls += 1
        return resp

    def health_check(self) -> dict[str, Any]:
        return {
            "provider": "scripted",
            "server_reachable": True,
            "model_available": True,
            "supports_tools": True,
        }


class _FakePopen:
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


def _mock_open_handler(reg: Any, open_calls: list[str], monkeypatch: pytest.MonkeyPatch) -> None:
    def _fake_open(args: Any, ctx: Any) -> Any:
        open_calls.append(args.app_name)
        return (
            app_tools.OpenApplicationOutput(
                app_name=args.app_name,
                executable="fake_discord.exe",
                pid=5151,
                launched=True,
                verified_running=True,
            ),
            [],
            False,
        )

    monkeypatch.setattr(reg.get("open_application"), "handler", _fake_open)


def _mock_close_handler(
    reg: Any,
    close_calls: list[str],
    monkeypatch: pytest.MonkeyPatch,
    *,
    was_running: bool = True,
    closed: bool = True,
    remaining_running: bool = False,
    message: str = "",
) -> None:
    def _fake_close(args: Any, ctx: Any) -> Any:
        close_calls.append(args.app_name)
        return (
            app_tools.CloseApplicationOutput(
                app_name=args.app_name,
                process_names=["Discord.exe"],
                closed=closed,
                was_running=was_running,
                terminated_pids=[6161] if was_running and closed else [],
                remaining_running=remaining_running,
                message=message
                or (
                    f"Closed '{args.app_name}'."
                    if closed
                    else (
                        f"Application '{args.app_name}' is not currently running."
                        if not was_running
                        else f"Process(es) for '{args.app_name}' are still running."
                    )
                ),
            ),
            [],
            False,
        )

    monkeypatch.setattr(reg.get("close_application"), "handler", _fake_close)


def _mock_check_handler(
    reg: Any,
    check_calls: list[str],
    monkeypatch: pytest.MonkeyPatch,
    *,
    is_running: bool = False,
) -> None:
    def _fake_check(args: Any, ctx: Any) -> Any:
        check_calls.append(args.app_name)
        return (
            app_tools.CheckApplicationStatusOutput(
                app_name=args.app_name,
                process_names=["Discord.exe"],
                status="running" if is_running else "not_running",
                is_running=is_running,
                pids=[6161] if is_running else [],
                message=(
                    f"Application '{args.app_name}' is running (PID(s): [6161])."
                    if is_running
                    else f"Application '{args.app_name}' is not currently running."
                ),
            ),
            [],
            False,
        )

    monkeypatch.setattr(reg.get("check_application_status"), "handler", _fake_check)


# ---------------------------------------------------------------------------
# Bug 1: How-to guidance vs polite action request vs live status query
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "prompt",
    [
        "Làm sao để mở Discord?",
        "How do I open Discord?",
        "Hướng dẫn cách tạo file report.md?",
        "How can I check git status?",
    ],
)
def test_bug1_guidance_questions_expose_no_tools_and_complete_in_one_turn(
    isolated_config, prompt: str
) -> None:
    _ensure_discord_spec(isolated_config)
    isolated_config.security.human_approval_enabled = False
    provider = RecordingScriptedProvider(
        isolated_config.model,
        [ModelResponse(content="Đây là hướng dẫn từng bước để bạn tự thực hiện.")],
    )
    runner = AgentRunner(isolated_config, model_provider=provider, enable_browser=False)
    try:
        state = runner.run(prompt, session_id=f"b1_guide_{abs(hash(prompt)) % 10000}")
    finally:
        runner.close()

    assert state["task_status"] == TaskStatus.COMPLETED.value
    assert provider.seen_tool_names == [[]]
    assert state["tool_results"] == []

    assert state["anti_hallucination_rejections"] == 0
    assert not (isolated_config.workspace_dir / "report.md").exists()


@pytest.mark.parametrize(
    "prompt",
    [
        "Mở Discord giúp tôi nhé?",
        "Can you open Discord for me?",
    ],
)
def test_bug1_polite_action_questions_require_execution(
    isolated_config, monkeypatch: pytest.MonkeyPatch, prompt: str
) -> None:
    _ensure_discord_spec(isolated_config)
    isolated_config.security.human_approval_enabled = False

    # Case A: model just replies "Done." -> must NOT return COMPLETED
    open_calls_miss: list[str] = []
    reg_miss = build_default_registry(isolated_config)
    _mock_open_handler(reg_miss, open_calls_miss, monkeypatch)
    p_miss = RecordingScriptedProvider(isolated_config.model, [ModelResponse(content="Done.")])
    r_miss = AgentRunner(isolated_config, model_provider=p_miss, tool_registry=reg_miss, enable_browser=False)
    try:
        st_miss = r_miss.run(prompt, session_id=f"b1_pol_miss_{abs(hash(prompt)) % 10000}")
    finally:
        r_miss.close()
    assert st_miss["task_status"] != TaskStatus.COMPLETED.value
    assert open_calls_miss == []
    assert "open_application" in p_miss.seen_tool_names[0]

    # Case B: model calls open_application(discord) -> COMPLETED
    open_calls_ok: list[str] = []
    reg_ok = build_default_registry(isolated_config)
    _mock_open_handler(reg_ok, open_calls_ok, monkeypatch)
    p_ok = RecordingScriptedProvider(
        isolated_config.model,
        [
            ModelResponse(
                tool_calls=[
                    NormalizedToolCall(
                        call_id="o1", name="open_application", arguments={"app_name": "discord"}
                    )
                ]
            ),
            ModelResponse(content="Đã mở Discord."),
        ],
    )
    r_ok = AgentRunner(isolated_config, model_provider=p_ok, tool_registry=reg_ok, enable_browser=False)
    try:
        st_ok = r_ok.run(prompt, session_id=f"b1_pol_ok_{abs(hash(prompt)) % 10000}")
    finally:
        r_ok.close()
    assert st_ok["task_status"] == TaskStatus.COMPLETED.value
    assert open_calls_ok == ["discord"]


@pytest.mark.parametrize(
    "prompt",
    [
        "Discord có đang chạy không?",
        "Is Discord running?",
    ],
)
def test_bug1_status_query_exposes_only_read_only_status_tool(
    isolated_config, monkeypatch: pytest.MonkeyPatch, prompt: str
) -> None:
    _ensure_discord_spec(isolated_config)
    isolated_config.security.human_approval_enabled = False

    # Case A: model hallucinates without calling check_application_status -> must NOT complete
    check_calls_miss: list[str] = []
    reg_miss = build_default_registry(isolated_config)
    _mock_check_handler(reg_miss, check_calls_miss, monkeypatch, is_running=True)
    p_miss = RecordingScriptedProvider(
        isolated_config.model,
        [ModelResponse(content="Có, Discord đang chạy.")],
        fallback_text="Có, Discord đang chạy.",
    )
    r_miss = AgentRunner(isolated_config, model_provider=p_miss, tool_registry=reg_miss, enable_browser=False)
    try:
        st_miss = r_miss.run(prompt, session_id=f"b1_stat_miss_{abs(hash(prompt)) % 10000}")
    finally:
        r_miss.close()
    assert "check_application_status" in p_miss.seen_tool_names[0]
    assert "open_application" not in p_miss.seen_tool_names[0]
    assert "close_application" not in p_miss.seen_tool_names[0]
    assert st_miss["task_status"] != TaskStatus.COMPLETED.value
    assert check_calls_miss == []

    # Case B: model calls check_application_status -> COMPLETED
    check_calls_ok: list[str] = []
    reg_ok = build_default_registry(isolated_config)
    _mock_check_handler(reg_ok, check_calls_ok, monkeypatch, is_running=True)
    p_ok = RecordingScriptedProvider(
        isolated_config.model,
        [
            ModelResponse(
                tool_calls=[
                    NormalizedToolCall(
                        call_id="ck1",
                        name="check_application_status",
                        arguments={"app_name": "discord"},
                    )
                ]
            ),
            ModelResponse(content="Discord đang chạy (PID 6161)."),
        ],
    )
    r_ok = AgentRunner(isolated_config, model_provider=p_ok, tool_registry=reg_ok, enable_browser=False)
    try:
        st_ok = r_ok.run(prompt, session_id=f"b1_stat_ok_{abs(hash(prompt)) % 10000}")
    finally:
        r_ok.close()
    assert st_ok["task_status"] == TaskStatus.COMPLETED.value
    assert check_calls_ok == ["discord"]
    assert "open_application" not in p_ok.seen_tool_names[0]
    assert "close_application" not in p_ok.seen_tool_names[0]


# ---------------------------------------------------------------------------
# Bug 2: Cross-target before-after dependencies & premature write guard
# ---------------------------------------------------------------------------


def test_bug2_reconcile_rejects_write_before_read_across_different_targets(isolated_config) -> None:
    ws = isolated_config.workspace_dir
    (ws / "source.txt").write_text("SOURCE_TOKEN", encoding="utf-8")
    (ws / "report.md").write_text("PREMATURE", encoding="utf-8")

    plan = extract_verifiable_steps("Đọc source.txt rồi ghi report.md", ["filesystem"])
    assert len(plan) == 2
    assert plan[1].get("depends_on") == [plan[0]["step_id"]]

    reversed_results = [
        {
            "tool_name": "create_file",
            "status": ToolStatus.SUCCESS.value,
            "data": {"path": "report.md", "verified_exists": True},
        },
        {
            "tool_name": "read_file",
            "status": ToolStatus.SUCCESS.value,
            "data": {"path": "source.txt", "content": "SOURCE_TOKEN"},
        },
    ]
    reconciled, unsat, _ = reconcile_plan_steps(plan, reversed_results, ws)
    assert reconciled[0]["status"] == "completed"
    assert reconciled[1]["status"] != "completed"
    assert any(s["step_id"] == plan[1]["step_id"] for _, s, _ in unsat)


@pytest.mark.parametrize(
    ("prompt", "src_name", "dst_name"),
    [
        ("Đọc source.txt rồi ghi report.md", "source.txt", "report.md"),
        ("Read input.txt then write output.md", "input.txt", "output.md"),
        ("Đọc data.txt sau đó lưu kết quả vào out.md", "data.txt", "out.md"),
    ],
)
def test_bug2_premature_write_blocked_before_disk_then_recovers(
    isolated_config, prompt: str, src_name: str, dst_name: str
) -> None:
    ws = isolated_config.workspace_dir
    (ws / src_name).write_text("FACT_9988", encoding="utf-8")

    # Model attempts create_file BEFORE read_file -> must be blocked before disk write,
    # then reads source and writes destination.
    provider = RecordingScriptedProvider(
        isolated_config.model,
        [
            ModelResponse(
                tool_calls=[
                    NormalizedToolCall(
                        call_id="w_early",
                        name="create_file",
                        arguments={"path": dst_name, "content": "GUESSED"},
                    )
                ]
            ),
            ModelResponse(
                tool_calls=[
                    NormalizedToolCall(
                        call_id="r1",
                        name="read_file",
                        arguments={"path": src_name},
                    )
                ]
            ),
            ModelResponse(
                tool_calls=[
                    NormalizedToolCall(
                        call_id="w_after",
                        name="create_file",
                        arguments={"path": dst_name, "content": "Verified: FACT_9988"},
                    )
                ]
            ),
            ModelResponse(content=f"Đã đọc {src_name} và ghi {dst_name}."),
        ],
    )
    runner = AgentRunner(isolated_config, model_provider=provider, enable_browser=False)
    try:
        state = runner.run(prompt, session_id=f"b2_recover_{dst_name}")
    finally:
        runner.close()

    assert state["task_status"] == TaskStatus.COMPLETED.value
    ok_tools = [
        r["tool_name"]
        for r in state["tool_results"]
        if r.get("status") == ToolStatus.SUCCESS.value
    ]
    assert ok_tools == ["read_file", "create_file"]
    blocked_early = [
        r
        for r in state["tool_results"]
        if r.get("tool_name") == "create_file" and r.get("status") != ToolStatus.SUCCESS.value
    ]
    assert len(blocked_early) == 1
    assert "FACT_9988" in (ws / dst_name).read_text(encoding="utf-8")


def test_bug2_premature_write_without_subsequent_read_never_touches_disk(isolated_config) -> None:
    ws = isolated_config.workspace_dir
    (ws / "source.txt").write_text("SECRET_CONTENT", encoding="utf-8")
    provider = RecordingScriptedProvider(
        isolated_config.model,
        [
            ModelResponse(
                tool_calls=[
                    NormalizedToolCall(
                        call_id="w1",
                        name="create_file",
                        arguments={"path": "report.md", "content": "FABRICATED"},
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
        state = runner.run("Đọc source.txt rồi ghi report.md", session_id="b2_never_disk")
    finally:
        runner.close()

    assert state["task_status"] != TaskStatus.COMPLETED.value
    assert not (ws / "report.md").exists()


def test_bug2_parallel_reads_allow_any_order_while_sequential_reads_enforce_order(
    isolated_config,
) -> None:
    ws = isolated_config.workspace_dir
    (ws / "a.txt").write_text("AAA", encoding="utf-8")
    (ws / "b.txt").write_text("BBB", encoding="utf-8")

    # Parallel "và": b then a -> COMPLETED
    p_par = RecordingScriptedProvider(
        isolated_config.model,
        [
            ModelResponse(tool_calls=[NormalizedToolCall(call_id="r1", name="read_file", arguments={"path": "b.txt"})]),
            ModelResponse(tool_calls=[NormalizedToolCall(call_id="r2", name="read_file", arguments={"path": "a.txt"})]),
            ModelResponse(content="Đã đọc cả hai file."),
        ],
    )
    r_par = AgentRunner(isolated_config, model_provider=p_par, enable_browser=False)
    try:
        st_par = r_par.run("đọc a.txt và b.txt", session_id="b2_par_ok")
    finally:
        r_par.close()
    assert st_par["task_status"] == TaskStatus.COMPLETED.value
    assert all(s.get("status") == "completed" for s in st_par["task_plan"])

    # Sequential "rồi": b then a -> NOT COMPLETED
    p_seq_bad = RecordingScriptedProvider(
        isolated_config.model,
        [
            ModelResponse(tool_calls=[NormalizedToolCall(call_id="r1", name="read_file", arguments={"path": "b.txt"})]),
            ModelResponse(tool_calls=[NormalizedToolCall(call_id="r2", name="read_file", arguments={"path": "a.txt"})]),
            ModelResponse(content="Done."),
            ModelResponse(content="Done."),
            ModelResponse(content="Done."),
        ],
    )
    r_seq_bad = AgentRunner(isolated_config, model_provider=p_seq_bad, enable_browser=False)
    try:
        st_seq_bad = r_seq_bad.run("đọc a.txt rồi đọc b.txt", session_id="b2_seq_bad")
    finally:
        r_seq_bad.close()
    assert st_seq_bad["task_status"] != TaskStatus.COMPLETED.value
    assert st_seq_bad["task_plan"][0]["status"] == "completed"
    assert st_seq_bad["task_plan"][1]["status"] == "failed"

    # Sequential "rồi": a then b -> COMPLETED
    p_seq_ok = RecordingScriptedProvider(
        isolated_config.model,
        [
            ModelResponse(tool_calls=[NormalizedToolCall(call_id="r1", name="read_file", arguments={"path": "a.txt"})]),
            ModelResponse(tool_calls=[NormalizedToolCall(call_id="r2", name="read_file", arguments={"path": "b.txt"})]),
            ModelResponse(content="Đã đọc a.txt rồi b.txt."),
        ],
    )
    r_seq_ok = AgentRunner(isolated_config, model_provider=p_seq_ok, enable_browser=False)
    try:
        st_seq_ok = r_seq_ok.run("đọc a.txt rồi đọc b.txt", session_id="b2_seq_ok")
    finally:
        r_seq_ok.close()
    assert st_seq_ok["task_status"] == TaskStatus.COMPLETED.value


# ---------------------------------------------------------------------------
# Bug 3: Flexible write phrasing & unresolved destination handling
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("prompt", "target"),
    [
        ("Đọc source.txt rồi lưu nội dung của nó vào report.md", "report.md"),
        ("Read source.txt then save its contents to report.md", "report.md"),
        (
            'Đọc source.txt rồi lưu toàn bộ thông tin quan trọng vào "báo cáo mới.md"',
            "báo cáo mới.md",
        ),
        (
            'Read source.txt and export all key figures into "quarterly summary.md"',
            "quarterly summary.md",
        ),
    ],
)
def test_bug3_flexible_write_phrasing_enforces_exact_target(
    isolated_config, prompt: str, target: str
) -> None:
    ws = isolated_config.workspace_dir
    (ws / "source.txt").write_text("METRIC_Z=777", encoding="utf-8")

    # Missing write -> must NOT complete
    p_miss = RecordingScriptedProvider(
        isolated_config.model,
        [
            ModelResponse(tool_calls=[NormalizedToolCall(call_id="r1", name="read_file", arguments={"path": "source.txt"})]),
            ModelResponse(content="Done."),
            ModelResponse(content="Done."),
            ModelResponse(content="Done."),
        ],
    )
    r_miss = AgentRunner(isolated_config, model_provider=p_miss, enable_browser=False)
    try:
        st_miss = r_miss.run(prompt, session_id=f"b3_miss_{abs(hash(prompt)) % 10000}")
    finally:
        r_miss.close()
    assert st_miss["task_status"] != TaskStatus.COMPLETED.value
    assert not (ws / target).exists()

    # Pre-existing stale target file -> must NOT complete
    (ws / target).write_text("STALE_OLD", encoding="utf-8")
    p_stale = RecordingScriptedProvider(
        isolated_config.model,
        [
            ModelResponse(tool_calls=[NormalizedToolCall(call_id="r1", name="read_file", arguments={"path": "source.txt"})]),
            ModelResponse(content="Done."),
            ModelResponse(content="Done."),
            ModelResponse(content="Done."),
        ],
    )
    r_stale = AgentRunner(isolated_config, model_provider=p_stale, enable_browser=False)
    try:
        st_stale = r_stale.run(prompt, session_id=f"b3_stale_{abs(hash(prompt)) % 10000}")
    finally:
        r_stale.close()
    assert st_stale["task_status"] != TaskStatus.COMPLETED.value
    assert (ws / target).read_text(encoding="utf-8") == "STALE_OLD"

    # Full read + write exact target -> COMPLETED
    p_ok = RecordingScriptedProvider(
        isolated_config.model,
        [
            ModelResponse(tool_calls=[NormalizedToolCall(call_id="r1", name="read_file", arguments={"path": "source.txt"})]),
            ModelResponse(
                tool_calls=[
                    NormalizedToolCall(
                        call_id="w1",
                        name="create_file",
                        arguments={"path": target, "content": "METRIC_Z=777", "overwrite": True},
                    )
                ]
            ),
            ModelResponse(content="Đã lưu xong."),
        ],
    )
    isolated_config.security.human_approval_enabled = False
    r_ok = AgentRunner(isolated_config, model_provider=p_ok, enable_browser=False)
    try:
        st_ok = r_ok.run(prompt, session_id=f"b3_ok_{abs(hash(prompt)) % 10000}")
    finally:
        r_ok.close()
    assert st_ok["task_status"] == TaskStatus.COMPLETED.value
    assert "METRIC_Z=777" in (ws / target).read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "prompt",
    [
        "Đọc source.txt rồi lưu lại giúp tôi",
        "Read source.txt then save its contents",
    ],
)
def test_bug3_unresolved_save_destination_never_drops_step_or_guesses_file(
    isolated_config, prompt: str
) -> None:
    ws = isolated_config.workspace_dir
    (ws / "source.txt").write_text("DATA_123", encoding="utf-8")

    # Model reads source and says "Done." -> must NOT complete; keeps unresolved step
    p_done = RecordingScriptedProvider(
        isolated_config.model,
        [
            ModelResponse(tool_calls=[NormalizedToolCall(call_id="r1", name="read_file", arguments={"path": "source.txt"})]),
            ModelResponse(content="Done."),
        ],
    )
    r_done = AgentRunner(isolated_config, model_provider=p_done, enable_browser=False)
    try:
        st_done = r_done.run(prompt, session_id=f"b3_unres_{abs(hash(prompt)) % 10000}")
    finally:
        r_done.close()
    assert st_done["task_status"] != TaskStatus.COMPLETED.value
    assert any(s.get("status") == "completed" for s in st_done["task_plan"])
    unresolved = [s for s in st_done["task_plan"] if s.get("unresolved") is True]
    assert len(unresolved) == 1
    assert unresolved[0]["status"] == "pending"

    # Model tries to guess a filename "guess.md" -> blocked before touching disk
    p_guess = RecordingScriptedProvider(
        isolated_config.model,
        [
            ModelResponse(tool_calls=[NormalizedToolCall(call_id="r1", name="read_file", arguments={"path": "source.txt"})]),
            ModelResponse(
                tool_calls=[
                    NormalizedToolCall(
                        call_id="w1",
                        name="create_file",
                        arguments={"path": "guess.md", "content": "DATA_123"},
                    )
                ]
            ),
            ModelResponse(content="Bạn muốn tôi lưu vào file nào?"),
        ],
    )
    r_guess = AgentRunner(isolated_config, model_provider=p_guess, enable_browser=False)
    try:
        st_guess = r_guess.run(prompt, session_id=f"b3_guess_{abs(hash(prompt)) % 10000}")
    finally:
        r_guess.close()
    assert st_guess["task_status"] != TaskStatus.COMPLETED.value
    assert not (ws / "guess.md").exists()


# ---------------------------------------------------------------------------
# Bug 4: Object conjunction verb inheritance & quoted filename preservation
# ---------------------------------------------------------------------------


def test_bug4_object_conjunction_read_two_files(isolated_config) -> None:
    ws = isolated_config.workspace_dir
    (ws / "a.txt").write_text("ALPHA", encoding="utf-8")
    (ws / "b.txt").write_text("BETA", encoding="utf-8")

    # Reading only a.txt must NOT complete
    p_miss = RecordingScriptedProvider(
        isolated_config.model,
        [
            ModelResponse(tool_calls=[NormalizedToolCall(call_id="r1", name="read_file", arguments={"path": "a.txt"})]),
            ModelResponse(content="Done."),
            ModelResponse(content="Done."),
            ModelResponse(content="Done."),
        ],
    )
    r_miss = AgentRunner(isolated_config, model_provider=p_miss, enable_browser=False)
    try:
        st_miss = r_miss.run("Đọc a.txt và b.txt", session_id="b4_read_miss")
    finally:
        r_miss.close()
    assert st_miss["task_status"] != TaskStatus.COMPLETED.value
    assert st_miss["task_plan"][0]["status"] == "completed"
    assert st_miss["task_plan"][1]["status"] == "failed"

    # Reading both succeeds
    p_ok = RecordingScriptedProvider(
        isolated_config.model,
        [
            ModelResponse(tool_calls=[NormalizedToolCall(call_id="r1", name="read_file", arguments={"path": "a.txt"})]),
            ModelResponse(tool_calls=[NormalizedToolCall(call_id="r2", name="read_file", arguments={"path": "b.txt"})]),
            ModelResponse(content="Đã đọc a.txt và b.txt."),
        ],
    )
    r_ok = AgentRunner(isolated_config, model_provider=p_ok, enable_browser=False)
    try:
        st_ok = r_ok.run("Đọc a.txt và b.txt", session_id="b4_read_ok")
    finally:
        r_ok.close()
    assert st_ok["task_status"] == TaskStatus.COMPLETED.value


@pytest.mark.parametrize(
    ("prompt", "first", "second"),
    [
        ("Create files one.txt and two.txt", "one.txt", "two.txt"),
        ("Tạo file mot.txt và hai.txt", "mot.txt", "hai.txt"),
    ],
)
def test_bug4_object_conjunction_create_two_files(
    isolated_config, prompt: str, first: str, second: str
) -> None:
    ws = isolated_config.workspace_dir

    # Only creating first file -> must NOT complete
    p_miss = RecordingScriptedProvider(
        isolated_config.model,
        [
            ModelResponse(tool_calls=[NormalizedToolCall(call_id="w1", name="create_file", arguments={"path": first, "content": "1"})]),
            ModelResponse(content="Done."),
            ModelResponse(content="Done."),
            ModelResponse(content="Done."),
        ],
    )
    r_miss = AgentRunner(isolated_config, model_provider=p_miss, enable_browser=False)
    try:
        st_miss = r_miss.run(prompt, session_id=f"b4_cr_miss_{first}")
    finally:
        r_miss.close()
    assert st_miss["task_status"] != TaskStatus.COMPLETED.value
    assert (ws / first).is_file()
    assert not (ws / second).exists()
    assert st_miss["task_plan"][1]["status"] == "failed"

    # Creating both -> COMPLETED
    p_ok = RecordingScriptedProvider(
        isolated_config.model,
        [
            ModelResponse(tool_calls=[NormalizedToolCall(call_id="w1", name="create_file", arguments={"path": first, "content": "1", "overwrite": True})]),
            ModelResponse(tool_calls=[NormalizedToolCall(call_id="w2", name="create_file", arguments={"path": second, "content": "2"})]),
            ModelResponse(content="Đã tạo cả hai file."),
        ],
    )
    r_ok = AgentRunner(isolated_config, model_provider=p_ok, enable_browser=False)
    try:
        st_ok = r_ok.run(prompt, session_id=f"b4_cr_ok_{first}")
    finally:
        r_ok.close()
    assert st_ok["task_status"] == TaskStatus.COMPLETED.value
    assert (ws / first).is_file() and (ws / second).is_file()


def test_bug4_quoted_filename_with_and_stays_single_step(isolated_config) -> None:
    ws = isolated_config.workspace_dir
    (ws / "research and notes.txt").write_text("SINGLE_FILE", encoding="utf-8")

    steps = extract_verifiable_steps('Đọc "research and notes.txt"', ["filesystem"])
    assert len(steps) == 1
    assert steps[0]["verification"] == {"type": "file_read", "path": "research and notes.txt"}

    provider = RecordingScriptedProvider(
        isolated_config.model,
        [
            ModelResponse(
                tool_calls=[
                    NormalizedToolCall(
                        call_id="r1",
                        name="read_file",
                        arguments={"path": "research and notes.txt"},
                    )
                ]
            ),
            ModelResponse(content="Nội dung: SINGLE_FILE"),
        ],
    )
    runner = AgentRunner(isolated_config, model_provider=provider, enable_browser=False)
    try:
        state = runner.run('Đọc "research and notes.txt"', session_id="b4_quoted")
    finally:
        runner.close()
    assert state["task_status"] == TaskStatus.COMPLETED.value
    assert len(state["tool_results"]) == 1


@pytest.mark.parametrize(
    ("prompt", "f1", "f2", "out_file"),
    [
        ("Đọc a.txt và b.txt rồi ghi summary.md", "a.txt", "b.txt", "summary.md"),
        ("Read alpha.txt and beta.txt then write combined.md", "alpha.txt", "beta.txt", "combined.md"),
    ],
)
def test_bug4_compound_write_depends_on_both_reads(
    isolated_config, prompt: str, f1: str, f2: str, out_file: str
) -> None:
    ws = isolated_config.workspace_dir
    (ws / f1).write_text("VAL_ONE", encoding="utf-8")
    (ws / f2).write_text("VAL_TWO", encoding="utf-8")

    # Verify plan dependency graph directly
    plan = extract_verifiable_steps(prompt, ["filesystem"])
    assert len(plan) == 3
    assert plan[2].get("depends_on") == [plan[0]["step_id"], plan[1]["step_id"]]

    # Reading only first file then attempting to write -> blocked before disk write, NOT COMPLETED
    p_bad = RecordingScriptedProvider(
        isolated_config.model,
        [
            ModelResponse(tool_calls=[NormalizedToolCall(call_id="r1", name="read_file", arguments={"path": f1})]),
            ModelResponse(
                tool_calls=[
                    NormalizedToolCall(
                        call_id="w1",
                        name="create_file",
                        arguments={"path": out_file, "content": "ONLY_ONE"},
                    )
                ]
            ),
            ModelResponse(content="Done."),
            ModelResponse(content="Done."),
            ModelResponse(content="Done."),
        ],
    )
    r_bad = AgentRunner(isolated_config, model_provider=p_bad, enable_browser=False)
    try:
        st_bad = r_bad.run(prompt, session_id=f"b4_cmp_bad_{out_file}")
    finally:
        r_bad.close()
    assert st_bad["task_status"] != TaskStatus.COMPLETED.value
    assert not (ws / out_file).exists()

    # Reversed parallel reads (f2 then f1) then write -> COMPLETED
    p_ok = RecordingScriptedProvider(
        isolated_config.model,
        [
            ModelResponse(tool_calls=[NormalizedToolCall(call_id="r2", name="read_file", arguments={"path": f2})]),
            ModelResponse(tool_calls=[NormalizedToolCall(call_id="r1", name="read_file", arguments={"path": f1})]),
            ModelResponse(
                tool_calls=[
                    NormalizedToolCall(
                        call_id="w1",
                        name="create_file",
                        arguments={"path": out_file, "content": "VAL_ONE + VAL_TWO"},
                    )
                ]
            ),
            ModelResponse(content="Đã tổng hợp xong."),
        ],
    )
    r_ok = AgentRunner(isolated_config, model_provider=p_ok, enable_browser=False)
    try:
        st_ok = r_ok.run(prompt, session_id=f"b4_cmp_ok_{out_file}")
    finally:
        r_ok.close()
    assert st_ok["task_status"] == TaskStatus.COMPLETED.value
    assert "VAL_ONE" in (ws / out_file).read_text(encoding="utf-8")
    assert "VAL_TWO" in (ws / out_file).read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Bug 5: Remove single-clause app_close verification exception
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "prompt",
    [
        "Close Discord.",
        "Đóng Discord.",
        "Please shut down Discord",
        "Tắt ứng dụng Discord giúp tôi",
    ],
)
def test_bug5_single_close_done_without_tool_fails(
    isolated_config, monkeypatch: pytest.MonkeyPatch, prompt: str
) -> None:
    _ensure_discord_spec(isolated_config)
    close_calls: list[str] = []
    reg = build_default_registry(isolated_config)
    _mock_close_handler(reg, close_calls, monkeypatch)

    provider = RecordingScriptedProvider(isolated_config.model, [ModelResponse(content="Done.")])
    runner = AgentRunner(isolated_config, model_provider=provider, tool_registry=reg, enable_browser=False)
    try:
        state = runner.run(prompt, session_id=f"b5_fake_{abs(hash(prompt)) % 10000}")
    finally:
        runner.close()

    assert state["task_status"] == TaskStatus.FAILED.value
    assert close_calls == []
    assert len(state["task_plan"]) >= 1
    assert state["task_plan"][0]["status"] == "failed"


def test_bug5_single_close_running_already_closed_still_running_and_inspection_error(
    isolated_config, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ensure_discord_spec(isolated_config)

    # 1. App running -> close_application verifies stopped -> COMPLETED
    c1: list[str] = []
    reg1 = build_default_registry(isolated_config)
    _mock_close_handler(reg1, c1, monkeypatch, was_running=True, closed=True, remaining_running=False)
    r1 = AgentRunner(
        isolated_config,
        model_provider=RecordingScriptedProvider(
            isolated_config.model,
            [
                ModelResponse(tool_calls=[NormalizedToolCall(call_id="cl1", name="close_application", arguments={"app_name": "discord"})]),
                ModelResponse(content="Đã đóng Discord."),
            ],
        ),
        tool_registry=reg1,
        enable_browser=False,
    )
    try:
        st1 = r1.run("Đóng Discord.", session_id="b5_running")
    finally:
        r1.close()
    assert st1["task_status"] == TaskStatus.COMPLETED.value
    assert c1 == ["discord"]
    assert st1["task_plan"][0]["status"] == "completed"

    # 2a. Already closed via close_application -> COMPLETED with honest already-closed note
    c2a: list[str] = []
    reg2a = build_default_registry(isolated_config)
    _mock_close_handler(reg2a, c2a, monkeypatch, was_running=False, closed=False, remaining_running=False)
    r2a = AgentRunner(
        isolated_config,
        model_provider=RecordingScriptedProvider(
            isolated_config.model,
            [
                ModelResponse(tool_calls=[NormalizedToolCall(call_id="cl2", name="close_application", arguments={"app_name": "discord"})]),
                ModelResponse(content="Done."),
            ],
        ),
        tool_registry=reg2a,
        enable_browser=False,
    )
    try:
        st2a = r2a.run("Close Discord.", session_id="b5_already_close")
    finally:
        r2a.close()
    assert st2a["task_status"] == TaskStatus.COMPLETED.value
    low2a = st2a["final_response"].lower()
    assert "already closed" in low2a or "not currently running" in low2a or "đã đóng" in low2a

    # 2b. Already closed via check_application_status(is_running=False) -> COMPLETED with honest note
    ck2b: list[str] = []
    reg2b = build_default_registry(isolated_config)
    _mock_check_handler(reg2b, ck2b, monkeypatch, is_running=False)
    r2b = AgentRunner(
        isolated_config,
        model_provider=RecordingScriptedProvider(
            isolated_config.model,
            [
                ModelResponse(tool_calls=[NormalizedToolCall(call_id="ck2", name="check_application_status", arguments={"app_name": "discord"})]),
                ModelResponse(content="Done."),
            ],
        ),
        tool_registry=reg2b,
        enable_browser=False,
    )
    try:
        st2b = r2b.run("Đóng Discord.", session_id="b5_already_check")
    finally:
        r2b.close()
    assert st2b["task_status"] == TaskStatus.COMPLETED.value
    low2b = st2b["final_response"].lower()
    assert "already closed" in low2b or "not currently running" in low2b or "đã đóng" in low2b

    # 3. Still running after close signal -> FAILED
    c3: list[str] = []
    reg3 = build_default_registry(isolated_config)
    _mock_close_handler(reg3, c3, monkeypatch, was_running=True, closed=False, remaining_running=True)
    r3 = AgentRunner(
        isolated_config,
        model_provider=RecordingScriptedProvider(
            isolated_config.model,
            [
                ModelResponse(tool_calls=[NormalizedToolCall(call_id="cl3", name="close_application", arguments={"app_name": "discord"})]),
                ModelResponse(content="Done."),
            ],
        ),
        tool_registry=reg3,
        enable_browser=False,
    )
    try:
        st3 = r3.run("Close Discord.", session_id="b5_still_running")
    finally:
        r3.close()
    assert st3["task_status"] == TaskStatus.FAILED.value
    assert "still running" in st3["final_response"].lower()

    # 4. Process inspection fails (tasklist exit 1) -> FAILED
    monkeypatch.setattr(
        subprocess,
        "Popen",
        lambda argv, *a, **kw: _FakePopen(argv, returncode=1, stdout="", stderr="ERROR: Access denied"),
    )
    reg4 = build_default_registry(isolated_config)
    r4 = AgentRunner(
        isolated_config,
        model_provider=RecordingScriptedProvider(
            isolated_config.model,
            [
                ModelResponse(tool_calls=[NormalizedToolCall(call_id="cl4", name="close_application", arguments={"app_name": "discord"})]),
                ModelResponse(content="Done."),
            ],
        ),
        tool_registry=reg4,
        enable_browser=False,
    )
    try:
        st4 = r4.run("Close Discord.", session_id="b5_inspect_err")
    finally:
        r4.close()
    assert st4["task_status"] == TaskStatus.FAILED.value
    low4 = st4["final_response"].lower()
    assert "process_inspection_error" in low4 or "cannot verify" in low4 or "tasklist" in low4


def test_bug5_honest_refusal_and_missing_tool_never_marked_completed(isolated_config) -> None:
    _ensure_discord_spec(isolated_config)

    # Case A: model honestly refuses
    p_refuse = RecordingScriptedProvider(
        isolated_config.model,
        [ModelResponse(content="I have no tool to close Discord.")],
    )
    r_refuse = AgentRunner(isolated_config, model_provider=p_refuse, enable_browser=False)
    try:
        st_refuse = r_refuse.run("Close Discord.", session_id="b5_refuse")
    finally:
        r_refuse.close()
    assert st_refuse["task_status"] == TaskStatus.FAILED.value
    assert st_refuse["iteration_count"] == 1
    assert st_refuse["final_response"] == "I have no tool to close Discord."
    assert st_refuse["task_plan"][0]["status"] == "failed"

    # Case B: close_application and check_application_status absent from registry
    reg_min = build_default_registry(isolated_config)
    reg_min._tools.pop("close_application", None)
    reg_min._tools.pop("check_application_status", None)
    p_missing = RecordingScriptedProvider(
        isolated_config.model,
        [ModelResponse(content="Done.")],
    )
    r_missing = AgentRunner(isolated_config, model_provider=p_missing, tool_registry=reg_min, enable_browser=False)
    try:
        st_missing = r_missing.run("Close Discord.", session_id="b5_no_tool")
    finally:
        r_missing.close()
    assert st_missing["task_status"] == TaskStatus.FAILED.value
    assert st_missing["task_plan"][0]["status"] == "failed"


@pytest.mark.parametrize("prompt", ["đừng đóng Discord", "làm sao để đóng Discord?"])
def test_bug5_prohibition_and_guidance_never_execute_close(isolated_config, prompt: str) -> None:
    _ensure_discord_spec(isolated_config)
    isolated_config.security.human_approval_enabled = False
    provider = RecordingScriptedProvider(
        isolated_config.model,
        [ModelResponse(content="Đã hiểu, tôi sẽ không đóng Discord.")],
    )
    runner = AgentRunner(isolated_config, model_provider=provider, enable_browser=False)
    try:
        state = runner.run(prompt, session_id=f"b5_guard_{abs(hash(prompt)) % 10000}")
    finally:
        runner.close()

    assert state["task_status"] == TaskStatus.COMPLETED.value
    assert provider.seen_tool_names == [[]]
    assert state["tool_results"] == []


# ---------------------------------------------------------------------------
# Cross-turn pronoun & reference resolution ("both of them", "them", "it", "cả hai", "nó")
# ---------------------------------------------------------------------------


def _ensure_discord_and_steam(cfg: Any) -> None:
    _ensure_discord_spec(cfg)
    if cfg.security.get_application("steam") is None:
        cfg.security.allowed_applications.append(
            cfg.security.allowed_applications[0].model_copy(
                update={
                    "alias": "steam",
                    "executable": "steam_fake.exe",
                    "process_names": ["steam.exe"],
                    "allow_close": True,
                }
            )
        )


def _mock_close_handler_multi(
    reg: Any, close_calls: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def _fake_close(args: Any, ctx: Any) -> Any:
        close_calls.append(args.app_name)
        return (
            app_tools.CloseApplicationOutput(
                app_name=args.app_name,
                process_names=[f"{args.app_name}.exe"],
                closed=True,
                was_running=True,
                terminated_pids=[7001],
                remaining_running=False,
                message=f"Closed '{args.app_name}'.",
            ),
            [],
            False,
        )

    monkeypatch.setattr(reg.get("close_application"), "handler", _fake_close)


def _mock_check_handler_multi(
    reg: Any, check_calls: list[str], monkeypatch: pytest.MonkeyPatch, *, is_running: bool = True
) -> None:
    def _fake_check(args: Any, ctx: Any) -> Any:
        check_calls.append(args.app_name)
        return (
            app_tools.CheckApplicationStatusOutput(
                app_name=args.app_name,
                process_names=[f"{args.app_name}.exe"],
                status="running" if is_running else "not_running",
                is_running=is_running,
                pids=[7001] if is_running else [],
                message=f"'{args.app_name}' running={is_running}.",
            ),
            [],
            False,
        )

    monkeypatch.setattr(reg.get("check_application_status"), "handler", _fake_check)


def test_cross_turn_close_both_of_them_failure_and_success(
    isolated_config, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ensure_discord_and_steam(isolated_config)
    isolated_config.security.human_approval_enabled = False

    # Case A: model claims it lacks a close tool (exact user bug!) -> close_application MUST be exposed & FAILED
    open_a: list[str] = []
    close_a: list[str] = []
    reg_a = build_default_registry(isolated_config)
    _mock_open_handler(reg_a, open_a, monkeypatch)
    _mock_close_handler_multi(reg_a, close_a, monkeypatch)
    p_a = RecordingScriptedProvider(
        isolated_config.model,
        [
            ModelResponse(tool_calls=[NormalizedToolCall(call_id="o1", name="open_application", arguments={"app_name": "discord"})]),
            ModelResponse(content="Discord has been opened."),
            ModelResponse(tool_calls=[NormalizedToolCall(call_id="o2", name="open_application", arguments={"app_name": "steam"})]),
            ModelResponse(content="Steam is now running. Both Discord and Steam are active."),
            ModelResponse(content="I cannot directly terminate applications using the available tools."),
        ],
    )
    r_a = AgentRunner(isolated_config, model_provider=p_a, tool_registry=reg_a, enable_browser=False)
    try:
        r_a.run("open discord", session_id="ct_both_fail")
        r_a.run("open steam", session_id="ct_both_fail")
        st_a = r_a.run("now close both of them", session_id="ct_both_fail")
    finally:
        r_a.close()
    assert "close_application" in p_a.seen_tool_names[-1]
    assert st_a["task_status"] == TaskStatus.FAILED.value
    assert close_a == []
    assert [s["verification"].get("app_name") for s in st_a["task_plan"]] == ["discord", "steam"]

    # Case B: model closes only discord -> must NOT return COMPLETED
    open_b: list[str] = []
    close_b: list[str] = []
    reg_b = build_default_registry(isolated_config)
    _mock_open_handler(reg_b, open_b, monkeypatch)
    _mock_close_handler_multi(reg_b, close_b, monkeypatch)
    p_b = RecordingScriptedProvider(
        isolated_config.model,
        [
            ModelResponse(tool_calls=[NormalizedToolCall(call_id="o1", name="open_application", arguments={"app_name": "discord"})]),
            ModelResponse(content="Discord opened."),
            ModelResponse(tool_calls=[NormalizedToolCall(call_id="o2", name="open_application", arguments={"app_name": "steam"})]),
            ModelResponse(content="Steam opened."),
            ModelResponse(tool_calls=[NormalizedToolCall(call_id="c1", name="close_application", arguments={"app_name": "discord"})]),
            ModelResponse(content="Done."),
            ModelResponse(content="Done."),
            ModelResponse(content="Done."),
        ],
    )
    r_b = AgentRunner(isolated_config, model_provider=p_b, tool_registry=reg_b, enable_browser=False)
    try:
        r_b.run("open discord", session_id="ct_both_partial")
        r_b.run("open steam", session_id="ct_both_partial")
        st_b = r_b.run("now close both of them", session_id="ct_both_partial")
    finally:
        r_b.close()
    assert st_b["task_status"] != TaskStatus.COMPLETED.value
    assert close_b == ["discord"]

    # Case C: model closes both discord and steam -> COMPLETED
    open_c: list[str] = []
    close_c: list[str] = []
    reg_c = build_default_registry(isolated_config)
    _mock_open_handler(reg_c, open_c, monkeypatch)
    _mock_close_handler_multi(reg_c, close_c, monkeypatch)
    p_c = RecordingScriptedProvider(
        isolated_config.model,
        [
            ModelResponse(tool_calls=[NormalizedToolCall(call_id="o1", name="open_application", arguments={"app_name": "discord"})]),
            ModelResponse(content="Discord opened."),
            ModelResponse(tool_calls=[NormalizedToolCall(call_id="o2", name="open_application", arguments={"app_name": "steam"})]),
            ModelResponse(content="Steam opened."),
            ModelResponse(tool_calls=[NormalizedToolCall(call_id="c1", name="close_application", arguments={"app_name": "discord"})]),
            ModelResponse(tool_calls=[NormalizedToolCall(call_id="c2", name="close_application", arguments={"app_name": "steam"})]),
            ModelResponse(content="Closed both Discord and Steam."),
        ],
    )
    r_c = AgentRunner(isolated_config, model_provider=p_c, tool_registry=reg_c, enable_browser=False)
    try:
        r_c.run("open discord", session_id="ct_both_ok")
        r_c.run("open steam", session_id="ct_both_ok")
        st_c = r_c.run("now close both of them", session_id="ct_both_ok")
    finally:
        r_c.close()
    assert st_c["task_status"] == TaskStatus.COMPLETED.value
    assert close_c == ["discord", "steam"]
    assert all(s["status"] == "completed" for s in st_c["task_plan"])


def test_cross_turn_vietnamese_dual_singular_and_reopen(
    isolated_config, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ensure_discord_and_steam(isolated_config)
    isolated_config.security.human_approval_enabled = False

    # 1. "đóng cả hai đi" -> closes both discord & steam
    open_1: list[str] = []
    close_1: list[str] = []
    reg_1 = build_default_registry(isolated_config)
    _mock_open_handler(reg_1, open_1, monkeypatch)
    _mock_close_handler_multi(reg_1, close_1, monkeypatch)
    p_1 = RecordingScriptedProvider(
        isolated_config.model,
        [
            ModelResponse(tool_calls=[NormalizedToolCall(call_id="o1", name="open_application", arguments={"app_name": "discord"})]),
            ModelResponse(content="Đã mở Discord."),
            ModelResponse(tool_calls=[NormalizedToolCall(call_id="o2", name="open_application", arguments={"app_name": "steam"})]),
            ModelResponse(content="Đã mở Steam."),
            ModelResponse(tool_calls=[NormalizedToolCall(call_id="c1", name="close_application", arguments={"app_name": "discord"})]),
            ModelResponse(tool_calls=[NormalizedToolCall(call_id="c2", name="close_application", arguments={"app_name": "steam"})]),
            ModelResponse(content="Đã đóng cả hai."),
            # reopen both!
            ModelResponse(tool_calls=[NormalizedToolCall(call_id="o3", name="open_application", arguments={"app_name": "discord"})]),
            ModelResponse(tool_calls=[NormalizedToolCall(call_id="o4", name="open_application", arguments={"app_name": "steam"})]),
            ModelResponse(content="Đã mở lại cả hai."),
        ],
    )
    r_1 = AgentRunner(isolated_config, model_provider=p_1, tool_registry=reg_1, enable_browser=False)
    try:
        r_1.run("mở discord", session_id="ct_vi_dual")
        r_1.run("mở steam", session_id="ct_vi_dual")
        st_close = r_1.run("đóng cả hai đi", session_id="ct_vi_dual")
        st_reopen = r_1.run("mở lại cả hai đi", session_id="ct_vi_dual")
    finally:
        r_1.close()
    assert st_close["task_status"] == TaskStatus.COMPLETED.value
    assert close_1 == ["discord", "steam"]
    assert st_reopen["task_status"] == TaskStatus.COMPLETED.value
    assert open_1 == ["discord", "steam", "discord", "steam"]

    # 2. Singular "đóng nó đi" / "close it" targets most-recent app (steam)
    for prompt, sid in (("đóng nó đi", "ct_sing_vi"), ("close it", "ct_sing_en")):
        open_s: list[str] = []
        close_s: list[str] = []
        reg_s = build_default_registry(isolated_config)
        _mock_open_handler(reg_s, open_s, monkeypatch)
        _mock_close_handler_multi(reg_s, close_s, monkeypatch)
        p_s = RecordingScriptedProvider(
            isolated_config.model,
            [
                ModelResponse(tool_calls=[NormalizedToolCall(call_id="o1", name="open_application", arguments={"app_name": "discord"})]),
                ModelResponse(content="Opened Discord."),
                ModelResponse(tool_calls=[NormalizedToolCall(call_id="o2", name="open_application", arguments={"app_name": "steam"})]),
                ModelResponse(content="Opened Steam."),
                ModelResponse(tool_calls=[NormalizedToolCall(call_id="c1", name="close_application", arguments={"app_name": "steam"})]),
                ModelResponse(content="Closed Steam."),
            ],
        )
        r_s = AgentRunner(isolated_config, model_provider=p_s, tool_registry=reg_s, enable_browser=False)
        try:
            r_s.run("open discord", session_id=sid)
            r_s.run("open steam", session_id=sid)
            st_s = r_s.run(prompt, session_id=sid)
        finally:
            r_s.close()
        assert st_s["task_status"] == TaskStatus.COMPLETED.value
        assert close_s == ["steam"]
        assert [s["verification"].get("app_name") for s in st_s["task_plan"]] == ["steam"]


def test_cross_turn_file_pronoun_references(isolated_config) -> None:
    ws = isolated_config.workspace_dir
    (ws / "a.txt").write_text("FILE_A", encoding="utf-8")
    (ws / "b.txt").write_text("FILE_B", encoding="utf-8")

    # 1. Dual file follow-up: "Read both of them again"
    p_dual = RecordingScriptedProvider(
        isolated_config.model,
        [
            ModelResponse(tool_calls=[NormalizedToolCall(call_id="r1", name="read_file", arguments={"path": "a.txt"})]),
            ModelResponse(tool_calls=[NormalizedToolCall(call_id="r2", name="read_file", arguments={"path": "b.txt"})]),
            ModelResponse(content="Read a.txt and b.txt."),
            ModelResponse(tool_calls=[NormalizedToolCall(call_id="r3", name="read_file", arguments={"path": "a.txt"})]),
            ModelResponse(content="Done."),
            ModelResponse(content="Done."),
            ModelResponse(content="Done."),
        ],
    )
    r_dual = AgentRunner(isolated_config, model_provider=p_dual, enable_browser=False)
    try:
        r_dual.run("Read a.txt and b.txt", session_id="ct_file_dual")
        st_dual_miss = r_dual.run("Read both of them again", session_id="ct_file_dual")
    finally:
        r_dual.close()
    assert "read_file" in p_dual.seen_tool_names[-1]
    assert st_dual_miss["task_status"] != TaskStatus.COMPLETED.value
    assert [s["verification"].get("path") for s in st_dual_miss["task_plan"]] == ["a.txt", "b.txt"]

    # 2. Singular file follow-up: Create note.txt -> "Now read it"
    p_sing = RecordingScriptedProvider(
        isolated_config.model,
        [
            ModelResponse(tool_calls=[NormalizedToolCall(call_id="w1", name="create_file", arguments={"path": "note.txt", "content": "HELLO"})]),
            ModelResponse(content="Created note.txt."),
            ModelResponse(tool_calls=[NormalizedToolCall(call_id="r1", name="read_file", arguments={"path": "note.txt"})]),
            ModelResponse(content="Contents: HELLO"),
        ],
    )
    r_sing = AgentRunner(isolated_config, model_provider=p_sing, enable_browser=False)
    try:
        r_sing.run("Create note.txt", session_id="ct_file_sing")
        st_sing = r_sing.run("Now read it", session_id="ct_file_sing")
    finally:
        r_sing.close()
    assert st_sing["task_status"] == TaskStatus.COMPLETED.value
    assert [s["verification"].get("path") for s in st_sing["task_plan"]] == ["note.txt"]


def test_cross_turn_status_query_and_non_executing_guards(
    isolated_config, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ensure_discord_and_steam(isolated_config)
    isolated_config.security.human_approval_enabled = False

    # Status queries: expose ONLY check_application_status
    for q_prompt, sid in (
        ("Are both of them running?", "ct_q_en"),
        ("Cả hai có đang chạy không?", "ct_q_vi"),
    ):
        open_q: list[str] = []
        check_q: list[str] = []
        reg_q = build_default_registry(isolated_config)
        _mock_open_handler(reg_q, open_q, monkeypatch)
        _mock_check_handler_multi(reg_q, check_q, monkeypatch, is_running=True)
        p_q = RecordingScriptedProvider(
            isolated_config.model,
            [
                ModelResponse(tool_calls=[NormalizedToolCall(call_id="o1", name="open_application", arguments={"app_name": "discord"})]),
                ModelResponse(content="Opened Discord."),
                ModelResponse(tool_calls=[NormalizedToolCall(call_id="o2", name="open_application", arguments={"app_name": "steam"})]),
                ModelResponse(content="Opened Steam."),
                ModelResponse(tool_calls=[NormalizedToolCall(call_id="ck1", name="check_application_status", arguments={"app_name": "discord"})]),
                ModelResponse(tool_calls=[NormalizedToolCall(call_id="ck2", name="check_application_status", arguments={"app_name": "steam"})]),
                ModelResponse(content="Both are running."),
            ],
        )
        r_q = AgentRunner(isolated_config, model_provider=p_q, tool_registry=reg_q, enable_browser=False)
        try:
            r_q.run("open discord", session_id=sid)
            r_q.run("open steam", session_id=sid)
            st_q = r_q.run(q_prompt, session_id=sid)
        finally:
            r_q.close()
        assert st_q["task_status"] == TaskStatus.COMPLETED.value
        assert check_q == ["discord", "steam"]
        assert "check_application_status" in p_q.seen_tool_names[-1]
        assert "open_application" not in p_q.seen_tool_names[-1]
        assert "close_application" not in p_q.seen_tool_names[-1]

    # Non-executing guards: prohibition & guidance expose NO tools
    for g_prompt in (
        "don't close them",
        "đừng đóng cả hai",
        "how do I close both of them?",
        "làm sao để đóng cả hai?",
    ):
        open_g: list[str] = []
        reg_g = build_default_registry(isolated_config)
        _mock_open_handler(reg_g, open_g, monkeypatch)
        p_g = RecordingScriptedProvider(
            isolated_config.model,
            [
                ModelResponse(tool_calls=[NormalizedToolCall(call_id="o1", name="open_application", arguments={"app_name": "discord"})]),
                ModelResponse(content="Opened Discord."),
                ModelResponse(tool_calls=[NormalizedToolCall(call_id="o2", name="open_application", arguments={"app_name": "steam"})]),
                ModelResponse(content="Opened Steam."),
                ModelResponse(content="Okay, not closing anything."),
            ],
        )
        r_g = AgentRunner(isolated_config, model_provider=p_g, tool_registry=reg_g, enable_browser=False)
        try:
            sid = f"ct_g_{abs(hash(g_prompt)) % 10000}"
            r_g.run("open discord", session_id=sid)
            r_g.run("open steam", session_id=sid)
            st_g = r_g.run(g_prompt, session_id=sid)
        finally:
            r_g.close()
        assert st_g["task_status"] == TaskStatus.COMPLETED.value
        assert p_g.seen_tool_names[-1] == []
        assert st_g["tool_results"] == []

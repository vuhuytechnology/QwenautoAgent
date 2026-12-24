"""Unit and graph-level integration tests for generic conditional desktop application planning."""

from __future__ import annotations

from typing import Any

import pytest

from local_agent.agent.conditionals import parse_conditional_desktop_plan
from local_agent.agent.graph import AgentRunner, build_default_registry
from local_agent.context.manager import ContextManager, strip_negated_phrases
from local_agent.models.provider import BaseModelProvider
from local_agent.schemas.models import ModelResponse, TaskStatus, ToolCategory
from local_agent.tools import applications as app_tools


class _NoCallProvider(BaseModelProvider):
    def generate(
        self,
        messages: list[dict[str, Any]],
        *,
        system_prompt: str = "",
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
    ) -> ModelResponse:
        return ModelResponse(content="Đã xử lý xong theo điều kiện thực tế.", model_name="fake")

    def health_check(self) -> dict[str, Any]:
        return {"provider": "fake", "server_reachable": True, "model_available": True, "supports_tools": True}


def _install_fake_desktop(
    registry: Any,
    monkeypatch: pytest.MonkeyPatch,
    initial_states: dict[str, bool],
) -> tuple[list[tuple[str, str, dict[str, Any]]], dict[str, bool]]:
    running = dict(initial_states)
    calls: list[tuple[str, str, dict[str, Any]]] = []

    def h_check(args: Any, ctx: Any) -> Any:
        is_on = bool(running.get(args.app_name, False))
        calls.append(("check", args.app_name, {}))
        return (
            app_tools.CheckApplicationStatusOutput(
                app_name=args.app_name,
                process_names=[f"{args.app_name}.exe"],
                is_running=is_on,
                pids=[100] if is_on else [],
                message=f"{args.app_name} is {'running' if is_on else 'not running'}.",
            ),
            [],
            False,
        )

    def h_open(args: Any, ctx: Any) -> Any:
        extra = {"only_if_not_running": True} if args.only_if_not_running else {}
        calls.append(("open", args.app_name, extra))
        if args.only_if_not_running and running.get(args.app_name, False):
            return (
                app_tools.OpenApplicationOutput(
                    app_name=args.app_name,
                    executable="mock",
                    pid=100,
                    launched=False,
                    already_running=True,
                    verified_running=True,
                ),
                [],
                False,
            )
        running[args.app_name] = True
        return (
            app_tools.OpenApplicationOutput(
                app_name=args.app_name,
                executable="mock",
                pid=200,
                launched=True,
                verified_running=True,
            ),
            [],
            False,
        )

    def h_close(args: Any, ctx: Any) -> Any:
        calls.append(("close", args.app_name, {}))
        was = bool(running.get(args.app_name, False))
        running[args.app_name] = False
        return (
            app_tools.CloseApplicationOutput(
                app_name=args.app_name,
                process_names=[f"{args.app_name}.exe"],
                closed=was,
                was_running=was,
                terminated_pids=[100] if was else [],
                remaining_running=False,
                message="Closed." if was else "Not running.",
            ),
            [],
            False,
        )

    monkeypatch.setattr(registry.get("check_application_status"), "handler", h_check)
    monkeypatch.setattr(registry.get("open_application"), "handler", h_open)
    monkeypatch.setattr(registry.get("close_application"), "handler", h_close)
    return calls, running


def _run_case(
    isolated_config: Any,
    monkeypatch: pytest.MonkeyPatch,
    prompt: str,
    initial_states: dict[str, bool],
) -> tuple[dict[str, Any], list[tuple[str, str, dict[str, Any]]], dict[str, bool]]:
    reg = build_default_registry(isolated_config)
    calls, running = _install_fake_desktop(reg, monkeypatch, initial_states)
    runner = AgentRunner(
        isolated_config,
        tool_registry=reg,
        model_provider=_NoCallProvider(isolated_config.model),
        enable_browser=False,
    )
    try:
        st = runner.run(prompt)
    finally:
        runner.close()
    return st, calls, running


def test_strip_negated_phrases_preserves_conditionals_and_trailing_clauses(isolated_config) -> None:
    assert "mở discord" in strip_negated_phrases("nếu Discord không mở thì mở Discord").lower()
    assert "mở notepad" in strip_negated_phrases("đừng đóng Steam nhưng mở Notepad").lower()
    assert "đóng steam" not in strip_negated_phrases("đừng đóng Steam nhưng mở Notepad").lower()

    cm = ContextManager(isolated_config.model, isolated_config.agent)
    reg = build_default_registry(isolated_config)
    all_tools = reg.list_tools()

    # Cross-domain conditional keeps BOTH DESKTOP and FILESYSTEM
    cross_prompt = "nếu Discord đang mở thì tạo file status.txt"
    cats = cm.classify_categories(cross_prompt, all_tools=all_tools)
    assert ToolCategory.DESKTOP in cats
    assert ToolCategory.FILESYSTEM in cats
    # And desktop-only parser MUST decline cross-domain prompts
    aliases = {a.alias for a in isolated_config.security.allowed_applications}
    assert parse_conditional_desktop_plan(cross_prompt, aliases) is None

    # Pure prohibition still maps to GENERAL only
    assert cm.classify_categories("đừng đóng Steam", all_tools=all_tools) == [ToolCategory.GENERAL]
    assert parse_conditional_desktop_plan("đừng đóng Steam", aliases) is None


def test_if_not_running_open_both_branches(isolated_config, monkeypatch: pytest.MonkeyPatch) -> None:
    st_off, calls_off, running_off = _run_case(
        isolated_config, monkeypatch, "nếu Discord chưa mở thì mở Discord", {"discord": False}
    )
    assert st_off["task_status"] == TaskStatus.COMPLETED.value
    assert calls_off == [("check", "discord", {}), ("open", "discord", {"only_if_not_running": True})]
    assert running_off["discord"] is True

    st_on, calls_on, running_on = _run_case(
        isolated_config, monkeypatch, "nếu Discord chưa mở thì mở Discord", {"discord": True}
    )
    assert st_on["task_status"] == TaskStatus.COMPLETED.value
    assert calls_on == [("check", "discord", {})]
    assert st_on["task_plan"][1]["status"] == "skipped"
    assert running_on["discord"] is True


def test_if_running_close_both_branches(isolated_config, monkeypatch: pytest.MonkeyPatch) -> None:
    st_on, calls_on, running_on = _run_case(
        isolated_config, monkeypatch, "if steam is running then close steam", {"steam": True}
    )
    assert st_on["task_status"] == TaskStatus.COMPLETED.value
    assert calls_on == [("check", "steam", {}), ("close", "steam", {})]
    assert running_on["steam"] is False

    st_off, calls_off, _ = _run_case(
        isolated_config, monkeypatch, "if steam is running then close steam", {"steam": False}
    )
    assert st_off["task_status"] == TaskStatus.COMPLETED.value
    assert calls_off == [("check", "steam", {})]
    assert st_off["task_plan"][1]["status"] == "skipped"


def test_if_then_else_and_multi_action_reopen(isolated_config, monkeypatch: pytest.MonkeyPatch) -> None:
    prompt = "nếu Notepad đang mở thì đóng Notepad rồi mở lại Notepad, nếu không thì mở Notepad"

    # Branch 1: already open -> close AND reopen (reopen must NOT be skipped due to close mutating state!)
    st_on, calls_on, running_on = _run_case(isolated_config, monkeypatch, prompt, {"notepad": True})
    assert st_on["task_status"] == TaskStatus.COMPLETED.value
    assert calls_on == [
        ("check", "notepad", {}),
        ("close", "notepad", {}),
        ("open", "notepad", {}),
    ]
    assert st_on["task_plan"][3]["status"] == "skipped"
    assert running_on["notepad"] is True

    # Branch 2: not open -> skip THEN branch, execute ELSE open
    st_off, calls_off, running_off = _run_case(isolated_config, monkeypatch, prompt, {"notepad": False})
    assert st_off["task_status"] == TaskStatus.COMPLETED.value
    assert calls_off == [("check", "notepad", {}), ("open", "notepad", {})]
    assert st_off["task_plan"][1]["status"] == "skipped"
    assert st_off["task_plan"][2]["status"] == "skipped"
    assert st_off["task_plan"][3]["status"] == "completed"
    assert running_off["notepad"] is True


def test_compound_and_or_unless_pronoun_and_negation(
    isolated_config, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Ensure settings & steam exist in isolated_config
    aliases = {a.alias for a in isolated_config.security.allowed_applications}
    for name in ("settings", "steam"):
        if name not in aliases:
            isolated_config.security.allowed_applications.append(
                isolated_config.security.allowed_applications[0].model_copy(
                    update={"alias": name, "executable": f"{name}.exe", "process_names": [f"{name}.exe"]}
                )
            )

    # AND condition: met when both running, skipped when only one running
    p_and = "nếu Discord đang mở và Steam đang chạy thì đóng Settings"
    _, calls_and_ok, _ = _run_case(isolated_config, monkeypatch, p_and, {"discord": True, "steam": True, "settings": True})
    assert calls_and_ok == [("check", "discord", {}), ("check", "steam", {}), ("close", "settings", {})]
    _, calls_and_no, _ = _run_case(isolated_config, monkeypatch, p_and, {"discord": True, "steam": False, "settings": True})
    assert calls_and_no == [("check", "discord", {}), ("check", "steam", {})]

    # OR condition: met when either running
    p_or = "nếu Discord đang mở hoặc Steam đang chạy thì mở Notepad"
    _, calls_or_ok, _ = _run_case(isolated_config, monkeypatch, p_or, {"discord": False, "steam": True, "notepad": False})
    assert calls_or_ok == [("check", "discord", {}), ("check", "steam", {}), ("open", "notepad", {})]
    _, calls_or_no, _ = _run_case(isolated_config, monkeypatch, p_or, {"discord": False, "steam": False, "notepad": False})
    assert calls_or_no == [("check", "discord", {}), ("check", "steam", {})]

    # UNLESS / trừ khi
    p_unless = "trừ khi Discord đang mở, mở Discord"
    _, calls_u_open, _ = _run_case(isolated_config, monkeypatch, p_unless, {"discord": False})
    assert calls_u_open == [("check", "discord", {}), ("open", "discord", {"only_if_not_running": True})]
    _, calls_u_skip, _ = _run_case(isolated_config, monkeypatch, p_unless, {"discord": True})
    assert calls_u_skip == [("check", "discord", {})]

    # Pronoun back-reference ('nó')
    _, calls_pro, _ = _run_case(isolated_config, monkeypatch, "nếu Discord chưa mở thì mở nó", {"discord": False})
    assert calls_pro == [("check", "discord", {}), ("open", "discord", {"only_if_not_running": True})]

    # Mixed conditional + negation (forbidden action NEVER executed)
    _, calls_mix, _ = _run_case(
        isolated_config, monkeypatch, "nếu Discord chưa mở thì mở Discord, đừng đóng Steam", {"discord": False, "steam": True}
    )
    assert calls_mix == [("check", "discord", {}), ("open", "discord", {"only_if_not_running": True})]
    assert ("close", "steam", {}) not in calls_mix

    # Mixed prohibition + unconditional action
    _, calls_pm, _ = _run_case(
        isolated_config, monkeypatch, "đừng đóng Steam rồi đóng Notepad", {"steam": True, "notepad": True}
    )
    assert calls_pm == [("close", "notepad", {})]

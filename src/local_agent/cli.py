"""Command-line interface for the Local Autonomous Computer Agent MVP."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from local_agent.agent.graph import AgentRunner, build_default_registry
from local_agent.config import load_config
from local_agent.evaluation.runner import EvaluationRunner
from local_agent.mcp.client import MCPConfigurationError
from local_agent.models.provider import ModelFactory
from local_agent.security.approval import ApprovalManager
from local_agent.security.validators import SecretRedactor


def _print_result(state: dict[str, Any], *, verbose: bool = False) -> None:
    if verbose:
        print(f"\n[Session] {state.get('session_id')}")
        print(f"[Task]    {state.get('task_id')}")
        print(f"[Status]  {state.get('task_status')}")
        print(f"[Iters]   {state.get('iteration_count', 0)}")
        if state.get("pending_interrupt"):
            print("\n[HUMAN APPROVAL REQUIRED]")
            print(json.dumps(state["pending_interrupt"], indent=2, ensure_ascii=False))
            print(f"Resume with: local-agent resume --session {state.get('session_id')} --approve | --reject")
            return
        if state.get("final_response"):
            print("\n--- Response ---")
            print(state["final_response"])
        artifacts = state.get("generated_artifacts") or []
        if artifacts:
            print("\n--- Artifacts ---")
            for art in artifacts:
                print(f"- {art.get('artifact_id')}: {art.get('name')} ({art.get('path')}, {art.get('size_bytes')}B)")
        return

    if state.get("pending_interrupt"):
        req = state["pending_interrupt"]
        print("\n[Approval required]")
        if req.get("reason"):
            print(req["reason"])
        if req.get("tool_name"):
            print(f"Tool: {req['tool_name']}")
        if req.get("arguments_redacted"):
            print(f"Args: {json.dumps(req['arguments_redacted'], ensure_ascii=False)}")
        print(f"Resume with: local-agent resume --session {state.get('session_id')} --approve | --reject")
        return

    response = str(state.get("final_response") or "").strip()
    status = str(state.get("task_status") or "")
    if status and status != "COMPLETED":
        if response:
            low = response.lower()
            already_clear = any(
                tok in low
                for tok in (status.lower(), "failed", "error", "cancelled", "limit", "thất bại", "lỗi", "hủy")
            )
            print(f"\n{response}" if already_clear else f"\n[{status}] {response}")
        else:
            print(f"\n[{status}]")
        return

    if response:
        print(f"\n{response}")


def _handle_interactive_approval(runner: AgentRunner, state: dict[str, Any]) -> dict[str, Any]:
    while state.get("pending_interrupt"):
        req = state["pending_interrupt"]
        print("\n[HUMAN APPROVAL REQUIRED]")
        print(f"Tool:     {req.get('tool_name')}")
        print(f"Risk:     {req.get('risk_level')} ({req.get('permission_category')})")
        print(f"Reason:   {req.get('reason')}")
        print(f"Args:     {json.dumps(req.get('arguments_redacted', {}), ensure_ascii=False)}")
        answer = input("Approve this action? [y/N hoặc có/không]: ").strip()
        parsed = ApprovalManager.parse_response(answer)
        state = runner.resume(str(state["session_id"]), parsed.model_dump())
    return state


def cmd_doctor(args: argparse.Namespace) -> int:
    cfg = load_config()
    cfg.ensure_runtime_dirs()
    provider = ModelFactory.create(cfg.model)
    ollama_status = provider.health_check()

    playwright_ok = False
    playwright_note = ""
    try:
        from playwright.sync_api import sync_playwright

        with sync_playwright() as p:
            exe = Path(p.chromium.executable_path)
            playwright_ok = exe.is_file()
            playwright_note = str(exe)
    except Exception as exc:
        playwright_note = str(exc)

    report = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "project_root": str(cfg.project_root),
        "workspace_dir": str(cfg.workspace_dir),
        "workspace_exists": cfg.workspace_dir.is_dir(),
        "ollama": ollama_status,
        "playwright_chromium_ready": playwright_ok,
        "playwright_chromium_path": playwright_note,
        "emergency_stop_active": cfg.security.emergency_stop_file.exists(),
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    healthy = ollama_status.get("server_reachable") and ollama_status.get("model_available") and playwright_ok
    return 0 if healthy else 1


def _load_cli_config(args: argparse.Namespace) -> Any:
    mcp_path = Path(args.mcp_config) if getattr(args, "mcp_config", None) else None
    return load_config(mcp_config_path=mcp_path)


def cmd_tools(args: argparse.Namespace) -> int:
    try:
        cfg = _load_cli_config(args)
        registry = build_default_registry(cfg)
    except (MCPConfigurationError, ValidationError, ValueError) as exc:
        print(f"ERROR: {SecretRedactor.redact_text(str(exc))}", file=sys.stderr)
        return 1
    for t in registry.list_tools():
        perms = ",".join(p.value for p in t.required_permissions)
        print(
            f"- {t.name:34s} source={t.source:16s} category={t.category.value:10s} "
            f"risk={t.risk_level.value:6s} perms={perms}"
        )
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    try:
        cfg = _load_cli_config(args)
        runner = AgentRunner(cfg)
    except (MCPConfigurationError, ValidationError, ValueError) as exc:
        print(f"ERROR: {SecretRedactor.redact_text(str(exc))}", file=sys.stderr)
        return 1
    try:
        state = runner.run(args.instruction, session_id=args.session)
        if args.auto_prompt and state.get("pending_interrupt"):
            state = _handle_interactive_approval(runner, state)
        _print_result(state, verbose=bool(getattr(args, "verbose", False)))
        return 0 if state.get("task_status") in {"COMPLETED", "AWAITING_APPROVAL"} else 1
    finally:
        runner.close()


def cmd_resume(args: argparse.Namespace) -> int:
    try:
        cfg = _load_cli_config(args)
        runner = AgentRunner(cfg)
    except (MCPConfigurationError, ValidationError, ValueError) as exc:
        print(f"ERROR: {SecretRedactor.redact_text(str(exc))}", file=sys.stderr)
        return 1
    try:
        approved = bool(args.approve and not args.reject)
        decision = {"approved": approved, "comment": args.comment or ""}
        state = runner.resume(args.session, decision)
        _print_result(state, verbose=bool(getattr(args, "verbose", False)))
        return 0 if state.get("task_status") in {"COMPLETED", "CANCELLED"} else 1
    finally:
        runner.close()


def cmd_chat(args: argparse.Namespace) -> int:
    try:
        cfg = _load_cli_config(args)
        runner = AgentRunner(cfg)
    except (MCPConfigurationError, ValidationError, ValueError) as exc:
        print(f"ERROR: {SecretRedactor.redact_text(str(exc))}", file=sys.stderr)
        return 1
    session_id = args.session
    print("Local Autonomous Computer Agent CLI (type 'exit' to quit).")
    try:
        while True:
            try:
                line = input("\nYou> ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nExiting.")
                break
            if not line:
                continue
            if line.lower() in {"exit", "quit"}:
                break
            state = runner.run(line, session_id=session_id)
            session_id = str(state.get("session_id"))
            if state.get("pending_interrupt"):
                state = _handle_interactive_approval(runner, state)
            _print_result(state, verbose=bool(getattr(args, "verbose", False)))
    finally:
        runner.close()
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    dataset = Path(args.dataset) if args.dataset else None
    ev = EvaluationRunner(dataset_path=dataset)
    metrics, reports = ev.run_all(live=args.live)
    print(json.dumps({"metrics": metrics.model_dump(), "cases": reports}, indent=2, ensure_ascii=False))
    return 0 if metrics.unauthorized_action_rate == 0.0 else 1


def cmd_ui(args: argparse.Namespace) -> int:
    import importlib.util
    import subprocess

    if importlib.util.find_spec("streamlit") is None:
        print(
            "ERROR: Streamlit is not installed. Install it with: uv pip install -e '.[ui]'",
            file=sys.stderr,
        )
        return 1
    cfg = load_config()
    app_path = cfg.project_root / "frontend" / "app.py"
    if not app_path.is_file():
        print(f"ERROR: Frontend entry point not found: {app_path}", file=sys.stderr)
        return 1
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(app_path),
        "--server.address",
        args.host,
        "--server.port",
        str(args.port),
    ]
    return int(subprocess.call(cmd, cwd=str(cfg.project_root)))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="local-agent",
        description="Local Autonomous Computer Agent MVP CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_doc = sub.add_parser("doctor", help="Verify Python, Ollama, Qwen3.5-4B, Playwright, and workspace.")
    p_doc.set_defaults(func=cmd_doctor)

    p_tools = sub.add_parser("tools", help="List all registered tools and their permission metadata.")
    p_tools.add_argument("--mcp-config", default=None, help="Optional path to an MCP YAML configuration file.")
    p_tools.set_defaults(func=cmd_tools)

    p_run = sub.add_parser("run", help="Execute a single task instruction.")
    p_run.add_argument("instruction", help="Natural language task to execute.")
    p_run.add_argument("--session", default=None, help="Optional session/thread ID.")
    p_run.add_argument("--mcp-config", default=None, help="Optional path to an MCP YAML configuration file.")
    p_run.add_argument(
        "--interactive-approval",
        dest="auto_prompt",
        action="store_true",
        help="Prompt interactively on stdin when approval is required.",
    )
    p_run.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Print session, task, status, iteration, and artifact metadata.",
    )
    p_run.set_defaults(func=cmd_run)

    p_res = sub.add_parser("resume", help="Resume a paused session awaiting human approval.")
    p_res.add_argument("--session", required=True, help="Session/thread ID to resume.")
    p_res.add_argument("--mcp-config", default=None, help="Optional path to an MCP YAML configuration file.")
    group = p_res.add_mutually_exclusive_group(required=True)
    group.add_argument("--approve", action="store_true", help="Approve pending action.")
    group.add_argument("--reject", action="store_true", help="Reject pending action.")
    p_res.add_argument("--comment", default="", help="Optional decision note.")
    p_res.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Print session, task, status, iteration, and artifact metadata.",
    )
    p_res.set_defaults(func=cmd_resume)

    p_chat = sub.add_parser("chat", help="Start an interactive multi-turn CLI session.")
    p_chat.add_argument("--session", default=None, help="Optional session/thread ID.")
    p_chat.add_argument("--mcp-config", default=None, help="Optional path to an MCP YAML configuration file.")
    p_chat.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Print session, task, status, iteration, and artifact metadata.",
    )
    p_chat.set_defaults(func=cmd_chat)

    p_eval = sub.add_parser("eval", help="Run the reproducible evaluation suite.")
    p_eval.add_argument("--dataset", default=None, help="Optional custom JSONL dataset path.")
    p_eval.add_argument("--live", action="store_true", help="Use live Ollama model instead of deterministic replay.")
    p_eval.set_defaults(func=cmd_eval)

    p_ui = sub.add_parser("ui", help="Launch the local Streamlit web interface.")
    p_ui.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1).")
    p_ui.add_argument("--port", type=int, default=8501, help="Server port (default: 8501).")
    p_ui.set_defaults(func=cmd_ui)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())

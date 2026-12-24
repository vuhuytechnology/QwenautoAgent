"""Minimal restricted terminal execution using strict allowlisted enum actions (no shell=True)."""

from __future__ import annotations

import importlib.metadata
import sys
from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from local_agent.schemas.models import (
    ArtifactRef,
    PermissionCategory,
    RiskLevel,
    ToolCategory,
)
from local_agent.tools.base import BaseTool, ToolContext, run_subprocess_with_deadline


class RestrictedCommandFailedError(RuntimeError):
    """Raised when an allowlisted command completes with a non-zero exit code."""

    def __init__(self, message: str, *, error_category: str, data: dict[str, Any]) -> None:
        super().__init__(message)
        self.error_category = error_category
        self.data = data


class RestrictedCommandAction(StrEnum):
    """Explicit allowlist of permitted structured diagnostic commands."""

    PYTHON_VERSION = "python_version"
    GIT_STATUS = "git_status"
    RUN_TESTS = "run_tests"
    LIST_DEPENDENCIES = "list_dependencies"
    WORKSPACE_TREE = "workspace_tree"


class RestrictedCommandInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: RestrictedCommandAction = Field(
        description="Allowlisted diagnostic action: python_version, git_status, run_tests, list_dependencies, or workspace_tree."
    )


class RestrictedCommandOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: str
    command_argv: list[str]
    exit_code: int
    stdout: str
    stderr: str
    cwd: str
    outcome: str = "ok"


def _build_command(action: RestrictedCommandAction, ctx: ToolContext) -> tuple[list[str], Path]:
    workspace = ctx.workspace_root.resolve()
    project_root = ctx.config.project_root.resolve()
    if action == RestrictedCommandAction.PYTHON_VERSION:
        return [sys.executable, "--version"], workspace
    if action == RestrictedCommandAction.GIT_STATUS:
        return ["git", "status", "--short"], project_root
    if action == RestrictedCommandAction.RUN_TESTS:
        return [sys.executable, "-m", "pytest", "tests/unit", "-q"], project_root
    if action == RestrictedCommandAction.LIST_DEPENDENCIES:
        return [sys.executable, "-m", "pip", "list", "--format=freeze"], project_root
    raise ValueError(f"Unsupported restricted action: {action}")


def _workspace_tree(workspace: Path, max_entries: int = 100) -> str:
    entries: list[str] = []
    for path in sorted(workspace.rglob("*")):
        rel = path.relative_to(workspace).as_posix()
        suffix = "/" if path.is_dir() else ""
        entries.append(f"{rel}{suffix}")
        if len(entries) >= max_entries:
            entries.append(f"... (truncated at {max_entries} entries)")
            break
    return "\n".join(entries) if entries else "(workspace is empty)"


def _list_installed_dependencies() -> str:
    items: list[str] = []
    for dist in importlib.metadata.distributions():
        name = dist.metadata.get("Name") or ""
        version = dist.version or ""
        if name:
            items.append(f"{name}=={version}")
    return "\n".join(sorted(items, key=str.lower))


def _run_restricted_command(
    args: RestrictedCommandInput, ctx: ToolContext
) -> tuple[RestrictedCommandOutput, list[ArtifactRef], bool]:
    max_chars = ctx.config.agent.max_output_chars
    if args.action == RestrictedCommandAction.WORKSPACE_TREE:
        stdout = _workspace_tree(ctx.workspace_root.resolve())
        return (
            RestrictedCommandOutput(
                action=args.action.value,
                command_argv=["internal:workspace_tree"],
                exit_code=0,
                stdout=stdout[:max_chars],
                stderr="",
                cwd=str(ctx.workspace_root.resolve()),
            ),
            [],
            False,
        )
    if args.action == RestrictedCommandAction.LIST_DEPENDENCIES:
        stdout = _list_installed_dependencies()
        return (
            RestrictedCommandOutput(
                action=args.action.value,
                command_argv=["internal:importlib.metadata"],
                exit_code=0,
                stdout=stdout[:max_chars],
                stderr="",
                cwd=str(ctx.config.project_root.resolve()),
            ),
            [],
            False,
        )

    argv, cwd = _build_command(args.action, ctx)
    completed = run_subprocess_with_deadline(
        argv,
        cwd=cwd,
        timeout=ctx.remaining_timeout(ctx.config.agent.default_tool_timeout),
        cancel_event=ctx.cancel_event,
    )
    stdout = (completed.stdout or "")[:max_chars]
    stderr = (completed.stderr or "")[:max_chars]
    if completed.returncode != 0:
        rc = int(completed.returncode)
        snippet = (stderr.strip() or stdout.strip() or "no output")[:400]
        if args.action == RestrictedCommandAction.RUN_TESTS:
            if rc == 1:
                err_cat, outcome = "tests_failed", "tests_failed"
                msg = f"Pytest executed but test(s) failed (exit_code={rc}): {snippet}"
            elif rc == 5:
                err_cat, outcome = "no_tests_collected", "no_tests_collected"
                msg = f"Pytest collected no tests (exit_code={rc}): {snippet}"
            else:
                err_cat, outcome = "test_runner_error", "runner_error"
                msg = f"Test runner failed (exit_code={rc}): {snippet}"
        elif args.action == RestrictedCommandAction.GIT_STATUS:
            err_cat, outcome = "git_command_failed", "failed"
            msg = f"git_status failed (exit_code={rc}): {snippet}"
        else:
            err_cat, outcome = "command_failed", "failed"
            msg = f"Command '{args.action.value}' failed (exit_code={rc}): {snippet}"
        payload = RestrictedCommandOutput(
            action=args.action.value,
            command_argv=argv,
            exit_code=rc,
            stdout=stdout,
            stderr=stderr,
            cwd=str(cwd),
            outcome=outcome,
        ).model_dump(mode="json")
        raise RestrictedCommandFailedError(msg, error_category=err_cat, data=payload)

    return (
        RestrictedCommandOutput(
            action=args.action.value,
            command_argv=argv,
            exit_code=completed.returncode,
            stdout=stdout,
            stderr=stderr,
            cwd=str(cwd),
            outcome="ok",
        ),
        [],
        False,
    )


def build_terminal_tools(default_timeout: float = 30.0) -> list[BaseTool]:
    """Return the restricted terminal tool definitions."""
    return [
        BaseTool(
            name="run_restricted_command",
            description=(
                "Run one of five allowlisted diagnostic actions (no arbitrary shell strings): "
                "python_version, git_status, run_tests, list_dependencies, workspace_tree."
            ),
            input_schema=RestrictedCommandInput,
            output_schema=RestrictedCommandOutput,
            category=ToolCategory.TERMINAL,
            risk_level=RiskLevel.MEDIUM,
            required_permissions=[PermissionCategory.RESTRICTED_COMMAND],
            timeout_seconds=default_timeout,
            handler=_run_restricted_command,  # type: ignore[arg-type]
            idempotent=True,
        )
    ]


def register_terminal_tools(registry: Any, default_timeout: float = 30.0) -> None:
    for tool in build_terminal_tools(default_timeout=default_timeout):
        registry.register(tool)

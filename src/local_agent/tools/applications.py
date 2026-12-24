"""Allowlist-controlled Windows desktop application tools (`open_application`, `close_application`)."""

from __future__ import annotations

import csv
import io
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from local_agent.schemas.models import (
    ArtifactRef,
    PermissionCategory,
    RiskLevel,
    ToolCategory,
)
from local_agent.security.permissions import PROTECTED_PROCESS_NAMES
from local_agent.security.validators import SensitiveFileDetector, WorkspacePathValidator
from local_agent.tools.base import BaseTool, ToolContext, run_subprocess_with_deadline


class ProcessInspectionError(RuntimeError):
    """Raised when running-process state cannot be determined reliably (never treated as stopped)."""

    def __init__(self, message: str, *, app_name: str | None = None) -> None:
        super().__init__(message)
        self.app_name = app_name


class CheckApplicationStatusInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    app_name: str = Field(
        description="Allowlisted application alias to inspect (e.g. notepad, calculator, paint, discord, settings, steam, vscode, edge, chrome)."
    )


class CheckApplicationStatusOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    app_name: str
    process_names: list[str]
    status: Literal["running", "not_running", "unknown"] = "not_running"
    is_running: bool | None
    pids: list[int]
    message: str


class OpenApplicationInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    app_name: str = Field(
        description="Allowlisted application alias (e.g. notepad, calculator, paint, explorer, discord, vscode, edge, chrome)."
    )
    file_path: str | None = Field(
        default=None,
        description="Optional relative file path inside the workspace to open with the application.",
    )
    only_if_not_running: bool = Field(
        default=False,
        description="If true, check running processes first and skip launching if already running.",
    )


class OpenApplicationOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    app_name: str
    executable: str
    pid: int | None
    launched: bool
    already_running: bool = False
    verified_running: bool
    launch_status: Literal["verified_running", "launch_requested", "already_running", "unknown"] = "verified_running"
    launcher_pid: int | None = None
    file_path: str | None = None
    message: str = ""


class CloseApplicationInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    app_name: str = Field(
        description="Allowlisted application alias to close (e.g. notepad, calculator, paint, discord, vscode, edge, chrome)."
    )
    pid: int | None = Field(
        default=None,
        ge=1,
        description="Optional specific PID belonging to the target application.",
    )
    force: bool = Field(
        default=False,
        description="If true, force-terminate the process tree when graceful close is insufficient.",
    )


class CloseApplicationOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    app_name: str
    process_names: list[str]
    closed: bool
    was_running: bool
    terminated_pids: list[int]
    remaining_running: bool
    message: str


def _is_proxy_launcher(exe_path: str, spec: Any) -> bool:
    """Return True when `exe_path` is an intermediary launcher rather than the target process image."""
    process_names = list(getattr(spec, "process_names", None) or [])
    if not process_names:
        return False
    exe_name = Path(exe_path).name.casefold()
    target_names = {p.casefold() for p in process_names}
    return exe_name not in target_names


def _resolve_executable(executable: str) -> str:
    candidate = Path(os.path.expandvars(executable))
    if candidate.is_absolute():
        if candidate.is_file():
            return str(candidate)
        raise FileNotFoundError(f"Application executable not found: '{executable}'.")
    found = shutil.which(executable)
    if found:
        return found
    raise FileNotFoundError(
        f"Application executable '{executable}' was not found on PATH."
    )


def _find_running_pids(
    process_names: list[str],
    *,
    timeout: float = 10.0,
    cancel_event: Any = None,
) -> list[int]:
    if not process_names:
        return []
    targets = {name.lower() for name in process_names}
    try:
        completed = run_subprocess_with_deadline(
            ["tasklist", "/FO", "CSV", "/NH"],
            timeout=timeout,
            cancel_event=cancel_event,
        )
    except subprocess.TimeoutExpired as exc:
        raise ProcessInspectionError(
            f"Process inspection timed out after {timeout:.1f}s running tasklist."
        ) from exc
    except OSError as exc:
        raise ProcessInspectionError(f"Failed to execute tasklist: {exc}") from exc
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "").strip() or f"exit={completed.returncode}"
        raise ProcessInspectionError(
            f"Process inspection failed (tasklist exit={completed.returncode}): {detail}"
        )
    pids: list[int] = []
    reader = csv.reader(io.StringIO(completed.stdout or ""))
    for row in reader:
        if len(row) < 2:
            continue
        image_name = row[0].strip().lower()
        if image_name not in targets:
            continue
        try:
            pid = int(row[1].strip())
        except ValueError:
            continue
        if pid not in pids:
            pids.append(pid)
    return pids


def _terminate_pid(pid: int, *, force: bool = False) -> subprocess.CompletedProcess[str]:
    argv = ["taskkill", "/PID", str(pid)]
    if force:
        argv.extend(["/T", "/F"])
    return subprocess.run(
        argv,
        shell=False,
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )


def _check_application_status(
    args: CheckApplicationStatusInput, ctx: ToolContext
) -> tuple[CheckApplicationStatusOutput, list[ArtifactRef], bool]:
    spec = ctx.config.security.get_application(args.app_name)
    if spec is None:
        allowed = ", ".join(s.alias for s in ctx.config.security.allowed_applications) or "(none)"
        raise PermissionError(
            f"Application '{args.app_name}' is not in the allowlist. Allowed: {allowed}."
        )
    try:
        pids = _find_running_pids(
            spec.process_names,
            timeout=ctx.remaining_timeout(10.0),
            cancel_event=ctx.cancel_event,
        )
    except ProcessInspectionError as exc:
        raise ProcessInspectionError(str(exc), app_name=spec.alias) from exc
    is_running = bool(pids)
    message = (
        f"Application '{spec.alias}' is running (PID(s): {pids})."
        if is_running
        else f"Application '{spec.alias}' is not currently running."
    )
    return (
        CheckApplicationStatusOutput(
            app_name=spec.alias,
            process_names=spec.process_names,
            status="running" if is_running else "not_running",
            is_running=is_running,
            pids=pids,
            message=message,
        ),
        [],
        False,
    )


def _open_application(
    args: OpenApplicationInput, ctx: ToolContext
) -> tuple[OpenApplicationOutput, list[ArtifactRef], bool]:
    spec = ctx.config.security.get_application(args.app_name)
    if spec is None:
        allowed = ", ".join(s.alias for s in ctx.config.security.allowed_applications) or "(none)"
        raise PermissionError(
            f"Application '{args.app_name}' is not in the allowlist. Allowed: {allowed}."
        )

    exe_path = _resolve_executable(spec.executable)
    argv = [exe_path, *spec.launch_args]
    rel_file: str | None = None

    if args.file_path:
        validator = WorkspacePathValidator(ctx.workspace_root)
        sensitive = SensitiveFileDetector(ctx.config.security.sensitive_file_patterns)
        resolved_file = validator.validate(args.file_path, allow_root=False)
        if sensitive.is_sensitive(resolved_file):
            raise PermissionError(f"Opening sensitive file '{resolved_file.name}' is denied.")
        if not resolved_file.exists():
            raise FileNotFoundError(f"Workspace file not found: '{args.file_path}'.")
        rel_file = validator.to_relative(resolved_file)
        argv.append(str(resolved_file))

    if args.only_if_not_running:
        try:
            existing_pids = _find_running_pids(spec.process_names)
        except ProcessInspectionError as exc:
            raise ProcessInspectionError(
                f"Cannot verify whether '{spec.alias}' is running before launch: {exc}",
                app_name=spec.alias,
            ) from exc
        if existing_pids:
            return (
                OpenApplicationOutput(
                    app_name=spec.alias,
                    executable=exe_path,
                    pid=existing_pids[0],
                    launched=False,
                    already_running=True,
                    verified_running=True,
                    launch_status="already_running",
                    file_path=rel_file,
                    message=f"Application '{spec.alias}' is already running (PID: {existing_pids[0]}).",
                ),
                [],
                False,
            )

    is_proxy = _is_proxy_launcher(exe_path, spec)
    creationflags = 0
    if sys.platform == "win32":
        creationflags = (
            getattr(subprocess, "DETACHED_PROCESS", 0)
            | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        )

    proc = subprocess.Popen(
        argv,
        cwd=str(ctx.workspace_root.resolve()),
        shell=False,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=creationflags,
    )
    launcher_pid = getattr(proc, "pid", None)

    matched_pids: list[int] = []
    for _ in range(15):
        if ctx.is_cancelled():
            break
        time.sleep(0.2)
        try:
            matched_pids = _find_running_pids(spec.process_names)
        except ProcessInspectionError as exc:
            if is_proxy or spec.process_names:
                raise ProcessInspectionError(
                    f"Launch request sent via '{Path(exe_path).name}' (launcher PID {launcher_pid}), "
                    f"but target application '{spec.alias}' state is unknown because process inspection failed: {exc}",
                    app_name=spec.alias,
                ) from exc
            break
        if matched_pids:
            break

    if matched_pids:
        return (
            OpenApplicationOutput(
                app_name=spec.alias,
                executable=exe_path,
                pid=matched_pids[0],
                launched=True,
                verified_running=True,
                launch_status="verified_running",
                launcher_pid=launcher_pid,
                file_path=rel_file,
                message=f"Application '{spec.alias}' is running (PID: {matched_pids[0]}).",
            ),
            [],
            False,
        )

    if is_proxy:
        return (
            OpenApplicationOutput(
                app_name=spec.alias,
                executable=exe_path,
                pid=None,
                launched=True,
                verified_running=False,
                launch_status="launch_requested",
                launcher_pid=launcher_pid,
                file_path=rel_file,
                message=(
                    f"Launch requested via proxy launcher '{Path(exe_path).name}' "
                    f"(launcher PID {launcher_pid}), but target process(es) {spec.process_names} "
                    "were not observed running."
                ),
            ),
            [],
            False,
        )

    proc_alive = proc.poll() is None
    return (
        OpenApplicationOutput(
            app_name=spec.alias,
            executable=exe_path,
            pid=launcher_pid if proc_alive else None,
            launched=True,
            verified_running=proc_alive,
            launch_status="verified_running" if proc_alive else "launch_requested",
            launcher_pid=launcher_pid,
            file_path=rel_file,
            message=(
                f"Application '{spec.alias}' is running (PID: {launcher_pid})."
                if proc_alive
                else f"Launch requested for '{spec.alias}', but process exited before verification."
            ),
        ),
        [],
        False,
    )


def _close_application(
    args: CloseApplicationInput, ctx: ToolContext
) -> tuple[CloseApplicationOutput, list[ArtifactRef], bool]:
    spec = ctx.config.security.get_application(args.app_name)
    if spec is None:
        allowed = ", ".join(s.alias for s in ctx.config.security.allowed_applications) or "(none)"
        raise PermissionError(
            f"Application '{args.app_name}' is not in the allowlist. Allowed: {allowed}."
        )
    if (
        not spec.allow_close
        or not spec.process_names
        or any(p.lower() in PROTECTED_PROCESS_NAMES for p in spec.process_names)
    ):
        raise PermissionError(
            f"Closing protected application '{spec.alias}' is denied by policy."
        )

    try:
        running_pids = _find_running_pids(spec.process_names)
    except ProcessInspectionError as exc:
        raise ProcessInspectionError(
            f"Cannot verify running processes before closing '{spec.alias}': {exc}",
            app_name=spec.alias,
        ) from exc
    if args.pid is not None:
        if args.pid not in running_pids:
            raise PermissionError(
                f"PID {args.pid} is not a running process for allowlisted application '{spec.alias}'."
            )
        target_pids = [args.pid]
    else:
        target_pids = running_pids

    if not target_pids:
        return (
            CloseApplicationOutput(
                app_name=spec.alias,
                process_names=spec.process_names,
                closed=False,
                was_running=False,
                terminated_pids=[],
                remaining_running=False,
                message=f"Application '{spec.alias}' is not currently running.",
            ),
            [],
            False,
        )

    terminated: list[int] = []
    errors: list[str] = []
    for pid in target_pids:
        res = _terminate_pid(pid, force=args.force)
        if res.returncode == 0:
            terminated.append(pid)
        else:
            detail = (res.stderr or res.stdout or "").strip() or f"exit={res.returncode}"
            errors.append(f"PID {pid}: {detail}")

    def _poll_remaining(attempts: int = 5) -> list[int]:
        rem: list[int] = []
        for _ in range(attempts):
            if ctx.is_cancelled():
                break
            time.sleep(0.2)
            try:
                rem = _find_running_pids(spec.process_names)
            except ProcessInspectionError as exc:
                raise ProcessInspectionError(
                    f"Close signal was sent to '{spec.alias}', but exit could not be verified: {exc}",
                    app_name=spec.alias,
                ) from exc
            still = (args.pid in rem) if args.pid is not None else bool(rem)
            if not still:
                break
        return rem

    remaining_pids = _poll_remaining(5)
    still_running = (
        args.pid in remaining_pids if args.pid is not None else bool(remaining_pids)
    )

    used_force_fallback = False
    if still_running and not args.force and spec.allow_force_fallback:
        used_force_fallback = True
        fallback_targets = [args.pid] if args.pid is not None else remaining_pids
        force_errors: list[str] = []
        for pid in fallback_targets:
            res = _terminate_pid(pid, force=True)
            if res.returncode == 0:
                if pid not in terminated:
                    terminated.append(pid)
            else:
                detail = (res.stderr or res.stdout or "").strip() or f"exit={res.returncode}"
                force_errors.append(f"PID {pid}: {detail}")
        remaining_pids = _poll_remaining(5)
        still_running = (
            args.pid in remaining_pids if args.pid is not None else bool(remaining_pids)
        )
        errors = force_errors if not still_running else [*errors, *force_errors]

    closed = bool(terminated) and not still_running
    if closed:
        suffix = " (escalated to force close)" if used_force_fallback else ""
        message = f"Closed '{spec.alias}' (terminated PID(s): {terminated}){suffix}."
    elif errors:
        message = f"Failed to fully close '{spec.alias}': {'; '.join(errors)}"
    else:
        message = f"Sent close signal to '{spec.alias}', but process(es) are still running: {remaining_pids}."

    return (
        CloseApplicationOutput(
            app_name=spec.alias,
            process_names=spec.process_names,
            closed=closed,
            was_running=True,
            terminated_pids=terminated,
            remaining_running=still_running,
            message=message,
        ),
        [],
        False,
    )


def build_application_tools(default_timeout: float = 15.0) -> list[BaseTool]:
    """Return allowlist-restricted desktop application lifecycle tools."""
    return [
        BaseTool(
            name="check_application_status",
            description=(
                "Check whether an allowlisted desktop application is currently running "
                "and return its matching PID(s)."
            ),
            input_schema=CheckApplicationStatusInput,
            output_schema=CheckApplicationStatusOutput,
            category=ToolCategory.DESKTOP,
            risk_level=RiskLevel.LOW,
            required_permissions=[PermissionCategory.READ_ONLY],
            timeout_seconds=default_timeout,
            handler=_check_application_status,  # type: ignore[arg-type]
            idempotent=True,
            keywords=[
                "check", "status", "running", "kiểm tra", "trạng thái", "đang mở", "đang chạy",
                "chưa mở", "chưa chạy", "app", "application", "ứng dụng",
            ],
        ),
        BaseTool(
            name="open_application",
            description=(
                "Open an allowlisted desktop application (e.g. notepad, calculator, paint, explorer, "
                "discord, vscode, edge, chrome), optionally opening a file inside the workspace."
            ),
            input_schema=OpenApplicationInput,
            output_schema=OpenApplicationOutput,
            category=ToolCategory.DESKTOP,
            risk_level=RiskLevel.MEDIUM,
            required_permissions=[PermissionCategory.EXTERNAL_SIDE_EFFECT],
            timeout_seconds=default_timeout,
            handler=_open_application,  # type: ignore[arg-type]
            idempotent=False,
            keywords=[
                "open", "launch", "start", "app", "application", "mở", "ứng dụng",
                "notepad", "calculator", "paint", "vscode", "chrome", "edge",
            ],
        ),
        BaseTool(
            name="close_application",
            description=(
                "Close a running allowlisted desktop application by alias (and optional verified PID). "
                "Protected system apps cannot be closed."
            ),
            input_schema=CloseApplicationInput,
            output_schema=CloseApplicationOutput,
            category=ToolCategory.DESKTOP,
            risk_level=RiskLevel.HIGH,
            required_permissions=[PermissionCategory.EXTERNAL_SIDE_EFFECT],
            timeout_seconds=default_timeout,
            handler=_close_application,  # type: ignore[arg-type]
            idempotent=False,
            keywords=[
                "close", "quit", "exit", "kill", "app", "application", "đóng", "tắt", "ứng dụng",
                "notepad", "calculator", "paint", "vscode", "chrome", "edge",
            ],
        ),
    ]


def register_application_tools(registry: Any, default_timeout: float = 15.0) -> None:
    for tool in build_application_tools(default_timeout=default_timeout):
        registry.register(tool)

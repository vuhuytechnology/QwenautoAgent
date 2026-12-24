"""Windows-safe hard-terminable isolated process runner (`spawn`) for tool handlers."""

from __future__ import annotations

import contextlib
import multiprocessing
import os
import subprocess
import sys
import threading
import time
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from local_agent.schemas.models import ArtifactRef
from local_agent.tools.base import ToolContext


class IsolatedProcessTimeoutError(TimeoutError):
    """Raised when an isolated worker process exceeds its deadline and is terminated."""

    def __init__(
        self,
        message: str,
        *,
        worker_pid: int | None,
        worker_terminated: bool,
        worker_still_running: bool,
    ) -> None:
        super().__init__(message)
        self.worker_pid = worker_pid
        self.worker_terminated = worker_terminated
        self.worker_still_running = worker_still_running


class _RemoteHandlerError(RuntimeError):
    def __init__(self, exc_type: str, message: str) -> None:
        super().__init__(message)
        self.exc_type = exc_type


def _worker_entry(
    conn: Connection,
    handler: Any,
    validated_args: BaseModel,
    ctx_payload: dict[str, Any],
) -> None:
    try:
        conn.send({"phase": "ready", "pid": os.getpid()})
        ctx = ToolContext(
            workspace_root=Path(ctx_payload["workspace_root"]),
            config=ctx_payload["config"],
            task_id=str(ctx_payload.get("task_id", "default_task")),
            call_id=str(ctx_payload.get("call_id", "default_call")),
            timeout_seconds=ctx_payload.get("timeout_seconds"),
            deadline_monotonic=(
                time.monotonic() + float(ctx_payload["timeout_seconds"])
                if ctx_payload.get("timeout_seconds") is not None
                else None
            ),
            cancel_event=threading.Event(),
            extra=dict(ctx_payload.get("extra") or {}),
        )
        output_model, artifacts, untrusted = handler(validated_args, ctx)
        out_data = output_model.model_dump() if isinstance(output_model, BaseModel) else output_model
        art_data = [
            a.model_dump(mode="json") if isinstance(a, ArtifactRef) else a for a in (artifacts or [])
        ]
        conn.send({"phase": "done", "ok": True, "output": out_data, "artifacts": art_data, "untrusted": bool(untrusted)})
    except BaseException as exc:
        with contextlib.suppress(Exception):
            conn.send({"phase": "done", "ok": False, "exc_type": type(exc).__name__, "message": str(exc)})
    finally:
        with contextlib.suppress(Exception):
            conn.close()


def _hard_kill_worker(proc: Any, worker_pid: int | None) -> bool:
    if sys.platform == "win32" and isinstance(worker_pid, int) and worker_pid > 0:
        with contextlib.suppress(Exception):
            subprocess.run(
                ["taskkill", "/PID", str(worker_pid), "/T", "/F"],
                shell=False,
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
    with contextlib.suppress(Exception):
        if proc.is_alive():
            proc.terminate()
    proc.join(timeout=1.0)
    with contextlib.suppress(Exception):
        if proc.is_alive():
            proc.kill()
    proc.join(timeout=1.0)
    return not bool(proc.is_alive())


def run_in_isolated_process(
    handler: Any,
    validated_args: BaseModel,
    ctx: ToolContext,
    *,
    timeout_seconds: float,
    startup_timeout_seconds: float = 10.0,
) -> tuple[Any, list[ArtifactRef], bool]:
    """Execute a picklable top-level tool handler in a spawn-isolated process with hard kill."""
    mp_ctx = multiprocessing.get_context("spawn")
    parent_conn, child_conn = mp_ctx.Pipe(duplex=False)
    ctx_payload = {
        "workspace_root": str(ctx.workspace_root),
        "config": ctx.config,
        "task_id": ctx.task_id,
        "call_id": ctx.call_id,
        "timeout_seconds": float(timeout_seconds),
        "extra": dict(ctx.extra or {}),
    }
    proc = mp_ctx.Process(
        target=_worker_entry,
        args=(child_conn, handler, validated_args, ctx_payload),
        daemon=True,
    )
    worker_pid: int | None = None
    try:
        proc.start()
        child_conn.close()
        worker_pid = proc.pid

        # Phase 1: wait for worker interpreter import/startup handshake
        if not parent_conn.poll(startup_timeout_seconds):
            terminated = _hard_kill_worker(proc, worker_pid)
            raise IsolatedProcessTimeoutError(
                f"Isolated worker process (PID {worker_pid}) timed out during startup.",
                worker_pid=worker_pid,
                worker_terminated=terminated,
                worker_still_running=not terminated,
            )
        msg = parent_conn.recv()
        if isinstance(msg, dict) and msg.get("phase") == "ready":
            worker_pid = int(msg.get("pid") or proc.pid or 0) or proc.pid
            # Phase 2: enforce the exact handler timeout deadline
            if not parent_conn.poll(max(0.05, float(timeout_seconds))):
                terminated = _hard_kill_worker(proc, worker_pid)
                raise IsolatedProcessTimeoutError(
                    f"Isolated worker process (PID {worker_pid}) exceeded {timeout_seconds}s and was terminated.",
                    worker_pid=worker_pid,
                    worker_terminated=terminated,
                    worker_still_running=not terminated,
                )
            msg = parent_conn.recv()

        proc.join(timeout=1.0)
        if not isinstance(msg, dict) or msg.get("phase") != "done":
            raise RuntimeError(f"Isolated worker process exited with unexpected payload: {msg!r}")
        if not msg.get("ok"):
            exc_type = str(msg.get("exc_type", "RuntimeError"))
            err_msg = str(msg.get("message", "Worker failed"))
            if exc_type == "PermissionError":
                raise PermissionError(err_msg)
            if exc_type == "FileNotFoundError":
                raise FileNotFoundError(err_msg)
            if exc_type == "FileExistsError":
                raise FileExistsError(err_msg)
            raise _RemoteHandlerError(exc_type, err_msg)

        artifacts = [
            ArtifactRef(**a) if isinstance(a, dict) else a for a in (msg.get("artifacts") or [])
        ]
        return msg.get("output"), artifacts, bool(msg.get("untrusted", False))
    finally:
        with contextlib.suppress(Exception):
            child_conn.close()
        with contextlib.suppress(Exception):
            parent_conn.close()
        if proc.is_alive():
            _hard_kill_worker(proc, worker_pid or proc.pid)

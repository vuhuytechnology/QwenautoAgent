"""Core tool contract and execution context shared by local and MCP tools."""

from __future__ import annotations

import contextlib
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel

from local_agent.config import AppConfig
from local_agent.schemas.models import (
    ArtifactRef,
    PermissionCategory,
    RiskLevel,
    ToolCategory,
)


def _kill_process_tree(proc: subprocess.Popen[str]) -> None:
    """Terminate a timed-out or cancelled subprocess and its child tree safely."""
    pid = getattr(proc, "pid", None)
    if sys.platform == "win32" and isinstance(pid, int) and pid > 0:
        with contextlib.suppress(Exception):
            subprocess.run(
                ["taskkill", "/PID", str(pid), "/T", "/F"],
                shell=False,
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
    with contextlib.suppress(Exception):
        if proc.poll() is None:
            proc.kill()


def run_subprocess_with_deadline(
    argv: list[str],
    *,
    cwd: Path | str | None = None,
    timeout: float = 30.0,
    cancel_event: threading.Event | None = None,
    encoding: str = "utf-8",
    errors: str = "replace",
) -> subprocess.CompletedProcess[str]:
    """Run a structured command (`shell=False`) with cooperative cancellation and hard tree-kill on timeout."""
    effective_timeout = max(0.05, float(timeout))
    deadline = time.monotonic() + effective_timeout
    proc = subprocess.Popen(
        argv,
        cwd=str(cwd) if cwd is not None else None,
        shell=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding=encoding,
        errors=errors,
    )
    try:
        while True:
            if cancel_event is not None and cancel_event.is_set():
                _kill_process_tree(proc)
                with contextlib.suppress(Exception):
                    proc.communicate(timeout=1.0)
                raise subprocess.TimeoutExpired(argv, effective_timeout)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                _kill_process_tree(proc)
                try:
                    stdout, stderr = proc.communicate(timeout=1.0)
                except Exception:
                    stdout, stderr = "", ""
                raise subprocess.TimeoutExpired(argv, effective_timeout, output=stdout, stderr=stderr)
            slice_timeout = min(0.05, remaining)
            try:
                stdout, stderr = proc.communicate(timeout=slice_timeout)
                return subprocess.CompletedProcess(
                    args=argv,
                    returncode=proc.returncode if proc.returncode is not None else 0,
                    stdout=stdout or "",
                    stderr=stderr or "",
                )
            except subprocess.TimeoutExpired:
                continue
    except BaseException:
        if proc.poll() is None:
            _kill_process_tree(proc)
        raise


@dataclass
class ToolContext:
    """Runtime dependencies injected into tool handlers."""

    workspace_root: Path
    config: AppConfig
    task_id: str = "default_task"
    call_id: str = "default_call"
    artifact_store: Any | None = None
    browser_manager: Any | None = None
    timeout_seconds: float | None = None
    deadline_monotonic: float | None = None
    cancel_event: threading.Event = field(default_factory=threading.Event)
    extra: dict[str, Any] = field(default_factory=dict)

    def remaining_timeout(self, default: float) -> float:
        if self.deadline_monotonic is None:
            return float(default)
        return max(0.05, min(float(default), self.deadline_monotonic - time.monotonic()))

    def is_cancelled(self) -> bool:
        return self.cancel_event.is_set() or (
            self.deadline_monotonic is not None and time.monotonic() >= self.deadline_monotonic
        )


@dataclass
class BaseTool:
    """Unified tool definition required by the registry and model providers."""

    name: str
    description: str
    input_schema: type[BaseModel]
    output_schema: type[BaseModel]
    category: ToolCategory
    risk_level: RiskLevel
    required_permissions: list[PermissionCategory]
    timeout_seconds: float
    handler: Callable[[BaseModel, ToolContext], tuple[BaseModel, list[ArtifactRef], bool]]
    idempotent: bool = True
    execution_mode: Literal["thread", "process"] = "thread"
    source: str = "local"
    remote_name: str | None = None
    keywords: list[str] = field(default_factory=list)

    def to_openai_schema(self) -> dict[str, Any]:
        """Convert Pydantic input schema into standard function-calling JSON schema."""
        raw_schema = self.input_schema.model_json_schema()
        raw_schema.pop("title", None)
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": raw_schema,
            },
        }

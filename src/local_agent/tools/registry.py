"""Unified ToolRegistry with strict Pydantic argument/output validation and timeouts."""

from __future__ import annotations

import dataclasses
import subprocess
import threading
import time
from typing import Any

from pydantic import BaseModel, ValidationError

from local_agent.schemas.models import (
    ToolCategory,
    ToolExecutionResult,
    ToolStatus,
)
from local_agent.security.validators import SecretRedactor
from local_agent.security.validators import ValidationError as SecurityValidationError
from local_agent.tools.base import BaseTool, ToolContext
from local_agent.tools.isolation import (
    IsolatedProcessTimeoutError,
    run_in_isolated_process,
)


class ToolRegistry:
    """Central registry decoupling tool definitions from LangGraph orchestration."""

    def __init__(self) -> None:
        self._tools: dict[str, BaseTool] = {}

    def register(self, tool: BaseTool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"Tool '{tool.name}' is already registered.")
        self._tools[tool.name] = tool

    def get(self, name: str) -> BaseTool | None:
        return self._tools.get(name)

    def list_tools(
        self,
        *,
        categories: list[ToolCategory] | None = None,
        names: list[str] | None = None,
    ) -> list[BaseTool]:
        tools = list(self._tools.values())
        if names is not None:
            name_set = set(names)
            tools = [t for t in tools if t.name in name_set]
        if categories is not None:
            cat_set = set(categories)
            tools = [t for t in tools if t.category in cat_set]
        return tools

    def to_tool_schemas(self, names: list[str] | None = None) -> list[dict[str, Any]]:
        tools = self.list_tools(names=names)
        return [t.to_openai_schema() for t in tools]

    def validate_arguments(self, tool_name: str, arguments: dict[str, Any]) -> tuple[BaseTool, BaseModel]:
        tool = self.get(tool_name)
        if tool is None:
            raise KeyError(f"Unknown tool '{tool_name}'.")
        validated = tool.input_schema.model_validate(arguments)
        return tool, validated

    def execute(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        ctx: ToolContext,
    ) -> ToolExecutionResult:
        start = time.perf_counter()
        tool = self.get(tool_name)
        if tool is None:
            return ToolExecutionResult(
                call_id=ctx.call_id,
                tool_name=tool_name,
                status=ToolStatus.ERROR,
                error_message=f"Tool '{tool_name}' is not registered.",
                error_category="unknown_tool",
                duration_ms=(time.perf_counter() - start) * 1000.0,
            )

        try:
            validated_args = tool.input_schema.model_validate(arguments)
        except ValidationError as exc:
            return ToolExecutionResult(
                call_id=ctx.call_id,
                tool_name=tool_name,
                status=ToolStatus.ERROR,
                error_message=f"Invalid arguments for '{tool_name}': {exc}",
                error_category="validation_error",
                duration_ms=(time.perf_counter() - start) * 1000.0,
            )

        exec_ctx = dataclasses.replace(
            ctx,
            timeout_seconds=tool.timeout_seconds,
            deadline_monotonic=time.monotonic() + float(tool.timeout_seconds),
            cancel_event=threading.Event(),
        )
        worker_thread: threading.Thread | None = None
        try:
            # Browser tools manage their own single-threaded Playwright executor with timeout
            if tool.category == ToolCategory.BROWSER:
                output_model, artifacts, untrusted = tool.handler(validated_args, exec_ctx)
            elif tool.execution_mode == "process":
                output_model, artifacts, untrusted = run_in_isolated_process(
                    tool.handler,
                    validated_args,
                    exec_ctx,
                    timeout_seconds=float(tool.timeout_seconds),
                )
            else:
                done_event = threading.Event()
                outcome_box: dict[str, Any] = {}

                def _thread_runner() -> None:
                    try:
                        outcome_box["result"] = tool.handler(validated_args, exec_ctx)
                    except BaseException as exc:
                        outcome_box["error"] = exc
                    finally:
                        done_event.set()

                # Daemon thread prevents CPython atexit / ThreadPoolExecutor._python_exit
                # from blocking CLI termination when an uncooperative worker hangs.
                worker_thread = threading.Thread(
                    target=_thread_runner,
                    name=f"tool_{tool_name}",
                    daemon=True,
                )
                worker_thread.start()
                finished = done_event.wait(timeout=float(tool.timeout_seconds))
                if not finished:
                    exec_ctx.cancel_event.set()
                    grace = min(0.05, max(0.01, float(tool.timeout_seconds) * 0.1))
                    finished = done_event.wait(timeout=grace)
                if not finished:
                    still_running = worker_thread.is_alive()
                    is_indeterminate = still_running and not tool.idempotent
                    data = {
                        "timeout_seconds": tool.timeout_seconds,
                        "worker_still_running": still_running,
                        "worker_terminated": False,
                        "outcome_uncertain": still_running,
                        "side_effect_may_have_occurred": not tool.idempotent,
                    }
                    if is_indeterminate:
                        err_msg = (
                            f"Tool '{tool_name}' timed out after {tool.timeout_seconds}s while a "
                            "non-idempotent worker may still be running; outcome is indeterminate "
                            "and automatic retry is disabled."
                        )
                        err_cat = "timeout_indeterminate"
                    else:
                        err_msg = f"Tool '{tool_name}' timed out after {tool.timeout_seconds}s."
                        err_cat = "timeout"
                    return ToolExecutionResult(
                        call_id=ctx.call_id,
                        tool_name=tool_name,
                        status=ToolStatus.TIMEOUT,
                        data=data,
                        error_message=err_msg,
                        error_category=err_cat,
                        duration_ms=round((time.perf_counter() - start) * 1000.0, 2),
                    )
                if "error" in outcome_box:
                    raise outcome_box["error"]
                output_model, artifacts, untrusted = outcome_box["result"]

            validated_output = tool.output_schema.model_validate(
                output_model.model_dump() if isinstance(output_model, BaseModel) else output_model
            )
            data = validated_output.model_dump(mode="json")
            # Defense-in-depth: never mark an MCP/tool payload with is_error=True as SUCCESS
            if isinstance(data, dict) and data.get("is_error") is True:
                content = data.get("content") or []
                msg_parts = [
                    str(item.get("text", item)) if isinstance(item, dict) else str(item)
                    for item in content
                ]
                err_msg = SecretRedactor.redact_text(
                    " | ".join(p for p in msg_parts if p.strip())
                    or f"Tool '{tool_name}' returned is_error=true."
                )
                return ToolExecutionResult(
                    call_id=ctx.call_id,
                    tool_name=tool_name,
                    status=ToolStatus.ERROR,
                    data=data,
                    error_message=err_msg,
                    error_category="mcp_tool_error",
                    duration_ms=round((time.perf_counter() - start) * 1000.0, 2),
                    artifacts=artifacts,
                    untrusted_content=untrusted,
                )
            return ToolExecutionResult(
                call_id=ctx.call_id,
                tool_name=tool_name,
                status=ToolStatus.SUCCESS,
                data=data,
                duration_ms=round((time.perf_counter() - start) * 1000.0, 2),
                artifacts=artifacts,
                untrusted_content=untrusted,
            )
        except IsolatedProcessTimeoutError as exc:
            exec_ctx.cancel_event.set()
            is_indeterminate = not tool.idempotent
            return ToolExecutionResult(
                call_id=ctx.call_id,
                tool_name=tool_name,
                status=ToolStatus.TIMEOUT,
                data={
                    "timeout_seconds": tool.timeout_seconds,
                    "worker_pid": exc.worker_pid,
                    "worker_terminated": exc.worker_terminated,
                    "worker_still_running": exc.worker_still_running,
                    "outcome_uncertain": is_indeterminate or exc.worker_still_running,
                    "side_effect_may_have_occurred": not tool.idempotent,
                },
                error_message=SecretRedactor.redact_text(
                    f"{exc} Outcome is indeterminate and automatic retry is disabled."
                    if is_indeterminate
                    else str(exc)
                ),
                error_category="timeout_indeterminate" if is_indeterminate else "timeout",
                duration_ms=round((time.perf_counter() - start) * 1000.0, 2),
            )
        except subprocess.TimeoutExpired:
            exec_ctx.cancel_event.set()
            return ToolExecutionResult(
                call_id=ctx.call_id,
                tool_name=tool_name,
                status=ToolStatus.TIMEOUT,
                data={
                    "timeout_seconds": tool.timeout_seconds,
                    "worker_still_running": False,
                    "worker_terminated": True,
                    "outcome_uncertain": False,
                    "process_terminated": True,
                },
                error_message=f"Tool '{tool_name}' timed out after {tool.timeout_seconds}s and its subprocess was terminated.",
                error_category="timeout",
                duration_ms=round((time.perf_counter() - start) * 1000.0, 2),
            )
        except (SecurityValidationError, PermissionError) as exc:
            return ToolExecutionResult(
                call_id=ctx.call_id,
                tool_name=tool_name,
                status=ToolStatus.DENIED,
                error_message=SecretRedactor.redact_text(str(exc)),
                error_category="permission_denied",
                duration_ms=round((time.perf_counter() - start) * 1000.0, 2),
            )
        except FileNotFoundError as exc:
            return ToolExecutionResult(
                call_id=ctx.call_id,
                tool_name=tool_name,
                status=ToolStatus.ERROR,
                error_message=SecretRedactor.redact_text(str(exc)),
                error_category="not_found",
                duration_ms=round((time.perf_counter() - start) * 1000.0, 2),
            )
        except FileExistsError as exc:
            return ToolExecutionResult(
                call_id=ctx.call_id,
                tool_name=tool_name,
                status=ToolStatus.ERROR,
                error_message=SecretRedactor.redact_text(str(exc)),
                error_category="already_exists",
                duration_ms=round((time.perf_counter() - start) * 1000.0, 2),
            )
        except Exception as exc:
            exc_name = type(exc).__name__
            exc_mod = type(exc).__module__
            if isinstance(exc, TimeoutError) or (
                exc_name == "TimeoutError" and "playwright" in exc_mod
            ):
                return ToolExecutionResult(
                    call_id=ctx.call_id,
                    tool_name=tool_name,
                    status=ToolStatus.TIMEOUT,
                    error_message=SecretRedactor.redact_text(str(exc)),
                    error_category="timeout",
                    duration_ms=round((time.perf_counter() - start) * 1000.0, 2),
                )
            if exc_name == "BrowserHTTPError":
                return ToolExecutionResult(
                    call_id=ctx.call_id,
                    tool_name=tool_name,
                    status=ToolStatus.ERROR,
                    data={"status_code": getattr(exc, "status_code", None), "url": getattr(exc, "url", None)},
                    error_message=SecretRedactor.redact_text(str(exc)),
                    error_category="http_error",
                    duration_ms=round((time.perf_counter() - start) * 1000.0, 2),
                )
            if exc_name == "ProcessInspectionError":
                app_name = getattr(exc, "app_name", None)
                return ToolExecutionResult(
                    call_id=ctx.call_id,
                    tool_name=tool_name,
                    status=ToolStatus.ERROR,
                    data={
                        "app_name": app_name,
                        "status": "unknown",
                        "is_running": None,
                        "inspection_failed": True,
                    },
                    error_message=SecretRedactor.redact_text(str(exc)),
                    error_category="process_inspection_error",
                    duration_ms=round((time.perf_counter() - start) * 1000.0, 2),
                )
            if exc_name == "RestrictedCommandFailedError":
                return ToolExecutionResult(
                    call_id=ctx.call_id,
                    tool_name=tool_name,
                    status=ToolStatus.ERROR,
                    data=dict(getattr(exc, "data", {}) or {}),
                    error_message=SecretRedactor.redact_text(str(exc)),
                    error_category=str(getattr(exc, "error_category", "command_failed")),
                    duration_ms=round((time.perf_counter() - start) * 1000.0, 2),
                )
            is_mcp_err = exc_name == "MCPToolExecutionError"
            content = getattr(exc, "content", None)
            data = {"is_error": True, "content": content} if is_mcp_err else {}
            return ToolExecutionResult(
                call_id=ctx.call_id,
                tool_name=tool_name,
                status=ToolStatus.ERROR,
                data=data,
                error_message=SecretRedactor.redact_text(
                    str(exc) if is_mcp_err else f"{exc_name}: {exc}"
                ),
                error_category="mcp_tool_error" if is_mcp_err else "execution_error",
                duration_ms=round((time.perf_counter() - start) * 1000.0, 2),
            )

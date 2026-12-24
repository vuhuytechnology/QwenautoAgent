"""Unified ToolRegistry with strict Pydantic argument/output validation and timeouts."""

from __future__ import annotations

import concurrent.futures
import subprocess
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

        try:
            # Browser tools manage their own single-threaded Playwright executor with timeout
            if tool.category == ToolCategory.BROWSER:
                output_model, artifacts, untrusted = tool.handler(validated_args, ctx)
            else:
                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                    future = pool.submit(tool.handler, validated_args, ctx)
                    output_model, artifacts, untrusted = future.result(timeout=tool.timeout_seconds)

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
        except (concurrent.futures.TimeoutError, subprocess.TimeoutExpired):
            return ToolExecutionResult(
                call_id=ctx.call_id,
                tool_name=tool_name,
                status=ToolStatus.TIMEOUT,
                error_message=f"Tool '{tool_name}' timed out after {tool.timeout_seconds}s.",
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

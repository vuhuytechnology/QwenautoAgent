"""MCP client adapter discovering and invoking stdio MCP tools through the unified BaseTool interface."""

from __future__ import annotations

import asyncio
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from pydantic import BaseModel, ConfigDict, Field, create_model

from local_agent.config import MCPConfig, MCPToolPolicyConfig
from local_agent.schemas.models import (
    ArtifactRef,
    PermissionCategory,
    RiskLevel,
    ToolCategory,
)
from local_agent.security.validators import SecretRedactor
from local_agent.tools.base import BaseTool, ToolContext

_MODEL_NAME_CLEAN_RE = re.compile(r"[^A-Za-z0-9_]+")

_SAFE_BASELINE_ENV_VARS = (
    "PATH",
    "PATHEXT",
    "SYSTEMROOT",
    "COMSPEC",
    "WINDIR",
    "TEMP",
    "TMP",
    "USERPROFILE",
    "APPDATA",
    "LOCALAPPDATA",
    "HOMEDRIVE",
    "HOMEPATH",
    "SYSTEMDRIVE",
    "PROGRAMFILES",
    "PYTHONUTF8",
    "PYTHONPATH",
    "VIRTUAL_ENV",
    "HOME",
    "LOCAL_AGENT_STORAGE_DIR",
    "LOCAL_AGENT_WORKSPACE_DIR",
)


class MCPConfigurationError(RuntimeError):
    """Raised when an MCP server cannot be started, queried, or violates tool allowlist config."""


class MCPToolExecutionError(RuntimeError):
    """Raised when an MCP server responds with `is_error=True`."""

    def __init__(
        self,
        message: str,
        *,
        server_name: str = "",
        tool_name: str = "",
        content: list[dict[str, Any]] | None = None,
    ) -> None:
        super().__init__(message)
        self.server_name = server_name
        self.tool_name = tool_name
        self.content = content or []


def _unwrap_exception_message(exc: BaseException) -> str:
    """Flatten Python 3.12 BaseExceptionGroup errors and redact any embedded secrets."""
    leaves: list[str] = []

    def _collect(err: BaseException) -> None:
        nested = getattr(err, "exceptions", None)
        if nested:
            for sub in nested:
                _collect(sub)
        else:
            leaves.append(f"{type(err).__name__}: {err}")

    _collect(exc)
    raw = "; ".join(leaves) if leaves else f"{type(exc).__name__}: {exc}"
    return SecretRedactor.redact_text(raw)


def _extract_content_text(content: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for item in content:
        if isinstance(item, dict):
            text = item.get("text")
            if isinstance(text, str) and text.strip():
                parts.append(text.strip())
            elif item:
                parts.append(str(item))
        elif item is not None:
            parts.append(str(item))
    return SecretRedactor.redact_text(" | ".join(parts))


def _build_child_env(env_vars: list[str]) -> tuple[dict[str, str], list[str]]:
    """Build a minimal child environment containing only baseline runtime vars + requested env var names."""
    child_env: dict[str, str] = {}
    for key in _SAFE_BASELINE_ENV_VARS:
        if val := os.environ.get(key):
            child_env[key] = val
    missing: list[str] = []
    for name in env_vars:
        if name in os.environ:
            child_env[name] = os.environ[name]
        else:
            missing.append(name)
    return child_env, missing


class GenericMCPOutput(BaseModel):
    model_config = ConfigDict(extra="allow")

    content: list[dict[str, Any]] = Field(default_factory=list)
    structured_content: Any | None = None
    is_error: bool = False


class MCPToolAdapter:
    """Converts discovered MCP tool definitions into BaseTool objects."""

    @staticmethod
    def _build_input_model(name: str, input_schema: dict[str, Any] | None) -> type[BaseModel]:
        schema = input_schema or {}
        properties = schema.get("properties") or {}
        required = set(schema.get("required") or [])
        fields: dict[str, Any] = {}
        type_map: dict[str, Any] = {
            "string": str,
            "integer": int,
            "number": float,
            "boolean": bool,
            "array": list[Any],
            "object": dict[str, Any],
        }
        for prop_name, prop_spec in properties.items():
            if not isinstance(prop_spec, dict):
                prop_spec = {}
            raw_type = prop_spec.get("type", "string")
            if isinstance(raw_type, list):
                non_null = [str(t) for t in raw_type if str(t) != "null"]
                type_key = non_null[0] if non_null else "string"
            else:
                type_key = str(raw_type)
            py_type = type_map.get(type_key, Any)
            desc = str(prop_spec.get("description", ""))
            if prop_name in required:
                fields[prop_name] = (py_type, Field(..., description=desc))
            else:
                fields[prop_name] = (
                    py_type | None,
                    Field(default=prop_spec.get("default"), description=desc),
                )
        safe_cls_name = _MODEL_NAME_CLEAN_RE.sub("_", name).strip("_") or "tool"
        return create_model(
            f"MCP_{safe_cls_name}_Input",
            __config__=ConfigDict(extra="forbid"),
            **fields,
        )

    @classmethod
    def to_base_tool(
        cls,
        *,
        name: str,
        description: str,
        input_schema: dict[str, Any] | None,
        invoker: Any,
        remote_name: str | None = None,
        server_name: str = "",
        source: str = "mcp",
        category: ToolCategory = ToolCategory.MCP,
        risk_level: RiskLevel = RiskLevel.HIGH,
        required_permissions: list[PermissionCategory] | None = None,
        idempotent: bool = False,
        timeout_seconds: float = 30.0,
        keywords: list[str] | None = None,
    ) -> BaseTool:
        target_remote_name = remote_name or name
        input_model = cls._build_input_model(name, input_schema)
        perms = (
            list(required_permissions)
            if required_permissions is not None
            else [PermissionCategory.EXTERNAL_SIDE_EFFECT]
        )

        def _handler(
            args: BaseModel, ctx: ToolContext
        ) -> tuple[GenericMCPOutput, list[ArtifactRef], bool]:
            payload = args.model_dump(exclude_none=True)
            result = invoker(target_remote_name, payload)
            content = result.get("content") or []
            if bool(result.get("is_error", False)):
                detail = _extract_content_text(content) or "MCP server returned is_error=true."
                label = f"{server_name}:{target_remote_name}" if server_name else target_remote_name
                raise MCPToolExecutionError(
                    f"MCP tool '{label}' failed: {detail}",
                    server_name=server_name,
                    tool_name=target_remote_name,
                    content=content,
                )
            return GenericMCPOutput(**result), [], True

        return BaseTool(
            name=name,
            description=description,
            input_schema=input_model,
            output_schema=GenericMCPOutput,
            category=category,
            risk_level=risk_level,
            required_permissions=perms,
            timeout_seconds=timeout_seconds,
            handler=_handler,
            idempotent=idempotent,
            source=source,
            remote_name=target_remote_name,
            keywords=list(keywords or []),
        )


class MCPClientManager:
    """Connects to stdio MCP servers and adapts allowlisted tools without duplicating business logic."""

    def __init__(
        self,
        command: str,
        args: list[str],
        env: dict[str, str] | None = None,
        *,
        cwd: str | Path | None = None,
        server_name: str = "mcp",
        startup_timeout_seconds: float = 15.0,
        env_vars: list[str] | None = None,
    ) -> None:
        self.command = command
        self.args = list(args)
        self.server_name = server_name
        self.startup_timeout_seconds = startup_timeout_seconds
        self._missing_env_vars: list[str] = []
        resolved_env = env
        if resolved_env is None and env_vars:
            resolved_env, self._missing_env_vars = _build_child_env(env_vars)
        search_path = resolved_env.get("PATH") if isinstance(resolved_env, dict) else None
        if command.strip() in {"python", "python3", "${PYTHON}"}:
            exec_command = sys.executable
        else:
            exec_command = shutil.which(command, path=search_path) or shutil.which(command) or command
        self.server_params = StdioServerParameters(
            command=exec_command,
            args=self.args,
            env=resolved_env,
            cwd=cwd,
        )

    async def list_tools_async(self) -> list[dict[str, Any]]:
        async def _discover() -> list[dict[str, Any]]:
            async with stdio_client(self.server_params) as (read, write), ClientSession(
                read, write
            ) as session:
                await session.initialize()
                response = await session.list_tools()
                return [
                    {
                        "name": t.name,
                        "description": t.description or "",
                        "input_schema": (
                            getattr(t, "input_schema", None)
                            or getattr(t, "inputSchema", None)
                            or {}
                        ),
                    }
                    for t in response.tools
                ]

        try:
            return await asyncio.wait_for(_discover(), timeout=self.startup_timeout_seconds)
        except TimeoutError as exc:
            env_hint = (
                f" (unset env vars: {', '.join(self._missing_env_vars)})"
                if self._missing_env_vars
                else ""
            )
            raise MCPConfigurationError(
                f"MCP server '{self.server_name}': timed out after {self.startup_timeout_seconds}s "
                f"starting command '{self.command}'{env_hint}."
            ) from exc
        except Exception as exc:
            env_hint = (
                f" (unset env vars: {', '.join(self._missing_env_vars)})"
                if self._missing_env_vars
                else ""
            )
            reason = _unwrap_exception_message(exc)
            raise MCPConfigurationError(
                f"MCP server '{self.server_name}': failed to start or list tools via "
                f"command '{self.command}'{env_hint} — {reason}"
            ) from exc

    async def call_tool_async(
        self,
        name: str,
        arguments: dict[str, Any],
        *,
        timeout_seconds: float | None = None,
    ) -> dict[str, Any]:
        async def _invoke() -> dict[str, Any]:
            async with stdio_client(self.server_params) as (read, write), ClientSession(
                read, write
            ) as session:
                await session.initialize()
                result = await session.call_tool(name, arguments=arguments)
                items = [
                    item.model_dump(mode="json") if hasattr(item, "model_dump") else {"text": str(item)}
                    for item in getattr(result, "content", [])
                ]
                is_error = bool(
                    getattr(result, "is_error", getattr(result, "isError", False))
                )
                structured = getattr(
                    result, "structured_content", getattr(result, "structuredContent", None)
                )
                return {
                    "content": items,
                    "structured_content": structured,
                    "is_error": is_error,
                }

        try:
            if timeout_seconds is not None:
                return await asyncio.wait_for(_invoke(), timeout=timeout_seconds)
            return await _invoke()
        except TimeoutError as exc:
            raise MCPToolExecutionError(
                f"MCP tool '{self.server_name}:{name}' timed out after {timeout_seconds}s.",
                server_name=self.server_name,
                tool_name=name,
            ) from exc
        except Exception as exc:
            reason = _unwrap_exception_message(exc)
            raise MCPToolExecutionError(
                f"MCP server '{self.server_name}' error calling tool '{name}': {reason}",
                server_name=self.server_name,
                tool_name=name,
            ) from exc

    def list_tools(self) -> list[dict[str, Any]]:
        return asyncio.run(self.list_tools_async())

    def call_tool(
        self,
        name: str,
        arguments: dict[str, Any],
        *,
        timeout_seconds: float | None = None,
    ) -> dict[str, Any]:
        return asyncio.run(
            self.call_tool_async(name, arguments, timeout_seconds=timeout_seconds)
        )

    def load_into_registry(
        self,
        registry: Any,
        *,
        server_name: str | None = None,
        allowed_tools: list[MCPToolPolicyConfig] | None = None,
        category: ToolCategory = ToolCategory.MCP,
        required_permissions: list[PermissionCategory] | None = None,
        default_timeout: float = 30.0,
    ) -> list[str]:
        srv = server_name or self.server_name
        discovered = self.list_tools()
        discovered_by_name = {t["name"]: t for t in discovered}
        loaded: list[str] = []

        if allowed_tools is not None:
            missing = [p.name for p in allowed_tools if p.name not in discovered_by_name]
            if missing:
                available = ", ".join(sorted(discovered_by_name)) or "(none)"
                raise MCPConfigurationError(
                    f"MCP server '{srv}': configured allowed tool(s) not found on server: "
                    f"{', '.join(missing)}. Available tools: {available}."
                )

            for policy in allowed_tools:
                tool_meta = discovered_by_name[policy.name]
                prefixed_name = f"{srv}__{policy.name}"
                if registry.get(prefixed_name) is not None:
                    raise MCPConfigurationError(
                        f"MCP server '{srv}': tool name collision for '{prefixed_name}'."
                    )
                timeout = policy.timeout_seconds or default_timeout

                def _make_invoker(t_out: float) -> Any:
                    def _call(remote: str, payload: dict[str, Any]) -> dict[str, Any]:
                        return self.call_tool(remote, payload, timeout_seconds=t_out)

                    return _call

                tool = MCPToolAdapter.to_base_tool(
                    name=prefixed_name,
                    remote_name=policy.name,
                    server_name=srv,
                    source=f"mcp:{srv}",
                    description=tool_meta["description"],
                    input_schema=tool_meta["input_schema"],
                    invoker=_make_invoker(timeout),
                    category=category,
                    risk_level=policy.risk_level,
                    required_permissions=policy.required_permissions,
                    idempotent=policy.resolved_idempotent(),
                    timeout_seconds=timeout,
                    keywords=policy.keywords,
                )
                registry.register(tool)
                loaded.append(tool.name)
            return loaded

        # Backwards-compatible fallback when caller does not specify an explicit allowlist
        for tool_meta in discovered:
            if registry.get(tool_meta["name"]) is not None:
                continue
            tool = MCPToolAdapter.to_base_tool(
                name=tool_meta["name"],
                remote_name=tool_meta["name"],
                server_name=srv,
                source=f"mcp:{srv}",
                description=tool_meta["description"],
                input_schema=tool_meta["input_schema"],
                invoker=self.call_tool,
                category=category,
                required_permissions=required_permissions,
                timeout_seconds=default_timeout,
            )
            registry.register(tool)
            loaded.append(tool.name)
        return loaded


def register_mcp_tools(
    registry: Any,
    mcp_config: MCPConfig,
    *,
    default_timeout: float = 30.0,
) -> list[str]:
    """Load allowlisted tools from all enabled stdio MCP servers into the registry."""
    if not mcp_config.enabled:
        return []
    registered: list[str] = []
    for server in mcp_config.servers:
        if not server.enabled:
            continue
        if not server.allowed_tools:
            # Explicit allowlist is mandatory: register nothing if none are configured.
            continue
        child_env, missing_env = _build_child_env(server.env_vars)
        manager = MCPClientManager(
            command=server.command,
            args=server.args,
            env=child_env,
            cwd=server.cwd,
            server_name=server.name,
            startup_timeout_seconds=server.startup_timeout_seconds,
            env_vars=server.env_vars,
        )
        manager._missing_env_vars = missing_env
        registered.extend(
            manager.load_into_registry(
                registry,
                server_name=server.name,
                allowed_tools=server.allowed_tools,
                category=ToolCategory.MCP,
                default_timeout=default_timeout,
            )
        )
    return registered

"""Filesystem MCP server scaffold delegating to local_agent.tools.filesystem."""

from __future__ import annotations

import json
from typing import Any

from local_agent.config import load_config
from local_agent.memory.storage import ArtifactStore, TaskHistoryStore
from local_agent.tools.base import ToolContext
from local_agent.tools.filesystem import register_filesystem_tools
from local_agent.tools.registry import ToolRegistry


def create_server() -> Any:
    """Create an MCP server exposing the workspace-restricted filesystem tools."""
    from mcp.server.mcpserver import MCPServer  # Lazy import (optional runtime entry)

    config = load_config()
    config.ensure_runtime_dirs()
    registry = ToolRegistry()
    register_filesystem_tools(registry, default_timeout=config.agent.default_tool_timeout)
    history = TaskHistoryStore(config.memory.state_db_path)
    artifacts = ArtifactStore(config.memory.artifacts_dir, history_store=history)

    mcp = MCPServer("local-agent-filesystem")

    def _invoke(tool_name: str, arguments: dict[str, Any]) -> str:
        ctx = ToolContext(
            workspace_root=config.workspace_dir,
            config=config,
            task_id="mcp_fs",
            call_id=f"mcp_{tool_name}",
            artifact_store=artifacts,
        )
        res = registry.execute(tool_name, arguments, ctx)
        return json.dumps(res.model_dump(), ensure_ascii=False)

    @mcp.tool()
    def list_directory(path: str = ".", recursive: bool = False, max_entries: int = 100) -> str:
        """List files and subdirectories inside the configured workspace."""
        return _invoke("list_directory", {"path": path, "recursive": recursive, "max_entries": max_entries})

    @mcp.tool()
    def read_file(path: str, max_chars: int | None = None) -> str:
        """Read UTF-8 text content from a workspace file."""
        payload: dict[str, Any] = {"path": path}
        if max_chars is not None:
            payload["max_chars"] = max_chars
        return _invoke("read_file", payload)

    @mcp.tool()
    def search_files(
        pattern: str, path: str = ".", content_query: str | None = None, max_results: int = 50
    ) -> str:
        """Search files inside the workspace by name or content."""
        payload: dict[str, Any] = {"pattern": pattern, "path": path, "max_results": max_results}
        if content_query is not None:
            payload["content_query"] = content_query
        return _invoke("search_files", payload)

    @mcp.tool()
    def create_directory(path: str) -> str:
        """Create a directory inside the configured workspace."""
        return _invoke("create_directory", {"path": path})

    @mcp.tool()
    def create_file(path: str, content: str, overwrite: bool = False) -> str:
        """Create a UTF-8 file inside the configured workspace."""
        return _invoke("create_file", {"path": path, "content": content, "overwrite": overwrite})

    @mcp.tool()
    def get_file_info(path: str) -> str:
        """Inspect metadata for a workspace path."""
        return _invoke("get_file_info", {"path": path})

    return mcp


if __name__ == "__main__":
    create_server().run()

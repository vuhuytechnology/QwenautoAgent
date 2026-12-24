"""Restricted terminal MCP server scaffold delegating to local_agent.tools.terminal."""

from __future__ import annotations

import json

from local_agent.config import load_config
from local_agent.tools.base import ToolContext
from local_agent.tools.registry import ToolRegistry
from local_agent.tools.terminal import register_terminal_tools


def create_server() -> object:
    """Create an MCP server exposing the allowlisted diagnostic terminal tool."""
    from mcp.server.mcpserver import MCPServer

    config = load_config()
    config.ensure_runtime_dirs()
    registry = ToolRegistry()
    register_terminal_tools(registry, default_timeout=config.agent.default_tool_timeout)

    mcp = MCPServer("local-agent-terminal")

    @mcp.tool()
    def run_restricted_command(action: str) -> str:
        """Run one of the allowlisted diagnostic actions (no arbitrary shell strings)."""
        ctx = ToolContext(
            workspace_root=config.workspace_dir,
            config=config,
            task_id="mcp_terminal",
            call_id="mcp_run_restricted_command",
        )
        res = registry.execute("run_restricted_command", {"action": action}, ctx)
        return json.dumps(res.model_dump(), ensure_ascii=False)

    return mcp


if __name__ == "__main__":
    create_server().run()  # type: ignore[attr-defined]

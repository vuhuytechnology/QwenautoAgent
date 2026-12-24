"""MCP integration layer wrapping external or local stdio MCP servers as unified BaseTools."""

from local_agent.mcp.client import (
    MCPClientManager,
    MCPConfigurationError,
    MCPToolAdapter,
    MCPToolExecutionError,
    register_mcp_tools,
)

__all__ = [
    "MCPClientManager",
    "MCPConfigurationError",
    "MCPToolAdapter",
    "MCPToolExecutionError",
    "register_mcp_tools",
]

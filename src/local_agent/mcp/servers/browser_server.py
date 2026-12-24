"""Browser MCP server scaffold delegating to local_agent.tools.browser."""

from __future__ import annotations

import json
from typing import Any

from local_agent.config import load_config
from local_agent.memory.storage import ArtifactStore, TaskHistoryStore
from local_agent.tools.base import ToolContext
from local_agent.tools.browser import BrowserSessionManager, register_browser_tools
from local_agent.tools.registry import ToolRegistry


def create_server() -> Any:
    """Create an MCP server exposing the Playwright browser tools."""
    from mcp.server.mcpserver import MCPServer

    config = load_config()
    config.ensure_runtime_dirs()
    registry = ToolRegistry()
    register_browser_tools(registry, default_timeout=config.agent.default_tool_timeout)
    history = TaskHistoryStore(config.memory.state_db_path)
    artifacts = ArtifactStore(config.memory.artifacts_dir, history_store=history)
    manager = BrowserSessionManager(
        config.browser, allow_localhost=config.security.allow_localhost_browser
    )

    mcp = MCPServer("local-agent-browser")

    def _invoke(tool_name: str, arguments: dict[str, Any]) -> str:
        ctx = ToolContext(
            workspace_root=config.workspace_dir,
            config=config,
            task_id="mcp_browser",
            call_id=f"mcp_{tool_name}",
            artifact_store=artifacts,
            browser_manager=manager,
        )
        res = registry.execute(tool_name, arguments, ctx)
        return json.dumps(res.model_dump(), ensure_ascii=False)

    @mcp.tool()
    def browser_open(url: str | None = None) -> str:
        """Open a dedicated Chromium browser session."""
        return _invoke("browser_open", {"url": url} if url else {})

    @mcp.tool()
    def browser_navigate(url: str) -> str:
        """Navigate to a permitted http/https URL."""
        return _invoke("browser_navigate", {"url": url})

    @mcp.tool()
    def browser_get_content(max_chars: int | None = None) -> str:
        """Extract visible text from the current page."""
        return _invoke("browser_get_content", {"max_chars": max_chars} if max_chars else {})

    @mcp.tool()
    def browser_get_interactive_elements(max_elements: int | None = None) -> str:
        """List visible interactive elements with stable IDs."""
        return _invoke(
            "browser_get_interactive_elements",
            {"max_elements": max_elements} if max_elements else {},
        )

    @mcp.tool()
    def browser_screenshot(name: str = "page_screenshot.png", full_page: bool = False) -> str:
        """Capture a screenshot artifact."""
        return _invoke("browser_screenshot", {"name": name, "full_page": full_page})

    @mcp.tool()
    def browser_close() -> str:
        """Close the active browser session."""
        return _invoke("browser_close", {})

    return mcp


if __name__ == "__main__":
    create_server().run()

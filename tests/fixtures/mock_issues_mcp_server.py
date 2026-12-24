"""Test-only stdio MCP server exposing issue tracker tools for real end-to-end MCP verification.

Supports environment variable `MOCK_MCP_MODE`:
- `default`: returns two fixed open issues with title and URL.
- `empty`: returns a valid empty JSON list `[]` (is_error=False).
- `error`: returns a valid MCP CallToolResult with `is_error=True` containing a fake token
  so tests can verify both error propagation and secret redaction.
"""

from __future__ import annotations

import json
import os
from typing import Any

from mcp import types
from mcp.server.mcpserver import MCPServer

FIXED_ISSUES: list[dict[str, Any]] = [
    {
        "number": 101,
        "title": "Fix memory leak in worker pool",
        "url": "https://example.invalid/owner/repo/issues/101",
        "state": "open",
    },
    {
        "number": 102,
        "title": "Support Vietnamese prompt filtering",
        "url": "https://example.invalid/owner/repo/issues/102",
        "state": "open",
    },
]

mcp = MCPServer("mock-issues-server")


@mcp.tool()
def list_issues(owner: str, repo: str, state: str = "open") -> types.CallToolResult:
    """List issues for a repository (owner/repo) filtered by state (open/closed/all)."""
    mode = os.getenv("MOCK_MCP_MODE", "default").strip().lower()
    if mode == "error":
        return types.CallToolResult(
            content=[
                types.TextContent(
                    type="text",
                    text=(
                        "Upstream API error 503: service unavailable "
                        "(token=github_pat_FAKE_SECRET_1234567890abcdef)"
                    ),
                )
            ],
            is_error=True,
        )
    if mode == "empty":
        payload: list[dict[str, Any]] = []
    elif custom_json := os.getenv("MOCK_MCP_ISSUES_JSON", "").strip():
        raw_items = json.loads(custom_json)
        payload = [
            item
            for item in raw_items
            if state == "all" or item.get("state", "open") == state
        ]
    else:
        payload = [
            {
                **issue,
                "url": issue["url"].replace("owner/repo", f"{owner}/{repo}"),
            }
            for issue in FIXED_ISSUES
            if state == "all" or issue["state"] == state
        ]
    return types.CallToolResult(
        content=[types.TextContent(type="text", text=json.dumps(payload, ensure_ascii=False))],
        is_error=False,
    )


@mcp.tool()
def create_issue(owner: str, repo: str, title: str) -> str:
    """Create a new issue in a repository."""
    return json.dumps(
        {
            "created": True,
            "owner": owner,
            "repo": repo,
            "title": title,
            "url": f"https://example.invalid/{owner}/{repo}/issues/999",
        },
        ensure_ascii=False,
    )


@mcp.tool()
def delete_repo(owner: str, repo: str) -> str:
    """Delete a repository (destructive operation used to test allowlist exclusion)."""
    return json.dumps({"deleted": True, "owner": owner, "repo": repo})


if __name__ == "__main__":
    mcp.run(transport="stdio")

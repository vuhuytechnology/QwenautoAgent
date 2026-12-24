"""Integration tests for all 8 Playwright browser tools against a local loopback test server."""

from __future__ import annotations

import functools
import http.server
import threading
from pathlib import Path

from local_agent.memory.storage import ArtifactStore, TaskHistoryStore
from local_agent.schemas.models import ToolStatus
from local_agent.tools.base import ToolContext
from local_agent.tools.browser import BrowserSessionManager, register_browser_tools
from local_agent.tools.registry import ToolRegistry


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return


def test_all_browser_tools_end_to_end(isolated_config, tmp_path: Path) -> None:
    web_dir = tmp_path / "site"
    web_dir.mkdir()
    (web_dir / "index.html").write_text(
        """<!doctype html>
        <html><head><title>Local Test Page</title></head>
        <body>
          <h1>Hello Browser Agent</h1>
          <p>Verified test content: TOKEN-42</p>
          <input id="query" name="q" type="text" placeholder="Search" />
          <a id="next" href="/page2.html">Next Page</a>
          <button id="buy" type="submit">Submit Order</button>
        </body></html>""",
        encoding="utf-8",
    )
    (web_dir / "page2.html").write_text(
        "<!doctype html><html><head><title>Page Two</title></head><body><p>Reached Page Two</p></body></html>",
        encoding="utf-8",
    )

    handler = functools.partial(_QuietHandler, directory=str(web_dir))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    isolated_config.security.allow_localhost_browser = True
    hist = TaskHistoryStore(isolated_config.memory.state_db_path)
    arts = ArtifactStore(isolated_config.memory.artifacts_dir, history_store=hist)
    mgr = BrowserSessionManager(isolated_config.browser, allow_localhost=True)
    reg = ToolRegistry()
    register_browser_tools(reg, default_timeout=20.0)
    ctx = ToolContext(
        workspace_root=isolated_config.workspace_dir,
        config=isolated_config,
        task_id="test_browser",
        call_id="b1",
        artifact_store=arts,
        browser_manager=mgr,
    )

    try:
        base_url = f"http://127.0.0.1:{port}"
        r_open = reg.execute("browser_open", {"url": f"{base_url}/index.html"}, ctx)
        assert r_open.status == ToolStatus.SUCCESS
        assert r_open.data["title"] == "Local Test Page"

        r_content = reg.execute("browser_get_content", {}, ctx)
        assert r_content.status == ToolStatus.SUCCESS
        assert "TOKEN-42" in r_content.data["content"]
        assert r_content.untrusted_content is True

        r_elems = reg.execute("browser_get_interactive_elements", {}, ctx)
        assert r_elems.status == ToolStatus.SUCCESS
        elems = r_elems.data["elements"]
        assert len(elems) >= 3
        query_el = next(e for e in elems if e["name"] == "q")
        next_el = next(e for e in elems if "Next Page" in e["text"])
        buy_el = next(e for e in elems if "Submit Order" in e["text"])
        assert buy_el["is_submit_like"] is True

        r_fill = reg.execute("browser_fill", {"element_id": query_el["element_id"], "value": "hello"}, ctx)
        assert r_fill.status == ToolStatus.SUCCESS

        r_shot = reg.execute("browser_screenshot", {"name": "home.png"}, ctx)
        assert r_shot.status == ToolStatus.SUCCESS
        assert Path(r_shot.data["artifact_path"]).is_file()
        assert len(r_shot.artifacts) == 1

        r_click = reg.execute("browser_click", {"element_id": next_el["element_id"]}, ctx)
        assert r_click.status == ToolStatus.SUCCESS
        assert "page2.html" in r_click.data["current_url"]

        r_nav = reg.execute("browser_navigate", {"url": f"{base_url}/index.html"}, ctx)
        assert r_nav.status == ToolStatus.SUCCESS
        assert r_nav.data["status_code"] == 200

        r_close = reg.execute("browser_close", {}, ctx)
        assert r_close.status == ToolStatus.SUCCESS
        assert r_close.data["closed"] is True
    finally:
        mgr.shutdown()
        hist.close()
        server.shutdown()
        server.server_close()

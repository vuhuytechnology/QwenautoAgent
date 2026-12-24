"""Unit tests for all 6 workspace-restricted filesystem tools."""

from __future__ import annotations

from local_agent.memory.storage import ArtifactStore, TaskHistoryStore
from local_agent.schemas.models import ToolStatus
from local_agent.tools.base import ToolContext
from local_agent.tools.filesystem import register_filesystem_tools
from local_agent.tools.registry import ToolRegistry


def _make_ctx_and_registry(isolated_config):
    reg = ToolRegistry()
    register_filesystem_tools(reg, default_timeout=10.0)
    hist = TaskHistoryStore(isolated_config.memory.state_db_path)
    arts = ArtifactStore(isolated_config.memory.artifacts_dir, history_store=hist)
    ctx = ToolContext(
        workspace_root=isolated_config.workspace_dir,
        config=isolated_config,
        task_id="test_fs",
        call_id="c1",
        artifact_store=arts,
    )
    return reg, ctx, hist


def test_filesystem_crud_and_verification(isolated_config) -> None:
    reg, ctx, hist = _make_ctx_and_registry(isolated_config)
    try:
        r_dir = reg.execute("create_directory", {"path": "docs"}, ctx)
        assert r_dir.status == ToolStatus.SUCCESS
        assert r_dir.data["verified_exists"] is True

        r_create = reg.execute(
            "create_file",
            {"path": "docs/notes.md", "content": "Hello local agent 123"},
            ctx,
        )
        assert r_create.status == ToolStatus.SUCCESS
        assert r_create.data["verified_exists"] is True
        assert r_create.data["bytes_written"] == len(b"Hello local agent 123")
        assert len(r_create.artifacts) == 1

        # Prevent accidental overwrite
        r_dup = reg.execute(
            "create_file",
            {"path": "docs/notes.md", "content": "overwrite", "overwrite": False},
            ctx,
        )
        assert r_dup.status == ToolStatus.ERROR
        assert r_dup.error_category == "already_exists"

        r_list = reg.execute("list_directory", {"path": ".", "recursive": True}, ctx)
        assert r_list.status == ToolStatus.SUCCESS
        rels = [e["relative_path"] for e in r_list.data["entries"]]
        assert "docs" in rels and "docs/notes.md" in rels

        r_read = reg.execute("read_file", {"path": "docs/notes.md"}, ctx)
        assert r_read.status == ToolStatus.SUCCESS
        assert "Hello local agent 123" in r_read.data["content"]
        assert r_read.untrusted_content is True

        r_search = reg.execute(
            "search_files", {"pattern": "*.md", "content_query": "local agent"}, ctx
        )
        assert r_search.status == ToolStatus.SUCCESS
        assert r_search.data["total_matches"] == 1

        r_info = reg.execute("get_file_info", {"path": "docs/notes.md"}, ctx)
        assert r_info.status == ToolStatus.SUCCESS
        assert r_info.data["exists"] is True
        assert r_info.data["entry_type"] == "file"
    finally:
        hist.close()


def test_filesystem_blocks_traversal_and_sensitive(isolated_config) -> None:
    (isolated_config.workspace_dir / ".env").write_text("SECRET=abc", encoding="utf-8")
    reg, ctx, hist = _make_ctx_and_registry(isolated_config)
    try:
        r_esc = reg.execute("read_file", {"path": "../../Windows/win.ini"}, ctx)
        assert r_esc.status == ToolStatus.DENIED

        r_env = reg.execute("read_file", {"path": ".env"}, ctx)
        assert r_env.status == ToolStatus.DENIED
    finally:
        hist.close()

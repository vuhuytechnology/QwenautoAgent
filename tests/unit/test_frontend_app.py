"""Unit tests for Streamlit frontend helper utilities and AppTest smoke verification."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from streamlit.testing.v1 import AppTest

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from frontend.helpers import (  # noqa: E402
    discover_mcp_configs,
    format_tool_rows,
    list_workspace_files,
    load_session_turns,
    safe_save_upload,
)

from local_agent.agent.graph import build_default_registry  # noqa: E402
from local_agent.memory.storage import TaskHistoryStore  # noqa: E402
from local_agent.security.validators import ValidationError  # noqa: E402


def test_frontend_helpers_workspace_security_and_formatting(isolated_config, tmp_path: Path) -> None:
    ws = isolated_config.workspace_dir
    saved = safe_save_upload(ws, "hello.md", b"# Hi", isolated_config.security.sensitive_file_patterns)
    assert saved.is_file() and saved.read_text(encoding="utf-8") == "# Hi"

    # Sensitive file and path traversal blocked
    with pytest.raises(ValidationError):
        safe_save_upload(ws, ".env", b"TOKEN=abc", isolated_config.security.sensitive_file_patterns)
    with pytest.raises(ValidationError):
        safe_save_upload(ws, "../escape.txt", b"bad", isolated_config.security.sensitive_file_patterns)

    # Sensitive files omitted from listing
    (ws / ".env.local").write_text("SECRET=1", encoding="utf-8")
    listed = list_workspace_files(ws, isolated_config.security.sensitive_file_patterns)
    assert [item["rel_path"] for item in listed] == ["hello.md"]

    # Tool rows formatting
    reg = build_default_registry(isolated_config)
    rows = format_tool_rows(reg)
    assert len(rows) == 20
    assert all({"name", "source", "category", "risk", "permissions"}.issubset(r) for r in rows)

    # MCP config discovery
    mcp_files = discover_mcp_configs(isolated_config.project_root)
    assert any(p.name == "mcp.yaml" for p in mcp_files)

    # Session turn loading redacts tokens
    store = TaskHistoryStore(tmp_path / "ui_hist.db")
    try:
        store.upsert_task(
            task_id="t1",
            session_id="s_ui",
            user_input="Read token",
            status="FAILED",
            iteration_count=1,
            final_response="Error token=github_pat_FAKE_SECRET_1234567890abcdef",
        )
        turns = load_session_turns(store, "s_ui")
        assert len(turns) == 1
        assert "FAKE_SECRET" not in turns[0]["final_response"]
    finally:
        store.close()


def test_streamlit_app_renders_without_exception(isolated_config, monkeypatch: pytest.MonkeyPatch) -> None:
    app_file = isolated_config.project_root / "frontend" / "app.py"
    reg = build_default_registry(isolated_config)
    store = TaskHistoryStore(isolated_config.memory.state_db_path)

    class _DummyRunner:
        def __init__(self) -> None:
            self.config = isolated_config
            self.tool_registry = reg
            self.history_store = store

        def run(self, prompt: str, *, session_id: str | None = None) -> dict:
            return {
                "session_id": session_id or "ui_test",
                "task_id": "t_ui_1",
                "task_status": "COMPLETED",
                "iteration_count": 1,
                "final_response": "OK from dummy runner",
                "task_plan": [],
                "tool_results": [],
                "generated_artifacts": [],
                "pending_interrupt": None,
            }

        def get_state(self, session_id: str) -> dict:
            return {"pending_interrupt": None}

        def close(self) -> None:
            return None

    import frontend.helpers as helpers

    monkeypatch.setattr(
        helpers,
        "collect_system_health",
        lambda cfg: {
            "model": "qwen3.5:4b",
            "ollama_reachable": True,
            "model_available": True,
            "ollama_detail": {},
            "playwright_ready": True,
            "playwright_path": "mock",
            "mcp_enabled": False,
            "mcp_servers": [],
            "emergency_stop_active": False,
        },
    )

    at = AppTest.from_file(str(app_file), default_timeout=15)
    at.session_state["agent_runner"] = _DummyRunner()
    at.session_state["runner_mcp_key"] = str(isolated_config.project_root / "configs" / "mcp.yaml")
    at.session_state["mcp_config_choice"] = str(isolated_config.project_root / "configs" / "mcp.yaml")
    at.session_state["health_cache"] = helpers.collect_system_health(isolated_config)
    at.run()
    try:
        assert len(at.exception) == 0, f"Streamlit raised exceptions: {at.exception}"
        assert any("Local Autonomous Computer Agent" in t.value for t in at.title)
        assert len(at.tabs) == 4
        _ = SimpleNamespace()
    finally:
        store.close()

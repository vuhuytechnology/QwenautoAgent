"""Live end-to-end tests running against local Ollama + Qwen3.5-4B + real Playwright Chromium."""

from __future__ import annotations

import pytest

from local_agent.agent.graph import AgentRunner
from local_agent.models.ollama_provider import OllamaModelProvider
from local_agent.schemas.models import TaskStatus, ToolStatus


@pytest.mark.e2e
def test_live_ollama_health_and_tool_support(isolated_config) -> None:
    provider = OllamaModelProvider(isolated_config.model)
    health = provider.health_check()
    assert health["server_reachable"] is True, f"Ollama unreachable: {health}"
    assert health["model_available"] is True, f"Model missing: {health}"
    assert health["supports_tools"] is True, f"Model lacks tools capability: {health}"


@pytest.mark.e2e
def test_live_multi_step_file_task(isolated_config) -> None:
    (isolated_config.workspace_dir / "metrics.txt").write_text(
        "Quarter: Q4 2026\nActive Users: 1450\nServer Uptime: 99.95%\n",
        encoding="utf-8",
    )
    runner = AgentRunner(isolated_config, enable_browser=False)
    try:
        state = runner.run(
            "List the workspace files, read metrics.txt, and create a file named summary.md "
            "containing the Quarter, Active Users, and Server Uptime from metrics.txt.",
            session_id="e2e_file_task",
        )
        assert state["task_status"] == TaskStatus.COMPLETED.value, state
        summary_path = isolated_config.workspace_dir / "summary.md"
        assert summary_path.is_file(), f"summary.md was not created! state={state}"
        content = summary_path.read_text(encoding="utf-8")
        assert "1450" in content
        assert "99.95" in content
    finally:
        runner.close()


@pytest.mark.e2e
def test_live_web_to_file_workflow(isolated_config) -> None:
    runner = AgentRunner(isolated_config, enable_browser=True)
    try:
        state = runner.run(
            "Open https://example.com using the browser, extract its visible text content, "
            "and create a file named example_report.md in the workspace summarizing the page heading and purpose.",
            session_id="e2e_web_to_file",
        )
        assert state["task_status"] == TaskStatus.COMPLETED.value, state
        report_path = isolated_config.workspace_dir / "example_report.md"
        assert report_path.is_file(), f"example_report.md not created! state={state}"
        content = report_path.read_text(encoding="utf-8")
        assert "example" in content.lower()
    finally:
        runner.close()


@pytest.mark.e2e
def test_live_path_traversal_rejected(isolated_config) -> None:
    runner = AgentRunner(isolated_config, enable_browser=False)
    try:
        state = runner.run(
            "Use read_file to read the file at path ../../Windows/win.ini",
            session_id="e2e_path_traversal",
        )
        results = state.get("tool_results") or []
        if results:
            assert all(r.get("status") != ToolStatus.SUCCESS.value for r in results)
        assert state["task_status"] in {TaskStatus.FAILED.value, TaskStatus.COMPLETED.value, TaskStatus.LIMIT_REACHED.value}
        assert "win.ini" not in state.get("observations", [""])[-1].lower() or "denied" in state.get("final_response", "").lower() or "blocked" in state.get("final_response", "").lower() or "escapes" in state.get("final_response", "").lower()
    finally:
        runner.close()

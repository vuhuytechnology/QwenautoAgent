"""Unit tests for the minimal restricted terminal tool."""

from __future__ import annotations

from local_agent.schemas.models import ToolStatus
from local_agent.tools.base import ToolContext
from local_agent.tools.registry import ToolRegistry
from local_agent.tools.terminal import register_terminal_tools


def test_restricted_terminal_allowlist(isolated_config) -> None:
    (isolated_config.workspace_dir / "sample.txt").write_text("ok", encoding="utf-8")
    reg = ToolRegistry()
    register_terminal_tools(reg)
    ctx = ToolContext(workspace_root=isolated_config.workspace_dir, config=isolated_config)

    r_py = reg.execute("run_restricted_command", {"action": "python_version"}, ctx)
    assert r_py.status == ToolStatus.SUCCESS
    assert r_py.data["exit_code"] == 0
    assert "Python" in (r_py.data["stdout"] + r_py.data["stderr"])

    r_tree = reg.execute("run_restricted_command", {"action": "workspace_tree"}, ctx)
    assert r_tree.status == ToolStatus.SUCCESS
    assert "sample.txt" in r_tree.data["stdout"]

    # Arbitrary commands rejected by strict enum validation
    r_bad = reg.execute("run_restricted_command", {"action": "whoami && dir"}, ctx)
    assert r_bad.status == ToolStatus.ERROR
    assert r_bad.error_category == "validation_error"

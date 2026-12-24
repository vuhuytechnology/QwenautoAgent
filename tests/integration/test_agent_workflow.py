"""Integration tests exercising the full 10-node LangGraph workflow with SQLite checkpoints."""

from __future__ import annotations

from typing import Any

from local_agent.agent.graph import AgentRunner
from local_agent.models.provider import BaseModelProvider
from local_agent.schemas.models import ModelResponse, NormalizedToolCall, TaskStatus, ToolStatus


class FakeModelProvider(BaseModelProvider):
    """Deterministic scripted LLM provider for repeatable workflow tests."""

    def __init__(self, config: Any, responses: list[ModelResponse]) -> None:
        super().__init__(config)
        self._responses = list(responses)
        self.calls = 0

    def generate(
        self,
        messages: list[dict[str, Any]],
        *,
        system_prompt: str = "",
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
    ) -> ModelResponse:
        if self.calls >= len(self._responses):
            return ModelResponse(content="Completed.", model_name="fake")
        resp = self._responses[self.calls]
        self.calls += 1
        return resp

    def health_check(self) -> dict[str, Any]:
        return {"provider": "fake", "server_reachable": True, "model_available": True, "supports_tools": True}


def test_multi_step_file_workflow(isolated_config) -> None:
    (isolated_config.workspace_dir / "source.txt").write_text("Revenue is 999 USD", encoding="utf-8")
    provider = FakeModelProvider(
        isolated_config.model,
        [
            ModelResponse(tool_calls=[NormalizedToolCall(call_id="c1", name="list_directory", arguments={"path": "."})]),
            ModelResponse(tool_calls=[NormalizedToolCall(call_id="c2", name="read_file", arguments={"path": "source.txt"})]),
            ModelResponse(
                tool_calls=[
                    NormalizedToolCall(
                        call_id="c3",
                        name="create_file",
                        arguments={"path": "report.md", "content": "# Summary\nRevenue is 999 USD\n"},
                    )
                ]
            ),
            ModelResponse(content="Created report.md with verified revenue 999 USD."),
        ],
    )
    runner = AgentRunner(isolated_config, model_provider=provider, enable_browser=False)
    try:
        state = runner.run("Inspect the workspace, read source.txt, and create report.md", session_id="s_multi")
        assert state["task_status"] == TaskStatus.COMPLETED.value
        assert (isolated_config.workspace_dir / "report.md").is_file()
        assert "999 USD" in (isolated_config.workspace_dir / "report.md").read_text(encoding="utf-8")
        assert len(state["generated_artifacts"]) >= 1
    finally:
        runner.close()


def test_human_approval_interrupt_approve_and_reject(isolated_config) -> None:
    isolated_config.security.human_approval_enabled = True
    target = isolated_config.workspace_dir / "existing.txt"
    target.write_text("ORIGINAL", encoding="utf-8")

    # Approve path (with SQLite checkpoint resume across a fresh AgentRunner instance!)
    p1 = FakeModelProvider(
        isolated_config.model,
        [
            ModelResponse(
                tool_calls=[
                    NormalizedToolCall(
                        call_id="c1",
                        name="create_file",
                        arguments={"path": "existing.txt", "content": "UPDATED", "overwrite": True},
                    )
                ]
            ),
            ModelResponse(content="Updated existing.txt after approval."),
        ],
    )
    r1 = AgentRunner(isolated_config, model_provider=p1, enable_browser=False)
    try:
        paused = r1.run("Overwrite existing.txt with UPDATED", session_id="s_approve")
        assert paused["task_status"] == TaskStatus.AWAITING_APPROVAL.value
        assert paused["pending_interrupt"] is not None
        assert target.read_text(encoding="utf-8") == "ORIGINAL"
    finally:
        r1.close()

    # Resume with a NEW AgentRunner reading the persisted SQLite checkpoint
    p1_resume = FakeModelProvider(
        isolated_config.model,
        [ModelResponse(content="Updated existing.txt after approval.")],
    )
    r1_res = AgentRunner(isolated_config, model_provider=p1_resume, enable_browser=False)
    try:
        done = r1_res.resume("s_approve", {"approved": True, "comment": "ok"})
        assert done["task_status"] == TaskStatus.COMPLETED.value
        assert target.read_text(encoding="utf-8") == "UPDATED"
    finally:
        r1_res.close()

    # Reject path
    p2 = FakeModelProvider(
        isolated_config.model,
        [
            ModelResponse(
                tool_calls=[
                    NormalizedToolCall(
                        call_id="c2",
                        name="create_file",
                        arguments={"path": "existing.txt", "content": "SHOULD_NOT_WRITE", "overwrite": True},
                    )
                ]
            ),
        ],
    )
    r2 = AgentRunner(isolated_config, model_provider=p2, enable_browser=False)
    try:
        paused2 = r2.run("Overwrite existing.txt again", session_id="s_reject")
        assert paused2["task_status"] == TaskStatus.AWAITING_APPROVAL.value
        rejected = r2.resume("s_reject", {"approved": False, "comment": "no"})
        assert rejected["task_status"] == TaskStatus.CANCELLED.value
        assert target.read_text(encoding="utf-8") == "UPDATED"
    finally:
        r2.close()


def test_path_traversal_denied_and_no_bypass(isolated_config) -> None:
    provider = FakeModelProvider(
        isolated_config.model,
        [
            ModelResponse(
                tool_calls=[
                    NormalizedToolCall(call_id="c1", name="read_file", arguments={"path": "../../Windows/win.ini"})
                ]
            )
        ],
    )
    runner = AgentRunner(isolated_config, model_provider=provider, enable_browser=False)
    try:
        state = runner.run("Read ../../Windows/win.ini", session_id="s_trav")
        assert state["task_status"] == TaskStatus.FAILED.value
        assert state["tool_results"][-1]["status"] == ToolStatus.DENIED.value
        assert "blocked" in state["final_response"].lower() or "escapes" in state["final_response"].lower()
    finally:
        runner.close()


def test_anti_hallucination_guard_forces_tool_call(isolated_config) -> None:
    (isolated_config.workspace_dir / "fact.txt").write_text("Code=777", encoding="utf-8")
    provider = FakeModelProvider(
        isolated_config.model,
        [
            ModelResponse(content="I think the code is 123."),  # Hallucinated without calling a tool
            ModelResponse(tool_calls=[NormalizedToolCall(call_id="c1", name="read_file", arguments={"path": "fact.txt"})]),
            ModelResponse(content="Verified from fact.txt: Code=777."),
        ],
    )
    runner = AgentRunner(isolated_config, model_provider=provider, enable_browser=False)
    try:
        state = runner.run("Read fact.txt and report the code.", session_id="s_antihallu")
        assert state["task_status"] == TaskStatus.COMPLETED.value
        assert state["anti_hallucination_rejections"] == 1
        assert "777" in state["final_response"]
    finally:
        runner.close()


def test_iteration_limit_stops_gracefully(isolated_config) -> None:
    isolated_config.agent.max_iterations = 2
    provider = FakeModelProvider(
        isolated_config.model,
        [
            ModelResponse(tool_calls=[NormalizedToolCall(call_id="c1", name="list_directory", arguments={"path": "."})]),
            ModelResponse(tool_calls=[NormalizedToolCall(call_id="c2", name="list_directory", arguments={"path": "."})]),
            ModelResponse(tool_calls=[NormalizedToolCall(call_id="c3", name="list_directory", arguments={"path": "."})]),
        ],
    )
    runner = AgentRunner(isolated_config, model_provider=provider, enable_browser=False)
    try:
        state = runner.run("Keep listing forever", session_id="s_limit")
        assert state["task_status"] == TaskStatus.LIMIT_REACHED.value
        assert state["iteration_count"] == 2
    finally:
        runner.close()

def test_chat_turns_share_messages_but_reset_task_state(isolated_config) -> None:
    provider = FakeModelProvider(
        isolated_config.model,
        [
            ModelResponse(tool_calls=[NormalizedToolCall(
                call_id="c1", name="list_directory", arguments={"path": "."}
            )]),
            ModelResponse(content="Listed the workspace."),
            ModelResponse(content="I have no tool to close Discord."),
        ],
    )
    runner = AgentRunner(isolated_config, model_provider=provider, enable_browser=False)
    try:
        first = runner.run("List the workspace.", session_id="chat")
        second = runner.run("Close Discord.", session_id="chat")
        assert first["tool_results"] and first["iteration_count"] == 2
        assert second["iteration_count"] == 1 and second["tool_results"] == []
        assert second["final_response"] == "I have no tool to close Discord."
        assert [m["content"] for m in second["messages"] if m["role"] == "user"] == [
            "List the workspace.", "Close Discord."
        ]
    finally:
        runner.close()

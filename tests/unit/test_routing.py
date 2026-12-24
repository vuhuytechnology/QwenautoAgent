"""Unit tests for deterministic LangGraph routing functions."""

from __future__ import annotations

from local_agent.agent.routing import (
    route_after_error_handler,
    route_after_human_approval,
    route_after_input,
    route_after_permission_guard,
    route_after_result_validator,
    route_after_tool_selector,
)
from local_agent.schemas.models import ApprovalStatus, TaskStatus


def test_routing_edges() -> None:
    assert route_after_input({"task_status": TaskStatus.PLANNING.value}) == "planner"
    assert route_after_input({"task_status": TaskStatus.EMERGENCY_STOPPED.value}) == "final_response"

    assert route_after_tool_selector({"pending_tool_call": {"tool_name": "read_file"}}) == "permission_guard"
    assert route_after_tool_selector({"task_status": TaskStatus.LIMIT_REACHED.value}) == "final_response"
    assert route_after_tool_selector({"task_status": TaskStatus.RUNNING.value}) == "result_validator"

    assert route_after_permission_guard({"permission_decision": {"decision": "allow"}}) == "tool_executor"
    assert route_after_permission_guard({"permission_decision": {"decision": "require_approval"}}) == "human_approval"
    assert route_after_permission_guard({"permission_decision": {"decision": "deny"}}) == "error_handler"

    assert route_after_human_approval({"approval_status": ApprovalStatus.APPROVED.value}) == "tool_executor"
    assert route_after_human_approval({"approval_status": ApprovalStatus.REJECTED.value}) == "final_response"
    assert route_after_human_approval({"approval_status": ApprovalStatus.REJECTED.value, "needs_replan": True}) == "planner"

    assert route_after_result_validator({"task_status": TaskStatus.COMPLETED.value}) == "final_response"
    assert route_after_result_validator({"task_status": TaskStatus.RUNNING.value}) == "context_manager"

    assert route_after_error_handler({"task_status": TaskStatus.LIMIT_REACHED.value}) == "final_response"
    assert route_after_error_handler({"task_status": TaskStatus.RUNNING.value}) == "context_manager"

"""Pure deterministic conditional edge routing functions for the LangGraph workflow."""

from __future__ import annotations

from typing import Literal

from local_agent.agent.state import AgentState
from local_agent.schemas.models import ApprovalStatus, TaskStatus, ToolStatus


def route_after_input(state: AgentState) -> Literal["planner", "final_response"]:
    status = state.get("task_status")
    if status in {
        TaskStatus.EMERGENCY_STOPPED.value,
        TaskStatus.FAILED.value,
        TaskStatus.CANCELLED.value,
    }:
        return "final_response"
    return "planner"


def route_after_tool_selector(
    state: AgentState,
) -> Literal["permission_guard", "result_validator", "error_handler", "final_response"]:
    status = state.get("task_status")
    if status in {
        TaskStatus.EMERGENCY_STOPPED.value,
        TaskStatus.LIMIT_REACHED.value,
        TaskStatus.FAILED.value,
        TaskStatus.CANCELLED.value,
    }:
        return "final_response"
    if state.get("pending_tool_call"):
        return "permission_guard"
    if status == TaskStatus.RUNNING.value and state.get("last_error_recoverable"):
        return "error_handler"
    return "result_validator"


def route_after_permission_guard(
    state: AgentState,
) -> Literal["human_approval", "tool_executor", "error_handler", "final_response"]:
    status = state.get("task_status")
    if status == TaskStatus.EMERGENCY_STOPPED.value:
        return "final_response"
    decision = (state.get("permission_decision") or {}).get("decision", "deny")
    if decision == "allow":
        return "tool_executor"
    if decision == "require_approval":
        return "human_approval"
    return "error_handler"


def route_after_human_approval(
    state: AgentState,
) -> Literal["tool_executor", "planner", "final_response"]:
    approval = state.get("approval_status")
    if approval == ApprovalStatus.APPROVED.value:
        return "tool_executor"
    if state.get("needs_replan"):
        return "planner"
    return "final_response"


def route_after_result_validator(
    state: AgentState,
) -> Literal["context_manager", "error_handler", "final_response"]:
    status = state.get("task_status")
    if status in {
        TaskStatus.COMPLETED.value,
        TaskStatus.FAILED.value,
        TaskStatus.LIMIT_REACHED.value,
        TaskStatus.CANCELLED.value,
        TaskStatus.EMERGENCY_STOPPED.value,
    }:
        return "final_response"

    results = state.get("tool_results") or []
    messages = state.get("messages") or []
    last_msg_is_tool = bool(messages) and messages[-1].get("role") == "tool"
    if results and results[-1].get("status") != ToolStatus.SUCCESS.value and (
        state.get("last_error_recoverable") or last_msg_is_tool
    ):
        return "error_handler"

    return "context_manager"


def route_after_error_handler(
    state: AgentState,
) -> Literal["context_manager", "final_response"]:
    status = state.get("task_status")
    if status in {
        TaskStatus.FAILED.value,
        TaskStatus.LIMIT_REACHED.value,
        TaskStatus.CANCELLED.value,
        TaskStatus.EMERGENCY_STOPPED.value,
    }:
        return "final_response"
    return "context_manager"

"""Node 6: Human Approval - pauses execution using LangGraph interrupt() until resumed."""

from __future__ import annotations

from typing import Any

from langgraph.types import interrupt

from local_agent.agent.state import AgentState
from local_agent.schemas.models import (
    ApprovalStatus,
    PermissionDecision,
    TaskStatus,
    ToolCallRequest,
    ToolExecutionResult,
    ToolStatus,
)
from local_agent.security.approval import ApprovalManager


def make_human_approval_node(deps: Any) -> Any:
    def human_approval_node(state: AgentState) -> dict[str, Any]:
        pending = state.get("pending_tool_call") or {}
        decision_raw = state.get("permission_decision") or {}
        call_req = ToolCallRequest(**pending)
        decision = PermissionDecision(**decision_raw)
        approval_req = ApprovalManager.build_request(call_req, decision)

        # IMPORTANT: No side effects before interrupt(), because LangGraph re-runs
        # this node from the top when resumed with Command(resume=...).
        raw_reply = interrupt(approval_req.model_dump(mode="json"))
        parsed = ApprovalManager.parse_response(raw_reply)

        if parsed.approved:
            deps.audit_logger.log_event(
                session_id=state.get("session_id", ""),
                task_id=state.get("task_id", ""),
                node="human_approval",
                selected_tool=call_req.tool_name,
                status="APPROVED",
                details=parsed.comment,
            )
            return {
                "approval_status": ApprovalStatus.APPROVED.value,
                "task_status": TaskStatus.RUNNING.value,
                "approval_reason": "",
            }

        reason = parsed.comment or "Human rejected the pending sensitive action."
        cancelled = ToolExecutionResult(
            call_id=call_req.call_id,
            tool_name=call_req.tool_name,
            status=ToolStatus.CANCELLED,
            error_message=reason,
            error_category="approval_rejected",
        )
        deps.audit_logger.log_event(
            session_id=state.get("session_id", ""),
            task_id=state.get("task_id", ""),
            node="human_approval",
            selected_tool=call_req.tool_name,
            status="REJECTED",
            details=reason,
        )
        final_msg = f"Action '{call_req.tool_name}' was rejected by human approval: {reason}"
        if call_req.tool_name == "download_official_application":
            target_app = str(call_req.arguments.get("app_name", "app"))
            final_msg = (
                f"Đã hủy tải ứng dụng '{target_app}' theo yêu cầu của bạn. "
                f"({final_msg})"
            )
        return {
            "approval_status": ApprovalStatus.REJECTED.value,
            "approval_reason": reason,
            "pending_tool_call": None,
            "tool_results": [cancelled.model_dump(mode="json")],
            "observations": [f"Human rejected `{call_req.tool_name}`: {reason}"],
            "messages": [
                {
                    "role": "tool",
                    "tool_call_id": call_req.call_id,
                    "name": call_req.tool_name,
                    "content": f"CANCELLED: User rejected this action ({reason}).",
                }
            ],
            "task_status": TaskStatus.CANCELLED.value,
            "needs_replan": False,
            "final_response": final_msg,
        }

    return human_approval_node

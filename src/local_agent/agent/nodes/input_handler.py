"""Node 1: Input Handler - validates input, assigns IDs, checks emergency stop."""

from __future__ import annotations

import uuid
from typing import Any

from langgraph.types import Overwrite

from local_agent.agent.state import AgentState
from local_agent.schemas.models import ApprovalStatus, TaskStatus


def make_input_handler_node(deps: Any) -> Any:
    def input_handler_node(state: AgentState) -> dict[str, Any]:
        session_id = state.get("session_id") or f"sess_{uuid.uuid4().hex[:10]}"
        task_id = state.get("task_id") or f"task_{uuid.uuid4().hex[:10]}"
        user_input = (state.get("user_input") or "").strip()

        # A checkpoint holds the conversation across turns. Execution state belongs
        # to one task, including on early exits for empty input or emergency stop.
        turn = {
            "messages": [{"role": "user", "content": user_input}],
            "task_plan": [],
            "current_step": 0,
            "available_tools": [],
            "pending_tool_call": None,
            "tool_results": Overwrite([]),
            "observations": Overwrite([]),
            "execution_errors": Overwrite([]),
            "generated_artifacts": Overwrite([]),
            "executed_idempotency_keys": Overwrite([]),
            "iteration_count": 0,
            "retry_count": 0,
            "approval_status": ApprovalStatus.NOT_REQUIRED.value,
            "active_categories": [],
            "context_budget": {},
            "permission_decision": None,
            "approval_reason": "",
            "final_response": "",
            "last_assistant_content": "",
            "last_error_recoverable": False,
            "needs_replan": False,
            "anti_hallucination_rejections": 0,
        }

        if deps.permission_engine.is_emergency_stopped():
            msg = "Emergency stop is active. Task execution aborted before starting."
            deps.audit_logger.log_event(
                session_id=session_id,
                task_id=task_id,
                node="input_handler",
                status="EMERGENCY_STOPPED",
                details=msg,
            )
            return {
                **turn,
                "session_id": session_id,
                "task_id": task_id,
                "task_status": TaskStatus.EMERGENCY_STOPPED.value,
                "final_response": msg,
            }

        if not user_input:
            msg = "Empty instruction provided. Please specify a task."
            return {
                **turn,
                "session_id": session_id,
                "task_id": task_id,
                "task_status": TaskStatus.FAILED.value,
                "final_response": msg,
            }

        all_tools = deps.tool_registry.list_tools()
        categories = [
            c.value
            for c in deps.context_manager.classify_categories(user_input, all_tools=all_tools)
        ]
        if deps.history_store is not None:
            deps.history_store.upsert_task(
                task_id=task_id,
                session_id=session_id,
                user_input=user_input,
                status=TaskStatus.PLANNING.value,
                iteration_count=0,
            )

        deps.audit_logger.log_event(
            session_id=session_id,
            task_id=task_id,
            node="input_handler",
            status="OK",
            details=f"categories={categories}",
        )

        return {
            **turn,
            "session_id": session_id,
            "task_id": task_id,
            "user_input": user_input,
            "active_categories": categories,
            "task_status": TaskStatus.PLANNING.value,
        }

    return input_handler_node

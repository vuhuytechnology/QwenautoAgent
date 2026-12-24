"""Node 9: Error Handler - enforces retry limits and injects targeted recovery hints."""

from __future__ import annotations

from typing import Any

from local_agent.agent.nodes.result_validator import mark_plan_failure
from local_agent.agent.state import AgentState
from local_agent.schemas.models import TaskStatus


def make_error_handler_node(deps: Any) -> Any:
    def error_handler_node(state: AgentState) -> dict[str, Any]:
        session_id = state.get("session_id", "")
        task_id = state.get("task_id", "")
        retries = int(state.get("retry_count", 0)) + 1
        max_retries = deps.config.agent.max_retries
        errors = state.get("execution_errors") or []
        last_err = errors[-1] if errors else {"error_category": "unknown", "message": "Unknown error"}
        recoverable = bool(state.get("last_error_recoverable", False)) and bool(
            last_err.get("recoverable", True)
        )

        if not recoverable:
            updated_plan, summary = mark_plan_failure(
                state.get("task_plan") or [], int(state.get("current_step", 0))
            )
            msg = (
                f"Operation blocked or non-recoverable ({last_err.get('error_category')}): "
                f"{last_err.get('message')}"
            )
            if summary:
                msg = f"{msg}\n{summary}"
            deps.audit_logger.log_event(
                session_id=session_id,
                task_id=task_id,
                node="error_handler",
                status="NON_RECOVERABLE",
                error_category=str(last_err.get("error_category")),
                retry_count=retries,
                details=msg,
            )
            return {
                "task_plan": updated_plan,
                "retry_count": retries,
                "task_status": TaskStatus.FAILED.value,
                "final_response": msg,
            }

        if retries >= max_retries:
            updated_plan, summary = mark_plan_failure(
                state.get("task_plan") or [], int(state.get("current_step", 0))
            )
            msg = (
                f"Retry budget exhausted ({retries}/{max_retries}) after error "
                f"[{last_err.get('error_category')}]: {last_err.get('message')}"
            )
            if summary:
                msg = f"{msg}\n{summary}"
            deps.audit_logger.log_event(
                session_id=session_id,
                task_id=task_id,
                node="error_handler",
                status="RETRY_EXHAUSTED",
                error_category=str(last_err.get("error_category")),
                retry_count=retries,
                details=msg,
            )
            return {
                "task_plan": updated_plan,
                "retry_count": retries,
                "task_status": TaskStatus.LIMIT_REACHED.value,
                "final_response": msg,
            }

        recovery_prompt = deps.load_prompt("error_recovery_prompt.md").strip()
        hint = (
            f"Recovery attempt {retries}/{max_retries}. "
            f"Last error [{last_err.get('error_category')}]: {last_err.get('message')}\n"
            f"{recovery_prompt}"
        )
        deps.audit_logger.log_event(
            session_id=session_id,
            task_id=task_id,
            node="error_handler",
            status="RETRY_SCHEDULED",
            error_category=str(last_err.get("error_category")),
            retry_count=retries,
        )
        return {
            "retry_count": retries,
            "task_status": TaskStatus.RUNNING.value,
            "last_error_recoverable": False,
            "messages": [{"role": "user", "content": hint}],
        }

    return error_handler_node

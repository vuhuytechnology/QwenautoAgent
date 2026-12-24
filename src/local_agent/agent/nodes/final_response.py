"""Node 10: Final Response Generator - produces grounded, verified summaries without hallucination."""

from __future__ import annotations

from typing import Any

from local_agent.agent.state import AgentState
from local_agent.schemas.models import TaskStatus, ToolStatus


def make_final_response_node(deps: Any) -> Any:
    def final_response_node(state: AgentState) -> dict[str, Any]:
        session_id = state.get("session_id", "")
        task_id = state.get("task_id", "")
        status = state.get("task_status", TaskStatus.COMPLETED.value)
        results = state.get("tool_results") or []
        artifacts = state.get("generated_artifacts") or []
        errors = state.get("execution_errors") or []
        existing_final = (state.get("final_response") or "").strip()
        last_assistant = (state.get("last_assistant_content") or "").strip()

        verified_calls = [r for r in results if r.get("status") == ToolStatus.SUCCESS.value]

        if status != TaskStatus.COMPLETED.value:
            # Deterministic honest reporting for failed/denied/cancelled/limit-reached tasks
            if existing_final:
                response_text = existing_final
            elif errors:
                response_text = f"Task ended with status {status}: {errors[-1].get('message', '')}"
            else:
                response_text = f"Task ended with status {status}."
        elif existing_final:
            response_text = existing_final
        elif last_assistant:
            response_text = last_assistant
        else:
            lines = [f"Task completed with {len(verified_calls)} verified tool call(s)."]
            if artifacts:
                lines.append("Generated artifacts:")
                for art in artifacts:
                    lines.append(f"- {art.get('name')} ({art.get('path')}, {art.get('size_bytes')} bytes)")
            response_text = "\n".join(lines)

        if status == TaskStatus.COMPLETED.value and artifacts and "artifact" not in response_text.lower():
            art_summary = ", ".join(
                f"{a.get('name')} ({a.get('size_bytes', 0)}B)" for a in artifacts[-5:]
            )
            response_text = f"{response_text}\n\nVerified artifacts: {art_summary}"

        if deps.history_store is not None:
            deps.history_store.upsert_task(
                task_id=task_id,
                session_id=session_id,
                user_input=state.get("user_input", ""),
                status=status,
                iteration_count=int(state.get("iteration_count", 0)),
                final_response=response_text,
            )

        deps.audit_logger.log_event(
            session_id=session_id,
            task_id=task_id,
            node="final_response",
            status=status,
            details=f"verified_tools={len(verified_calls)} artifacts={len(artifacts)}",
        )
        return {
            "task_status": status,
            "final_response": response_text,
        }

    return final_response_node

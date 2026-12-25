"""Node 4: Tool Selector - calls the local LLM with filtered tool schemas and enforces iteration budgets."""

from __future__ import annotations

import hashlib
import json
import uuid
from typing import Any

from local_agent.agent.repository_ranking import global_ranking_arguments, ranked_search_arguments
from local_agent.agent.requirements import (
    format_step_status_report,
    is_repository_star_ranking,
    mark_unsatisfied_failed,
    reconcile_plan_steps,
)
from local_agent.agent.state import AgentState
from local_agent.schemas.models import (
    ErrorRecord,
    ModelResponse,
    NormalizedToolCall,
    TaskStatus,
    ToolCallRequest,
    ToolStatus,
)


def _make_idempotency_key(task_id: str, tool_name: str, arguments: dict[str, Any]) -> str:
    payload = json.dumps({"t": task_id, "n": tool_name, "a": arguments}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:20]


def make_tool_selector_node(deps: Any) -> Any:
    def tool_selector_node(state: AgentState) -> dict[str, Any]:
        session_id = state.get("session_id", "")
        task_id = state.get("task_id", "")
        iteration = int(state.get("iteration_count", 0))

        if deps.permission_engine.is_emergency_stopped():
            return {
                "task_status": TaskStatus.EMERGENCY_STOPPED.value,
                "pending_tool_call": None,
                "final_response": "Emergency stop triggered. Execution halted.",
            }

        if iteration >= deps.config.agent.max_iterations:
            msg = (
                f"Stopped after reaching the maximum iteration budget "
                f"({deps.config.agent.max_iterations})."
            )
            plan_update: dict[str, Any] = {}
            existing_plan = state.get("task_plan") or []
            if any(s.get("verification") for s in existing_plan):
                reconciled, unsat, _ = reconcile_plan_steps(
                    existing_plan, state.get("tool_results") or [], deps.config.workspace_dir
                )
                if unsat:
                    failed_plan = mark_unsatisfied_failed(reconciled, unsat)
                    msg = format_step_status_report(failed_plan, prefix=msg)
                    plan_update["task_plan"] = failed_plan
                else:
                    plan_update["task_plan"] = reconciled
            deps.audit_logger.log_event(
                session_id=session_id,
                task_id=task_id,
                node="tool_selector",
                status="LIMIT_REACHED",
                details=msg,
            )
            return {
                **plan_update,
                "task_status": TaskStatus.LIMIT_REACHED.value,
                "pending_tool_call": None,
                "final_response": msg,
            }

        available_names = state.get("available_tools") or []
        tool_schemas = deps.tool_registry.to_tool_schemas(names=available_names)
        system_prompt = (
            deps.load_prompt("system_prompt.md").strip()
            + "\n\n"
            + deps.load_prompt("tool_selection_prompt.md").strip()
        )

        # Include compact plan cue as transient context
        messages = list(state.get("messages") or [])
        plan = state.get("task_plan") or []
        request_intent = state.get("request_intent") or "action"
        step_idx = 0
        if plan:
            step_idx = min(state.get("current_step", 0), len(plan) - 1)
            plan_lines = "\n".join(
                f"{s.get('step_id')}. [{s.get('status')}"
                + (
                    f", after {', '.join('#' + str(d) for d in s['depends_on'])}"
                    if s.get("depends_on")
                    else ""
                )
                + f"] {s.get('description')}"
                + (f" ({s.get('skip_reason')})" if s.get("status") == "skipped" and s.get("skip_reason") else "")
                for s in plan[:12]
            )
            system_prompt += f"\n\nCurrent Plan (active step #{step_idx + 1}):\n{plan_lines}"

        try:
            step = plan[step_idx] if plan else {}
            user_input = state.get("user_input", "")
            ranking = request_intent == "lookup" and is_repository_star_ranking(user_input)
            ranking_args = global_ranking_arguments(user_input) if ranking else None
            if ranking_args and len(available_names) == 1:
                response = ModelResponse(tool_calls=[NormalizedToolCall(
                    call_id=f"call_{uuid.uuid4().hex[:10]}", name=available_names[0], arguments=ranking_args,
                )])
            elif (
                request_intent not in {"guidance", "prohibition"}
                and step.get("application_tool")
                and step["status"] == "in_progress"
            ):
                step_args = dict(step.get("tool_args") or {})
                step_args.setdefault("app_name", step["app_name"])
                response = ModelResponse(tool_calls=[NormalizedToolCall(
                    call_id=f"call_{uuid.uuid4().hex[:10]}",
                    name=step["application_tool"], arguments=step_args
                )])
            else:
                response = deps.model_provider.generate(
                    messages,
                    system_prompt=system_prompt,
                    tools=[] if step.get("application_tool") else tool_schemas,
                )
        except Exception as exc:
            err = ErrorRecord(
                node="tool_selector",
                error_category="model_error",
                message=str(exc),
                recoverable=True,
                retry_count=int(state.get("retry_count", 0)),
            )
            deps.audit_logger.log_event(
                session_id=session_id,
                task_id=task_id,
                node="tool_selector",
                status="ERROR",
                error_category="model_error",
                details=str(exc),
            )
            return {
                "iteration_count": iteration + 1,
                "pending_tool_call": None,
                "execution_errors": [err.model_dump(mode="json")],
                "last_error_recoverable": True,
                "task_status": TaskStatus.RUNNING.value,
            }

        if response.tool_calls:
            chosen = response.tool_calls[0]
            if ranking and chosen.name in available_names:
                chosen = chosen.model_copy(update={"arguments": ranked_search_arguments(chosen.arguments, user_input)})
            call_id = chosen.call_id or f"call_{uuid.uuid4().hex[:10]}"
            completed_tool_count = sum(
                1 for r in (state.get("tool_results") or []) if r.get("status") == ToolStatus.SUCCESS.value
            )
            action_id = (
                f"{task_id}:{step_idx}"
                if step.get("application_tool")
                else f"{task_id}:{completed_tool_count}"
            )
            idem_key = _make_idempotency_key(action_id, chosen.name, chosen.arguments)
            req = ToolCallRequest(
                call_id=call_id,
                tool_name=chosen.name,
                arguments=chosen.arguments,
                idempotency_key=idem_key,
            )
            assistant_msg = {
                "role": "assistant",
                "content": response.content or "",
                "tool_calls": [
                    {
                        "call_id": req.call_id,
                        "name": req.tool_name,
                        "arguments": req.arguments,
                    }
                ],
            }
            deps.audit_logger.log_event(
                session_id=session_id,
                task_id=task_id,
                node="tool_selector",
                selected_tool=req.tool_name,
                arguments=req.arguments,
                status="TOOL_SELECTED",
                latency_ms=response.latency_ms,
                token_usage=response.usage,
            )
            return {
                "iteration_count": iteration + 1,
                "pending_tool_call": req.model_dump(mode="json"),
                "messages": [assistant_msg],
                "last_assistant_content": response.content or "",
                "last_error_recoverable": False,
                "task_status": TaskStatus.RUNNING.value,
            }

        # No tool call requested: model believes it can answer or is done
        assistant_msg = {"role": "assistant", "content": response.content or ""}
        deps.audit_logger.log_event(
            session_id=session_id,
            task_id=task_id,
            node="tool_selector",
            status="NO_TOOL_CALL",
            latency_ms=response.latency_ms,
            token_usage=response.usage,
            details=response.content[:160],
        )
        return {
            "iteration_count": iteration + 1,
            "pending_tool_call": None,
            "messages": [assistant_msg],
            "last_assistant_content": response.content or "",
            "last_error_recoverable": False,
            "task_status": TaskStatus.RUNNING.value,
        }

    return tool_selector_node

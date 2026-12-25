"""Node 1: Input Handler - validates input, classifies intent, assigns IDs, checks emergency stop."""

from __future__ import annotations

import uuid
from typing import Any

from langgraph.types import Overwrite

from local_agent.agent.requirements import (
    classify_request_intent,
    is_repository_star_ranking,
    resolve_contextual_references,
)
from local_agent.agent.state import AgentState
from local_agent.schemas.models import ApprovalStatus, TaskStatus, ToolCategory


def make_input_handler_node(deps: Any) -> Any:
    def input_handler_node(state: AgentState) -> dict[str, Any]:
        session_id = state.get("session_id") or f"sess_{uuid.uuid4().hex[:10]}"
        task_id = state.get("task_id") or f"task_{uuid.uuid4().hex[:10]}"
        user_input = (state.get("user_input") or "").strip()
        prior_messages = list(state.get("messages") or [])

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
            "request_intent": "chat",
            "contextual_targets": {"apps": [], "files": []},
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

        aliases = {app.alias for app in deps.config.security.allowed_applications}
        all_tools = deps.tool_registry.list_tools()
        lookup_tools = deps.context_manager.select_tool_names(
            all_tools, [ToolCategory.MCP], query_text=user_input, read_only_only=True
        )
        request_intent = classify_request_intent(
            user_input, allowed_app_aliases=aliases, matching_lookup_tool=bool(lookup_tools)
        )
        ctx_refs = resolve_contextual_references(
            user_input, prior_messages, allowed_app_aliases=aliases
        )
        contextual_targets = {
            "apps": list(ctx_refs.get("apps") or []),
            "files": list(ctx_refs.get("files") or []),
        }
        if ctx_refs.get("status_query") and contextual_targets["apps"]:
            request_intent = "status_query"
            categories = [ToolCategory.DESKTOP.value]
        elif request_intent == "lookup":
            categories = [ToolCategory.MCP.value]
            if is_repository_star_ranking(user_input):
                lookup_tools = [
                    tool.name for tool in all_tools
                    if tool.name in lookup_tools and tool.remote_name == "search_repositories"
                ]
            if not lookup_tools:
                return {
                    **turn,
                    "session_id": session_id,
                    "task_id": task_id,
                    "request_intent": request_intent,
                    "task_status": TaskStatus.FAILED.value,
                    "final_response": (
                        "Phiên này chưa có công cụ tra cứu GitHub phù hợp. "
                        "Hãy chọn mcp.github.yaml trong giao diện hoặc mở CLI bằng "
                        "local-agent chat --mcp-config configs/mcp.github.yaml rồi hỏi lại."
                    ),
                }
        elif request_intent in {"guidance", "prohibition", "chat"}:
            categories = [ToolCategory.GENERAL.value]
        elif request_intent == "status_query":
            categories = [ToolCategory.DESKTOP.value]
        else:
            categories = [
                c.value
                for c in deps.context_manager.classify_categories(user_input, all_tools=all_tools)
            ]
            inferred_cats = list(ctx_refs.get("inferred_categories") or [])
            if inferred_cats:
                merged = [c for c in categories if c != ToolCategory.GENERAL.value]
                for ic in inferred_cats:
                    if ic not in merged:
                        merged.append(ic)
                if merged:
                    categories = merged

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
            details=f"intent={request_intent} categories={categories} ctx={contextual_targets}",
        )

        return {
            **turn,
            "session_id": session_id,
            "task_id": task_id,
            "user_input": user_input,
            "request_intent": request_intent,
            "contextual_targets": contextual_targets,
            "available_tools": lookup_tools if request_intent == "lookup" else [],
            "active_categories": categories,
            "task_status": TaskStatus.PLANNING.value,
        }

    return input_handler_node

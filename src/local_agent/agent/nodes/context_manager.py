"""Node 3: Context Manager - filters tools by intent/category and compacts conversation history."""

from __future__ import annotations

import contextlib
from typing import Any

from local_agent.agent.state import COMPACT_MARKER, AgentState
from local_agent.schemas.models import ToolCategory


def make_context_manager_node(deps: Any) -> Any:
    def context_manager_node(state: AgentState) -> dict[str, Any]:
        user_input = state.get("user_input", "")
        request_intent = state.get("request_intent") or "action"
        raw_cats = state.get("active_categories") or []
        plan = state.get("task_plan") or []
        step_idx = state.get("current_step", 0)
        all_tools = deps.tool_registry.list_tools()

        if request_intent in {"guidance", "prohibition"}:
            categories = [ToolCategory.GENERAL]
            available_names: list[str] = []
        elif request_intent == "lookup":
            categories = [ToolCategory.MCP]
            available_names = list(state.get("available_tools") or [])
        else:
            categories = []
            for c in raw_cats:
                with contextlib.suppress(ValueError):
                    categories.append(ToolCategory(c))
            if not categories:
                categories = deps.context_manager.classify_categories(
                    user_input, all_tools=all_tools
                )

            current_step_cat = (
                plan[step_idx].get("category") if 0 <= step_idx < len(plan) else None
            )
            current_step_desc = (
                str(plan[step_idx].get("description", "")) if 0 <= step_idx < len(plan) else ""
            )

            # Also inspect current step description to ensure needed tools are visible
            if current_step_desc and request_intent == "action":
                step_cats = deps.context_manager.classify_categories(
                    current_step_desc, all_tools=all_tools
                )
                for sc in step_cats:
                    if sc not in categories:
                        categories.append(sc)

            available_names = deps.context_manager.select_tool_names(
                all_tools,
                categories,
                current_step_category=current_step_cat,
                query_text=f"{user_input}\n{current_step_desc}",
                read_only_only=(request_intent == "status_query"),
            )

        tool_schemas = deps.tool_registry.to_tool_schemas(names=available_names)

        compacted_msgs, budget = deps.context_manager.compact_messages(
            user_input=user_input,
            messages=state.get("messages") or [],
            task_plan=plan,
            observations=state.get("observations") or [],
            execution_errors=state.get("execution_errors") or [],
            generated_artifacts=state.get("generated_artifacts") or [],
            tool_schemas=tool_schemas,
        )

        update: dict[str, Any] = {
            "available_tools": available_names,
            "context_budget": budget,
            "active_categories": [c.value for c in categories],
        }
        if budget.get("compacted"):
            update["messages"] = [{COMPACT_MARKER: True}, *compacted_msgs]

        deps.audit_logger.log_event(
            session_id=state.get("session_id", ""),
            task_id=state.get("task_id", ""),
            node="context_manager",
            status="OK",
            details=(
                f"intent={request_intent} tools={len(available_names)} "
                f"tokens={budget['tokens_after']}/{budget['context_window']} "
                f"compacted={budget['compacted']}"
            ),
        )
        return update

    return context_manager_node

"""Strongly typed LangGraph AgentState schema with reducers for multi-node updates."""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

COMPACT_MARKER = "__replace_messages__"


def _messages_reducer(
    existing: list[dict[str, Any]] | None,
    update: list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    """Append messages normally, or replace when ContextManager emits a compaction marker."""
    current = list(existing or [])
    if not update:
        return current
    first = update[0]
    if isinstance(first, dict) and first.get(COMPACT_MARKER):
        return list(update[1:])
    return current + list(update)


def _dedup_artifacts(
    existing: list[dict[str, Any]] | None,
    update: list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    """Merge artifact references deduplicated by artifact_id."""
    merged = list(existing or [])
    seen = {a.get("artifact_id") for a in merged if isinstance(a, dict)}
    for item in update or []:
        if isinstance(item, dict):
            aid = item.get("artifact_id")
            if aid and aid in seen:
                continue
            if aid:
                seen.add(aid)
            merged.append(item)
    return merged


def _dedup_strings(
    existing: list[str] | None,
    update: list[str] | None,
) -> list[str]:
    """Merge unique string keys preserving insertion order."""
    merged = list(existing or [])
    seen = set(merged)
    for item in update or []:
        if item not in seen:
            seen.add(item)
            merged.append(item)
    return merged


class AgentState(TypedDict, total=False):
    """JSON-serializable LangGraph state shared across all 10 orchestration nodes."""

    # Required core state fields (Section 8)
    session_id: str
    task_id: str
    user_input: str
    messages: Annotated[list[dict[str, Any]], _messages_reducer]
    task_plan: list[dict[str, Any]]
    current_step: int
    available_tools: list[str]
    pending_tool_call: dict[str, Any] | None
    tool_results: Annotated[list[dict[str, Any]], operator.add]
    observations: Annotated[list[str], operator.add]
    execution_errors: Annotated[list[dict[str, Any]], operator.add]
    iteration_count: int
    retry_count: int
    approval_status: str
    task_status: str
    generated_artifacts: Annotated[list[dict[str, Any]], _dedup_artifacts]
    final_response: str

    # Deterministic orchestration metadata
    request_intent: str
    contextual_targets: dict[str, list[str]]
    active_categories: list[str]
    context_budget: dict[str, Any]
    permission_decision: dict[str, Any] | None
    approval_reason: str
    last_error_recoverable: bool
    needs_replan: bool
    executed_idempotency_keys: Annotated[list[str], _dedup_strings]
    last_assistant_content: str
    anti_hallucination_rejections: int

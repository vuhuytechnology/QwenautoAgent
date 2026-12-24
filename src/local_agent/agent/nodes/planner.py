"""Node 2: Task Planner - builds a compact structured plan without unnecessary LLM overhead."""

from __future__ import annotations

import json
import re
from typing import Any

from local_agent.agent.conditionals import (
    parse_conditional_desktop_plan,
    parse_missing_app_plan,
)
from local_agent.agent.state import AgentState
from local_agent.schemas.models import PlanStep, TaskStatus, ToolCategory

_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)


_NEGATION_OR_COND_RE = re.compile(
    r"(?i)\b(đừng|không|chớ|tránh|nếu|khi|don't|do\s+not|never|if|unless|when)\b"
)


def _desktop_sequence(text: str, aliases: set[str]) -> list[dict[str, Any]] | None:
    """Recognize only complete sequences of unconditional application commands."""
    if _NEGATION_OR_COND_RE.search(text):
        return None
    clauses = re.split(r"\s*(?:[,;]|\b(?:sau đó|rồi|tiếp theo|and then|then|and|và)\b)\s*", text, flags=re.I)
    steps = []
    for clause in filter(str.strip, clauses):
        match = re.fullmatch(
            r"(?:(?:hãy|tôi|please)\s+)?(open|launch|start|close|quit|mở|bật|đóng|tắt)\s+"
            r"(?:(?:lại|the|ứng\s+dụng|app|phần\s+mềm)\s+)*([\w-]+)(?:\s+(?:lại|lên|đi|giúp\s+tôi|cho\s+tôi|hộ\s+tôi))*[.!]?",
            clause.strip(), re.I,
        )
        if not match:
            return None
        verb, app = (word.casefold() for word in match.groups())
        if app == "setting" and app not in aliases:
            app = "settings"
        if app not in aliases:
            return None
        tool = "open_application" if verb in {"open", "launch", "start", "mở", "bật"} else "close_application"
        step = PlanStep(step_id=len(steps) + 1, description=clause.strip(), category=ToolCategory.DESKTOP)
        steps.append(dict(step.model_dump(mode="json"), application_tool=tool, app_name=app))
    return steps if len(steps) > 1 else None


def _deterministic_plan(user_input: str, categories: list[str]) -> list[dict[str, Any]]:
    steps: list[PlanStep] = []
    if ToolCategory.MCP.value in categories:
        steps.append(
            PlanStep(
                step_id=len(steps) + 1,
                description="Invoke the matching external MCP tool to retrieve or perform the requested data operation.",
                category=ToolCategory.MCP,
                success_criteria="MCP tool returned SUCCESS with verified data (or reported exact error without guessing).",
            )
        )
    if ToolCategory.BROWSER.value in categories:
        steps.append(
            PlanStep(
                step_id=len(steps) + 1,
                description="Open/navigate to the requested webpage and extract relevant text content.",
                category=ToolCategory.BROWSER,
                success_criteria="Webpage content retrieved via browser tools.",
            )
        )
    if ToolCategory.FILESYSTEM.value in categories:
        steps.append(
            PlanStep(
                step_id=len(steps) + 1,
                description="Perform the requested workspace file operations and verify results.",
                category=ToolCategory.FILESYSTEM,
                success_criteria="Requested file read/search/creation completed with SUCCESS.",
            )
        )
    if ToolCategory.TERMINAL.value in categories:
        steps.append(
            PlanStep(
                step_id=len(steps) + 1,
                description="Run the requested allowlisted diagnostic command.",
                category=ToolCategory.TERMINAL,
                success_criteria="Diagnostic output returned with exit code.",
            )
        )
    if ToolCategory.DESKTOP.value in categories:
        steps.append(
            PlanStep(
                step_id=len(steps) + 1,
                description=user_input,
                category=ToolCategory.DESKTOP,
                success_criteria="Application lifecycle action completed and verified.",
            )
        )
    if not steps:
        steps.append(
            PlanStep(
                step_id=1,
                description=f"Complete request: {user_input[:160]}",
                category=ToolCategory.GENERAL,
                success_criteria="Verified outcome matching user request.",
            )
        )
    return [s.model_dump(mode="json") for s in steps]


def _parse_plan(raw_text: str) -> list[dict[str, Any]] | None:
    match = _JSON_BLOCK_RE.search(raw_text)
    if not match:
        return None
    try:
        payload = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    raw_steps = payload.get("steps") if isinstance(payload, dict) else None
    if not isinstance(raw_steps, list) or not raw_steps:
        return None
    parsed: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_steps[:6], start=1):
        if not isinstance(item, dict):
            continue
        cat_raw = str(item.get("category", "general")).lower()
        try:
            cat = ToolCategory(cat_raw)
        except ValueError:
            cat = ToolCategory.GENERAL
        step = PlanStep(
            step_id=int(item.get("step_id", idx)),
            description=str(item.get("description", "")).strip() or f"Step {idx}",
            category=cat,
            success_criteria=str(item.get("success_criteria", "")).strip(),
        )
        parsed.append(step.model_dump(mode="json"))
    return parsed or None


def make_planner_node(deps: Any) -> Any:
    def planner_node(state: AgentState) -> dict[str, Any]:
        user_input = state.get("user_input", "")
        categories = state.get("active_categories") or [ToolCategory.GENERAL.value]
        needs_replan = bool(state.get("needs_replan", False))

        # Keep existing valid plan if we aren't replanning
        if state.get("task_plan") and not needs_replan:
            return {"task_status": TaskStatus.RUNNING.value, "needs_replan": False}

        aliases = {app.alias for app in deps.config.security.allowed_applications}
        plan = _desktop_sequence(user_input, aliases)
        if plan is None:
            plan = parse_conditional_desktop_plan(user_input, aliases)
        if plan is None:
            plan = parse_missing_app_plan(user_input, deps.config)
        usage: dict[str, int] = {}
        latency_ms = 0.0

        # Avoid an extra LLM call for short single-step requests or when disabled
        should_call_llm = deps.config.agent.enable_llm_planner and (
            len(user_input) > 80 or needs_replan or len(categories) > 1
        )
        if should_call_llm and plan is None:
            planner_prompt = deps.load_prompt("planner_prompt.md")
            context_note = f"Available tool categories: {', '.join(categories)}\nUser request: {user_input}"
            if ToolCategory.MCP.value in categories:
                mcp_summary = ", ".join(
                    f"{t.name}: {t.description[:80]}"
                    for t in deps.tool_registry.list_tools(categories=[ToolCategory.MCP])[:6]
                )
                if mcp_summary:
                    context_note += f"\nAvailable MCP tools: {mcp_summary}"
            if needs_replan and state.get("approval_reason"):
                context_note += f"\nPrevious action was rejected by user: {state['approval_reason']}. Create an alternative safe plan."
            try:
                resp = deps.model_provider.generate(
                    [{"role": "user", "content": context_note}],
                    system_prompt=planner_prompt,
                    tools=None,
                    temperature=0.0,
                )
                usage = resp.usage
                latency_ms = resp.latency_ms
                plan = _parse_plan(resp.content)
            except Exception as exc:
                deps.audit_logger.log_event(
                    session_id=state.get("session_id", ""),
                    task_id=state.get("task_id", ""),
                    node="planner",
                    status="FALLBACK",
                    error_category="planner_llm_error",
                    details=str(exc),
                )

        if not plan:
            plan = _deterministic_plan(user_input, categories)

        # Mark first step in_progress
        plan[0]["status"] = "in_progress"

        deps.audit_logger.log_event(
            session_id=state.get("session_id", ""),
            task_id=state.get("task_id", ""),
            node="planner",
            status="OK",
            latency_ms=latency_ms,
            token_usage=usage,
            details=f"steps={len(plan)} replan={needs_replan}",
        )
        return {
            "task_plan": plan,
            "current_step": 0,
            "task_status": TaskStatus.RUNNING.value,
            "needs_replan": False,
        }

    return planner_node

"""Node 8: Result Validator - deterministically checks tool success, plan progress, and anti-hallucination."""

from __future__ import annotations

from typing import Any

from local_agent.agent.conditionals import (
    evaluate_step_condition,
    extract_observed_app_states,
)
from local_agent.agent.state import AgentState
from local_agent.context.manager import strip_negated_phrases
from local_agent.schemas.models import TaskStatus, ToolCategory, ToolStatus

_ACTION_VERBS = (
    "read",
    "list",
    "search",
    "find",
    "create",
    "write",
    "save",
    "open",
    "navigate",
    "browse",
    "fetch",
    "extract",
    "screenshot",
    "check",
    "inspect",
    "run",
    "get",
    "liệt kê",
    "đọc",
    "tìm",
    "tạo",
    "ghi",
    "lưu",
    "mở",
    "kiểm tra",
    "lấy",
    "xem",
)


def _requires_tool_action(user_input: str) -> bool:
    positive = strip_negated_phrases(user_input)
    if not positive:
        return False
    low = positive.lower()
    return any(f" {v}" in f" {low}" for v in _ACTION_VERBS)


def mark_plan_failure(
    plan: list[dict[str, Any]], failed_idx: int
) -> tuple[list[dict[str, Any]], str]:
    """Mark the failing step `failed` and remaining pending steps `skipped`, returning a summary."""
    if not plan:
        return [], ""
    updated = [dict(s) for s in plan]
    safe_idx = min(max(failed_idx, 0), len(updated) - 1)
    updated[safe_idx]["status"] = "failed"
    for i in range(safe_idx + 1, len(updated)):
        if updated[i].get("status") in {"pending", "in_progress"}:
            updated[i]["status"] = "skipped"

    if len(updated) <= 1:
        return updated, ""
    done = [f"#{s.get('step_id')} ({s.get('description')})" for s in updated if s.get("status") == "completed"]
    failed = [f"#{s.get('step_id')} ({s.get('description')})" for s in updated if s.get("status") == "failed"]
    skipped = [f"#{s.get('step_id')} ({s.get('description')})" for s in updated if s.get("status") == "skipped"]
    parts = [
        f"Completed: {', '.join(done) if done else 'none'}",
        f"Failed: {', '.join(failed) if failed else 'none'}",
        f"Skipped: {', '.join(skipped) if skipped else 'none'}",
    ]
    return updated, " | ".join(parts)


def _advance_plan(
    plan: list[dict[str, Any]],
    completed_tool: str,
    *,
    tool_results: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], int]:
    if not plan:
        return [], 0
    updated = [dict(s) for s in plan]
    observed = extract_observed_app_states(tool_results or [])
    snapshots = {
        int(s["step_id"]): bool(s["observed_running"])
        for s in updated
        if s.get("application_tool") == "check_application_status"
        and isinstance(s.get("observed_running"), bool)
        and isinstance(s.get("step_id"), int)
    }
    for i, step in enumerate(updated):
        if step.get("status") == "in_progress":
            step["status"] = "completed"
            for j in range(i + 1, len(updated)):
                nxt = updated[j]
                cond = nxt.get("condition")
                if cond:
                    ctype = cond.get("type")
                    if ctype in {"missing_app_official", "official_found"}:
                        lid = cond.get("lookup_step_id")
                        lookup_step = next((s for s in updated if s.get("step_id") == lid), None)
                        lres = (lookup_step or {}).get("lookup_result") or {}
                        if ctype == "missing_app_official" and lres.get("installed") is True:
                            nxt["status"] = "skipped"
                            nxt["skip_reason"] = "Ứng dụng đã được cài đặt sẵn trên máy."
                            continue
                        if not lres.get("official_found"):
                            nxt["status"] = "skipped"
                            nxt["skip_reason"] = (
                                "Không tìm thấy nguồn tải chính thức xác thực cho ứng dụng này."
                            )
                            continue
                        pkg_id = lres.get("package_id")
                        if pkg_id:
                            t_args = dict(nxt.get("tool_args") or {})
                            t_args["package_id"] = str(pkg_id)
                            nxt["tool_args"] = t_args
                    else:
                        matched, reason = evaluate_step_condition(
                            cond, observed, plan_snapshots=snapshots
                        )
                        if not matched:
                            nxt["status"] = "skipped"
                            nxt["skip_reason"] = reason
                            continue
                nxt["status"] = "in_progress"
                return updated, j
            return updated, i
    return updated, len(updated) - 1


def make_result_validator_node(deps: Any) -> Any:
    def result_validator_node(state: AgentState) -> dict[str, Any]:
        session_id = state.get("session_id", "")
        task_id = state.get("task_id", "")
        results = state.get("tool_results") or []
        messages = state.get("messages") or []
        user_input = state.get("user_input", "")

        last_msg_role = messages[-1].get("role") if messages else ""

        # Case A: We just executed a tool (last message is from tool)
        if last_msg_role == "tool" and results:
            last_res = results[-1]
            status = last_res.get("status")
            if status == ToolStatus.SUCCESS.value:
                plan = [dict(s) for s in (state.get("task_plan") or [])]
                index = state.get("current_step", 0)
                step = plan[index] if 0 <= index < len(plan) else {}
                if step.get("application_tool"):
                    data = last_res.get("data") or {}
                    app_tool = step["application_tool"]
                    if app_tool == "check_application_status":
                        verified = data.get("app_name") == step["app_name"] and isinstance(
                            data.get("is_running"), bool
                        )
                        if verified:
                            plan[index]["observed_running"] = bool(data["is_running"])
                    elif app_tool == "lookup_official_application":
                        verified = isinstance(data.get("installed"), bool) and isinstance(
                            data.get("official_found"), bool
                        )
                        if verified:
                            plan[index]["lookup_result"] = {
                                "installed": bool(data["installed"]),
                                "official_found": bool(data["official_found"]),
                                "package_id": data.get("package_id"),
                                "display_name": data.get("display_name"),
                                "publisher": data.get("publisher"),
                                "version": data.get("version"),
                                "official_homepage": data.get("official_homepage"),
                            }
                    elif app_tool == "download_official_application":
                        is_install = data.get("mode") == "install"
                        verified = bool(data.get("succeeded")) and (
                            True if is_install else bool(data.get("verified_on_disk"))
                        )
                    elif app_tool == "open_application":
                        verified = data.get("app_name") == step["app_name"] and bool(
                            data.get("verified_running")
                        )
                    else:
                        verified = data.get("app_name") == step["app_name"] and (
                            data.get("remaining_running") is False
                        )
                    if not verified:
                        updated_plan, summary = mark_plan_failure(plan, index)
                        detail = data.get("message") or "Application state could not be verified."
                        msg = f"Step {index + 1} ({step['description']}): {detail}"
                        if summary:
                            msg = f"{msg}\n{summary}"
                        return {
                            "task_plan": updated_plan,
                            "task_status": TaskStatus.FAILED.value,
                            "final_response": msg,
                        }
                plan, next_idx = _advance_plan(
                    plan, str(last_res.get("tool_name", "")), tool_results=results
                )
                deps.audit_logger.log_event(
                    session_id=session_id,
                    task_id=task_id,
                    node="result_validator",
                    selected_tool=last_res.get("tool_name"),
                    status="TOOL_VERIFIED",
                    details=f"step={next_idx + 1}/{max(len(plan), 1)}",
                )
                return {
                    "task_plan": plan,
                    "current_step": next_idx,
                    "task_status": TaskStatus.RUNNING.value,
                    "last_error_recoverable": False,
                }

            # Tool failed or was denied
            if status == ToolStatus.DENIED.value:
                updated_plan, summary = mark_plan_failure(
                    state.get("task_plan") or [], int(state.get("current_step", 0))
                )
                msg = f"Action denied: {last_res.get('error_message', '')}"
                if summary:
                    msg = f"{msg}\n{summary}"
                return {
                    "task_plan": updated_plan,
                    "task_status": TaskStatus.FAILED.value,
                    "last_error_recoverable": False,
                    "final_response": msg,
                }

            return {
                "task_status": TaskStatus.RUNNING.value,
                "last_error_recoverable": True,
            }

        # Case B: Model emitted a final text answer (no tool call)
        successful_tools = [r for r in results if r.get("status") == ToolStatus.SUCCESS.value]
        execution_errors = state.get("execution_errors") or []
        rejections = int(state.get("anti_hallucination_rejections", 0))

        # Never allow a model message (e.g. claiming "0 items") to mask an unrecovered tool error
        if not successful_tools and execution_errors:
            last_err = execution_errors[-1]
            tool_label = last_err.get("tool_name") or "tool"
            err_cat = last_err.get("error_category") or "error"
            err_msg = last_err.get("message") or "Unknown error"
            return {
                "task_status": TaskStatus.FAILED.value,
                "final_response": f"Task failed because `{tool_label}` returned an error ({err_cat}): {err_msg}",
            }

        # Anti-hallucination guard: if task clearly requires tools and NONE succeeded yet,
        # reject once and nudge the model to invoke an actual tool.
        prior_user_msgs = [m for m in messages if m.get("role") == "user"]
        is_followup_question = len(prior_user_msgs) > 1 and user_input.strip().endswith("?")
        if (
            not successful_tools
            and state.get("available_tools")
            and _requires_tool_action(user_input)
            and not is_followup_question
            and rejections < 1
            and int(state.get("iteration_count", 0)) < deps.config.agent.max_iterations
        ):
            deps.audit_logger.log_event(
                session_id=session_id,
                task_id=task_id,
                node="result_validator",
                status="REJECT_UNVERIFIED_COMPLETION",
                details="No tool executed yet for an action-oriented request.",
            )
            return {
                "task_status": TaskStatus.RUNNING.value,
                "anti_hallucination_rejections": rejections + 1,
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            "You have not executed any tool yet. Do not fabricate or assume results. "
                            "Call the appropriate registered tool now to inspect or perform the requested action."
                        ),
                    }
                ],
            }

        # Check multi-step external-to-file completeness: if prompt asks to save/create a file
        # AND uses browser/MCP, ensure create_file actually succeeded when the external read succeeded.
        cats = set(state.get("active_categories") or [])
        low_input = user_input.lower()
        wants_write = any(
            w in low_input
            for w in ("create file", "save ", "write ", "report", "lưu vào", "ghi vào", "tạo file", "báo cáo")
        )
        wrote_file = any(r.get("tool_name") == "create_file" for r in successful_tools)
        has_external_cat = (
            ToolCategory.BROWSER.value in cats or ToolCategory.MCP.value in cats
        )
        if (
            has_external_cat
            and wants_write
            and successful_tools
            and not wrote_file
            and rejections < 2
            and int(state.get("iteration_count", 0)) < deps.config.agent.max_iterations
        ):
            return {
                "task_status": TaskStatus.RUNNING.value,
                "anti_hallucination_rejections": rejections + 1,
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            "The task requires saving the retrieved content to a local workspace file, "
                            "but `create_file` has not succeeded yet. Please call `create_file` now."
                        ),
                    }
                ],
            }

        plan = [
            dict(s, status="skipped" if s.get("status") == "skipped" else "completed")
            for s in (state.get("task_plan") or [])
        ]
        deps.audit_logger.log_event(
            session_id=session_id,
            task_id=task_id,
            node="result_validator",
            status="TASK_COMPLETED",
            details=f"verified_tools={len(successful_tools)}",
        )
        return {
            "task_plan": plan,
            "task_status": TaskStatus.COMPLETED.value,
        }

    return result_validator_node

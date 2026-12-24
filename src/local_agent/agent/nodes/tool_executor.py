"""Node 7: Tool Executor - runs validated, permitted tool calls with idempotency protection."""

from __future__ import annotations

from typing import Any

from local_agent.agent.state import AgentState
from local_agent.schemas.models import (
    ErrorRecord,
    ToolExecutionResult,
    ToolStatus,
)
from local_agent.tools.base import ToolContext


def make_tool_executor_node(deps: Any) -> Any:
    def tool_executor_node(state: AgentState) -> dict[str, Any]:
        session_id = state.get("session_id", "")
        task_id = state.get("task_id", "")
        pending = state.get("pending_tool_call") or {}
        tool_name = str(pending.get("tool_name", ""))
        arguments = pending.get("arguments") or {}
        call_id = str(pending.get("call_id", "unknown"))
        idem_key = str(pending.get("idempotency_key", ""))

        tool = deps.tool_registry.get(tool_name)
        executed_keys = set(state.get("executed_idempotency_keys") or [])

        # Prevent duplicate execution of non-idempotent actions on retries or checkpoint recovery
        if tool is not None and not tool.idempotent and idem_key:
            already_in_state = idem_key in executed_keys
            already_in_db = (
                deps.history_store is not None
                and deps.history_store.has_idempotency_key(idem_key)
            )
            if already_in_state or already_in_db:
                cached = (
                    deps.history_store.get_idempotency_result(idem_key)
                    if already_in_db and deps.history_store is not None
                    else None
                )
                skip_result = (
                    ToolExecutionResult(**cached)
                    if isinstance(cached, dict) and cached.get("tool_name")
                    else ToolExecutionResult(
                        call_id=call_id,
                        tool_name=tool_name,
                        status=ToolStatus.SUCCESS,
                        data={"skipped_duplicate": True, "idempotency_key": idem_key},
                    )
                )
                obs = (
                    f"Tool `{tool_name}` skipped duplicate execution (idempotency_key={idem_key})."
                )
                deps.audit_logger.log_event(
                    session_id=session_id,
                    task_id=task_id,
                    node="tool_executor",
                    selected_tool=tool_name,
                    status="SKIPPED_DUPLICATE",
                    details=f"idempotency_key={idem_key}",
                )
                return {
                    "pending_tool_call": None,
                    "tool_results": [skip_result.model_dump(mode="json")],
                    "observations": [obs],
                    "messages": [
                        {
                            "role": "tool",
                            "tool_call_id": call_id,
                            "name": tool_name,
                            "content": obs,
                        }
                    ],
                }

        ctx = ToolContext(
            workspace_root=deps.config.workspace_dir,
            config=deps.config,
            task_id=task_id,
            call_id=call_id,
            artifact_store=deps.artifact_store,
            browser_manager=deps.browser_manager,
        )
        result = deps.tool_registry.execute(tool_name, arguments, ctx)
        result_dict = result.model_dump(mode="json")

        if (
            result.status == ToolStatus.SUCCESS
            and tool is not None
            and not tool.idempotent
            and idem_key
            and deps.history_store is not None
        ):
            deps.history_store.record_idempotency_result(
                idem_key, task_id, tool_name, result_dict
            )

        obs, new_artifacts = deps.context_manager.format_tool_observation(
            result,
            task_id=task_id,
            artifact_store=deps.artifact_store,
        )

        deps.audit_logger.log_event(
            session_id=session_id,
            task_id=task_id,
            node="tool_executor",
            selected_tool=tool_name,
            arguments=arguments,
            status=result.status.value,
            latency_ms=result.duration_ms,
            error_category=result.error_category,
            retry_count=int(state.get("retry_count", 0)),
        )

        update: dict[str, Any] = {
            "pending_tool_call": None,
            "tool_results": [result_dict],
            "observations": [obs],
            "generated_artifacts": new_artifacts,
            "messages": [
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "name": tool_name,
                    "content": obs,
                }
            ],
        }
        if result.status == ToolStatus.SUCCESS:
            update["retry_count"] = 0
            update["last_error_recoverable"] = False
            if idem_key:
                update["executed_idempotency_keys"] = [idem_key]
        else:
            non_recoverable_categories = {
                "permission_denied",
                "timeout_indeterminate",
                "process_inspection_error",
                "tests_failed",
                "test_runner_error",
                "no_tests_collected",
                "git_command_failed",
                "command_failed",
            }
            is_non_idempotent_timeout = (
                result.status == ToolStatus.TIMEOUT
                and tool is not None
                and not tool.idempotent
            )
            recoverable = (
                result.status != ToolStatus.DENIED
                and (result.error_category or "") not in non_recoverable_categories
                and not is_non_idempotent_timeout
            )
            # Block duplicate retries of timed-out non-idempotent actions whose side effect may still finish
            if is_non_idempotent_timeout and idem_key:
                update["executed_idempotency_keys"] = [idem_key]
                if deps.history_store is not None:
                    deps.history_store.record_idempotency_result(
                        idem_key, task_id, tool_name, result_dict
                    )
            err = ErrorRecord(
                node="tool_executor",
                tool_name=tool_name,
                error_category=result.error_category or result.status.value.lower(),
                message=result.error_message or "Tool execution failed.",
                recoverable=recoverable,
                retry_count=int(state.get("retry_count", 0)),
            )
            update["execution_errors"] = [err.model_dump(mode="json")]
            update["last_error_recoverable"] = recoverable

        return update

    return tool_executor_node

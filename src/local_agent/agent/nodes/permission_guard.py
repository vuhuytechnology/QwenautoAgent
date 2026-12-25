"""Node 5: Permission Guard - deterministic schema check and default-deny policy enforcement."""

from __future__ import annotations

from typing import Any

from pydantic import ValidationError as PydanticValidationError

from local_agent.agent.requirements import find_unsatisfied_prerequisites_for_call
from local_agent.agent.state import AgentState
from local_agent.schemas.models import (
    ApprovalStatus,
    ErrorRecord,
    PermissionCategory,
    PermissionDecision,
    RiskLevel,
    TaskStatus,
    ToolExecutionResult,
    ToolStatus,
)


def make_permission_guard_node(deps: Any) -> Any:
    def permission_guard_node(state: AgentState) -> dict[str, Any]:
        session_id = state.get("session_id", "")
        task_id = state.get("task_id", "")
        pending = state.get("pending_tool_call") or {}
        tool_name = str(pending.get("tool_name", ""))
        arguments = pending.get("arguments") or {}
        call_id = str(pending.get("call_id", "unknown"))

        if deps.permission_engine.is_emergency_stopped():
            return {
                "task_status": TaskStatus.EMERGENCY_STOPPED.value,
                "permission_decision": PermissionDecision(
                    decision="deny",
                    category=PermissionCategory.DESTRUCTIVE_ACTION,
                    risk_level=RiskLevel.CRITICAL,
                    reason="Emergency stop is active.",
                    rule_id="emergency_stop",
                ).model_dump(mode="json"),
                "final_response": "Emergency stop is active. Pending action blocked.",
            }

        tool = deps.tool_registry.get(tool_name)
        if tool is None or (
            state.get("request_intent") == "lookup" and tool_name not in (state.get("available_tools") or [])
        ):
            decision = PermissionDecision(
                decision="deny",
                category=PermissionCategory.DESTRUCTIVE_ACTION,
                risk_level=RiskLevel.HIGH,
                reason=f"Tool '{tool_name}' is not registered or permitted.",
                rule_id="deny_unknown_tool",
            )
            err = ErrorRecord(
                node="permission_guard",
                tool_name=tool_name,
                error_category="unknown_tool",
                message=decision.reason,
                recoverable=True,
                retry_count=int(state.get("retry_count", 0)),
            )
            denied_result = ToolExecutionResult(
                call_id=call_id,
                tool_name=tool_name,
                status=ToolStatus.DENIED,
                error_message=decision.reason,
                error_category="unknown_tool",
            )
            return {
                "permission_decision": decision.model_dump(mode="json"),
                "pending_tool_call": None,
                "tool_results": [denied_result.model_dump(mode="json")],
                "messages": [
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "name": tool_name,
                        "content": f"DENIED: {decision.reason}",
                    }
                ],
                "execution_errors": [err.model_dump(mode="json")],
                "last_error_recoverable": True,
                "approval_status": ApprovalStatus.BLOCKED.value,
            }

        # Validate arguments strictly BEFORE permission approval/execution
        try:
            validated_model = tool.input_schema.model_validate(arguments)
            validated_args = validated_model.model_dump()
        except PydanticValidationError as exc:
            msg = f"Invalid arguments for tool '{tool_name}': {exc}"
            decision = PermissionDecision(
                decision="deny",
                category=tool.required_permissions[0]
                if tool.required_permissions
                else PermissionCategory.READ_ONLY,
                risk_level=RiskLevel.LOW,
                reason=msg,
                rule_id="deny_schema_validation",
            )
            err = ErrorRecord(
                node="permission_guard",
                tool_name=tool_name,
                error_category="validation_error",
                message=msg,
                recoverable=True,
                retry_count=int(state.get("retry_count", 0)),
            )
            denied_result = ToolExecutionResult(
                call_id=call_id,
                tool_name=tool_name,
                status=ToolStatus.ERROR,
                error_message=msg,
                error_category="validation_error",
            )
            deps.audit_logger.log_event(
                session_id=session_id,
                task_id=task_id,
                node="permission_guard",
                selected_tool=tool_name,
                arguments=arguments,
                status="VALIDATION_ERROR",
                error_category="validation_error",
                details=msg,
            )
            return {
                "permission_decision": decision.model_dump(mode="json"),
                "pending_tool_call": None,
                "tool_results": [denied_result.model_dump(mode="json")],
                "messages": [
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "name": tool_name,
                        "content": f"ERROR (invalid arguments): {msg}",
                    }
                ],
                "execution_errors": [err.model_dump(mode="json")],
                "last_error_recoverable": True,
            }

        # Block premature disk writes before prerequisite plan steps complete (or when destination is unspecified)
        block_code, block_reason = find_unsatisfied_prerequisites_for_call(
            state.get("task_plan") or [],
            state.get("tool_results") or [],
            deps.config.workspace_dir,
            tool_name,
            validated_args,
        )
        if block_code:
            blocked_decision = PermissionDecision(
                decision="deny",
                category=tool.required_permissions[0]
                if tool.required_permissions
                else PermissionCategory.WORKSPACE_WRITE,
                risk_level=RiskLevel.LOW,
                reason=block_reason,
                rule_id=block_code,
            )
            err = ErrorRecord(
                node="permission_guard",
                tool_name=tool_name,
                error_category=block_code,
                message=block_reason,
                recoverable=True,
                retry_count=int(state.get("retry_count", 0)),
            )
            blocked_result = ToolExecutionResult(
                call_id=call_id,
                tool_name=tool_name,
                status=ToolStatus.ERROR,
                error_message=block_reason,
                error_category=block_code,
            )
            deps.audit_logger.log_event(
                session_id=session_id,
                task_id=task_id,
                node="permission_guard",
                selected_tool=tool_name,
                arguments=validated_args,
                status="PREREQUISITE_BLOCKED",
                error_category=block_code,
                details=block_reason,
            )
            return {
                "permission_decision": blocked_decision.model_dump(mode="json"),
                "pending_tool_call": None,
                "tool_results": [blocked_result.model_dump(mode="json")],
                "messages": [
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "name": tool_name,
                        "content": f"BLOCKED ({block_code}): {block_reason}",
                    }
                ],
                "execution_errors": [err.model_dump(mode="json")],
                "last_error_recoverable": True,
            }

        # If this exact non-idempotent call already succeeded earlier in this task,
        # route straight to tool_executor so it returns the cached result cleanly
        # instead of triggering a duplicate overwrite approval prompt.
        idem_key = str(pending.get("idempotency_key", ""))
        if not tool.idempotent and idem_key:
            already_done = idem_key in set(state.get("executed_idempotency_keys") or []) or (
                deps.history_store is not None
                and deps.history_store.has_idempotency_key(idem_key)
            )
            if already_done:
                replay_decision = PermissionDecision(
                    decision="allow",
                    category=tool.required_permissions[0]
                    if tool.required_permissions
                    else PermissionCategory.READ_ONLY,
                    risk_level=RiskLevel.LOW,
                    reason=f"Skipping already-executed non-idempotent action (idempotency_key={idem_key}).",
                    rule_id="allow_idempotent_replay",
                )
                return {
                    "permission_decision": replay_decision.model_dump(mode="json"),
                    "approval_status": ApprovalStatus.NOT_REQUIRED.value,
                    "last_error_recoverable": False,
                }

        browser_meta = None
        if tool_name in {"browser_click", "browser_fill"} and deps.browser_manager is not None:
            browser_meta = deps.browser_manager.get_cached_element_meta(
                validated_args.get("element_id")
            )

        decision = deps.permission_engine.evaluate(
            tool_name,
            validated_args,
            tool.required_permissions,
            tool.risk_level,
            browser_element_meta=browser_meta,
        )

        deps.audit_logger.log_event(
            session_id=session_id,
            task_id=task_id,
            node="permission_guard",
            selected_tool=tool_name,
            arguments=validated_args,
            status=decision.decision.upper(),
            details=f"rule={decision.rule_id} reason={decision.reason}",
        )

        if decision.decision == "allow":
            return {
                "permission_decision": decision.model_dump(mode="json"),
                "approval_status": ApprovalStatus.NOT_REQUIRED.value,
                "last_error_recoverable": False,
            }

        if decision.decision == "require_approval":
            return {
                "permission_decision": decision.model_dump(mode="json"),
                "approval_status": ApprovalStatus.PENDING.value,
                "approval_reason": decision.reason,
                "task_status": TaskStatus.AWAITING_APPROVAL.value,
            }

        # Policy denial (security violation - non-recoverable to prevent bypass loops)
        denied_result = ToolExecutionResult(
            call_id=call_id,
            tool_name=tool_name,
            status=ToolStatus.DENIED,
            error_message=decision.reason,
            error_category=decision.rule_id,
        )
        err = ErrorRecord(
            node="permission_guard",
            tool_name=tool_name,
            error_category=decision.rule_id,
            message=decision.reason,
            recoverable=False,
            retry_count=int(state.get("retry_count", 0)),
        )
        return {
            "permission_decision": decision.model_dump(mode="json"),
            "pending_tool_call": None,
            "tool_results": [denied_result.model_dump(mode="json")],
            "observations": [f"DENIED `{tool_name}` ({decision.rule_id}): {decision.reason}"],
            "messages": [
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "name": tool_name,
                    "content": f"PERMISSION_DENIED ({decision.rule_id}): {decision.reason}",
                }
            ],
            "execution_errors": [err.model_dump(mode="json")],
            "approval_status": ApprovalStatus.BLOCKED.value,
            "last_error_recoverable": False,
            "task_status": TaskStatus.FAILED.value,
            "final_response": f"Action blocked by security policy ({decision.rule_id}): {decision.reason}",
        }

    return permission_guard_node

"""Human-in-the-loop approval request formatting and decision parsing."""

from __future__ import annotations

from typing import Any

from local_agent.schemas.models import (
    ApprovalRequest,
    ApprovalResponse,
    PermissionDecision,
    ToolCallRequest,
)
from local_agent.security.validators import SecretRedactor


class ApprovalManager:
    """Builds redacted approval payloads and parses human resume responses."""

    @staticmethod
    def build_request(call: ToolCallRequest, decision: PermissionDecision) -> ApprovalRequest:
        redacted = SecretRedactor.redact_value(call.arguments)
        return ApprovalRequest(
            call_id=call.call_id,
            tool_name=call.tool_name,
            arguments_redacted=redacted if isinstance(redacted, dict) else {"value": redacted},
            permission_category=decision.category,
            risk_level=decision.risk_level,
            reason=decision.reason,
        )

    @staticmethod
    def parse_response(raw: Any) -> ApprovalResponse:
        if isinstance(raw, ApprovalResponse):
            return raw
        if isinstance(raw, bool):
            return ApprovalResponse(approved=raw)
        if isinstance(raw, dict):
            if "approved" in raw:
                return ApprovalResponse(
                    approved=bool(raw["approved"]),
                    comment=str(raw.get("comment", "")),
                )
            decision = str(raw.get("decision", "")).strip().lower()
            return ApprovalResponse(
                approved=decision in {
                    "approve", "approved", "yes", "y", "allow", "true",
                    "có", "co", "đồng ý", "dong y", "ok", "oke", "tải", "tải về", "tai", "tai ve", "duyệt", "duyet",
                },
                comment=str(raw.get("comment", "")),
            )
        text = str(raw).strip().lower()
        if text in {
            "approve", "approved", "yes", "y", "allow", "true", "1",
            "có", "co", "đồng ý", "dong y", "ok", "oke", "tải", "tải về", "tai", "tai ve", "duyệt", "duyet",
        }:
            return ApprovalResponse(approved=True)
        return ApprovalResponse(approved=False, comment=text)

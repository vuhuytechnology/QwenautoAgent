"""Strongly typed schemas and enumerations shared across all layers."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


def utc_now_iso() -> str:
    """Return current UTC timestamp as an ISO-8601 string."""
    return datetime.now(UTC).isoformat()


class PermissionCategory(StrEnum):
    """Deterministic permission categories enforced by the security layer."""

    READ_ONLY = "READ_ONLY"
    WORKSPACE_WRITE = "WORKSPACE_WRITE"
    BROWSER_NAVIGATION = "BROWSER_NAVIGATION"
    EXTERNAL_SIDE_EFFECT = "EXTERNAL_SIDE_EFFECT"
    RESTRICTED_COMMAND = "RESTRICTED_COMMAND"
    DESTRUCTIVE_ACTION = "DESTRUCTIVE_ACTION"
    SENSITIVE_DATA_ACCESS = "SENSITIVE_DATA_ACCESS"


class RiskLevel(StrEnum):
    """Risk classification for tools and individual tool calls."""

    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class ToolCategory(StrEnum):
    """High-level functional grouping used for dynamic tool filtering."""

    FILESYSTEM = "filesystem"
    BROWSER = "browser"
    TERMINAL = "terminal"
    DESKTOP = "desktop"
    MCP = "mcp"
    GENERAL = "general"


class ToolStatus(StrEnum):
    """Outcome status of a tool invocation."""

    SUCCESS = "SUCCESS"
    ERROR = "ERROR"
    TIMEOUT = "TIMEOUT"
    DENIED = "DENIED"
    CANCELLED = "CANCELLED"


class TaskStatus(StrEnum):
    """Lifecycle status of an agent task."""

    PENDING = "PENDING"
    PLANNING = "PLANNING"
    RUNNING = "RUNNING"
    AWAITING_APPROVAL = "AWAITING_APPROVAL"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    LIMIT_REACHED = "LIMIT_REACHED"
    EMERGENCY_STOPPED = "EMERGENCY_STOPPED"


class ApprovalStatus(StrEnum):
    """Human-in-the-loop approval state for a pending action."""

    NOT_REQUIRED = "NOT_REQUIRED"
    PENDING = "PENDING"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"
    BLOCKED = "BLOCKED"


class ArtifactRef(BaseModel):
    """Lightweight reference to a large artifact stored outside prompt history."""

    model_config = ConfigDict(extra="forbid")

    artifact_id: str
    task_id: str
    name: str
    artifact_type: str = "file"
    path: str
    size_bytes: int = 0
    sha256: str = ""
    mime_type: str = "application/octet-stream"
    created_at: str = Field(default_factory=utc_now_iso)


class ToolCallRequest(BaseModel):
    """Validated tool call scheduled for permission evaluation and execution."""

    model_config = ConfigDict(extra="forbid")

    call_id: str
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    idempotency_key: str = ""
    reason: str = ""


class ToolExecutionResult(BaseModel):
    """Structured result emitted by every tool execution."""

    model_config = ConfigDict(extra="forbid")

    call_id: str
    tool_name: str
    status: ToolStatus
    data: dict[str, Any] = Field(default_factory=dict)
    error_message: str | None = None
    error_category: str | None = None
    duration_ms: float = 0.0
    artifacts: list[ArtifactRef] = Field(default_factory=list)
    untrusted_content: bool = False
    timestamp: str = Field(default_factory=utc_now_iso)


class PlanStep(BaseModel):
    """Single step in a structured task execution plan."""

    model_config = ConfigDict(extra="forbid")

    step_id: int
    description: str
    category: ToolCategory = ToolCategory.GENERAL
    success_criteria: str = ""
    status: Literal["pending", "in_progress", "completed", "failed", "skipped"] = "pending"


class PermissionDecision(BaseModel):
    """Output of the deterministic default-deny permission policy engine."""

    model_config = ConfigDict(extra="forbid")

    decision: Literal["allow", "require_approval", "deny"]
    category: PermissionCategory
    risk_level: RiskLevel
    reason: str
    rule_id: str = "default_deny"


class ErrorRecord(BaseModel):
    """Structured record of an execution or validation failure."""

    model_config = ConfigDict(extra="forbid")

    node: str
    tool_name: str | None = None
    error_category: str
    message: str
    recoverable: bool = True
    retry_count: int = 0
    timestamp: str = Field(default_factory=utc_now_iso)


class NormalizedToolCall(BaseModel):
    """Provider-agnostic representation of a tool call requested by an LLM."""

    model_config = ConfigDict(extra="forbid")

    call_id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class ModelResponse(BaseModel):
    """Provider-agnostic output of a single LLM generation call."""

    model_config = ConfigDict(extra="forbid")

    content: str = ""
    tool_calls: list[NormalizedToolCall] = Field(default_factory=list)
    reasoning_content: str = ""
    usage: dict[str, int] = Field(default_factory=dict)
    latency_ms: float = 0.0
    model_name: str = ""
    raw_finish_reason: str | None = None


class ApprovalRequest(BaseModel):
    """Payload surfaced when LangGraph pauses via interrupt() for human approval."""

    model_config = ConfigDict(extra="forbid")

    call_id: str
    tool_name: str
    arguments_redacted: dict[str, Any] = Field(default_factory=dict)
    permission_category: PermissionCategory
    risk_level: RiskLevel
    reason: str
    instructions: str = "Reply with 'approve' to proceed or 'reject' to cancel."


class ApprovalResponse(BaseModel):
    """Parsed human decision returned via Command(resume=...)."""

    model_config = ConfigDict(extra="forbid")

    approved: bool
    comment: str = ""

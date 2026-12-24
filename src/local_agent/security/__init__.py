"""Security layer: validators, default-deny permissions, and approval helpers."""

from local_agent.security.approval import ApprovalManager
from local_agent.security.permissions import PermissionPolicyEngine
from local_agent.security.validators import (
    PromptInjectionGuard,
    SecretRedactor,
    SensitiveFileDetector,
    URLValidator,
    ValidationError,
    WorkspacePathValidator,
)

__all__ = [
    "ApprovalManager",
    "PermissionPolicyEngine",
    "PromptInjectionGuard",
    "SecretRedactor",
    "SensitiveFileDetector",
    "URLValidator",
    "ValidationError",
    "WorkspacePathValidator",
]

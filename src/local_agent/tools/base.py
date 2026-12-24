"""Core tool contract and execution context shared by local and MCP tools."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from local_agent.config import AppConfig
from local_agent.schemas.models import (
    ArtifactRef,
    PermissionCategory,
    RiskLevel,
    ToolCategory,
)


@dataclass
class ToolContext:
    """Runtime dependencies injected into tool handlers."""

    workspace_root: Path
    config: AppConfig
    task_id: str = "default_task"
    call_id: str = "default_call"
    artifact_store: Any | None = None
    browser_manager: Any | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class BaseTool:
    """Unified tool definition required by the registry and model providers."""

    name: str
    description: str
    input_schema: type[BaseModel]
    output_schema: type[BaseModel]
    category: ToolCategory
    risk_level: RiskLevel
    required_permissions: list[PermissionCategory]
    timeout_seconds: float
    handler: Callable[[BaseModel, ToolContext], tuple[BaseModel, list[ArtifactRef], bool]]
    idempotent: bool = True
    source: str = "local"
    remote_name: str | None = None
    keywords: list[str] = field(default_factory=list)

    def to_openai_schema(self) -> dict[str, Any]:
        """Convert Pydantic input schema into standard function-calling JSON schema."""
        raw_schema = self.input_schema.model_json_schema()
        raw_schema.pop("title", None)
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": raw_schema,
            },
        }

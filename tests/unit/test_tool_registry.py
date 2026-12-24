"""Unit tests for ToolRegistry schema validation, execution, and timeouts."""

from __future__ import annotations

import time

from pydantic import BaseModel, ConfigDict

from local_agent.schemas.models import (
    ArtifactRef,
    PermissionCategory,
    RiskLevel,
    ToolCategory,
    ToolStatus,
)
from local_agent.tools.base import BaseTool, ToolContext
from local_agent.tools.registry import ToolRegistry


class EchoIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str


class EchoOut(BaseModel):
    model_config = ConfigDict(extra="forbid")
    echoed: str


def _echo(args: EchoIn, ctx: ToolContext) -> tuple[EchoOut, list[ArtifactRef], bool]:
    return EchoOut(echoed=args.text), [], False


def _slow(args: EchoIn, ctx: ToolContext) -> tuple[EchoOut, list[ArtifactRef], bool]:
    time.sleep(0.5)
    return EchoOut(echoed=args.text), [], False


def test_registry_executes_and_validates(isolated_config) -> None:
    reg = ToolRegistry()
    reg.register(
        BaseTool(
            name="echo",
            description="Echo text",
            input_schema=EchoIn,
            output_schema=EchoOut,
            category=ToolCategory.GENERAL,
            risk_level=RiskLevel.LOW,
            required_permissions=[PermissionCategory.READ_ONLY],
            timeout_seconds=2.0,
            handler=_echo,  # type: ignore[arg-type]
        )
    )
    ctx = ToolContext(workspace_root=isolated_config.workspace_dir, config=isolated_config)
    ok = reg.execute("echo", {"text": "hi"}, ctx)
    assert ok.status == ToolStatus.SUCCESS
    assert ok.data == {"echoed": "hi"}

    bad = reg.execute("echo", {"unexpected": 1}, ctx)
    assert bad.status == ToolStatus.ERROR
    assert bad.error_category == "validation_error"

    missing = reg.execute("nope", {}, ctx)
    assert missing.status == ToolStatus.ERROR
    assert missing.error_category == "unknown_tool"


def test_registry_enforces_timeout(isolated_config) -> None:
    reg = ToolRegistry()
    reg.register(
        BaseTool(
            name="slow",
            description="Slow tool",
            input_schema=EchoIn,
            output_schema=EchoOut,
            category=ToolCategory.GENERAL,
            risk_level=RiskLevel.LOW,
            required_permissions=[PermissionCategory.READ_ONLY],
            timeout_seconds=0.1,
            handler=_slow,  # type: ignore[arg-type]
        )
    )
    ctx = ToolContext(workspace_root=isolated_config.workspace_dir, config=isolated_config)
    res = reg.execute("slow", {"text": "wait"}, ctx)
    assert res.status == ToolStatus.TIMEOUT
    assert res.error_category == "timeout"

"""Top-level picklable worker fixture for Windows `spawn` process-isolation timeout tests."""

from __future__ import annotations

import os
import time
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from local_agent.schemas.models import ArtifactRef
from local_agent.tools.base import ToolContext


class IsolatedSlowIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    started_file: str
    late_file: str
    sleep_seconds: float = 4.0


class IsolatedSlowOut(BaseModel):
    model_config = ConfigDict(extra="forbid")
    done: bool


def uncooperative_slow_handler(
    args: IsolatedSlowIn, ctx: ToolContext
) -> tuple[IsolatedSlowOut, list[ArtifactRef], bool]:
    """Ignores cancel_event, records its PID to started_file, sleeps, then writes late_file."""
    Path(args.started_file).write_text(str(os.getpid()), encoding="utf-8")
    time.sleep(args.sleep_seconds)
    Path(args.late_file).write_text("LATE_WRITE_OCCURRED", encoding="utf-8")
    return IsolatedSlowOut(done=True), [], False

"""Structured local logging powered by Loguru with automatic secret redaction."""

from __future__ import annotations

import contextlib
import json
import os
import sys
from pathlib import Path
from typing import Any

from loguru import logger

from local_agent.config import LoggingConfig
from local_agent.security.validators import SecretRedactor

_CONFIGURED = False
_ACTIVE_LOG_PATH: Path | None = None
_FILE_SINK_ID: int | None = None


def close_logging_sinks() -> None:
    """Release the active Loguru file sink so Windows temp directories can be removed cleanly."""
    global _CONFIGURED, _ACTIVE_LOG_PATH, _FILE_SINK_ID
    if _FILE_SINK_ID is not None:
        with contextlib.suppress(ValueError):
            logger.remove(_FILE_SINK_ID)
        _FILE_SINK_ID = None
    _ACTIVE_LOG_PATH = None
    _CONFIGURED = False


def configure_logging(config: LoggingConfig, force: bool = False) -> None:
    """Configure console + JSONL file sinks and optional LangSmith env toggle."""
    global _CONFIGURED, _ACTIVE_LOG_PATH, _FILE_SINK_ID
    target_path = config.jsonl_log_path.resolve()
    if _CONFIGURED and not force and target_path == _ACTIVE_LOG_PATH:
        return

    logger.remove()
    target_path.parent.mkdir(parents=True, exist_ok=True)

    logger.add(
        sys.stderr,
        level=config.console_level.upper(),
        format="<level>{level: <7}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan> - <level>{message}</level>",
        colorize=False,
    )
    _FILE_SINK_ID = logger.add(
        str(target_path),
        level=config.level.upper(),
        serialize=True,
        rotation=config.rotation,
        retention=config.retention,
        encoding="utf-8",
        enqueue=False,
    )
    _ACTIVE_LOG_PATH = target_path

    # Optional LangSmith integration (disabled by default for local privacy)
    if config.langsmith_enabled:
        os.environ["LANGCHAIN_TRACING_V2"] = "true"
        os.environ["LANGCHAIN_PROJECT"] = config.langsmith_project
    else:
        os.environ.setdefault("LANGCHAIN_TRACING_V2", "false")

    _CONFIGURED = True


class AgentAuditLogger:
    """Emits structured, secret-redacted audit records for node and tool execution."""

    def __init__(self, history_store: Any | None = None) -> None:
        self._history_store = history_store

    def log_event(
        self,
        *,
        session_id: str,
        task_id: str,
        node: str,
        status: str,
        selected_tool: str | None = None,
        arguments: dict[str, Any] | None = None,
        latency_ms: float = 0.0,
        error_category: str | None = None,
        retry_count: int = 0,
        token_usage: dict[str, int] | None = None,
        details: str = "",
    ) -> dict[str, Any]:
        redacted_args = SecretRedactor.redact_value(arguments or {})
        redacted_details = SecretRedactor.redact_text(details)
        event: dict[str, Any] = {
            "session_id": session_id,
            "task_id": task_id,
            "node": node,
            "selected_tool": selected_tool,
            "arguments_redacted": redacted_args,
            "status": status,
            "latency_ms": round(latency_ms, 2),
            "error_category": error_category,
            "retry_count": retry_count,
            "token_usage": token_usage or {},
            "details": redacted_details,
        }
        logger.bind(**event).info(json.dumps(event, ensure_ascii=False))
        if self._history_store is not None:
            try:
                self._history_store.record_audit_event(event)
            except Exception as exc:  # pragma: no cover - never crash agent on audit DB issue
                logger.warning(f"Failed to persist audit event to SQLite: {exc}")
        return event

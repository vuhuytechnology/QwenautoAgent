"""Observability layer: structured local JSONL logging and optional LangSmith hook."""

from local_agent.observability.logging import AgentAuditLogger, configure_logging

__all__ = ["AgentAuditLogger", "configure_logging"]

"""LangGraph workflow assembly and high-level AgentRunner lifecycle manager."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Any

from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from local_agent.agent.nodes import (
    make_context_manager_node,
    make_error_handler_node,
    make_final_response_node,
    make_human_approval_node,
    make_input_handler_node,
    make_permission_guard_node,
    make_planner_node,
    make_result_validator_node,
    make_tool_executor_node,
    make_tool_selector_node,
)
from local_agent.agent.routing import (
    route_after_error_handler,
    route_after_human_approval,
    route_after_input,
    route_after_permission_guard,
    route_after_result_validator,
    route_after_tool_selector,
)
from local_agent.agent.state import AgentState
from local_agent.config import AppConfig, load_config
from local_agent.context.manager import ContextManager
from local_agent.mcp.client import register_mcp_tools
from local_agent.memory.checkpoint import CheckpointManager
from local_agent.memory.storage import ArtifactStore, TaskHistoryStore
from local_agent.models.provider import BaseModelProvider, ModelFactory
from local_agent.observability.logging import (
    AgentAuditLogger,
    close_logging_sinks,
    configure_logging,
)
from local_agent.schemas.models import TaskStatus, ToolCategory
from local_agent.security.permissions import PermissionPolicyEngine
from local_agent.tools.app_installer import (
    DEFAULT_OFFICIAL_APP_CATALOG,
    register_app_installer_tools,
)
from local_agent.tools.applications import register_application_tools
from local_agent.tools.browser import BrowserSessionManager, register_browser_tools
from local_agent.tools.filesystem import register_filesystem_tools
from local_agent.tools.registry import ToolRegistry
from local_agent.tools.terminal import register_terminal_tools
from local_agent.tools.web_research import register_web_research_tools


@dataclass
class AgentDependencies:
    """Explicit dependency container injected into LangGraph nodes."""

    config: AppConfig
    model_provider: BaseModelProvider
    tool_registry: ToolRegistry
    permission_engine: PermissionPolicyEngine
    context_manager: ContextManager
    audit_logger: AgentAuditLogger
    history_store: TaskHistoryStore | None = None
    artifact_store: ArtifactStore | None = None
    browser_manager: BrowserSessionManager | None = None

    def load_prompt(self, filename: str) -> str:
        path = self.config.prompts_dir / filename
        if path.is_file():
            return path.read_text(encoding="utf-8")
        return ""


def build_agent_graph(deps: AgentDependencies, checkpointer: Any = None) -> Any:
    """Construct and compile the 10-node LangGraph execution workflow."""
    graph = StateGraph(AgentState)

    graph.add_node("input_handler", make_input_handler_node(deps))
    graph.add_node("planner", make_planner_node(deps))
    graph.add_node("context_manager", make_context_manager_node(deps))
    graph.add_node("tool_selector", make_tool_selector_node(deps))
    graph.add_node("permission_guard", make_permission_guard_node(deps))
    graph.add_node("human_approval", make_human_approval_node(deps))
    graph.add_node("tool_executor", make_tool_executor_node(deps))
    graph.add_node("result_validator", make_result_validator_node(deps))
    graph.add_node("error_handler", make_error_handler_node(deps))
    graph.add_node("final_response", make_final_response_node(deps))

    graph.add_edge(START, "input_handler")
    graph.add_conditional_edges("input_handler", route_after_input)
    graph.add_edge("planner", "context_manager")
    graph.add_edge("context_manager", "tool_selector")
    graph.add_conditional_edges("tool_selector", route_after_tool_selector)
    graph.add_conditional_edges("permission_guard", route_after_permission_guard)
    graph.add_conditional_edges("human_approval", route_after_human_approval)
    graph.add_edge("tool_executor", "result_validator")
    graph.add_conditional_edges("result_validator", route_after_result_validator)
    graph.add_conditional_edges("error_handler", route_after_error_handler)
    graph.add_edge("final_response", END)

    return graph.compile(checkpointer=checkpointer)


def build_default_registry(config: AppConfig) -> ToolRegistry:
    """Register all MVP tools plus allowlisted tools from enabled stdio MCP servers."""
    registry = ToolRegistry()
    register_filesystem_tools(registry, default_timeout=config.agent.default_tool_timeout)
    register_browser_tools(registry, default_timeout=config.agent.default_tool_timeout)
    register_web_research_tools(registry, default_timeout=config.agent.default_tool_timeout)
    register_terminal_tools(registry, default_timeout=config.agent.default_tool_timeout)
    register_application_tools(registry, default_timeout=config.agent.default_tool_timeout)
    register_app_installer_tools(registry, default_timeout=config.agent.default_tool_timeout)
    desktop_aliases = {app.alias for app in config.security.allowed_applications} | set(
        DEFAULT_OFFICIAL_APP_CATALOG.keys()
    )
    for tool in registry.list_tools(categories=[ToolCategory.DESKTOP]):
        existing = {k.casefold() for k in tool.keywords}
        for alias in sorted(desktop_aliases):
            if alias.casefold() not in existing:
                tool.keywords.append(alias)
    if config.mcp.enabled:
        register_mcp_tools(
            registry,
            config.mcp,
            default_timeout=config.agent.default_tool_timeout,
        )
    return registry


class AgentRunner:
    """High-level entry point managing agent resources, runs, interrupts, and clean shutdown."""

    def __init__(
        self,
        config: AppConfig | None = None,
        *,
        model_provider: BaseModelProvider | None = None,
        tool_registry: ToolRegistry | None = None,
        in_memory_checkpoint: bool = False,
        enable_browser: bool = True,
    ) -> None:
        self.config = config or load_config()
        self.config.ensure_runtime_dirs()
        configure_logging(self.config.logging)

        self.history_store = TaskHistoryStore(self.config.memory.state_db_path)
        self.artifact_store = ArtifactStore(
            self.config.memory.artifacts_dir, history_store=self.history_store
        )
        if in_memory_checkpoint:
            mem_cfg = self.config.memory.model_copy(update={"in_memory_only": True})
        else:
            mem_cfg = self.config.memory
        self.checkpoint_manager = CheckpointManager(mem_cfg)

        self.browser_manager = (
            BrowserSessionManager(
                self.config.browser,
                allow_localhost=self.config.security.allow_localhost_browser,
            )
            if enable_browser
            else None
        )
        self.tool_registry = tool_registry or build_default_registry(self.config)
        self.model_provider = model_provider or ModelFactory.create(self.config.model)
        self.permission_engine = PermissionPolicyEngine(
            self.config.security, self.config.workspace_dir
        )
        self.context_manager = ContextManager(self.config.model, self.config.agent)
        self.audit_logger = AgentAuditLogger(history_store=self.history_store)

        self.deps = AgentDependencies(
            config=self.config,
            model_provider=self.model_provider,
            tool_registry=self.tool_registry,
            permission_engine=self.permission_engine,
            context_manager=self.context_manager,
            audit_logger=self.audit_logger,
            history_store=self.history_store,
            artifact_store=self.artifact_store,
            browser_manager=self.browser_manager,
        )
        self.graph = build_agent_graph(self.deps, checkpointer=self.checkpoint_manager.checkpointer)

    def _thread_config(self, session_id: str) -> dict[str, Any]:
        return {
            "configurable": {"thread_id": session_id},
            "recursion_limit": max(60, self.config.agent.max_iterations * 6),
        }

    def _snapshot_result(self, session_id: str) -> dict[str, Any]:
        cfg = self._thread_config(session_id)
        snapshot = self.graph.get_state(cfg)
        values = dict(snapshot.values or {})
        interrupts = [i.value for i in (snapshot.interrupts or [])]
        if interrupts:
            values["task_status"] = TaskStatus.AWAITING_APPROVAL.value
            values["pending_interrupt"] = interrupts[0]
        else:
            values["pending_interrupt"] = None
        return values

    def run(
        self,
        user_input: str,
        *,
        session_id: str | None = None,
        task_id: str | None = None,
    ) -> dict[str, Any]:
        sid = session_id or f"sess_{uuid.uuid4().hex[:10]}"
        tid = task_id or f"task_{uuid.uuid4().hex[:10]}"
        initial_state: AgentState = {
            "session_id": sid,
            "task_id": tid,
            "user_input": user_input,
        }
        self.graph.invoke(initial_state, config=self._thread_config(sid))
        return self._snapshot_result(sid)

    def resume(self, session_id: str, decision: Any) -> dict[str, Any]:
        self.graph.invoke(Command(resume=decision), config=self._thread_config(session_id))
        return self._snapshot_result(session_id)

    def get_state(self, session_id: str) -> dict[str, Any]:
        return self._snapshot_result(session_id)

    def close(self) -> None:
        """Close browser and SQLite resources cleanly (avoids Windows file locks)."""
        if self.browser_manager is not None:
            self.browser_manager.shutdown()
        self.checkpoint_manager.close()
        self.history_store.close()
        close_logging_sinks()

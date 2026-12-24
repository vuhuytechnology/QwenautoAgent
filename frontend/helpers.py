"""Pure, unit-testable helper functions for the Streamlit frontend UI."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from local_agent.config import AppConfig
from local_agent.memory.storage import TaskHistoryStore
from local_agent.models.provider import ModelFactory
from local_agent.security.validators import (
    SecretRedactor,
    SensitiveFileDetector,
    ValidationError,
    WorkspacePathValidator,
)
from local_agent.tools.registry import ToolRegistry


def discover_mcp_configs(project_root: Path) -> list[Path]:
    """List available `configs/mcp*.yaml` configuration files in sorted order."""
    configs_dir = project_root / "configs"
    if not configs_dir.is_dir():
        return []
    return sorted(p for p in configs_dir.glob("mcp*.yaml") if p.is_file())


def collect_system_health(config: AppConfig) -> dict[str, Any]:
    """Collect local Ollama, Playwright Chromium, MCP, and emergency-stop status."""
    try:
        provider = ModelFactory.create(config.model)
        ollama = provider.health_check()
    except Exception as exc:
        ollama = {
            "server_reachable": False,
            "model_available": False,
            "error": SecretRedactor.redact_text(str(exc)),
        }

    playwright_ok = False
    playwright_path = ""
    try:
        from playwright.sync_api import sync_playwright

        with sync_playwright() as p:
            exe = Path(p.chromium.executable_path)
            playwright_ok = exe.is_file()
            playwright_path = str(exe)
    except Exception as exc:
        playwright_path = SecretRedactor.redact_text(str(exc))

    enabled_servers = [s.name for s in config.mcp.servers if config.mcp.enabled and s.enabled]
    return {
        "model": config.model.model,
        "ollama_reachable": bool(ollama.get("server_reachable")),
        "model_available": bool(ollama.get("model_available")),
        "ollama_detail": ollama,
        "playwright_ready": playwright_ok,
        "playwright_path": playwright_path,
        "mcp_enabled": bool(config.mcp.enabled),
        "mcp_servers": enabled_servers,
        "emergency_stop_active": config.security.emergency_stop_file.exists(),
    }


def format_tool_rows(registry: ToolRegistry) -> list[dict[str, str]]:
    """Convert registered tools into flat rows safe for tabular display."""
    rows: list[dict[str, str]] = []
    for tool in registry.list_tools():
        rows.append(
            {
                "name": tool.name,
                "source": tool.source,
                "category": tool.category.value,
                "risk": tool.risk_level.value,
                "permissions": ", ".join(p.value for p in tool.required_permissions),
                "idempotent": "yes" if tool.idempotent else "no",
                "description": tool.description,
            }
        )
    return rows


def list_workspace_files(
    workspace_dir: Path, sensitive_patterns: list[str] | None = None
) -> list[dict[str, Any]]:
    """Recursively list non-sensitive files inside the configured workspace."""
    root = workspace_dir.resolve()
    if not root.is_dir():
        return []
    detector = SensitiveFileDetector(sensitive_patterns)
    items: list[dict[str, Any]] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if detector.is_sensitive(path):
            continue
        try:
            rel = path.relative_to(root).as_posix()
            size = path.stat().st_size
        except OSError:
            continue
        items.append({"rel_path": rel, "abs_path": path, "size_bytes": size})
    return items


def safe_save_upload(
    workspace_dir: Path,
    filename: str,
    data: bytes,
    sensitive_patterns: list[str] | None = None,
) -> Path:
    """Validate and save an uploaded file inside the workspace, blocking escapes and secrets."""
    validator = WorkspacePathValidator(workspace_dir)
    detector = SensitiveFileDetector(sensitive_patterns)
    clean_name = Path(filename.replace("\\", "/")).name if "/" not in filename and "\\" not in filename else filename
    resolved = validator.validate(clean_name, allow_root=False)
    if detector.is_sensitive(resolved):
        raise ValidationError(f"Uploading sensitive file '{resolved.name}' is blocked by policy.")
    resolved.parent.mkdir(parents=True, exist_ok=True)
    resolved.write_bytes(data)
    return resolved


def load_session_turns(
    history_store: TaskHistoryStore, session_id: str, limit: int = 50
) -> list[dict[str, Any]]:
    """Return persisted task turns for a session in chronological order."""
    tasks = history_store.list_tasks(session_id=session_id, limit=limit)
    tasks.reverse()
    turns: list[dict[str, Any]] = []
    for task in tasks:
        turns.append(
            {
                "task_id": task.get("task_id", ""),
                "user_input": task.get("user_input", ""),
                "final_response": SecretRedactor.redact_text(str(task.get("final_response", ""))),
                "task_status": task.get("status", ""),
                "iteration_count": int(task.get("iteration_count", 0)),
                "updated_at": task.get("updated_at", ""),
                "task_plan": [],
                "tool_results": [],
                "generated_artifacts": [
                    a.model_dump(mode="json")
                    for a in history_store.list_artifacts(str(task.get("task_id", "")))
                ],
            }
        )
    return turns

"""Typed configuration loader combining YAML defaults, .env, and environment variables."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field, field_validator, model_validator

from local_agent.schemas.models import PermissionCategory, RiskLevel

_MCP_SERVER_NAME_RE = re.compile(r"^[A-Za-z0-9_-]+$")


def _default_project_root() -> Path:
    """Locate the repository root relative to this module."""
    return Path(__file__).resolve().parents[2]


class ModelConfig(BaseModel):
    """Configuration for the LLM provider."""

    provider: str = "ollama"
    model: str = "qwen3.5:4b"
    quantization: str = "Q4_K_M"
    base_url: str = "http://localhost:11434"
    context_window: int = Field(default=8192, ge=1024, le=131072)
    temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    num_predict: int = Field(default=1024, ge=64, le=16384)
    request_timeout: float = Field(default=120.0, gt=0.0)
    reasoning: bool = False


class AgentConfig(BaseModel):
    """Configuration governing agent loop execution limits."""

    max_iterations: int = Field(default=20, ge=1, le=200)
    max_retries: int = Field(default=3, ge=0, le=10)
    default_tool_timeout: float = Field(default=30.0, gt=0.0, le=600.0)
    max_output_chars: int = Field(default=4000, ge=200, le=50000)
    max_file_size_bytes: int = Field(default=524_288, ge=1024, le=50_000_000)
    max_history_messages: int = Field(default=12, ge=4, le=100)
    context_budget_ratio: float = Field(default=0.80, gt=0.2, le=0.98)
    enable_llm_planner: bool = True
    enable_llm_final_response: bool = True


class ApplicationSpec(BaseModel):
    """Allowlisted desktop application entry permitted for open/close tools."""

    alias: str
    executable: str
    launch_args: list[str] = Field(default_factory=list)
    process_names: list[str] = Field(default_factory=list)
    allow_close: bool = True
    allow_force_fallback: bool = True
    winget_id: str | None = None
    official_url: str | None = None

    @field_validator("alias")
    @classmethod
    def _normalize_alias(cls, value: str) -> str:
        cleaned = value.strip().lower()
        if not cleaned:
            raise ValueError("Application alias must not be empty.")
        return cleaned

    @field_validator("executable")
    @classmethod
    def _validate_executable(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Application executable must not be empty.")
        return cleaned


def _default_allowed_applications() -> list[ApplicationSpec]:
    return [
        ApplicationSpec(alias="notepad", executable="notepad.exe", process_names=["notepad.exe"]),
        ApplicationSpec(
            alias="calculator",
            executable="calc.exe",
            process_names=["CalculatorApp.exe", "Calculator.exe", "calc.exe"],
        ),
        ApplicationSpec(alias="paint", executable="mspaint.exe", process_names=["mspaint.exe"]),
        ApplicationSpec(
            alias="explorer",
            executable="explorer.exe",
            process_names=["explorer.exe"],
            allow_close=False,
        ),
        ApplicationSpec(alias="vscode", executable="code", process_names=["Code.exe"]),
        ApplicationSpec(alias="edge", executable="msedge.exe", process_names=["msedge.exe"]),
        ApplicationSpec(alias="discord", executable="%LOCALAPPDATA%/Discord/Discord.exe", process_names=["Discord.exe"]),
        ApplicationSpec(alias="chrome", executable="chrome.exe", process_names=["chrome.exe"]),
    ]


class SecurityConfig(BaseModel):
    """Default-deny security and permission settings."""

    default_policy: str = "deny"
    human_approval_enabled: bool = True
    allowed_categories: list[PermissionCategory] = Field(
        default_factory=lambda: [
            PermissionCategory.READ_ONLY,
            PermissionCategory.WORKSPACE_WRITE,
            PermissionCategory.BROWSER_NAVIGATION,
            PermissionCategory.RESTRICTED_COMMAND,
        ]
    )
    approval_required_categories: list[PermissionCategory] = Field(
        default_factory=lambda: [PermissionCategory.EXTERNAL_SIDE_EFFECT]
    )
    denied_categories: list[PermissionCategory] = Field(
        default_factory=lambda: [
            PermissionCategory.DESTRUCTIVE_ACTION,
            PermissionCategory.SENSITIVE_DATA_ACCESS,
        ]
    )
    allow_restricted_terminal: bool = True
    allow_overwrite_with_approval: bool = True
    allow_localhost_browser: bool = False
    emergency_stop_file: Path = Path("storage/STOP")
    sensitive_file_patterns: list[str] = Field(
        default_factory=lambda: [
            ".env",
            ".env.*",
            "*.pem",
            "*.key",
            "*.pfx",
            "*.p12",
            "id_rsa*",
            "id_ed25519*",
            "*credentials*",
            "*secret*",
            "*cookies*",
            "Login Data",
            "Web Data",
            "Cookies",
        ]
    )
    allowed_applications: list[ApplicationSpec] = Field(
        default_factory=_default_allowed_applications
    )

    def get_application(self, app_name: str) -> ApplicationSpec | None:
        """Case-insensitive lookup of an allowlisted application by alias."""
        key = app_name.strip().lower()
        for spec in self.allowed_applications:
            if spec.alias == key:
                return spec
        return None


class BrowserConfig(BaseModel):
    """Playwright browser session configuration."""

    headless: bool = True
    navigation_timeout_ms: int = Field(default=20_000, ge=1000, le=120_000)
    action_timeout_ms: int = Field(default=10_000, ge=1000, le=60_000)
    profile_dir: Path = Path("storage/browser_profile")
    max_content_chars: int = Field(default=5000, ge=500, le=50_000)
    max_interactive_elements: int = Field(default=60, ge=5, le=300)
    viewport_width: int = Field(default=1280, ge=640, le=3840)
    viewport_height: int = Field(default=800, ge=480, le=2160)
    allow_downloads: bool = False


class MemoryConfig(BaseModel):
    """Persistence and LangGraph checkpointing settings."""

    enable_sqlite_checkpoints: bool = True
    checkpoint_db_path: Path = Path("storage/checkpoints.db")
    state_db_path: Path = Path("storage/agent_state.db")
    artifacts_dir: Path = Path("storage/artifacts")
    in_memory_only: bool = False


class LoggingConfig(BaseModel):
    """Observability and local structured logging configuration."""

    level: str = "INFO"
    console_level: str = "WARNING"
    jsonl_log_path: Path = Path("logs/agent.jsonl")
    rotation: str = "10 MB"
    retention: str = "7 days"
    langsmith_enabled: bool = False
    langsmith_project: str = "local-computer-agent"


class MCPToolPolicyConfig(BaseModel):
    """Allowlist entry and permission policy for a single MCP tool."""

    name: str
    required_permissions: list[PermissionCategory] = Field(
        default_factory=lambda: [PermissionCategory.EXTERNAL_SIDE_EFFECT]
    )
    risk_level: RiskLevel = RiskLevel.HIGH
    idempotent: bool | None = None
    timeout_seconds: float | None = Field(default=None, gt=0.0, le=600.0)
    keywords: list[str] = Field(default_factory=list)

    @field_validator("name")
    @classmethod
    def _validate_tool_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("MCP tool name must not be empty.")
        return cleaned

    def resolved_idempotent(self) -> bool:
        if self.idempotent is not None:
            return self.idempotent
        return self.required_permissions == [PermissionCategory.READ_ONLY]


class MCPServerConfig(BaseModel):
    """Configuration for a single stdio MCP server (env var NAMES only, never secret values)."""

    name: str
    enabled: bool = True
    transport: Literal["stdio"] = "stdio"
    command: str
    args: list[str] = Field(default_factory=list)
    env_vars: list[str] = Field(default_factory=list)
    cwd: str | None = None
    startup_timeout_seconds: float = Field(default=15.0, gt=0.0, le=120.0)
    allowed_tools: list[MCPToolPolicyConfig] = Field(default_factory=list)

    @field_validator("name")
    @classmethod
    def _validate_server_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned or not _MCP_SERVER_NAME_RE.match(cleaned) or "__" in cleaned:
            raise ValueError(
                f"Invalid MCP server name '{value}'. Use only [A-Za-z0-9_-] without '__'."
            )
        return cleaned

    @field_validator("command")
    @classmethod
    def _validate_command(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("MCP server command must not be empty.")
        return cleaned

    @field_validator("env_vars")
    @classmethod
    def _validate_env_vars(cls, values: list[str]) -> list[str]:
        cleaned: list[str] = []
        for raw in values:
            name = raw.strip()
            if not name or "=" in name:
                raise ValueError(
                    "MCP server 'env_vars' must contain environment variable NAMES only, not KEY=VALUE pairs."
                )
            cleaned.append(name)
        return cleaned

    @model_validator(mode="after")
    def _validate_unique_allowed_tools(self) -> MCPServerConfig:
        seen: set[str] = set()
        for entry in self.allowed_tools:
            if entry.name in seen:
                raise ValueError(
                    f"Duplicate tool '{entry.name}' in allowed_tools for MCP server '{self.name}'."
                )
            seen.add(entry.name)
        return self


class MCPConfig(BaseModel):
    """Top-level MCP integration configuration (disabled by default)."""

    enabled: bool = False
    servers: list[MCPServerConfig] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_unique_servers(self) -> MCPConfig:
        seen: set[str] = set()
        for srv in self.servers:
            if srv.name in seen:
                raise ValueError(f"Duplicate MCP server name '{srv.name}'.")
            seen.add(srv.name)
        return self


class AppConfig(BaseModel):
    """Top-level validated application configuration."""

    project_root: Path
    workspace_dir: Path
    storage_dir: Path
    logs_dir: Path
    prompts_dir: Path
    model: ModelConfig = Field(default_factory=ModelConfig)
    agent: AgentConfig = Field(default_factory=AgentConfig)
    security: SecurityConfig = Field(default_factory=SecurityConfig)
    browser: BrowserConfig = Field(default_factory=BrowserConfig)
    memory: MemoryConfig = Field(default_factory=MemoryConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    mcp: MCPConfig = Field(default_factory=MCPConfig)

    def ensure_runtime_dirs(self) -> None:
        """Create required runtime directories if missing."""
        for directory in (
            self.workspace_dir,
            self.storage_dir,
            self.logs_dir,
            self.memory.artifacts_dir,
            self.browser.profile_dir,
            self.memory.checkpoint_db_path.parent,
            self.memory.state_db_path.parent,
            self.logging.jsonl_log_path.parent,
        ):
            directory.mkdir(parents=True, exist_ok=True)


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return raw if isinstance(raw, dict) else {}


def _resolve_path(base: Path, raw: str | Path) -> Path:
    path = Path(raw)
    return path if path.is_absolute() else (base / path).resolve()


def _rebase_default_dir(raw: str | Path, default_prefix: str, target_dir: Path, project_root: Path) -> Path:
    """Rebase relative paths under `default_prefix/` onto `target_dir` when overridden via env."""
    path = Path(raw)
    if path.is_absolute():
        return path
    if path.parts and path.parts[0].lower() == default_prefix.lower():
        return (target_dir.joinpath(*path.parts[1:])).resolve()
    return (project_root / path).resolve()


def _parse_bool(value: str | None) -> bool | None:
    if value is None:
        return None
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    return None


def load_config(
    project_root: Path | None = None,
    load_env_file: bool = True,
    mcp_config_path: Path | None = None,
) -> AppConfig:
    """Load and validate configuration from YAML files and environment overrides."""
    root = (project_root or _default_project_root()).resolve()
    if load_env_file:
        env_path = root / ".env"
        if env_path.is_file():
            load_dotenv(env_path, override=False)

    configs_dir = root / "configs"
    model_data = _load_yaml(configs_dir / "model.yaml")
    agent_data = _load_yaml(configs_dir / "agent.yaml")
    security_data = _load_yaml(configs_dir / "permissions.yaml")
    browser_data = _load_yaml(configs_dir / "browser.yaml")
    memory_data = _load_yaml(configs_dir / "memory.yaml")
    logging_data = _load_yaml(configs_dir / "logging.yaml")

    if mcp_config_path is not None:
        mcp_file = _resolve_path(root, mcp_config_path)
    elif env_mcp_path := os.getenv("LOCAL_AGENT_MCP_CONFIG"):
        mcp_file = _resolve_path(root, env_mcp_path)
    else:
        mcp_file = configs_dir / "mcp.yaml"
    mcp_data = _load_yaml(mcp_file)

    # Environment variable overrides
    if v := os.getenv("OLLAMA_BASE_URL"):
        model_data["base_url"] = v
    if v := os.getenv("LOCAL_AGENT_MODEL"):
        model_data["model"] = v
    if v := os.getenv("LOCAL_AGENT_MODEL_TEMPERATURE"):
        model_data["temperature"] = float(v)
    if v := os.getenv("LOCAL_AGENT_MODEL_CONTEXT_WINDOW"):
        model_data["context_window"] = int(v)
    if (b := _parse_bool(os.getenv("LOCAL_AGENT_MODEL_REASONING"))) is not None:
        model_data["reasoning"] = b

    if v := os.getenv("LOCAL_AGENT_MAX_ITERATIONS"):
        agent_data["max_iterations"] = int(v)
    if v := os.getenv("LOCAL_AGENT_MAX_RETRIES"):
        agent_data["max_retries"] = int(v)
    if v := os.getenv("LOCAL_AGENT_TOOL_TIMEOUT"):
        agent_data["default_tool_timeout"] = float(v)

    if (b := _parse_bool(os.getenv("LOCAL_AGENT_BROWSER_HEADLESS"))) is not None:
        browser_data["headless"] = b
    if (b := _parse_bool(os.getenv("LOCAL_AGENT_ALLOW_RESTRICTED_TERMINAL"))) is not None:
        security_data["allow_restricted_terminal"] = b
    if (b := _parse_bool(os.getenv("LANGSMITH_ENABLED"))) is not None:
        logging_data["langsmith_enabled"] = b
    if v := os.getenv("LANGSMITH_PROJECT"):
        logging_data["langsmith_project"] = v
    if (b := _parse_bool(os.getenv("LOCAL_AGENT_MCP_ENABLED"))) is not None:
        mcp_data["enabled"] = b

    workspace_dir = _resolve_path(root, os.getenv("LOCAL_AGENT_WORKSPACE_DIR", "workspace"))
    storage_dir = _resolve_path(root, os.getenv("LOCAL_AGENT_STORAGE_DIR", "storage"))
    logs_dir = _resolve_path(root, os.getenv("LOCAL_AGENT_LOGS_DIR", "logs"))
    prompts_dir = _resolve_path(root, "prompts")

    security_cfg = SecurityConfig(**security_data)
    security_cfg.emergency_stop_file = _rebase_default_dir(
        security_cfg.emergency_stop_file, "storage", storage_dir, root
    )

    browser_cfg = BrowserConfig(**browser_data)
    browser_cfg.profile_dir = _rebase_default_dir(
        browser_cfg.profile_dir, "storage", storage_dir, root
    )

    memory_cfg = MemoryConfig(**memory_data)
    memory_cfg.checkpoint_db_path = _rebase_default_dir(
        memory_cfg.checkpoint_db_path, "storage", storage_dir, root
    )
    memory_cfg.state_db_path = _rebase_default_dir(
        memory_cfg.state_db_path, "storage", storage_dir, root
    )
    memory_cfg.artifacts_dir = _rebase_default_dir(
        memory_cfg.artifacts_dir, "storage", storage_dir, root
    )

    logging_cfg = LoggingConfig(**logging_data)
    logging_cfg.jsonl_log_path = _rebase_default_dir(
        logging_cfg.jsonl_log_path, "logs", logs_dir, root
    )

    return AppConfig(
        project_root=root,
        workspace_dir=workspace_dir,
        storage_dir=storage_dir,
        logs_dir=logs_dir,
        prompts_dir=prompts_dir,
        model=ModelConfig(**model_data),
        agent=AgentConfig(**agent_data),
        security=security_cfg,
        browser=browser_cfg,
        memory=memory_cfg,
        logging=logging_cfg,
        mcp=MCPConfig(**mcp_data),
    )

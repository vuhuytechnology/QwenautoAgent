"""Shared pytest fixtures for isolated unit and integration tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from local_agent.config import AppConfig, load_config


@pytest.fixture
def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


@pytest.fixture
def isolated_config(tmp_path: Path, project_root: Path) -> AppConfig:
    """Create an isolated AppConfig redirecting all mutable paths into tmp_path."""
    base = load_config(project_root=project_root, load_env_file=False)
    ws = tmp_path / "workspace"
    storage = tmp_path / "storage"
    logs = tmp_path / "logs"
    ws.mkdir(parents=True, exist_ok=True)
    storage.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)

    return AppConfig(
        project_root=project_root,
        workspace_dir=ws,
        storage_dir=storage,
        logs_dir=logs,
        prompts_dir=base.prompts_dir,
        model=base.model.model_copy(),
        agent=base.agent.model_copy(update={"enable_llm_planner": False}),
        security=base.security.model_copy(
            update={"emergency_stop_file": storage / "STOP"}
        ),
        browser=base.browser.model_copy(
            update={"profile_dir": storage / "browser_profile"}
        ),
        memory=base.memory.model_copy(
            update={
                "checkpoint_db_path": storage / "checkpoints.db",
                "state_db_path": storage / "agent_state.db",
                "artifacts_dir": storage / "artifacts",
            }
        ),
        logging=base.logging.model_copy(
            update={"jsonl_log_path": logs / "test_agent.jsonl"}
        ),
    )

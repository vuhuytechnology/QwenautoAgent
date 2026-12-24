"""Unit tests for typed configuration loading and overrides."""

from __future__ import annotations

from pathlib import Path

from local_agent.config import load_config


def test_load_default_config(project_root: Path) -> None:
    cfg = load_config(project_root=project_root, load_env_file=False)
    assert cfg.model.provider == "ollama"
    assert cfg.model.model == "qwen3.5:4b"
    assert cfg.model.context_window == 8192
    assert cfg.model.temperature == 0.1
    assert cfg.agent.max_iterations == 20
    assert cfg.agent.max_retries == 3
    assert cfg.security.default_policy == "deny"
    assert cfg.logging.langsmith_enabled is False


def test_env_overrides(monkeypatch, project_root: Path) -> None:
    monkeypatch.setenv("LOCAL_AGENT_MODEL", "qwen3.5:custom")
    monkeypatch.setenv("LOCAL_AGENT_MAX_ITERATIONS", "12")
    monkeypatch.setenv("LOCAL_AGENT_MODEL_REASONING", "true")
    cfg = load_config(project_root=project_root, load_env_file=False)
    assert cfg.model.model == "qwen3.5:custom"
    assert cfg.agent.max_iterations == 12
    assert cfg.model.reasoning is True

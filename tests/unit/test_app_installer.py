"""Unit and workflow tests for missing-app detection and mandatory-approval official downloads."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import pytest

from local_agent.agent.conditionals import parse_missing_app_plan
from local_agent.agent.graph import AgentRunner
from local_agent.models.provider import BaseModelProvider
from local_agent.schemas.models import (
    ModelResponse,
    PermissionCategory,
    RiskLevel,
    TaskStatus,
    ToolStatus,
)
from local_agent.security.approval import ApprovalManager
from local_agent.security.permissions import PermissionPolicyEngine
from local_agent.tools import app_installer


class _FinalTextProvider(BaseModelProvider):
    def generate(
        self,
        messages: list[dict[str, Any]],
        *,
        system_prompt: str = "",
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
    ) -> ModelResponse:
        return ModelResponse(content="Hoàn tất kiểm tra ứng dụng.", model_name="fake")

    def health_check(self) -> dict[str, Any]:
        return {"provider": "fake", "server_reachable": True, "model_available": True, "supports_tools": True}


def test_vietnamese_approval_parsing() -> None:
    for yes in ("có", "co", "đồng ý", "dong y", "ok", "tải về", "y", "yes", "approve"):
        assert ApprovalManager.parse_response(yes).approved is True
    for no in ("không", "hủy", "n", "no", "reject"):
        assert ApprovalManager.parse_response(no).approved is False


def test_missing_app_spotify_prompts_mandatory_approval_even_when_hitl_disabled(
    isolated_config, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Even when global human_approval_enabled=False, downloading software MUST still pause for approval!
    isolated_config.security.human_approval_enabled = False

    monkeypatch.setattr(app_installer, "is_application_installed", lambda name, cfg=None: (False, None))
    monkeypatch.setattr(app_installer, "_is_winget_available", lambda: True)
    monkeypatch.setattr(
        app_installer,
        "_winget_show",
        lambda pkg_id: {
            "package_id": "Spotify.Spotify",
            "display_name": "Spotify",
            "publisher": "Spotify AB",
            "version": "1.3.14",
            "official_homepage": "https://www.spotify.com/download/windows/",
        }
        if pkg_id == "Spotify.Spotify"
        else None,
    )

    dl_calls: list[tuple[str, Path]] = []

    def _fake_download(pkg_id: str, download_dir: Path, *, install: bool = False, timeout: float = 170.0):
        dl_calls.append((pkg_id, download_dir))
        download_dir.mkdir(parents=True, exist_ok=True)
        (download_dir / "SpotifySetup.exe").write_bytes(b"MZ_FAKE_OFFICIAL_INSTALLER" * 10)
        return subprocess.CompletedProcess(["winget"], 0, stdout="Successfully downloaded", stderr="")

    monkeypatch.setattr(app_installer, "_run_winget_download", _fake_download)

    # 1. REJECT branch ("không"): cancels cleanly, downloader NEVER called
    r_rej = AgentRunner(
        isolated_config, model_provider=_FinalTextProvider(isolated_config.model), enable_browser=False
    )
    try:
        paused = r_rej.run("mở spotify", session_id="s_spotify_rej")
        assert paused["task_status"] == TaskStatus.AWAITING_APPROVAL.value
        req = paused["pending_interrupt"]
        assert req["tool_name"] == "download_official_application"
        assert "Spotify" in req["reason"]
        assert "Spotify.Spotify" in req["reason"]
        assert "Spotify AB" in req["reason"]
        assert "https://www.spotify.com/download/windows/" in req["reason"]
        assert "có muốn" in req["reason"].lower()

        cancelled = r_rej.resume("s_spotify_rej", "không")
        assert cancelled["task_status"] == TaskStatus.CANCELLED.value
        assert "đã hủy tải" in cancelled["final_response"].lower()
        assert dl_calls == []
    finally:
        r_rej.close()

    # 2. APPROVE branch ("có"): downloads official installer, verifies on disk, registers artifact
    r_ok = AgentRunner(
        isolated_config, model_provider=_FinalTextProvider(isolated_config.model), enable_browser=False
    )
    try:
        paused2 = r_ok.run("mở spotify", session_id="s_spotify_ok")
        assert paused2["task_status"] == TaskStatus.AWAITING_APPROVAL.value

        done = r_ok.resume("s_spotify_ok", "có")
        assert done["task_status"] == TaskStatus.COMPLETED.value
        assert len(dl_calls) == 1
        assert dl_calls[0][0] == "Spotify.Spotify"
        dl_res = next(r for r in done["tool_results"] if r["tool_name"] == "download_official_application")
        assert dl_res["status"] == ToolStatus.SUCCESS.value
        assert dl_res["data"]["verified_on_disk"] is True
        assert (isolated_config.workspace_dir / "downloads" / "spotify" / "SpotifySetup.exe").is_file()
        assert any(a["name"] == "SpotifySetup.exe" for a in done["generated_artifacts"])
    finally:
        r_ok.close()


def test_installed_app_and_unknown_app_and_prohibited_software(
    isolated_config, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Installed app does NOT trigger download plan
    monkeypatch.setattr(
        app_installer, "is_application_installed", lambda name, cfg=None: (name == "notepad", r"C:\Windows\notepad.exe")
    )
    assert parse_missing_app_plan("mở notepad", isolated_config) is None
    assert parse_missing_app_plan("Open https://example.com", isolated_config) is None
    assert parse_missing_app_plan("Read notes.txt", isolated_config) is None
    assert parse_missing_app_plan("đừng tải spotify", isolated_config) is None

    # Prohibited software denied strictly by permission engine
    engine = PermissionPolicyEngine(isolated_config.security, isolated_config.workspace_dir)
    for bad in ("powershell", "cmd", "regedit"):
        dec = engine.evaluate(
            "download_official_application",
            {"app_name": bad},
            [PermissionCategory.EXTERNAL_SIDE_EFFECT],
            RiskLevel.HIGH,
        )
        assert dec.decision == "deny"
        assert dec.rule_id == "deny_prohibited_software"
    assert parse_missing_app_plan("tải powershell", isolated_config) is None

    # Unknown app not found on official winget -> Step 2 skipped, no download triggered
    monkeypatch.setattr(app_installer, "is_application_installed", lambda name, cfg=None: (False, None))
    monkeypatch.setattr(app_installer, "_is_winget_available", lambda: True)
    monkeypatch.setattr(app_installer, "_winget_search_exact", lambda q: None)
    monkeypatch.setattr(app_installer, "_winget_show", lambda pkg_id: None)
    runner = AgentRunner(
        isolated_config, model_provider=_FinalTextProvider(isolated_config.model), enable_browser=False
    )
    try:
        st = runner.run("mở ứng dụng fakeappxyz999", session_id="s_unknown_app")
        assert st["task_status"] == TaskStatus.COMPLETED.value
        assert st["task_plan"][0]["status"] == "completed"
        assert st["task_plan"][1]["status"] == "skipped"
        assert all(r["tool_name"] != "download_official_application" for r in st["tool_results"])
    finally:
        runner.close()

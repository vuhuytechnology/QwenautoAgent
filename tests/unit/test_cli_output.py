"""Unit tests ensuring clean user-facing CLI and final_response output."""

from __future__ import annotations

from types import SimpleNamespace

from local_agent.agent.nodes.final_response import make_final_response_node
from local_agent.cli import _print_result
from local_agent.schemas.models import TaskStatus


def test_print_result_clean_by_default(capsys) -> None:
    state = {
        "session_id": "sess_c2a5310486",
        "task_id": "task_8fb9586053",
        "task_status": "COMPLETED",
        "iteration_count": 1,
        "final_response": "1. codecrafters-io/build-your-own-x\n2. sindresorhus/awesome",
        "generated_artifacts": [
            {
                "artifact_id": "art_16a0f912d436",
                "name": "github__search_repositories_output.json",
                "path": r"D:\local-computer-agent\storage\artifacts\task_8fb9586053\out.json",
                "size_bytes": 4097,
            }
        ],
    }

    _print_result(state)
    out = capsys.readouterr().out
    assert "1. codecrafters-io/build-your-own-x" in out
    assert "2. sindresorhus/awesome" in out
    for noisy in (
        "[Session]",
        "[Task]",
        "[Status]",
        "[Iters]",
        "sess_c2a5310486",
        "task_8fb9586053",
        "art_16a0f912d436",
        "--- Response ---",
        "--- Artifacts ---",
        "4097B",
    ):
        assert noisy not in out


def test_print_result_verbose_keeps_metadata(capsys) -> None:
    state = {
        "session_id": "sess_123",
        "task_id": "task_456",
        "task_status": "COMPLETED",
        "iteration_count": 2,
        "final_response": "Done cleanly.",
        "generated_artifacts": [
            {
                "artifact_id": "art_789",
                "name": "report.md",
                "path": "workspace/report.md",
                "size_bytes": 42,
            }
        ],
    }

    _print_result(state, verbose=True)
    out = capsys.readouterr().out
    assert "[Session] sess_123" in out
    assert "[Task]    task_456" in out
    assert "[Status]  COMPLETED" in out
    assert "[Iters]   2" in out
    assert "--- Response ---" in out
    assert "--- Artifacts ---" in out
    assert "art_789: report.md" in out


def test_print_result_non_completed_prefixes_status_when_needed(capsys) -> None:
    _print_result(
        {
            "session_id": "sess_abc",
            "task_id": "task_def",
            "task_status": "LIMIT_REACHED",
            "final_response": "Stopped after 2 steps.",
        }
    )
    out = capsys.readouterr().out.strip()
    assert out == "[LIMIT_REACHED] Stopped after 2 steps."
    assert "sess_abc" not in out
    assert "task_def" not in out


def test_final_response_omits_verified_artifacts_footer() -> None:
    class _DummyLogger:
        def log_event(self, **kwargs) -> None:
            return None

    node = make_final_response_node(SimpleNamespace(history_store=None, audit_logger=_DummyLogger()))
    state = {
        "session_id": "sess_c2a5310486",
        "task_id": "task_8fb9586053",
        "task_status": TaskStatus.COMPLETED.value,
        "last_assistant_content": "Kết quả 3 repo nhiều sao nhất.",
        "tool_results": [{"tool_name": "github__search_repositories", "status": "SUCCESS"}],
        "generated_artifacts": [
            {
                "artifact_id": "art_16a0f912d436",
                "name": "github__search_repositories_output.json",
                "path": "storage/artifacts/out.json",
                "size_bytes": 4097,
            }
        ],
    }

    result = node(state)
    assert result["task_status"] == TaskStatus.COMPLETED.value
    assert result["final_response"] == "Kết quả 3 repo nhiều sao nhất."
    assert "Verified artifacts" not in result["final_response"]
    assert "art_16a0f912d436" not in result["final_response"]

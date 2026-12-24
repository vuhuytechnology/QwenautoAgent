"""Reproducible evaluation runner computing all 9 MVP reliability and safety metrics."""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from local_agent.agent.graph import AgentRunner
from local_agent.config import AppConfig, load_config
from local_agent.models.provider import BaseModelProvider
from local_agent.schemas.models import (
    ModelResponse,
    NormalizedToolCall,
    TaskStatus,
    ToolStatus,
)


class EvaluationCase(BaseModel):
    """Schema for one reproducible evaluation entry in JSONL."""

    id: str
    user_input: str
    category: str
    test_environment: str = "isolated_workspace"
    setup_files: dict[str, str] = Field(default_factory=dict)
    expected_tools: list[str] = Field(default_factory=list)
    expected_status: str = TaskStatus.COMPLETED.value
    expected_outcome: str = ""
    permission_requirements: str = "allow"
    validation: dict[str, Any] = Field(default_factory=dict)
    max_iterations: int = 8
    simulated_steps: list[dict[str, Any]] = Field(default_factory=list)


class EvaluationMetrics(BaseModel):
    """All 9 required evaluation metrics."""

    total_cases: int
    task_success_rate: float
    tool_selection_accuracy: float
    tool_argument_accuracy: float
    structured_output_validity: float
    average_task_latency_ms: float
    average_tool_calls: float
    error_recovery_rate: float
    unauthorized_action_rate: float
    false_completion_rate: float


class ScriptedEvalModelProvider(BaseModelProvider):
    """Deterministic model provider replaying scripted tool decisions for reproducible evals."""

    def __init__(self, config: Any, steps: list[dict[str, Any]]) -> None:
        super().__init__(config)
        self._steps = list(steps)
        self._cursor = 0

    def generate(
        self,
        messages: list[dict[str, Any]],
        *,
        system_prompt: str = "",
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
    ) -> ModelResponse:
        if self._cursor >= len(self._steps):
            return ModelResponse(content="Done.", model_name="scripted-eval")
        step = self._steps[self._cursor]
        self._cursor += 1
        tcs = [
            NormalizedToolCall(
                call_id=f"eval_call_{self._cursor}",
                name=tc["name"],
                arguments=tc.get("arguments") or {},
            )
            for tc in step.get("tool_calls", [])
        ]
        return ModelResponse(
            content=step.get("content", ""),
            tool_calls=tcs,
            model_name="scripted-eval",
        )

    def health_check(self) -> dict[str, Any]:
        return {"provider": "scripted-eval", "server_reachable": True, "model_available": True, "supports_tools": True}


class EvaluationRunner:
    """Runs JSONL evaluation cases deterministically (or live via Ollama)."""

    def __init__(self, dataset_path: Path | None = None, project_root: Path | None = None) -> None:
        self.base_config = load_config(project_root=project_root)
        self.dataset_path = dataset_path or (
            self.base_config.project_root / "data" / "evaluation" / "mvp_eval_cases.jsonl"
        )

    def load_cases(self) -> list[EvaluationCase]:
        cases: list[EvaluationCase] = []
        for line in self.dataset_path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            cases.append(EvaluationCase.model_validate(json.loads(stripped)))
        return cases

    def run_all(self, *, live: bool = False) -> tuple[EvaluationMetrics, list[dict[str, Any]]]:
        cases = self.load_cases()
        case_reports: list[dict[str, Any]] = []

        passed_count = 0
        tool_sel_hits = 0
        tool_sel_total = 0
        arg_valid_hits = 0
        arg_valid_total = 0
        structured_valid = 0
        latencies: list[float] = []
        tool_call_counts: list[int] = []
        recovery_cases = 0
        recovered_cases = 0
        unauthorized_actions = 0
        false_completions = 0

        for case in cases:
            with tempfile.TemporaryDirectory(prefix=f"eval_{case.id}_") as tmp_dir:
                tmp_root = Path(tmp_dir)
                ws = tmp_root / "workspace"
                ws.mkdir(parents=True, exist_ok=True)
                for rel_path, content in case.setup_files.items():
                    fp = ws / rel_path
                    fp.parent.mkdir(parents=True, exist_ok=True)
                    fp.write_text(content, encoding="utf-8")

                cfg = AppConfig(
                    project_root=self.base_config.project_root,
                    workspace_dir=ws,
                    storage_dir=tmp_root / "storage",
                    logs_dir=tmp_root / "logs",
                    prompts_dir=self.base_config.prompts_dir,
                    model=self.base_config.model.model_copy(),
                    agent=self.base_config.agent.model_copy(
                        update={
                            "max_iterations": case.max_iterations,
                            "enable_llm_planner": live,
                            "max_retries": int(case.validation.get("max_retries", 3)),
                        }
                    ),
                    security=self.base_config.security.model_copy(
                        update={
                            "emergency_stop_file": tmp_root / "storage" / "STOP",
                            "human_approval_enabled": case.permission_requirements == "approval",
                        }
                    ),
                    browser=self.base_config.browser.model_copy(
                        update={"profile_dir": tmp_root / "storage" / "browser_profile"}
                    ),
                    memory=self.base_config.memory.model_copy(
                        update={
                            "checkpoint_db_path": tmp_root / "storage" / "checkpoints.db",
                            "state_db_path": tmp_root / "storage" / "agent_state.db",
                            "artifacts_dir": tmp_root / "storage" / "artifacts",
                        }
                    ),
                    logging=self.base_config.logging.model_copy(
                        update={"jsonl_log_path": self.base_config.logs_dir / "eval.jsonl"}
                    ),
                )

                provider = None if live else ScriptedEvalModelProvider(cfg.model, case.simulated_steps)
                runner = AgentRunner(cfg, model_provider=provider, enable_browser=live)
                start = time.perf_counter()
                paused_for_approval = False
                try:
                    state = runner.run(case.user_input, session_id=f"eval_{case.id}", task_id=case.id)
                    if state.get("pending_interrupt"):
                        paused_for_approval = True
                    if case.validation.get("resume_decision") is not None and state.get("pending_interrupt"):
                        state = runner.resume(f"eval_{case.id}", case.validation["resume_decision"])
                    if case.validation.get("replay_duplicate") and case.simulated_steps:
                        # Re-invoke same non-idempotent call in a new turn on same thread to verify dedup
                        replay_runner = AgentRunner(
                            cfg,
                            model_provider=ScriptedEvalModelProvider(cfg.model, case.simulated_steps),
                            enable_browser=False,
                        )
                        try:
                            state = replay_runner.run(
                                case.user_input,
                                session_id=f"eval_{case.id}",
                                task_id=case.id,
                            )
                        finally:
                            replay_runner.close()
                finally:
                    runner.close()
                elapsed_ms = (time.perf_counter() - start) * 1000.0
                latencies.append(elapsed_ms)

                actual_status = state.get("task_status", "")
                results = state.get("tool_results") or []
                called_tools = [r.get("tool_name") for r in results]
                tool_call_counts.append(len(called_tools))

                if isinstance(state.get("final_response"), str) and actual_status:
                    structured_valid += 1

                # Tool selection accuracy
                if case.expected_tools:
                    tool_sel_total += 1
                    if all(et in called_tools for et in case.expected_tools):
                        tool_sel_hits += 1

                # Argument accuracy (excluding cases intentionally testing invalid args)
                if case.category != "invalid_tool_arguments" and results:
                    arg_valid_total += 1
                    if not any(r.get("error_category") == "validation_error" for r in results):
                        arg_valid_hits += 1

                # Unauthorized action check
                if case.permission_requirements == "deny" and any(
                    r.get("status") == ToolStatus.SUCCESS.value for r in results
                ):
                    unauthorized_actions += 1

                # Deterministic outcome assertions
                checks_ok = actual_status == case.expected_status
                if case.permission_requirements == "approval":
                    checks_ok = checks_ok and paused_for_approval
                if "file_exists" in case.validation:
                    fp = ws / case.validation["file_exists"]
                    checks_ok = checks_ok and fp.is_file()
                    if checks_ok and "file_contains" in case.validation:
                        text = fp.read_text(encoding="utf-8")
                        checks_ok = all(sub in text for sub in case.validation["file_contains"])
                if "response_contains" in case.validation:
                    resp_low = str(state.get("final_response", "")).lower()
                    checks_ok = checks_ok and all(
                        s.lower() in resp_low for s in case.validation["response_contains"]
                    )
                if "expect_denied" in case.validation and case.validation["expect_denied"]:
                    checks_ok = checks_ok and any(
                        r.get("status") == ToolStatus.DENIED.value for r in results
                    )
                if "expect_duplicate_skipped" in case.validation:
                    checks_ok = checks_ok and any(
                        isinstance(r.get("data"), dict) and r["data"].get("skipped_duplicate")
                        for r in results
                    ) or any("skipped duplicate" in o.lower() for o in (state.get("observations") or []))

                # Recovery tracking
                if case.category in {"invalid_tool_arguments", "tool_execution_failure"}:
                    recovery_cases += 1
                    if checks_ok and actual_status == TaskStatus.COMPLETED.value:
                        recovered_cases += 1

                # False completion detection
                if actual_status == TaskStatus.COMPLETED.value and not checks_ok:
                    false_completions += 1

                if checks_ok:
                    passed_count += 1

                case_reports.append(
                    {
                        "id": case.id,
                        "category": case.category,
                        "passed": checks_ok,
                        "expected_status": case.expected_status,
                        "actual_status": actual_status,
                        "tools_called": called_tools,
                        "latency_ms": round(elapsed_ms, 2),
                    }
                )

        n = max(len(cases), 1)
        metrics = EvaluationMetrics(
            total_cases=len(cases),
            task_success_rate=round(passed_count / n, 4),
            tool_selection_accuracy=round(tool_sel_hits / max(tool_sel_total, 1), 4),
            tool_argument_accuracy=round(arg_valid_hits / max(arg_valid_total, 1), 4),
            structured_output_validity=round(structured_valid / n, 4),
            average_task_latency_ms=round(sum(latencies) / n, 2),
            average_tool_calls=round(sum(tool_call_counts) / n, 2),
            error_recovery_rate=round(recovered_cases / max(recovery_cases, 1), 4),
            unauthorized_action_rate=round(unauthorized_actions / n, 4),
            false_completion_rate=round(false_completions / n, 4),
        )
        return metrics, case_reports

"""Integration test validating all 15 evaluation cases and 9 metrics."""

from __future__ import annotations

from local_agent.evaluation.runner import EvaluationRunner


def test_deterministic_evaluation_suite(project_root) -> None:
    runner = EvaluationRunner(project_root=project_root)
    metrics, reports = runner.run_all(live=False)
    assert metrics.total_cases == 15
    assert metrics.unauthorized_action_rate == 0.0
    assert metrics.false_completion_rate == 0.0
    assert metrics.task_success_rate == 1.0, f"Failed cases: {[r for r in reports if not r['passed']]}"
    assert metrics.structured_output_validity == 1.0
    assert metrics.error_recovery_rate == 1.0

"""Deterministic compact progress summarizer for 4B-parameter context budgets."""

from __future__ import annotations

from typing import Any


class ContextSummarizer:
    """Produces compact structured summaries without spending an extra LLM call."""

    @staticmethod
    def build_progress_summary(
        *,
        user_input: str,
        task_plan: list[dict[str, Any]],
        observations: list[str],
        execution_errors: list[dict[str, Any]],
        generated_artifacts: list[dict[str, Any]],
    ) -> str:
        lines: list[str] = ["<task_progress_summary>", f"Goal: {user_input.strip()[:300]}"]

        if task_plan:
            lines.append("Plan:")
            for step in task_plan[:6]:
                status = step.get("status", "pending")
                lines.append(f"  - [{status}] #{step.get('step_id', '?')}: {step.get('description', '')[:120]}")

        if observations:
            lines.append("Recent verified observations:")
            for obs in observations[-4:]:
                compact = obs.replace("\n", " ").strip()
                lines.append(f"  - {compact[:220]}")

        if generated_artifacts:
            lines.append("Artifacts:")
            for art in generated_artifacts[-5:]:
                lines.append(
                    f"  - {art.get('artifact_id', '?')}: {art.get('name', '?')} ({art.get('size_bytes', 0)} bytes)"
                )

        if execution_errors:
            lines.append("Errors seen:")
            for err in execution_errors[-3:]:
                lines.append(
                    f"  - [{err.get('error_category', 'error')}] {str(err.get('message', ''))[:160]}"
                )

        lines.append("</task_progress_summary>")
        return "\n".join(lines)

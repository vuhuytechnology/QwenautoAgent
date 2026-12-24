# Context Engineering

Because the primary model (`qwen3.5:4b`) has 4B parameters and runs within an 8 GB VRAM budget (`num_ctx=8192`), context efficiency is critical to both speed and tool-calling reliability.

## Implemented Strategies (`src/local_agent/context/`)

1. **Dynamic Tool Filtering:** `ContextManager.classify_categories()` infers relevant categories (`filesystem`, `browser`, `terminal`) from the user task and active plan step so the model never receives all 15 tool schemas unnecessarily.
2. **Token Budget Monitoring:** Conservative char-to-token estimation tracks payload utilization against `context_window * context_budget_ratio` (default 80% of 8192 tokens).
3. **Output Truncation & Artifact Offloading:** Tool outputs exceeding `max_output_chars` (4000 chars) are truncated inline, while full payloads are saved to `storage/artifacts/<task_id>/` and referenced by `artifact_id`.
4. **Screenshot Isolation:** `browser_screenshot` saves PNGs to disk and returns only an `ArtifactRef`; raw image bytes are never placed inside conversation messages.
5. **Deterministic Message Compaction:** When history exceeds `max_history_messages` (12) or the token budget, `ContextSummarizer` replaces older turns with a compact `<task_progress_summary>` preserving goal, plan statuses, recent observations, artifacts, and errors.
6. **Instruction/Data Separation:** File reads and webpage extracts are wrapped inside `<untrusted_data source="...">...</untrusted_data>`.
7. **Compact Prompts:** System/planner/tool/recovery prompts in `prompts/*.md` prioritize direct structured actions over verbose prose.

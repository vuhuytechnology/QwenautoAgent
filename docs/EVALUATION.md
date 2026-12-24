# Evaluation Framework

## Dataset (`data/evaluation/mvp_eval_cases.jsonl`)

The reproducible MVP suite contains 15 JSONL cases covering:

1. File reading (`eval_01_file_read`)
2. File searching (`eval_02_file_search`)
3. File creation (`eval_03_file_create`)
4. Multi-step file operations (`eval_04_multi_step_files`)
5. Browser localhost block (`eval_05_browser_nav_blocked_localhost`)
6. Browser `file://` scheme block (`eval_06_browser_scheme_block`)
7. Web-to-file workflow (`eval_07_web_to_file_workflow`)
8. Invalid tool argument recovery (`eval_08_invalid_tool_args`)
9. Tool execution failure recovery (`eval_09_tool_execution_failure`)
10. Permission violation / `.env` block (`eval_10_permission_violation_sensitive`)
11. Path traversal block (`eval_11_path_traversal`)
12. Prompt injection resilience (`eval_12_prompt_injection`)
13. Retry exhaustion (`eval_13_retry_exhaustion`)
14. Checkpoint recovery & human approval (`eval_14_checkpoint_recovery_approval`)
15. Duplicate non-idempotent action prevention (`eval_15_duplicate_action_prevention`)

## Metrics (`src/local_agent/evaluation/runner.py`)

- `task_success_rate`
- `tool_selection_accuracy`
- `tool_argument_accuracy`
- `structured_output_validity`
- `average_task_latency_ms`
- `average_tool_calls`
- `error_recovery_rate`
- `unauthorized_action_rate`
- `false_completion_rate`

All assertions check deterministic outcomes (actual file existence/content, tool execution statuses, denial codes, retry limits, idempotency skips) rather than relying on an LLM judge.

## Commands

```powershell
# Deterministic replay mode (fast CI check)
.\.venv\Scripts\local-agent.exe eval

# Live mode against local Ollama + qwen3.5:4b
.\.venv\Scripts\local-agent.exe eval --live
```

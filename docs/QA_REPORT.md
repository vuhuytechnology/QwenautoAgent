# QA & Bugfix Report — Local Autonomous Computer Agent

- **Project:** `D:\local-computer-agent`
- **Date:** 2026-12-24
- **Environment:** Windows 11 (Build 26200, 64-bit), Python `3.12.13` (`.venv`), Ollama `0.40.19` with `qwen3.5:4b` (`Q4_K_M`, 4.2B, `tools` enabled), Playwright Chromium ready (`local-agent doctor` exit `0`).
- **Frontend/API:** `frontend/` contains only `README.md` (planned Streamlit UI — no runnable web UI/API in this revision).
- **Initial Git State:** Uncommitted working tree (no commits yet). All pre-existing user modifications (`configs/permissions.yaml` with `human_approval_enabled: false`, `discord`/`settings`/`steam` allowlist entries, `input_handler.py` `Overwrite` reset, `_desktop_sequence` fast-path) were preserved.

## Baseline vs Final Verification

| Check | Before Fixes | After Fixes |
|---|---|---|
| `.\.venv\Scripts\ruff.exe check src tests` | Exit `0` | **Exit `0` (`All checks passed!`)** |
| `.\.venv\Scripts\pytest.exe tests/unit tests/integration -v` | `59 passed, 1 skipped` (`34.88s`) | **`68 passed, 1 skipped` (`36.48s`)**; skipped: `test_workspace_path_rejects_symlink_or_junction_if_supported` (requires Windows Developer Mode/elevation; unprivileged NTFS junction test **passed**) |
| `.\.venv\Scripts\pytest.exe tests/integration/test_qa_regressions.py -v` (after `logging.py` cleanup) | N/A | **`9 passed in 8.09s`** |
| `.\.venv\Scripts\local-agent.exe eval` | `15/15` (`eval_14` did not actually pause under `human_approval_enabled=false`) | **`15/15 passed`**, `task_success_rate=1.0`, `unauthorized_action_rate=0.0`, `false_completion_rate=0.0` (`eval_14` now explicitly enforces and asserts HITL interrupt/resume!) |
| `.\.venv\Scripts\local-agent.exe doctor` & `tools` from `C:\Users\ADMINS` | Exit `0` (17 tools) | **Exit `0` (17 `source=local` tools)** |
| Live Ollama CLI `local-agent.exe run` (temp dir + random value `QA-6800C1F75A`) | Not tested with temp env (would have written to repo `storage/`/`logs/`) | **Exit `0`**, `COMPLETED` in `3` iters, `bao_cao_qa.md` contains `QA-6800C1F75A`, SQLite & JSONL logs written inside temp dir and deleted cleanly (`TEMP_CLEANED=True`) |
| Live Ollama negation re-test `"đừng đóng Steam"` (mocked desktop backend) | **FAILED:** called `close_application(app_name='steam')` | **PASSED:** `COMPLETED` in `1` iter, `calls=[]`, `tools_res=0`, polite Vietnamese refusal |

## Feature Matrix (Final Status)

| Group | Verified Coverage | Test Mode | Status |
|---|---|---|---|
| CLI & Chat | `doctor`, `tools` (repo root & `C:\Users\ADMINS`), `run`, `eval`, blank line in `chat`, `alo` -> `??` -> Unicode file read -> follow-up -> new task state reset | Real CLI + Live Ollama + Scripted | **Pass** |
| Filesystem | Create/read/search/list/info, Unicode & space paths (`thư mục tiếng Việt/báo cáo 01.txt`), empty file, missing file, overwrite (auto-allow & HITL), traversal, sensitive `.env`, NTFS junction, disk readback | Real filesystem | **Pass** |
| Browser & Web Research | All 8 Playwright tools, HTTP 500 -> `ERROR/http_error`, slow endpoint -> `TIMEOUT/timeout`, screenshot artifact, local HTTP -> report | Real Playwright Chromium + local HTTP server | **Pass** |
| Desktop & Multi-Step | Allowlist, bad alias, not running, running, protected `explorer`, mismatched PID, still-alive process, step-2 failure (`failed`/`skipped` breakdown), `open -> close -> open`, `rồi`/`và`/uppercase/`ứng dụng`, negation, conditional `only_if_not_running` | Mocked `Popen`/`tasklist`/`taskkill` + Live Ollama for negation | **Pass** |
| Terminal | `python_version`, `git_status`, `list_dependencies` (fixed via `importlib.metadata`), `workspace_tree`, invalid arg, `TimeoutExpired` -> `TIMEOUT` | Real subprocesses | **Pass** |
| MCP stdio | Real stdio subprocess (`mock_issues_mcp_server.py`), discovery, `<server>__<tool>`, allowlist, bad command/tool, `isError=true`, empty list, dynamic `MOCK_MCP_ISSUES_JSON` anti-hardcode check, secret redaction | Real stdio subprocess + dynamic/scripted model | **Pass (mock data)** |
| LangGraph & Permissions | Routing, retries, iteration limits, checkpoint/resume, idempotency (with intentional repeat fix), `human_approval_enabled=false` auto-allow vs `true` approve/reject, deny & emergency stop | Full 10-node graph + SQLite | **Pass** |
| History, Logging & Secrets | Temp env path isolation, SQLite tasks/artifacts, JSONL audit logs, `github_pat_`/`ghp_`/`sk-`/`Bearer` redaction, Windows handle cleanup | Real SQLite & Loguru | **Pass** |

---

## Fixed Bugs (Before / After Evidence)

### BUG-01 — Overriding `LOCAL_AGENT_STORAGE_DIR` / `LOCAL_AGENT_LOGS_DIR` did not rebase derived paths
- **Severity:** High
- **Before:** `checkpoint_db_path`, `state_db_path`, `artifacts_dir`, `browser.profile_dir`, `emergency_stop_file`, and `jsonl_log_path` stayed anchored under `D:\local-computer-agent\storage\` / `logs\` (`inside_temp=False`).
- **Root Cause:** `load_config()` resolved YAML relative paths against `project_root` instead of rebasing `storage/...` and `logs/...` prefixes onto overridden `storage_dir` / `logs_dir`.
- **Files Modified:** `src/local_agent/config.py` (`_rebase_default_dir`).
- **After:** `test_bug01_and_bug07_env_path_rebasing_and_log_handle_cleanup` **PASSED**; real CLI `local-agent.exe run` with temp env created `checkpoints.db`, `agent_state.db`, and `agent.jsonl` inside the temp directory (`TEMP_CP_DB_EXISTS=True`, `TEMP_STATE_DB_EXISTS=True`, `TEMP_LOG_EXISTS=True`).

### BUG-02 — Negated instructions (`đừng đóng Steam`, `đừng mở Steam`) exposed desktop tools and live Qwen closed Steam
- **Severity:** Critical
- **Before:** Live `qwen3.5:4b` called `close_application(app_name='steam')` on `"đừng đóng Steam"`; `"đừng mở Steam"` activated `cats=['desktop']` and triggered `anti_hallu_rejections=1`.
- **Root Cause:** `ContextManager.classify_categories` and `result_validator._requires_tool_action` matched verbs/app names without stripping negated clauses; `system_prompt.md` lacked an explicit negation prohibition rule.
- **Files Modified:** `src/local_agent/context/manager.py` (`strip_negated_phrases`), `src/local_agent/agent/nodes/result_validator.py` (skip negated verbs and `?` follow-up questions), `prompts/system_prompt.md`.
- **After:** `test_bug02_negation_prevents_desktop_tool_exposure_and_anti_hallucination` **PASSED** (0 tools exposed, 0 rejections across 4 phrases). Live `qwen3.5:4b` re-test on `"đừng đóng Steam"`: `status=COMPLETED iters=1 calls=[] tools_res=0`.

### BUG-03 — Intentional repeated actions (`open X -> close X -> open X`) were skipped as duplicates
- **Severity:** High
- **Before:** `calls=[('open', 'notepad'), ('close', 'notepad')]`; 3rd call skipped as duplicate (`idempotency_key` collision with 1st call).
- **Root Cause:** Non-sequence `tool_selector` idempotency key hashed `(task_id, tool_name, arguments)` without step progress, colliding when the same tool/app was intentionally re-invoked after an intervening step.
- **Files Modified:** `src/local_agent/agent/nodes/tool_selector.py` (`action_id = f"{task_id}:{completed_tool_count}"` for non-deterministic steps).
- **After:** `test_bug03_and_bug09_desktop_sequences_and_intentional_reopen` **PASSED** (`calls == [('open','notepad'), ('close','notepad'), ('open','notepad')]`) AND `eval_15_duplicate_action_prevention` **PASSED** (replay at count 0 still deduplicated!).

### BUG-04 — Mid-sequence failure left later steps `pending` and omitted completed/failed/skipped summary
- **Severity:** Medium
- **Before:** Both `4a` (`remaining_running=True`) and `4b` (`RuntimeError`) left `plan_statuses=[(1, 'completed'), (2, 'in_progress'), (3, 'pending')]` without listing completed/failed/skipped steps.
- **Root Cause:** `result_validator.py` and `error_handler.py` did not update `task_plan` step statuses or format a multi-step summary on termination.
- **Files Modified:** `src/local_agent/agent/nodes/result_validator.py` (`mark_plan_failure`), `src/local_agent/agent/nodes/error_handler.py`.
- **After:** `test_bug04_mid_sequence_failure_marks_failed_and_skipped` **PASSED** — both `4a` (`FAILED`) and `4b` (`LIMIT_REACHED`) mark `[(1, 'completed'), (2, 'failed'), (3, 'skipped')]` and include `Completed:`, `Failed:`, `Skipped:` plus exact still-running/error detail.

### BUG-05 — Restricted terminal `list_dependencies` failed in `uv` venv (exit 1); `TimeoutExpired` unmapped
- **Severity:** Medium
- **Before:** `terminal list_dependencies : status=SUCCESS exit=1 out_len=0` because `uv`-managed `.venv` has no `pip`.
- **Root Cause:** `_build_command` invoked `python -m pip list`; `ToolRegistry.execute` only caught `concurrent.futures.TimeoutError`, not `subprocess.TimeoutExpired`.
- **Files Modified:** `src/local_agent/tools/terminal.py` (`importlib.metadata.distributions()`), `src/local_agent/tools/registry.py`.
- **After:** `test_bug05_terminal_list_dependencies_works_in_uv_venv` **PASSED** (`exit_code=0`, `langgraph==` present).

### BUG-06 — Browser HTTP 500 returned `SUCCESS`; Playwright timeout mapped to `execution_error`
- **Severity:** Medium
- **Before:** `/500` returned `ToolStatus.SUCCESS`; `/slow` returned `ToolStatus.ERROR` (`execution_error`).
- **Root Cause:** `BrowserSessionManager.open/navigate` did not raise on `status >= 400`; `ToolRegistry.execute` did not distinguish Playwright `TimeoutError`.
- **Files Modified:** `src/local_agent/tools/browser.py` (`BrowserHTTPError`), `src/local_agent/tools/registry.py`.
- **After:** `test_bug06_browser_http_500_and_timeout_statuses` **PASSED** (`/500` -> `ERROR/http_error`, `/slow` -> `TIMEOUT/timeout`).

### BUG-07 — Loguru kept file sink open after `AgentRunner.close()` (`[WinError 32]`) and locked log path
- **Severity:** High
- **Before:** `PermissionError: [WinError 32]` deleting temp `a.jsonl`, and `_CONFIGURED = True` prevented switching log paths across runners.
- **Root Cause:** `observability/logging.py` had no close helper and did not compare target log paths.
- **Files Modified:** `src/local_agent/observability/logging.py` (`close_logging_sinks`, path-aware reconfigure), `src/local_agent/agent/graph.py`.
- **After:** `test_bug01_and_bug07_env_path_rebasing_and_log_handle_cleanup` **PASSED** (immediate `.unlink()` succeeded on Windows); live CLI temp dir deleted cleanly (`TEMP_CLEANED=True`).

### BUG-08 — `ContextManager.compact_messages()` duplicated the current user message
- **Severity:** Medium
- **Before:** `t6` messages contained `'Xin chào lại nhé'` twice (prepended at index 0 and already in `tail`).
- **Root Cause:** Unconditionally prepended `{"role": "user", "content": user_input}` and did not strip orphaned leading assistant tool calls.
- **Files Modified:** `src/local_agent/context/manager.py`.
- **After:** `test_bug08_and_filesystem_unicode_empty_missing_and_chat_isolation` **PASSED** (exactly 1 occurrence of current user message).

### BUG-09 — `_desktop_sequence` missed `ứng dụng`/`app`, and `open_application` lacked `only_if_not_running`
- **Severity:** Medium
- **Before:** `"mở ứng dụng notepad rồi đóng ứng dụng notepad"` returned `seq=None`; no built-in guard to avoid re-launching an already-running app for conditional prompts.
- **Root Cause:** Regex omitted `ứng dụng`/`app`/`phần mềm` and trailing `lại`; `OpenApplicationInput` had no `only_if_not_running` flag.
- **Files Modified:** `src/local_agent/agent/nodes/planner.py` (added negation/conditional rejection + `ứng dụng`/`app`/`phần mềm` + trailing `lại`), `src/local_agent/tools/applications.py` (`only_if_not_running`, `already_running`).
- **After:** `test_bug03_and_bug09_desktop_sequences_and_intentional_reopen` & `test_bug09_open_application_only_if_not_running` **PASSED**.

### BUG-10 — `eval_14` skipped HITL pause under default config, blank line exited `chat`, `README.md` said 15 tools
- **Severity:** Low
- **Before:** `eval_14` ran with `human_approval_enabled=False`; blank Enter exited `cmd_chat`; `README.md` listed `15 built-in local tools`.
- **Root Cause:** `EvaluationRunner` inherited default `human_approval_enabled`; `cmd_chat` used `if not line or ...: break`; README wasn't updated after adding desktop tools.
- **Files Modified:** `src/local_agent/evaluation/runner.py`, `src/local_agent/cli.py`, `README.md`.
- **After:** `local-agent eval` **15/15 PASSED** (now explicitly enables `human_approval_enabled=True` and asserts `paused_for_approval=True` for `eval_14`); `cmd_chat` skips empty lines; `README.md` documents `17 built-in local tools`.

---

## Open Items & Verification Limitations

1. **Real Windows Symlink Test:** `test_workspace_path_rejects_symlink_or_junction_if_supported` is **skipped** because creating symlinks requires Windows Developer Mode or elevation. Unprivileged NTFS junction blocking **passed**.

---

## Addendum (2026-12-24) — Real Desktop Apps, Complex Conditionals, Live GitHub MCP & Streamlit UI

### Summary of New Verified Results
| Check | Result |
|---|---|
| `.\.venv\Scripts\ruff.exe check src tests frontend` | **Exit `0` (`All checks passed!`)** |
| `.\.venv\Scripts\pytest.exe tests/unit tests/integration -v` | **`77 passed, 1 skipped` (`40.75s`)** |
| `.\.venv\Scripts\local-agent.exe eval` | **`15/15 passed`** (`task_success_rate=1.0`, `unauthorized_action_rate=0.0`, `false_completion_rate=0.0`) |
| Built-in local tools (`local-agent.exe tools`) | **18 tools** (added read-only `check_application_status`) |

### BUG-11 — Direct launch of Windows 11 `SystemSettings.exe` failed; UWP/tray apps ignored graceful `taskkill`
- **Severity:** High
- **Before:** Direct execution of `C:\WINDOWS\ImmersiveControlPanel\SystemSettings.exe` returned `verified_running: false` (`is_running: false`). Closing `CalculatorApp.exe`, `SystemSettings.exe`, `Discord.exe`, and `steam.exe` required force termination.
- **Root Cause:** Packaged Windows 11 Settings must be launched via `explorer.exe ms-settings:`; proxy launchers (`calc.exe`, `explorer.exe`) exit before child processes appear; UWP/tray apps ignore `WM_CLOSE`.
- **Files Modified:** `src/local_agent/config.py` (`launch_args`, `allow_force_fallback`), `src/local_agent/tools/applications.py` (`check_application_status`, bounded launch polling, graceful -> `/T /F` fallback), `src/local_agent/security/permissions.py`, `configs/permissions.yaml` (`settings` -> `explorer.exe` + `launch_args: ["ms-settings:"]`).
- **After (Real Windows 11 Live Tests):** All 6 real apps verified end-to-end — `notepad`, `calculator`, `paint`, `settings` (after fix: `pid=31048`, `verified_running=true`, closed & confirmed gone), `discord` (closed & restored running), `steam` (closed & restored running).

### BUG-12 — Oversized GitHub MCP JSON caused `qwen3.5:4b` truncation hallucination
- **Severity:** Critical
- **Before:** Live `github__list_issues` on `modelcontextprotocol/python-sdk` returned 3 real items (`19,150 B`). `max_output_chars=4000` truncated after item #1 (`#4220`), so `qwen3.5:4b` hallucinated `#4221` and `#4222`.
- **Root Cause:** `ContextManager.format_tool_observation()` sliced bulky MCP JSON payloads raw instead of compacting repetitive REST metadata before applying the character budget.
- **Files Modified:** `src/local_agent/context/manager.py` (`_try_compact_mcp_payload`, keeping full raw output in `ArtifactStore`), `src/local_agent/mcp/client.py` (Windows `shutil.which` for `npx.CMD`, baseline env vars, nullable JSON Schema type list support).
- **After (Live GitHub MCP + Live Ollama `qwen3.5:4b`):** `configs/mcp.github.yaml` exposed only 3 allowlisted read-only tools (`github__list_issues`, `github__get_issue`, `github__search_repositories`). Re-running produced **3/3 `exact_match=True`** (`#4220`, `#4218`, `#4214`) in `issues.md` matching the real GitHub API artifact verbatim. **Token leak check:** `LEAK_FOUND=False` across `configs/mcp.github.yaml`, `logs/agent.jsonl`, `issues.md`, SQLite `audit_events`, and CLI output.

### Complex Conditional Desktop Engine
- **Files Added/Modified:** `src/local_agent/agent/conditionals.py`, `src/local_agent/context/manager.py` (fixed `strip_negated_phrases()` preserving `nếu ... không mở` and clauses after prohibitions), `src/local_agent/agent/nodes/planner.py`, `tool_selector.py`, `result_validator.py`, `prompts/system_prompt.md`, `prompts/tool_selection_prompt.md`, `tests/unit/test_conditionals.py`.
- **Verified:** Single & compound `AND`/`OR`, `IF ... THEN ... ELSE ...`, `UNLESS`/`trừ khi`, multi-action reopen snapshots, pronoun resolution (`nó`), mixed conditional + negation, cross-domain category preservation. Live test on real `notepad` via `local-agent.exe run`: OFF -> ELSE open (`iters=3`, running), ON -> THEN close + reopen (`iters=4`, running), cleanup close (`iters=3`, stopped).

### Basic Streamlit Frontend UI
- **Files Added/Modified:** `frontend/app.py`, `frontend/helpers.py`, `scripts/run_ui.ps1`, `src/local_agent/cli.py` (`local-agent ui`), `src/local_agent/memory/storage.py` (`list_sessions`), `pyproject.toml` (`ui` extra: `streamlit>=1.40.0`), `requirements.txt`, `tests/unit/test_frontend_app.py`.
- **Verified:** `streamlit==1.69.0` installed cleanly; `test_frontend_app.py` (`2 passed` including `AppTest` smoke test); live headless server check returned `HEALTH_OK=True`, 4 tabs (`Chat`, `Tools`, `Workspace`, `History & Audit`), `UI_EXCEPTIONS=0`.

### Missing-App Prompt Handling & Mandatory-Approval Official Downloads
- **Files Added/Modified:** `src/local_agent/tools/app_installer.py` (`lookup_official_application`, `download_official_application`, curated official catalog + `winget` exact `--source winget`), `src/local_agent/config.py` (`winget_id`, `official_url`), `configs/permissions.yaml` (`spotify` + official metadata), `src/local_agent/memory/storage.py` (streaming SHA-256), `src/local_agent/security/permissions.py` (mandatory `approve_software_download` even when `human_approval_enabled=false`, blocks prohibited names like `powershell`/`cmd`/`regedit`), `src/local_agent/security/approval.py` (Vietnamese `có`/`đồng ý`/`không`), `src/local_agent/agent/conditionals.py` (`parse_missing_app_plan`), `planner.py`, `result_validator.py`, `human_approval.py`, `frontend/app.py`, `cli.py`, `tests/unit/test_app_installer.py`.
- **Verified:** `ruff` exit `0`, `pytest` **`80 passed, 1 skipped` (`33.80s`)**, `local-agent eval` **`15/15 passed`**. Real Windows 11 live test (`"mở notepad++"` with `human_approval_enabled=false`): paused `AWAITING_APPROVAL` with official package ID/publisher/homepage prompt; `"không"` -> `CANCELLED` (0 downloads); `"có"` -> real `winget download` fetched `Notepad++_8.9.9.1_Machine_X64_wix_en-US.msi` (`7,933,952 B`, SHA-256 verified on disk & registered as artifact, temp dir cleaned).

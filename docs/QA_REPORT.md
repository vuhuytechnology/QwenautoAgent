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

---

## Addendum 2 (2026-12-24) — 4 Reliability & Safety Bugfixes (TDD: RED -> GREEN)

Initial Git state: `main` at `db1fa3e` (clean). Test suite: `tests/integration/test_four_bugfixes.py` (13 cases).

| Bug | Before Fix (RED) | Root Cause & Fix | After Fix (GREEN) |
|---|---|---|---|
| **1. Incomplete multi-step output returned `COMPLETED`** | Missing `report.md`, wrong filename (`other.md`), and stale pre-existing `report.md` all returned `COMPLETED` (`4/4` action cases failed). | Added generic `src/local_agent/agent/requirements.py` (`extract_verifiable_steps`, `reconcile_plan_steps`, `mark_unsatisfied_failed`, `format_step_status_report`); wired into `planner.py`, `result_validator.py`, `tool_selector.py`, `routing.py`. Requires current-task `SUCCESS` `create_file` matching target path + disk check. | All 5 cases **PASSED**: missing/wrong/stale targets return non-`COMPLETED` with exact `Completed`/`Failed`/`Skipped` breakdown; nudged completion works; greetings complete in 1 iter without tools. |
| **2. Timeout did not bound execution & retried timed-out side effects** | Registry waited `1.510s` on `0.1s` timeout; workflow retried non-idempotent writer **3 times**. | Added `deadline_monotonic`, `cancel_event`, and `run_subprocess_with_deadline` (chunked `Popen` + Windows `taskkill /T /F` tree kill) in `tools/base.py`. Replaced blocking `with ThreadPoolExecutor` in `tools/registry.py` with non-blocking `shutdown(wait=False, cancel_futures=True)` and `timeout_indeterminate` classification (`worker_still_running=True`, `outcome_uncertain=True`). Blocked retries via `recoverable=False` + idempotency key in `tool_executor.py`. | All 3 cases **PASSED**: returns promptly (`<0.6s`), subprocess tree killed (no late side effect), workflow calls writer **exactly once** (`FAILED`). |
| **3. Process inspection failure treated as app not running** | `tasklist` exit `1` returned `SUCCESS` with `is_running=False`; conditional marked step 0 `completed`; `open(only_if_not_running=True)` returned `SUCCESS`. | Added `ProcessInspectionError` and `status: Literal["running","not_running","unknown"]` (`is_running: bool | None`) in `tools/applications.py`; updated `_find_running_pids` and all callers (`check`, `open`, `close`). Updated `conditionals.py` so `actual is None` returns `False` even for `negate=True`. Added `process_inspection_error` mapping in `registry.py`. | All 3 cases **PASSED**: `tasklist` failure returns `ERROR/process_inspection_error` (`status="unknown"`, `is_running=None`); neither `Popen` nor `taskkill` runs when status is unknown. |
| **4. Terminal non-zero exit code returned `SUCCESS`** | `git_status` exit `128` returned `SUCCESS`; `run_tests` exit `1` returned `COMPLETED` (`"All tests passed!"`). | Added `outcome` and `RestrictedCommandFailedError` in `tools/terminal.py` using `run_subprocess_with_deadline`: maps `run_tests` (`1 -> tests_failed`, `5 -> no_tests_collected`, else `test_runner_error`) and `git_status -> git_command_failed`, keeping `exit_code`, `stdout`, `stderr`. Marked non-recoverable in `tool_executor.py`. | Both cases **PASSED**: `run_tests` executes **once** (no futile retry), returns `FAILED` with `exit_code=1` and failure output, never claims tests passed. |

### Final Verification Output
- `.\.venv\Scripts\python.exe -m pytest tests/integration/test_four_bugfixes.py -v`: **`13 passed in 3.89s`** (from `11 failed, 2 passed in 13.05s`)
- `.\.venv\Scripts\ruff.exe check src tests frontend`: **`All checks passed!`** (exit `0`)
- `.\.venv\Scripts\python.exe -m pytest -q`: **`97 passed, 1 skipped in 71.15s`** (exit `0`; includes all live `tests/e2e` tests; skipped: `tests/unit/test_security_validators.py:72` symlink requires Windows Developer Mode/elevation)
- `.\.venv\Scripts\local-agent.exe eval`: **`15/15 passed`** (`task_success_rate=1.0`, `unauthorized_action_rate=0.0`, `false_completion_rate=0.0`)
- Live Ollama `qwen3.5:4b` CLI check (temp dir, token `LIVE-FIX-F9B368EB11`): **`CLI_EXIT=0`**, `COMPLETED` in `3` iters, `report.md` exists and **`TOKEN_MATCH=True`**, `TEMP_CLEANED=True`.
- **Open note:** Python threads blocked in non-cooperative C/Python code cannot be forcefully killed in-process; `registry.py` explicitly surfaces `worker_still_running=True`, `outcome_uncertain=True` and prevents automatic retry. Subprocess-backed commands terminate the full process tree on timeout.

---

## Addendum 3 (2026-12-24) — 6 Code Review Bugfixes (4 P1 + 2 P2, TDD RED -> GREEN)

Test suite: `tests/integration/test_four_bugfixes.py` (`24` cases total; `11` new review-bug cases: **RED `10 failed, 1 passed`** -> **GREEN `11 passed`**).

| # | Bug | Before Fix (RED) | Fix & Files | After Fix (GREEN) | Remaining Limit |
|---|---|---|---|---|---|
| 1 (P1) | Multi-category action loss (`Open Discord and read source.txt`) | `COMPLETED` with only 1 plan step (`read_file`); missing `open_application(discord)`. | `requirements.py` extracts desktop/terminal/filesystem/browser/mcp steps in clause order; `planner.py` appends uncovered non-`GENERAL` categories (`category_action`). | Missing desktop action fails; mock open+read completes in order (`open_application`, `read_file`). | Single-clause bare `close <app>` still preserves conversational decline compatibility. |
| 2 (P1) | Uncommon ext, extensionless & quoted paths with spaces (`report.rst`, `CHANGELOG`, `"my final report.rst"`) | `COMPLETED` even though `report.rst` did not exist. | Removed fixed extension whitelist in `requirements.py`; added quoted-span protection, any-extension/extensionless matching, generic `context/manager.py` regex, and pure-question skip (`?`). | Missing/wrong/stale `report.rst` fail; `CHANGELOG` & `"my final report.rst"` verified on disk; `"đuôi .rst nghĩa là gì?"` completes in 1 iter with 0 tools. | Unquoted lowercase single-word filenames still require a `file`/`tệp`/`named`/`called` cue to avoid matching prose. |
| 3 (P1) | Dropped repeated actions on same file (`Create note.txt then read note.txt`, `read -> overwrite -> read again`) | `COMPLETED` without final read (deduped by path). | Ordered 1-to-1 `consumed` result matching + `last_idx_by_target` causal cursor in `requirements.py`; count-preserving merge in `planner.py`. | Omitted read/final read fails; full sequence completes with final `read_file` returning `NEW_V2`. | Very long ambiguous natural-language paraphrases still rely on LLM tool choice. |
| 4 (P1) | Wrong terminal action counted as success (`Run git status` calling `python_version`) | `COMPLETED` when only `python_version` ran. | Enum-driven terminal action extraction + strict `data["action"] == expected` & `exit_code == 0` matching in `requirements.py`. | Wrong action fails or self-corrects after nudge; two-command request requires both actions. | Only covers the 5 allowlisted `RestrictedCommandAction` commands. |
| 5 (P2) | Proxy launcher PID (`explorer.exe`) mistaken for target app running | Alive launcher with failing `tasklist` returned `verified_running=True`. | Added `_is_proxy_launcher`, `launch_status` (`verified_running`/`launch_requested`/`already_running`/`unknown`), and `launcher_pid` in `tools/applications.py`. | Failed inspection raises `ERROR/process_inspection_error`; empty `[]` returns `verified_running=False, launch_status="launch_requested", pid=None`; target `[7777]` returns `pid=7777`. | Proxy apps that spawn slowly beyond the polling window report `launch_requested`. |
| 6 (P2) | Uncooperative worker timeout hung CLI exit (`5.65s` on `3.0s` hang) | `ThreadPoolExecutor` exit waited `5.65s` (limit `<2.2s`); no process isolation mode. | Replaced `ThreadPoolExecutor` with `threading.Thread(daemon=True)` + added Windows `spawn` `tools/isolation.py` (`execution_mode="process"`, 2-phase handshake, `taskkill /T /F`). | Daemon thread child exited in `2.72s` (vs `6.0s` sleep); isolated `8.0s` worker hard-killed `<6.0s`, `worker_terminated=True`, `calls=1`, no `late_proc.txt`. | Built-in `execution_mode="thread"` handlers still cannot be forcibly killed in-process (use `execution_mode="process"` for picklable hard-deadline handlers). |

### Verification Results
- `.\.venv\Scripts\ruff.exe check src tests frontend`: **`All checks passed!`** (exit `0`)
- `.\.venv\Scripts\python.exe -m pytest -q`: **`108 passed, 1 skipped in 80.83s`** (0 failed; skipped: `tests/unit/test_security_validators.py:72` Windows symlink requires Developer Mode/elevation)
- `.\.venv\Scripts\local-agent.exe eval`: **`15/15 passed`** (`task_success_rate=1.0`, `unauthorized_action_rate=0.0`, `false_completion_rate=0.0`)
- Live Ollama `qwen3.5:4b` CLI (`source.txt` -> `'final summary.rst'`, token `RST-LIVE-C77AADE3B7`): **`CLI_EXIT=0`**, `COMPLETED` (`3` iters), **`TOKEN_MATCH=True`**, `TEMP_CLEANED=True`.

---

## Addendum 4 (2026-12-24) — 5 Intent, Dependency & Close-Verification Bugfixes (TDD RED -> GREEN)

Test suite: `tests/integration/test_five_review_bugs.py` (`34` cases: **RED `30 failed, 4 passed in 7.57s`** -> **GREEN `34 passed in 7.70s`**).

| # | Bug | Before Fix (RED) | Main Changes | After Fix (GREEN) |
|---|---|---|---|---|
| 1 | Guidance vs polite action vs live status query | `"Làm sao để mở Discord?"`, `"How do I open Discord?"`, `"Hướng dẫn cách tạo file report.md?"`, `"How can I check git status?"` exposed tools; `"Discord có đang chạy không?"` / `"Is Discord running?"` exposed mutating tools. | Added shared `classify_request_intent()` (`guidance`/`status_query`/`prohibition`/`action`/`chat`) in `requirements.py`, stored in `AgentState["request_intent"]` by `input_handler.py`; reused across `planner.py`, `context/manager.py` (`read_only_only`), `nodes/context_manager.py`, `tool_selector.py`, `result_validator.py`. | All 4 guidance cases: `COMPLETED`, `seen_tool_names == [[]]`, `tool_results == []`, `iteration_count == 1`, `human_approval_enabled=False`; 2 polite `?` requests require `open_application`; 2 status queries expose only `check_application_status`. |
| 2 | Cross-target before-after dependencies & premature write | `reconcile_plan_steps` accepted `[create_file(report.md), read_file(source.txt)]`; premature `create_file` wrote to disk before reading; sequential `"đọc a.txt rồi đọc b.txt"` accepted reversed order. | Two-level splitter emits explicit `depends_on: list[int]`; `reconcile_plan_steps` enforces `dep_min_idx`; `permission_guard.py` calls `find_unsatisfied_prerequisites_for_call()` to block premature `create_file` before disk write (recoverable retry hint); `tool_selector.py` renders `after #...`. | Reversed unit check fails step #2; 3 premature-write tests block before disk then recover (`["read_file", "create_file"]`); missing-read case leaves `report.md` absent; parallel `"và"` allows reversed order while sequential `"rồi"` rejects it. |
| 3 | Flexible write phrasing & unresolved destination | `"Đọc source.txt rồi lưu nội dung của nó vào report.md"`, `"Read source.txt then save its contents to report.md"`, quoted EN/VI paraphrases dropped write step; unresolved saves returned `COMPLETED`. | Decoupled `_WRITE_VERB_RE` detection from preposition-anchored destination lookup (`_extract_write_target_decoupled`, fixed `tail.strip()` for stopword-stem files like `once.txt`). Unspecified destination emits `file_write_unresolved` (`unresolved=True`, blocks filename guessing in `permission_guard.py`). | Missing/stale targets fail across all 4 EN/VI phrasings; exact targets succeed. Both unresolved save prompts stay `pending`/`unresolved=True`, return non-`COMPLETED`, and block `create_file("guess.md")`. |
| 4 | Object conjunction (`và`/`and`) & quoted filenames | `"Đọc a.txt và b.txt"`, `"Create files one.txt and two.txt"`, `"Tạo file mot.txt và hai.txt"` dropped the second file; compound write lacked dual read dependency. | Protected quoted spans before splitting; added verb inheritance across coordinate chunks (`_extract_standalone_file_target`, `_extract_standalone_app_target`); compound writes depend on all preceding reads in segment (`depends_on=[1, 2]`). | Two-file reads/writes require both files; quoted `"research and notes.txt"` stays 1 step; both compound EN/VI prompts enforce `depends_on == [1, 2]` and block early writes. |
| 5 | Single-clause `app_close` verification exception | `"Close Discord."`, `"Đóng Discord."`, `"Please shut down Discord"`, `"Tắt ứng dụng Discord giúp tôi"` returned `COMPLETED` on bare `"Done."`. | Deleted single-clause `app_close` bypass in `requirements.py`; added `stop`/`shut down`/`shutdown`; accepted `check_application_status(is_running=False)` as already-closed proof with truthful note in `result_validator.py`; handled honest refusals & missing tools as `FAILED` without infinite nudging (preserving `test_chat_turns_share_messages_but_reset_task_state`). | Bare `"Done."` fails (`FAILED`, step #1 `failed`); running/already-closed/still-running/`tasklist` exit 1/honest refusal/missing tool all behave truthfully; `"đừng đóng Discord"` and `"làm sao để đóng Discord?"` expose `[]` tools. |

### Verification & Real vs Mock Breakdown
- **Mocked / deterministic:** `tests/integration/test_five_review_bugs.py` (`34/34` pass) uses `AgentRunner` + real filesystem in temp workspace + `RecordingScriptedProvider` + mocked desktop handlers/`subprocess.Popen` (no real personal apps touched; `configs/permissions.yaml` untouched).
- **Regression & lint:**
  - `.\.venv\Scripts\ruff.exe check src tests frontend`: **`All checks passed!`** (exit `0`)
  - `.\.venv\Scripts\python.exe -m pytest -q`: **`142 passed, 1 skipped in 89.80s`** (0 failed; skipped: `tests/unit/test_security_validators.py:72` symlink requires Developer Mode or elevated privilege on Windows)
  - `.\.venv\Scripts\local-agent.exe eval`: **`15/15 passed`** (`task_success_rate=1.0`, `unauthorized_action_rate=0.0`, `false_completion_rate=0.0`)
- **Real Ollama `qwen3.5:4b` CLI (isolated temp dir):** Prompt `"Đọc src_a.txt và src_b.txt rồi lưu nội dung của cả hai vào combined_report.md"` with `VAL-A-460EF91316` & `VAL-B-D8D0B9A81B`: **`CLI_EXIT=0`**, **`COMPLETED`** (`4` iters), `combined_report.md` (`85B`) verified on disk (`HAS_TOK_A=True`, `HAS_TOK_B=True`), `TEMP_CLEANED=True`.
- **Remaining limits:** Heuristic regex intent/clause parsing may still defer unusual multi-clause paraphrases or mixed nested conditionals to the LLM; unquoted lowercase single-word filenames still require a `file`/`tệp`/`named`/`called` cue to avoid matching ordinary prose; `_HONEST_REFUSAL_RE` handles common EN/VI refusal phrasings; `human_approval_enabled: false` remains as configured by the user.

### Follow-up Fix — Cross-Turn Pronoun & Reference Resolution
- **Issue:** After opening Discord and Steam across turns, `"now close both of them"` had no explicit app name, so `input_handler` classified `active_categories=['general']`, `context_manager` exposed `[]` tools (model falsely claimed `open_application` was the only tool), and `result_validator` returned `COMPLETED` in 1 iteration.
- **Changes:** Added `contextual_targets` in [state.py](file:///D:/local-computer-agent/src/local_agent/agent/state.py), `extract_recent_session_entities()` and `resolve_contextual_references()` in [requirements.py](file:///D:/local-computer-agent/src/local_agent/agent/requirements.py), wired prior-message resolution into [input_handler.py](file:///D:/local-computer-agent/src/local_agent/agent/nodes/input_handler.py) and [planner.py](file:///D:/local-computer-agent/src/local_agent/agent/nodes/planner.py). Supports dual (`both of them`, `cả hai`, `cả 2`), plural (`them`, `chúng nó`), and singular (`it`, `nó`) app/file references and pronoun status queries while keeping `guidance` and `prohibition` strictly non-executing.
- **Verification:** `tests/integration/test_five_review_bugs.py` grew from `34` to **`38` tests** (**RED `4 failed`** on new cross-turn cases -> **GREEN `38 passed in 10.17s`**); `ruff` exit `0`; `local-agent eval` **`15/15`**; full `pytest -q` ran **`144 passed, 1 skipped, 2 transient timing flakes`** (`test_review_bug6_child_process_exits_promptly_after_uncooperative_thread_timeout` at `4.83s` vs `<4.5s` and `test_bug06_browser_http_500_and_timeout_statuses`), both of which passed immediately on rerun (`4.09s` and `2.86s`). Skipped: `tests/unit/test_security_validators.py:72` (Windows symlink privilege).

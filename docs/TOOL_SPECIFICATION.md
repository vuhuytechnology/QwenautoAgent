# Tool Specification

Every tool registered in `ToolRegistry` implements strict Pydantic `input_schema` and `output_schema` (`extra="forbid"`), permission categories, risk level, timeout, and idempotency flag.

## Phase 1: File System Tools (`src/local_agent/tools/filesystem.py`)

| Tool | Risk | Permissions | Idempotent | Behavior |
|---|---|---|---|---|
| `list_directory` | LOW | `READ_ONLY` | Yes | Lists non-symlink, non-sensitive entries within workspace. |
| `read_file` | LOW | `READ_ONLY` | Yes | Reads UTF-8 file up to size/output cap; offloads full dump to `ArtifactStore` if truncated; marks output `untrusted_content=True`. |
| `search_files` | LOW | `READ_ONLY` | Yes | Glob/substring filename & optional text search without following links. |
| `create_directory` | LOW | `WORKSPACE_WRITE` | Yes | Creates directory inside workspace and verifies `.is_dir()`. |
| `create_file` | MEDIUM | `WORKSPACE_WRITE` | No | Creates file and verifies exact byte count on disk. Blocks overwrite unless `overwrite=True` AND human approval granted. |
| `get_file_info` | LOW | `READ_ONLY` | Yes | Returns existence, entry type, byte size, modified ISO timestamp, extension. |

## Phase 2: Browser Tools (`src/local_agent/tools/browser.py`)

All tools run on `BrowserSessionManager`'s dedicated single-worker thread with an isolated profile (`storage/browser_profile`).

| Tool | Risk | Permissions | Idempotent | Behavior |
|---|---|---|---|---|
| `browser_open` | LOW | `BROWSER_NAVIGATION` | Yes | Opens dedicated Chromium session, optionally loading validated http/https URL. |
| `browser_navigate` | LOW | `BROWSER_NAVIGATION` | Yes | Navigates to validated http/https URL and validates post-redirect URL. |
| `browser_get_content` | LOW | `READ_ONLY` | Yes | Extracts visible DOM text, truncated + artifact offload; `untrusted_content=True`. |
| `browser_get_interactive_elements` | LOW | `READ_ONLY` | Yes | Returns compact DOM list with stable `el_*` IDs and submit/sensitive flags. |
| `browser_click` | MEDIUM | `BROWSER_NAVIGATION` | No | DOM click via `element_id`/`selector`/`text`. Escalates submit/purchase/login/delete actions to human approval. |
| `browser_fill` | MEDIUM | `BROWSER_NAVIGATION` | No | DOM input fill. Escalates password/card/email/account fields to human approval. |
| `browser_screenshot` | LOW | `READ_ONLY` | Yes | Saves PNG to `ArtifactStore`; returns lightweight `ArtifactRef` only. |
| `browser_close` | LOW | `BROWSER_NAVIGATION` | Yes | Closes browser context and Playwright runtime cleanly. |

## Phase 3: Restricted Terminal (`src/local_agent/tools/terminal.py`)

| Tool | Risk | Permissions | Idempotent | Behavior |
|---|---|---|---|---|
| `run_restricted_command` | MEDIUM | `RESTRICTED_COMMAND` | Yes | Enum-only actions (`python_version`, `git_status`, `run_tests`, `list_dependencies`, `workspace_tree`) via `subprocess.run(..., shell=False)`. |

## Phase 4: Desktop Application Tools (`src/local_agent/tools/applications.py`)

Restricted to `allowed_applications` in [permissions.yaml](../configs/permissions.yaml) (`notepad`, `calculator`, `paint`, `explorer` open-only, `vscode`, `edge`, `chrome`); uses `shell=False` and always escalates to human approval (`EXTERNAL_SIDE_EFFECT`).

| Tool | Risk | Permissions | Idempotent | Behavior |
|---|---|---|---|---|
| `open_application` | MEDIUM | `EXTERNAL_SIDE_EFFECT` | No | Launches allowlisted app (and optional workspace-validated file) via `subprocess.Popen(..., shell=False)` and verifies running state. |
| `close_application` | HIGH | `EXTERNAL_SIDE_EFFECT` | No | Closes running allowlisted app by alias (optional PID ownership check) via `taskkill`; protected system apps (`explorer.exe`, etc.) are denied. |

## Planned / Disabled

- **GUI Automation (PyAutoGUI)** (`src/local_agent/tools/desktop.py`): Interface contracts only (`DisabledDesktopController`).
- **MCP Server Scaffolds** (`src/local_agent/mcp/servers/`): Thin `MCPServer` wrappers delegating directly to the Python tool handlers above.

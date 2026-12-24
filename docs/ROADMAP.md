# Roadmap

## Implemented in MVP

- **Milestone 0 — Environment Setup:** Python 3.12 venv, Git repo, project scaffold, YAML configs, prompt templates, Ollama + `qwen3.5:4b` verification, Playwright Chromium setup.
- **Milestone 1 — Agent Core:** `BaseModelProvider` / `OllamaModelProvider`, typed `AgentState`, unified `ToolRegistry`, 10-node LangGraph workflow with conditional edges, CLI (`run`, `chat`, `resume`, `doctor`, `tools`, `eval`).
- **Milestone 2 — File System MVP & Restricted Terminal:** 6 workspace-restricted filesystem tools, 5-action allowlisted diagnostic terminal tool, desktop interface stub, MCP client adapter and thin server scaffolds.
- **Milestone 3 — Browser MVP:** Single-thread `BrowserSessionManager` with dedicated Chromium profile and all 8 Playwright DOM-first browser tools.
- **Milestone 4 — Reliability:** SQLite checkpointing (`SqliteSaver`), `interrupt()` / `Command(resume=...)` human approval, retry/iteration limits, idempotency tracking, artifact offloading, secret-redacted JSONL audit logging, 15-case evaluation harness, automated unit/integration/E2E tests.

## Planned Future Milestones

- **MCP Production Wiring:** Launch stdio MCP servers on demand from `AgentRunner` config and verify cross-process tool invocation.
- **Backend API & Frontend:** FastAPI service exposing session/task/approval endpoints + Streamlit UI in `frontend/`.
- **Desktop Automation:** Permission-gated Windows accessibility/window inspection and optional PyAutoGUI actions.
- **Advanced Memory:** Cross-session task recall / semantic search only when concrete usage justifies complexity.
- **Evaluation Benchmarking & Model Tuning:** Expanded live benchmark suite across local models; optional SFT/QLoRA experiments after collecting verified trajectories.

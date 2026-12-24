# Product Requirements Document (PRD)

## Vision

Provide a trustworthy, local-first autonomous computer agent capable of completing multi-step filesystem and web browser tasks under explicit permission constraints, without relying on paid cloud LLM APIs.

## Target Environment

- **OS:** Windows 11 (64-bit)
- **CPU:** Intel Core 5 210H
- **GPU:** NVIDIA GeForce RTX 5050 Laptop GPU (8 GB VRAM)
- **Runtime:** Python 3.12 (`.venv`), Ollama, Qwen3.5-4B (`qwen3.5:4b`)

## MVP Objectives

1. Understand natural language instructions and produce compact structured plans.
2. Select and invoke registered tools with strict Pydantic input/output validation.
3. Read, search, inspect, and create files strictly within a configured workspace.
4. Automate a dedicated Chromium browser session via Playwright (DOM-first).
5. Support a minimal allowlisted diagnostic terminal interface (no `shell=True`).
6. Pause for human approval via LangGraph `interrupt()` on sensitive actions.
7. Persist conversation state, artifacts, audit logs, and idempotency keys in SQLite.
8. Verify tool outcomes deterministically and report failures honestly instead of hallucinating.

## Out of Scope (MVP)

- Unrestricted shell/terminal execution.
- Desktop mouse/keyboard automation (PyAutoGUI).
- Fine-tuning / QLoRA / vector databases.
- Production web UI / FastAPI backend (reserved in `frontend/`).

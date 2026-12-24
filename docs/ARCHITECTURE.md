# System Architecture

## Logical Layers

```mermaid
flowchart TD
    UI["User Interface Layer (CLI; future Streamlit/FastAPI)"] --> ORCH["Agent Orchestration Layer (LangGraph 10-Node StateGraph)"]
    ORCH --> MODEL["Model Provider Layer (BaseModelProvider / OllamaModelProvider)"]
    ORCH --> CTX["Context Management Layer (Dynamic Filtering, Compaction, Summarization)"]
    ORCH --> SEC["Security & Permission Layer (Default-Deny Policy, Validators, HITL Approval)"]
    ORCH --> TOOLS["Tool Registry & Execution Layer (Filesystem, Browser, Restricted Terminal)"]
    ORCH --> MEM["Memory & Persistence Layer (SQLite Checkpoints, History, ArtifactStore)"]
    ORCH --> OBS["Observability Layer (Loguru JSONL, SecretRedactor, Optional LangSmith)"]
    TOOLS --> MCP["MCP Integration Layer (Client Adapter + Thin Server Scaffolds)"]
    EVAL["Evaluation Layer (JSONL Dataset + 9 Metrics)"] --> ORCH
```

## LangGraph Execution Workflow

```mermaid
flowchart LR
    START([START]) --> IH[Input Handler]
    IH -->|ok| PL[Planner]
    IH -->|stopped/empty| FR[Final Response]
    PL --> CM[Context Manager]
    CM --> TS[Tool Selector]
    TS -->|tool call| PG[Permission Guard]
    TS -->|no tool call| RV[Result Validator]
    TS -->|model error| EH[Error Handler]
    TS -->|limit/stop| FR
    PG -->|allow| TE[Tool Executor]
    PG -->|require_approval| HA[Human Approval interrupt]
    PG -->|deny/invalid| EH
    HA -->|approved| TE
    HA -->|rejected| FR
    HA -->|replan| PL
    TE --> RV
    RV -->|tool ok / anti-hallu| CM
    RV -->|recoverable fail| EH
    RV -->|completed/denied| FR
    EH -->|retry| CM
    EH -->|exhausted/blocked| FR
    FR --> END([END])
```

## Design Principles

- **Explicit DI:** `AgentDependencies` injects config, provider, registry, security engine, context manager, persistence, and audit logger into graph nodes.
- **Zero business logic in LangGraph:** Tools live in `src/local_agent/tools/` and are independently testable.
- **Deterministic control flow:** Permission enforcement, schema validation, iteration/retry budgets, idempotency checks, and anti-hallucination gating run in pure Python rather than relying on the LLM prompt.
- **SQLite-safe state:** All `AgentState` fields are strictly JSON-serializable for `SqliteSaver`.

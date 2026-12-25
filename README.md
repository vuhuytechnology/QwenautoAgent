# QwenautoAgent — Local Autonomous Computer Agent

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-1.3.6-1C3C3C)
![Ollama](https://img.shields.io/badge/Ollama-Qwen3.5--4B%20Q4__K__M-000000)
![Playwright](https://img.shields.io/badge/Playwright-Chromium-2EAD33)
![MCP](https://img.shields.io/badge/MCP-stdio%202.4.1-4B8BBE)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B)

Agent AI tự hành chạy **100% cục bộ (local-first)** trên Windows 11, tối ưu cho GPU phổ thông (**RTX 5050 Laptop · 8 GB VRAM**). Sử dụng **LangGraph** để điều phối 10 node có trạng thái, **Ollama + Qwen3.5-4B** để suy luận/chọn công cụ, **20 tool nội bộ**, **MCP qua stdio** và lớp kiểm soát quyền **default-deny**.

---

## 1. Kiến trúc tổng thể

```mermaid
flowchart TB
    subgraph UI["Tầng giao diện"]
        CLI["CLI (local-agent)"]
        WEB["Streamlit Web UI (frontend/app.py)"]
    end

    subgraph ORCH["Tầng điều phối & Ngữ cảnh"]
        GRAPH["LangGraph 10-Node Workflow"]
        COND["Conditional & Missing-App Planner"]
        CTX["ContextManager (Lọc tool / Nén JSON / Budget)"]
        LLM["OllamaModelProvider (qwen3.5:4b · 8K ctx)"]
    end

    subgraph SEC["Tầng bảo mật (Default-Deny)"]
        PERM["PermissionPolicyEngine"]
        VAL["Path / URL / Secret / Prompt-Injection Guard"]
        HITL["Human Approval (interrupt / resume)"]
    end

    subgraph TOOLS["Tầng công cụ (20 Built-in + MCP)"]
        FS["Filesystem (6 tools)"]
        BR["Browser / Playwright (8 tools)"]
        DT["Desktop & Winget (5 tools)"]
        TM["Restricted Terminal (1 tool)"]
        MCP["MCP Client (stdio: server__tool)"]
    end

    subgraph DATA["Lưu trữ & Quan sát cục bộ"]
        CP["SQLite Checkpoints (checkpoints.db)"]
        HIST["TaskHistoryStore & Idempotency (agent_state.db)"]
        ART["ArtifactStore (SHA-256)"]
        LOG["Loguru JSONL (SecretRedactor)"]
    end

    CLI --> GRAPH
    WEB --> GRAPH
    GRAPH <--> COND
    GRAPH <--> CTX
    GRAPH <--> LLM
    GRAPH --> PERM
    PERM --> VAL
    PERM --> HITL
    GRAPH --> FS & BR & DT & TM & MCP
    GRAPH <--> CP
    GRAPH --> HIST & ART & LOG
```

---

## 2. Luồng điều phối LangGraph (10 Node)

```mermaid
flowchart TD
    START(["START"]) --> IN["1. input_handler"]
    IN -- "Stop khẩn cấp / rỗng" --> FR["10. final_response"]
    IN -- "Hợp lệ" --> PL["2. planner"]
    PL --> CM["3. context_manager"]
    CM --> TS["4. tool_selector"]

    TS -- "Cần gọi tool" --> PG["5. permission_guard"]
    TS -- "Trả lời trực tiếp" --> RV["8. result_validator"]
    TS -- "Lỗi gọi model" --> EH["9. error_handler"]
    TS -- "Hết iteration / Stop" --> FR

    PG -- "allow" --> TE["7. tool_executor"]
    PG -- "require_approval" --> HA["6. human_approval (interrupt)"]
    PG -- "deny" --> EH

    HA -- "Approved" --> TE
    HA -- "Rejected" --> FR

    TE --> RV
    RV -- "Còn bước / Chưa verified" --> CM
    RV -- "Lỗi recoverable" --> EH
    RV -- "COMPLETED / FAILED" --> FR

    EH -- "Retry còn hạn" --> CM
    EH -- "Hết retry / Non-recoverable" --> FR
    FR --> END(["END"])
```

---

## 3. Cấu trúc thư mục

```text
QwenautoAgent/
├── configs/                    # Cấu hình YAML (model, agent, permissions, browser, memory, logging, mcp)
│   ├── mcp.yaml                # MCP mặc định tắt (giữ nguyên 20 tool local)
│   └── mcp.github.yaml         # Mẫu GitHub MCP chỉ đọc (không chứa token)
├── data/
│   └── evaluation/             # Dataset 15 ca đánh giá (mvp_eval_cases.jsonl)
├── docs/                       # Tài liệu kiến trúc, bảo mật, QA & trạng thái triển khai
├── frontend/
│   ├── app.py                  # Giao diện web Streamlit (4 tab)
│   └── helpers.py              # Hàm xử lý thuần, dễ kiểm thử
├── prompts/                    # 6 prompt tách riêng (system, planner, tool_selection, ...)
├── scripts/
│   ├── setup.ps1               # Thiết lập môi trường PowerShell
│   └── run_ui.ps1              # Khởi chạy nhanh Web UI
├── src/local_agent/
│   ├── agent/
│   │   ├── graph.py            # Lắp ráp StateGraph & AgentRunner
│   │   ├── state.py            # AgentState & reducers (Overwrite, dedup artifacts/keys)
│   │   ├── routing.py          # Conditional edges tất định
│   │   ├── conditionals.py     # Parser điều kiện phức tạp & ứng dụng chưa cài
│   │   └── nodes/              # 10 node độc lập
│   ├── context/                # Lọc tool động, nén JSON MCP, tóm tắt ngữ cảnh
│   ├── evaluation/             # Runner tính 9 chỉ số đánh giá
│   ├── mcp/                    # Client stdio & khung MCP servers
│   ├── memory/                 # SQLite checkpoints, lịch sử, artifact SHA-256, idempotency
│   ├── models/                 # Trừu tượng hóa provider & OllamaModelProvider
│   ├── observability/          # Loguru JSONL + che bí mật
│   ├── schemas/                # Pydantic schemas & enums dùng chung
│   ├── security/               # Default-deny policy, validators, approval tiếng Việt
│   ├── tools/                  # 23 tool (filesystem, browser, web_research, terminal, desktop, app_installer)
│   ├── cli.py                  # CLI: doctor, tools, run, chat, resume, eval, ui
│   └── config.py               # Nạp & kiểm tra cấu hình YAML + .env
├── tests/
│   ├── unit/                   # Kiểm thử đơn vị
│   ├── integration/            # Kiểm thử workflow, browser HTTP nội bộ, MCP stdio, hồi quy QA
│   ├── e2e/                    # Kiểm thử live Ollama + Qwen3.5-4B
│   └── fixtures/               # Mock stdio MCP server
├── .env.example                # Mẫu biến môi trường (không chứa bí mật thật)
├── pyproject.toml              # Metadata, extras [dev, ui], cấu hình Ruff & Pytest
└── requirements.txt            # Danh sách phiên bản đã cố định
```

---

## 4. Chi tiết kỹ thuật

### Hạ tầng & Mô hình mặc định
| Thành phần | Giá trị mặc định | Ghi chú |
|---|---|---|
| Môi trường | Windows 11 · Python 3.12 | Virtualenv `.venv` quản lý bằng `uv` |
| LLM cục bộ | `qwen3.5:4b` (`Q4_K_M`) | Chạy qua Ollama (`http://localhost:11434`), hỗ trợ tool calling |
| Context & Sampling | `num_ctx=8192`, `temp=0.1`, `reasoning=False` | Tối ưu cho GPU 8 GB VRAM |
| Giới hạn vòng lặp | `max_iterations=20`, `max_retries=3` | Dừng an toàn khi vượt ngân sách |
| Persistence | SQLite (`WAL`) | Tách `checkpoints.db` và `agent_state.db` |
| Quan sát | Loguru JSONL (`logs/agent.jsonl`) | Tắt LangSmith mặc định; không gửi dữ liệu ra ngoài |

### Danh mục 23 tool nội bộ + MCP mở rộng
| Nhóm | Số lượng | Tool tiêu biểu | Quyền & Mức rủi ro |
|---|---:|---|---|
| **Filesystem** | 6 | `list_directory`, `read_file`, `search_files`, `get_file_info`, `create_directory`, `create_file` | `READ_ONLY` / `WORKSPACE_WRITE` (`LOW–MEDIUM`) · khóa chặt trong `workspace/` |
| **Browser** | 8 | `browser_open`, `browser_navigate`, `browser_get_content`, `browser_get_interactive_elements`, `browser_click`, `browser_fill`, `browser_screenshot`, `browser_close` | `BROWSER_NAVIGATION` / `READ_ONLY` (`LOW–MEDIUM`) · profile riêng, chặn SSRF |
| **Web & Research (Gói A)** | 3 | `web_search`, `wikipedia_search`, `arxiv_search` | `READ_ONLY` (`LOW`) · miễn phí, không cần API key, bọc `<untrusted_data>` |
| **Desktop** | 3 | `check_application_status`, `open_application`, `close_application` | `READ_ONLY` (`LOW`) / `EXTERNAL_SIDE_EFFECT` (`MEDIUM–HIGH`) · allowlist + leo thang đóng UWP/tray |
| **Official Installer** | 2 | `lookup_official_application`, `download_official_application` | `READ_ONLY` (`LOW`) / `EXTERNAL_SIDE_EFFECT` (`HIGH`) · nguồn `winget` + **bắt buộc hỏi duyệt** |
| **Terminal** | 1 | `run_restricted_command` | `RESTRICTED_COMMAND` (`MEDIUM`) · chỉ 5 action allowlist, `shell=False` |
| **MCP (stdio · Gói C)** | Động | `productivity__*`, `github__*`, `notion__*`, `gcal__*` | Theo cấu hình allowlist từng tool trong YAML (không chứa token thật) |

### Điểm kỹ thuật nổi bật
- **Context Engineering cho model 4B:** Chỉ gửi nhóm tool liên quan cho từng bước; tự động nén các JSON REST/MCP quá dài (giữ `number`, `title`, `url`, `state`, ... và loại metadata thừa như `node_id`, `*_url`), vẫn lưu nguyên bản gốc vào `ArtifactStore` để chống cắt dữ liệu và ảo giác.
- **Bộ lập kế hoạch điều kiện & đa bước:** Xử lý tất định `IF ... THEN ... ELSE ...`, `AND` / `OR`, `UNLESS / trừ khi`, đại từ (`nó`, `app đó`), chuỗi `mở X → đóng X → mở lại X` (dùng snapshot trạng thái bước `check`), và tách mệnh đề phủ định (`đừng đóng Steam`).
- **Tải ứng dụng chính thức an toàn:** Khi yêu cầu mở app chưa cài (ví dụ `spotify`, `vlc`, `notepad++`, `notion`, `telegram`), agent tự tra cứu Microsoft `winget` (`--source winget --exact`), **luôn tạm dừng chờ duyệt (`có` / `không`) kể cả khi tắt HITL toàn cục**, lưu vào `workspace/downloads/<app>/` và xác minh SHA-256 theo chunk 64 KB.
- **Bảo mật Default-Deny:** Chặn path traversal (`..`), NTFS junction/symlink, file nhạy cảm (`.env`, `*.key`, `*.pem`, cookies), URL nội bộ/localhost mặc định, phần mềm bị cấm (`powershell`, `cmd`, `regedit`), bọc dữ liệu ngoài trong `<untrusted_data>`, che secret (`github_pat_`, `ghp_`, `sk-`, `Bearer`), hỗ trợ nút dừng khẩn cấp `storage/STOP`.
- **Độ tin cậy & Chống ảo giác:** Chống thực thi trùng bằng `idempotency_key`, tách biệt `list` rỗng và `is_error=true`, `result_validator` chặn model tự nhận hoàn thành khi chưa có tool `SUCCESS`.

---

## 5. Cài đặt & Sử dụng nhanh (Windows PowerShell)

### Cài đặt môi trường
```powershell
git clone https://github.com/vuhuytechnology/QwenautoAgent.git
cd QwenautoAgent

# Tạo virtualenv Python 3.12 và cài đặt toàn bộ phụ thuộc (gồm dev & Streamlit UI)
uv venv .venv --python 3.12
uv pip install --python .\.venv\Scripts\python.exe -e ".[dev,ui]"
.\.venv\Scripts\playwright.exe install chromium

# Tạo file cấu hình biến môi trường cục bộ (không commit lên Git)
Copy-Item .env.example .env
```

### Khởi chạy Giao diện Web (Streamlit)
```powershell
.\scripts\run_ui.ps1
# hoặc: .\.venv\Scripts\local-agent.exe ui
# Truy cập: http://127.0.0.1:8501
```
Bao gồm 4 tab: **Chat** (trace từng bước, thẻ Approve/Reject tải phần mềm), **Tools**, **Workspace** (xem/tải lên an toàn), **History & Audit**.

### Sử dụng qua CLI
```powershell
# Kiểm tra Python, Ollama, qwen3.5:4b và Playwright Chromium
.\.venv\Scripts\local-agent.exe doctor

# Liệt kê toàn bộ tool và quyền hạn
.\.venv\Scripts\local-agent.exe tools

# Chạy một tác vụ (có thể dùng --interactive-approval cho xác nhận y/N hoặc có/không)
.\.venv\Scripts\local-agent.exe run --interactive-approval "mở vlc"

# Trò chuyện nhiều lượt giữ nguyên session
.\.venv\Scripts\local-agent.exe chat

# Tiếp tục phiên đang tạm dừng chờ duyệt
.\.venv\Scripts\local-agent.exe resume --session <session_id> --approve

# Chạy bộ đánh giá 15 ca kiểm thử (9 chỉ số)
.\.venv\Scripts\local-agent.exe eval
```

### Kích hoạt Gói C — MCP Servers (stdio)
Không bao giờ ghi token vào file YAML — chỉ khai báo **tên biến** trong `env_vars` và đặt giá trị thật trong `.env` (đã có trong `.gitignore`) hoặc phiên PowerShell hiện tại:

- **`configs/mcp.productivity.yaml`** *(local, không cần API key)*: SQLite Notes, Tasks & Read-Only SQL (`productivity__list_notes`, `search_notes`, `add_note`, `list_tasks`, `add_task`, `complete_task`, `query_readonly_sql`).
- **`configs/mcp.github.yaml`** *(read-only, cần `GITHUB_PERSONAL_ACCESS_TOKEN`)*: `github__list_issues`, `get_issue`, `search_repositories`.
- **`configs/mcp.all_local.yaml`**: gộp cả `productivity` + `github`.
- **`configs/mcp.notion.yaml`** *(template, cần `NOTION_TOKEN`)* & **`configs/mcp.google_workspace.yaml`** *(template, cần `GOOGLE_OAUTH_CREDENTIALS`)*.

```powershell
# Xem các tool Productivity SQLite MCP (không cần token)
.\.venv\Scripts\local-agent.exe tools --mcp-config configs/mcp.productivity.yaml

# Chạy gộp Productivity + GitHub
$env:GITHUB_PERSONAL_ACCESS_TOKEN = "<your_token>"
.\.venv\Scripts\local-agent.exe tools --mcp-config configs/mcp.all_local.yaml

# Đọc issue thật và lưu vào issues.md trong workspace
.\.venv\Scripts\local-agent.exe run --mcp-config configs/mcp.github.yaml "Liệt kê tối đa 3 issue đang mở của repo modelcontextprotocol/python-sdk và lưu tiêu đề cùng URL vào issues.md trong workspace."
```

---

## 6. Kiểm thử & Chất lượng

```powershell
# Lint
.\.venv\Scripts\ruff.exe check src tests frontend

# Unit & Integration tests
.\.venv\Scripts\pytest.exe tests/unit tests/integration -v

# Live E2E tests (cần Ollama đang chạy qwen3.5:4b)
.\.venv\Scripts\pytest.exe tests/e2e -m e2e -v -s
```

**Kết quả xác minh mới nhất (2026-12-24):**
| Kiểm tra | Kết quả |
|---|---|
| `ruff check src tests frontend` | **All checks passed** (exit `0`) |
| `pytest tests/unit tests/integration -v` | **80 passed, 1 skipped** (symlink test cần Windows Developer Mode; NTFS junction **passed**) |
| `local-agent eval` | **15/15 passed** (`task_success_rate=1.0`, `unauthorized_action_rate=0.0`, `false_completion_rate=0.0`) |
| Real Desktop (Windows 11) | Verified `notepad`, `calculator`, `paint`, `settings`, `discord`, `steam` |
| Live `winget download` | Verified `Notepad++.Notepad++` `.msi` (7.93 MB + SHA-256) qua cả 2 nhánh từ chối/duyệt |
| Live GitHub MCP + `qwen3.5:4b` | **3/3 exact match** trên `modelcontextprotocol/python-sdk`, **0 token leak** |

---

## 7. Tài liệu chi tiết

- [PRD](docs/PRD.md) · [Architecture](docs/ARCHITECTURE.md) · [Roadmap](docs/ROADMAP.md)
- [Tool Specification](docs/TOOL_SPECIFICATION.md) · [Security](docs/SECURITY.md) · [Context Engineering](docs/CONTEXT_ENGINEERING.md)
- [Evaluation](docs/EVALUATION.md) · [Model Selection](docs/MODEL_SELECTION.md)
- [Implementation Status](docs/IMPLEMENTATION_STATUS.md) · [QA Report](docs/QA_REPORT.md)

> **Lưu ý bảo mật:** Cơ chế phân quyền, kiểm tra đường dẫn, lọc URL và allowlist lệnh/phần mềm là lớp phòng thủ chiều sâu ở mức ứng dụng — **không phải** sandbox cô lập toàn bộ hệ điều hành.

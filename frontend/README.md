# Frontend (Streamlit UI)

Basic local web interface for the **Local Autonomous Computer Agent**, allowing multi-turn chat, execution tracing, interactive human approval (HITL), tool inspection, workspace browsing/uploading, and SQLite audit log viewing without using the terminal.

## Launch

From `D:\local-computer-agent`:

```powershell
# Option 1: PowerShell helper script
.\scripts\run_ui.ps1

# Option 2: CLI command
.\.venv\Scripts\local-agent.exe ui
```

Then open `http://127.0.0.1:8501` in your browser.

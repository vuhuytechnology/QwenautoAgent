"""Basic Streamlit frontend UI for the Local Autonomous Computer Agent."""

from __future__ import annotations

import contextlib
import json
import sys
import uuid
from pathlib import Path
from typing import Any

import streamlit as st
from pydantic import ValidationError

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from frontend.helpers import (  # noqa: E402
    collect_system_health,
    discover_mcp_configs,
    format_tool_rows,
    list_workspace_files,
    load_session_turns,
    safe_save_upload,
)

from local_agent.agent.graph import AgentRunner  # noqa: E402
from local_agent.config import load_config  # noqa: E402
from local_agent.mcp.client import MCPConfigurationError  # noqa: E402
from local_agent.security.validators import SecretRedactor  # noqa: E402
from local_agent.security.validators import ValidationError as SecurityValidationError  # noqa: E402

STATUS_BADGE = {
    "COMPLETED": "🟢 COMPLETED",
    "AWAITING_APPROVAL": "🟡 AWAITING_APPROVAL",
    "FAILED": "🔴 FAILED",
    "LIMIT_REACHED": "🟠 LIMIT_REACHED",
    "CANCELLED": "⚪ CANCELLED",
    "EMERGENCY_STOPPED": "🛑 EMERGENCY_STOPPED",
    "RUNNING": "🔵 RUNNING",
}

TEXT_PREVIEW_EXTS = {
    ".md", ".txt", ".json", ".yaml", ".yml", ".csv", ".log", ".py", ".ps1", ".toml", ".ini", ".xml", ".html"
}
IMAGE_PREVIEW_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif"}


def _get_or_create_runner(mcp_config_path: str | None) -> tuple[AgentRunner | None, str | None]:
    active_key = st.session_state.get("runner_mcp_key")
    runner: AgentRunner | None = st.session_state.get("agent_runner")
    if runner is not None and active_key == mcp_config_path:
        return runner, None

    if runner is not None:
        with contextlib.suppress(Exception):
            runner.close()
        st.session_state["agent_runner"] = None

    try:
        mcp_path = Path(mcp_config_path) if mcp_config_path else None
        cfg = load_config(project_root=PROJECT_ROOT, mcp_config_path=mcp_path)
        new_runner = AgentRunner(cfg)
        st.session_state["agent_runner"] = new_runner
        st.session_state["runner_mcp_key"] = mcp_config_path
        st.session_state["runner_error"] = None
        if "human_approval_enabled" not in st.session_state:
            st.session_state["human_approval_enabled"] = bool(cfg.security.human_approval_enabled)
        return new_runner, None
    except (MCPConfigurationError, ValidationError, ValueError, OSError) as exc:
        err = SecretRedactor.redact_text(str(exc))
        st.session_state["runner_error"] = err
        return None, err


def _init_session_state() -> None:
    if "session_id" not in st.session_state:
        st.session_state["session_id"] = f"ui_{uuid.uuid4().hex[:10]}"
    if "chat_turns" not in st.session_state:
        st.session_state["chat_turns"] = []
    if "pending_interrupt" not in st.session_state:
        st.session_state["pending_interrupt"] = None
    if "pending_prompt" not in st.session_state:
        st.session_state["pending_prompt"] = None
    if "mcp_config_choice" not in st.session_state:
        st.session_state["mcp_config_choice"] = str(PROJECT_ROOT / "configs" / "mcp.yaml")


def _record_turn(state: dict[str, Any], prompt_text: str | None = None) -> None:
    turn = {
        "task_id": state.get("task_id", ""),
        "user_input": prompt_text or state.get("user_input", ""),
        "final_response": SecretRedactor.redact_text(str(state.get("final_response", ""))),
        "task_status": state.get("task_status", ""),
        "iteration_count": int(state.get("iteration_count", 0)),
        "task_plan": state.get("task_plan") or [],
        "tool_results": state.get("tool_results") or [],
        "generated_artifacts": state.get("generated_artifacts") or [],
    }
    turns = st.session_state["chat_turns"]
    # Replace in place if resuming the same task_id
    for idx, existing in enumerate(turns):
        if existing.get("task_id") and existing.get("task_id") == turn["task_id"]:
            turns[idx] = turn
            return
    turns.append(turn)


def _render_execution_trace(turn: dict[str, Any]) -> None:
    plan = turn.get("task_plan") or []
    results = turn.get("tool_results") or []
    artifacts = turn.get("generated_artifacts") or []
    if not plan and not results and not artifacts:
        return
    with st.expander(
        f"Chi tiết thực thi (steps={len(plan)}, tools={len(results)}, artifacts={len(artifacts)})",
        expanded=False,
    ):
        if plan:
            st.markdown("**Kế hoạch (Plan)**")
            for s in plan:
                skip = f" — *{s.get('skip_reason')}*" if s.get("skip_reason") else ""
                st.markdown(f"- `#{s.get('step_id')}` **[{s.get('status')}]** {s.get('description')}{skip}")
        if results:
            st.markdown("**Công cụ đã gọi (Tool Results)**")
            for r in results:
                st.markdown(
                    f"- `{r.get('tool_name')}` — status=`{r.get('status')}` "
                    f"({r.get('duration_ms', 0):.0f} ms)"
                )
                if r.get("error_message"):
                    st.caption(SecretRedactor.redact_text(str(r["error_message"])))
                elif r.get("data"):
                    preview = json.dumps(SecretRedactor.redact_value(r["data"]), ensure_ascii=False)
                    if len(preview) > 1200:
                        preview = preview[:1200] + " ...[truncated]"
                    st.code(preview, language="json")
        if artifacts:
            st.markdown("**Artifacts**")
            for art in artifacts:
                art_path = Path(str(art.get("path", "")))
                label = f"{art.get('name')} ({art.get('size_bytes', 0)} B)"
                if art_path.is_file():
                    data = art_path.read_bytes()
                    st.download_button(
                        label=f"Tải {label}",
                        data=data,
                        file_name=art_path.name,
                        key=f"dl_{turn.get('task_id')}_{art.get('artifact_id')}",
                    )
                    if art_path.suffix.lower() in IMAGE_PREVIEW_EXTS:
                        st.image(data, caption=label, width=480)
                else:
                    st.caption(f"- {label} (`{art_path}`)")


def _execute_prompt(runner: AgentRunner, prompt: str) -> None:
    with st.spinner("Đang thực thi tác vụ..."):
        state = runner.run(prompt, session_id=st.session_state["session_id"])
    st.session_state["session_id"] = str(state.get("session_id", st.session_state["session_id"]))
    st.session_state["pending_interrupt"] = state.get("pending_interrupt")
    _record_turn(state, prompt_text=prompt)


def _render_sidebar(mcp_configs: list[Path]) -> tuple[AgentRunner | None, str | None]:
    with st.sidebar:
        st.title("Local Agent Control")

        options = [str(p) for p in mcp_configs]
        if not options:
            options = [str(PROJECT_ROOT / "configs" / "mcp.yaml")]
        current_choice = st.session_state["mcp_config_choice"]
        if current_choice not in options:
            current_choice = options[0]
            st.session_state["mcp_config_choice"] = current_choice

        selected_mcp = st.selectbox(
            "Cấu hình MCP",
            options=options,
            index=options.index(current_choice),
            format_func=lambda s: Path(s).name,
        )
        col_reload, col_health = st.columns(2)
        if col_reload.button("Nạp lại", use_container_width=True):
            old: AgentRunner | None = st.session_state.get("agent_runner")
            if old is not None:
                old.close()
            st.session_state["agent_runner"] = None
            st.session_state["runner_mcp_key"] = None
            st.session_state["mcp_config_choice"] = selected_mcp
        else:
            st.session_state["mcp_config_choice"] = selected_mcp

        runner, runner_err = _get_or_create_runner(st.session_state["mcp_config_choice"])
        if runner_err:
            st.error(f"Không nạp được agent/MCP:\n{runner_err}")
            return None, runner_err
        assert runner is not None

        if col_health.button("Kiểm tra", use_container_width=True):
            st.session_state["health_cache"] = collect_system_health(runner.config)
        if "health_cache" not in st.session_state:
            st.session_state["health_cache"] = collect_system_health(runner.config)

        health = st.session_state["health_cache"]
        st.subheader("Trạng thái hệ thống")
        st.caption(
            f"Ollama ({health['model']}): "
            f"{'🟢 Ready' if health['ollama_reachable'] and health['model_available'] else '🔴 Offline'}"
        )
        st.caption(f"Playwright Chromium: {'🟢 Ready' if health['playwright_ready'] else '🔴 Missing'}")
        mcp_label = ", ".join(health["mcp_servers"]) if health["mcp_servers"] else "Tắt"
        st.caption(f"MCP servers: {mcp_label}")

        st.divider()
        st.subheader("Bảo mật")
        approval_val = st.toggle(
            "Yêu cầu duyệt thủ công (HITL)",
            value=bool(st.session_state.get("human_approval_enabled", runner.config.security.human_approval_enabled)),
        )
        st.session_state["human_approval_enabled"] = approval_val
        runner.config.security.human_approval_enabled = approval_val

        stop_file = runner.config.security.emergency_stop_file
        stop_active = stop_file.exists()
        new_stop = st.toggle("Emergency Stop (storage/STOP)", value=stop_active)
        if new_stop and not stop_active:
            stop_file.parent.mkdir(parents=True, exist_ok=True)
            stop_file.write_text("STOP", encoding="utf-8")
            st.warning("Đã bật Emergency Stop.")
        elif not new_stop and stop_active:
            stop_file.unlink(missing_ok=True)
            st.success("Đã tắt Emergency Stop.")

        st.divider()
        st.subheader("Phiên làm việc (Session)")
        st.code(st.session_state["session_id"], language=None)
        if st.button("Phiên mới (New Session)", use_container_width=True):
            st.session_state["session_id"] = f"ui_{uuid.uuid4().hex[:10]}"
            st.session_state["chat_turns"] = []
            st.session_state["pending_interrupt"] = None
            st.rerun()

        sessions = runner.history_store.list_sessions(limit=20)
        if sessions:
            sid_options = [s["session_id"] for s in sessions]
            chosen_sid = st.selectbox(
                "Khôi phục session cũ",
                options=["-- Chọn --", *sid_options],
                index=0,
            )
            if chosen_sid != "-- Chọn --" and st.button("Tải session", use_container_width=True):
                st.session_state["session_id"] = chosen_sid
                st.session_state["chat_turns"] = load_session_turns(runner.history_store, chosen_sid)
                st.session_state["pending_interrupt"] = runner.get_state(chosen_sid).get("pending_interrupt")
                st.rerun()

        return runner, None


def _render_chat_tab(runner: AgentRunner) -> None:
    st.subheader("Trò chuyện & thực thi tác vụ")

    quick_cols = st.columns(3)
    examples = [
        ("Liệt kê workspace", "Liệt kê các file trong thư mục workspace"),
        ("Kiểm tra Notepad", "Nếu Notepad chưa mở thì mở Notepad"),
        ("Phiên bản Python", "Kiểm tra phiên bản Python hiện tại"),
    ]
    if runner.config.mcp.enabled:
        examples.append(
            ("GitHub Issues", "Liệt kê 3 issue đang mở của repo octocat/Hello-World và lưu vào issues.md")
        )
        quick_cols = st.columns(4)
    for col, (label, prompt) in zip(quick_cols, examples, strict=False):
        if col.button(label, use_container_width=True):
            st.session_state["pending_prompt"] = prompt

    for turn in st.session_state["chat_turns"]:
        with st.chat_message("user"):
            st.write(turn.get("user_input", ""))
        with st.chat_message("assistant"):
            badge = STATUS_BADGE.get(str(turn.get("task_status", "")), str(turn.get("task_status", "")))
            st.caption(f"{badge} · iters={turn.get('iteration_count', 0)} · task=`{turn.get('task_id', '')}`")
            st.write(turn.get("final_response") or "(Chưa có phản hồi cuối — có thể đang chờ phê duyệt.)")
            _render_execution_trace(turn)

    pending = st.session_state.get("pending_interrupt")
    if pending:
        is_download = pending.get("tool_name") == "download_official_application"
        with st.container(border=True):
            if is_download:
                st.warning("📥 **Ứng dụng chưa có trên máy — Xác nhận tải bản chính thức**")
                st.write(pending.get("reason"))
            else:
                st.warning(f"⚠️ **Cần phê duyệt thủ công:** `{pending.get('tool_name')}`")
                st.write(f"**Lý do:** {pending.get('reason')}")
            st.write(f"**Mức rủi ro:** `{pending.get('risk_level')}` · **Quyền:** `{pending.get('permission_category')}`")
            st.code(json.dumps(pending.get("arguments_redacted", {}), indent=2, ensure_ascii=False), language="json")
            comment = st.text_input("Ghi chú quyết định (tùy chọn)", key="approval_comment")
            c1, c2 = st.columns(2)
            approve_label = "✅ Có, tải bản chính thức" if is_download else "✅ Phê duyệt (Approve)"
            reject_label = "⛔ Không tải" if is_download else "⛔ Từ chối (Reject)"
            if c1.button(approve_label, type="primary", use_container_width=True):
                with st.spinner("Đang tiếp tục tác vụ..."):
                    state = runner.resume(
                        st.session_state["session_id"], {"approved": True, "comment": comment}
                    )
                st.session_state["pending_interrupt"] = state.get("pending_interrupt")
                _record_turn(state)
                st.rerun()
            if c2.button(reject_label, use_container_width=True):
                with st.spinner("Đang hủy hành động..."):
                    state = runner.resume(
                        st.session_state["session_id"], {"approved": False, "comment": comment}
                    )
                st.session_state["pending_interrupt"] = state.get("pending_interrupt")
                _record_turn(state)
                st.rerun()

    user_prompt = st.chat_input("Nhập yêu cầu (tiếng Việt hoặc tiếng Anh)...")
    if not user_prompt and st.session_state.get("pending_prompt"):
        user_prompt = st.session_state.pop("pending_prompt")

    if user_prompt:
        _execute_prompt(runner, user_prompt)
        st.rerun()


def _render_tools_tab(runner: AgentRunner) -> None:
    st.subheader("Danh sách công cụ đã đăng ký")
    rows = format_tool_rows(runner.tool_registry)
    categories = sorted({r["category"] for r in rows})
    sources = sorted({r["source"] for r in rows})
    c1, c2 = st.columns(2)
    sel_cat = c1.multiselect("Lọc theo category", options=categories, default=categories)
    sel_src = c2.multiselect("Lọc theo source", options=sources, default=sources)
    filtered = [r for r in rows if r["category"] in sel_cat and r["source"] in sel_src]
    st.caption(f"Hiển thị {len(filtered)} / {len(rows)} tool.")
    st.dataframe(filtered, use_container_width=True, hide_index=True)


def _render_workspace_tab(runner: AgentRunner) -> None:
    st.subheader("Workspace Explorer")
    ws = runner.config.workspace_dir
    st.caption(f"Đường dẫn workspace: `{ws}`")

    uploaded = st.file_uploader("Tải file vào workspace (chặn đường dẫn vượt quyền & file nhạy cảm)")
    if uploaded is not None and st.button("Lưu vào workspace"):
        try:
            saved = safe_save_upload(
                ws,
                uploaded.name,
                uploaded.getvalue(),
                runner.config.security.sensitive_file_patterns,
            )
            st.success(f"Đã lưu: `{saved.relative_to(ws).as_posix()}`")
        except (SecurityValidationError, OSError) as exc:
            st.error(str(exc))

    files = list_workspace_files(ws, runner.config.security.sensitive_file_patterns)
    if not files:
        st.info("Workspace hiện chưa có file nào.")
        return
    chosen_rel = st.selectbox("Chọn file để xem", options=[f["rel_path"] for f in files])
    chosen = next(f for f in files if f["rel_path"] == chosen_rel)
    abs_path: Path = chosen["abs_path"]
    raw_bytes = abs_path.read_bytes()
    st.download_button(
        f"Tải xuống {abs_path.name} ({chosen['size_bytes']} B)",
        data=raw_bytes,
        file_name=abs_path.name,
    )
    ext = abs_path.suffix.lower()
    if ext in IMAGE_PREVIEW_EXTS:
        st.image(raw_bytes, caption=chosen_rel)
    elif ext in TEXT_PREVIEW_EXTS or chosen["size_bytes"] <= 32_768:
        content = raw_bytes.decode("utf-8", errors="replace")
        if ext == ".md":
            st.markdown(content)
        else:
            st.code(content[:10_000], language=ext.lstrip(".") or None)


def _render_history_tab(runner: AgentRunner) -> None:
    st.subheader("Lịch sử tác vụ & Audit Log")
    tasks = runner.history_store.list_tasks(limit=50)
    if not tasks:
        st.info("Chưa có tác vụ nào được lưu trong SQLite.")
        return
    table_rows = [
        {
            "task_id": t["task_id"],
            "session_id": t["session_id"],
            "status": t["status"],
            "iters": t["iteration_count"],
            "user_input": str(t["user_input"])[:80],
            "updated_at": t["updated_at"],
        }
        for t in tasks
    ]
    st.dataframe(table_rows, use_container_width=True, hide_index=True)

    selected_tid = st.selectbox("Xem audit events của task", options=[t["task_id"] for t in tasks])
    events = runner.history_store.list_audit_events(selected_tid)
    if events:
        redacted_events = [
            {
                "node": e["node"],
                "tool": e.get("selected_tool") or "",
                "status": e["status"],
                "latency_ms": round(float(e.get("latency_ms", 0.0)), 1),
                "error_category": e.get("error_category") or "",
                "args": SecretRedactor.redact_text(str(e.get("arguments_json", "{}"))),
                "details": SecretRedactor.redact_text(str(e.get("details", ""))),
            }
            for e in events
        ]
        st.dataframe(redacted_events, use_container_width=True, hide_index=True)


def main() -> None:
    st.set_page_config(
        page_title="Local Autonomous Computer Agent",
        page_icon="🤖",
        layout="wide",
    )
    _init_session_state()
    mcp_configs = discover_mcp_configs(PROJECT_ROOT)
    runner, _ = _render_sidebar(mcp_configs)

    st.title("🤖 Local Autonomous Computer Agent")
    if runner is None:
        st.info("Sửa cấu hình MCP ở thanh bên rồi bấm **Nạp lại** để bắt đầu.")
        return

    tab_chat, tab_tools, tab_ws, tab_hist = st.tabs(
        ["💬 Chat", "🧰 Tools", "📁 Workspace", "📜 History & Audit"]
    )
    with tab_chat:
        _render_chat_tab(runner)
    with tab_tools:
        _render_tools_tab(runner)
    with tab_ws:
        _render_workspace_tab(runner)
    with tab_hist:
        _render_history_tab(runner)


if __name__ == "__main__":
    main()

"""Local SQLite Notes, Tasks & Read-Only SQL stdio MCP server (Package C).

Stores data at `<LOCAL_AGENT_STORAGE_DIR>/productivity.db` (defaults to `storage/productivity.db`
under the project root). Read-only SQL uses BOTH statement validation and SQLite URI `mode=ro`.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from local_agent.config import load_config

_FORBIDDEN_SQL_RE = re.compile(
    r"(?i)\b(?:insert|update|delete|drop|alter|attach|detach|create|replace|vacuum|reindex|pragma\s+(?!table_info\b))\b"
)
_ALLOWED_SQL_START_RE = re.compile(r"(?is)^\s*(?:select|with|pragma\s+table_info)\b")
_VALID_PRIORITIES = {"low", "medium", "high"}
_VALID_TASK_STATUSES = {"open", "completed", "all"}


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _resolve_db_path() -> Path:
    env_storage = os.getenv("LOCAL_AGENT_STORAGE_DIR")
    if env_storage:
        storage_dir = Path(env_storage).resolve()
    else:
        cfg = load_config()
        storage_dir = cfg.storage_dir.resolve()
    storage_dir.mkdir(parents=True, exist_ok=True)
    return storage_dir / "productivity.db"


def _connect_rw(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS notes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            body TEXT NOT NULL,
            tags TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS tasks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'open',
            priority TEXT NOT NULL DEFAULT 'medium',
            due_date TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL,
            completed_at TEXT
        )
        """
    )
    conn.commit()
    return conn


def _validate_readonly_sql(sql: str) -> str:
    cleaned = (sql or "").strip()
    if not cleaned:
        raise ValueError("SQL query must not be empty.")
    # Reject multiple statements separated by semicolon
    without_trailing = cleaned[:-1].strip() if cleaned.endswith(";") else cleaned
    if ";" in without_trailing:
        raise ValueError("Only a single read-only SQL statement is allowed.")
    if not _ALLOWED_SQL_START_RE.match(without_trailing):
        raise ValueError("Only SELECT, WITH, or PRAGMA table_info queries are permitted.")
    if _FORBIDDEN_SQL_RE.search(without_trailing):
        raise ValueError("Write, DDL, or administrative SQL keywords are forbidden.")
    return without_trailing


def _connect_ro(db_path: Path) -> sqlite3.Connection:
    uri = db_path.resolve().as_uri() + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def create_server() -> Any:
    """Create the local SQLite Notes/Tasks/Read-Only SQL MCP server."""
    from mcp.server.mcpserver import MCPServer

    db_path = _resolve_db_path()
    # Ensure schema exists once before any read-only queries run
    init_conn = _connect_rw(db_path)
    init_conn.close()

    mcp = MCPServer("local-agent-productivity")

    @mcp.tool()
    def list_notes(limit: int = 20) -> str:
        """List recent local notes stored in SQLite."""
        safe_limit = max(1, min(int(limit), 100))
        with _connect_rw(db_path) as conn:
            rows = conn.execute(
                "SELECT id, title, body, tags, created_at FROM notes ORDER BY id DESC LIMIT ?",
                (safe_limit,),
            ).fetchall()
        return json.dumps({"notes": [dict(r) for r in rows], "count": len(rows)}, ensure_ascii=False)

    @mcp.tool()
    def search_notes(query: str, limit: int = 20) -> str:
        """Search local notes by title, body, or tags (case-insensitive)."""
        q = (query or "").strip()
        if not q:
            raise ValueError("query must not be empty.")
        safe_limit = max(1, min(int(limit), 100))
        like = f"%{q}%"
        with _connect_rw(db_path) as conn:
            rows = conn.execute(
                """
                SELECT id, title, body, tags, created_at FROM notes
                WHERE title LIKE ? COLLATE NOCASE
                   OR body LIKE ? COLLATE NOCASE
                   OR tags LIKE ? COLLATE NOCASE
                ORDER BY id DESC LIMIT ?
                """,
                (like, like, like, safe_limit),
            ).fetchall()
        return json.dumps(
            {"query": q, "notes": [dict(r) for r in rows], "count": len(rows)},
            ensure_ascii=False,
        )

    @mcp.tool()
    def add_note(title: str, body: str, tags: str = "") -> str:
        """Create and persist a new note in local SQLite storage."""
        clean_title = (title or "").strip()
        clean_body = (body or "").strip()
        if not clean_title:
            raise ValueError("title must not be empty.")
        now = _utc_now()
        with _connect_rw(db_path) as conn:
            cur = conn.execute(
                "INSERT INTO notes (title, body, tags, created_at) VALUES (?, ?, ?, ?)",
                (clean_title, clean_body, (tags or "").strip(), now),
            )
            conn.commit()
            note_id = int(cur.lastrowid)
        return json.dumps(
            {
                "created": True,
                "note": {
                    "id": note_id,
                    "title": clean_title,
                    "body": clean_body,
                    "tags": (tags or "").strip(),
                    "created_at": now,
                },
            },
            ensure_ascii=False,
        )

    @mcp.tool()
    def list_tasks(status: str = "open", limit: int = 20) -> str:
        """List local tasks filtered by status ('open', 'completed', or 'all')."""
        norm_status = (status or "open").strip().lower()
        if norm_status not in _VALID_TASK_STATUSES:
            raise ValueError("status must be one of: open, completed, all.")
        safe_limit = max(1, min(int(limit), 100))
        with _connect_rw(db_path) as conn:
            if norm_status == "all":
                rows = conn.execute(
                    "SELECT id, title, status, priority, due_date, created_at, completed_at FROM tasks ORDER BY id DESC LIMIT ?",
                    (safe_limit,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT id, title, status, priority, due_date, created_at, completed_at FROM tasks WHERE status = ? ORDER BY id DESC LIMIT ?",
                    (norm_status, safe_limit),
                ).fetchall()
        return json.dumps(
            {"status": norm_status, "tasks": [dict(r) for r in rows], "count": len(rows)},
            ensure_ascii=False,
        )

    @mcp.tool()
    def add_task(title: str, priority: str = "medium", due_date: str = "") -> str:
        """Create a new local task in SQLite storage."""
        clean_title = (title or "").strip()
        if not clean_title:
            raise ValueError("title must not be empty.")
        norm_prio = (priority or "medium").strip().lower()
        if norm_prio not in _VALID_PRIORITIES:
            raise ValueError("priority must be one of: low, medium, high.")
        now = _utc_now()
        with _connect_rw(db_path) as conn:
            cur = conn.execute(
                "INSERT INTO tasks (title, status, priority, due_date, created_at) VALUES (?, 'open', ?, ?, ?)",
                (clean_title, norm_prio, (due_date or "").strip(), now),
            )
            conn.commit()
            task_id = int(cur.lastrowid)
        return json.dumps(
            {
                "created": True,
                "task": {
                    "id": task_id,
                    "title": clean_title,
                    "status": "open",
                    "priority": norm_prio,
                    "due_date": (due_date or "").strip(),
                    "created_at": now,
                    "completed_at": None,
                },
            },
            ensure_ascii=False,
        )

    @mcp.tool()
    def complete_task(task_id: int) -> str:
        """Mark an existing local task as completed by ID."""
        tid = int(task_id)
        now = _utc_now()
        with _connect_rw(db_path) as conn:
            cur = conn.execute(
                "UPDATE tasks SET status = 'completed', completed_at = ? WHERE id = ?",
                (now, tid),
            )
            conn.commit()
            if cur.rowcount == 0:
                raise ValueError(f"Task ID {tid} not found.")
            row = conn.execute(
                "SELECT id, title, status, priority, due_date, created_at, completed_at FROM tasks WHERE id = ?",
                (tid,),
            ).fetchone()
        return json.dumps({"completed": True, "task": dict(row)}, ensure_ascii=False)

    @mcp.tool()
    def query_readonly_sql(sql: str, limit: int = 50) -> str:
        """Execute a single read-only SQL query (SELECT/WITH/PRAGMA table_info) against productivity.db."""
        validated = _validate_readonly_sql(sql)
        safe_limit = max(1, min(int(limit), 200))
        with _connect_ro(db_path) as conn:
            cur = conn.execute(validated)
            rows = cur.fetchmany(safe_limit)
            cols = [d[0] for d in (cur.description or [])]
        return json.dumps(
            {
                "columns": cols,
                "rows": [dict(r) for r in rows],
                "row_count": len(rows),
                "limit": safe_limit,
            },
            ensure_ascii=False,
        )

    return mcp


if __name__ == "__main__":
    create_server().run()

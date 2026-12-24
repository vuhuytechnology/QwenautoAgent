"""SQLite persistence for sessions, tasks, artifacts, audit events, and idempotency keys."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import threading
import uuid
from pathlib import Path
from typing import Any

from local_agent.schemas.models import ArtifactRef, utc_now_iso

_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _sanitize_filename(name: str) -> str:
    cleaned = _SAFE_NAME_RE.sub("_", Path(name).name).strip("._")
    return cleaned or "artifact.bin"


class TaskHistoryStore:
    """Thread-safe local SQLite database for execution history, artifacts, and idempotency."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path.resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{}'
                );
                CREATE TABLE IF NOT EXISTS tasks (
                    task_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    user_input TEXT NOT NULL,
                    status TEXT NOT NULL,
                    iteration_count INTEGER NOT NULL DEFAULT 0,
                    final_response TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS artifacts (
                    artifact_id TEXT PRIMARY KEY,
                    task_id TEXT NOT NULL,
                    name TEXT NOT NULL,
                    artifact_type TEXT NOT NULL,
                    path TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    sha256 TEXT NOT NULL,
                    mime_type TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS audit_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    task_id TEXT NOT NULL,
                    node TEXT NOT NULL,
                    selected_tool TEXT,
                    arguments_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    latency_ms REAL NOT NULL,
                    error_category TEXT,
                    retry_count INTEGER NOT NULL DEFAULT 0,
                    token_usage_json TEXT NOT NULL DEFAULT '{}',
                    details TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS idempotency_keys (
                    idempotency_key TEXT PRIMARY KEY,
                    task_id TEXT NOT NULL,
                    tool_name TEXT NOT NULL,
                    result_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )
            self._conn.commit()

    def ensure_session(self, session_id: str, metadata: dict[str, Any] | None = None) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR IGNORE INTO sessions (session_id, created_at, metadata_json) VALUES (?, ?, ?)",
                (session_id, utc_now_iso(), json.dumps(metadata or {}, ensure_ascii=False)),
            )
            self._conn.commit()

    def upsert_task(
        self,
        *,
        task_id: str,
        session_id: str,
        user_input: str,
        status: str,
        iteration_count: int = 0,
        final_response: str = "",
    ) -> None:
        now = utc_now_iso()
        self.ensure_session(session_id)
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO tasks (task_id, session_id, user_input, status, iteration_count, final_response, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(task_id) DO UPDATE SET
                    status=excluded.status,
                    iteration_count=excluded.iteration_count,
                    final_response=excluded.final_response,
                    updated_at=excluded.updated_at
                """,
                (task_id, session_id, user_input, status, iteration_count, final_response, now, now),
            )
            self._conn.commit()

    def list_sessions(self, limit: int = 30) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT
                    s.session_id,
                    s.created_at,
                    COUNT(t.task_id) AS task_count,
                    COALESCE(MAX(t.updated_at), s.created_at) AS last_activity
                FROM sessions s
                LEFT JOIN tasks t ON t.session_id = s.session_id
                GROUP BY s.session_id, s.created_at
                ORDER BY last_activity DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_task(self, task_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM tasks WHERE task_id = ?", (task_id,)).fetchone()
            return dict(row) if row else None

    def list_tasks(self, session_id: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            if session_id:
                rows = self._conn.execute(
                    "SELECT * FROM tasks WHERE session_id = ? ORDER BY updated_at DESC LIMIT ?",
                    (session_id, limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM tasks ORDER BY updated_at DESC LIMIT ?", (limit,)
                ).fetchall()
            return [dict(r) for r in rows]

    def record_artifact(self, ref: ArtifactRef) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO artifacts
                (artifact_id, task_id, name, artifact_type, path, size_bytes, sha256, mime_type, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ref.artifact_id,
                    ref.task_id,
                    ref.name,
                    ref.artifact_type,
                    ref.path,
                    ref.size_bytes,
                    ref.sha256,
                    ref.mime_type,
                    ref.created_at,
                ),
            )
            self._conn.commit()

    def list_artifacts(self, task_id: str) -> list[ArtifactRef]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM artifacts WHERE task_id = ? ORDER BY created_at ASC", (task_id,)
            ).fetchall()
            return [ArtifactRef(**dict(r)) for r in rows]

    def record_audit_event(self, event: dict[str, Any]) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO audit_events
                (session_id, task_id, node, selected_tool, arguments_json, status, latency_ms,
                 error_category, retry_count, token_usage_json, details, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event.get("session_id", ""),
                    event.get("task_id", ""),
                    event.get("node", ""),
                    event.get("selected_tool"),
                    json.dumps(event.get("arguments_redacted", {}), ensure_ascii=False),
                    event.get("status", ""),
                    float(event.get("latency_ms", 0.0)),
                    event.get("error_category"),
                    int(event.get("retry_count", 0)),
                    json.dumps(event.get("token_usage", {}), ensure_ascii=False),
                    str(event.get("details", "")),
                    utc_now_iso(),
                ),
            )
            self._conn.commit()

    def list_audit_events(self, task_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM audit_events WHERE task_id = ? ORDER BY id ASC", (task_id,)
            ).fetchall()
            return [dict(r) for r in rows]

    def has_idempotency_key(self, key: str) -> bool:
        with self._lock:
            row = self._conn.execute(
                "SELECT 1 FROM idempotency_keys WHERE idempotency_key = ?", (key,)
            ).fetchone()
            return row is not None

    def get_idempotency_result(self, key: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT result_json FROM idempotency_keys WHERE idempotency_key = ?", (key,)
            ).fetchone()
            return json.loads(row["result_json"]) if row else None

    def record_idempotency_result(
        self, key: str, task_id: str, tool_name: str, result: dict[str, Any]
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO idempotency_keys
                (idempotency_key, task_id, tool_name, result_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (key, task_id, tool_name, json.dumps(result, ensure_ascii=False), utc_now_iso()),
            )
            self._conn.commit()

    def close(self) -> None:
        """Explicitly close SQLite connection (important on Windows to avoid file locks)."""
        with self._lock:
            self._conn.close()


class ArtifactStore:
    """Stores large outputs (screenshots, full webpages, file dumps) outside chat history."""

    def __init__(self, artifacts_dir: Path, history_store: TaskHistoryStore | None = None) -> None:
        self.artifacts_dir = artifacts_dir.resolve()
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.history_store = history_store

    def save_bytes(
        self,
        *,
        task_id: str,
        name: str,
        data: bytes,
        artifact_type: str = "file",
        mime_type: str = "application/octet-stream",
    ) -> ArtifactRef:
        artifact_id = f"art_{uuid.uuid4().hex[:12]}"
        safe_task = _sanitize_filename(task_id)
        safe_name = _sanitize_filename(name)
        target_dir = self.artifacts_dir / safe_task
        target_dir.mkdir(parents=True, exist_ok=True)
        target_path = target_dir / f"{artifact_id}_{safe_name}"
        target_path.write_bytes(data)

        digest = hashlib.sha256(data).hexdigest()
        ref = ArtifactRef(
            artifact_id=artifact_id,
            task_id=task_id,
            name=safe_name,
            artifact_type=artifact_type,
            path=str(target_path),
            size_bytes=len(data),
            sha256=digest,
            mime_type=mime_type,
        )
        if self.history_store is not None:
            self.history_store.record_artifact(ref)
        return ref

    def save_text(
        self,
        *,
        task_id: str,
        name: str,
        text: str,
        artifact_type: str = "text",
        mime_type: str = "text/plain; charset=utf-8",
    ) -> ArtifactRef:
        return self.save_bytes(
            task_id=task_id,
            name=name,
            data=text.encode("utf-8"),
            artifact_type=artifact_type,
            mime_type=mime_type,
        )

    def register_existing_file(
        self,
        *,
        task_id: str,
        path: Path,
        artifact_type: str = "workspace_file",
        mime_type: str = "application/octet-stream",
    ) -> ArtifactRef:
        resolved = path.resolve()
        size_bytes = resolved.stat().st_size
        hasher = hashlib.sha256()
        with resolved.open("rb") as fh:
            for chunk in iter(lambda: fh.read(65_536), b""):
                hasher.update(chunk)
        artifact_id = f"art_{uuid.uuid4().hex[:12]}"
        ref = ArtifactRef(
            artifact_id=artifact_id,
            task_id=task_id,
            name=resolved.name,
            artifact_type=artifact_type,
            path=str(resolved),
            size_bytes=size_bytes,
            sha256=hasher.hexdigest(),
            mime_type=mime_type,
        )
        if self.history_store is not None:
            self.history_store.record_artifact(ref)
        return ref

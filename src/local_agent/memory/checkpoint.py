"""LangGraph checkpointer lifecycle wrapper supporting SQLite and in-memory modes."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver

from local_agent.config import MemoryConfig


class CheckpointManager:
    """Manages a LangGraph checkpointer with explicit close() cleanup for Windows."""

    def __init__(self, config: MemoryConfig) -> None:
        self.config = config
        self._conn: sqlite3.Connection | None = None
        if config.in_memory_only or not config.enable_sqlite_checkpoints:
            self.checkpointer: Any = MemorySaver()
        else:
            db_path: Path = config.checkpoint_db_path.resolve()
            db_path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
            saver = SqliteSaver(self._conn)
            saver.setup()
            self.checkpointer = saver

    def close(self) -> None:
        """Close the underlying SQLite connection if opened."""
        if self._conn is not None:
            self._conn.close()
            self._conn = None

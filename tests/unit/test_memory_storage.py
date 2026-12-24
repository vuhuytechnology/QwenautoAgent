"""Unit tests for SQLite persistence, artifact storage, and idempotency keys."""

from __future__ import annotations

from local_agent.memory.storage import ArtifactStore, TaskHistoryStore


def test_history_and_artifact_store(isolated_config) -> None:
    store = TaskHistoryStore(isolated_config.memory.state_db_path)
    arts = ArtifactStore(isolated_config.memory.artifacts_dir, history_store=store)
    try:
        store.upsert_task(
            task_id="t1",
            session_id="s1",
            user_input="Read file",
            status="RUNNING",
            iteration_count=1,
        )
        task = store.get_task("t1")
        assert task is not None and task["status"] == "RUNNING"

        ref = arts.save_text(task_id="t1", name="dump.txt", text="hello world")
        listed = store.list_artifacts("t1")
        assert len(listed) == 1
        assert listed[0].artifact_id == ref.artifact_id
        assert len(listed[0].sha256) == 64

        store.record_idempotency_result("k1", "t1", "create_file", {"status": "SUCCESS"})
        assert store.has_idempotency_key("k1") is True
        assert store.get_idempotency_result("k1") == {"status": "SUCCESS"}
    finally:
        store.close()

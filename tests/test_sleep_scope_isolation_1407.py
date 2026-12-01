"""Regression tests for issue #1407: sleep() must not leak session-scoped rows into global summaries."""

import sqlite3

from mnemosyne.core.beam import BeamMemory


def test_sleep_separates_session_and_global_rows_sharing_a_source(tmp_path, monkeypatch):
    monkeypatch.setenv("MNEMOSYNE_NO_EMBEDDINGS", "1")
    monkeypatch.setenv("MNEMOSYNE_LLM_ENABLED", "false")
    db_path = str(tmp_path / "mixed_scope.db")

    writer = BeamMemory(session_id="thread-alpha", db_path=db_path)
    other = BeamMemory(session_id="thread-beta", db_path=db_path)
    writer.remember(
        "Private launch codename SAPPHIRE for the alpha team",
        source="conversation",
        scope="session",
    )
    writer.remember(
        "Public lunch choice is noodles on Friday",
        source="conversation",
        scope="global",
    )

    result = writer.sleep(force=True)
    assert result["status"] == "consolidated"
    assert result["items_consolidated"] == 2
    assert result["summaries_created"] == 2

    conn = sqlite3.connect(db_path)
    rows = conn.execute(
        "SELECT scope, content FROM episodic_memory WHERE session_id = ? ORDER BY scope",
        ("thread-alpha",),
    ).fetchall()
    conn.close()

    by_scope = {scope: content for scope, content in rows}
    assert set(by_scope) == {"global", "session"}
    assert "SAPPHIRE" in by_scope["session"]
    assert "noodles" not in by_scope["session"]
    assert "noodles" in by_scope["global"]
    assert "SAPPHIRE" not in by_scope["global"]

    private_hits = other.recall("SAPPHIRE launch codename", top_k=10)
    assert not any("SAPPHIRE" in (h.get("content") or "") for h in private_hits)

    public_hits = other.recall("noodles Friday lunch", top_k=10)
    assert any("noodles" in (h.get("content") or "") for h in public_hits)

    owner_hits = writer.recall("SAPPHIRE launch codename", top_k=10)
    assert any("SAPPHIRE" in (h.get("content") or "") for h in owner_hits)


def test_sleep_keeps_single_scope_null_scope_and_all_sessions_isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("MNEMOSYNE_NO_EMBEDDINGS", "1")
    monkeypatch.setenv("MNEMOSYNE_LLM_ENABLED", "false")
    db_path = str(tmp_path / "null_scope.db")

    writer = BeamMemory(session_id="thread-null", db_path=db_path)
    runner = BeamMemory(session_id="maintenance-runner", db_path=db_path)
    other = BeamMemory(session_id="thread-other", db_path=db_path)
    null_id = writer.remember(
        "Legacy secret token ORION99 stored with null scope",
        source="conversation",
        scope="session",
    )
    writer.conn.execute(
        "UPDATE working_memory SET scope = NULL WHERE id = ?",
        (null_id,),
    )
    writer.conn.commit()
    writer.remember(
        "Shared office wifi guest room",
        source="conversation",
        scope="global",
    )

    preview = writer.sleep(dry_run=True, force=True)
    assert preview["status"] == "dry_run"
    assert preview["summaries_created"] == 2

    applied = runner.sleep_all_sessions(force=True)
    assert applied["sessions_consolidated"] == 1
    assert applied["summaries_created"] == 2

    leaked = other.recall("ORION99 secret token", top_k=10)
    assert not any("ORION99" in (h.get("content") or "") for h in leaked)

    shared = other.recall("office wifi guest room", top_k=10)
    assert any("wifi" in (h.get("content") or "") for h in shared)

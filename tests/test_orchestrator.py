"""Tests for the recall orchestrator compatibility wrapper."""

import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path

import pytest


def test_orchestrate_recall_with_beam_instance():
    from mnemosyne.core.beam import BeamMemory
    from mnemosyne.core.orchestrator import orchestrate_recall

    with tempfile.TemporaryDirectory() as tmpdir:
        beam = BeamMemory(session_id="test", db_path=Path(tmpdir) / "mnemosyne.db")
        beam.remember("Orchestrator test memory", importance=0.8)

        results = orchestrate_recall("orchestrator", beam=beam, top_k=3)
        assert results
        assert any("Orchestrator" in r.get("content", "") for r in results)


def test_orchestrate_recall_without_conn_uses_default_wrapper(monkeypatch, tmp_path):
    from mnemosyne.core.orchestrator import orchestrate_recall

    # Smoke test: no conn/beam should not raise even when no results exist.
    monkeypatch.setenv("MNEMOSYNE_DATA_DIR", str(tmp_path))
    results = orchestrate_recall("no matching memory", top_k=3)
    assert isinstance(results, list)


@pytest.mark.parametrize("credit_error", [False, True], ids=["success", "error"])
def test_polyphonic_orchestrator_preserves_transaction_on_plain_connection(
    monkeypatch, tmp_path, credit_error,
):
    from mnemosyne.core.beam import BeamMemory
    from mnemosyne.core.orchestrator import orchestrate_recall

    monkeypatch.setenv("MNEMOSYNE_DATA_DIR", str(tmp_path / "wrapper"))
    monkeypatch.setenv("MNEMOSYNE_POLYPHONIC_RECALL", "1")
    monkeypatch.setenv("MNEMOSYNE_NO_EMBEDDINGS", "1")
    monkeypatch.setenv("MNEMOSYNE_VOICE_TEMPORAL", "1")
    db_path = tmp_path / "source.db"
    memory = BeamMemory(session_id="test", db_path=db_path)
    memory_id = memory.remember("Recent orchestra rehearsal schedule", importance=1.0)
    try:
        with closing(sqlite3.connect(db_path)) as conn:
            conn.execute("CREATE TABLE recall_transaction_fixture (value INTEGER)")
            if credit_error:
                conn.execute(
                    "CREATE TRIGGER reject_test_credit BEFORE UPDATE OF recall_count "
                    "ON working_memory BEGIN SELECT RAISE(ABORT, 'fixture rejects recall credit'); END"
                )
            conn.execute("BEGIN IMMEDIATE")
            conn.execute("INSERT INTO recall_transaction_fixture VALUES (1)")

            results = orchestrate_recall("recent orchestra rehearsal", conn=conn, session_id="test")

            if credit_error:
                assert results == []
            else:
                assert memory_id in {row["id"] for row in results}
            assert conn.in_transaction
            assert conn.execute("SELECT value FROM recall_transaction_fixture").fetchone()[0] == 1
            assert conn.execute(
                "SELECT recall_count FROM working_memory WHERE id = ?", (memory_id,),
            ).fetchone()[0] == int(not credit_error)
            conn.rollback()
            assert conn.execute("SELECT value FROM recall_transaction_fixture").fetchall() == []
            assert conn.execute(
                "SELECT recall_count FROM working_memory WHERE id = ?", (memory_id,),
            ).fetchone()[0] == 0
    finally:
        memory.conn.close()

"""BeamMemory(read_only=True): the SQLite engine refuses every write.

A read-only instance opens the bank with a ``mode=ro`` URI and runs no schema
setup, so a reader cannot change the file it reads, whatever code path it
takes: recall leaves the bytes and the recall counters alone, and any write
attempt fails in SQLite rather than relying on callers to avoid it.
"""
from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path

import pytest

from mnemosyne.core.beam import BeamMemory


def _file_state(db: Path) -> tuple[str, int]:
    """Main-file hash and WAL byte count.

    Opening a WAL bank, even read-only, may create an empty ``-wal`` file;
    it holds no frames, so absent and empty both mean nothing was written.
    Any write would add frames and grow it.
    """
    wal = db.with_name(db.name + "-wal")
    main = hashlib.sha256(db.read_bytes()).hexdigest()
    return main, wal.stat().st_size if wal.exists() else 0


@pytest.fixture
def bank(tmp_path) -> Path:
    db = tmp_path / "mnemosyne.db"
    writer = BeamMemory(session_id="writer", db_path=db)
    writer.remember("The release train leaves on Thursdays.", source="test", scope="global")
    writer.remember("Backups run nightly at two.", source="test", scope="global")
    writer.conn.close()
    return db


def test_read_only_recall_leaves_the_file_unchanged(bank):
    before = _file_state(bank)
    reader = BeamMemory(session_id="writer", db_path=bank, read_only=True)
    results = reader.recall("release train", top_k=5)
    assert any("release train" in r["content"] for r in results)
    reader.conn.close()
    assert _file_state(bank) == before
    with sqlite3.connect(bank) as conn:
        assert conn.execute(
            "SELECT COALESCE(SUM(recall_count), 0) FROM working_memory"
        ).fetchone()[0] == 0


def test_read_only_refuses_writes(bank):
    reader = BeamMemory(session_id="writer", db_path=bank, read_only=True)
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        reader.remember("This must not be stored.", source="test", scope="global")
    reader.conn.close()
    with sqlite3.connect(bank) as conn:
        assert conn.execute(
            "SELECT COUNT(*) FROM working_memory WHERE content LIKE '%must not be stored%'"
        ).fetchone()[0] == 0


def test_read_only_never_creates_a_missing_bank(tmp_path):
    missing = tmp_path / "absent" / "mnemosyne.db"
    with pytest.raises(sqlite3.OperationalError):
        BeamMemory(session_id="reader", db_path=missing, read_only=True)
    assert not missing.exists()


def test_read_only_rejects_a_bank_that_needs_a_schema_upgrade(bank):
    from mnemosyne.core.beam import ReadOnlySchemaError

    with sqlite3.connect(bank) as conn:
        dropped = [r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' "
            "AND (name LIKE 'media%' OR name = 'canonical_facts')"
        )]
        for name in dropped:
            conn.execute(f"DROP TABLE {name}")
    assert dropped
    before = _file_state(bank)
    with pytest.raises(ReadOnlySchemaError, match="read_only=False"):
        BeamMemory(session_id="writer", db_path=bank, read_only=True)
    assert _file_state(bank) == before
    with sqlite3.connect(bank) as conn:
        assert not conn.execute(
            "SELECT name FROM sqlite_master WHERE name IN (%s)" % ",".join("?" * len(dropped)),
            dropped,
        ).fetchall()


@pytest.fixture
def episodic_bank(tmp_path) -> Path:
    """A bank whose only copy of the fact is an episodic summary."""
    db = tmp_path / "episodic.db"
    writer = BeamMemory(session_id="writer", db_path=db)
    for i in range(6):
        writer.remember(f"The release train leaves on Thursdays, note {i}.", source="test", scope="global")
    writer.sleep(force=True)
    for (memory_id,) in writer.conn.execute("SELECT id FROM working_memory").fetchall():
        writer.forget_working(memory_id)
    assert writer.conn.execute("SELECT COUNT(*) FROM episodic_memory").fetchone()[0] >= 1
    writer.conn.close()
    return db


def test_read_only_recalls_episodic_memory(episodic_bank):
    before = _file_state(episodic_bank)
    reader = BeamMemory(session_id="writer", db_path=episodic_bank, read_only=True)
    results = reader.recall("release train", top_k=5)
    reader.conn.close()
    assert any(r.get("tier") == "episodic" and "release train" in r["content"] for r in results)
    assert _file_state(episodic_bank) == before


def _fake_embeddings(monkeypatch):
    """Deterministic bag-of-words vectors, so the vector voice has rows in CI
    (which runs with MNEMOSYNE_NO_EMBEDDINGS=1)."""
    np = pytest.importorskip("numpy")
    import zlib

    import mnemosyne.core.beam as beam_module

    def vector(text):
        v = np.zeros(beam_module.EMBEDDING_DIM, dtype=np.float32)
        for word in text.lower().replace(".", " ").split():
            v[zlib.crc32(word.encode()) % beam_module.EMBEDDING_DIM] += 1.0
        return v / (np.linalg.norm(v) or 1.0)

    monkeypatch.setattr(beam_module._embeddings, "available", lambda: True)
    monkeypatch.setattr(beam_module._embeddings, "embed",
                        lambda contents: np.stack([vector(c) for c in contents]))
    monkeypatch.setattr(beam_module._embeddings, "embed_query", vector)


def test_read_only_polyphonic_recall_matches_a_writable_reader(tmp_path, monkeypatch):
    """Polyphonic recall returns what a writable reader returns, and writes nothing.

    Compared against a writable instance on a byte copy of the bank; read-only
    mode must not change the result set.
    """
    import shutil

    _fake_embeddings(monkeypatch)
    monkeypatch.setenv("MNEMOSYNE_POLYPHONIC_RECALL", "1")
    db = tmp_path / "embedded.db"
    writer = BeamMemory(session_id="writer", db_path=db)
    writer.remember("The release train leaves on Thursdays.", source="test", scope="global")
    writer.remember("Backups run nightly at two.", source="test", scope="global")
    writer.conn.close()
    twin = tmp_path / "twin.db"
    shutil.copyfile(db, twin)
    writable = BeamMemory(session_id="writer", db_path=twin)
    expected = [r["content"] for r in writable.recall("release train", top_k=5)]
    writable.conn.close()
    assert "The release train leaves on Thursdays." in expected

    before = _file_state(db)
    reader = BeamMemory(session_id="writer", db_path=db, read_only=True)
    got = [r["content"] for r in reader.recall("release train", top_k=5)]
    reader.conn.close()
    assert got == expected
    assert _file_state(db) == before


def test_writer_opened_first_keeps_its_connection(bank):
    from mnemosyne.core.beam import _get_connection

    writer = BeamMemory(session_id="writer", db_path=bank)
    reader = BeamMemory(session_id="writer", db_path=bank, read_only=True)
    assert reader.conn is not writer.conn
    assert _get_connection(bank) is writer.conn
    writer.remember("Writers keep their connection after a reader opens.", source="test", scope="global")
    assert any("keep their connection" in r["content"]
               for r in reader.recall("writers keep their connection", top_k=5))
    reader.conn.close()
    writer.conn.close()


def test_read_only_and_writer_on_one_path_do_not_share_a_connection(bank):
    reader = BeamMemory(session_id="writer", db_path=bank, read_only=True)
    writer = BeamMemory(session_id="writer", db_path=bank)
    assert reader.conn is not writer.conn
    writer.remember("Writers still write after a reader opened.", source="test", scope="global")
    assert any("still write" in r["content"]
               for r in reader.recall("writers still write", top_k=5))
    writer.conn.close()
    reader.conn.close()


@pytest.mark.parametrize("tables", [
    ("gists", "facts", "graph_edges"),
    ("consolidated_facts", "conflicts"),
], ids=["episodic_graph", "veracity_consolidator"])
def test_read_only_rejects_a_bank_missing_a_graph_or_veracity_table(bank, tables):
    from mnemosyne.core.beam import ReadOnlySchemaError

    with sqlite3.connect(bank) as conn:
        for name in tables:
            conn.execute(f"DROP TABLE {name}")
    before = _file_state(bank)
    with pytest.raises(ReadOnlySchemaError):
        BeamMemory(session_id="writer", db_path=bank, read_only=True)
    assert _file_state(bank) == before


def test_read_only_get_context_returns_rows_without_recall_credit(bank):
    before = _file_state(bank)
    reader = BeamMemory(session_id="writer", db_path=bank, read_only=True)
    rows = reader.get_context(limit=10)
    reader.conn.close()
    assert {r["content"] for r in rows} == {
        "The release train leaves on Thursdays.", "Backups run nightly at two."}
    assert all("last_recalled" not in r for r in rows)
    assert _file_state(bank) == before
    with sqlite3.connect(bank) as conn:
        assert conn.execute(
            "SELECT COALESCE(SUM(recall_count), 0) FROM working_memory"
        ).fetchone()[0] == 0


def _consolidated(db: Path) -> int:
    with sqlite3.connect(db) as conn:
        return conn.execute(
            "SELECT COUNT(*) FROM working_memory WHERE consolidated_at IS NOT NULL"
        ).fetchone()[0]


def test_read_only_sleep_all_sessions_leaves_other_sessions_alone(tmp_path):
    db = tmp_path / "fleet.db"
    other = BeamMemory(session_id="other", db_path=db)
    for i in range(6):
        other.remember(f"Other session fact {i} about the release train.", source="test", scope="global")
    other.conn.close()
    before = _file_state(db)
    reader = BeamMemory(session_id="reader", db_path=db, read_only=True)
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        reader.sleep_all_sessions(force=True)
    reader.conn.close()
    assert _consolidated(db) == 0
    assert _file_state(db) == before


def test_read_only_conflict_apply_does_not_cache_a_reject(tmp_path, monkeypatch):
    import mnemosyne.core.llm_conflict_detector as lcd

    db = tmp_path / "conflict.db"
    a = BeamMemory(session_id="A", db_path=db)
    b = BeamMemory(session_id="B", db_path=db)
    a1 = a.remember("[USER] favorite color is blue", source="conversation",
                    importance=0.7, scope="global")
    b1 = b.remember("[USER] favorite color is green now", source="conversation",
                    importance=0.7, scope="global")
    a.conn.close()
    monkeypatch.setattr("mnemosyne.core.local_llm.llm_available", lambda: False)
    monkeypatch.setenv("MNEMOSYNE_CROSS_SESSION_CONFLICT_RESOLUTION", "1")
    monkeypatch.setattr(lcd, "LLM_CONFLICT_DETECTION_ENABLED", True)
    monkeypatch.setattr(lcd, "validate_conflict_pair",
                        lambda older, newer, session_id, db_path: (False, 0.2, None, "valid"))
    before = _file_state(db)
    reader = BeamMemory(session_id="A", db_path=db, read_only=True)
    reader._detect_conflicts = lambda items, similarity_threshold=0.88, min_gap_hours=1.0: [(a1, b1)]
    # The reject-cache flush is best-effort and logs its own failure, so the
    # apply completes; SQLite refuses the flush's write to the bank.
    result = reader.resolve_cross_session_conflicts()
    reader.conn.close()
    assert result["llm_validations"] == 1
    assert result["invalidated"] == 0
    assert _file_state(db) == before
    with sqlite3.connect(db) as conn:
        assert not conn.execute(
            "SELECT name FROM sqlite_master WHERE name = 'cross_session_verdict_cache'"
        ).fetchall()


def test_a_refused_write_does_not_pin_the_reader_to_old_data(bank):
    # A failed write must not leave a transaction open: the reader's next
    # read would fix a snapshot, and later commits by others would stay
    # invisible to it until a commit or rollback ran.
    reader = BeamMemory(session_id="writer", db_path=bank, read_only=True)
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        reader.scratchpad_write("This must not be stored.")
    assert not reader.conn.in_transaction
    assert reader.scratchpad_read() == []

    writer = BeamMemory(session_id="writer", db_path=bank)
    writer.scratchpad_write("Written after the reader's failed write.")
    writer.conn.close()

    notes = [n["content"] for n in reader.scratchpad_read()]
    reader.conn.close()
    assert notes == ["Written after the reader's failed write."]

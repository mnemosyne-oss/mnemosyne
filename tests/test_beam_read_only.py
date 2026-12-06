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


def test_read_only_polyphonic_recall_matches_a_writable_reader(bank, tmp_path, monkeypatch):
    """Polyphonic recall returns what a writable reader returns, and writes nothing.

    Compared against a writable instance on a byte copy of the bank, since the
    polyphonic voices (and so the result set) depend on whether embeddings are
    available in the environment; read-only mode must not change them.
    """
    import shutil

    monkeypatch.setenv("MNEMOSYNE_POLYPHONIC_RECALL", "1")
    twin = tmp_path / "twin.db"
    shutil.copyfile(bank, twin)
    writable = BeamMemory(session_id="writer", db_path=twin)
    expected = [r["content"] for r in writable.recall("release train", top_k=5)]
    writable.conn.close()

    before = _file_state(bank)
    reader = BeamMemory(session_id="writer", db_path=bank, read_only=True)
    got = [r["content"] for r in reader.recall("release train", top_k=5)]
    reader.conn.close()
    assert got == expected
    assert _file_state(bank) == before


def test_writer_opened_first_keeps_its_connection(bank):
    from mnemosyne.core.beam import _get_connection

    writer = BeamMemory(session_id="writer", db_path=bank)
    reader = BeamMemory(session_id="writer", db_path=bank, read_only=True)
    assert reader.conn is not writer.conn
    assert _get_connection(bank) is writer.conn
    writer.remember("Writers keep their connection after a reader opens.", source="test", scope="global")
    assert any("release train" in r["content"] for r in reader.recall("release train", top_k=5))
    reader.conn.close()
    writer.conn.close()


def test_read_only_and_writer_on_one_path_do_not_share_a_connection(bank):
    reader = BeamMemory(session_id="writer", db_path=bank, read_only=True)
    writer = BeamMemory(session_id="writer", db_path=bank)
    assert reader.conn is not writer.conn
    writer.remember("Writers still write after a reader opened.", source="test", scope="global")
    assert reader.recall("release train", top_k=5)
    writer.conn.close()
    reader.conn.close()

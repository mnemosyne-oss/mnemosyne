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


def test_read_only_and_writer_on_one_path_do_not_share_a_connection(bank):
    reader = BeamMemory(session_id="writer", db_path=bank, read_only=True)
    writer = BeamMemory(session_id="writer", db_path=bank)
    assert reader.conn is not writer.conn
    writer.remember("Writers still write after a reader opened.", source="test", scope="global")
    assert reader.recall("release train", top_k=5)
    writer.conn.close()
    reader.conn.close()

"""Regression tests for purging forgotten text from SQLite pages and WAL (#1413)."""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

import pytest

from mnemosyne.core.beam import BeamMemory, _deferred_commits, close_thread_connection
from mnemosyne.core.memory import Mnemosyne
from mnemosyne.core.query_cache import QueryCache


MARKER = b"forget-probe-7f3a9c"
TOKEN = b"7f3a9c"
ENTITY = b"SecretCorp7f3a9c"
OVERFLOW_TOKEN = b"overflow998877"


def _raw_db_artifacts(db_path: Path) -> dict[str, bytes]:
    out: dict[str, bytes] = {}
    for suffix in ("", "-wal", "-shm"):
        candidate = Path(str(db_path) + suffix)
        if candidate.exists():
            out[candidate.name] = candidate.read_bytes()
    return out


def _assert_absent_on_disk(db_path: Path, *needles: bytes) -> None:
    artifacts = _raw_db_artifacts(db_path)
    assert db_path.name in artifacts
    for filename, payload in artifacts.items():
        for needle in needles:
            assert needle not in payload, (
                f"found {needle!r} in {filename} ({payload.count(needle)} occurrences)"
            )


def _close_bank(db_path: Path) -> None:
    close_thread_connection(db_path, allow_main_thread=True)


@pytest.fixture(autouse=True)
def _disable_embeddings(monkeypatch):
    monkeypatch.setenv("MNEMOSYNE_NO_EMBEDDINGS", "1")


def test_mnemosyne_forget_purges_wal_and_checkpointed_pages(tmp_path: Path):
    """Forgotten working memory text is absent from .db, -wal, and -shm files."""
    db_path = tmp_path / "bank.db"
    try:
        mem = Mnemosyne(session_id="s1", db_path=db_path)
        mem.remember("Keeper memory alpha beta gamma 101")

        # Case 1: Forget right after remember while frames still live in -wal.
        wal_id = mem.remember(
            "Alice works at SecretCorp7f3a9c. forget-probe-7f3a9c value is 42."
        )
        assert any(
            MARKER in payload for payload in _raw_db_artifacts(db_path).values()
        )
        assert mem.forget(wal_id) is True
        _assert_absent_on_disk(db_path, MARKER, TOKEN, ENTITY)

        # Case 2: Pre-checkpoint a multi-page overflow secret into main .db,
        # surround it with another keeper row, optimize FTS into one segment,
        # then forget and verify all inline, overflow, and FTS bytes are wiped.
        overflow_text = (
            "Alice works at SecretCorp7f3a9c. forget-probe-7f3a9c "
            + ("overflow998877 " * 450)
        ).strip()
        disk_id = mem.remember(overflow_text)
        mem.remember("Keeper memory delta epsilon zeta 202")
        mem.conn.execute("INSERT INTO fts_working(fts_working) VALUES('optimize')")
        mem.conn.commit()
        mem.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
        assert OVERFLOW_TOKEN in db_path.read_bytes()

        assert mem.forget(disk_id) is True
        _assert_absent_on_disk(db_path, MARKER, TOKEN, ENTITY, OVERFLOW_TOKEN)

        recalled = mem.recall("Keeper memory alpha")
        assert any("alpha beta gamma" in r["content"] for r in recalled)
    finally:
        _close_bank(db_path)


def test_forget_episodic_purges_fts_and_db_pages(tmp_path: Path):
    """Episodic forget wipes episodic_memory, fts_episodes, gists, and WAL bytes."""
    db_path = tmp_path / "episodic_bank.db"
    try:
        mem = Mnemosyne(session_id="s-ep", db_path=db_path)
        keep_id = mem.beam.consolidate_to_episodic(
            "Retained episodic summary with distinct keyword xylophone",
            source_wm_ids=[],
            importance=0.7,
        )
        secret_id = mem.beam.consolidate_to_episodic(
            "Consolidated SecretCorp7f3a9c summary forget-probe-7f3a9c details",
            source_wm_ids=[],
            importance=0.8,
        )
        mem.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
        assert TOKEN in db_path.read_bytes()

        assert mem.forget(secret_id) is True
        _assert_absent_on_disk(db_path, MARKER, TOKEN, ENTITY)

        assert mem.get(keep_id) is not None
        recalled = mem.recall("xylophone")
        assert any(r["id"] == keep_id for r in recalled)
    finally:
        _close_bank(db_path)


def test_forget_purges_sibling_query_cache_database(tmp_path: Path):
    """Persisted query_cache.db and its WAL do not retain forgotten results."""
    db_path = tmp_path / "bank.db"
    cache_path = tmp_path / "query_cache.db"
    cache = QueryCache(db_path=cache_path)
    try:
        beam = BeamMemory(session_id="s-cache", db_path=db_path)
        mid = beam.remember("Cached secret forget-probe-7f3a9c payload")
        cache.put(
            "secret payload",
            [{"id": mid, "content": "Cached secret forget-probe-7f3a9c payload"}],
        )
        cache.close()
        assert any(
            MARKER in payload for payload in _raw_db_artifacts(cache_path).values()
        )

        assert beam.forget_working(mid) is True
        _assert_absent_on_disk(db_path, MARKER, TOKEN)
        _assert_absent_on_disk(cache_path, MARKER, TOKEN)
    finally:
        cache.close()
        _close_bank(db_path)


def test_deferred_transaction_rollback_preserves_and_commit_purges(tmp_path: Path):
    """Caller-owned rollback keeps the row; outer commit purges disk bytes once."""
    db_path = tmp_path / "tx_bank.db"
    try:
        beam = BeamMemory(session_id="s-tx", db_path=db_path)
        mid = beam.remember("Transactional secret forget-probe-7f3a9c entry")
        beam.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()

        with pytest.raises(RuntimeError, match="abort forget"):
            with _deferred_commits(beam.conn, immediate=True):
                assert beam.forget_working(mid) is True
                raise RuntimeError("abort forget")

        assert beam.get(mid) is not None
        assert any(r["id"] == mid for r in beam.recall("7f3a9c"))

        with _deferred_commits(beam.conn, immediate=True):
            assert beam.forget_working(mid) is True

        assert beam.get(mid) is None
        _assert_absent_on_disk(db_path, MARKER, TOKEN)
    finally:
        _close_bank(db_path)


def test_concurrent_reader_does_not_stall_forget_on_busy_timeout(tmp_path: Path):
    """An active reader snapshot does not block forget() for full busy_timeout."""
    db_path = tmp_path / "reader_bank.db"
    reader = None
    try:
        beam = BeamMemory(session_id="s-reader", db_path=db_path)
        beam.conn.execute("PRAGMA busy_timeout=4000")
        mid = beam.remember("Concurrent reader secret forget-probe-7f3a9c text")

        reader = sqlite3.connect(str(db_path))
        reader.execute("PRAGMA journal_mode=WAL")
        reader.execute("BEGIN")
        reader.execute("SELECT COUNT(*) FROM working_memory").fetchall()

        started = time.perf_counter()
        assert beam.forget_working(mid) is True
        elapsed = time.perf_counter() - started

        assert elapsed < 1.5
        restored_timeout = int(
            beam.conn.execute("PRAGMA busy_timeout").fetchone()[0]
        )
        assert restored_timeout == 4000

        reader.rollback()
        reader.close()
        reader = None

        beam.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
        _assert_absent_on_disk(db_path, MARKER, TOKEN)
    finally:
        if reader is not None:
            reader.close()
        _close_bank(db_path)


def test_hermes_provider_forget_purges_bytes_and_keeps_id_only_audit(
    tmp_path: Path, monkeypatch
):
    """Hermes mnemosyne_forget wipes memory text while keeping ID-only audit rows."""
    hermes_src = Path(__file__).resolve().parents[1] / "integrations" / "hermes" / "src"
    if hermes_src.is_dir():
        monkeypatch.syspath_prepend(str(hermes_src))
        from mnemosyne_hermes import MnemosyneMemoryProvider

        audit_table = "memory_audit_events"
    else:
        from hermes_memory_provider import MnemosyneMemoryProvider

        audit_table = "audit_log"

    provider = MnemosyneMemoryProvider()
    db_path: Path | None = None
    try:
        provider.initialize(session_id="hermes-s1", hermes_home=str(tmp_path))
        db_path = Path(provider._beam.db_path)

        rem = json.loads(
            provider.handle_tool_call(
                "mnemosyne_remember",
                {"content": "Hermes secret forget-probe-7f3a9c value is 42"},
            )
        )
        memory_id = rem["memory_id"]
        provider._beam.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
        assert MARKER in db_path.read_bytes()

        fgt = json.loads(
            provider.handle_tool_call("mnemosyne_forget", {"memory_id": memory_id})
        )
        assert fgt["status"] == "deleted"

        _assert_absent_on_disk(db_path, MARKER, TOKEN)

        audit_rows = provider._beam.conn.execute(
            f"SELECT action, memory_id, metadata_json FROM {audit_table} "
            "WHERE memory_id = ? ORDER BY event_id",
            (memory_id,),
        ).fetchall()
        assert [row["action"] for row in audit_rows] == ["remember", "forget"]
    finally:
        if getattr(provider, "_audit", None) is not None:
            audit_conn = getattr(provider._audit, "_conn", None)
            if audit_conn is not None:
                audit_conn.close()
                provider._audit._conn = None
        if db_path is not None:
            _close_bank(db_path)

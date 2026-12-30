"""Regression tests for purging forgotten text from SQLite pages and WAL (#1413)."""

from __future__ import annotations

import importlib
import json
import sqlite3
import time
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from mnemosyne.core.beam import (
    WORKING_MEMORY_TTL_HOURS,
    BeamMemory,
    _deferred_commits,
    close_thread_connection,
)
from mnemosyne.core.memory import Mnemosyne
from mnemosyne.core.query_cache import QueryCache


MARKER = b"forget-probe-7f3a9c"
TOKEN = b"7f3a9c"
ENTITY = b"SecretCorp7f3a9c"
OVERFLOW_TOKEN = b"overflow998877"


@pytest.fixture(autouse=True)
def _age_expiry_opted_in(monkeypatch):
    """These tests exercise the TTL trim, which is opt-in (#1406)."""
    monkeypatch.setenv("MNEMOSYNE_WM_HARD_EXPIRY", "1")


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


def _assert_fts5_legacy_format(conn: sqlite3.Connection, table: str) -> None:
    # SQLite 3.41.2 supports format 4. Enabling FTS5 secure-delete can upgrade it to 5.
    config = dict(
        conn.execute(
            f"SELECT k, v FROM {table}_config WHERE k IN ('version', 'secure-delete')"
        )
    )
    assert config["version"] == 4, f"{table} changed FTS5 format"
    assert config.get("secure-delete", 0) in (0, "0"), f"{table} enabled FTS5 secure-delete"


def _close_bank(db_path: Path, *beams: BeamMemory) -> None:
    for beam in beams:
        cache = getattr(beam, "_query_cache", None)
        if cache is not None:
            cache.close()
            beam._query_cache = None
    close_thread_connection(db_path, allow_main_thread=True)


@pytest.fixture(autouse=True)
def _disable_embeddings(monkeypatch):
    monkeypatch.setenv("MNEMOSYNE_NO_EMBEDDINGS", "1")


def test_mnemosyne_forget_purges_wal_and_checkpointed_pages(tmp_path: Path):
    """Forgotten working memory text is absent from .db, -wal, and -shm files."""
    db_path = tmp_path / "bank.db"
    mem = None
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
        _close_bank(db_path, *([mem.beam] if mem is not None else []))


def test_forget_episodic_purges_fts_and_db_pages(tmp_path: Path):
    """Episodic forget wipes episodic_memory, fts_episodes, gists, and WAL bytes."""
    db_path = tmp_path / "episodic_bank.db"
    mem = None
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
        _close_bank(db_path, *([mem.beam] if mem is not None else []))


@pytest.mark.parametrize("source_count", [1, 2])
def test_forget_can_delete_a_summary_by_its_own_id(tmp_path: Path, source_count: int):
    db_path = tmp_path / "summary_bank.db"
    mem = Mnemosyne(session_id="s-summary", db_path=db_path)
    try:
        source_id = mem.beam.remember("Library winter opening hours")
        other_id = mem.beam.remember("A separate notice about the cafe")
        sources = [source_id, other_id][:source_count]
        summary_id = mem.beam.consolidate_to_episodic(
            "The next staff meeting is on Tuesday", source_wm_ids=sources,
        )
        assert summary_id is not None

        assert mem.forget(source_id) is True
        assert mem.get(source_id) is None
        assert mem.get(summary_id) is not None
        assert mem.forget(summary_id) is True
        assert mem.get(summary_id) is None
        assert mem.get(other_id) is not None
    finally:
        _close_bank(db_path, mem.beam)


def test_forget_purges_sibling_query_cache_database(tmp_path: Path):
    """Persisted query_cache.db and its WAL do not retain forgotten results."""
    db_path = tmp_path / "bank.db"
    cache_path = tmp_path / "query_cache.db"
    cache = QueryCache(db_path=cache_path)
    beam = None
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
        _close_bank(db_path, *([beam] if beam is not None else []))


@pytest.mark.parametrize("forget_via_separate_instance", [False, True])
def test_stale_recall_enhanced_does_not_repopulate_cache_after_forget(
    tmp_path: Path, monkeypatch, forget_via_separate_instance: bool
):
    """A recall_enhanced() pre-empted by forget after base recall skips cache write."""
    monkeypatch.setenv("MNEMOSYNE_ENHANCED_RECALL", "1")
    db_path = tmp_path / "race_bank.db"
    cache_path = tmp_path / "query_cache.db"
    reader_beam = None
    writer_beam = None
    try:
        reader_beam = BeamMemory(session_id="s-race", db_path=db_path)
        mid = reader_beam.remember("Race window secret forget-probe-7f3a9c payload")

        real_recall = reader_beam.recall

        def recall_then_concurrent_forget(*args, **kwargs):
            rows = real_recall(*args, **kwargs)
            assert any(r["id"] == mid for r in rows)
            if forget_via_separate_instance:
                nonlocal writer_beam
                writer_beam = BeamMemory(session_id="s-race", db_path=db_path)
                assert writer_beam.forget_working(mid) is True
            else:
                assert reader_beam.forget_working(mid) is True
            return rows

        monkeypatch.setattr(reader_beam, "recall", recall_then_concurrent_forget)
        stale_return = reader_beam.recall_enhanced("7f3a9c", top_k=5)
        assert any(r["id"] == mid for r in stale_return)

        # Inspect the cache before a second recall could overwrite the entry.
        assert reader_beam._query_cache.stats()["size"] == 0
        _assert_absent_on_disk(cache_path, MARKER, TOKEN)

        monkeypatch.setattr(reader_beam, "recall", real_recall)
        assert reader_beam.recall_enhanced("7f3a9c", top_k=5) == []

        if reader_beam._query_cache is not None:
            reader_beam._query_cache.close()
            reader_beam._query_cache = None

        _assert_absent_on_disk(db_path, MARKER, TOKEN)
        _assert_absent_on_disk(cache_path, MARKER, TOKEN)
    finally:
        beams = [b for b in (reader_beam, writer_beam) if b is not None]
        _close_bank(db_path, *beams)


def test_working_memory_trim_with_facts_row_succeeds_and_purges(tmp_path: Path):
    """Trimming via _BeamConnection deletes facts and optimizes fts_facts cleanly."""
    db_path = tmp_path / "trim_bank.db"
    fact_marker = b"fact-only-secret-884422"
    fact_token = b"884422"
    beam = None
    try:
        beam = BeamMemory(session_id="s-trim", db_path=db_path)
        old_id = beam.remember("Expired routine working row for trim")
        beam.conn.execute(
            "INSERT INTO facts "
            "(fact_id, session_id, subject, predicate, object, source_msg_id) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            ("fact-1", "s-trim", "Alice", "knows_secret", fact_marker.decode(), old_id),
        )
        expired_ts = (
            datetime.now(timezone.utc)
            - timedelta(hours=WORKING_MEMORY_TTL_HOURS + 2)
        ).isoformat()
        beam.conn.execute(
            "UPDATE working_memory SET timestamp = ? WHERE id = ?",
            (expired_ts, old_id),
        )
        beam.conn.commit()
        beam.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
        assert fact_marker in db_path.read_bytes()

        # remember() triggers _trim_working_memory() passing self.conn directly.
        keeper_id = beam.remember("Fresh keeper memory after trim")
        assert beam.get(old_id) is None
        assert beam.get(keeper_id) is not None
        assert (
            beam.conn.execute(
                "SELECT COUNT(*) FROM facts WHERE source_msg_id = ?", (old_id,)
            ).fetchone()[0]
            == 0
        )

        beam.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
        _assert_absent_on_disk(db_path, fact_marker, fact_token)
    finally:
        _close_bank(db_path, *([beam] if beam is not None else []))


def test_caller_owned_transaction_rollback_preserves_and_commit_purges(
    tmp_path: Path,
):
    """Outer caller-owned BEGIN IMMEDIATE controls rollback and post-commit purge."""
    db_path = tmp_path / "tx_bank.db"
    beam = None
    try:
        beam = BeamMemory(session_id="s-tx", db_path=db_path)
        mid = beam.remember("Transactional secret forget-probe-7f3a9c entry")
        beam.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()

        # 1. Explicit caller-owned outer transaction + inner _deferred_commits
        #    release, followed by outer rollback: row and FTS entry survive.
        beam.conn.execute("BEGIN IMMEDIATE")
        with _deferred_commits(beam.conn, immediate=True):
            assert beam.forget_working(mid) is True
        assert beam.conn.in_transaction
        beam.conn.rollback()

        assert beam.get(mid) is not None
        assert any(r["id"] == mid for r in beam.recall("7f3a9c"))

        # 2. Explicit caller-owned outer transaction + inner _deferred_commits
        #    release, followed by outer commit: after-commit hook purges disk.
        beam.conn.execute("BEGIN IMMEDIATE")
        with _deferred_commits(beam.conn, immediate=True):
            assert beam.forget_working(mid) is True
        assert beam.conn.in_transaction
        beam.conn.commit()

        assert beam.get(mid) is None
        _assert_absent_on_disk(db_path, MARKER, TOKEN)
    finally:
        _close_bank(db_path, *([beam] if beam is not None else []))


def test_concurrent_reader_does_not_stall_forget_on_busy_timeout(tmp_path: Path):
    """An active reader snapshot does not block forget() for full busy_timeout."""
    db_path = tmp_path / "reader_bank.db"
    reader = None
    beam = None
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
        _close_bank(db_path, *([beam] if beam is not None else []))


@pytest.mark.parametrize(
    ("provider_pkg", "audit_table"),
    [
        ("mnemosyne_hermes", "memory_audit_events"),
        ("hermes_memory_provider", "audit_log"),
    ],
)
def test_hermes_provider_forget_purges_bytes_and_keeps_id_only_audit(
    tmp_path: Path, monkeypatch, provider_pkg: str, audit_table: str
):
    """Both Hermes providers wipe memory text while keeping ID-only audit rows."""
    if provider_pkg == "mnemosyne_hermes":
        hermes_src = (
            Path(__file__).resolve().parents[1] / "integrations" / "hermes" / "src"
        )
        if hermes_src.is_dir():
            monkeypatch.syspath_prepend(str(hermes_src))

    module = importlib.import_module(provider_pkg)
    provider = module.MnemosyneMemoryProvider()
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
        for row in audit_rows:
            assert MARKER not in (row["metadata_json"] or "").encode()
    finally:
        shutdown = getattr(provider, "shutdown", None)
        if callable(shutdown):
            try:
                shutdown()
            except Exception:
                pass
        if getattr(provider, "_audit", None) is not None:
            audit_conn = getattr(provider._audit, "_conn", None)
            if audit_conn is not None:
                audit_conn.close()
                provider._audit._conn = None
        if db_path is not None:
            beams = (
                [provider._beam]
                if getattr(provider, "_beam", None) is not None
                else []
            )
            _close_bank(db_path, *beams)


def test_batch_forget_optimizes_each_fts_table_once_and_purges_disk(
    tmp_path: Path, monkeypatch
):
    """#1461: Batch forget merges FTS optimize to once per affected table and preserves erasure."""
    from mnemosyne.batch_tool import apply_beam_batch

    db_path = tmp_path / "batch_forget_bank.db"
    beam = None
    try:
        beam = BeamMemory(session_id="s-batch", db_path=db_path)
        keeper_id = beam.remember("Keeper batch memory orchid lantern 909")
        wm_ids = [
            beam.remember(f"Batch secret working-{i} forget-probe-7f3a9c SecretCorp7f3a9c")
            for i in range(3)
        ]
        ep_ids = [
            beam.consolidate_to_episodic(
                f"Batch secret episode-{i} forget-probe-7f3a9c SecretCorp7f3a9c",
                source_wm_ids=[],
                importance=0.7,
            )
            for i in range(2)
        ]
        beam.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
        assert MARKER in db_path.read_bytes()

        optimize_calls: list[str] = []
        real_run_optimize = BeamMemory._run_fts_optimize

        def _spy_run_optimize(cursor, table_name: str) -> None:
            optimize_calls.append(table_name)
            real_run_optimize(cursor, table_name)

        monkeypatch.setattr(BeamMemory, "_run_fts_optimize", staticmethod(_spy_run_optimize))

        ops = [
            {"index": i, "action": "forget", "payload": {"memory_id": mid}}
            for i, mid in enumerate([*wm_ids, *ep_ids])
        ]
        result = apply_beam_batch(beam, ops)
        assert result["status"] == "ok"
        assert result["operations_count"] == 5

        # 3 working + 2 episodic deletes -> 1 optimize per affected FTS index.
        assert optimize_calls == ["fts_working", "fts_episodes"]
        assert beam.conn._pending_fts_optimize == {}

        # Erasure contract preserved on disk and WAL.
        _assert_absent_on_disk(db_path, MARKER, TOKEN, ENTITY)

        _assert_fts5_legacy_format(beam.conn, "fts_working")
        _assert_fts5_legacy_format(beam.conn, "fts_episodes")

        assert beam.get(keeper_id) is not None
        assert any(r["id"] == keeper_id for r in beam.recall("orchid lantern"))
    finally:
        _close_bank(db_path, *([beam] if beam is not None else []))


def test_failed_batch_forget_discards_pending_fts_optimize(
    tmp_path: Path, monkeypatch
):
    """#1461: Rolling back a batch forget clears queued FTS optimizes without running them."""
    from mnemosyne.batch_tool import apply_beam_batch

    db_path = tmp_path / "batch_rollback_bank.db"
    beam = None
    try:
        beam = BeamMemory(session_id="s-batch-rb", db_path=db_path)
        mid = beam.remember("Surviving memory forget-probe-7f3a9c")

        optimize_calls: list[str] = []
        real_run_optimize = BeamMemory._run_fts_optimize

        def _spy_run_optimize(cursor, table_name: str) -> None:
            optimize_calls.append(table_name)
            real_run_optimize(cursor, table_name)

        monkeypatch.setattr(BeamMemory, "_run_fts_optimize", staticmethod(_spy_run_optimize))

        ops = [
            {"index": 0, "action": "forget", "payload": {"memory_id": mid}},
            {"index": 1, "action": "forget", "payload": {"memory_id": "nonexistent-id"}},
        ]
        result = apply_beam_batch(beam, ops)
        assert result["status"] == "error"
        assert optimize_calls == []
        assert beam.conn._pending_fts_optimize == {}
        assert beam.get(mid) is not None
    finally:
        _close_bank(db_path, *([beam] if beam is not None else []))


@pytest.mark.parametrize("caller_owned", [False, True])
def test_interrupt_during_batch_optimize_rolls_back_deletes(
    tmp_path, monkeypatch, caller_owned
):
    from mnemosyne.batch_tool import apply_beam_batch

    db_path = tmp_path / "interrupted_batch.db"
    beam = BeamMemory(session_id="s-interrupt", db_path=db_path)
    try:
        memory_id = beam.remember("Trip ledger north route")
        beam.conn.execute("CREATE TABLE caller_changes (note TEXT)")
        beam.conn.commit()
        if caller_owned:
            beam.conn.execute("BEGIN IMMEDIATE")
            beam.conn.execute("INSERT INTO caller_changes VALUES ('caller edit')")

        flushed = []

        def interrupt_optimize(conn, table_name):
            flushed.append(table_name)
            assert beam.get(memory_id) is None
            raise KeyboardInterrupt

        with monkeypatch.context() as scoped:
            scoped.setattr(
                BeamMemory, "_run_fts_optimize", staticmethod(interrupt_optimize)
            )
            with pytest.raises(KeyboardInterrupt):
                apply_beam_batch(
                    beam,
                    [
                        {
                            "index": 0,
                            "action": "forget",
                            "payload": {"memory_id": memory_id},
                        },
                    ],
                )

        assert flushed == ["fts_working"]
        assert beam.conn.in_transaction is caller_owned
        assert beam.conn._pending_fts_optimize == {}
        assert beam.get(memory_id) is not None
        beam.conn.execute("INSERT INTO caller_changes VALUES ('later edit')")
        beam.conn.commit()

        with closing(sqlite3.connect(db_path)) as reader:
            expected = (
                [("caller edit",), ("later edit",)]
                if caller_owned
                else [("later edit",)]
            )
            assert (
                reader.execute(
                    "SELECT note FROM caller_changes ORDER BY rowid"
                ).fetchall()
                == expected
            )
            saved_row = reader.execute(
                "SELECT id FROM working_memory WHERE id = ?", (memory_id,)
            ).fetchone()
            assert saved_row == (memory_id,)
    finally:
        _close_bank(db_path, beam)


@pytest.mark.parametrize(
    ("failure_point", "caller_owned"),
    [
        pytest.param("second_optimize", False, id="second-optimize-owned"),
        pytest.param("second_optimize", True, id="second-optimize-caller"),
        pytest.param("commit", False, id="commit-after-optimizes"),
    ],
)
def test_batch_forget_rolls_back_after_an_optimize_succeeds(
    tmp_path, monkeypatch, failure_point, caller_owned
):
    from mnemosyne.batch_tool import apply_beam_batch

    db_path = tmp_path / "batch_finalization_failure.db"
    beam = BeamMemory(session_id="s-finalization", db_path=db_path)
    conn = beam.conn
    try:
        working_id = beam.remember("Trip ledger north route")
        episode_id = beam.consolidate_to_episodic(
            "Compass check west route", source_wm_ids=[], importance=0.7
        )
        conn.execute("CREATE TABLE caller_changes (note TEXT)")
        conn.commit()
        if caller_owned:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute("INSERT INTO caller_changes VALUES ('caller edit')")

        tables = ["fts_working", "fts_episodes"]
        attempted = []
        optimized = []
        commit_attempts = []
        real_optimize = BeamMemory._run_fts_optimize

        def run_optimize(cursor, table_name):
            attempted.append(table_name)
            if failure_point == "second_optimize" and table_name == "fts_episodes":
                raise KeyboardInterrupt
            real_optimize(cursor, table_name)
            optimized.append(table_name)

        def deny_commit(action, operation, *_):
            if action == sqlite3.SQLITE_TRANSACTION and operation == "COMMIT":
                commit_attempts.append(tuple(optimized))
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        operations = [
            {"index": i, "action": "forget", "payload": {"memory_id": memory_id}}
            for i, memory_id in enumerate((working_id, episode_id))
        ]
        with monkeypatch.context() as scoped:
            scoped.setattr(BeamMemory, "_run_fts_optimize", staticmethod(run_optimize))
            if failure_point == "commit":
                conn.set_authorizer(deny_commit)
                try:
                    assert apply_beam_batch(beam, operations)["error"] == "batch_failed"
                finally:
                    # A callable also clears the denial behavior on Python 3.10.
                    conn.set_authorizer(lambda *_: sqlite3.SQLITE_OK)
                assert commit_attempts == [tuple(tables)]
                assert optimized == tables
            else:
                with pytest.raises(KeyboardInterrupt):
                    apply_beam_batch(beam, operations)
                assert optimized == ["fts_working"]

        assert attempted == tables
        assert conn.in_transaction is caller_owned
        assert conn._pending_fts_optimize == {}
        assert not conn._defer_commit
        caller_edits = ["caller edit"] if caller_owned else []
        assert [row[0] for row in conn.execute("SELECT note FROM caller_changes")] == caller_edits
        with closing(sqlite3.connect(db_path)) as reader:
            assert reader.execute("SELECT note FROM caller_changes").fetchall() == []
            conn.execute("INSERT INTO caller_changes VALUES ('later edit')")
            conn.commit()
            assert not conn.in_transaction
            assert reader.execute(
                "SELECT note FROM caller_changes ORDER BY rowid"
            ).fetchall() == [(edit,) for edit in (*caller_edits, "later edit")]
            assert reader.execute(
                "SELECT id FROM working_memory WHERE id = ?", (working_id,)
            ).fetchone() == (working_id,)
            assert reader.execute(
                "SELECT id FROM episodic_memory WHERE id = ?", (episode_id,)
            ).fetchone() == (episode_id,)
            assert reader.execute(
                "SELECT count(*) FROM fts_working WHERE fts_working MATCH 'ledger'"
            ).fetchone() == (1,)
            assert reader.execute(
                "SELECT count(*) FROM fts_episodes WHERE fts_episodes MATCH 'compass'"
            ).fetchone() == (1,)
    finally:
        _close_bank(db_path, beam)


def test_batch_forget_optimizes_facts_once(tmp_path, monkeypatch):
    from mnemosyne.batch_tool import apply_beam_batch

    monkeypatch.setenv("MNEMOSYNE_JOURNAL_MODE", "wal")
    db_path = tmp_path / "batch_facts.db"
    session = "s-batch-facts"
    beam = BeamMemory(session_id=session, db_path=db_path)
    try:
        memory_ids = [
            beam.remember("Trip ledger north route"),
            beam.remember("Compass check west route"),
        ]
        for index, memory_id in enumerate(memory_ids):
            beam.conn.execute(
                "INSERT INTO facts "
                "(fact_id, session_id, subject, predicate, object, source_msg_id) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (f"fact-{index}", session, "trip", "notes", "orchidvenue", memory_id),
            )
        beam.conn.commit()
        assert b"orchidvenue" in Path(f"{db_path}-wal").read_bytes()
        assert beam.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0] == 0
        assert b"orchidvenue" in db_path.read_bytes()
        match_facts = (
            "SELECT COUNT(*) FROM fts_facts WHERE fts_facts MATCH 'orchidvenue'"
        )
        assert beam.conn.execute(match_facts).fetchone()[0] == 2

        statements = []
        beam.conn.set_trace_callback(statements.append)
        try:
            result = apply_beam_batch(
                beam,
                [
                    {
                        "index": index,
                        "action": "forget",
                        "payload": {"memory_id": memory_id},
                    }
                    for index, memory_id in enumerate(memory_ids)
                ],
            )
        finally:
            beam.conn.set_trace_callback(None)

        assert result["status"] == "ok"
        assert (
            statements.count("INSERT INTO fts_facts(fts_facts) VALUES('optimize')") == 1
        )
        assert beam.conn.execute(match_facts).fetchone()[0] == 0
        assert not beam.conn.in_transaction
        _assert_absent_on_disk(db_path, b"orchidvenue")
        _assert_fts5_legacy_format(beam.conn, "fts_facts")
    finally:
        _close_bank(db_path, beam)


def test_nested_rollback_preserves_outer_fts_optimize(tmp_path):
    db_path = tmp_path / "nested_forget.db"
    beam = BeamMemory(session_id="s-nested-forget", db_path=db_path)
    try:
        outer_id = beam.remember("Trip ledger north route")
        inner_id = beam.consolidate_to_episodic(
            "Compass check west route",
            source_wm_ids=[],
            importance=0.7,
        )
        statements = []
        beam.conn.set_trace_callback(statements.append)
        try:
            with _deferred_commits(beam.conn, immediate=True):
                assert beam.forget_working(outer_id)
                with pytest.raises(RuntimeError, match="undo inner scope"):
                    with _deferred_commits(beam.conn):
                        assert beam.forget_episodic(inner_id)
                        raise RuntimeError("undo inner scope")
        finally:
            beam.conn.set_trace_callback(None)

        optimizes = [
            sql
            for sql in statements
            if sql.startswith("INSERT INTO fts_") and "VALUES('optimize')" in sql
        ]
        assert optimizes == [
            "INSERT INTO fts_working(fts_working) VALUES('optimize')"
        ]
        assert beam.get(outer_id) is None
        surviving_episode = beam.conn.execute(
            "SELECT id FROM episodic_memory WHERE id = ?", (inner_id,)
        ).fetchone()
        assert surviving_episode is not None
        assert (
            beam.conn.execute(
                "SELECT COUNT(*) FROM fts_episodes WHERE fts_episodes MATCH 'compass'"
            ).fetchone()[0]
            == 1
        )
        assert beam.conn._pending_fts_optimize == {}
        assert not beam.conn.in_transaction
    finally:
        _close_bank(db_path, beam)

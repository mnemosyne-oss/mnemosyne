"""Regression tests for VeracityConsolidator construction in BeamMemory.

Pre-fix (issue #229 / PR #230): both construction sites built the
consolidator positionally -- ``VeracityConsolidator(self.conn)``. Because
the signature is ``__init__(self, db_path=None, conn=None)``, the live
sqlite3 Connection was bound to ``db_path``, the ``conn is None`` branch
ran, and ``sqlite3.connect(str(self.db_path))`` stringified the Connection
into a phantom file (e.g. ``<sqlite3.Connection object at 0x...>``). The
consolidator then operated on an empty throwaway DB, so the
consolidated_facts recall path silently returned nothing -- a nasty silent
bug with no error.

Post-fix: both sites pass ``conn=self.conn, db_path=self.db_path`` by
keyword, sharing BeamMemory's connection.

These tests pin both sites the maintainer called out:
  - site A, beam.py __init__  -> the cached ``beam.veracity_consolidator``
  - site B, beam.py fact_recall -> the per-call local consolidator
"""
from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from mnemosyne.core.beam import BeamMemory


@pytest.fixture
def temp_db(tmp_path: Path) -> Path:
    return tmp_path / "mnemosyne_vc.db"


# --- Site A: BeamMemory.__init__ (cached consolidator) ---------------------

def test_init_consolidator_shares_beam_connection(temp_db):
    """The consolidator built in __init__ must reuse BeamMemory's own
    connection, not open its own DB. The positional regression flips every
    one of these invariants."""
    beam = BeamMemory(session_id="vc-init", db_path=temp_db)
    vc = beam.veracity_consolidator
    assert vc is not None, "veracity_consolidator was not constructed"

    # Shares the live connection -> reads/writes hit the same DB.
    assert vc.conn is beam.conn
    # Did not open (and does not own) a private connection.
    assert vc._owns_connection is False
    # db_path is a real path, not a stringified Connection.
    assert not isinstance(vc.db_path, sqlite3.Connection)
    assert Path(vc.db_path) == Path(temp_db)


def test_init_does_not_create_phantom_connection_file(temp_db, tmp_path, monkeypatch):
    """The positional bug ran ``sqlite3.connect(str(connection))``, creating
    a stray file named after the Connection repr *in the cwd*. chdir into an
    isolated dir so that file (if any) lands here and is detectable."""
    monkeypatch.chdir(tmp_path)
    before = set(p.name for p in tmp_path.iterdir())
    BeamMemory(session_id="vc-phantom", db_path=temp_db)
    after = set(p.name for p in tmp_path.iterdir())
    stray = [n for n in (after - before) if "object at" in n]
    assert not stray, f"phantom connection-repr file(s) created: {stray}"


# --- Site B: BeamMemory.fact_recall (per-call consolidator) ----------------

def test_fact_recall_sees_consolidated_facts_via_shared_connection(temp_db):
    """fact_recall builds its own VeracityConsolidator. If it shares the
    beam connection, a fact consolidated on that connection is recalled; the
    positional regression would query an empty phantom DB and find nothing."""
    from mnemosyne.core.veracity_consolidation import VeracityConsolidator

    beam = BeamMemory(session_id="vc-recall", db_path=temp_db)

    # Write the fact through a consolidator explicitly bound to the beam
    # connection, so the fact lands in the *real* DB independent of site A's
    # state. (Using beam.veracity_consolidator would mask the bug: if both
    # sites regress they share the same phantom path and still rendezvous.)
    # Multiple mentions push confidence (1 - 0.7^n) above fact_recall's
    # hardcoded min_confidence=0.3 regardless of the comparison operator.
    writer = VeracityConsolidator(conn=beam.conn, db_path=beam.db_path)
    for i in range(3):
        writer.consolidate_fact(
            subject="Python",
            predicate="is",
            object="a programming language",
            veracity="confirmed",
            source=f"m{i}",
        )

    results = beam.fact_recall("python")

    hit = next(
        (r for r in results if r.get("subject") == "Python"
         and "programming language" in r.get("content", "")),
        None,
    )
    assert hit is not None, (
        "consolidated fact not surfaced by fact_recall -- the local "
        "consolidator is not sharing the beam connection"
    )


def test_existing_consolidated_facts_keep_their_known_attribution(temp_db):
    from mnemosyne.core.veracity_consolidation import VeracityConsolidator

    with closing(sqlite3.connect(temp_db)) as conn:
        conn.execute("""
            CREATE TABLE consolidated_facts (
                id TEXT PRIMARY KEY, subject TEXT NOT NULL, predicate TEXT NOT NULL,
                object TEXT NOT NULL, confidence REAL, mention_count INTEGER,
                first_seen TEXT, last_seen TEXT, sources_json TEXT, veracity TEXT,
                superseded_by TEXT, created_at TIMESTAMP, updated_at TIMESTAMP
            )
        """)
        conn.executemany(
            "INSERT INTO consolidated_facts(id, subject, predicate, object, confidence, mention_count, sources_json) "
            "VALUES (?, 'Orchid', 'was filed as', ?, 0.8, ?, '[\"receipt\"]')",
            [("known", "known", 1), ("ambiguous", "ambiguous", 2)],
        )
        conn.commit()
        consolidator = VeracityConsolidator(conn=conn, db_path=temp_db, federation_probe=False)
        assert {fact.object: fact.all_mentions_attributed for fact in consolidator.get_consolidated_facts()} == {
            "known": True, "ambiguous": False,
        }
        for label in ("known", "ambiguous"):
            consolidator.consolidate_fact("Orchid", "was filed as", label, "verified", "receipt")

    with closing(sqlite3.connect(temp_db)) as reader:
        reopened = VeracityConsolidator(
            conn=reader, db_path=temp_db, federation_probe=False, _initialize_schema=False,
        )
        assert {
            fact.id: (fact.mention_count, fact.sources, fact.all_mentions_attributed)
            for fact in reopened.get_consolidated_facts()
        } == {"known": (2, ["receipt"], True), "ambiguous": (3, ["receipt"], False)}


def test_lifecycle_states_and_disjoint_windows_do_not_queue_contradictions(
    tmp_path: Path, monkeypatch
):
    """Ephemeral lifecycle sequences and disjoint validity windows are not contradictions (#1453)."""
    from datetime import datetime as real_datetime
    import mnemosyne.core.veracity_consolidation as vc_mod
    from mnemosyne.core.veracity_consolidation import (
        VeracityConsolidator,
        _is_non_contradicting_pair,
    )

    current_time = real_datetime(2026, 12, 1, 10, 0, 0)

    class _FrozenDatetime:
        @classmethod
        def now(cls):
            return current_time

        @classmethod
        def fromisoformat(cls, value: str):
            return real_datetime.fromisoformat(value)

    monkeypatch.setattr(vc_mod, "datetime", _FrozenDatetime)

    db_path = tmp_path / "contradictions.db"
    cons = VeracityConsolidator(db_path=db_path, federation_probe=False)
    try:
        # 1. Overlapping normalized lifecycle state sequences should not create conflicts,
        #    while mixed lifecycle/non-lifecycle pairs still conflict.
        cons.consolidate_fact("Hermes", "is", "  Restarting ", veracity="confirmed")
        cons.consolidate_fact("Hermes", "is", "back", veracity="confirmed")
        cons.consolidate_fact("Gateway", "is", "restarting", veracity="confirmed")
        cons.consolidate_fact("Gateway", "is", "SHUTTING", veracity="confirmed")

        # 2. Disjoint validity windows (> 1 day gap) should not create conflicts on insert.
        cons.consolidate_fact("User", "lives_in", "Berlin", veracity="confirmed")
        current_time = real_datetime(2026, 12, 5, 10, 0, 0)
        cons.consolidate_fact("User", "lives_in", "Paris", veracity="confirmed")

        has_pending_table = cons.conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='conflict_probe_pending'"
        ).fetchone()
        if has_pending_table is not None:
            assert cons.conn.execute("SELECT COUNT(*) FROM conflict_probe_pending").fetchone()[0] == 0
        assert cons.conn.execute("SELECT COUNT(*) FROM conflicts").fetchone()[0] == 0

        # Boundary checks: exact 1-day gap still overlaps within tolerance; > 1 day is disjoint;
        # missing/invalid timestamps do not suppress conflict detection.
        assert not _is_non_contradicting_pair(
            "Berlin", "2026-12-01T00:00:00", "2026-12-01T00:00:00",
            "Paris", "2026-12-02T00:00:00", "2026-12-02T00:00:00",
        )
        assert _is_non_contradicting_pair(
            "Berlin", "2026-12-01T00:00:00", "2026-12-01T00:00:00",
            "Paris", "2026-12-02T00:00:01", "2026-12-02T00:00:01",
        )
        assert not _is_non_contradicting_pair(
            "Berlin", None, "2026-12-01T00:00:00",
            "Paris", "2026-12-05T00:00:00", "2026-12-05T00:00:00",
        )
        assert not _is_non_contradicting_pair(
            "Berlin", "not-a-date", "2026-12-01T00:00:00",
            "Paris", "2026-12-05T00:00:00", "2026-12-05T00:00:00",
        )

        # Mixed lifecycle + non-lifecycle pair still conflicts.
        cons.consolidate_fact("Worker", "is", "restarting", veracity="confirmed")
        cons.consolidate_fact("Worker", "is", "crashed", veracity="confirmed")
        assert cons.conn.execute("SELECT COUNT(*) FROM conflicts").fetchone()[0] == 1

        # 3. Re-mentioning Berlin on Dec 5 extends its window to overlap Paris,
        #    so the contradiction is detected and recorded once.
        cons.consolidate_fact("User", "lives_in", "Berlin", veracity="confirmed")
        assert cons.conn.execute("SELECT COUNT(*) FROM conflicts").fetchone()[0] == 2
        cons.consolidate_fact("User", "lives_in", "Paris", veracity="confirmed")
        assert cons.conn.execute("SELECT COUNT(*) FROM conflicts").fetchone()[0] == 2
        # Re-mentioning again does not duplicate the recorded conflict.
        cons.consolidate_fact("User", "lives_in", "Berlin", veracity="confirmed")
        assert cons.conn.execute("SELECT COUNT(*) FROM conflicts").fetchone()[0] == 2

        # 4. Background run_consolidation_pass() with unequal confidence and mention_count > 2
        #    leaves lifecycle and disjoint facts unsuperseded, while resolving overlapping controls.
        cons.consolidate_fact("Service", "status", "restarting", veracity="confirmed")
        cons.consolidate_fact("Service", "status", "back", veracity="confirmed")
        cons.consolidate_fact("City", "mayor", "Alice", veracity="confirmed")
        current_time = real_datetime(2026, 12, 10, 10, 0, 0)
        cons.consolidate_fact("City", "mayor", "Bob", veracity="confirmed")
        cons.consolidate_fact("Project", "uses", "PostgreSQL", veracity="confirmed")
        cons.consolidate_fact("Project", "uses", "MySQL", veracity="confirmed")

        cons.conn.execute(
            """
            UPDATE consolidated_facts
            SET mention_count = 4,
                confidence = CASE
                    WHEN object IN ('restarting', 'Alice', 'PostgreSQL') THEN 0.95
                    ELSE 0.30
                END
            WHERE subject IN ('Service', 'City', 'Project')
            """
        )
        cons.conn.commit()

        cons.run_consolidation_pass()

        superseded = {
            (r[0], r[1]): r[2]
            for r in cons.conn.execute(
                "SELECT subject, object, superseded_by FROM consolidated_facts "
                "WHERE subject IN ('Service', 'City', 'Project')"
            ).fetchall()
        }
        assert superseded[("Service", "restarting")] is None
        assert superseded[("Service", "back")] is None
        assert superseded[("City", "Alice")] is None
        assert superseded[("City", "Bob")] is None
        assert superseded[("Project", "PostgreSQL")] is None
        assert superseded[("Project", "MySQL")] is not None
    finally:
        cons.conn.close()


@pytest.mark.parametrize(
    ("predicate", "first", "second", "second_day"),
    [("status", "restarting", "back", 1), ("lives_in", "Berlin", "Paris", 5)],
    ids=["lifecycle", "disjoint-windows"],
)
def test_remention_of_excluded_pair_stays_unqueued(tmp_path, monkeypatch, predicate, first, second, second_day):
    from datetime import datetime

    from mnemosyne.core import veracity_consolidation as vc

    class FrozenDatetime(datetime):
        now_at = datetime(2026, 12, 1, 10)

        @classmethod
        def now(cls):
            return cls.now_at

    monkeypatch.setattr(vc, "datetime", FrozenDatetime)
    cons = vc.VeracityConsolidator(db_path=tmp_path / "remention.db", federation_probe=False)
    with closing(cons.conn) as conn:
        assert cons.retry_pending_conflicts() == 0
        cons.consolidate_fact("Operator", predicate, first, veracity="confirmed")
        FrozenDatetime.now_at = datetime(2026, 12, second_day, 10)
        cons.consolidate_fact("Operator", predicate, second, veracity="confirmed")
        FrozenDatetime.now_at = datetime(2026, 12, second_day, 11)
        result = cons.consolidate_fact("Operator", predicate, second, veracity="confirmed")

        assert result.mention_count == 2
        assert conn.execute("SELECT COUNT(*) FROM conflicts").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM conflict_probe_pending").fetchone()[0] == 0


@pytest.mark.parametrize("pair_budget", [None, 1], ids=["unbounded", "one-pair"])
def test_background_pass_uses_only_active_winners(tmp_path, pair_budget):
    from mnemosyne.core.veracity_consolidation import VeracityConsolidator, compute_fact_id

    cons = VeracityConsolidator(db_path=tmp_path / "pass.db", federation_probe=False)
    with closing(cons.conn) as conn:
        for state, mentions, confidence in (
            ("restarting", 5, 0.95),
            ("crashed", 4, 0.75),
            ("back", 3, 0.55),
        ):
            cons.consolidate_fact("Worker", "status", state, "stated")
            conn.execute(
                "UPDATE consolidated_facts SET mention_count = ?, confidence = ? WHERE object = ?",
                (mentions, confidence, state),
            )
        conn.commit()

        assert sum(cons.run_consolidation_pass(pair_budget=pair_budget) for _ in range(3)) == 1
        assert dict(conn.execute("SELECT object, superseded_by FROM consolidated_facts")) == {
            "restarting": None,
            "crashed": compute_fact_id("Worker", "status", "restarting"),
            "back": None,
        }


def test_remention_reuses_pending_pair_in_reverse_order(tmp_path, monkeypatch):
    from mnemosyne.core.veracity_consolidation import VeracityConsolidator, compute_fact_id

    cons = VeracityConsolidator(db_path=tmp_path / "pending.db", federation_probe=False)
    berlin = compute_fact_id("Operator", "lives_in", "Berlin")
    paris = compute_fact_id("Operator", "lives_in", "Paris")
    with closing(cons.conn) as conn:
        with monkeypatch.context() as deferred:
            deferred.setattr(cons, "retry_pending_conflicts", lambda: 0)
            cons.consolidate_fact("Operator", "lives_in", "Berlin", "stated")
            cons.consolidate_fact("Operator", "lives_in", "Paris", "stated")
            before = [tuple(row) for row in conn.execute(
                "SELECT fact_a_id, fact_b_id, created_at FROM conflict_probe_pending"
            )]
            assert [(a, b) for a, b, _ in before] == [(paris, berlin)]

            cons.consolidate_fact("Operator", "lives_in", "Berlin", "stated")

            assert [tuple(row) for row in conn.execute(
                "SELECT fact_a_id, fact_b_id, created_at FROM conflict_probe_pending"
            )] == before

        assert cons.retry_pending_conflicts() == 1
        assert len(cons.get_conflicts()) == 1
        assert conn.execute("SELECT COUNT(*) FROM conflict_probe_pending").fetchone()[0] == 0

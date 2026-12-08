"""Polyphonic recall must return min(top_k, eligible) results, never fewer.

Grid: tier (working, episodic) x top_k (at or under the old per-voice cap of
20, over it, over the point where the removed metadata-sized context budget
cut the engine's 2x over-fetch below top_k, and over the eligible count).
"""
import contextlib
import sqlite3

import numpy as np
import pytest

import mnemosyne.core.beam as bm
from mnemosyne.core.polyphonic_recall import PolyphonicRecallEngine, PolyphonicResult

ELIGIBLE = 100


def _distinct(i):
    # Distinct words per row so the diversity re-rank keeps every one.
    return f"record{i} alpha{i} bravo{i} charlie{i} delta{i}"


@pytest.fixture
def beam(tmp_path, monkeypatch):
    query = np.ones(384, dtype=np.float32)
    query /= np.linalg.norm(query)
    monkeypatch.setattr(bm._embeddings, "available", lambda: True)
    monkeypatch.setattr(bm._embeddings, "embed_query", lambda text: query)
    monkeypatch.setattr(bm._embeddings, "embed", lambda texts: np.stack([query for _ in texts]))
    monkeypatch.setenv("MNEMOSYNE_POLYPHONIC_RECALL", "1")
    # Only the vector voice: the others would add rows and hide a short vector voice.
    for voice in ("TEMPORAL", "GRAPH", "FACT"):
        monkeypatch.setenv(f"MNEMOSYNE_VOICE_{voice}", "0")
    monkeypatch.delenv("MNEMOSYNE_VOICE_VECTOR", raising=False)
    return bm.BeamMemory(session_id="top-k-session", db_path=tmp_path / "memory.db")


def _seed_working(beam):
    for i in range(ELIGIBLE):
        beam.remember(_distinct(i), source="user", dedupe=False)


def _seed_episodic(beam):
    pytest.importorskip("sqlite_vec")
    for i in range(ELIGIBLE):
        beam.consolidate_to_episodic(_distinct(i), [], source="user")


@pytest.mark.parametrize("seed,tier", [(_seed_working, "working"), (_seed_episodic, "episodic")],
                         ids=["working", "episodic"])
@pytest.mark.parametrize("top_k", [10, 20, 50, 80, 150])
def test_polyphonic_recall_returns_full_top_k(beam, seed, tier, top_k):
    seed(beam)
    results = beam.recall("unrelated opaque query", top_k=top_k)
    expected = min(top_k, ELIGIBLE)
    assert len(results) == expected
    assert len({r["id"] for r in results}) == expected
    assert {r["tier"] for r in results} == {tier}


@pytest.mark.parametrize("polyphonic", ["0", "1"], ids=["linear", "polyphonic"])
@pytest.mark.parametrize("tier", ["working", "episodic"])
@pytest.mark.parametrize("end_date", ["2026-09-11", "2026-12-31", "9999-12-31"])
def test_to_date_includes_the_last_fractional_second(
    beam, monkeypatch, polyphonic, tier, end_date,
):
    monkeypatch.setenv("MNEMOSYNE_POLYPHONIC_RECALL", polyphonic)
    if tier == "working":
        save = beam.remember
    else:
        def save(content, **kwargs):
            return beam.consolidate_to_episodic(content, [], **kwargs)

    written = [
        save("The orchid exhibition opens downtown on Tuesday with a brass quartet.", source="decision"),
        save("A gardener moved the orchid to a new wooden shelf in the conservatory.", source="decision"),
    ]
    assert all(written) and len(set(written)) == 2
    timestamps = [f"{end_date}T23:59:59.500000+00:00", f"{end_date} 23:59:59.750Z"]
    expected = set(written)
    if end_date != "9999-12-31":
        following_date = "2027-01-01" if end_date == "2026-12-31" else "2026-09-12"
        next_day = save("The museum displays an orchid cut from cedar on a velvet cushion.", source="decision")
        assert next_day
        written.append(next_day)
        timestamps.append(f"{following_date} 00:00:00")
        date_only = save("A botanical journal records each orchid in the national archive.", source="decision")
        assert date_only
        written.append(date_only)
        timestamps.append(following_date)
    if end_date == "2026-12-31":
        week_date = save("The local orchid club keeps field observations in a red binder.", source="decision")
        assert week_date
        written.append(week_date)
        # ISO week 53 of 2026 ends on January 3, 2027. Imported rows may
        # retain this input even though the recall filters use calendar dates.
        timestamps.append("2026-W53-7")
    beam.conn.executemany(
        f"UPDATE {tier}_memory SET timestamp = ? WHERE id = ?",
        zip(timestamps, written),
    )
    beam.conn.commit()

    assert {row["id"] for row in beam.recall("orchid", top_k=10)} == set(written)
    assert {row["id"] for row in beam.recall("orchid", top_k=10, to_date=end_date)} == expected


@pytest.mark.parametrize("top_k", [1, 50, ELIGIBLE])
def test_memoria_supplement_does_not_displace_memories(beam, monkeypatch, top_k):
    # The MEMORIA entry is added on top of the top_k memories. It has no
    # relevance check yet, so letting it take a slot would drop a real match.
    _seed_working(beam)
    monkeypatch.setattr(beam, "memoria_retrieve",
                        lambda query, top_k: {"source": "facts", "context": "record0 is alpha0"})
    results = beam.recall("unrelated opaque query", top_k=top_k)
    assert results[0]["tier"] == "memoria"
    assert [r["tier"] for r in results[1:]] == ["working"] * top_k
    # Only memories that are returned get credited with a recall.
    credited = dict(beam.conn.execute(
        "SELECT id, recall_count FROM working_memory WHERE recall_count > 0").fetchall())
    assert credited == {r["id"]: 1 for r in results[1:]}


def _reference_diversity_rerank(results, top_k):
    # The pairwise word-Jaccard selection as first written, kept as the oracle
    # for the precomputed-word-set version.
    def similarity(a, b):
        words_a = (a.content or a.metadata.get("content") or "").lower().split()
        words_b = (b.content or b.metadata.get("content") or "").lower().split()
        if not words_a or not words_b:
            return 0.0
        set_a, set_b = set(words_a), set(words_b)
        return len(set_a & set_b) / len(set_a | set_b)

    selected = []
    for result in sorted(results.values(), key=lambda x: x.combined_score, reverse=True):
        if len(selected) >= top_k:
            break
        if all(similarity(result, sel) <= 0.8 for sel in selected):
            selected.append(result)
    return selected


@pytest.mark.parametrize("seed", range(50))
def test_diversity_rerank_matches_reference(seed):
    import random

    from mnemosyne.core.polyphonic_recall import PolyphonicRecallEngine, PolyphonicResult

    rng = random.Random(seed)
    # A small vocabulary makes near-duplicates (Jaccard > 0.8) common.
    vocab = [f"w{i}" for i in range(8)]
    results = {}
    for i in range(rng.randint(0, 120)):
        words = rng.sample(vocab, rng.randint(0, 6))
        content = " ".join(words) if rng.random() < 0.8 else ""
        meta = {} if content or rng.random() < 0.5 else {"content": " ".join(words).upper()}
        results[f"m{i}"] = PolyphonicResult(memory_id=f"m{i}", combined_score=rng.random(),
                                            voice_scores={}, metadata=meta, content=content)
    top_k = rng.randint(1, 100)
    engine = PolyphonicRecallEngine.__new__(PolyphonicRecallEngine)
    got = [r.memory_id for r in engine._diversity_rerank(results, top_k)]
    want = [r.memory_id for r in _reference_diversity_rerank(results, top_k)]
    assert got == want


def test_content_hydration_stays_under_sqlite_variable_limit(beam):
    # Older SQLite builds allow 999 bound variables, and a large top_k now lets
    # the vector voice pass more candidates than that. A failed hydration query
    # leaves rows without content, and the diversity re-rank can't compare them.
    ids = [f"m{i}" for i in range(1200)]
    beam.conn.executemany(
        "INSERT INTO working_memory (id, content, source, timestamp, session_id, importance, scope) "
        "VALUES (?, ?, 'user', datetime('now'), 'top-k-session', 0.5, 'session')",
        [(mid, _distinct(i)) for i, mid in enumerate(ids)],
    )
    beam.conn.commit()
    if hasattr(beam.conn, "setlimit"):  # Python 3.11+
        beam.conn.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 1000)
    results = {mid: PolyphonicResult(memory_id=mid, combined_score=0.0, voice_scores={}, metadata={})
               for mid in ids}

    PolyphonicRecallEngine(db_path=beam.db_path, conn=beam.conn)._hydrate_result_content(results)

    assert all(r.content == _distinct(i) for i, r in enumerate(results.values()))


LARGE = 1000


def _seed_large_working_under_limit(beam):
    # Distinct rows, so all of them survive the re-rank and reach the
    # per-result queries; duplicates would be dropped before them.
    vec = bm._embeddings.embed_query("unrelated opaque query")
    beam.conn.executemany(
        "INSERT INTO working_memory (id, content, source, timestamp, session_id, importance, scope) "
        "VALUES (?, ?, 'user', datetime('now'), 'top-k-session', 0.5, 'session')",
        [(f"m{i}", _distinct(i)) for i in range(LARGE)],
    )
    for i in range(LARGE):
        bm._store_working_embedding(beam.conn, f"m{i}", vec)
    beam.conn.commit()
    if hasattr(beam.conn, "setlimit"):  # Python 3.11+
        beam.conn.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 999)


def _require_setlimit(beam):
    if not hasattr(beam.conn, "setlimit"):  # Python 3.11+
        pytest.skip("needs Connection.setlimit to prove the limit is respected")


def test_recall_tracking_stays_under_sqlite_variable_limit(beam):
    _require_setlimit(beam)
    count = LARGE
    _seed_large_working_under_limit(beam)

    results = beam.recall("unrelated opaque query", top_k=count)

    assert len(results) == count
    credited = dict(beam.conn.execute("SELECT id, recall_count FROM working_memory").fetchall())
    assert credited == {r["id"]: 1 for r in results}


def _fail_on_second_tracking_chunk(beam, monkeypatch, error):
    real_execute = beam.conn.execute
    updates = []

    def execute(sql, *args, **kwargs):
        if isinstance(sql, str) and sql.startswith("UPDATE working_memory SET recall_count"):
            updates.append(sql)
            if len(updates) == 2:
                raise error("stopped between tracking chunks")
        return real_execute(sql, *args, **kwargs)

    monkeypatch.setattr(beam.conn, "execute", execute)
    return updates


def test_successful_tracking_leaves_commit_to_the_caller(beam):
    memory_id = beam.remember("quokka note", source="user", dedupe=False)
    # Warm the engine so this tests the tracking path only.
    beam.recall("quokka", top_k=1, _track_recall=False)
    beam.conn.execute("BEGIN")
    count_sql = "SELECT recall_count FROM working_memory WHERE id = ?"
    before = beam.conn.execute(count_sql, (memory_id,)).fetchone()[0]

    assert [row["id"] for row in beam.recall("quokka", top_k=1)] == [memory_id]

    assert beam.conn.in_transaction
    assert beam.conn.execute(count_sql, (memory_id,)).fetchone()[0] == before + 1
    beam.conn.commit()
    assert not beam.conn.in_transaction


@pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt], ids=["exception", "interrupt"])
@pytest.mark.parametrize("cleanup_error", [sqlite3.ProgrammingError, sqlite3.OperationalError],
                         ids=["programming", "operational"])
def test_failed_rollback_keeps_the_tracking_error(beam, monkeypatch, error, cleanup_error):
    _seed_large_working_under_limit(beam)
    _fail_on_second_tracking_chunk(beam, monkeypatch, error)

    def broken_rollback():
        raise cleanup_error("rollback failed")

    monkeypatch.setattr(beam.conn, "rollback", broken_rollback)

    with pytest.raises(error, match="stopped between tracking chunks"):
        beam.recall("unrelated opaque query", top_k=LARGE)


def test_closed_connection_keeps_the_tracking_interrupt(beam, monkeypatch):
    _seed_large_working_under_limit(beam)
    real_execute = beam.conn.execute
    updates = []

    def close_then_interrupt(sql, *args, **kwargs):
        if isinstance(sql, str) and sql.startswith("UPDATE working_memory SET recall_count"):
            updates.append(sql)
            if len(updates) == 2:
                beam.conn.close()
                raise KeyboardInterrupt("stopped between tracking chunks")
        return real_execute(sql, *args, **kwargs)

    monkeypatch.setattr(beam.conn, "execute", close_then_interrupt)

    with pytest.raises(KeyboardInterrupt, match="stopped between tracking chunks"):
        beam.recall("unrelated opaque query", top_k=LARGE)


MARKER = "caller-marker"
OWNERSHIP = ["owned", "caller", "deferred"]
ERRORS = pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt], ids=["exception", "interrupt"])


@contextlib.contextmanager
def _transaction_scope(beam, ownership):
    """Run a failing recall as the transaction's owner, or under a caller with a pending write."""
    # Warm the engine so failures exercise tracking, not initialization.
    beam.recall("unrelated opaque query", top_k=1, _track_recall=False)

    def write_marker():
        beam.conn.execute(
            "INSERT INTO working_memory (id, content, source, timestamp, session_id) "
            f"VALUES ('{MARKER}', 'caller row', 'user', datetime('now'), 'top-k-session')")

    if ownership == "owned":
        yield
    elif ownership == "caller":
        beam.conn.execute("BEGIN")
        write_marker()
        yield
        beam.conn.commit()
    else:
        with bm._deferred_commits(beam.conn):
            write_marker()
            yield
            beam.conn.commit()


def _assert_failure_contained(beam, *, kept):
    """A failed recall credits nothing, keeps `kept`, and leaves the write lock free."""
    assert not beam.conn.in_transaction
    for table in ("episodic_memory", "working_memory"):
        assert beam.conn.execute(
            f"SELECT COUNT(*) FROM {table} WHERE recall_count > 0").fetchone()[0] == 0
    assert beam.conn.execute(
        "SELECT COUNT(*) FROM working_memory WHERE id = ?", (MARKER,)).fetchone()[0] == len(kept)
    other = sqlite3.connect(beam.db_path, timeout=0)
    try:
        other.execute("BEGIN IMMEDIATE")
        other.rollback()
    finally:
        other.close()


def test_recall_with_no_results_leaves_a_caller_transaction_open(beam):
    # Nothing was credited, so there is nothing for the tracking step to commit.
    # Warm the engine so this tests the no-result path only.
    beam.recall("unrelated opaque query", top_k=1, _track_recall=False)
    beam.conn.execute("BEGIN")

    assert beam.recall("unrelated opaque query", top_k=1) == []

    assert beam.conn.in_transaction
    beam.conn.rollback()


def test_direct_engine_restores_schema_after_caller_rollback(monkeypatch, tmp_path):
    monkeypatch.setenv("MNEMOSYNE_VOICE_TEMPORAL", "0")
    db_path = tmp_path / "direct-engine.db"
    with contextlib.closing(sqlite3.connect(db_path)) as conn:
        conn.execute("BEGIN")
        engine = PolyphonicRecallEngine(db_path=db_path, conn=conn)
        assert engine.recall("library hours") == []
        assert conn.in_transaction
        conn.rollback()
        assert conn.execute("SELECT name FROM sqlite_master WHERE name = 'gists'").fetchone() is None

        # A new caller transaction can also roll back the repaired schema.
        conn.execute("BEGIN")
        assert engine.recall("library hours") == []
        assert conn.in_transaction
        conn.rollback()
        assert conn.execute("SELECT name FROM sqlite_master WHERE name = 'gists'").fetchone() is None

        assert engine.recall("library hours") == []
        assert not conn.in_transaction
        with contextlib.closing(sqlite3.connect(db_path)) as observer:
            assert observer.execute("SELECT COUNT(*) FROM gists").fetchone()[0] == 0
            assert observer.execute("SELECT COUNT(*) FROM consolidated_facts").fetchone()[0] == 0


def test_guarded_transaction_commits_what_it_owns(beam):
    # Read from another connection: this one sees its own uncommitted rows.
    with bm._guarded_transaction(beam.conn):
        beam.conn.execute(
            "INSERT INTO working_memory (id, content, source, timestamp, session_id) "
            "VALUES ('owned-row', 'row', 'user', datetime('now'), 'top-k-session')")

    other = sqlite3.connect(beam.db_path)
    try:
        assert other.execute(
            "SELECT COUNT(*) FROM working_memory WHERE id = 'owned-row'").fetchone()[0] == 1
    finally:
        other.close()


def _seed_both_tiers(beam):
    pytest.importorskip("sqlite_vec")
    # Different text per tier, or the re-rank keeps only one of each pair.
    for i in range(10):
        beam.remember(_distinct(i), source="user", dedupe=False)
        beam.consolidate_to_episodic(_distinct(i + 1000), [], source="user")


@ERRORS
@pytest.mark.parametrize("ownership", OWNERSHIP)
def test_failure_between_tracking_chunks_is_contained(beam, monkeypatch, ownership, error):
    _seed_large_working_under_limit(beam)
    with _transaction_scope(beam, ownership):
        with monkeypatch.context() as patch:
            updates = _fail_on_second_tracking_chunk(beam, patch, error)
            with pytest.raises(error):
                beam.recall("unrelated opaque query", top_k=LARGE)
        assert len(updates) == 2
        assert beam.conn.in_transaction == (ownership != "owned")

    _assert_failure_contained(beam, kept=() if ownership == "owned" else (MARKER,))


@ERRORS
@pytest.mark.parametrize("ownership", OWNERSHIP)
def test_failure_between_tiers_is_contained(beam, monkeypatch, ownership, error):
    # Episodic rows are credited first, so a working-tier failure has to undo
    # a tier that already finished, not just earlier chunks of its own.
    _seed_both_tiers(beam)
    real_execute = beam.conn.execute
    credited_tiers = []

    def fail_on_working_update(sql, *args, **kwargs):
        if isinstance(sql, str) and "SET recall_count" in sql:
            credited_tiers.append(sql.split()[1])
            if sql.startswith("UPDATE working_memory"):
                raise error("stopped before the working update")
        return real_execute(sql, *args, **kwargs)

    with _transaction_scope(beam, ownership):
        with monkeypatch.context() as patch:
            patch.setattr(beam.conn, "execute", fail_on_working_update)
            with pytest.raises(error):
                beam.recall("unrelated opaque query", top_k=20)
        assert beam.conn.in_transaction == (ownership != "owned")

    assert credited_tiers == ["episodic_memory", "working_memory"]
    _assert_failure_contained(beam, kept=() if ownership == "owned" else (MARKER,))


@pytest.mark.parametrize("failure", ["ABORT", "FAIL", "ROLLBACK"])
@pytest.mark.parametrize("ownership", OWNERSHIP)
def test_sqlite_failure_in_tracking_is_contained(beam, monkeypatch, ownership, failure):
    _seed_both_tiers(beam)
    beam.conn.execute(
        "CREATE TRIGGER fail_credit BEFORE UPDATE OF recall_count ON working_memory "
        f"BEGIN SELECT RAISE({failure}, 'credit failed'); END")
    beam.conn.commit()

    real_execute = beam.conn.execute
    credited_tiers = []

    def record_credit(sql, *args, **kwargs):
        if isinstance(sql, str) and "SET recall_count" in sql:
            credited_tiers.append(sql.split()[1])
        return real_execute(sql, *args, **kwargs)

    with _transaction_scope(beam, ownership):
        with monkeypatch.context() as patch:
            patch.setattr(beam.conn, "execute", record_credit)
            with pytest.raises(sqlite3.IntegrityError, match="credit failed"):
                beam.recall("unrelated opaque query", top_k=20)
        # ROLLBACK ends the whole transaction; the others leave the caller's open.
        assert beam.conn.in_transaction == (ownership != "owned" and failure != "ROLLBACK")

    # The episodic tier finished first, so the rollback had real credit to undo.
    assert credited_tiers == ["episodic_memory", "working_memory"]
    # ROLLBACK ends the whole transaction, so the caller's write goes with it.
    keeps_marker = ownership != "owned" and failure != "ROLLBACK"
    _assert_failure_contained(beam, kept=(MARKER,) if keeps_marker else ())


def _record_id_lookups(monkeypatch):
    # The rows these lookups return can also arrive on the results, so a
    # lookup that silently returned nothing would still pass a result check.
    lookups = []
    real = bm._select_recall_rows_by_ids

    def record(conn, select, ids, *args, **kwargs):
        rows = real(conn, select, ids, *args, **kwargs)
        lookups.append((select, len(ids), len(rows)))
        return rows

    monkeypatch.setattr(bm, "_select_recall_rows_by_ids", record)
    return lookups


def test_enhanced_recall_weibull_stays_under_sqlite_variable_limit(beam, monkeypatch):
    _require_setlimit(beam)
    monkeypatch.setenv("MNEMOSYNE_ENHANCED_RECALL", "1")
    _seed_large_working_under_limit(beam)
    lookups = _record_id_lookups(monkeypatch)

    results = beam.recall_enhanced("unrelated opaque query", top_k=LARGE, use_cache=False,
                                   use_mmr=False, use_intent=False, use_synonyms=False)

    assert len({r["id"] for r in results}) == LARGE
    assert ("SELECT id, memory_type FROM working_memory WHERE id IN ({placeholders})", LARGE, LARGE) in lookups


def test_cross_tier_dedup_stays_under_sqlite_variable_limit(beam):
    if not hasattr(beam.conn, "setlimit"):  # Python 3.11+
        pytest.skip("needs Connection.setlimit")
    summary = "ep-summary"
    beam.conn.execute(
        "INSERT INTO episodic_memory (id, content, source, timestamp, session_id, summary_of) "
        "VALUES (?, 'summary', 'user', datetime('now'), 'top-k-session', 'w-covered')", (summary,))
    beam.conn.commit()
    beam.conn.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 999)
    results = ([{"id": summary, "tier": "episodic", "score": 0.9},
                {"id": "w-covered", "tier": "working", "score": 0.1}]
               + [{"id": f"e{i}", "tier": "episodic", "score": 0.5} for i in range(LARGE)])

    kept = beam._dedup_cross_tier_summary_links(results)

    # The summary outscores its source, so only the covered working row goes.
    assert [r["id"] for r in kept] == [r["id"] for r in results if r["id"] != "w-covered"]


def test_evidence_pack_stays_under_sqlite_variable_limit(beam, monkeypatch):
    _require_setlimit(beam)
    _seed_large_working_under_limit(beam)
    lookups = _record_id_lookups(monkeypatch)

    pack = beam.recall_with_evidence_pack("unrelated opaque query", top_k=10,
                                          candidate_k=LARGE, pack_k=5)

    assert len(pack["primary"]) == 10
    # Every candidate is checked for consolidation and given its session.
    assert ("SELECT id, consolidated_at FROM working_memory WHERE id IN ({placeholders})", LARGE, LARGE) in lookups
    assert ("SELECT id, session_id FROM working_memory WHERE id IN ({placeholders})", LARGE, LARGE) in lookups


@pytest.mark.parametrize("top_k", [20, 50])
def test_temporal_voice_supplies_full_top_k_without_embeddings(beam, monkeypatch, top_k):
    # With no embedding backend the temporal voice is the only source for a
    # time-worded query, so its own limit decides how many rows come back.
    monkeypatch.setattr(bm._embeddings, "available", lambda: False)
    monkeypatch.setenv("MNEMOSYNE_VOICE_VECTOR", "0")
    monkeypatch.delenv("MNEMOSYNE_VOICE_TEMPORAL", raising=False)
    _seed_working(beam)

    results = beam.recall("what happened today", top_k=top_k)

    assert len({r["id"] for r in results}) == top_k
    assert {r["tier"] for r in results} == {"working"}


@pytest.mark.parametrize("call", [
    lambda engine, q, vec: engine.recall(q, vec, 50, 4000),
    lambda engine, q, vec: engine.recall(q, vec, top_k=50, context_budget=10),
], ids=["positional", "keyword"])
def test_context_budget_is_accepted_and_ignored(beam, call):
    # Older callers still pass it; it no longer trims the results.
    _seed_working(beam)
    engine = PolyphonicRecallEngine(db_path=beam.db_path, conn=beam.conn)
    vec = bm._embeddings.embed_query("unrelated opaque query")

    got = call(engine, "unrelated opaque query", vec)
    want = engine.recall("unrelated opaque query", vec, top_k=50)

    assert [r.memory_id for r in got] == [r.memory_id for r in want]
    assert len(got) == 50

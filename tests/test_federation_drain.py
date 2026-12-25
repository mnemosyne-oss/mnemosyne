"""A drain of the pending conflict pairs walks the fleet once, not once per pair."""
import json
import logging
import os
import sqlite3
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from mnemosyne.core import federation_handshake, fleet_census
from mnemosyne.core import veracity_consolidation as vc
from mnemosyne.core.beam import BeamMemory, close_thread_connection
from mnemosyne.core.veracity_consolidation import VeracityConsolidator
from mnemosyne.migrations.e8_conflict_pair_key import migrate_conflict_pair_key


@pytest.fixture
def fleet(tmp_path, monkeypatch):
    for name in ("MNEMOSYNE_FLEET_ROOT", "MNEMOSYNE_HOME", "MNEMOSYNE_SHARED_DB_PATH",
                 "MNEMOSYNE_FEDERATION_HANDSHAKE", "MNEMOSYNE_FEDERATION_TOTAL_BUDGET_MS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(vc, "_REFUSALS", {})
    (tmp_path / "profiles").mkdir()
    db = tmp_path / "mnemosyne" / "data" / "mnemosyne.db"
    db.parent.mkdir(parents=True)
    walks = []
    real = fleet_census.discover_banks

    def counted(root):
        walks.append(root)
        return real(root)

    monkeypatch.setattr(fleet_census, "discover_banks", counted)
    consolidator = VeracityConsolidator(db_path=db)
    consolidator.conn.execute(consolidator._PENDING_PAIR_TABLE_DDL)
    consolidator.conn.commit()
    yield consolidator, walks
    consolidator.conn.close()


def queue(consolidator, n):
    """Queue one pair whose two facts exist, so the drain settles it."""
    columns = list(consolidator.conn.execute("PRAGMA table_info(consolidated_facts)"))
    for fact in (f"a{n}", f"b{n}"):
        row = {c[1]: fact if c[1] in ("id", "subject", "object") else 0
               for c in columns if c[3] or c[5]}
        consolidator.conn.execute(
            f"INSERT INTO consolidated_facts ({','.join(row)}) "
            f"VALUES ({','.join('?' * len(row))})", list(row.values()))
    consolidator.conn.execute(
        "INSERT INTO conflict_probe_pending VALUES (?, ?, 'contradiction', ?)",
        (f"a{n}", f"b{n}", n))
    consolidator.conn.commit()


def count(consolidator, table):
    return consolidator.conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]


def test_one_walk_per_drain(fleet):
    consolidator, walks = fleet
    for n in range(5):
        queue(consolidator, n)
    assert consolidator.retry_pending_conflicts() == 5
    assert len(walks) == 1
    assert count(consolidator, "conflicts") == 5


def test_empty_queue_does_not_walk(fleet):
    consolidator, walks = fleet
    assert consolidator.retry_pending_conflicts() == 0
    assert walks == []


def test_disabled_handshake_does_not_walk(fleet, monkeypatch):
    consolidator, walks = fleet
    monkeypatch.setenv("MNEMOSYNE_FEDERATION_HANDSHAKE", "0")
    queue(consolidator, 0)
    assert consolidator.retry_pending_conflicts() == 1
    assert walks == []


def test_a_walk_slower_than_the_budget_still_settles(fleet, monkeypatch):
    consolidator, _ = fleet
    counted = fleet_census.discover_banks
    monkeypatch.setattr(fleet_census, "discover_banks",
                        lambda root: time.sleep(0.3) or counted(root))
    monkeypatch.setenv("MNEMOSYNE_FEDERATION_TOTAL_BUDGET_MS", "200")
    queue(consolidator, 0)
    assert consolidator.retry_pending_conflicts() == 1
    assert count(consolidator, "conflict_probe_pending") == 0


def test_unreadable_peer_still_fails_closed(fleet, tmp_path):
    consolidator, _ = fleet
    (tmp_path / "broken.db").write_bytes(b"not a database" * 100)
    queue(consolidator, 0)
    assert consolidator.retry_pending_conflicts() == 0
    assert count(consolidator, "conflict_probe_pending") == 1
    assert count(consolidator, "conflicts") == 0


def test_concurrent_caller_joins_the_running_drain(fleet, monkeypatch):
    consolidator, walks = fleet
    queue(consolidator, 0)
    entered, release = threading.Event(), threading.Event()
    probed = []
    real_probe = federation_handshake.probe_fleet

    def slow_probe(pair, *args, **kwargs):
        probed.append(pair)
        entered.set()
        assert release.wait(10)
        return real_probe(pair, *args, **kwargs)

    monkeypatch.setattr(federation_handshake, "probe_fleet", slow_probe)
    results = []

    def drain():
        other = VeracityConsolidator(db_path=consolidator.db_path)
        try:
            results.append(other.retry_pending_conflicts())
        finally:
            other.conn.close()

    first = threading.Thread(target=drain)
    first.start()
    assert entered.wait(10)
    queue(consolidator, 1)  # arrives after the running drain read the queue
    assert consolidator.retry_pending_conflicts() == 0
    release.set()
    first.join(20)

    assert results == [2]
    assert probed == [("a0", "b0"), ("a1", "b1")]
    assert count(consolidator, "conflict_probe_pending") == 0
    assert vc._DRAINS == {}


def test_a_failing_drain_releases_the_bank(fleet, monkeypatch):
    consolidator, _ = fleet

    def boom(attempted):
        raise KeyboardInterrupt

    monkeypatch.setattr(consolidator, "_drain_pending_conflicts", boom)
    with pytest.raises(KeyboardInterrupt):
        consolidator.retry_pending_conflicts()
    assert vc._DRAINS == {}


def _missing_root(root):
    root.rename(root.with_name(root.name + "-gone"))
    return []


@pytest.mark.parametrize("walk", [_missing_root, lambda root: (_ for _ in ()).throw(ValueError("x"))],
                         ids=["root-gone", "raises"])
def test_unusable_enumeration_yields_no_shared_list(fleet, monkeypatch, walk):
    consolidator, _ = fleet
    queue(consolidator, 0)
    monkeypatch.setattr(fleet_census, "discover_banks", walk)
    assert consolidator._enumerate_fleet_banks() is None


def test_a_peer_that_holds_the_pair_still_federates(fleet, tmp_path):
    consolidator, _ = fleet
    peer_db = tmp_path / "profiles" / "other" / "mnemosyne" / "data" / "mnemosyne.db"
    peer_db.parent.mkdir(parents=True)
    peer = VeracityConsolidator(db_path=peer_db, federation_probe=False)
    peer.conn.execute(peer._PENDING_PAIR_TABLE_DDL)
    peer.conn.commit()
    queue(peer, 0)
    assert peer.retry_pending_conflicts() == 1
    peer.conn.close()
    queue(consolidator, 0)
    assert consolidator.retry_pending_conflicts() == 1
    assert count(consolidator, "conflicts") == 0


def test_caller_in_a_transaction_drains_inline(fleet, monkeypatch):
    consolidator, _ = fleet
    monkeypatch.setitem(vc._DRAINS, (os.path.realpath(consolidator.db_path), True), False)
    consolidator.conn.execute("BEGIN")
    seen = []
    monkeypatch.setattr(consolidator, "_drain_pending_conflicts", lambda attempted, in_tx: seen.append(in_tx) or 0)
    consolidator.retry_pending_conflicts()
    consolidator.conn.rollback()
    assert seen == [True]


def test_reruns_are_capped(fleet, monkeypatch):
    consolidator, _ = fleet
    passes = []

    def keeps_being_asked(attempted):
        passes.append(1)
        assert consolidator.retry_pending_conflicts() == 0
        return 0

    monkeypatch.setattr(consolidator, "_drain_pending_conflicts", keeps_being_asked)
    consolidator.retry_pending_conflicts()
    assert len(passes) == 1 + vc._DRAIN_MAX_RERUNS
    assert vc._DRAINS == {}


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
def test_forked_child_does_not_inherit_a_drain(fleet, monkeypatch):
    monkeypatch.setitem(vc._DRAINS, ("bank", None), False)
    pid = os.fork()
    if pid == 0:
        os._exit(0 if not vc._DRAINS else 1)
    assert os.waitpid(pid, 0)[1] == 0


def test_a_caller_arriving_as_the_owner_finishes_is_not_lost(fleet, monkeypatch):
    consolidator, _ = fleet
    real_guard = threading.Lock()
    releases, passes = [], []

    class Guard:
        def __enter__(self):
            real_guard.acquire()

        def __exit__(self, *exc):
            real_guard.release()
            releases.append(1)
            if len(releases) == 2:  # the owner has just decided to stop
                consolidator.retry_pending_conflicts()

    monkeypatch.setattr(vc, "_DRAIN_GUARD", Guard())
    monkeypatch.setattr(consolidator, "_drain_pending_conflicts",
                        lambda attempted: passes.append(1) or 0)
    consolidator.retry_pending_conflicts()
    assert len(passes) == 2
    assert vc._DRAINS == {}


def test_a_closed_connection_returns_zero(fleet):
    consolidator, _ = fleet
    consolidator.conn.close()
    assert consolidator.retry_pending_conflicts() == 0


@pytest.mark.parametrize("winner,loser", [("a0", "b0"), ("b0", "a0")])
def test_a_pair_resolved_while_queued_is_recorded_as_resolved(fleet, winner, loser):
    consolidator, _ = fleet
    queue(consolidator, 0)
    consolidator.resolve_conflict_by_facts(winner, loser)  # no row to stamp yet
    assert consolidator.retry_pending_conflicts() == 1
    assert consolidator.get_conflicts() == []
    row = consolidator.conn.execute("SELECT resolution, resolved_at FROM conflicts").fetchone()
    assert row[0] == f"superseded_by_{winner}" and row[1]


def test_a_persistent_refusal_backs_off_and_recovers(fleet, tmp_path, monkeypatch):
    consolidator, walks = fleet
    now = [1000.0]
    monkeypatch.setattr(vc, "time", SimpleNamespace(monotonic=lambda: now[0], time=time.time))
    broken = tmp_path / "broken.db"
    broken.write_bytes(b"not a database" * 100)
    queue(consolidator, 0)

    def drain():
        before = len(walks)
        consolidator.retry_pending_conflicts()
        return len(walks) > before

    assert drain() and drain()      # a first refusal is retried at once
    assert not drain()              # the second one waits
    now[0] += 61
    assert drain()
    now[0] += 61
    assert not drain()              # and the wait doubles
    now[0] += 60
    broken.unlink()
    assert drain()
    assert count(consolidator, "conflict_probe_pending") == 0
    assert count(consolidator, "conflicts") == 1
    assert vc._REFUSALS == {}


def test_a_peer_that_writes_during_the_batch_is_seen(fleet, tmp_path, monkeypatch):
    consolidator, _ = fleet
    peer_db = tmp_path / "profiles" / "late" / "mnemosyne" / "data" / "mnemosyne.db"
    peer_db.parent.mkdir(parents=True)
    peer = VeracityConsolidator(db_path=peer_db, federation_probe=False)
    peer.conn.execute(peer._PENDING_PAIR_TABLE_DDL)
    peer.conn.commit()  # the peer exists from the start, without the pair
    queue(consolidator, 0)
    queue(consolidator, 1)
    real_probe = federation_handshake.probe_fleet
    wrote = []

    def probe(pair, *args, **kwargs):
        decision = real_probe(pair, *args, **kwargs)
        if pair == ("a0", "b0") and not wrote:  # before a1/b1 is probed
            wrote.append(1)
            queue(peer, 1)
            peer.retry_pending_conflicts()
        return decision

    monkeypatch.setattr(federation_handshake, "probe_fleet", probe)
    assert consolidator.retry_pending_conflicts() == 2
    peer.conn.close()
    rows = consolidator.conn.execute("SELECT fact_a_id FROM conflicts").fetchall()
    assert [r[0] for r in rows] == ["a0"]


def test_a_rolled_back_drain_leaves_no_backoff(fleet, tmp_path):
    consolidator, _ = fleet
    (tmp_path / "broken.db").write_bytes(b"not a database" * 100)
    queue(consolidator, 0)
    for _ in range(3):
        consolidator.conn.execute("BEGIN")
        consolidator.retry_pending_conflicts()
        consolidator.conn.rollback()
    assert vc._REFUSALS == {}


def test_a_pair_is_settled_before_the_next_is_probed(fleet, monkeypatch):
    consolidator, _ = fleet
    queue(consolidator, 0)
    queue(consolidator, 1)
    real_probe = federation_handshake.probe_fleet
    queued_at_probe = []

    def probe(pair, *args, **kwargs):
        queued_at_probe.append(count(consolidator, "conflict_probe_pending"))
        return real_probe(pair, *args, **kwargs)

    monkeypatch.setattr(federation_handshake, "probe_fleet", probe)
    assert consolidator.retry_pending_conflicts() == 2
    assert queued_at_probe == [2, 1]


@pytest.mark.parametrize("walk_seconds,probe_seconds,walks_expected",
                         [(0, 6, 3), (30, 280, 2)])
def test_list_age_counts_from_the_end_of_the_walk(fleet, monkeypatch, walk_seconds,
                                                  probe_seconds, walks_expected):
    consolidator, _ = fleet
    for n in range(3):
        queue(consolidator, n)
    now, calls = [0.0], []
    monkeypatch.setattr(vc, "time", SimpleNamespace(monotonic=lambda: now[0], time=time.time))

    def walk():
        calls.append(1)
        now[0] += walk_seconds
        return []

    real_probe = federation_handshake.probe_fleet

    def probe(pair, *args, **kwargs):
        now[0] += probe_seconds
        return real_probe(pair, *args, **kwargs)

    monkeypatch.setattr(consolidator, "_enumerate_fleet_banks", walk)
    monkeypatch.setattr(federation_handshake, "probe_fleet", probe)
    assert consolidator.retry_pending_conflicts() == 3
    assert len(calls) == walks_expected


def test_a_drain_with_the_handshake_off_does_not_absorb_an_enabled_caller(fleet, monkeypatch):
    consolidator, _ = fleet
    monkeypatch.setitem(vc._DRAINS, (os.path.realpath(consolidator.db_path), False), False)
    queue(consolidator, 0)
    assert consolidator.retry_pending_conflicts() == 1
    assert vc._DRAINS == {(os.path.realpath(consolidator.db_path), False): False}


@pytest.mark.parametrize("refusing", [False, True], ids=["clean", "refused"])
def test_an_already_recorded_pair_leaves_the_queue(fleet, tmp_path, refusing):
    consolidator, _ = fleet
    if refusing:
        (tmp_path / "broken.db").write_bytes(b"not a database" * 100)
    queue(consolidator, 0)
    queue(consolidator, 1)
    consolidator.conn.execute("DELETE FROM conflict_probe_pending WHERE fact_a_id = 'a1'")
    consolidator.conn.execute(
        "INSERT INTO conflicts (fact_a_id, fact_b_id, conflict_type) "
        "VALUES ('b0', 'a0', 'contradiction'), ('a1', 'b1', 'contradiction')")
    consolidator.conn.commit()
    consolidator.resolve_conflict_by_facts("a0", "b0")
    before = [tuple(r) for r in consolidator.conn.execute("SELECT * FROM conflicts ORDER BY id")]
    assert consolidator.retry_pending_conflicts() == 1
    assert count(consolidator, "conflict_probe_pending") == 0
    assert [tuple(r) for r in consolidator.conn.execute("SELECT * FROM conflicts ORDER BY id")] == before


@pytest.mark.parametrize("change", ["disabled", "requeued"])
def test_a_wait_does_not_outlive_its_reason(fleet, tmp_path, monkeypatch, change):
    consolidator, _ = fleet
    broken = tmp_path / "broken.db"
    broken.write_bytes(b"not a database" * 100)
    queue(consolidator, 0)
    consolidator.retry_pending_conflicts()
    consolidator.retry_pending_conflicts()  # second refusal: now waiting
    walked = len(fleet[1])
    assert consolidator.retry_pending_conflicts() == 0
    assert len(fleet[1]) == walked  # skipped, not probed and refused again
    if change == "disabled":
        monkeypatch.setenv("MNEMOSYNE_FEDERATION_HANDSHAKE", "0")
    else:
        broken.unlink()
        consolidator.conn.execute("UPDATE conflict_probe_pending SET created_at = 'later'")
        consolidator.conn.commit()
    assert consolidator.retry_pending_conflicts() == 1
    assert count(consolidator, "conflicts") == 1
    assert vc._REFUSALS == {}


def test_an_empty_fleet_is_walked_once(fleet):
    consolidator, walks = fleet
    consolidator.conn.close()
    Path(consolidator.db_path).unlink()
    # Nothing under the root ends in .db, and that is a complete answer.
    assert consolidator._enumerate_fleet_banks() == []
    assert len(walks) == 1


def test_another_threads_transaction_is_not_the_callers(fleet, monkeypatch):
    consolidator, _ = fleet
    seen = []
    monkeypatch.setattr(consolidator, "_drain_pending_conflicts",
                        lambda attempted, in_tx=False: seen.append(bool(vc._DRAINS)) or 0)
    holding, release = threading.Event(), threading.Event()

    def writer():
        with consolidator._serialized_write():
            holding.set()
            release.wait(0.5)

    thread = threading.Thread(target=writer)
    thread.start()
    assert holding.wait(5)
    consolidator.retry_pending_conflicts()
    release.set()
    thread.join(5)
    assert seen == [True]  # took the single-drain path, not the inline one


def test_requeued_pair_prunes_stale_refusal_while_preserving_active_cooldown(
    fleet, tmp_path, monkeypatch
):
    consolidator, _ = fleet
    now = [1000.0]
    monkeypatch.setattr(vc, "time", SimpleNamespace(monotonic=lambda: now[0], time=time.time))
    broken = tmp_path / "broken.db"
    broken.write_bytes(b"not a database" * 100)
    queue(consolidator, 0)
    queue(consolidator, 1)

    consolidator.retry_pending_conflicts()
    consolidator.retry_pending_conflicts()  # both pairs now waiting
    bank = os.path.realpath(consolidator.db_path)
    assert set(vc._REFUSALS) == {(bank, "a0", "b0", 0), (bank, "a1", "b1", 1)}

    broken.unlink()
    consolidator.conn.execute(
        "UPDATE conflict_probe_pending SET created_at = 'later' WHERE fact_a_id = 'a0'"
    )
    consolidator.conn.commit()

    assert consolidator.retry_pending_conflicts() == 1
    assert count(consolidator, "conflicts") == 1
    assert count(consolidator, "conflict_probe_pending") == 1
    assert set(vc._REFUSALS) == {(bank, "a1", "b1", 1)}


def test_empty_queue_drain_prunes_stale_refusals_for_this_bank_only(fleet):
    consolidator, _ = fleet
    bank = os.path.realpath(consolidator.db_path)
    other_bank = os.path.realpath(str(consolidator.db_path) + ".other")
    vc._REFUSALS[(bank, "a0", "b0", 0)] = (2, time.monotonic() + 60.0)
    vc._REFUSALS[(other_bank, "a0", "b0", 0)] = (2, time.monotonic() + 60.0)

    assert consolidator.retry_pending_conflicts() == 0
    assert set(vc._REFUSALS) == {(other_bank, "a0", "b0", 0)}


def test_forget_prunes_refusal_entries_and_preserves_other_pairs_and_rollback(
    tmp_path, monkeypatch
):
    for name in ("MNEMOSYNE_FLEET_ROOT", "MNEMOSYNE_HOME", "MNEMOSYNE_SHARED_DB_PATH",
                 "MNEMOSYNE_FEDERATION_HANDSHAKE", "MNEMOSYNE_FEDERATION_TOTAL_BUDGET_MS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MNEMOSYNE_NO_EMBEDDINGS", "1")
    monkeypatch.setattr(vc, "_REFUSALS", {})
    (tmp_path / "profiles").mkdir()
    db = tmp_path / "mnemosyne" / "data" / "mnemosyne.db"
    db.parent.mkdir(parents=True)
    broken = tmp_path / "broken.db"
    broken.write_bytes(b"not a database" * 100)

    beam = BeamMemory(session_id="s-forget", db_path=db)
    try:
        m0 = beam.remember("Alpha winter schedule")
        m1 = beam.remember("Beta winter schedule")
        ep = beam.consolidate_to_episodic("Gamma winter schedule", [])
        assert m0 and m1 and ep
        beam.conn.executemany(
            "INSERT INTO consolidated_facts (id, subject, predicate, object, sources_json, mention_count) "
            "VALUES (?, 's', 'p', ?, ?, 1)",
            [
                ("fa0", "o0", json.dumps([m0])),
                ("fb0", "o1", json.dumps(["keeper"])),
                ("fa1", "o2", json.dumps([m1])),
                ("fb1", "o3", json.dumps(["keeper"])),
                ("fa2", "o4", json.dumps([ep])),
                ("fb2", "o5", json.dumps(["keeper"])),
            ],
        )
        beam.conn.execute(beam.veracity_consolidator._PENDING_PAIR_TABLE_DDL)
        beam.conn.executemany(
            "INSERT INTO conflict_probe_pending VALUES (?, ?, 'contradiction', ?)",
            [("fa0", "fb0", 1.0), ("fa1", "fb1", 2.0), ("fa2", "fb2", 3.0)],
        )
        beam.conn.commit()

        beam.veracity_consolidator.retry_pending_conflicts()
        beam.veracity_consolidator.retry_pending_conflicts()
        bank = os.path.realpath(db)
        expected_all = {
            (bank, "fa0", "fb0", 1.0),
            (bank, "fa1", "fb1", 2.0),
            (bank, "fa2", "fb2", 3.0),
        }
        assert set(vc._REFUSALS) == expected_all

        # Rolled-back forget must NOT drop the active refusal entry.
        beam.conn.execute("BEGIN IMMEDIATE")
        assert beam.forget_working(m0) is True
        beam.conn.rollback()
        assert set(vc._REFUSALS) == expected_all

        # Committed working forget prunes only the forgotten pair (without needing a drain).
        assert beam.forget_working(m0) is True
        assert set(vc._REFUSALS) == {
            (bank, "fa1", "fb1", 2.0),
            (bank, "fa2", "fb2", 3.0),
        }

        # Committed episodic forget prunes its pair and preserves remaining active cooldowns.
        assert beam.forget_episodic(ep) is True
        assert set(vc._REFUSALS) == {(bank, "fa1", "fb1", 2.0)}
    finally:
        close_thread_connection(db, allow_main_thread=True)


@pytest.mark.parametrize("env_flip_before_join", [False, True], ids=["flip-after-join", "flip-before-join"])
def test_pinned_probe_joiner_still_probes_when_env_disables_mid_drain(
    fleet, tmp_path, monkeypatch, env_flip_before_join
):
    consolidator, _ = fleet
    # Seed a peer bank that already holds pair 1 so an unchecked write is observable.
    peer_db = tmp_path / "profiles" / "peer" / "mnemosyne" / "data" / "mnemosyne.db"
    peer_db.parent.mkdir(parents=True)
    peer = VeracityConsolidator(db_path=peer_db, federation_probe=False)
    peer.conn.execute(peer._PENDING_PAIR_TABLE_DDL)
    peer.conn.commit()
    queue(peer, 1)
    assert peer.retry_pending_conflicts() == 1
    peer.conn.close()

    queue(consolidator, 0)
    entered, release = threading.Event(), threading.Event()
    probed = []
    real_probe = federation_handshake.probe_fleet

    def slow_probe(pair, *args, **kwargs):
        probed.append(pair)
        if pair == ("a0", "b0"):
            entered.set()
            assert release.wait(10)
        return real_probe(pair, *args, **kwargs)

    monkeypatch.setattr(federation_handshake, "probe_fleet", slow_probe)
    results = []

    def owner_drain():
        owner = VeracityConsolidator(db_path=consolidator.db_path)  # federation_probe=None
        try:
            results.append(owner.retry_pending_conflicts())
            # Owner's own setting must remain None (not permanently mutated).
            assert owner._federation_probe is None
        finally:
            owner.conn.close()

    thread = threading.Thread(target=owner_drain)
    thread.start()
    assert entered.wait(10)

    queue(consolidator, 1)
    if env_flip_before_join:
        monkeypatch.setenv("MNEMOSYNE_FEDERATION_HANDSHAKE", "0")

    pinned = VeracityConsolidator(db_path=consolidator.db_path, federation_probe=True)
    try:
        assert pinned.retry_pending_conflicts() == 0
    finally:
        pinned.conn.close()

    if not env_flip_before_join:
        monkeypatch.setenv("MNEMOSYNE_FEDERATION_HANDSHAKE", "0")

    release.set()
    thread.join(20)

    assert results == [2]
    assert probed == [("a0", "b0"), ("a1", "b1")]
    assert count(consolidator, "conflict_probe_pending") == 0
    # Pair 1 must have federated to peer, NOT landed locally in conflicts.
    rows = consolidator.conn.execute("SELECT fact_a_id FROM conflicts ORDER BY id").fetchall()
    assert [r[0] for r in rows] == ["a0"]
    assert vc._DRAINS == {}

    # A subsequent dynamic drain while env is still disabled must NOT probe.
    probed.clear()
    queue(consolidator, 2)
    assert consolidator.retry_pending_conflicts() == 1
    assert probed == []


def test_duplicate_laden_bank_uses_index_not_scan_without_unique_pair_index(tmp_path):
    db_path = tmp_path / "legacy_dup.db"
    con = sqlite3.connect(str(db_path))
    con.execute(
        "CREATE TABLE conflicts ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT, "
        "fact_a_id TEXT NOT NULL, fact_b_id TEXT NOT NULL, "
        "conflict_type TEXT, resolution TEXT, resolved_at TEXT, "
        "created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)"
    )
    con.executemany(
        "INSERT INTO conflicts (fact_a_id, fact_b_id, conflict_type) VALUES (?, ?, ?)",
        [("cf_x", "cf_y", "contradiction"), ("cf_y", "cf_x", "contradiction")],
    )
    con.commit()
    con.close()

    # E8 refuses to add unique idx_conflicts_pair_norm over duplicates.
    report = migrate_conflict_pair_key(db_path)
    assert report["applied"] is False
    assert report["duplicate_pairs"] == ["cf_x/cf_y"]

    consolidator = VeracityConsolidator(db_path=db_path, federation_probe=False)
    try:
        # Unique index must remain absent so E8 semantics are unchanged.
        unique_idx = consolidator.conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='index' AND name='idx_conflicts_pair_norm'"
        ).fetchone()
        assert unique_idx is None

        # The drain's already-recorded lookup must use an INDEX SEARCH, not SCAN conflicts.
        plan_rows = consolidator.conn.execute(
            "EXPLAIN QUERY PLAN "
            "SELECT 1 FROM conflicts "
            "WHERE min(fact_a_id, fact_b_id) = min(?, ?) "
            "AND max(fact_a_id, fact_b_id) = max(?, ?) "
            "LIMIT 1",
            ("cf_x", "cf_y", "cf_x", "cf_y"),
        ).fetchall()
        plan_text = " ".join(str(row[-1]) for row in plan_rows)
        assert "SEARCH conflicts USING" in plan_text, plan_text
        assert "SCAN conflicts" not in plan_text, plan_text

        # Resolution UPDATE and federation probe SELECT also use the index.
        update_plan = " ".join(
            str(row[-1]) for row in consolidator.conn.execute(
                "EXPLAIN QUERY PLAN "
                "UPDATE conflicts SET resolution = ?, resolved_at = ? "
                "WHERE resolution IS NULL "
                "AND min(fact_a_id, fact_b_id) = min(?, ?) "
                "AND max(fact_a_id, fact_b_id) = max(?, ?)",
                ("r", "t", "cf_x", "cf_y", "cf_x", "cf_y"),
            ).fetchall()
        )
        assert "SEARCH conflicts USING" in update_plan, update_plan
        assert "SCAN conflicts" not in update_plan, update_plan
    finally:
        consolidator.conn.close()

    # E8 still reports the blocking duplicates honestly.
    report_after = migrate_conflict_pair_key(db_path)
    assert report_after["applied"] is False
    assert report_after["duplicate_pairs"] == ["cf_x/cf_y"]


def test_clean_legacy_bank_gets_lookup_index_then_e8_upgrades_to_unique(tmp_path):
    db_path = tmp_path / "legacy_clean.db"
    con = sqlite3.connect(str(db_path))
    con.execute(
        "CREATE TABLE conflicts ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT, "
        "fact_a_id TEXT NOT NULL, fact_b_id TEXT NOT NULL, "
        "conflict_type TEXT, resolution TEXT, resolved_at TEXT, "
        "created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)"
    )
    con.execute(
        "INSERT INTO conflicts (fact_a_id, fact_b_id, conflict_type) "
        "VALUES ('cf_a', 'cf_b', 'contradiction')"
    )
    con.commit()
    con.close()

    consolidator = VeracityConsolidator(db_path=db_path, federation_probe=False)
    try:
        plan_text = " ".join(
            str(row[-1]) for row in consolidator.conn.execute(
                "EXPLAIN QUERY PLAN "
                "SELECT 1 FROM conflicts "
                "WHERE min(fact_a_id, fact_b_id) = min(?, ?) "
                "AND max(fact_a_id, fact_b_id) = max(?, ?) LIMIT 1",
                ("cf_a", "cf_b", "cf_a", "cf_b"),
            ).fetchall()
        )
        assert "SEARCH conflicts USING" in plan_text, plan_text
    finally:
        consolidator.conn.close()

    report = migrate_conflict_pair_key(db_path)
    assert report["applied"] is True
    assert report["index_added"] is True

    con = sqlite3.connect(str(db_path))
    try:
        indexes = {
            r[0] for r in con.execute(
                "SELECT name FROM sqlite_master WHERE type='index' AND tbl_name='conflicts'"
            ).fetchall()
        }
        assert "idx_conflicts_pair_norm" in indexes
        assert "idx_conflicts_pair_lookup" not in indexes
    finally:
        con.close()


def test_inline_drain_slow_walk_is_charged_to_probe_budget_and_refuses(fleet, monkeypatch):
    consolidator, walks = fleet
    counted = fleet_census.discover_banks
    monkeypatch.setattr(
        fleet_census, "discover_banks",
        lambda root: time.sleep(0.3) or counted(root),
    )
    probe_calls = []
    real_probe = federation_handshake.probe_fleet

    def spy_probe(*args, **kwargs):
        probe_calls.append((args, kwargs))
        return real_probe(*args, **kwargs)

    monkeypatch.setattr(federation_handshake, "probe_fleet", spy_probe)
    monkeypatch.setenv("MNEMOSYNE_FEDERATION_TOTAL_BUDGET_MS", "200")
    queue(consolidator, 0)
    queue(consolidator, 1)

    consolidator.conn.execute("BEGIN IMMEDIATE")
    try:
        assert consolidator.retry_pending_conflicts() == 0
        assert count(consolidator, "conflicts") == 0
        assert count(consolidator, "conflict_probe_pending") == 2
        assert len(walks) == 1
        assert probe_calls == []
        audits = consolidator.conn.execute(
            "SELECT action, metadata_json FROM memory_audit_events ORDER BY event_id"
        ).fetchall()
        assert [row[0] for row in audits] == ["federation_probe_failed", "federation_probe"]
        assert json.loads(audits[0][1])["error_class"] == "total_budget_exceeded"
        assert json.loads(audits[1][1])["refused"] is True
    finally:
        consolidator.conn.rollback()


def test_inline_drain_partial_walk_reduces_remaining_probe_budget(fleet, tmp_path, monkeypatch):
    consolidator, _ = fleet
    peer_db = tmp_path / "profiles" / "peer" / "mnemosyne" / "data" / "mnemosyne.db"
    peer_db.parent.mkdir(parents=True)
    peer = VeracityConsolidator(db_path=peer_db, federation_probe=False)
    peer.conn.close()

    counted = fleet_census.discover_banks
    monkeypatch.setattr(
        fleet_census, "discover_banks",
        lambda root: time.sleep(0.12) or counted(root),
    )
    seen_budgets = []
    real_probe = federation_handshake.probe_fleet
    real_probe_one = federation_handshake._probe_one

    def spy_probe(*args, **kwargs):
        seen_budgets.append(kwargs.get("total_budget_s"))
        return real_probe(*args, **kwargs)

    def slow_probe_one(*args, **kwargs):
        time.sleep(0.12)  # < 200ms alone, but > ~80ms remaining after the 120ms walk
        return real_probe_one(*args, **kwargs)

    monkeypatch.setattr(federation_handshake, "probe_fleet", spy_probe)
    monkeypatch.setattr(federation_handshake, "_probe_one", slow_probe_one)
    monkeypatch.setenv("MNEMOSYNE_FEDERATION_TOTAL_BUDGET_MS", "200")
    queue(consolidator, 0)

    consolidator.conn.execute("BEGIN IMMEDIATE")
    try:
        assert consolidator.retry_pending_conflicts() == 0
        assert count(consolidator, "conflicts") == 0
        assert count(consolidator, "conflict_probe_pending") == 1
        assert len(seen_budgets) == 1
        assert seen_budgets[0] is not None and 0 < seen_budgets[0] < 0.12
    finally:
        consolidator.conn.rollback()


def test_pinned_probe_joiner_protects_pair_already_loaded_in_pass_one(
    fleet, tmp_path, monkeypatch
):
    """Even when the owner's first pass already read the pinned caller's pair,
    disabling the env mid-pass must not settle that pair unchecked."""
    consolidator, _ = fleet
    peer_db = tmp_path / "profiles" / "peer" / "mnemosyne" / "data" / "mnemosyne.db"
    peer_db.parent.mkdir(parents=True)
    peer = VeracityConsolidator(db_path=peer_db, federation_probe=False)
    peer.conn.execute(peer._PENDING_PAIR_TABLE_DDL)
    peer.conn.commit()
    queue(peer, 1)
    assert peer.retry_pending_conflicts() == 1
    peer.conn.close()

    # Both pairs are already committed before owner starts pass 1.
    queue(consolidator, 0)
    queue(consolidator, 1)
    entered, release = threading.Event(), threading.Event()
    probed = []
    real_probe = federation_handshake.probe_fleet

    def slow_probe(pair, *args, **kwargs):
        probed.append(pair)
        if pair == ("a0", "b0"):
            entered.set()
            assert release.wait(10)
        return real_probe(pair, *args, **kwargs)

    monkeypatch.setattr(federation_handshake, "probe_fleet", slow_probe)
    results = []

    def owner_drain():
        owner = VeracityConsolidator(db_path=consolidator.db_path)
        try:
            results.append(owner.retry_pending_conflicts())
        finally:
            owner.conn.close()

    thread = threading.Thread(target=owner_drain)
    thread.start()
    assert entered.wait(10)

    pinned = VeracityConsolidator(db_path=consolidator.db_path, federation_probe=True)
    try:
        assert pinned.retry_pending_conflicts() == 0
    finally:
        pinned.conn.close()
    monkeypatch.setenv("MNEMOSYNE_FEDERATION_HANDSHAKE", "0")

    release.set()
    thread.join(20)

    assert results == [2]
    assert probed == [("a0", "b0"), ("a1", "b1")]
    rows = consolidator.conn.execute("SELECT fact_a_id FROM conflicts ORDER BY id").fetchall()
    assert [r[0] for r in rows] == ["a0"]
    assert vc._DRAINS == {}


def test_fresh_bank_and_divergent_legacy_schemas_handle_lookup_index_safely(tmp_path):
    # 1. Fresh bank keeps only the unique index, even after re-running _init_tables.
    fresh = tmp_path / "fresh.db"
    cons = VeracityConsolidator(db_path=fresh, federation_probe=False)
    try:
        cons._init_tables()
        indexes = {
            r[0] for r in cons.conn.execute(
                "SELECT name FROM sqlite_master WHERE type='index' AND tbl_name='conflicts'"
            ).fetchall()
        }
        assert "idx_conflicts_pair_norm" in indexes
        assert "idx_conflicts_pair_lookup" not in indexes
    finally:
        cons.conn.close()

    # 2. Divergent legacy table without fact_a_id/fact_b_id still opens cleanly.
    weird = tmp_path / "weird.db"
    con = sqlite3.connect(str(weird))
    con.execute("CREATE TABLE conflicts (id INTEGER PRIMARY KEY, note TEXT)")
    con.commit()
    con.close()
    cons_weird = VeracityConsolidator(db_path=weird, federation_probe=False)
    cons_weird.conn.close()

    # 3. Wrong-definition idx_conflicts_pair_norm still gets lookup index without
    #    mutating the mismatched index (E8 still catches the mismatch).
    mismatched = tmp_path / "mismatched.db"
    con = sqlite3.connect(str(mismatched))
    con.execute(
        "CREATE TABLE conflicts (id INTEGER PRIMARY KEY, "
        "fact_a_id TEXT NOT NULL, fact_b_id TEXT NOT NULL, conflict_type TEXT)"
    )
    con.execute("CREATE INDEX idx_conflicts_pair_norm ON conflicts (fact_a_id, fact_b_id)")
    con.commit()
    con.close()
    cons_mis = VeracityConsolidator(db_path=mismatched, federation_probe=False)
    try:
        plan_text = " ".join(
            str(r[-1]) for r in cons_mis.conn.execute(
                "EXPLAIN QUERY PLAN SELECT 1 FROM conflicts "
                "WHERE min(fact_a_id, fact_b_id) = min(?, ?) "
                "AND max(fact_a_id, fact_b_id) = max(?, ?) LIMIT 1",
                ("a", "b", "a", "b"),
            ).fetchall()
        )
        assert "SEARCH conflicts USING" in plan_text, plan_text
        assert "idx_conflicts_pair_lookup" in plan_text, plan_text
    finally:
        cons_mis.conn.close()


def test_inline_drain_within_budget_or_unbounded_or_disabled_settles(fleet, monkeypatch):
    consolidator, walks = fleet
    # 1. Within budget: fast walk + fast probe settles cleanly inside BEGIN IMMEDIATE.
    monkeypatch.setenv("MNEMOSYNE_FEDERATION_TOTAL_BUDGET_MS", "2000")
    queue(consolidator, 0)
    consolidator.conn.execute("BEGIN IMMEDIATE")
    try:
        assert consolidator.retry_pending_conflicts() == 1
        assert count(consolidator, "conflicts") == 1
    finally:
        consolidator.conn.rollback()

    # 2. Explicitly unbounded budget (0): slow walk still settles inline.
    counted = fleet_census.discover_banks
    monkeypatch.setattr(
        fleet_census, "discover_banks",
        lambda root: time.sleep(0.12) or counted(root),
    )
    monkeypatch.setenv("MNEMOSYNE_FEDERATION_TOTAL_BUDGET_MS", "0")
    consolidator.conn.execute("BEGIN IMMEDIATE")
    try:
        assert consolidator.retry_pending_conflicts() == 1
        assert count(consolidator, "conflicts") == 1
    finally:
        consolidator.conn.rollback()

    # 3. Disabled handshake: does not walk and settles inline even with invalid budget.
    walks_before = len(walks)
    monkeypatch.setenv("MNEMOSYNE_FEDERATION_HANDSHAKE", "0")
    monkeypatch.setenv("MNEMOSYNE_FEDERATION_TOTAL_BUDGET_MS", "not-a-number")
    consolidator.conn.execute("BEGIN IMMEDIATE")
    try:
        assert consolidator.retry_pending_conflicts() == 1
        assert len(walks) == walks_before
    finally:
        consolidator.conn.rollback()

    # 4. Enabled handshake with invalid budget fails closed without raising.
    monkeypatch.delenv("MNEMOSYNE_FEDERATION_HANDSHAKE", raising=False)
    monkeypatch.setenv("MNEMOSYNE_FEDERATION_TOTAL_BUDGET_MS", "not-a-number")
    consolidator.conn.execute("BEGIN IMMEDIATE")
    try:
        assert consolidator.retry_pending_conflicts() == 0
        assert count(consolidator, "conflicts") == 0
        assert count(consolidator, "conflict_probe_pending") == 1
    finally:
        consolidator.conn.rollback()


@pytest.mark.parametrize(
    ("setup_sql", "expected_custom_names"),
    [
        (
            "CREATE INDEX idx_conflicts_pair_lookup ON conflicts (conflict_type)",
            {"idx_conflicts_pair_lookup"},
        ),
        (
            "CREATE TABLE other_table (note TEXT); "
            "CREATE INDEX idx_conflicts_pair_lookup ON other_table (note)",
            {"idx_conflicts_pair_lookup"},
        ),
        (
            "CREATE INDEX idx_conflicts_pair_lookup ON conflicts (conflict_type); "
            "CREATE INDEX idx_conflicts_pair_lookup_mnemosyne ON conflicts (resolution)",
            {"idx_conflicts_pair_lookup", "idx_conflicts_pair_lookup_mnemosyne"},
        ),
    ],
)
def test_incompatible_lookup_index_name_is_preserved_and_fallback_name_used(
    tmp_path, setup_sql, expected_custom_names
):
    db_path = tmp_path / "occupied_lookup.db"
    con = sqlite3.connect(str(db_path))
    try:
        con.execute(
            "CREATE TABLE conflicts ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, "
            "fact_a_id TEXT NOT NULL, fact_b_id TEXT NOT NULL, "
            "conflict_type TEXT, resolution TEXT, resolved_at TEXT, "
            "created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)"
        )
        con.execute(
            "INSERT INTO conflicts (fact_a_id, fact_b_id, conflict_type) "
            "VALUES ('cf_a', 'cf_b', 'contradiction')"
        )
        con.executescript(setup_sql)
        before_custom = {
            name: (tbl, sql)
            for name, tbl, sql in con.execute(
                "SELECT name, tbl_name, sql FROM sqlite_master WHERE type='index'"
            ).fetchall()
            if name in expected_custom_names
        }
    finally:
        con.close()

    cons = VeracityConsolidator(db_path=db_path, federation_probe=False)
    try:
        # Idempotent on repeated _init_tables calls.
        cons._init_tables()
        after_custom = {
            name: (tbl, sql)
            for name, tbl, sql in cons.conn.execute(
                "SELECT name, tbl_name, sql FROM sqlite_master WHERE type='index'"
            ).fetchall()
            if name in expected_custom_names
        }
        assert after_custom == before_custom

        # Pair lookups must use an expression index SEARCH, not SCAN conflicts.
        plan_text = " ".join(
            str(r[-1])
            for r in cons.conn.execute(
                "EXPLAIN QUERY PLAN "
                "SELECT 1 FROM conflicts "
                "WHERE min(fact_a_id, fact_b_id) = min(?, ?) "
                "AND max(fact_a_id, fact_b_id) = max(?, ?) LIMIT 1",
                ("cf_a", "cf_b", "cf_a", "cf_b"),
            ).fetchall()
        )
        assert "SEARCH conflicts USING" in plan_text, plan_text
        assert "SCAN conflicts" not in plan_text, plan_text

        all_fallback_indexes = [
            name
            for (name,) in cons.conn.execute(
                "SELECT name FROM sqlite_master "
                "WHERE type='index' AND tbl_name='conflicts' "
                "AND name NOT IN ('idx_conflicts_pair_norm')"
            ).fetchall()
            if name not in expected_custom_names
        ]
        assert len(all_fallback_indexes) == 1
        fallback_name = all_fallback_indexes[0]
    finally:
        cons.conn.close()

    # Upgrading with E8 creates idx_conflicts_pair_norm, retires our fallback
    # lookup index, and preserves every incompatible custom user index.
    report = migrate_conflict_pair_key(db_path)
    assert report["applied"] is True
    assert report["index_added"] is True

    con = sqlite3.connect(str(db_path))
    try:
        remaining = {
            name: (tbl, sql)
            for name, tbl, sql in con.execute(
                "SELECT name, tbl_name, sql FROM sqlite_master WHERE type='index'"
            ).fetchall()
        }
    finally:
        con.close()
    assert "idx_conflicts_pair_norm" in remaining
    assert fallback_name not in remaining
    for name, expected in before_custom.items():
        assert remaining[name] == expected


def test_lookup_index_operational_error_warns_and_keeps_beam_consolidator_draining(
    tmp_path, monkeypatch, caplog
):
    """A transient sqlite3.OperationalError during lookup-index creation logs a
    warning without aborting BeamMemory's consolidator initialization or
    preventing pending conflict drains."""
    monkeypatch.setenv("MNEMOSYNE_FEDERATION_HANDSHAKE", "0")
    db_path = tmp_path / "legacy_beam.db"

    # Seed a legacy bank with a pre-existing conflicts table (no unique index)
    # and a queued pending conflict pair ready to drain.
    seed = VeracityConsolidator(db_path=db_path, federation_probe=False)
    try:
        seed.conn.execute("DROP INDEX IF EXISTS idx_conflicts_pair_norm")
        seed.conn.execute(seed._PENDING_PAIR_TABLE_DDL)
        seed.conn.commit()
        queue(seed, 0)
    finally:
        seed.conn.close()

    real_ensure = VeracityConsolidator._ensure_conflicts_lookup_index

    class _DiskFullIndexCursor:
        def __init__(self, inner):
            self._inner = inner

        def execute(self, sql, *args, **kwargs):
            if sql.lstrip().upper().startswith("CREATE INDEX"):
                raise sqlite3.OperationalError("database or disk is full")
            return self._inner.execute(sql, *args, **kwargs)

    monkeypatch.setattr(
        VeracityConsolidator,
        "_ensure_conflicts_lookup_index",
        staticmethod(lambda cursor: real_ensure(_DiskFullIndexCursor(cursor))),
    )

    caplog.set_level(logging.WARNING, logger="mnemosyne.core.veracity_consolidation")
    beam = BeamMemory(session_id="test", db_path=db_path)
    try:
        assert beam.veracity_consolidator is not None
        assert any(
            rec.levelno == logging.WARNING and "database or disk is full" in rec.getMessage()
            for rec in caplog.records
        ), [rec.getMessage() for rec in caplog.records]

        assert beam.veracity_consolidator.retry_pending_conflicts() == 1
        assert count(beam.veracity_consolidator, "conflicts") == 1
        assert count(beam.veracity_consolidator, "conflict_probe_pending") == 0
    finally:
        close_thread_connection(db_path)

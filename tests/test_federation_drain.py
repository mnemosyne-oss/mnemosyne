"""A drain of the pending conflict pairs walks the fleet once, not once per pair."""
import json
import os
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from mnemosyne.core import federation_handshake, fleet_census
from mnemosyne.core import veracity_consolidation as vc
from mnemosyne.core.veracity_consolidation import VeracityConsolidator


@pytest.fixture
def fleet(tmp_path, monkeypatch):
    for name in ("MNEMOSYNE_FLEET_ROOT", "MNEMOSYNE_FLEET_EXCLUDE",
                 "MNEMOSYNE_HOME", "MNEMOSYNE_SHARED_DB_PATH",
                 "MNEMOSYNE_FEDERATION_HANDSHAKE", "MNEMOSYNE_FEDERATION_TOTAL_BUDGET_MS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(vc, "_REFUSALS", {})
    (tmp_path / "profiles").mkdir()
    db = tmp_path / "mnemosyne" / "data" / "mnemosyne.db"
    db.parent.mkdir(parents=True)
    walks = []
    real = fleet_census.discover_banks

    def counted(root, **kwargs):
        walks.append(root)
        return real(root, **kwargs)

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


def test_drain_audits_applied_exclusions_for_each_pair(fleet, tmp_path, monkeypatch):
    consolidator, walks = fleet
    excluded = tmp_path / "profiles" / "browser"
    excluded.mkdir()
    (excluded / "broken.db").write_bytes(b"not a database" * 100)
    relative = excluded.relative_to(tmp_path).as_posix()
    monkeypatch.setenv("MNEMOSYNE_FLEET_EXCLUDE", os.pathsep.join((relative, "missing")))
    queue(consolidator, 0)
    queue(consolidator, 1)

    assert consolidator.retry_pending_conflicts() == 2
    assert len(walks) == 1
    assert count(consolidator, "conflicts") == 2
    rows = consolidator.conn.execute(
        "SELECT metadata_json FROM memory_audit_events WHERE action = 'federation_probe' "
        "ORDER BY event_id"
    )
    metadata = [json.loads(row[0]) for row in rows]
    assert [row["pair"] for row in metadata] == [["a0", "b0"], ["a1", "b1"]]
    assert [row["excluded_dirs"] for row in metadata] == [[relative], [relative]]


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
                        lambda root, **kw: time.sleep(0.3) or counted(root, **kw))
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


def _missing_root(root, **kwargs):
    root.rename(root.with_name(root.name + "-gone"))
    return []


@pytest.mark.parametrize("walk", [_missing_root, lambda root, **kw: (_ for _ in ()).throw(ValueError("x"))],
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
        return vc._DrainFleetScope([], [])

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


def test_an_empty_fleet_is_walked_once(fleet):
    consolidator, walks = fleet
    consolidator.conn.close()
    Path(consolidator.db_path).unlink()
    # Nothing under the root ends in .db, and that is a complete answer.
    assert consolidator._enumerate_fleet_banks() == vc._DrainFleetScope([], [])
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


@pytest.mark.parametrize("gone", ["deleted", "replaced"])
def test_a_wait_is_forgotten_with_its_queue_row(fleet, tmp_path, gone):
    consolidator, _ = fleet
    (tmp_path / "broken.db").write_bytes(b"not a database" * 100)
    queue(consolidator, 0)
    consolidator.retry_pending_conflicts()
    old = set(vc._REFUSALS)
    assert len(old) == 1
    if gone == "deleted":
        consolidator.conn.execute("DELETE FROM conflict_probe_pending")
    else:
        consolidator.conn.execute("UPDATE conflict_probe_pending SET created_at = 7")
    consolidator.conn.commit()
    consolidator.retry_pending_conflicts()
    assert not old & set(vc._REFUSALS)


def test_a_drain_keeps_the_waits_of_other_banks(fleet):
    consolidator, _ = fleet
    other = ("/elsewhere.db", "a", "b", 1.0)
    vc._REFUSALS[other] = (2, time.monotonic() + 60)
    consolidator.retry_pending_conflicts()
    assert other in vc._REFUSALS


def test_a_pinned_caller_does_not_join_an_env_configured_drain(fleet, monkeypatch):
    consolidator, _ = fleet
    env_key = (os.path.realpath(consolidator.db_path), True)
    monkeypatch.setitem(vc._DRAINS, env_key, False)
    queue(consolidator, 0)
    pinned = VeracityConsolidator(db_path=consolidator.db_path, federation_probe=True)
    try:
        assert pinned.retry_pending_conflicts() == 1
    finally:
        pinned.conn.close()
    assert vc._DRAINS == {env_key: False}


def test_an_env_configured_caller_joins_a_pinned_on_drain(fleet, monkeypatch):
    consolidator, _ = fleet
    pinned_key = (os.path.realpath(consolidator.db_path), True, "pinned")
    monkeypatch.setitem(vc._DRAINS, pinned_key, False)
    queue(consolidator, 0)
    assert consolidator.retry_pending_conflicts() == 0
    assert vc._DRAINS == {pinned_key: True}  # one more pass, by the pinned owner


def pair_lookup_plan(consolidator):
    return " ".join(r[3] for r in consolidator.conn.execute(
        "EXPLAIN QUERY PLAN SELECT 1 FROM conflicts "
        "WHERE min(fact_a_id, fact_b_id) = min(?, ?) "
        "AND max(fact_a_id, fact_b_id) = max(?, ?)", ("a", "b", "a", "b")))


def pair_indexes(consolidator):
    return sorted(r[1] for r in consolidator.conn.execute("PRAGMA index_list(conflicts)"))


def test_a_bank_without_the_unique_index_gets_a_lookup_index(fleet):
    consolidator, _ = fleet
    consolidator.conn.execute("DROP INDEX idx_conflicts_pair_norm")
    consolidator.conn.execute(
        "INSERT INTO conflicts (fact_a_id, fact_b_id) VALUES ('x', 'y'), ('y', 'x')")
    consolidator.conn.commit()
    queue(consolidator, 0)
    rows = "SELECT fact_a_id, fact_b_id FROM conflicts ORDER BY id"
    before = [tuple(r) for r in consolidator.conn.execute(rows)]
    assert consolidator.retry_pending_conflicts() == 1
    assert [tuple(r) for r in consolidator.conn.execute(rows)] == before + [("a0", "b0")]
    assert count(consolidator, "conflict_probe_pending") == 0
    assert pair_indexes(consolidator) == ["idx_conflicts_pair_lookup"]
    assert "idx_conflicts_pair_lookup" in pair_lookup_plan(consolidator)


def test_a_bank_with_the_unique_index_gets_no_second_one(fleet):
    consolidator, _ = fleet
    queue(consolidator, 0)
    assert consolidator.retry_pending_conflicts() == 1
    assert pair_indexes(consolidator) == ["idx_conflicts_pair_norm"]


def test_an_uncommitted_delete_on_the_connection_keeps_the_wait(fleet, tmp_path):
    consolidator, _ = fleet
    (tmp_path / "broken.db").write_bytes(b"not a database" * 100)
    queue(consolidator, 0)
    consolidator.retry_pending_conflicts()
    waits = dict(vc._REFUSALS)
    consolidator.conn.execute("DELETE FROM conflict_probe_pending")
    # A drain that judged the connection idle before another writer began.
    consolidator._drain_pending_conflicts(set(), False)
    consolidator.conn.rollback()
    assert vc._REFUSALS == waits

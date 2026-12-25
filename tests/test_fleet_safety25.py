"""Fleet safety regressions through ``discover_banks`` and ``probe_fleet``.

Every bank is synthetic and lives under ``tmp_path``. The contract pinned here:
the probed set is exactly the live peers, it is recomputed on every call, and a
peer that cannot be read refuses the insert instead of vanishing from the set.
"""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path

import pytest

from mnemosyne.core import federation_handshake as fh
from mnemosyne.core import fleet_census

PAIR = ("cf_safety_b", "cf_safety_a")


@pytest.fixture(autouse=True)
def hermetic_env(monkeypatch):
    """Keep ambient fleet configuration out of the synthetic fleets."""
    for name in (
        fleet_census.FLEET_ROOT_ENV,
        "MNEMOSYNE_SHARED_DB_PATH",
        "MNEMOSYNE_HOME",
        fh.HANDSHAKE_ENV,
        fh.PROBE_TIMEOUT_ENV,
        fh.TOTAL_BUDGET_ENV,
    ):
        monkeypatch.delenv(name, raising=False)


def _make_bank(path: Path, pairs=()) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    try:
        conn.execute(
            "CREATE TABLE conflicts ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, "
            "fact_a_id TEXT NOT NULL, fact_b_id TEXT NOT NULL, "
            "conflict_type TEXT, resolution TEXT, resolved_at TEXT, "
            "created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)"
        )
        conn.executemany(
            "INSERT INTO conflicts (fact_a_id, fact_b_id) VALUES (?, ?)", pairs
        )
        conn.commit()
    finally:
        conn.close()
    return path


def _profile(fleet: Path, name: str) -> Path:
    return fleet / "profiles" / name / "mnemosyne" / "data" / "mnemosyne.db"


def _probe(fleet: Path, home: Path, **kwargs) -> fh.HandshakeDecision:
    # An unbounded total keeps slow CI machines from changing which guard
    # fires; the no-op sleep removes the retry backoff.
    kwargs.setdefault("total_budget_s", 0)
    return fh.probe_fleet(
        PAIR, home, fleet_root=fleet, sleep=lambda _seconds: None, **kwargs
    )


def test_incomplete_scan_never_authorizes_write(tmp_path, monkeypatch):
    home = _make_bank(tmp_path / "home.db")
    blocked = tmp_path / "blocked"
    _make_bank(blocked / "peer.db", [PAIR])
    real_scandir = os.scandir

    def scandir(path="."):
        if not isinstance(path, int) and Path(path) == blocked:
            raise PermissionError("unreadable")
        return real_scandir(path)

    monkeypatch.setattr(os, "scandir", scandir)
    decision = _probe(tmp_path, home)
    assert decision.refused and not decision.probes_run
    assert [f["error_class"] for f in decision.failed] == ["scope_error"]


def test_vanished_unknown_entry_refuses_before_probing(tmp_path, monkeypatch):
    """DT_UNKNOWN predicates hide ENOENT, but a no-follow stat reports it."""
    from contextlib import nullcontext
    from unittest.mock import Mock

    home = _make_bank(tmp_path / "home.db")
    stale = tmp_path / "peer"
    _make_bank(stale / "holder.db", [PAIR])
    with os.scandir(tmp_path) as entries:
        listed = [entry for entry in entries if entry.name == home.name]
    stale.rename(tmp_path / "renamed")
    vanished = Mock(spec=os.DirEntry)
    vanished.name, vanished.path = stale.name, str(stale)
    vanished.is_dir.return_value = vanished.is_file.return_value = False
    vanished.is_symlink.return_value = False
    vanished.stat.side_effect = lambda **kwargs: os.stat(stale, **kwargs)

    real_scandir = os.scandir

    def scandir(path="."):
        if not isinstance(path, int) and Path(path) == tmp_path:
            return nullcontext([*listed, vanished])
        return real_scandir(path)

    monkeypatch.setattr(os, "scandir", scandir)
    assert fleet_census.discover_banks(tmp_path) == [home]
    with pytest.raises(FileNotFoundError):
        fleet_census.discover_banks(tmp_path, strict=True)
    vanished.stat.assert_called_once_with(follow_symlinks=False)
    decision = _probe(tmp_path, home)
    assert decision.refused and not decision.probes_run
    assert [f["error_class"] for f in decision.failed] == ["scope_error"]


def _paths(*banks: Path) -> list:
    return sorted(str(bank.resolve()) for bank in banks)


def _assert_healthy(decision: fh.HandshakeDecision, *peers: Path) -> None:
    # Sorted lists, not sets: a peer probed twice must fail too.
    assert sorted(decision.probed_banks) == _paths(*peers)
    assert decision.probes_run == len(peers)
    assert decision.failed == []
    assert decision.chain == []
    assert decision.proceed is True


def _assert_refused_for(decision: fh.HandshakeDecision, bank: Path) -> None:
    assert decision.refused is True
    assert decision.proceed is False
    assert decision.federated_to is None
    assert [f["probe_target"] for f in decision.failed] == _paths(bank)


@pytest.fixture
def fleet(tmp_path) -> Path:
    root = tmp_path / "fleet"
    _make_bank(_profile(root, "home"))
    _make_bank(_profile(root, "peer"))
    return root


def test_peer_set_is_exact(fleet):
    home, peer = _profile(fleet, "home"), _profile(fleet, "peer")
    data = fleet / "mnemosyne" / "data"
    root_bank = _make_bank(data / "mnemosyne.db")
    shared = _make_bank(data / "shared" / "mnemosyne.db")
    named = _make_bank(data / "banks" / "work" / "mnemosyne.db")
    # Out of scope: pruned directory, empty file, wrong suffix.
    _make_bank(fleet / "cache" / "old" / "mnemosyne.db", [PAIR])
    (data / "empty.db").touch()
    (data / "notes.txt").write_text("not a bank", encoding="utf-8")
    # A candidate by suffix, but not a bank: it has no conflicts table.
    unrelated = data / "unrelated.db"
    conn = sqlite3.connect(str(unrelated))
    try:
        conn.execute("CREATE TABLE other (id INTEGER)")
        conn.commit()
    finally:
        conn.close()

    assert sorted(fleet_census.discover_banks(fleet)) == sorted(
        [home, peer, root_bank, shared, named, unrelated]
    )
    _assert_healthy(_probe(fleet, home), peer, root_bank, shared, named)


@pytest.mark.parametrize(
    "relative",
    [
        "profiles/test/mnemosyne/data/mnemosyne.db",
        "profiles/tests/mnemosyne/data/mnemosyne.db",
        "profiles/snapshot/mnemosyne/data/mnemosyne.db",
        "profiles/snapshots/mnemosyne/data/mnemosyne.db",
        "profiles/backup/mnemosyne/data/mnemosyne.db",
        "mnemosyne/data/banks/test/mnemosyne.db",
        "mnemosyne/data/banks/snapshot/mnemosyne.db",
        "state-snapshots/complete/mnemosyne.db",
    ],
)
def test_legitimate_names_are_probed_and_block_a_duplicate(fleet, relative):
    """A name that merely looks disposable must not hide a holder."""
    holder = _make_bank(fleet / relative, [PAIR])

    assert holder in fleet_census.discover_banks(fleet)
    decision = _probe(fleet, _profile(fleet, "home"))

    assert sorted(decision.probed_banks) == _paths(_profile(fleet, "peer"), holder)
    assert [entry["bank_path"] for entry in decision.chain] == _paths(holder)
    assert decision.failed == []
    assert decision.proceed is False


def test_added_peer_is_seen_on_the_next_invocation(fleet):
    home, peer = _profile(fleet, "home"), _profile(fleet, "peer")
    _assert_healthy(_probe(fleet, home), peer)

    added = _make_bank(_profile(fleet, "added"), [PAIR])
    decision = _probe(fleet, home)

    assert sorted(fleet_census.discover_banks(fleet)) == sorted([home, peer, added])
    assert sorted(decision.probed_banks) == _paths(peer, added)
    assert [entry["bank_path"] for entry in decision.chain] == _paths(added)
    assert decision.proceed is False


def test_directory_symlink_cycle_terminates_without_duplicate_peers(fleet):
    home, peer = _profile(fleet, "home"), _profile(fleet, "peer")
    try:
        (fleet / "profiles" / "cycle").symlink_to(fleet, target_is_directory=True)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"symlinks unavailable: {exc}")

    assert sorted(fleet_census.discover_banks(fleet)) == sorted([home, peer])
    _assert_healthy(_probe(fleet, home), peer)


def test_unreadable_peer_refuses_and_each_call_checks_afresh(fleet):
    """Neither a healthy nor a failed result may carry over to the next call."""
    home, peer = _profile(fleet, "home"), _profile(fleet, "peer")
    _assert_healthy(_probe(fleet, home), peer)
    healthy_bytes = peer.read_bytes()

    peer.write_bytes(b"this is not a sqlite database\n" * 40)
    assert peer in fleet_census.discover_banks(fleet)
    _assert_refused_for(_probe(fleet, home), peer)

    peer.write_bytes(healthy_bytes)
    _assert_healthy(_probe(fleet, home), peer)


def test_locked_peer_refuses_until_the_lock_is_released(fleet):
    home, peer = _profile(fleet, "home"), _profile(fleet, "peer")
    locker = sqlite3.connect(str(peer), isolation_level=None)
    try:
        locker.execute("BEGIN EXCLUSIVE")
        _assert_refused_for(_probe(fleet, home, per_probe_timeout_s=0.01), peer)
        locker.execute("ROLLBACK")
    finally:
        locker.close()

    _assert_healthy(_probe(fleet, home), peer)


def test_query_timeout_refuses(fleet, monkeypatch):
    """A probe that outruns its budget is a failure, not an empty result."""
    home = _profile(fleet, "home")
    # Enough rows for SQLite to reach its progress handler during the scan.
    slow = _make_bank(
        _profile(fleet, "slow"), [(f"a{i}", f"b{i}") for i in range(5000)]
    )
    _profile(fleet, "peer").unlink()

    ticks = iter(range(1_000_000))
    # Each reading is one second later, so the first in-query check is late.
    monkeypatch.setattr(fh.time, "monotonic", lambda: float(next(ticks)))
    decision = _probe(fleet, home, per_probe_timeout_s=0.25)

    _assert_refused_for(decision, slow)
    assert decision.failed[0]["error_class"] == "timeout"

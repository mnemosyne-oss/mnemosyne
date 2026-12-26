"""Black-box tests: one systemic federation refusal defers the whole sweep.

These drive the real ``BeamMemory.sleep_all_sessions`` against a synthetic
fleet under ``tmp_path``. Only ``probe_fleet`` (the peer boundary) is replaced;
the sleep, queue, audit and settlement code all run for real.

A refusal is *systemic* when no peer was probed and every failure is
``total_budget_exceeded``: retrying it for each queued pair and each session
can only burn the same budget again. An ordinary peer failure is not systemic.
"""

import json
import socket
import sqlite3

import pytest

from mnemosyne.core import federation_handshake as fh
from mnemosyne.core import llm_conflict_detector as lcd
from mnemosyne.core import local_llm
from mnemosyne.core.beam import BeamMemory

CALLER = "session-a"
SESSIONS = (CALLER, "session-b", "session-c")
SUBJECTS = ("Astraea", "Boreas", "Calypso")


def _bank_path(base):
    return base / "mnemosyne" / "data" / "mnemosyne.db"


@pytest.fixture
def fleet(tmp_path, monkeypatch):
    """Home bank path plus three empty, readable synthetic peers."""
    for name in (
        "MNEMOSYNE_FLEET_ROOT", "MNEMOSYNE_SHARED_DB_PATH", "MNEMOSYNE_HOME",
        fh.HANDSHAKE_ENV,
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MNEMOSYNE_FLEET_CENSUS", "0")
    monkeypatch.setenv("MNEMOSYNE_NO_EMBEDDINGS", "1")
    # The recovery run uses the real probe: keep it independent of host speed.
    monkeypatch.setenv(fh.TOTAL_BUDGET_ENV, "off")
    monkeypatch.setenv(fh.PROBE_TIMEOUT_ENV, "30000")
    monkeypatch.setattr(lcd, "LLM_CONFLICT_DETECTION_ENABLED", False)
    monkeypatch.setattr(local_llm, "llm_available", lambda: False)
    monkeypatch.setattr(
        "mnemosyne.core.model_refresh.infer_model_update_proposals",
        lambda items: [],
    )

    connections = []

    def no_network(_sock, address):
        connections.append(address)
        raise OSError("network access is disabled in this test")

    monkeypatch.setattr(socket.socket, "connect", no_network)

    root = tmp_path / "fleet"
    peers = [
        root / "mnemosyne" / "data" / "shared" / "mnemosyne.db",
        _bank_path(root),
        _bank_path(root / "profiles" / "beta"),
    ]
    for peer in peers:
        peer.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(peer))
        conn.execute(
            "CREATE TABLE conflicts (id INTEGER PRIMARY KEY AUTOINCREMENT, "
            "fact_a_id TEXT NOT NULL, fact_b_id TEXT NOT NULL, "
            "conflict_type TEXT, resolution TEXT, resolved_at TEXT, "
            "created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)"
        )
        conn.commit()
        conn.close()
    home = _bank_path(root / "profiles" / "alpha")
    home.parent.mkdir(parents=True)
    yield home, peers
    assert connections == []


def _add_rows(beam, prefix, sessions=SESSIONS):
    """Two old session rows per session, plus a global row in session-b."""
    expected = {}
    for session in sessions:
        rows = [(f"{prefix}-{session}-{i}", "session") for i in range(2)]
        if session == "session-b":
            rows.append((f"{prefix}-{session}-global", "global"))
        for i, (row_id, scope) in enumerate(rows):
            beam.conn.execute(
                "INSERT INTO working_memory "
                "(id, content, source, timestamp, session_id, scope) "
                "VALUES (?, ?, 'conversation', ?, ?, ?)",
                (row_id, f"note {row_id}", f"2026-01-0{i + 1}T10:00:00",
                 session, scope),
            )
            expected.setdefault((session, scope), set()).add(row_id)
    beam.conn.commit()
    return expected


def _queue(beam):
    return [tuple(row) for row in beam.conn.execute(
        "SELECT fact_a_id, fact_b_id, conflict_type, created_at "
        "FROM conflict_probe_pending ORDER BY created_at, fact_a_id"
    )]


def _conflict_pairs(beam):
    return sorted(tuple(row) for row in beam.conn.execute(
        "SELECT fact_a_id, fact_b_id FROM conflicts"
    ))


def _audits(beam, action):
    exists = beam.conn.execute(
        "SELECT 1 FROM sqlite_master WHERE name = 'memory_audit_events'"
    ).fetchone()
    if exists is None:
        return []
    return [json.loads(row[0]) for row in beam.conn.execute(
        "SELECT metadata_json FROM memory_audit_events "
        "WHERE action = ? ORDER BY event_id", (action,)
    )]


def _summaries(beam):
    """Map (session, scope) to the source ids its summaries cover."""
    found = {}
    for row in beam.conn.execute(
        "SELECT session_id, scope, summary_of FROM episodic_memory "
        "WHERE source = 'sleep_consolidation'"
    ):
        found.setdefault((row[0], row[1]), []).append(set(row[2].split(",")))
    return found


def _deferred(value):
    """True if the result reports ``federation_deferred`` at any level.

    The contract is that the sweep says so, not which nested dict says it.
    """
    if isinstance(value, dict):
        return value.get("federation_deferred") is True or any(
            _deferred(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(_deferred(item) for item in value)
    return False


@pytest.fixture
def seeded(fleet, monkeypatch):
    """A beam with three queued conflicts and three eligible sessions."""
    home, peers = fleet
    beam = BeamMemory(session_id=CALLER, db_path=home)

    def unavailable(pair, bank, **kwargs):
        raise RuntimeError("handshake unavailable while seeding")

    # An erroring probe queues each pair without writing any audit row.
    with monkeypatch.context() as patch:
        patch.setattr(fh, "probe_fleet", unavailable)
        for subject in SUBJECTS:
            for value in ("researching", "continuous"):
                beam.veracity_consolidator.consolidate_fact(
                    subject, "is", value, "stated", f"src-{value}")

    assert len(_queue(beam)) == len(SUBJECTS)
    assert _conflict_pairs(beam) == []
    assert _audits(beam, "federation_probe") == []
    return beam, home, peers, _add_rows(beam, "old")


def _refusing_probe(peers, attempts, *, systemic):
    """A probe_fleet stand-in that returns a real, refused decision."""
    def probe(pair, home_bank, **kwargs):
        attempts.append(tuple(sorted(pair)))
        if systemic:
            failed = [fh._budget_failure(peer, 2.0) for peer in peers]
        else:
            failed = [fh._failure(
                peers[-1], sqlite3.OperationalError("disk I/O error"))]
        return fh.HandshakeDecision(
            pair=tuple(sorted(pair)),
            home_bank=str(home_bank),
            failed=failed,
            refused=True,
            probes_run=0 if systemic else len(peers),
            probed_banks=[] if systemic else [str(peer) for peer in peers],
        )
    return probe


def _assert_ordinary_consolidation(beam, result, expected):
    assert result["status"] == "consolidated"
    assert result["errors"] == 0, result["error_details"]
    assert result["sessions_scanned"] == len(SESSIONS)
    assert result["sessions_consolidated"] == len(SESSIONS)
    assert result["items_consolidated"] == sum(map(len, expected.values()))
    assert result["summaries_created"] == len(expected)
    assert {r["session_id"] for r in result["session_results"]} == set(SESSIONS)
    for session_result in result["session_results"]:
        own = set().union(*(
            ids for (session, _), ids in expected.items()
            if session == session_result["session_id"]))
        assert set(session_result["consolidated_ids"]) == own
    # One summary per (session, scope), covering exactly its own rows.
    assert _summaries(beam) == {key: [ids] for key, ids in expected.items()}


def test_systemic_refusal_is_attempted_once_per_sweep(seeded, monkeypatch):
    beam, _home, peers, expected = seeded
    before = _queue(beam)
    attempts = []
    monkeypatch.setattr(
        fh, "probe_fleet", _refusing_probe(peers, attempts, systemic=True))

    result = beam.sleep_all_sessions(force=True)

    assert len(attempts) == 1, attempts
    assert _deferred(result)
    # Fail closed, and nothing lost: rows, orientation and age all survive.
    assert _queue(beam) == before
    assert _conflict_pairs(beam) == []

    # The single attempt is audited once, with one failure row per peer.
    probes = _audits(beam, "federation_probe")
    assert len(probes) == 1
    assert probes[0]["pair"] == list(attempts[0])
    assert probes[0]["refused"] is True
    assert probes[0]["proceeded"] is False
    assert probes[0]["probes_run"] == 0
    failures = _audits(beam, "federation_probe_failed")
    assert [f["probe_target"] for f in failures] == [str(p) for p in peers]
    assert {f["error_class"] for f in failures} == {"total_budget_exceeded"}

    _assert_ordinary_consolidation(beam, result, expected)


@pytest.mark.parametrize("reopen", [False, True], ids=["same-beam", "new-beam"])
@pytest.mark.parametrize("backlog", [False, True], ids=["no-op", "backlog"])
def test_next_sweep_recovers_with_a_fresh_probe(
    seeded, monkeypatch, reopen, backlog
):
    """Deferral lasts one sweep, whether or not the next has working rows."""
    beam, home, peers, _expected = seeded
    queued = sorted(row[:2] for row in _queue(beam))
    peer_bytes = [peer.read_bytes() for peer in peers]
    refused, recovered = [], []
    real_probe = fh.probe_fleet
    monkeypatch.setattr(
        fh, "probe_fleet", _refusing_probe(peers, refused, systemic=True))
    assert _deferred(beam.sleep_all_sessions(force=True))

    def healthy(pair, home_bank, **kwargs):
        recovered.append(tuple(sorted(pair)))
        return real_probe(pair, home_bank, **kwargs)

    monkeypatch.setattr(fh, "probe_fleet", healthy)
    if reopen:
        beam = BeamMemory(session_id=CALLER, db_path=home)
    if backlog:
        _add_rows(beam, "new")

    result = beam.sleep_all_sessions(force=True)

    assert result["status"] == ("consolidated" if backlog else "no_op")
    assert not _deferred(result)
    # Every deferred pair is probed and settled exactly once.
    assert sorted(recovered) == sorted(tuple(sorted(p)) for p in queued)
    assert _queue(beam) == []
    assert _conflict_pairs(beam) == queued
    audits = _audits(beam, "federation_probe")
    assert [a["refused"] for a in audits] == [True] + [False] * len(queued)
    assert all(a["probes_run"] == len(peers) for a in audits[1:])
    assert [peer.read_bytes() for peer in peers] == peer_bytes


def test_repeated_systemic_refusals_get_one_attempt_each_sweep(
    seeded, monkeypatch
):
    beam, _home, peers, _expected = seeded
    before = _queue(beam)
    attempts = []
    monkeypatch.setattr(
        fh, "probe_fleet", _refusing_probe(peers, attempts, systemic=True))

    for sweep in (1, 2):
        _add_rows(beam, f"sweep{sweep}")
        assert _deferred(beam.sleep_all_sessions(force=True))
        assert len(attempts) == sweep
        assert len(_audits(beam, "federation_probe")) == sweep
        assert _queue(beam) == before


def test_ordinary_peer_failure_does_not_defer_other_pairs(seeded, monkeypatch):
    """Probes that ran and hit a peer error say nothing about other pairs."""
    beam, _home, peers, expected = seeded
    before = _queue(beam)
    attempts = []
    monkeypatch.setattr(
        fh, "probe_fleet", _refusing_probe(peers, attempts, systemic=False))

    result = beam.sleep_all_sessions(force=True)

    assert set(attempts) == {tuple(sorted(row[:2])) for row in before}
    # Every pair was attempted; refused work is still outstanding.
    assert _deferred(result)
    counts = result["federation_retry_counts"]
    assert counts["not_attempted"] == 0 and counts["refused"] == len(before)
    assert len(attempts) == len(before)
    assert _queue(beam) == before
    assert _conflict_pairs(beam) == []
    _assert_ordinary_consolidation(beam, result, expected)

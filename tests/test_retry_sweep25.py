"""sleep_all_sessions shares one queued-conflict retry state per sweep."""
import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest

from mnemosyne.core import federation_handshake as fh
from mnemosyne.core import llm_conflict_detector as lcd
from mnemosyne.core.beam import BeamMemory
from mnemosyne.core.veracity_consolidation import (
    ConflictRetrySweep,
    VeracityConsolidator,
)

SESSIONS = ("sweep-a", "sweep-b", "sweep-c")
PAIRS = [(f"fact-{i}-a", f"fact-{i}-b") for i in range(3)]


class Fleet:
    """Scripted probe_fleet: records each probed pair, returns ``mode``."""

    def __init__(self):
        self.mode = "budget"
        self.calls = []
        self.on_probe = None

    def __call__(self, pair, bank, **_kwargs):
        self.calls.append(tuple(pair))
        if self.on_probe is not None:
            self.on_probe(tuple(pair))
        decision = fh.HandshakeDecision(
            pair=tuple(sorted(pair)), home_bank=str(bank))
        if self.mode == "clean":
            decision.probes_run = 1
            return decision
        classes = {
            "budget": ["total_budget_exceeded", "total_budget_exceeded"],
            "mixed": ["total_budget_exceeded", "sqlite_io"],
            "peer_error": ["sqlite_io"],
            "late_budget": ["total_budget_exceeded"],
        }[self.mode]
        decision.failed = [
            {"probe_target": f"peer-{i}", "error_class": name,
             "error_message": "scripted"}
            for i, name in enumerate(classes)
        ]
        decision.probes_run = 1 if self.mode in ("peer_error", "late_budget") else 0
        decision.refused = True
        return decision


@pytest.fixture
def fleet(monkeypatch):
    scripted = Fleet()
    monkeypatch.setenv(fh.HANDSHAKE_ENV, "1")
    monkeypatch.setattr(fh, "probe_fleet", scripted)
    return scripted


@pytest.fixture
def beam(tmp_path, monkeypatch, fleet):
    monkeypatch.setenv("MNEMOSYNE_FLEET_CENSUS", "0")
    monkeypatch.setattr(lcd, "LLM_CONFLICT_DETECTION_ENABLED", False)
    monkeypatch.setattr("mnemosyne.core.local_llm.llm_available", lambda: False)
    monkeypatch.setattr(
        "mnemosyne.core.model_refresh.infer_model_update_proposals",
        lambda items: [],
    )
    memory = BeamMemory(session_id=SESSIONS[0], db_path=tmp_path / "memory.db")
    for i, session in enumerate(SESSIONS):
        memory.conn.execute(
            "INSERT INTO working_memory(id, content, source, timestamp, "
            "session_id) VALUES (?, ?, ?, ?, ?)",
            (f"wm-{i}", f"note {i}", "conversation",
             f"2026-01-0{i + 1}T10:00:00", session),
        )
    memory.conn.execute(VeracityConsolidator._PENDING_PAIR_TABLE_DDL)
    for i, pair in enumerate(PAIRS):
        for fact_id in pair:
            memory.conn.execute(
                "INSERT INTO consolidated_facts (id, subject, predicate, object) "
                "VALUES (?, ?, 'is', ?)", (fact_id, f"subject-{i}", fact_id))
        memory.conn.execute(
            "INSERT INTO conflict_probe_pending VALUES (?, ?, 'contradiction', ?)",
            (*pair, float(i + 1)))
    memory.conn.commit()
    yield memory
    memory.conn.close()


def _queue(beam):
    return [tuple(row) for row in beam.conn.execute(
        "SELECT fact_a_id, fact_b_id, conflict_type, created_at "
        "FROM conflict_probe_pending ORDER BY created_at")]


def _audits(beam):
    if not beam.conn.execute(
        "SELECT 1 FROM sqlite_master WHERE name = 'memory_audit_events'"
    ).fetchone():
        return []
    return [(row[0], json.loads(row[1])) for row in beam.conn.execute(
        "SELECT action, metadata_json FROM memory_audit_events ORDER BY event_id")]


def _conflict_count(beam):
    return beam.conn.execute("SELECT COUNT(*) FROM conflicts").fetchone()[0]


def test_budget_exhaustion_stops_the_sweep_after_one_audited_refusal(
        beam, fleet, monkeypatch):
    before = _queue(beam)
    degraded = []
    original = BeamMemory.degrade_episodic

    def spy(self, *args, **kwargs):
        degraded.append(self.session_id)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(BeamMemory, "degrade_episodic", spy)

    result = beam.sleep_all_sessions(force=True)

    assert fleet.calls == [PAIRS[0]]
    assert _queue(beam) == before
    assert _conflict_count(beam) == 0
    audits = _audits(beam)
    assert [action for action, _ in audits] == [
        "federation_probe_failed", "federation_probe_failed", "federation_probe"]
    assert [m["probe_target"] for _, m in audits[:2]] == ["peer-0", "peer-1"]
    assert audits[2][1]["refused"] is True
    assert result["federation_deferred"] is True
    assert result["federation_retry_counts"] == {
        "attempted": 1, "settled": 0, "refused": 1, "errors": 0,
        "not_attempted": 2,
    }
    assert result["errors"] == 0
    # One degradation pass per session, plus the sweep's own final pass.
    assert degraded == [*SESSIONS, SESSIONS[0]]
    assert all("degradation" in r for r in result["session_results"])


@pytest.mark.parametrize("mode", ["peer_error", "mixed", "late_budget"])
def test_other_refusals_try_each_pair_once_per_sweep(beam, fleet, mode):
    before = _queue(beam)
    fleet.mode = mode

    result = beam.sleep_all_sessions(force=True)

    assert fleet.calls == PAIRS
    assert _queue(beam) == before
    assert result["federation_deferred"] is True
    assert result["federation_retry_counts"]["refused"] == 3
    assert result["federation_retry_counts"]["not_attempted"] == 0


def test_incomplete_audit_does_not_stop_the_sweep(beam, fleet, monkeypatch):
    monkeypatch.setattr(
        VeracityConsolidator, "_record_federation_audit",
        lambda self, decision: False)

    beam.sleep_all_sessions(force=True)

    assert fleet.calls == PAIRS


def test_next_run_probes_afresh_and_recovers(beam, fleet):
    assert beam.sleep_all_sessions(force=True)["federation_deferred"] is True
    fleet.calls.clear()
    fleet.mode = "clean"

    result = beam.sleep_all_sessions(force=True)

    assert fleet.calls == PAIRS
    assert _queue(beam) == []
    assert _conflict_count(beam) == 3
    assert result["federation_deferred"] is False
    assert result["federation_retry_counts"] == {
        "attempted": 3, "settled": 3, "refused": 0, "errors": 0,
        "not_attempted": 0,
    }


def _drain_bank(path):
    other = VeracityConsolidator(db_path=path)
    try:
        return other.retry_pending_conflicts()
    finally:
        other.conn.close()


def test_no_sessions_reports_pending_during_active_drain(beam, fleet):
    beam.conn.execute("DELETE FROM working_memory")
    beam.conn.commit()
    fleet.mode = "clean"
    probing, release = Event(), Event()

    def pause(pair):
        probing.set()
        assert release.wait(10)

    fleet.on_probe = pause
    with ThreadPoolExecutor(max_workers=1) as pool:
        owner = pool.submit(_drain_bank, beam.db_path)
        try:
            assert probing.wait(10)
            result = beam.sleep_all_sessions(force=True)
            assert result["sessions_scanned"] == 0
            assert result["federation_retry_counts"]["attempted"] == 0
            assert _queue(beam)
            assert result["federation_deferred"] is True
        finally:
            release.set()
        assert owner.result() == len(PAIRS)
    assert fleet.calls == PAIRS


def test_later_drain_clears_deferred_but_preserves_refusals(beam, fleet, monkeypatch):
    beam.conn.execute("DELETE FROM working_memory")
    beam.conn.commit()
    original = beam.degrade_episodic

    def recover(**kwargs):
        # Maintenance has released the drain guard, but hasn't reported yet.
        fleet.mode = "clean"
        with ThreadPoolExecutor(max_workers=1) as pool:
            assert pool.submit(_drain_bank, beam.db_path).result() == len(PAIRS)
        return original(**kwargs)

    monkeypatch.setattr(beam, "degrade_episodic", recover)
    result = beam.sleep_all_sessions(force=True)
    assert _queue(beam) == []
    assert result["federation_retry_counts"]["refused"] == 1
    assert result["federation_retry_counts"]["not_attempted"] == 2
    assert result["federation_deferred"] is False


def test_deferred_distinguishes_absent_queue_from_unreadable_bank():
    conn = sqlite3.connect(":memory:")
    try:
        assert ConflictRetrySweep.deferred(conn) is False
        assert conn.execute("SELECT name FROM sqlite_master").fetchall() == []
    finally:
        conn.close()
    assert ConflictRetrySweep.deferred(conn) is True


def test_dry_run_probes_and_writes_nothing(beam, fleet):
    before = _queue(beam)

    result = beam.sleep_all_sessions(force=True, dry_run=True)

    assert fleet.calls == []
    assert _queue(beam) == before
    assert _audits(beam) == []
    assert _conflict_count(beam) == 0
    assert result["federation_deferred"] is False
    assert set(result["federation_retry_counts"].values()) == {0}


def test_entry_replaced_mid_probe_is_a_new_identity(beam, fleet):
    """A re-queued pair is not settled by the old probe, nor skipped as seen."""
    fleet.mode = "clean"

    def requeue(pair):
        fleet.on_probe = None
        other = sqlite3.connect(str(beam.db_path), timeout=5)
        try:
            other.execute(
                "UPDATE conflict_probe_pending SET created_at = 99.0 "
                "WHERE fact_a_id = ? AND fact_b_id = ?", pair)
            other.commit()
        finally:
            other.close()

    fleet.on_probe = requeue

    result = beam.sleep_all_sessions(force=True)

    assert fleet.calls == [*PAIRS, PAIRS[0]]
    assert _queue(beam) == []
    assert _conflict_count(beam) == 3
    assert result["federation_deferred"] is False


def test_standalone_sleep_and_retry_still_drain_the_whole_queue(beam, fleet):
    result = beam.sleep(force=True)
    assert fleet.calls == PAIRS
    assert "federation_deferred" not in result

    beam.veracity_consolidator.retry_pending_conflicts()
    assert fleet.calls == PAIRS * 2


def test_pair_detected_after_the_stop_is_queued_unprobed(beam, fleet):
    vc = beam.veracity_consolidator
    sweep = ConflictRetrySweep()
    with vc.conflict_retry_scope(sweep):
        vc.retry_pending_conflicts()
        vc.consolidate_fact("Eve", "is", "CEO", "stated", "s1")
        vc.consolidate_fact("Eve", "is", "VP", "stated", "s2")

    assert fleet.calls == [PAIRS[0]]
    assert len(_queue(beam)) == 4
    assert sweep.deferred(beam.conn) is True
    assert sweep.counts()["not_attempted"] == 3

    fleet.mode = "clean"
    assert vc.retry_pending_conflicts() == 4
    assert _queue(beam) == []

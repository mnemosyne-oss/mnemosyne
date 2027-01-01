"""works_at rows written before the extractor kept whole employer names hold
only the first word ("Acme"). They stay as they are, and must not be read as
contradicting the full name ("Acme Corp") extracted now (#1365)."""
from __future__ import annotations

import pytest

from mnemosyne.core.beam import BeamMemory


@pytest.fixture
def beam(tmp_path):
    return BeamMemory(session_id="employers", db_path=tmp_path / "m.db")


def _remember(beam, *texts):
    for text in texts:
        beam.remember(text, source="conversation", veracity="stated")


def _employers(beam):
    """{object: superseded_by} for every stored works_at row."""
    return dict(beam.conn.execute(
        "SELECT object, superseded_by FROM consolidated_facts WHERE predicate = 'works_at'"))


def _conflicts(beam):
    return {frozenset(row) for row in beam.conn.execute(
        "SELECT a.object, b.object FROM conflicts c "
        "JOIN consolidated_facts a ON a.id = c.fact_a_id "
        "JOIN consolidated_facts b ON b.id = c.fact_b_id")}


@pytest.mark.parametrize("short, full", [
    ("Acme", "Acme Corp"),
    ("United", "United Airlines"),
    ("Bank", "Bank of America"),
])
@pytest.mark.parametrize("often", ["short", "full"])
def test_a_shortened_row_and_the_full_name_both_survive_sleep(beam, short, full, often):
    """Whichever row has more mentions would otherwise win and hide the other."""
    counts = (3, 1) if often == "short" else (1, 3)
    endings = ("now", "today", "again")
    for name, count in zip((short, full), counts):
        _remember(beam, *(f"Alice works at {name} {end}." for end in endings[:count]))
    # Seeing the short form again goes through the update path as well.
    _remember(beam, f"Alice works at {short} still.")

    assert _conflicts(beam) == set()
    result = beam.sleep()
    assert result["veracity_conflict_pass"] == {"resolutions": 0}
    assert _employers(beam) == {short: None, full: None}


def test_different_employers_are_still_a_contradiction(beam):
    _remember(beam,
              "Alice works at United Airlines now.",
              "Alice works at United Airlines today.",
              "Alice works at United Airlines again.",
              "Alice works at United Healthcare.")
    assert _conflicts(beam) == {frozenset({"United Airlines", "United Healthcare"})}
    assert beam.sleep()["veracity_conflict_pass"] == {"resolutions": 1}
    employers = _employers(beam)
    assert employers["United Airlines"] is None
    assert employers["United Healthcare"] is not None


def test_names_are_compared_by_whole_words(beam):
    _remember(beam, "Alice works at Meta.", "Alice works at Metadata Corp.")
    assert _conflicts(beam) == {frozenset({"Meta", "Metadata Corp"})}


def test_other_predicates_are_unchanged(beam):
    for value in ("Acme", "Acme Corp"):
        beam.veracity_consolidator.consolidate_fact("Alice", "owns", value, veracity="stated")
    assert _conflicts(beam) == {frozenset({"Acme", "Acme Corp"})}


@pytest.mark.parametrize("resolution, resolved_at", [
    (None, None),
    ("superseded", "2026-01-02T00:00:00"),
])
def test_conflicts_recorded_earlier_are_left_alone(beam, resolution, resolved_at):
    """No backfill: a conflict an older version recorded keeps its row."""
    _remember(beam, "Alice works at Acme.", "Alice works at Acme Corp.")
    ids = dict(beam.conn.execute(
        "SELECT object, id FROM consolidated_facts WHERE predicate = 'works_at'"))
    beam.conn.execute(
        "INSERT INTO conflicts (fact_a_id, fact_b_id, conflict_type, resolution, resolved_at, created_at) "
        "VALUES (?, ?, 'contradiction', ?, ?, '2026-01-01 00:00:00')",
        (ids["Acme"], ids["Acme Corp"], resolution, resolved_at))
    beam.conn.commit()
    before = [tuple(r) for r in beam.conn.execute("SELECT * FROM conflicts")]

    _remember(beam, "Alice works at Acme today.", "Alice works at Acme Corp today.")
    assert [tuple(r) for r in beam.conn.execute("SELECT * FROM conflicts")] == before
    beam.sleep()
    assert [tuple(r) for r in beam.conn.execute("SELECT * FROM conflicts")] == before


def _seed_queued_pair(beam, objects=("Acme", "Acme Corp"), predicate="works_at"):
    """Simulate a pre-upgrade queue, bypassing today's enqueue exemption."""
    from mnemosyne.core.veracity_consolidation import VeracityConsolidator

    for fact_id, obj in zip(("old-a", "old-b"), objects):
        beam.conn.execute(
            "INSERT INTO consolidated_facts (id, subject, predicate, object) "
            "VALUES (?, 'Alice', ?, ?)", (fact_id, predicate, obj))
    beam.conn.execute(VeracityConsolidator._PENDING_PAIR_TABLE_DDL)
    beam.conn.execute(
        "INSERT INTO conflict_probe_pending VALUES "
        "('old-a', 'old-b', 'contradiction', 1.0)")
    beam.conn.commit()


@pytest.mark.parametrize("objects", [("Acme", "Acme Corp"), ("Acme Corp", "Acme")])
def test_sleep_settles_old_shortened_employer_queue_without_a_conflict(beam, objects):
    _seed_queued_pair(beam, objects)
    before = [tuple(r) for r in beam.conn.execute("SELECT * FROM consolidated_facts")]

    result = beam.sleep()

    assert result["veracity_conflict_pass"] == {"resolutions": 0}
    assert _conflicts(beam) == set()
    assert [tuple(r) for r in beam.conn.execute("SELECT * FROM consolidated_facts")] == before
    assert beam.conn.execute("SELECT * FROM conflict_probe_pending").fetchall() == []
    # The settled pair must not reappear on a later maintenance pass.
    beam.sleep()
    assert _conflicts(beam) == set()
    assert _employers(beam) == {"Acme": None, "Acme Corp": None}


@pytest.mark.parametrize("objects, predicate", [
    (("United Airlines", "United Healthcare"), "works_at"),
    (("Meta", "Metadata Corp"), "works_at"),
    (("Acme", "Acme Corp"), "owns"),
])
def test_queued_real_conflicts_are_still_recorded(beam, objects, predicate):
    _seed_queued_pair(beam, objects, predicate)

    beam.sleep()

    assert _conflicts(beam) == {frozenset(objects)}
    assert beam.conn.execute("SELECT * FROM conflict_probe_pending").fetchall() == []


@pytest.mark.parametrize("resolution, resolved_at", [
    (None, None), ("superseded", "2026-01-02T00:00:00"),
])
def test_queued_pair_preserves_an_existing_reversed_conflict(beam, resolution, resolved_at):
    _seed_queued_pair(beam)
    beam.conn.execute(
        "INSERT INTO conflicts (fact_a_id, fact_b_id, conflict_type, resolution, resolved_at) "
        "VALUES ('old-b', 'old-a', 'contradiction', ?, ?)", (resolution, resolved_at))
    beam.conn.commit()
    before = [tuple(r) for r in beam.conn.execute("SELECT * FROM conflicts")]

    beam.sleep()

    assert [tuple(r) for r in beam.conn.execute("SELECT * FROM conflicts")] == before
    assert beam.conn.execute("SELECT * FROM conflict_probe_pending").fetchall() == []


@pytest.mark.parametrize("failure", ["refused", "crashed"])
def test_shortened_queue_keeps_probe_failures_and_recovers(beam, monkeypatch, failure):
    from mnemosyne.core import federation_handshake as fh

    _seed_queued_pair(beam)
    monkeypatch.setenv(fh.HANDSHAKE_ENV, "1")
    calls = []

    def probe(pair, bank, **kwargs):
        calls.append(tuple(pair))
        if failure == "crashed":
            raise RuntimeError("scripted probe failure")
        decision = fh.HandshakeDecision(pair=tuple(pair), home_bank=str(bank))
        decision.refused = True
        decision.failed = [{"probe_target": "peer", "error_class": "sqlite_io",
                            "error_message": "scripted refusal"}]
        return decision

    monkeypatch.setattr(fh, "probe_fleet", probe)
    beam.sleep()
    assert calls == [("old-a", "old-b")]
    assert _conflicts(beam) == set()
    assert len(beam.conn.execute("SELECT * FROM conflict_probe_pending").fetchall()) == 1
    if failure == "refused":
        assert [r[0] for r in beam.conn.execute(
            "SELECT action FROM memory_audit_events ORDER BY event_id")] == [
                "federation_probe_failed", "federation_probe"]

    monkeypatch.setattr(fh, "probe_fleet", lambda pair, bank, **kwargs:
                        fh.HandshakeDecision(pair=tuple(pair), home_bank=str(bank)))
    beam.sleep()
    assert _conflicts(beam) == set()
    assert beam.conn.execute("SELECT * FROM conflict_probe_pending").fetchall() == []
    assert _employers(beam) == {"Acme": None, "Acme Corp": None}


@pytest.mark.parametrize("initial, updated, expect_conflict", [
    ("Acme Corp", "Other Corp", True),
    ("Other Corp", "Acme Corp", False),
])
def test_queued_exemption_uses_endpoint_values_after_probing(
        beam, monkeypatch, initial, updated, expect_conflict):
    from mnemosyne.core import federation_handshake as fh

    _seed_queued_pair(beam, ("Acme", initial))
    monkeypatch.setenv(fh.HANDSHAKE_ENV, "1")

    def probe(pair, bank, **kwargs):
        # The probe is outside the write transaction; simulate a concurrent
        # writer finishing before settlement reads the endpoints.
        beam.conn.execute("UPDATE consolidated_facts SET object = ? WHERE id = 'old-b'",
                          (updated,))
        beam.conn.commit()
        return fh.HandshakeDecision(pair=tuple(pair), home_bank=str(bank))

    monkeypatch.setattr(fh, "probe_fleet", probe)
    beam.sleep()
    assert bool(_conflicts(beam)) is expect_conflict
    assert beam.conn.execute("SELECT * FROM conflict_probe_pending").fetchall() == []

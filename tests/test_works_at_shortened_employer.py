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

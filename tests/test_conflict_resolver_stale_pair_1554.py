"""A verdict only applies to the two memories the validator actually read:
their text (#1554) and the bank each one lives in (#1555)."""

import json

import pytest

from mnemosyne.core import beam as bm
from mnemosyne.core import llm_conflict_detector as lcd
from mnemosyne.core.beam import BeamMemory


@pytest.fixture
def beam(tmp_path, monkeypatch):
    monkeypatch.setenv("MNEMOSYNE_CROSS_SESSION_CONFLICT_RESOLUTION", "1")
    monkeypatch.setattr(lcd, "LLM_CONFLICT_DETECTION_ENABLED", True)
    monkeypatch.setattr(lcd, "CONFLICT_LLM_BASE_URL", "https://validator.test/v1")
    monkeypatch.setattr(lcd, "CONFLICT_LLM_API_KEY", "fake-key")
    monkeypatch.setattr(lcd, "validate_conflict_pair",
                        lambda *args, **kwargs: (True, 0.9, "x", "valid"))
    memory = BeamMemory(session_id="s", db_path=tmp_path / "memory.db")
    yield memory
    memory.conn.close()


def _live(memory, table, memory_id):
    return memory.conn.execute(
        f"SELECT 1 FROM {table} WHERE id = ? AND superseded_by IS NULL "
        "AND (valid_until IS NULL OR julianday(valid_until) > julianday('now'))",
        (memory_id,),
    ).fetchone() is not None


def _audit_count(memory):
    return memory.conn.execute("SELECT COUNT(*) FROM memory_validations").fetchone()[0]


def _edit_during_validation(monkeypatch, memory, table, memory_id):
    def validate(*args, **kwargs):
        memory.conn.execute(
            f"UPDATE {table} SET content = 'lunch is at noon' WHERE id = ?", (memory_id,))
        memory.conn.commit()
        return True, 0.9, "x", "valid"

    monkeypatch.setattr(lcd, "validate_conflict_pair", validate)


@pytest.mark.parametrize("edited", ["older", "newer"])
@pytest.mark.parametrize("bank", ["working_memory", "episodic_memory"])
def test_resolver_leaves_a_pair_edited_during_validation(beam, monkeypatch, edited, bank):
    ids = {}
    for name, text in (("older", "port is 8080"), ("newer", "port is 9090")):
        if bank == "working_memory":
            ids[name] = beam.remember(text, source="fact", scope="global")
        else:
            ids[name] = beam.consolidate_to_episodic(
                text, source_wm_ids=[], source="fact", scope="global")
    beam._detect_conflicts = lambda *args, **kwargs: [(ids["older"], ids["newer"])]
    _edit_during_validation(monkeypatch, beam, bank, ids[edited])

    result = beam.resolve_cross_session_conflicts()

    assert result["invalidated"] == result["conflicts_resolved"] == 0
    assert _live(beam, bank, ids["older"]) and _live(beam, bank, ids["newer"])
    assert _audit_count(beam) == 0


@pytest.mark.parametrize("edited", ["row-0", "row-1"])
def test_sleep_leaves_a_pair_edited_during_validation(beam, monkeypatch, edited):
    monkeypatch.setattr("mnemosyne.core.local_llm.llm_available", lambda: False)
    inferred = []
    monkeypatch.setattr(
        "mnemosyne.core.model_refresh.infer_model_update_proposals",
        lambda items: inferred.extend(item["id"] for item in items) or [])
    for i in range(2):
        beam.conn.execute(
            "INSERT INTO working_memory(id,content,source,timestamp,session_id)"
            " VALUES (?,?,'conversation',?,'s')",
            (f"row-{i}", f"Project meeting date is day {i}", f"2026-01-01T1{i}:00:00"))
    beam.conn.execute(
        "INSERT INTO working_memory(id,content,source,timestamp,session_id)"
        " VALUES ('other','An unrelated note','note','2026-01-01T12:00:00','s')")
    beam.conn.commit()
    monkeypatch.setattr(BeamMemory, "_detect_conflicts", lambda self, rows: [("row-0", "row-1")])
    _edit_during_validation(monkeypatch, beam, "working_memory", edited)

    result = beam.sleep(force=True)

    assert result["conflicts_resolved"] == 0 and result["conflicts_detected_only"] == 1
    assert _live(beam, "working_memory", "row-0")
    assert _audit_count(beam) == 0

    # Only the untouched group reaches the summary and model refresh.
    assert result["consolidated_ids"] == ["other"]
    assert inferred == ["other"]

    # The pair stays claimed, so trim cannot delete it while it waits.
    monkeypatch.setattr(bm, "WORKING_MEMORY_TTL_HOURS", 0)
    beam._trim_working_memory()
    claims = beam.conn.execute(
        "SELECT consolidated_at, consolidation_claimed_at FROM working_memory"
        " WHERE id LIKE 'row-%' ORDER BY id").fetchall()
    assert len(claims) == 2 and all(value for row in claims for value in row)

    seen = []

    def validate(older, newer, **kwargs):
        seen.append((older, newer))
        return True, 0.9, "x", "valid"

    monkeypatch.setattr(lcd, "validate_conflict_pair", validate)
    # Once the claim is stale, orphan recovery validates the pair as it reads now.
    monkeypatch.setattr(bm, "_ORPHAN_STALE_AFTER_S", -1)
    again = beam.sleep(force=True)
    assert again["conflicts_resolved"] == 1
    assert "lunch is at noon" in seen[0]


def _private_row(memory, memory_id):
    memory.conn.execute(
        "INSERT INTO working_memory (id, content, source, timestamp, session_id, scope)"
        " VALUES (?, 'private note', 'fact', '2026-01-01T00:00:00', 's', 'session')",
        (memory_id,))
    memory.conn.commit()


def test_private_row_cannot_stand_in_for_an_episodic_replacement(beam):
    """The replacement summarises only the older row, so retiring that row would
    expire it too. A private working row with the same id must not hide that."""
    old = beam.remember("port is 8080", source="fact", scope="global")
    new = beam.consolidate_to_episodic(
        "port is 9090", source_wm_ids=[old], source="fact", scope="global")
    _private_row(beam, new)
    beam._detect_conflicts = lambda *args, **kwargs: [(old, new)]

    result = beam.resolve_cross_session_conflicts()

    assert result["invalidated"] == 0
    assert _live(beam, "working_memory", old) and _live(beam, "episodic_memory", new)
    assert _audit_count(beam) == 0


def test_audit_names_the_replacement_bank(beam):
    old = beam.remember("port is 8080", source="fact", scope="global")
    new = beam.consolidate_to_episodic(
        "port is 9090", source_wm_ids=[], source="fact", scope="global")
    _private_row(beam, new)
    beam._detect_conflicts = lambda *args, **kwargs: [(old, new)]

    assert beam.resolve_cross_session_conflicts()["invalidated"] == 1

    note = json.loads(beam.conn.execute("SELECT note FROM memory_validations").fetchone()[0])
    assert (note["bank"], note["replacement_bank"]) == ("working_memory", "episodic_memory")


def test_invalidate_rejects_an_unknown_replacement_bank(beam):
    with pytest.raises(ValueError):
        beam.invalidate("a", replacement_id="b", replacement_bank="other")

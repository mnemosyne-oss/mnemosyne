"""The cross-session resolver never retires a row on heuristics alone, and
every row it does retire leaves an audit record in the same transaction (#1218).
"""

import json

import pytest

from mnemosyne.core import llm_conflict_detector as lcd
from mnemosyne.core.beam import BeamMemory


@pytest.fixture
def resolver(tmp_path, monkeypatch):
    """One flagged global pair with a validator that always confirms it."""
    monkeypatch.setenv("MNEMOSYNE_CROSS_SESSION_CONFLICT_RESOLUTION", "1")
    monkeypatch.setattr(lcd, "LLM_CONFLICT_DETECTION_ENABLED", True)
    monkeypatch.setattr(lcd, "CONFLICT_LLM_MODEL", "test-model")
    monkeypatch.setattr(
        lcd, "validate_conflict_pair",
        lambda older, newer, session_id=None, db_path=None: (True, 0.9, "port is 9090", "valid"),
    )
    beam = BeamMemory(session_id="resolver", db_path=tmp_path / "resolver.db")
    old = beam.remember("The server port is 8080", source="fact", scope="global")
    new = beam.remember("The server port is 9090", source="fact", scope="global")
    beam._detect_conflicts = lambda *args, **kwargs: [(old, new)]
    yield beam, old, new
    beam.conn.close()


def _retirement(beam, memory_id):
    return tuple(beam.conn.execute(
        "SELECT superseded_by, valid_until FROM working_memory WHERE id = ?", (memory_id,)
    ).fetchone())


def _audit(beam):
    return [tuple(row) for row in beam.conn.execute(
        "SELECT memory_id, validator, action, new_content, note FROM memory_validations"
    )]


def test_apply_records_provenance(resolver):
    beam, old, new = resolver
    assert beam.resolve_cross_session_conflicts()["invalidated"] == 1
    [(memory_id, validator, action, new_content, note)] = _audit(beam)
    assert (memory_id, validator, action, new_content) == (
        old, "llm_conflict", "invalidated", "")
    assert json.loads(note) == {
        "confidence": 0.9, "replacement_id": new,
        "model": "test-model", "resolver": "cross_session", "bank": "working_memory",
        "replacement_bank": "working_memory",
    }


def test_provenance_keeps_no_memory_text(resolver):
    """The resolver audit row holds no memory text, before and after forget."""
    beam, old, new = resolver
    beam.resolve_cross_session_conflicts()
    assert "9090" not in json.dumps(_audit(beam))
    beam.forget_working(old)
    beam.forget_working(new)
    assert "9090" not in json.dumps(_audit(beam))


@pytest.mark.parametrize("action", ["ABORT, 'rejected'", "IGNORE"])
def test_failed_provenance_rolls_back_the_retirement(resolver, action):
    beam, old, _ = resolver
    beam.conn.execute(
        "CREATE TRIGGER reject_provenance BEFORE INSERT ON memory_validations "
        f"BEGIN SELECT RAISE({action}); END")
    beam.conn.commit()
    before = _retirement(beam, old)

    result = beam.resolve_cross_session_conflicts()

    assert result["invalidated"] == result["conflicts_resolved"] == 0
    assert result["status"] == "no_op"
    assert _retirement(beam, old) == before
    assert not beam.conn.in_transaction


def test_apply_inside_caller_transaction_rolls_back_as_one(resolver):
    beam, old, _ = resolver
    before = _retirement(beam, old)
    beam.conn.execute("BEGIN IMMEDIATE")
    assert beam.resolve_cross_session_conflicts()["invalidated"] == 1
    assert beam.conn.in_transaction
    beam.conn.rollback()
    assert _retirement(beam, old) == before
    assert _audit(beam) == []


@pytest.mark.parametrize("dry_run", [False, True])
def test_heuristics_alone_never_resolve(resolver, monkeypatch, dry_run):
    beam, old, _ = resolver
    monkeypatch.setattr(lcd, "LLM_CONFLICT_DETECTION_ENABLED", False)
    before = _retirement(beam, old)

    result = beam.resolve_cross_session_conflicts(dry_run=dry_run)

    assert result["pairs_flagged"] == 1
    assert result["invalidated"] == result["conflicts_resolved"] == 0
    assert result["llm_validations"] == 0
    assert _retirement(beam, old) == before
    assert _audit(beam) == []


def test_apply_retires_the_bank_the_validator_reviewed(resolver):
    """A private working row can share the id of a global episodic candidate.
    The scan never sees it, so the supersession must not resolve to it."""
    beam, _, new = resolver
    old = beam.consolidate_to_episodic(
        "The server port is 7070", source_wm_ids=[], source="fact", scope="global")
    beam.conn.execute(
        "INSERT INTO working_memory (id, content, source, timestamp, session_id, scope)"
        " VALUES (?, 'private note', 'fact', '2026-01-01T00:00:00', ?, 'session')",
        (old, beam.session_id))
    beam.conn.commit()
    beam._detect_conflicts = lambda *args, **kwargs: [(old, new)]

    assert beam.resolve_cross_session_conflicts()["invalidated"] == 1

    assert _retirement(beam, old) == (None, None)
    assert beam.conn.execute(
        "SELECT superseded_by FROM episodic_memory WHERE id = ?", (old,)
    ).fetchone()[0] == new

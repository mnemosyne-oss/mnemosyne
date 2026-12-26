"""Regression tests for issue #1556: forget must not leave memory text in memory_validations."""

import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from mnemosyne import mcp_tools
from mnemosyne.core import llm_conflict_detector as lcd
from mnemosyne.core.beam import BeamMemory
from mnemosyne.core.memory import Mnemosyne


OLDER_TEXT = "Orion launch window opens on Thursday at dawn. The SAPPHIRE rehearsal follows breakfast."
NEWER_TEXT = "Friday evening is the revised window for the Orion launch. Rehearsal is cancelled."


def _make_conflict_beam(tmp_path, monkeypatch, older_scope="global"):
    monkeypatch.setenv("MNEMOSYNE_NO_EMBEDDINGS", "1")
    monkeypatch.setenv("MNEMOSYNE_LLM_ENABLED", "false")
    beam = BeamMemory(session_id="owner", db_path=tmp_path / "conflict.db")
    older_time = datetime.now(timezone.utc) - timedelta(days=4)
    beam.conn.executemany(
        "INSERT INTO working_memory "
        "(id, content, source, timestamp, session_id, scope, importance) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        [
            ("older", OLDER_TEXT, "conversation", older_time.isoformat(),
             beam.session_id, older_scope, 0.8),
            ("newer", NEWER_TEXT, "conversation",
             (older_time + timedelta(hours=5)).isoformat(),
             beam.session_id, "global", 0.8),
        ],
    )
    beam.conn.commit()
    monkeypatch.setattr(
        beam, "_embedding_map",
        lambda ids: {row_id: np.array([1.0, 0.0]) for row_id in ids},
    )
    monkeypatch.setattr(
        BeamMemory, "_detect_conflicts", lambda self, rows: [("older", "newer")]
    )
    monkeypatch.setattr(lcd, "LLM_CONFLICT_DETECTION_ENABLED", True)
    monkeypatch.setattr(lcd, "conflict_endpoint_is_safe", lambda: True)
    correct_fact = f"Corrected fact: {OLDER_TEXT} / {NEWER_TEXT}"
    monkeypatch.setattr(
        lcd, "validate_conflict_pair",
        lambda older, newer, **kwargs: (True, 0.98, correct_fact, "valid"),
    )
    return beam


@pytest.fixture
def conflict_beam(tmp_path, monkeypatch):
    beam = _make_conflict_beam(tmp_path, monkeypatch)
    yield beam
    beam.conn.close()


@pytest.mark.parametrize("forgotten_id", ["older", "newer"])
@pytest.mark.parametrize("older_scope", ["global", "session"])
def test_forget_removes_sleep_conflict_text_from_memory_validations(
    tmp_path, monkeypatch, forgotten_id, older_scope,
):
    beam = _make_conflict_beam(tmp_path, monkeypatch, older_scope)
    try:
        result = beam.sleep(force=True)
        assert result["conflicts_resolved"] == 1
        before = beam.conn.execute(
            "SELECT memory_id, new_content FROM memory_validations"
        ).fetchall()
        assert len(before) == 1
        expected_content = (
            NEWER_TEXT
            if older_scope == "session"
            else f"Corrected fact: {OLDER_TEXT} / {NEWER_TEXT}"
        )
        assert before[0]["new_content"] == expected_content

        assert beam.forget_working(forgotten_id) is True

        forgotten_text = OLDER_TEXT if forgotten_id == "older" else NEWER_TEXT
        rows = beam.conn.execute(
            "SELECT memory_id, new_content, note FROM memory_validations"
        ).fetchall()
        assert all(
            forgotten_text not in (row["new_content"] or "")
            for row in rows
        )
        if forgotten_id == "older":
            assert rows == []
        else:
            assert len(rows) == 1
            assert rows[0]["memory_id"] == "older"
            assert rows[0]["new_content"] is None
    finally:
        beam.conn.close()


def test_forget_ignores_non_string_replacement_id_in_validation_note(conflict_beam):
    beam = conflict_beam
    beam.conn.executemany(
        "INSERT INTO memory_validations "
        "(memory_id, validator, action, new_content, note) "
        "VALUES (?, ?, ?, ?, ?)",
        [
            ("other", "llm_conflict", "invalidated", "unrelated text",
             json.dumps({"replacement_id": ["older"]})),
            ("matching", "llm_conflict", "invalidated", "also unrelated",
             json.dumps({"replacement_id": "untouched"})),
        ],
    )
    beam.conn.commit()

    assert beam.forget_working("older") is True
    rows = {
        row["memory_id"]: row["new_content"]
        for row in beam.conn.execute(
            "SELECT memory_id, new_content FROM memory_validations "
            "WHERE validator = 'llm_conflict'"
        )
    }
    assert rows["other"] == "unrelated text"
    assert rows["matching"] == "also unrelated"


def test_forget_keeps_validation_history_when_tier_survives(tmp_path):
    beam = BeamMemory(session_id="owner", db_path=tmp_path / "shared.db")
    try:
        beam.conn.execute(
            "INSERT INTO working_memory (id, content, session_id, scope) "
            "VALUES ('shared', 'working copy', 'owner', 'session')"
        )
        beam.conn.execute(
            "INSERT INTO episodic_memory (id, content, session_id, scope) "
            "VALUES ('shared', 'summary', 'owner', 'session')"
        )
        beam.conn.execute(
            "INSERT INTO memory_validations "
            "(memory_id, validator, action, new_content) "
            "VALUES ('shared', 'llm_conflict', 'invalidated', 'shared text')"
        )
        beam.conn.execute(
            "INSERT INTO memory_validations "
            "(memory_id, validator, action, new_content, note) "
            "VALUES ('other', 'llm_conflict', 'invalidated', 'shared text', ?)",
            (json.dumps({"replacement_id": "shared"}),),
        )
        beam.conn.commit()

        assert beam.forget_working("shared") is True

        rows = {
            row["memory_id"]: row["new_content"]
            for row in beam.conn.execute(
                "SELECT memory_id, new_content FROM memory_validations"
            )
        }
        assert rows == {"shared": "shared text", "other": "shared text"}
    finally:
        beam.conn.close()


def test_trim_removes_sleep_conflict_text_from_memory_validations(tmp_path, monkeypatch):
    import mnemosyne.core.beam as beam_module

    monkeypatch.setenv("MNEMOSYNE_NO_EMBEDDINGS", "1")
    monkeypatch.setattr(beam_module, "WORKING_MEMORY_MAX_ITEMS", 1)
    beam = BeamMemory(session_id="owner", db_path=tmp_path / "trim.db")
    try:
        trimmed_id = beam.remember(
            "old memory text for trim", source="conversation", scope="global"
        )
        beam.conn.execute(
            "INSERT INTO memory_validations "
            "(memory_id, validator, action, new_content) "
            "VALUES (?, 'llm_conflict', 'invalidated', ?)",
            (trimmed_id, "old memory text for trim"),
        )
        beam.conn.execute(
            "INSERT INTO memory_validations "
            "(memory_id, validator, action, new_content, note) "
            "VALUES ('replacement', 'llm_conflict', 'invalidated', ?, ?)",
            ("old memory text for trim",
             json.dumps({"replacement_id": trimmed_id})),
        )
        beam.conn.execute(
            "UPDATE working_memory SET timestamp = ? WHERE id = ?",
            ("2020-01-01T00:00:00+00:00", trimmed_id),
        )
        beam.conn.commit()

        beam.remember("new memory text stays", source="conversation", scope="global")

        assert beam.conn.execute(
            "SELECT COUNT(*) FROM working_memory WHERE id = ?", (trimmed_id,)
        ).fetchone()[0] == 0
        assert beam.conn.execute(
            "SELECT COUNT(*) FROM memory_validations WHERE memory_id = ?",
            (trimmed_id,),
        ).fetchone()[0] == 0
        row = beam.conn.execute(
            "SELECT new_content FROM memory_validations WHERE memory_id = 'replacement'"
        ).fetchone()
        assert row["new_content"] is None
    finally:
        beam.conn.close()


def test_mcp_validate_delete_clears_old_validation_text(tmp_path, monkeypatch):
    monkeypatch.setenv("MNEMOSYNE_NO_EMBEDDINGS", "1")
    beam = BeamMemory(session_id="owner", db_path=tmp_path / "validate_delete.db")
    try:
        mid = beam.remember("stale fact to delete", source="conversation")
        beam.conn.execute(
            "INSERT INTO memory_validations "
            "(memory_id, validator, action, new_content) "
            "VALUES (?, 'validator', 'update', 'old validation text')",
            (mid,),
        )
        beam.conn.execute(
            "INSERT INTO memory_validations "
            "(memory_id, validator, action, new_content, note) "
            "VALUES ('other', 'llm_conflict', 'invalidated', 'old validation text', ?)",
            (json.dumps({"replacement_id": mid}),),
        )
        beam.conn.commit()
        memory = SimpleNamespace(beam=beam)
        with patch("mnemosyne.mcp_tools._create_instance", return_value=memory):
            result = mcp_tools.handle_tool_call(
                "mnemosyne_validate",
                {"memory_id": mid, "action": "delete", "validator": "validator"},
            )

        assert result["status"] == "validation_delete"
        assert [tuple(row) for row in beam.conn.execute(
            "SELECT action, new_content FROM memory_validations WHERE memory_id = ?",
            (mid,),
        )] == [("delete", None)]
        row = beam.conn.execute(
            "SELECT new_content FROM memory_validations WHERE memory_id = 'other'"
        ).fetchone()
        assert row["new_content"] is None
    finally:
        beam.conn.close()


def test_mcp_validate_delete_keeps_history_for_surviving_episodic_parent(
    tmp_path, monkeypatch,
):
    monkeypatch.setenv("MNEMOSYNE_NO_EMBEDDINGS", "1")
    beam = BeamMemory(session_id="owner", db_path=tmp_path / "validate_shared.db")
    try:
        mid = beam.remember("shared working copy", source="conversation")
        beam.conn.execute(
            "INSERT INTO episodic_memory (id, content, session_id, scope) "
            "VALUES (?, 'summary', ?, 'session')",
            (mid, beam.session_id),
        )
        beam.conn.execute(
            "INSERT INTO memory_validations "
            "(memory_id, validator, action, new_content) "
            "VALUES (?, 'validator', 'update', 'shared validation text')",
            (mid,),
        )
        beam.conn.commit()
        memory = SimpleNamespace(beam=beam)
        with patch("mnemosyne.mcp_tools._create_instance", return_value=memory):
            result = mcp_tools.handle_tool_call(
                "mnemosyne_validate",
                {"memory_id": mid, "action": "delete", "validator": "validator"},
            )

        assert result["status"] == "validation_delete"
        rows = [tuple(row) for row in beam.conn.execute(
            "SELECT action, new_content FROM memory_validations WHERE memory_id = ?",
            (mid,),
        )]
        assert ("update", "shared validation text") in rows
        assert beam.conn.execute(
            "SELECT COUNT(*) FROM episodic_memory WHERE id = ?", (mid,)
        ).fetchone()[0] == 1
    finally:
        beam.conn.close()


def test_legacy_only_forget_clears_validation_history(tmp_path):
    memory = Mnemosyne(session_id="owner", db_path=tmp_path / "legacy.db")
    try:
        conn = memory.conn
        conn.execute(
            "INSERT INTO memories (id, content, session_id) "
            "VALUES ('legacy-only', 'legacy secret', 'owner')"
        )
        conn.execute(
            "INSERT INTO memory_validations "
            "(memory_id, validator, action, new_content) "
            "VALUES ('legacy-only', 'legacy', 'update', 'legacy secret')"
        )
        conn.execute(
            "INSERT INTO memory_validations "
            "(memory_id, validator, action, new_content, note) "
            "VALUES ('other', 'llm_conflict', 'invalidated', 'legacy secret', ?)",
            (json.dumps({"replacement_id": "legacy-only"}),),
        )
        conn.commit()

        memory.forget("legacy-only")

        assert conn.execute(
            "SELECT COUNT(*) FROM memories WHERE id = 'legacy-only'"
        ).fetchone()[0] == 0
        assert conn.execute(
            "SELECT COUNT(*) FROM memory_validations WHERE memory_id = 'legacy-only'"
        ).fetchone()[0] == 0
        row = conn.execute(
            "SELECT new_content FROM memory_validations WHERE memory_id = 'other'"
        ).fetchone()
        assert row["new_content"] is None
    finally:
        memory.conn.close()

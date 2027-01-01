"""Portable JSON preserves BEAM classification and degradation state (#1634)."""

import json
import sqlite3

from mnemosyne.core.beam import BeamMemory
from mnemosyne.core.memory import Mnemosyne


def _rows(path, working_id, episodic_id):
    with sqlite3.connect(path) as conn:
        working = conn.execute(
            "SELECT memory_type, channel_id, trust_tier FROM working_memory WHERE id = ?",
            (working_id,),
        ).fetchone()
        episodic = conn.execute(
            "SELECT memory_type, tier, channel_id, trust_tier "
            "FROM episodic_memory WHERE id = ?",
            (episodic_id,),
        ).fetchone()
    return working, episodic


def test_beam_dict_restores_fields_and_legacy_defaults(tmp_path):
    source = BeamMemory(session_id="portable", db_path=tmp_path / "source.db")
    working_id = source.remember("I prefer tea over coffee", memory_type="preference")
    assert working_id is not None
    episodic_id = source.consolidate_to_episodic(
        "prefers tea", [working_id], source="sleep_consolidation", tier=2
    )
    assert episodic_id is not None
    data = source.export_to_dict()
    assert data["working_memory"][0]["memory_type"] == "preference"
    assert data["episodic_memory"][0]["memory_type"] == "fact"
    assert data["episodic_memory"][0]["tier"] == 2

    target = BeamMemory(session_id="portable", db_path=tmp_path / "target.db")
    first = target.import_from_dict(data)
    assert first["working_memory"]["inserted"] == 1
    assert first["episodic_memory"]["inserted"] == 1
    assert _rows(target.db_path, working_id, episodic_id) == _rows(
        source.db_path, working_id, episodic_id
    )
    skipped = target.import_from_dict(data)
    assert skipped["working_memory"]["skipped"] == 1
    assert skipped["episodic_memory"]["skipped"] == 1
    with target.conn:
        target.conn.execute(
            "UPDATE working_memory SET memory_type = 'unknown' WHERE id = ?", (working_id,)
        )
        target.conn.execute(
            "UPDATE episodic_memory SET memory_type = 'unknown', tier = 1 WHERE id = ?",
            (episodic_id,),
        )
    forced = target.import_from_dict(data, force=True)
    assert forced["working_memory"]["overwritten"] == 1
    assert forced["episodic_memory"]["overwritten"] == 1
    restored_working, restored_episodic = _rows(target.db_path, working_id, episodic_id)
    assert restored_working[0] == "preference"
    assert restored_episodic[:2] == ("fact", 2)

    for section in ("working_memory", "episodic_memory"):
        data[section][0].pop("memory_type")
        data[section][0].pop("channel_id")
        data[section][0].pop("trust_tier")
    data["episodic_memory"][0].pop("tier")
    legacy = BeamMemory(session_id="portable", db_path=tmp_path / "legacy.db")
    legacy.import_from_dict(data)
    assert _rows(legacy.db_path, working_id, episodic_id) == (
        ("unknown", None, "STATED"),
        ("unknown", 1, None, "STATED"),
    )


def test_file_roundtrip_preserves_fields_and_reports_actual_omissions(tmp_path):
    source = Mnemosyne(
        session_id="portable", db_path=tmp_path / "source-file.db", channel_id="writer"
    )
    working_id = source.remember("I prefer tea over coffee")
    assert working_id is not None
    episodic_id = source.beam.consolidate_to_episodic(
        "prefers tea", [working_id], source="sleep_consolidation", tier=2
    )
    assert episodic_id is not None
    before = _rows(source.db_path, working_id, episodic_id)
    assert before == (("preference", "writer", "STATED"), ("fact", 2, "writer", "DERIVED"))

    file = tmp_path / "portable.json"
    result = source.export_to_file(str(file))
    data = json.loads(file.read_text(encoding="utf-8"))
    for section, keys in (
        ("working_memory", ("memory_type", "channel_id")),
        ("episodic_memory", ("memory_type", "tier", "channel_id", "trust_tier")),
    ):
        assert all(key in data[section][0] for key in keys)
        partial = next(
            (entry for entry in result["partial_surfaces"] if entry["section"] == section),
            None,
        )
        if partial:
            assert not ({field["field"] for field in partial["omitted_fields"]} & set(keys))
        assert data["mnemosyne_export"]["completeness"]["partial_surfaces"] == result[
            "partial_surfaces"
        ]

    target = Mnemosyne(session_id="portable", db_path=tmp_path / "target-file.db")
    target.import_from_file(str(file))
    assert _rows(target.db_path, working_id, episodic_id) == before

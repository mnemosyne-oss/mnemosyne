import json

import pytest

from mnemosyne.core import filters
from mnemosyne.core.beam import BeamMemory
from mnemosyne.core.memory import Mnemosyne

PASSWORD = "SyntheticHorse92!"
API_KEY = "sk-" + "A" * 24
CONTENT = "A harmless deployment note"


@pytest.fixture
def memory(tmp_path):
    return BeamMemory(session_id="metadata-test", db_path=str(tmp_path / "memory.db"))


def stored_metadata(memory, memory_id):
    return json.loads(memory.conn.execute(
        "SELECT metadata_json FROM working_memory WHERE id = ?", (memory_id,)
    ).fetchone()[0])


def write(memory, metadata, batch):
    return (memory.remember_batch([{"content": CONTENT, "metadata": metadata}])[0]
            if batch else memory.remember(CONTENT, metadata=metadata))


@pytest.mark.parametrize("metadata", [
    {"password": PASSWORD}, {"nested": {"note": "password: " + PASSWORD}},
    {"nested": {"note": API_KEY}}, {"nested": [{"values": ["safe value", "password: " + PASSWORD]}]},
    {"password": {"entries": [{"value": PASSWORD}]}}, {"nested": {"DB_PASS": PASSWORD}},
])
def test_strict_rejects_secrets_in_metadata(memory, monkeypatch, metadata):
    monkeypatch.setenv("MNEMOSYNE_WRITE_CLASSIFIER", "strict")
    assert memory.remember(CONTENT, metadata=metadata) is None
    assert memory.conn.execute("SELECT count(*) FROM working_memory").fetchone()[0] == 0


def test_strict_scans_shared_lists_with_each_key_context(memory, monkeypatch):
    monkeypatch.setenv("MNEMOSYNE_WRITE_CLASSIFIER", "strict")
    shared = [PASSWORD]
    assert memory.remember(CONTENT, metadata={"description": shared, "password": shared}) is None


def test_strict_batch_preserves_positions(memory, monkeypatch):
    monkeypatch.setenv("MNEMOSYNE_WRITE_CLASSIFIER", "strict")
    safe = {"nested": ["release details", {"count": 2}]}
    result = memory.remember_batch([
        {"content": "First harmless deployment note", "metadata": safe},
        {"content": "password: " + PASSWORD},
        {"content": "Second harmless deployment note", "metadata": {"password": PASSWORD}},
        {"content": "Third harmless deployment note", "metadata": {"notes": [{"key": API_KEY}]}},
        {"content": "Fourth harmless deployment note", "metadata": {"password": {"value": PASSWORD}}},
        {"content": "Fifth harmless deployment note"},
    ])
    assert result[0] is not None and result[1:5] == [None] * 4 and result[5] is not None
    assert stored_metadata(memory, result[0]) == safe
    assert memory.conn.execute("SELECT count(*) FROM working_memory").fetchone()[0] == 2


@pytest.mark.parametrize("batch", [False, True])
def test_strict_preserves_non_secret_noise_like_metadata(memory, monkeypatch, batch):
    monkeypatch.setenv("MNEMOSYNE_WRITE_CLASSIFIER", "strict")
    monkeypatch.setenv("MNEMOSYNE_IGNORE_PATTERNS", "^exclude-this-value$")
    metadata = {"values": ["TODO follow up", "ok", "", " ", "exclude-this-value",
                           "log line without sentences\n" * 60]}
    memory_id = write(memory, metadata, batch)
    assert memory_id is not None
    assert stored_metadata(memory, memory_id) == metadata


@pytest.mark.parametrize("mode", ["warn", "off"])
@pytest.mark.parametrize("batch", [False, True])
def test_non_strict_preserves_metadata_without_logging_secrets(memory, monkeypatch, caplog, mode, batch):
    monkeypatch.setenv("MNEMOSYNE_WRITE_CLASSIFIER", mode)
    monkeypatch.setenv("MNEMOSYNE_IGNORE_PATTERNS", "^exclude-this-value$")
    caplog.set_level("DEBUG")
    metadata = {"nested": [{"password": {"value": PASSWORD}}, API_KEY, "exclude-this-value"]}
    memory_id = write(memory, metadata, batch)
    assert memory_id is not None
    assert stored_metadata(memory, memory_id) == metadata
    assert PASSWORD not in caplog.text and API_KEY not in caplog.text


@pytest.mark.parametrize("mode,batch", [("strict", False), ("strict", True),
                                        ("warn", False), ("off", True)])
def test_circular_metadata_still_raises_value_error(memory, monkeypatch, mode, batch):
    monkeypatch.setenv("MNEMOSYNE_WRITE_CLASSIFIER", mode)
    metadata = {"password": PASSWORD} if batch else {}
    metadata["self"] = metadata
    with pytest.raises(ValueError, match="Circular reference"):
        write(memory, metadata, batch)


def test_strict_metadata_rejection_precedes_deduplication(memory, monkeypatch):
    monkeypatch.setenv("MNEMOSYNE_WRITE_CLASSIFIER", "strict")
    original = memory.remember(CONTENT, metadata={"note": "release details"})
    assert original is not None
    assert memory.remember(CONTENT, metadata={"password": PASSWORD}) is None
    assert stored_metadata(memory, original) == {"note": "release details"}


def test_facade_strict_metadata_rejection_prevents_both_writes(tmp_path, monkeypatch):
    monkeypatch.setenv("MNEMOSYNE_WRITE_CLASSIFIER", "strict")
    memory = Mnemosyne(session_id="facade-test", db_path=tmp_path / "facade.db")
    assert memory.remember(CONTENT, metadata={"password": PASSWORD}) is None
    assert memory.conn.execute("SELECT count(*) FROM working_memory").fetchone()[0] == 0
    assert memory.conn.execute("SELECT count(*) FROM memories").fetchone()[0] == 0


def test_explicit_policy_and_internal_exemption_apply_to_metadata(memory, monkeypatch):
    monkeypatch.setenv("MNEMOSYNE_WRITE_CLASSIFIER", "off")
    strict_policy = filters.make_write_policy([], "strict")
    metadata = {"password": PASSWORD}
    assert memory.remember("First harmless note", metadata=metadata, _write_policy=strict_policy) is None
    memory_id = memory.remember("Second harmless note", metadata=metadata, _write_policy=strict_policy,
                                _write_kind=filters._RESTORE_WRITE_CAPABILITY)
    assert memory_id is not None and stored_metadata(memory, memory_id) == metadata

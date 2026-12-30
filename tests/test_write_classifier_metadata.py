import base64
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


@pytest.mark.parametrize("batch", [False, True])
def test_strict_classifies_dictionary_keys_independently(memory, monkeypatch, batch):
    monkeypatch.setenv("MNEMOSYNE_WRITE_CLASSIFIER", "strict")
    monkeypatch.setattr(
        filters, "detect_secrets",
        lambda text: ["synthetic_classification"] if text == "blocked-label" else [],
    )

    assert write(memory, {"nested": {"blocked-label": 2}}, batch) is None
    assert memory.conn.execute("SELECT count(*) FROM working_memory").fetchone()[0] == 0

    safe_metadata = {"nested": {"count": 2}}
    memory_id = write(memory, safe_metadata, batch)
    assert memory_id is not None
    assert stored_metadata(memory, memory_id) == safe_metadata


@pytest.mark.parametrize("batch", [False, True])
@pytest.mark.parametrize("number", [12345678, 8.25])
def test_strict_classifies_numeric_metadata_with_enclosing_key(memory, monkeypatch, batch, number):
    monkeypatch.setenv("MNEMOSYNE_WRITE_CLASSIFIER", "strict")
    flagged = {str(number), f"review_marker={number}"}
    monkeypatch.setattr(
        filters, "detect_secrets",
        lambda text: ["synthetic_classification"] if text in flagged else [],
    )

    assert write(memory, {"review_marker": [{"value": number}]}, batch) is None
    assert memory.conn.execute("SELECT count(*) FROM working_memory").fetchone()[0] == 0

    safe_metadata = {"measurements": [{"value": number}]}
    memory_id = write(memory, safe_metadata, batch)
    assert memory_id is not None
    assert stored_metadata(memory, memory_id) == safe_metadata


def test_facade_classifies_numeric_metadata_before_sanitization(tmp_path, monkeypatch):
    from mnemosyne.core import content_sanitizer

    monkeypatch.setenv("MNEMOSYNE_WRITE_CLASSIFIER", "strict")
    memory = Mnemosyne(session_id="facade-test", db_path=tmp_path / "facade.db")
    monkeypatch.setattr(
        filters, "detect_secrets",
        lambda text: ["synthetic_classification"] if text == "review_marker=8.25" else [],
    )

    def unexpected_sanitization(content):
        pytest.fail("The facade must reject the write before sanitization")

    monkeypatch.setattr(content_sanitizer, "sanitize_content", unexpected_sanitization)
    assert memory.remember(CONTENT, metadata={"review_marker": 8.25}) is None
    assert memory.conn.execute("SELECT count(*) FROM working_memory").fetchone()[0] == 0
    assert memory.conn.execute("SELECT count(*) FROM memories").fetchone()[0] == 0


@pytest.mark.parametrize("mode", ["strict", "warn", "off"])
@pytest.mark.parametrize("entrypoint", ["single", "batch", "facade"])
def test_normal_numeric_metadata_keeps_its_json_types(tmp_path, monkeypatch, mode, entrypoint):
    monkeypatch.setenv("MNEMOSYNE_WRITE_CLASSIFIER", mode)
    metadata = {
        "retry_count": 12345678,
        "duration": 8.25,
        "complete": False,
        "next_attempt": None,
        "observations": [{"row_count": 123456789}, 4.5, True, None],
    }

    if entrypoint == "facade":
        facade = Mnemosyne(session_id="numeric-metadata", db_path=tmp_path / "memory.db")
        memory = facade.beam
        memory_id = facade.remember(CONTENT, metadata=metadata)
    else:
        memory = BeamMemory(session_id="numeric-metadata", db_path=str(tmp_path / "memory.db"))
        memory_id = write(memory, metadata, batch=entrypoint == "batch")

    assert memory_id is not None
    persisted = stored_metadata(memory, memory_id)
    assert persisted == metadata
    for key, value in metadata.items():
        assert type(persisted[key]) is type(value)
    for saved_value, expected_value in zip(persisted["observations"], metadata["observations"]):
        assert type(saved_value) is type(expected_value)
    assert type(persisted["observations"][0]["row_count"]) is int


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


def test_facade_strict_metadata_rejection_leaves_no_orphan_blob(tmp_path, monkeypatch):
    monkeypatch.setenv("MNEMOSYNE_WRITE_CLASSIFIER", "strict")
    blob_dir = tmp_path / "blobs"
    monkeypatch.setenv("MNEMOSYNE_BLOB_DIR", str(blob_dir))
    memory = Mnemosyne(session_id="facade-blob-test", db_path=tmp_path / "facade.db")
    raw = b"\x89PNG header fake binary data for test"
    content = "data:image/png;base64," + base64.b64encode(raw).decode()
    assert memory.remember(content, metadata={"password": PASSWORD}) is None
    assert not blob_dir.exists() or not any(p.is_file() for p in blob_dir.rglob("*"))
    assert memory.conn.execute("SELECT count(*) FROM working_memory").fetchone()[0] == 0
    assert memory.conn.execute("SELECT count(*) FROM memories").fetchone()[0] == 0


@pytest.mark.parametrize("batch", [False, True])
def test_strict_rejects_secret_inside_tuple_before_any_write(memory, monkeypatch, batch):
    monkeypatch.setenv("MNEMOSYNE_WRITE_CLASSIFIER", "strict")
    assert write(memory, {"nested": ("safe", "password: " + PASSWORD)}, batch) is None
    assert memory.conn.execute("SELECT count(*) FROM working_memory").fetchone()[0] == 0


@pytest.mark.parametrize("batch", [False, True])
def test_strict_accepts_safe_container_shared_under_two_keys(memory, monkeypatch, batch):
    monkeypatch.setenv("MNEMOSYNE_WRITE_CLASSIFIER", "strict")
    shared = ["release details"]
    metadata = {"a": shared, "b": shared}
    memory_id = write(memory, metadata, batch)
    assert memory_id is not None
    assert stored_metadata(memory, memory_id) == metadata


def test_strict_all_rejected_batch_skips_sql_embeddings_and_enrichment(memory, monkeypatch):
    monkeypatch.setenv("MNEMOSYNE_WRITE_CLASSIFIER", "strict")
    calls, sql = [], []
    monkeypatch.setattr("mnemosyne.core.embeddings.available", lambda: True)
    monkeypatch.setattr("mnemosyne.core.embeddings.embed", lambda texts: calls.append("embed"))
    monkeypatch.setattr(BeamMemory, "_add_temporal_triple", lambda *a, **k: calls.append("enrich"))
    monkeypatch.setattr(BeamMemory, "_ingest_graph_and_veracity", lambda *a, **k: calls.append("enrich"))
    memory.conn.set_trace_callback(sql.append)
    result = memory.remember_batch([
        {"content": CONTENT, "metadata": {"password": PASSWORD}},
        {"content": CONTENT, "metadata": {"nested": {"note": API_KEY}}},
    ])
    assert result == [None, None] and calls == [] and sql == []
    assert memory.conn.execute("SELECT count(*) FROM working_memory").fetchone()[0] == 0


def test_explicit_policy_and_internal_exemption_apply_to_metadata(memory, monkeypatch):
    monkeypatch.setenv("MNEMOSYNE_WRITE_CLASSIFIER", "off")
    strict_policy = filters.make_write_policy([], "strict")
    metadata = {"password": PASSWORD}
    assert memory.remember("First harmless note", metadata=metadata, _write_policy=strict_policy) is None
    memory_id = memory.remember("Second harmless note", metadata=metadata, _write_policy=strict_policy,
                                _write_kind=filters._RESTORE_WRITE_CAPABILITY)
    assert memory_id is not None and stored_metadata(memory, memory_id) == metadata

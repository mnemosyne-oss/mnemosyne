"""Failure-note reader regressions using synthetic private banks only."""

import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from mnemosyne_hermes import MnemosyneMemoryProvider, failure_assist
from mnemosyne_hermes.failure_match import match_note
from mnemosyne_hermes.failure_recall import recall_for

NOTE = "For connection timeout always retry the network endpoint with exponential backoff."
PRIMARY = {"agent_context": "primary", "platform": "cli"}


@pytest.mark.parametrize(
    "metadata, expected",
    [({"confidence": 0.95}, NOTE), ({"confidence": 0.1}, ""), ({"status": "retracted"}, "")],
)
def test_stored_metadata_reaches_match_gate(tmp_path, monkeypatch, metadata, expected):
    from mnemosyne.core import embeddings

    monkeypatch.setattr(embeddings, "available", lambda: False)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    provider = MnemosyneMemoryProvider()
    provider.initialize("reader", hermes_home=str(tmp_path), **PRIMARY)
    try:
        key = provider._beam.remember(
            NOTE,
            source="preference",
            scope="session",
            importance=0.95,
            veracity="stated",
            metadata=metadata,
        )
        assert key
        with ThreadPoolExecutor(max_workers=1) as pool:
            rows = pool.submit(recall_for, provider, "connection timeout").result()
        hit = next(row for row in rows if row["id"] == key)
        assert metadata.items() <= hit["metadata"].items()
        assert match_note("timeout", rows, "") == expected
    finally:
        provider.shutdown()


LONG_NOTE = (
    "For connection timeout always retry the network endpoint. "
    + "Record each attempt in the local diagnostics log. " * 11
    + "Use exponential backoff between attempts."
)


@pytest.fixture
def real_bank(tmp_path, monkeypatch):
    """A real provider and BeamMemory on a throwaway bank, without embeddings."""
    from mnemosyne.core import beam, embeddings

    monkeypatch.setattr(embeddings, "available", lambda: False)
    monkeypatch.setattr(beam, "RECALL_CONTENT_CAP", 500)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    provider = MnemosyneMemoryProvider()
    provider.initialize("reader", hermes_home=str(tmp_path), **PRIMARY)

    def remember(note):
        key = provider._beam.remember(
            note, source="preference", scope="session", importance=0.95, veracity="stated"
        )
        assert key
        return key

    def recall():
        with ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(recall_for, provider, "connection timeout").result()

    try:
        yield provider, remember, recall
    finally:
        provider.shutdown()


@pytest.mark.parametrize(
    "note, delivered",
    [
        (LONG_NOTE, True),
        # Text past the recall cap must still reach the trust gates.
        (LONG_NOTE + " This advice is obsolete.", False),
        (LONG_NOTE + " Then set password: synthetic-value", False),
        # Over the note bound: rejected whole, never delivered cut short.
        (LONG_NOTE + " Keep the log." * 60, False),
    ],
    ids=["full", "retracted-tail", "sensitive-tail", "oversized"],
)
def test_capped_recall_is_judged_on_full_stored_note(real_bank, note, delivered):
    provider, remember, recall = real_bank
    key = remember(note)
    native = provider._beam.recall("connection timeout", _track_recall=False)
    assert next(row for row in native if row["id"] == key)["content"] == note[:500]

    rows = recall()
    assert next(row for row in rows if row["id"] == key)["content"] == note
    assert match_note("timeout", rows, "") == (note if delivered else "")


@pytest.mark.parametrize(
    "changed",
    ["Changed. " + LONG_NOTE, LONG_NOTE[:100]],
    ids=["different-prefix", "shortened"],
)
def test_note_changed_after_search_is_dropped(real_bank, monkeypatch, changed):
    from mnemosyne.core.beam import BeamMemory

    provider, remember, recall = real_bank
    key = remember(LONG_NOTE)
    search = BeamMemory.recall

    def search_then_change(self, *args, **kwargs):
        rows = search(self, *args, **kwargs)
        assert any(row["id"] == key for row in rows)
        self.conn.execute("UPDATE working_memory SET content = ? WHERE id = ?", (changed, key))
        self.conn.commit()
        return rows

    monkeypatch.setattr(BeamMemory, "recall", search_then_change)
    assert recall() == []


def _store(provider, tier, **kwargs):
    beam = provider._beam
    if tier == "working":
        key = beam.remember(
            LONG_NOTE, source="preference", importance=0.95, veracity="stated", **kwargs
        )
    else:
        key = beam.consolidate_to_episodic(
            LONG_NOTE, [], source="preference", importance=0.95, veracity="stated", **kwargs
        )
    assert key
    return key


@pytest.mark.parametrize("tier", ["working", "episodic"])
@pytest.mark.parametrize("valid_until", [None, "2999-01-01T00:00:00+00:00"])
def test_current_note_is_delivered_from_its_tier(real_bank, tier, valid_until):
    provider, _, recall = real_bank
    key = _store(provider, tier, valid_until=valid_until)
    hit = next(row for row in recall() if row["id"] == key)
    assert (hit["tier"], hit["content"]) == (tier, LONG_NOTE)


@pytest.mark.parametrize("tier", ["working", "episodic"])
@pytest.mark.parametrize("stage", ["recall", "get"])
@pytest.mark.parametrize("how", ["expired", "replaced", "superseded-only"])
def test_note_invalidated_after_search_is_dropped(real_bank, monkeypatch, tier, stage, how):
    from mnemosyne.core.beam import BeamMemory

    provider, remember, recall = real_bank
    key = _store(provider, tier)
    replacement = remember("Blue paint dries overnight.")
    native = getattr(BeamMemory, stage)
    fired = []

    def read_then_invalidate(self, *args, **kwargs):
        result = native(self, *args, **kwargs)
        found = result if stage == "recall" else [result]
        if not fired and any(row and row["id"] == key for row in found):
            fired.append(key)
            # The provider's own connection, as a concurrent writer would use.
            writer = provider._beam
            assert writer.conn is not self.conn
            if how == "superseded-only":
                writer.conn.execute(
                    f"UPDATE {tier}_memory SET superseded_by = ? WHERE id = ?",
                    (replacement, key),
                )
                writer.conn.commit()
            else:
                assert writer.invalidate(key, replacement if how == "replaced" else None)
        return result

    monkeypatch.setattr(BeamMemory, stage, read_then_invalidate)
    rows = recall()
    assert fired == [key]
    assert rows is not None
    assert key not in {row["id"] for row in rows}


def test_live_row_in_other_tier_does_not_vouch_for_invalid_hit(real_bank, monkeypatch):
    from mnemosyne.core.beam import BeamMemory

    provider, _, recall = real_bank
    key = _store(provider, "working")
    search = BeamMemory.recall

    def search_then_invalidate(self, *args, **kwargs):
        rows = search(self, *args, **kwargs)
        assert any(row["id"] == key and row["tier"] == "working" for row in rows)
        twin = _store(provider, "episodic")
        writer = provider._beam
        writer.conn.execute("UPDATE episodic_memory SET id = ? WHERE id = ?", (key, twin))
        writer.conn.commit()
        assert writer.invalidate(key, bank="working_memory")
        return rows

    monkeypatch.setattr(BeamMemory, "recall", search_then_invalidate)
    assert recall() == []


@pytest.mark.parametrize("tier", ["working", "episodic"])
@pytest.mark.parametrize(
    "malformed",
    ["{not json", "", "[" * 100_000],
    ids=["syntax", "empty", "too-deep"],
)
def test_malformed_metadata_drops_only_that_row(real_bank, tier, malformed):
    provider, remember, recall = real_bank
    good = remember(NOTE)
    bad = _store(provider, tier)
    conn = provider._beam.conn
    conn.execute(f"UPDATE {tier}_memory SET metadata_json = ? WHERE id = ?", (malformed, bad))
    conn.commit()
    native = provider._beam.recall("connection timeout", _track_recall=False)
    assert {good, bad} <= {row["id"] for row in native}

    rows = recall()
    assert rows is not None
    assert [row["id"] for row in rows] == [good]


@pytest.mark.parametrize("method", ["recall", "get"])
def test_failed_read_is_distinct_from_no_match(real_bank, monkeypatch, method):
    from mnemosyne.core.beam import BeamMemory

    _, remember, recall = real_bank
    assert recall() == []
    remember(LONG_NOTE)

    def fail(*args, **kwargs):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(BeamMemory, method, fail)
    assert recall() is None


def test_open_past_deadline_does_not_block_provider_callback(tmp_path, monkeypatch):
    entered = threading.Event()
    release = threading.Event()
    searched = threading.Event()

    class Beam:
        def __init__(self, session_id, db_path):
            self.session_id = session_id
            self.db_path = db_path
            if threading.current_thread() is not caller:
                entered.set()
                release.wait(10)

        def recall(self, *args, **kwargs):
            searched.set()
            return []

    caller = threading.current_thread()
    monkeypatch.setenv("MNEMOSYNE_FAILURE_ASSIST", "1")
    monkeypatch.setattr(failure_assist, "_DEADLINE_SECONDS", 0.05)
    provider = MnemosyneMemoryProvider.__new__(MnemosyneMemoryProvider)
    provider._active_session_id = "reader"
    provider._beam = Beam("reader", tmp_path / "private.db")
    monkeypatch.setattr(provider, "_resolve_author_identity", lambda: {})
    monkeypatch.setattr(provider, "has_tool", lambda name: True)

    def preview(args):
        provider._beam.session_id = "rotated"
        return "preview"

    monkeypatch.setattr(provider, "_handle_batch", preview)
    assist = failure_assist.FailureAssist(provider)
    assist.arm(PRIMARY)
    assist.start("Inspect the broken connection")
    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            assert (
                assist.transform(
                    tool_name="terminal",
                    result="opaque",
                    session_id="reader",
                    status="error",
                    error_type="TimeoutError",
                )
                is None
            )
            assert entered.wait(2)
            callback = pool.submit(provider.handle_tool_call, "mnemosyne_batch", {"dry_run": True})
            assert callback.result(timeout=2) == "preview"
            worker = assist._worker
            assert worker is not None and worker.is_alive()
        finally:
            release.set()
            if assist._worker is not None:
                assist._worker.join(2)
            assist.disarm()
    assert not worker.is_alive()
    assert not searched.is_set()

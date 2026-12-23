"""Failure-note reader regressions using synthetic private banks only."""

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

"""
Core per-write author identity tests (issue #914 companion).

Contract: remember() accepts optional author_id/author_type that override the
instance identity for THAT write only. Read identity (self.author_id, used by
recall author-scoping) is never mutated. None/omitted -> falls back to
self.author_id (exact legacy behavior).
"""

import os
from pathlib import Path
import tempfile

import pytest

from mnemosyne.core.beam import BeamMemory


@pytest.fixture
def beam():
    tmpdir = Path(tempfile.mkdtemp())
    old = os.environ.get("MNEMOSYNE_DATA_DIR")
    os.environ["MNEMOSYNE_DATA_DIR"] = str(tmpdir)
    bm = BeamMemory(session_id="t")
    yield bm
    if old:
        os.environ["MNEMOSYNE_DATA_DIR"] = old
    else:
        os.environ.pop("MNEMOSYNE_DATA_DIR", None)


class TestPerWriteAuthorIdentity:
    def test_per_write_author_id_stored(self, beam):
        """remember(author_id=...) writes that author, instance stays None."""
        beam.remember("fact one", author_id="agent-x")
        row = beam.conn.execute(
            "SELECT author_id, author_type FROM working_memory WHERE content='fact one'"
        ).fetchone()
        assert row[0] == "agent-x"
        assert beam.author_id is None  # read identity untouched

    def test_per_write_falls_back_to_instance(self, beam):
        """No per-write author -> instance identity (legacy behavior)."""
        bm = BeamMemory(session_id="t", author_id="inst-agent")
        bm.remember("fact two")
        row = bm.conn.execute(
            "SELECT author_id FROM working_memory WHERE content='fact two'"
        ).fetchone()
        assert row[0] == "inst-agent"

    def test_per_write_overrides_instance(self, beam):
        bm = BeamMemory(session_id="t", author_id="inst-agent")
        bm.remember("fact three", author_id="other-agent")
        row = bm.conn.execute(
            "SELECT author_id FROM working_memory WHERE content='fact three'"
        ).fetchone()
        assert row[0] == "other-agent"
        assert bm.author_id == "inst-agent"  # instance unchanged

    def test_per_write_author_type(self, beam):
        beam.remember("fact four", author_id="agent-y", author_type="agent")
        row = beam.conn.execute(
            "SELECT author_id, author_type FROM working_memory WHERE content='fact four'"
        ).fetchone()
        assert tuple(row) == ("agent-y", "agent")

    def test_dedup_update_uses_per_write_author(self, beam):
        """Re-remembering same content with a per-write author upgrades the row."""
        beam.remember("dup fact", author_id="first")
        beam.remember("dup fact", author_id="second")
        row = beam.conn.execute(
            "SELECT author_id FROM working_memory WHERE content='dup fact'"
        ).fetchone()
        assert row[0] == "second"

    def test_dedup_explicit_half_replaces_both_author_fields(self, beam):
        """An explicit stamp replaces both columns, including a NULL half."""
        beam.remember("dup pair", author_id="alice", author_type="human")
        beam.remember("dup pair", author_id="bot")
        row = beam.conn.execute(
            "SELECT author_id, author_type FROM working_memory WHERE content='dup pair'"
        ).fetchone()
        assert tuple(row) == ("bot", None)

    def test_dedup_without_stamp_preserves_existing_attribution(self, beam):
        """No per-write stamp keeps the row's existing author pair."""
        bm = BeamMemory(session_id="t", author_id="inst", author_type="agent")
        bm.remember("dup preserve", author_id="alice", author_type="human")
        bm.remember("dup preserve")
        row = bm.conn.execute(
            "SELECT author_id, author_type FROM working_memory WHERE content='dup preserve'"
        ).fetchone()
        assert tuple(row) == ("alice", "human")

    def test_partial_per_write_stamp_does_not_borrow_instance_half(self, beam):
        """Per-write pair is atomic even when the Beam identity is populated."""
        bm = BeamMemory(session_id="t", author_id="reader", author_type="profile")
        bm.remember("partial pair", author_id="op")
        row = bm.conn.execute(
            "SELECT author_id, author_type FROM working_memory WHERE content='partial pair'"
        ).fetchone()
        assert tuple(row) == ("op", None)
        assert (bm.author_id, bm.author_type) == ("reader", "profile")

    def test_batch_per_write_author(self, beam):
        """remember_batch items honor per-item author_id."""
        bm = BeamMemory(session_id="t")
        bm.remember_batch([
            {"content": "b1", "author_id": "a1"},
            {"content": "b2"},
        ])
        rows = dict(bm.conn.execute(
            "SELECT content, author_id FROM working_memory WHERE content IN ('b1','b2')"
        ).fetchall())
        assert rows["b1"] == "a1"
        assert rows["b2"] is None

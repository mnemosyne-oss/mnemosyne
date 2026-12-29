"""A dropped Mnemosyne instance must release its claim on the cached handle.

Each instance built while another one is alive gets a SQLite handle of its own
(#1584). An instance that only the cycle collector can free still counts as
alive, so callers that build one per request (the MCP server) opened a new
handle every time and paid for the periodic full collection.
"""

import gc
import weakref

import pytest

from mnemosyne.core.memory import Mnemosyne
from mnemosyne.core.streaming import EventType


@pytest.fixture
def no_cycle_gc():
    gc.collect()
    gc.disable()
    try:
        yield
    finally:
        gc.enable()


def test_dropped_instance_is_freed_without_the_cycle_collector(tmp_path, no_cycle_gc):
    mem = Mnemosyne(db_path=tmp_path / "m.db")
    mem.remember("apples are red")
    mem.recall("apples")
    wrapper, beam = weakref.ref(mem), weakref.ref(mem.beam)

    del mem

    assert wrapper() is None
    assert beam() is None


def test_sequential_instances_reuse_one_handle(tmp_path, no_cycle_gc):
    path = tmp_path / "m.db"
    first = Mnemosyne(db_path=path).conn

    for _ in range(3):
        assert Mnemosyne(db_path=path).conn is first


def test_live_instances_still_get_their_own_handle(tmp_path):
    path = tmp_path / "m.db"
    first = Mnemosyne(db_path=path)
    second = Mnemosyne(db_path=path)

    assert first.conn is not second.conn


def test_stream_still_receives_events(tmp_path):
    mem = Mnemosyne(db_path=tmp_path / "m.db")
    seen = []
    mem.stream.on(EventType.MEMORY_ADDED, seen.append)

    mem.remember("apples are red")

    assert len(seen) == 1


def test_stream_outlives_the_wrapper_when_the_beam_is_kept(tmp_path):
    mem = Mnemosyne(db_path=tmp_path / "m.db")
    seen = []
    mem.stream.on(EventType.MEMORY_ADDED, seen.append)
    beam, wrapper = mem.beam, weakref.ref(mem)

    del mem
    assert wrapper() is None  # an initialized stream must not tie a cycle
    beam.remember("pears are green")

    assert len(seen) == 1

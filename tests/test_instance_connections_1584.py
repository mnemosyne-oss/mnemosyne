"""Two live instances built on one thread must not share a SQLite handle (#1584).

A shared handle used from two threads can deadlock the process, so these tests
check the underlying ownership conditions instead of relying on the race.
"""

import sqlite3
import threading

import pytest

from mnemosyne.core import beam as beam_module
from mnemosyne.core.beam import BeamMemory
from mnemosyne.core.memory import Mnemosyne, close_thread_connection


def _handles(memory: Mnemosyne):
    return [memory.conn, memory.beam.conn]


def _in_worker(target):
    """Run ``target`` on a thread with empty connection caches."""
    outcome = {}

    def run():
        try:
            outcome["value"] = target()
        except BaseException as exc:
            outcome["error"] = exc

    thread = threading.Thread(target=run)
    thread.start()
    thread.join(30)
    assert not thread.is_alive()
    if "error" in outcome:
        raise outcome["error"]
    return outcome.get("value")


def test_single_beam_keeps_the_cached_thread_handle(tmp_path):
    db = tmp_path / "m.db"
    beam = BeamMemory(session_id="a", db_path=db)

    assert beam_module._get_connection(db) is beam.conn


def test_second_beam_on_one_thread_gets_its_own_handle(tmp_path):
    db = tmp_path / "m.db"
    first = BeamMemory(session_id="a", db_path=db)
    second = BeamMemory(session_id="b", db_path=db)

    assert second.conn is not first.conn
    for beam in (first, second):
        stores = [beam.annotations, beam.canonical, beam.media]
        stores += [beam.episodic_graph, beam.veracity_consolidator]
        assert all(store.conn is beam.conn for store in stores if store is not None)
    # The caller's cache is put back, so the first handle stays the cached one.
    assert beam_module._get_connection(db) is first.conn


@pytest.mark.parametrize("first_cls", [BeamMemory, Mnemosyne])
@pytest.mark.parametrize("second_cls", [BeamMemory, Mnemosyne])
def test_every_pairing_has_distinct_handles(tmp_path, first_cls, second_cls):
    db = tmp_path / "m.db"
    first = first_cls(session_id="a", db_path=db)
    second = second_cls(session_id="b", db_path=db)

    assert second.conn is not first.conn
    for instance in (first, second):
        if isinstance(instance, Mnemosyne):
            assert instance.beam.conn is instance.conn


def test_uncommitted_write_stays_private_to_its_instance(tmp_path):
    db = tmp_path / "m.db"
    first = BeamMemory(session_id="a", db_path=db)
    second = BeamMemory(session_id="b", db_path=db)

    first.conn.execute(
        "INSERT INTO annotations(memory_id,kind,value) VALUES('m','k','v')"
    )

    assert second.annotations.get_distinct_values("k") == []
    second.conn.commit()
    first.conn.rollback()
    assert second.annotations.get_distinct_values("k") == []


def test_close_thread_connection_releases_every_instance_handle(tmp_path):
    db = tmp_path / "m.db"

    def run():
        first = BeamMemory(session_id="a", db_path=db)
        second = Mnemosyne(session_id="b", db_path=db)
        assert close_thread_connection(db)
        return [first.conn, *_handles(second)]

    for handle in _in_worker(run):
        with pytest.raises(sqlite3.ProgrammingError):
            handle.execute("SELECT 1")


def test_failed_second_instance_releases_its_handle(tmp_path, monkeypatch):
    db = tmp_path / "m.db"
    first = BeamMemory(session_id="a", db_path=db)
    opened = []

    def fail(self):
        opened.append(self.conn)
        self.conn.execute(
            "INSERT INTO annotations(memory_id,kind,value) VALUES('m','k','v')"
        )
        raise RuntimeError("constructor failed")

    monkeypatch.setattr(BeamMemory, "_ensure_e6_schema_with_migration", fail)

    with pytest.raises(RuntimeError, match="constructor failed"):
        BeamMemory(session_id="b", db_path=db)

    assert opened[0] is not first.conn
    with pytest.raises(sqlite3.ProgrammingError):
        opened[0].execute("SELECT 1")
    assert beam_module._get_connection(db) is first.conn
    assert first.annotations.get_distinct_values("k") == []

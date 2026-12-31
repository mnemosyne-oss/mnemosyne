"""Legacy provider: live providers own their SQLite handle (#1582).

Mirrors integrations/hermes/tests/test_provider_private_connection_1582.py for
``hermes_memory_provider``, which builds its Beam on the default data
directory or a profile bank instead of the Hermes home.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

import hermes_memory_provider as legacy
import mnemosyne
import mnemosyne.core.beam as beam_module
import mnemosyne.core.memory as memory_module
from mnemosyne.core.beam import BeamMemory

_FIELDS = ("conn", "db_path")


@pytest.fixture
def caches():
    """Both core thread caches, restored to their exact prior state afterwards."""
    locals_ = [beam_module._thread_local, memory_module._thread_local]
    saved = [(cache, dict(vars(cache))) for cache in locals_]
    yield locals_
    for cache, state in saved:
        vars(cache).clear()
        vars(cache).update(state)


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    path = tmp_path / "mnemosyne-data"
    monkeypatch.setenv("MNEMOSYNE_DATA_DIR", str(path))
    monkeypatch.setenv("MNEMOSYNE_NO_EMBEDDINGS", "1")
    monkeypatch.setenv("MNEMOSYNE_HOST_LLM_ENABLED", "0")
    monkeypatch.delenv("MNEMOSYNE_JOURNAL_MODE", raising=False)
    return path


@pytest.fixture
def make_provider(data_dir, tmp_path):
    made = []

    def make(session, *, isolation=False, **kwargs):
        provider = legacy.MnemosyneMemoryProvider()
        provider.initialize(
            session_id=session, hermes_home=str(tmp_path / "home"),
            agent_identity="alpha", profile_isolation=isolation, **kwargs,
        )
        made.append(provider)
        return provider

    yield make
    handles = [
        beam.conn for provider in made
        for beam in (provider._beam, provider._surface_beam) if beam is not None
    ]
    for provider in made:
        provider.shutdown()
    for handle in handles:
        handle.close()


def _set_absent(caches):
    for cache in caches:
        for field in _FIELDS:
            vars(cache).pop(field, None)


def _install_caller(caches, path: Path, *, write_txn: bool):
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    if write_txn:
        conn.execute("CREATE TABLE caller_rows (x)")
        conn.commit()
        conn.execute("BEGIN IMMEDIATE")
        conn.execute("INSERT INTO caller_rows VALUES (1)")
    for cache in caches:
        cache.conn = conn
        cache.db_path = str(path.resolve())
    return conn


def _assert_cache_state(caches, conn, path):
    for cache in caches:
        if conn is None:
            assert not any(field in vars(cache) for field in _FIELDS)
        else:
            assert cache.conn is conn
            assert cache.db_path == str(path.resolve())


def _provider_db(data_dir, isolation):
    root = data_dir.resolve()
    return root / "banks" / "alpha" / "mnemosyne.db" if isolation else root / "mnemosyne.db"


@pytest.mark.parametrize("isolation", [False, True], ids=["normal", "profile"])
@pytest.mark.parametrize("caller", ["absent", "same_path", "other_path_txn"])
def test_same_thread_providers_get_private_handles(
    make_provider, caches, data_dir, tmp_path, isolation, caller
):
    db = _provider_db(data_dir, isolation)
    caller_path = db if caller == "same_path" else tmp_path / "caller" / "caller.db"
    caller_conn = None
    _set_absent(caches)
    if caller != "absent":
        caller_conn = _install_caller(caches, caller_path, write_txn=caller == "other_path_txn")

    a = make_provider("sess-a", isolation=isolation)
    b = make_provider("sess-b", isolation=isolation)

    assert Path(a._beam.db_path).resolve() == Path(b._beam.db_path).resolve() == db
    assert a._beam.conn is not b._beam.conn
    for provider in (a, b):
        beam = provider._beam
        assert beam.conn is not caller_conn
        stores = [beam.annotations, beam.canonical, beam.media]
        if isolation:
            stores.append(provider._memory)
        assert all(store.conn is beam.conn for store in stores)

    _assert_cache_state(caches, caller_conn, caller_path)
    if caller == "other_path_txn":
        assert caller_conn.in_transaction
        assert caller_conn.execute("SELECT count(*) FROM caller_rows").fetchone()[0] == 1
        caller_conn.rollback()
    if caller_conn is not None:
        caller_conn.close()

    a._beam.conn.execute("BEGIN")
    a._beam.conn.execute("SELECT count(*) FROM annotations").fetchone()
    assert b._beam.annotations.add("m-1582", "mentions", "Kestrel") is not None
    assert b._beam.annotations.query_by_memory("m-1582")
    assert a._beam.conn.in_transaction
    assert not b._beam.conn.in_transaction
    a._beam.conn.rollback()


def test_shared_surface_beams_get_private_handles(make_provider, caches, tmp_path):
    _set_absent(caches)
    surface = tmp_path / "shared" / "mnemosyne.db"
    a = make_provider("sess-a", shared_surface_path=str(surface))
    b = make_provider("sess-b", shared_surface_path=str(surface))
    a._ensure_surface_beam()
    b._ensure_surface_beam()

    handles = [a._beam.conn, b._beam.conn, a._surface_beam.conn, b._surface_beam.conn]
    assert len({id(handle) for handle in handles}) == 4
    _assert_cache_state(caches, None, None)


@pytest.mark.parametrize("isolation", [False, True], ids=["normal", "profile"])
@pytest.mark.parametrize("caller", ["absent", "other_path_txn"])
def test_failed_init_releases_its_write_transaction(
    make_provider, caches, data_dir, tmp_path, monkeypatch, isolation, caller
):
    created = []

    def fail_holding_write_lock(conn):
        created.append(conn)
        conn.execute("BEGIN IMMEDIATE")
        conn.execute("CREATE TABLE failed_init_1582 (x)")
        raise RuntimeError("injected init failure")

    class FailingBeam(BeamMemory):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            fail_holding_write_lock(self.conn)

    class FailingWrapper(memory_module.Mnemosyne):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            fail_holding_write_lock(self.conn)

    if isolation:
        # The legacy provider imports the wrapper through the package export.
        monkeypatch.setattr(memory_module, "Mnemosyne", FailingWrapper)
        monkeypatch.setattr(mnemosyne, "Mnemosyne", FailingWrapper, raising=False)
    else:
        monkeypatch.setattr(legacy, "_get_beam_class", lambda: FailingBeam)

    caller_path = tmp_path / "caller" / "caller.db"
    caller_conn = None
    _set_absent(caches)
    if caller != "absent":
        caller_conn = _install_caller(caches, caller_path, write_txn=True)

    provider = make_provider("sess-fail", isolation=isolation)

    assert provider._beam is None
    assert provider._init_error.__traceback__ is not None
    with pytest.raises(sqlite3.ProgrammingError):
        created[0].execute("SELECT 1")

    probe = sqlite3.connect(str(_provider_db(data_dir, isolation)), timeout=0)
    try:
        probe.execute("BEGIN IMMEDIATE")  # raises at once if the lock leaked
        probe.rollback()
        assert probe.execute(
            "SELECT 1 FROM sqlite_master WHERE name = 'failed_init_1582'"
        ).fetchone() is None
    finally:
        probe.close()

    _assert_cache_state(caches, caller_conn, caller_path)
    if caller_conn is not None:
        assert caller_conn.in_transaction
        assert caller_conn.execute("SELECT count(*) FROM caller_rows").fetchone()[0] == 1
        caller_conn.rollback()
        caller_conn.close()

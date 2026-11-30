"""Regression tests for the read-only diagnostic and transaction boundary."""

from contextlib import closing
import json
from pathlib import Path
import sqlite3

import pytest

from mnemosyne import diagnose
from mnemosyne.core import beam
from mnemosyne.core.memory import Mnemosyne


@pytest.fixture
def bank(tmp_path, monkeypatch):
    monkeypatch.setenv("MNEMOSYNE_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(diagnose, "LOG_DIR", tmp_path / "logs")
    path = tmp_path / "mnemosyne.db"
    return Mnemosyne(session_id="repair-test", db_path=path)


def _seed_vector_gap(memory, memory_id="repair-test-gap", embedding=None):
    pytest.importorskip("numpy")
    pytest.importorskip("sqlite_vec")
    if not beam._wm_vec_available(memory.conn):
        pytest.skip("sqlite-vec vec_working unavailable")
    memory.conn.execute(
        "INSERT INTO working_memory (id, content, source) VALUES (?, 'repair test', 'test')",
        (memory_id,),
    )
    if embedding is None:
        embedding = json.dumps([1.0] + [0.0] * (beam.EMBEDDING_DIM - 1))
    memory.conn.execute(
        "INSERT INTO memory_embeddings (memory_id, embedding_json, model) VALUES (?, ?, 'test')",
        (memory_id, embedding),
    )


def test_core_dry_run_preserves_vector_gap(bank):
    _seed_vector_gap(bank)
    bank.conn.commit()

    payload = diagnose.run_diagnostics(repair_vec_working=True, dry_run=True, db_path=bank.db_path)

    assert Path(payload["log_path"]).is_file()
    checks = {entry["check"]: entry["status"] for entry in payload["entries"]}
    assert checks["vec_working_repair_status"] == "dry_run"
    assert checks["vec_working_missing"] == "1"
    assert bank.conn.execute("SELECT COUNT(*) FROM vec_working").fetchone()[0] == 0


@pytest.mark.parametrize("bank_name", [None, "missing"])
def test_core_dry_run_leaves_missing_bank_uncreated(tmp_path, monkeypatch, bank_name):
    bank_root = tmp_path / "banks-root"
    monkeypatch.setenv("MNEMOSYNE_DATA_DIR", str(bank_root))
    monkeypatch.setattr(diagnose, "LOG_DIR", tmp_path / "logs")

    diagnose.run_diagnostics(repair_vec_working=True, dry_run=True, bank=bank_name)

    assert not (bank_root / "mnemosyne.db").exists()
    assert not (bank_root / "banks").exists()


def test_repair_success_keeps_outer_transaction_pending(bank):
    _seed_vector_gap(bank)
    bank.conn.commit()
    with closing(sqlite3.connect(bank.db_path)) as outer:
        outer.enable_load_extension(True)
        pytest.importorskip("sqlite_vec").load(outer)
        outer.enable_load_extension(False)
        outer.execute("INSERT INTO working_memory (id, content, source) VALUES ('pending', 'test', 'test')")

        result = beam.repair_vec_working(outer)

        assert result["status"] == "repaired"
        assert result["inserted"] == 1
        assert outer.in_transaction
        assert bank.conn.execute("SELECT COUNT(*) FROM vec_working").fetchone()[0] == 0
        outer.rollback()
        assert outer.execute("SELECT id FROM working_memory WHERE id = 'pending'").fetchone() is None
        assert outer.execute("SELECT COUNT(*) FROM vec_working").fetchone()[0] == 0


@pytest.mark.parametrize("pending", [False, True], ids=["owned", "caller-owned"])
def test_repair_failure_leaves_no_partial_vectors(bank, pending):
    _seed_vector_gap(bank, "a-good")
    _seed_vector_gap(bank, "z-bad", "not JSON")
    bank.conn.commit()
    if pending:
        bank.conn.execute("INSERT INTO working_memory (id, content, source) VALUES ('pending', 'test', 'test')")
    attempted_good_insert = []
    bank.conn.set_trace_callback(
        lambda stmt: attempted_good_insert.append(stmt) if "INSERT INTO vec_working(" in stmt else None
    )
    try:
        result = beam.repair_vec_working(bank.conn)
    finally:
        bank.conn.set_trace_callback(None)

    assert result["status"] == "error"
    assert "JSONDecodeError" in result["error"]
    assert attempted_good_insert
    assert bank.conn.execute("SELECT COUNT(*) FROM vec_working").fetchone()[0] == 0
    assert bank.conn.in_transaction is pending
    assert (bank.conn.execute("SELECT id FROM working_memory WHERE id = 'pending'").fetchone() is not None) is pending


@pytest.fixture(params=["hermes_memory_provider", "mnemosyne_hermes"])
def provider(request, bank):
    provider_module = pytest.importorskip(request.param)
    instance = provider_module.MnemosyneMemoryProvider()
    instance._beam = bank.beam
    instance._session_id = "repair-test"
    instance._agent_context = "primary"
    return instance


def test_provider_real_diag_dry_run_preserves_vector_gap(provider, bank):
    _seed_vector_gap(bank)
    bank.conn.commit()

    payload = json.loads(provider.handle_tool_call(
        "mnemosyne_diagnose", {"repair_vec_working": True, "dry_run": True},
    ))

    assert Path(payload["log_path"]).is_file()
    assert payload["active_provider_vec_working_repair"]["status"] == "dry_run"
    assert payload["active_provider_vec_working"]["missing_vec_working_rows"] == 1
    assert bank.conn.execute("SELECT COUNT(*) FROM vec_working").fetchone()[0] == 0


def test_provider_real_diag_repairs_after_other_writer_releases_lock(provider, bank, monkeypatch):
    monkeypatch.setenv("MNEMOSYNE_BUSY_TIMEOUT_MS", "0")
    _seed_vector_gap(bank)
    bank.conn.commit()

    with closing(sqlite3.connect(bank.db_path)) as competing_writer:
        competing_writer.execute("BEGIN IMMEDIATE")
        collision = json.loads(provider.handle_tool_call(
            "mnemosyne_diagnose", {"repair_vec_working": True},
        ))
        failed_repair = collision["active_provider_vec_working_repair"]
        assert failed_repair["status"] == "error"
        assert "database is locked" in failed_repair["error"]
        assert not bank.conn.in_transaction
        competing_writer.rollback()

    payload = json.loads(provider.handle_tool_call("mnemosyne_diagnose", {"repair_vec_working": True}))

    assert payload["active_provider_vec_working_repair"]["status"] == "repaired"
    assert payload["active_provider_vec_working_repair"]["inserted"] == 1
    assert payload["active_provider_vec_working"]["missing_vec_working_rows"] == 0
    assert bank.conn.execute("SELECT COUNT(*) FROM vec_working").fetchone()[0] == 1


@pytest.mark.parametrize("repair", [False, True], ids=["coverage", "dedicated-repair"])
def test_provider_diag_failure_leaves_caller_transaction_pending(provider, bank, monkeypatch, repair):
    active = bank.beam.conn

    def fail(conn, **kwargs):
        if conn is active and repair:
            pytest.fail("explicit repair must use its own connection")
        raise sqlite3.OperationalError("diagnostic failure")

    if repair:
        monkeypatch.setattr(beam, "repair_vec_working", fail)
    else:
        monkeypatch.setattr(beam, "vec_working_coverage", fail)
    active.execute("INSERT INTO working_memory (id, content, source) VALUES ('pending', 'test', 'test')")

    payload = json.loads(provider.handle_tool_call("mnemosyne_diagnose", {"repair_vec_working": repair}))

    assert payload["active_provider_vec_working_error"] == "diagnostic failure"
    assert active.in_transaction
    assert active.execute("SELECT id FROM working_memory WHERE id = 'pending'").fetchone() is not None
    with closing(sqlite3.connect(bank.db_path)) as reader:
        assert reader.execute("SELECT id FROM working_memory WHERE id = 'pending'").fetchone() is None
    active.rollback()

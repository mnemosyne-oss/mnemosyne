"""Diagnostic dry runs must not create or modify the default memory bank.

Regression coverage for issue #1511. Importing ``mnemosyne.core.memory`` used
to run ``init_db()`` at module load, so a read-only diagnostic dry run aimed at
a separate bank still created (or migrated) the default bank as a side effect.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from mnemosyne.core import beam as beam_module

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _fresh_env(tmp_path: Path, **overrides: str) -> dict[str, str]:
    env = os.environ.copy()
    env["MNEMOSYNE_DATA_DIR"] = str(tmp_path / "data")
    env["HERMES_HOME"] = str(tmp_path / "hermes")
    env["HOME"] = str(tmp_path / "home")
    env["MNEMOSYNE_NO_EMBEDDINGS"] = "1"
    for flag in ("MNEMOSYNE_SKIP_EMBEDDINGS", "MNEMOSYNE_EMBEDDINGS_OFF"):
        env.pop(flag, None)
    env.update(overrides)
    return env


def _run_fresh(code: str, tmp_path: Path, **overrides: str):
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        cwd=str(PROJECT_ROOT),
        text=True,
        capture_output=True,
        env=_fresh_env(tmp_path, **overrides),
        check=False,
        timeout=120,
    )


def _digest(path: Path) -> str | None:
    if not path.exists():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_sentinel_bank(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE sentinel (value TEXT NOT NULL)")
        conn.execute("INSERT INTO sentinel (value) VALUES ('keep-me')")
        conn.commit()


def _make_target_bank(target: Path, monkeypatch, *, backfillable: bool = False) -> None:
    """Create a separate bank with one working row and its stored vector."""
    pytest.importorskip("numpy")
    monkeypatch.setenv("MNEMOSYNE_DATA_DIR", str(target.parent / "setup-data"))
    monkeypatch.setenv("MNEMOSYNE_NO_EMBEDDINGS", "1")
    beam = beam_module.BeamMemory(db_path=target, session_id="diag-dry-run")
    if not beam_module._wm_vec_available(beam.conn):
        pytest.skip("sqlite-vec working table unavailable")
    beam.conn.execute(
        "INSERT INTO working_memory "
        "(id, content, source, timestamp, session_id, scope, importance) "
        "VALUES ('wm-target', 'target row', 'test', "
        "'2026-01-01T00:00:00', 'diag-dry-run', 'global', 0.5)"
    )
    vector = [1.0] + [0.0] * (beam_module.EMBEDDING_DIM - 1)
    beam_module._store_working_embedding(beam.conn, "wm-target", vector)
    if backfillable:
        beam.conn.execute("DELETE FROM vec_working")
    beam.conn.commit()
    beam.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    beam.conn.commit()


def _target_counts(target: Path) -> tuple[int, int, int]:
    """Count working rows, fallback embeddings and vec rows in the target."""
    import sqlite_vec

    conn = sqlite3.connect(target)
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    try:
        return tuple(
            conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            for table in ("working_memory", "memory_embeddings", "vec_working")
        )
    finally:
        conn.close()


def _run_diag_dry_run(tmp_path: Path, target: Path):
    return _run_fresh(
        """
        import json
        import os
        from pathlib import Path

        from mnemosyne import diagnose

        diagnose.LOG_DIR = Path(os.environ["DIAG_LOG_DIR"])
        summary = diagnose.run_diagnostics(
            repair_vec_working=True,
            dry_run=True,
            db_path=Path(os.environ["TARGET_DB"]),
        )
        statuses = {
            entry["check"]: entry["status"]
            for entry in summary["entries"]
            if entry["check"].startswith("vec_working")
        }
        print(json.dumps(statuses))
        """,
        tmp_path,
        DIAG_LOG_DIR=str(tmp_path / "logs"),
        TARGET_DB=str(target),
    )


def test_importing_memory_module_does_not_create_default_bank(tmp_path):
    default_db = tmp_path / "data" / "mnemosyne.db"
    result = _run_fresh("import mnemosyne.core.memory", tmp_path)

    assert result.returncode == 0, result.stderr
    assert not default_db.exists()


def test_importing_memory_module_leaves_existing_default_bank_unchanged(tmp_path):
    default_db = tmp_path / "data" / "mnemosyne.db"
    _write_sentinel_bank(default_db)
    before = _digest(default_db)

    result = _run_fresh("import mnemosyne.core.memory", tmp_path)

    assert result.returncode == 0, result.stderr
    assert _digest(default_db) == before


@pytest.mark.parametrize("default_bank", ("absent", "sentinel"))
def test_diagnostic_dry_run_with_separate_target_leaves_default_bank_untouched(
    tmp_path, monkeypatch, default_bank
):
    pytest.importorskip("sqlite_vec")
    default_db = tmp_path / "data" / "mnemosyne.db"
    if default_bank == "sentinel":
        _write_sentinel_bank(default_db)
    default_before = _digest(default_db)

    target = tmp_path / "target.db"
    _make_target_bank(target, monkeypatch)
    target_before = _target_counts(target)
    assert target_before == (1, 1, 1)

    result = _run_diag_dry_run(tmp_path, target)

    assert result.returncode == 0, result.stderr
    statuses = json.loads(result.stdout.strip().splitlines()[-1])
    assert statuses["vec_working_repair_status"] == "dry_run"
    assert statuses["vec_working_repair_inserted"] == "0"
    assert _target_counts(target) == target_before
    assert _digest(default_db) == default_before


@pytest.mark.parametrize("default_bank", ("absent", "sentinel"))
def test_diagnostic_dry_run_with_backfillable_target_leaves_default_bank_untouched(
    tmp_path, monkeypatch, default_bank
):
    pytest.importorskip("sqlite_vec")
    default_db = tmp_path / "data" / "mnemosyne.db"
    if default_bank == "sentinel":
        _write_sentinel_bank(default_db)
    default_before = _digest(default_db)

    target = tmp_path / "target.db"
    _make_target_bank(target, monkeypatch, backfillable=True)
    assert _target_counts(target) == (1, 1, 0)

    result = _run_diag_dry_run(tmp_path, target)

    assert result.returncode == 0, result.stderr
    statuses = json.loads(result.stdout.strip().splitlines()[-1])
    assert statuses["vec_working_repair_status"] == "dry_run"
    assert statuses["vec_working_repair_inserted"] == "0"
    assert _target_counts(target)[:2] == (1, 1)
    assert _digest(default_db) == default_before


def test_ordinary_write_still_initializes_a_fresh_bank(tmp_path):
    default_db = tmp_path / "data" / "mnemosyne.db"
    result = _run_fresh(
        """
        from mnemosyne.core.memory import Mnemosyne

        memory = Mnemosyne(session_id="write-path")
        memory_id = memory.remember(
            "fresh bank write path still initializes schema", source="test"
        )
        assert memory_id
        tables = {
            row[0]
            for row in memory.conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
        assert {"working_memory", "episodic_memory", "memories"} <= tables
        print("OK")
        """,
        tmp_path,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().splitlines()[-1] == "OK"
    assert default_db.exists()

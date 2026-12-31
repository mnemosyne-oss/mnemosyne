"""Restore on Windows: new paths work, existing databases are refused (#1600).

The default restore holds its own writer lock on the target, and Windows does
not rename over an open file. ``_WINDOWS`` is patched so the rule is checked on
every platform.
"""

import gzip
import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import pytest

from mnemosyne.dr import recovery


@pytest.fixture(autouse=True)
def _on_windows(monkeypatch):
    monkeypatch.setattr(recovery, "_WINDOWS", True)
    if sys.platform != "win32":
        rename = os.rename

        def windows_rename(source, destination):
            if os.path.exists(destination):
                raise FileExistsError(destination)
            rename(source, destination)

        monkeypatch.setattr(recovery.os, "rename", windows_rename)


def _database(path, value, journal_mode="WAL"):
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as conn:
        conn.execute(f"PRAGMA journal_mode={journal_mode}")
        conn.execute("CREATE TABLE marker(v TEXT)")
        conn.execute("INSERT INTO marker VALUES (?)", (value,))
        conn.commit()
    return path


def _value(path):
    with closing(sqlite3.connect(path)) as conn:
        return conn.execute("SELECT v FROM marker").fetchone()[0]


def _backup(tmp_path, legacy_sql=False):
    source = _database(tmp_path / "source" / "mnemosyne.db", "from backup")
    result = recovery.create_backup(source, tmp_path / "backups")
    backup = Path(result["backup_path"])
    if legacy_sql:
        with closing(sqlite3.connect(source)) as conn:
            dump = "\n".join(conn.iterdump()).encode()
        backup.write_bytes(gzip.compress(dump))
        sidecar = Path(result["metadata_path"])
        metadata = json.loads(sidecar.read_text())
        metadata["backup_checksum"] = hashlib.sha256(backup.read_bytes()).hexdigest()[:16]
        metadata["dump_checksum"] = hashlib.sha256(dump).hexdigest()
        sidecar.write_text(json.dumps(metadata))
    return backup


@pytest.mark.parametrize("legacy_sql", [False, True], ids=["sqlite", "legacy-sql"])
def test_restore_to_a_new_path_works(tmp_path, legacy_sql):
    target = tmp_path / "fresh" / "mnemosyne.db"
    result = recovery.restore_backup(_backup(tmp_path, legacy_sql), target)
    assert result["restored"] is True
    assert _value(target) == "from backup"


@pytest.mark.parametrize("journal_mode", ["WAL", "DELETE"])
@pytest.mark.parametrize("restore", ["restore_backup", "emergency_restore"])
def test_an_existing_database_is_refused_and_left_unchanged(tmp_path, journal_mode, restore):
    backup = _backup(tmp_path)
    target = _database(tmp_path / "live" / "mnemosyne.db", "current", journal_mode)
    before = target.read_bytes()

    with pytest.raises(recovery._WindowsExistingTargetError, match="new path") as caught:
        _run(restore, backup, target)

    assert str(tmp_path) not in str(caught.value)
    assert target.read_bytes() == before
    assert [path.name for path in target.parent.iterdir()] == [target.name]
    with closing(sqlite3.connect(target, timeout=0)) as conn:
        conn.execute("BEGIN IMMEDIATE")  # the restore's own lock is gone


def _run(restore, backup, target):
    if restore == "restore_backup":
        return recovery.restore_backup(backup, target)
    # Emergency restore only picks backups recorded for this target.
    for sidecar in backup.parent.glob("*.json"):
        metadata = json.loads(sidecar.read_text())
        metadata["source_db"] = str(target.resolve())
        sidecar.write_text(json.dumps(metadata))
    return recovery.emergency_restore(backup.parent, target)


def _hot_journal(target, tmp_path):
    """A rollback-journal database whose writer crashed inside a transaction."""
    live = _database(tmp_path / "crashed" / target.name, "current", "DELETE")
    with closing(sqlite3.connect(live)) as conn:
        conn.execute("PRAGMA cache_size=1")
        conn.execute("BEGIN")
        conn.executemany("INSERT INTO marker VALUES (?)", [("x" * 500,)] * 200)
        for suffix in ("", "-journal"):
            shutil.copyfile(f"{live}{suffix}", f"{target}{suffix}")


def _corrupt(target, tmp_path):
    target.write_bytes(b"not a database" * 100)


def _healthy(target, tmp_path):
    _database(target, "competing", "DELETE")


def _files(directory):
    return {path.name: path.read_bytes() for path in directory.iterdir()}


@pytest.mark.parametrize("prepare", [_hot_journal, _corrupt])
@pytest.mark.parametrize("restore", ["restore_backup", "emergency_restore"])
def test_a_damaged_database_is_refused_before_sqlite_opens_it(tmp_path, restore, prepare):
    backup = _backup(tmp_path)
    target = tmp_path / "live" / "mnemosyne.db"
    target.parent.mkdir()
    prepare(target, tmp_path)
    before = _files(target.parent)

    with pytest.raises(recovery._WindowsExistingTargetError):
        _run(restore, backup, target)

    assert _files(target.parent) == before


@pytest.mark.parametrize("restore", ["restore_backup", "emergency_restore"])
def test_a_database_open_in_another_connection_gets_the_guidance(tmp_path, restore):
    backup = _backup(tmp_path)
    target = _database(tmp_path / "live" / "mnemosyne.db", "current")
    with closing(sqlite3.connect(target)) as conn:
        conn.execute("SELECT v FROM marker").fetchone()
        assert target.with_name(target.name + "-wal").exists()
        with pytest.raises(recovery._WindowsExistingTargetError):
            _run(restore, backup, target)
    assert _value(target) == "current"


def test_emergency_restore_recreates_a_missing_database(tmp_path):
    target = tmp_path / "live" / "mnemosyne.db"
    assert _run("emergency_restore", _backup(tmp_path), target)["restored"] is True
    assert _value(target) == "from backup"


def test_emergency_restore_reports_its_own_failed_attempt(tmp_path, monkeypatch):
    """The file a failed attempt left behind is not blamed on the user."""
    backup = _backup(tmp_path)
    recovery.create_backup(tmp_path / "source" / "mnemosyne.db", backup.parent)
    assert len(list(backup.parent.glob("*.db.gz"))) == 2
    monkeypatch.setattr(recovery, "verify_integrity", lambda path: False)
    with pytest.raises(recovery._RestoreRefusedError, match="Post-replace integrity_check") as caught:
        _run("emergency_restore", backup, tmp_path / "live" / "mnemosyne.db")
    assert not isinstance(caught.value, recovery._WindowsExistingTargetError)


@pytest.mark.parametrize("failure", ["checksum", "corrupt_gzip"])
def test_emergency_restore_shows_windows_guidance_after_unwritten_failure(
    tmp_path, monkeypatch, failure
):
    """A competing target created after an earlier non-writing failure still gets guidance."""
    older = _backup(tmp_path)
    newer = Path(
        recovery.create_backup(tmp_path / "source" / "mnemosyne.db", older.parent)["backup_path"]
    )
    target = tmp_path / "live" / "mnemosyne.db"
    target.parent.mkdir()
    for sidecar in older.parent.glob("*.json"):
        metadata = json.loads(sidecar.read_text())
        metadata["source_db"] = str(target.resolve())
        if failure == "checksum" and sidecar == newer.with_suffix(".gz.json"):
            metadata["backup_checksum"] = "0" * len(metadata["backup_checksum"])
        sidecar.write_text(json.dumps(metadata))
    if failure == "corrupt_gzip":
        raw = b"not gzip"
        newer.write_bytes(raw)
        sidecar = newer.with_suffix(".gz.json")
        metadata = json.loads(sidecar.read_text())
        metadata["backup_checksum"] = hashlib.sha256(raw).hexdigest()[:16]
        sidecar.write_text(json.dumps(metadata))

    original_restore = recovery.restore_backup
    calls = 0

    def create_before_second_candidate(backup_path, db_path, *args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            _healthy(target, tmp_path)
        return original_restore(backup_path, db_path, *args, **kwargs)

    monkeypatch.setattr(recovery, "restore_backup", create_before_second_candidate)
    with pytest.raises(recovery._WindowsExistingTargetError, match="new path"):
        recovery.emergency_restore(older.parent, target)

    assert calls == 2
    assert _value(target) == "competing"


def test_emergency_restore_keeps_earlier_error_when_middle_attempt_published(
    tmp_path, monkeypatch
):
    """If any earlier candidate wrote the target, report the refusal rather than blaming the user."""
    first = _backup(tmp_path)
    second = Path(
        recovery.create_backup(tmp_path / "source" / "mnemosyne.db", first.parent)["backup_path"]
    )
    newest = Path(
        recovery.create_backup(tmp_path / "source" / "mnemosyne.db", first.parent)["backup_path"]
    )
    assert len({first, second, newest}) == 3
    target = tmp_path / "live" / "mnemosyne.db"
    for sidecar in first.parent.glob("*.json"):
        metadata = json.loads(sidecar.read_text())
        metadata["source_db"] = str(target.resolve())
        if sidecar == newest.with_suffix(".gz.json"):
            metadata["backup_checksum"] = "0" * len(metadata["backup_checksum"])
        sidecar.write_text(json.dumps(metadata))

    monkeypatch.setattr(recovery, "verify_integrity", lambda path: False)
    with pytest.raises(recovery._RestoreRefusedError, match="checksum mismatch") as caught:
        recovery.emergency_restore(first.parent, target)
    assert not isinstance(caught.value, recovery._WindowsExistingTargetError)


@pytest.mark.parametrize("prepare", [_healthy, _hot_journal, _corrupt])
@pytest.mark.parametrize("step", ["_reject_active_sidecars", "_unique_staged_path", "_fsync_path"])
@pytest.mark.parametrize("legacy_sql", [False, True], ids=["sqlite", "legacy-sql"])
def test_a_database_created_after_the_check_survives(
    tmp_path, monkeypatch, legacy_sql, step, prepare
):
    """``step`` is where in the restore the other process creates it."""
    backup = _backup(tmp_path, legacy_sql)
    target = tmp_path / "fresh" / "mnemosyne.db"
    original, created = getattr(recovery, step), {}

    def run_then_create(*args):
        result = original(*args)
        if not created:
            before = set(target.parent.iterdir())
            prepare(target, tmp_path)
            created.update({
                path.name: path.read_bytes()
                for path in set(target.parent.iterdir()) - before
            })
        return result

    monkeypatch.setattr(recovery, step, run_then_create)
    with pytest.raises(recovery._WindowsExistingTargetError):
        recovery.restore_backup(backup, target)

    assert created
    assert _files(target.parent) == created  # nothing changed, nothing left behind


def test_offline_restore_still_replaces_an_existing_database(tmp_path):
    target = _database(tmp_path / "live" / "mnemosyne.db", "current")
    recovery.restore_backup(_backup(tmp_path), target, offline=True)
    assert _value(target) == "from backup"


@pytest.mark.parametrize("bank", [None, "work"])
def test_the_cli_says_what_to_do_and_it_works(tmp_path, bank):
    backup = _backup(tmp_path)
    data = tmp_path / "data"
    target = _database(
        (data / "banks" / bank if bank else data) / "mnemosyne.db", "current"
    )
    script = (
        "import sys\n"
        "import mnemosyne.dr.recovery as recovery\n"
        "recovery._WINDOWS = True\n"
        "from mnemosyne.cli import cmd_restore\n"
        "cmd_restore(sys.argv[1:])\n"
    )

    def restore(data_dir, bank):
        env = {**os.environ, "MNEMOSYNE_DATA_DIR": str(data_dir), "MNEMOSYNE_NO_EMBEDDINGS": "1"}
        env.pop("MNEMOSYNE_BANK", None)
        if bank:
            env["MNEMOSYNE_BANK"] = bank
        return subprocess.run(
            [sys.executable, "-c", script, str(backup)], env=env, capture_output=True, text=True
        )

    refused = restore(data, bank)
    assert refused.returncode == 1, refused.stderr
    assert refused.stdout == ""
    assert refused.stderr == f"Error: restore_failed: {recovery._WindowsExistingTargetError()}\n"
    assert "MNEMOSYNE_BANK unset" in refused.stderr
    assert _value(target) == "current"

    followed = restore(tmp_path / "fresh", None)
    assert followed.returncode == 0, followed.stderr
    assert _value(tmp_path / "fresh" / "mnemosyne.db") == "from backup"

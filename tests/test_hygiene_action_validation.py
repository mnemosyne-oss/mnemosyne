"""Unknown cleanup overrides must fail before bank access (#1233(e))."""

import json
import os
import sqlite3
import subprocess
import sys

import pytest

from mnemosyne.core.hygiene import NoiseCandidate, clean_noise
from mnemosyne.mcp_tools import _handle_hygiene_clean


ACTION_ERROR = "action must be one of ['archive', 'delete', 'flag', 'keep']"


def candidates():
    return [NoiseCandidate("note", "working_memory", "", 0.1, suggested_action="keep")]


@pytest.mark.parametrize("action", ["bogus", "archve", "", "Archive", None, 1, [], {}])
@pytest.mark.parametrize("nonempty", [False, True])
@pytest.mark.parametrize("dry_run", [False, True])
def test_core_rejects_invalid_action_without_creating_bank(tmp_path, action, nonempty, dry_run):
    path = tmp_path / "absent.db"
    result = clean_noise(path, candidates() if nonempty else [], action=action,
                         confirm=True, dry_run=dry_run, force=True)
    assert result.errors == [ACTION_ERROR]
    assert result.deleted == result.archived == result.flagged == result.kept == 0
    assert result.log_entries == 0
    assert not path.exists()


def run_clean(tmp_path, rows, *args):
    report = tmp_path / "audit.json"
    report.write_text(json.dumps(rows))
    return subprocess.run(
        [sys.executable, "-m", "mnemosyne.cli", "hygiene", "clean", str(report), *args],
        env=dict(os.environ, MNEMOSYNE_DATA_DIR=str(tmp_path)),
        capture_output=True, text=True, timeout=30,
    )


@pytest.mark.parametrize("confirm", [False, True])
@pytest.mark.parametrize("nonempty", [False, True])
@pytest.mark.parametrize(("action_args", "code", "message"), [
    (["--action", "archve"], 1, ACTION_ERROR),
    (["--action"], 2, "--action requires a value"),
    (["--action", "--force"], 2, "--action requires a value"),
])
def test_cli_invalid_action_exits_nonzero_without_success_or_writes(
    tmp_path, confirm, nonempty, action_args, code, message,
):
    path = tmp_path / "mnemosyne.db"
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE working_memory (id TEXT, content TEXT, metadata_json TEXT, importance REAL)")
        conn.execute("INSERT INTO working_memory VALUES ('note', 'preserve me', '{}', 0.7)")
    before = path.read_bytes()
    rows = [c.to_dict() for c in candidates()] if nonempty else []
    flags = ["--confirm"] if confirm else []
    completed = run_clean(tmp_path, rows, *flags, *action_args)
    assert completed.stderr == f"Error: {message}\n"
    assert completed.returncode == code
    assert completed.stdout == ""
    assert path.read_bytes() == before
    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT * FROM working_memory").fetchall() == [("note", "preserve me", "{}", 0.7)]
        assert conn.execute("SELECT name FROM sqlite_master WHERE name='hygiene_audit_log'").fetchone() is None


@pytest.mark.parametrize(("action", "count"), [
    ("archive", "archived"), ("flag", "flagged"), ("delete", "deleted"), ("keep", "flagged"),
])
def test_cli_valid_action_previews_without_writes(tmp_path, action, count):
    path = tmp_path / "mnemosyne.db"
    path.touch()
    row = candidates()[0].to_dict()
    row["suggested_action"] = "flag"
    completed = run_clean(tmp_path, [row], "--action", action, "--force")
    assert completed.returncode == 0, completed.stderr
    assert "[DRY RUN]" in completed.stdout
    assert f"{count}=1" in completed.stdout
    assert path.read_bytes() == b""


def test_cli_does_not_expose_cleanup_errors(tmp_path):
    with sqlite3.connect(tmp_path / "mnemosyne.db") as conn:
        conn.execute("CREATE TABLE working_memory (id TEXT, content TEXT, metadata_json TEXT)")
    # Core includes the missing row's ID in its error; CLI must not print it.
    completed = run_clean(tmp_path, [candidates()[0].to_dict()], "--action", "archive", "--confirm")
    assert completed.returncode == 1
    assert completed.stderr == "Error: hygiene_clean_failed\n"
    assert completed.stdout == ""


@pytest.mark.parametrize("action", ["archve", "", None, 1, [], {}])
@pytest.mark.parametrize("confirm", [False, True])
def test_mcp_invalid_action_is_error_before_bank_initialization(monkeypatch, action, confirm):
    def forbidden(**kwargs):
        pytest.fail("invalid cleanup action must not initialize a bank")

    monkeypatch.setattr("mnemosyne.mcp_tools._create_instance", forbidden)
    result = _handle_hygiene_clean({"candidates_json": [], "action": action, "confirm": confirm})
    assert result == {"error": ACTION_ERROR}

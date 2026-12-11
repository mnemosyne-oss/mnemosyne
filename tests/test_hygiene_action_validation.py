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


@pytest.mark.parametrize("confirm", [False, True])
@pytest.mark.parametrize("nonempty", [False, True])
def test_cli_invalid_action_exits_nonzero_without_success_or_writes(tmp_path, confirm, nonempty):
    path = tmp_path / "mnemosyne.db"
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE working_memory (id TEXT, content TEXT, metadata_json TEXT, importance REAL)")
        conn.execute("INSERT INTO working_memory VALUES ('note', 'preserve me', '{}', 0.7)")
    before = path.read_bytes()
    report = tmp_path / "audit.json"
    report.write_text(json.dumps([c.to_dict() for c in candidates()] if nonempty else []))
    env = dict(os.environ, MNEMOSYNE_DATA_DIR=str(tmp_path))
    args = [sys.executable, "-m", "mnemosyne.cli", "hygiene", "clean", str(report), "--action", "archve"]
    if confirm:
        args.append("--confirm")
    completed = subprocess.run(args, env=env, capture_output=True, text=True, timeout=30)
    assert completed.returncode != 0, completed.stdout
    assert "Error:" in completed.stderr
    assert "[APPLIED]" not in completed.stdout
    assert "[DRY RUN]" not in completed.stdout
    assert path.read_bytes() == before
    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT * FROM working_memory").fetchall() == [("note", "preserve me", "{}", 0.7)]
        assert conn.execute("SELECT name FROM sqlite_master WHERE name='hygiene_audit_log'").fetchone() is None


@pytest.mark.parametrize("action", ["archve", "", None, 1, [], {}])
@pytest.mark.parametrize("confirm", [False, True])
def test_mcp_invalid_action_is_error_before_bank_initialization(monkeypatch, action, confirm):
    def forbidden(**kwargs):
        pytest.fail("invalid cleanup action must not initialize a bank")

    monkeypatch.setattr("mnemosyne.mcp_tools._create_instance", forbidden)
    result = _handle_hygiene_clean({"candidates_json": [], "action": action, "confirm": confirm})
    assert result == {"error": ACTION_ERROR}

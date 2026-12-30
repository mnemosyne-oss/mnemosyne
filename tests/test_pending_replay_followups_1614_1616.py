"""Follow-ups of the pending-write approval workflow (#1614, #1616)."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from tests.test_1565_cli_pending_approval import (  # noqa: F401
    PACKAGES,
    _db_files,
    _import_provider_and_cli,
    _init_provider,
    _install_fake_hermes,
    _parse_cli,
    _restore_modules,
    _set_tty,
)


def _setup(package, tmp_path, monkeypatch):
    home = tmp_path / "profile"
    _install_fake_hermes(monkeypatch, home, approval_value=True)
    monkeypatch.delenv("MNEMOSYNE_AUTHOR_ID", raising=False)
    monkeypatch.delenv("MNEMOSYNE_AUTHOR_TYPE", raising=False)
    provider_mod, cli_mod = _import_provider_and_cli(package)
    return home, home / "pending" / "memory", provider_mod, cli_mod


def _apply(cli_mod, monkeypatch, *argv):
    _set_tty(monkeypatch, stdin_tty=True, stdout_tty=True)
    monkeypatch.setattr("builtins.input", lambda _prompt: "y")
    return cli_mod.mnemosyne_command(_parse_cli(cli_mod, ["pending", "apply", *argv]))


def _authors(db_path: Path) -> dict:
    with sqlite3.connect(db_path) as conn:
        return {
            content: (author_id, author_type)
            for content, author_id, author_type in conn.execute(
                "SELECT content, author_id, author_type FROM working_memory"
            )
        }


def _stage_as(provider_mod, home, author, tool, args, monkeypatch):
    monkeypatch.setenv("MNEMOSYNE_AUTHOR_TYPE", "agent")
    provider = _init_provider(provider_mod, home, agent_identity=author)
    try:
        result = json.loads(provider.handle_tool_call(tool, args))
    finally:
        provider.shutdown()
    monkeypatch.delenv("MNEMOSYNE_AUTHOR_TYPE")
    assert result["status"] == "staged", result
    return result.get("pending_id") or result["pending_ids"][0]


# -- #1616: author identity --------------------------------------------------


@pytest.mark.parametrize("package", PACKAGES)
@pytest.mark.parametrize("tool", ["mnemosyne_remember", "mnemosyne_batch"])
def test_cli_apply_keeps_staging_author(package, tool, tmp_path, monkeypatch, capsys):
    home, _, provider_mod, cli_mod = _setup(package, tmp_path, monkeypatch)
    op = {"content": "authored fact", "scope": "global"}
    args = op if tool == "mnemosyne_remember" else {"operations": [{"action": "remember", **op}]}
    pid = _stage_as(provider_mod, home, "coder-agent", tool, args, monkeypatch)

    # The approving side has another identity; it must not win.
    monkeypatch.setenv("MNEMOSYNE_AUTHOR_ID", "approver")
    assert _apply(cli_mod, monkeypatch, pid) == 0
    assert "author=coder-agent (agent)" in capsys.readouterr().out
    assert _authors(_db_files(home)[0])["authored fact"] == ("coder-agent", "agent")


@pytest.mark.parametrize("package", PACKAGES)
def test_agent_replay_keeps_staging_author(package, tmp_path, monkeypatch):
    home, _, provider_mod, _ = _setup(package, tmp_path, monkeypatch)
    pid = _stage_as(
        provider_mod, home, "coder-agent", "mnemosyne_remember",
        {"content": "authored fact"}, monkeypatch,
    )
    _install_fake_hermes(monkeypatch, home, approval_value=False)
    provider = _init_provider(provider_mod, home, agent_identity="approver")
    try:
        result = json.loads(provider._replay_pending_records([pid]))
    finally:
        provider.shutdown()
    assert result["applied_count"] == 1, result
    assert _authors(_db_files(home)[0])["authored fact"][0] == "coder-agent"


@pytest.mark.parametrize("package", PACKAGES)
def test_direct_batch_remember_stores_author(package, tmp_path, monkeypatch):
    home, _, provider_mod, _ = _setup(package, tmp_path, monkeypatch)
    _install_fake_hermes(monkeypatch, home, approval_value=False)
    provider = _init_provider(provider_mod, home, agent_identity="coder-agent")
    try:
        result = json.loads(provider.handle_tool_call(
            "mnemosyne_batch",
            {"operations": [{"action": "remember", "content": "batch fact"}]},
        ))
    finally:
        provider.shutdown()
    assert result["status"] == "ok", result
    assert _authors(_db_files(home)[0])["batch fact"][0] == "coder-agent"


# -- #1614.1: records without a stored session -------------------------------


@pytest.mark.parametrize("package", PACKAGES)
@pytest.mark.parametrize(
    "payload",
    [
        {"action": "forget", "memory_id": "abc123"},
        {"action": "invalidate", "memory_id": "abc123"},
        {"action": "remember", "content": "session only", "scope": "session"},
        {"action": "remember", "content": "default scope"},
        {"action": "remember", "content": "null scope", "scope": None},
    ],
    ids=[
        "forget", "invalidate", "session-remember", "default-scope-remember",
        "null-scope-remember",
    ],
)
def test_cli_refuses_session_bound_record_without_session(
    package, payload, tmp_path, monkeypatch, capsys
):
    home, pending_dir, provider_mod, cli_mod = _setup(package, tmp_path, monkeypatch)
    # A global default must not make an explicit null scope look global.
    (home / "config.yaml").write_text(
        "memory:\n  write_approval: true\n  mnemosyne:\n    default_scope: "
        + ("global" if "scope" in payload else "session") + "\n",
        encoding="utf-8",
    )
    pid = provider_mod._stage_pending_write(dict(payload))

    assert _apply(cli_mod, monkeypatch, pid) == 1
    assert "no stored session" in capsys.readouterr().out
    assert (pending_dir / f"{pid}.json").exists()


@pytest.mark.parametrize("package", PACKAGES)
def test_cli_applies_global_remember_without_session(package, tmp_path, monkeypatch):
    home, _, provider_mod, cli_mod = _setup(package, tmp_path, monkeypatch)
    pid = provider_mod._stage_pending_write({"content": "for everyone", "scope": "global"})
    assert _apply(cli_mod, monkeypatch, pid) == 0
    assert "for everyone" in _authors(_db_files(home)[0])


# -- #1614.2: Ctrl+C during apply --------------------------------------------


@pytest.mark.parametrize("package", PACKAGES)
def test_interrupt_before_write_keeps_record_pending(package, tmp_path, monkeypatch):
    _, pending_dir, provider_mod, cli_mod = _setup(package, tmp_path, monkeypatch)
    pid = provider_mod._stage_pending_write(
        {"content": "interrupted", "scope": "global"}, session_scope="s1"
    )

    def interrupt(*_args, **_kwargs):
        raise KeyboardInterrupt

    from mnemosyne.core.beam import BeamMemory

    monkeypatch.setattr(BeamMemory, "remember", interrupt)
    with pytest.raises(KeyboardInterrupt):
        _apply(cli_mod, monkeypatch, pid)
    assert (pending_dir / f"{pid}.json").exists()
    assert list(pending_dir.glob(".*.claim")) == []


@pytest.mark.parametrize("package", PACKAGES)
def test_interrupt_after_write_does_not_leave_record_to_replay(
    package, tmp_path, monkeypatch
):
    _, pending_dir, provider_mod, cli_mod = _setup(package, tmp_path, monkeypatch)
    pid = provider_mod._stage_pending_write(
        {"content": "committed", "scope": "global"}, session_scope="s1"
    )

    def interrupt(*_args, **_kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(provider_mod.MnemosyneMemoryProvider, "_audit_event", interrupt)
    with pytest.raises(KeyboardInterrupt):
        _apply(cli_mod, monkeypatch, pid)
    assert list(pending_dir.iterdir()) == []
    assert "committed" in _authors(_db_files(tmp_path)[0])


@pytest.mark.parametrize("package", PACKAGES)
def test_interrupt_during_discard_keeps_record_pending(package, tmp_path, monkeypatch):
    _, pending_dir, provider_mod, cli_mod = _setup(package, tmp_path, monkeypatch)
    pid = provider_mod._stage_pending_write({"content": "keep me"}, session_scope="s1")

    def interrupt(*_args, **_kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(provider_mod, "_cleanup_committed_pending_claim", interrupt)
    _set_tty(monkeypatch, stdin_tty=True, stdout_tty=True)
    monkeypatch.setattr("builtins.input", lambda _prompt: "y")
    with pytest.raises(KeyboardInterrupt):
        cli_mod.mnemosyne_command(_parse_cli(cli_mod, ["pending", "discard", pid]))
    assert (pending_dir / f"{pid}.json").exists()
    assert list(pending_dir.glob(".*.claim")) == []


@pytest.mark.parametrize("package", PACKAGES)
def test_interrupt_right_after_claim_keeps_record_pending(
    package, tmp_path, monkeypatch
):
    _, pending_dir, provider_mod, cli_mod = _setup(package, tmp_path, monkeypatch)
    pid = provider_mod._stage_pending_write(
        {"content": "claimed", "scope": "global"}, session_scope="s1"
    )
    rename = Path.rename

    def rename_then_interrupt(self, target):
        rename(self, target)
        if str(target).endswith(".claim"):
            raise KeyboardInterrupt

    monkeypatch.setattr(Path, "rename", rename_then_interrupt)
    with pytest.raises(KeyboardInterrupt):
        _apply(cli_mod, monkeypatch, pid)
    assert (pending_dir / f"{pid}.json").exists()
    assert list(pending_dir.glob(".*.claim")) == []


# -- #1614.3: replay into another database -----------------------------------


def _stage_in_data_dir(provider_mod, tmp_path, monkeypatch):
    """Stage through a provider that never got a Hermes home."""
    monkeypatch.setenv("MNEMOSYNE_DATA_DIR", str(tmp_path / "embedded"))
    provider = provider_mod.MnemosyneMemoryProvider()
    provider.initialize("embed-sess", agent_context="primary")
    try:
        result = json.loads(provider.handle_tool_call(
            "mnemosyne_remember", {"content": "embedded fact", "scope": "global"}
        ))
        staged_db = Path(provider._beam.db_path)
    finally:
        provider.shutdown()
    return result["pending_id"], staged_db


@pytest.mark.parametrize("package", PACKAGES)
def test_apply_refuses_another_database(package, tmp_path, monkeypatch, capsys):
    home, pending_dir, provider_mod, cli_mod = _setup(package, tmp_path, monkeypatch)
    pid, staged_db = _stage_in_data_dir(provider_mod, tmp_path, monkeypatch)
    monkeypatch.setenv("MNEMOSYNE_DATA_DIR", str(home / "mnemosyne" / "data"))

    assert _apply(cli_mod, monkeypatch, pid) == 1
    out = capsys.readouterr().out
    assert "different database" in out
    assert str(staged_db) in out
    assert (pending_dir / f"{pid}.json").exists()
    assert all("embedded fact" not in _authors(db) for db in _db_files(tmp_path))


@pytest.mark.parametrize("package", PACKAGES)
def test_explicit_bank_retargets_another_database(package, tmp_path, monkeypatch):
    home, _, provider_mod, cli_mod = _setup(package, tmp_path, monkeypatch)
    pid, staged_db = _stage_in_data_dir(provider_mod, tmp_path, monkeypatch)
    monkeypatch.setenv("MNEMOSYNE_DATA_DIR", str(home / "mnemosyne" / "data"))
    assert _apply(cli_mod, monkeypatch, pid, "--bank", "default") == 0
    stored_in = [
        db for db in _db_files(tmp_path) if "embedded fact" in _authors(db)
    ]
    assert stored_in == [home / "mnemosyne" / "data" / "mnemosyne.db"]
    assert staged_db not in stored_in

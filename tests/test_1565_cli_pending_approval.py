"""Tests for the interactive human CLI pending-write approval workflow (#1565)."""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import io
import json
import os
import sqlite3
import subprocess
import sys
import types
from contextlib import contextmanager
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INTEGRATION_SRC = PROJECT_ROOT / "integrations" / "hermes" / "src"
CATALOG_CLI = PROJECT_ROOT / "integrations" / "hermes-catalog" / "cli.py"
PACKAGES = ("hermes_memory_provider", "mnemosyne_hermes")


@pytest.fixture(autouse=True)
def _restore_modules():
    def _is_managed(name: str) -> bool:
        return (
            name in PACKAGES
            or name.startswith(("hermes_memory_provider.", "mnemosyne_hermes."))
            or name == "mnemosyne"
            or name.startswith("mnemosyne.")
            or name in ("hermes_constants", "hermes_cli", "hermes_cli.config")
        )

    saved = {name: mod for name, mod in sys.modules.items() if _is_managed(name)}
    saved_attrs = [
        (sys.modules[parent], child, getattr(sys.modules[parent], child))
        for name in list(saved)
        if "." in name
        for parent, _, child in (name.rpartition("."),)
        if parent in saved and hasattr(sys.modules[parent], child)
    ]
    yield
    for name in list(sys.modules):
        if _is_managed(name):
            sys.modules.pop(name, None)
    sys.modules.update(saved)
    for parent_mod, child, attr_val in saved_attrs:
        setattr(parent_mod, child, attr_val)


def _import_provider_and_cli(package: str):
    for prefix in (package, "mnemosyne"):
        for name in list(sys.modules):
            if name == prefix or name.startswith(f"{prefix}."):
                sys.modules.pop(name, None)
    import_root = INTEGRATION_SRC if package == "mnemosyne_hermes" else PROJECT_ROOT
    inserted = [str(import_root)]
    if import_root != PROJECT_ROOT:
        inserted.append(str(PROJECT_ROOT))
    for path in reversed(inserted):
        sys.path.insert(0, path)
    try:
        provider_mod = importlib.import_module(package)
        cli_mod = importlib.import_module(f"{package}.cli")
        return provider_mod, cli_mod
    finally:
        for path in inserted:
            try:
                sys.path.remove(path)
            except ValueError:
                pass


def _load_cli_standalone(cli_path: Path, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, str(cli_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _install_fake_hermes(monkeypatch, home: Path, *, approval_value=True, config_text: str | None = None):
    home.mkdir(parents=True, exist_ok=True)
    if config_text is not None:
        (home / "config.yaml").write_text(config_text, encoding="utf-8")
    elif approval_value is not None:
        val = "true" if approval_value is True else "false" if approval_value is False else json.dumps(approval_value)
        (home / "config.yaml").write_text(f"memory:\n  write_approval: {val}\n", encoding="utf-8")

    constants_mod = types.ModuleType("hermes_constants")
    constants_mod.get_hermes_home = lambda: home
    monkeypatch.setitem(sys.modules, "hermes_constants", constants_mod)

    cli_pkg = types.ModuleType("hermes_cli")
    cfg_mod = types.ModuleType("hermes_cli.config")

    def load_config():
        if config_text is not None:
            return {}
        return {"memory": {"write_approval": approval_value}}

    def cfg_get(cfg, *keys, default=None):
        node = cfg
        for key in keys:
            if isinstance(node, dict) and key in node:
                node = node[key]
            else:
                return default
        return node

    cfg_mod.load_config = load_config
    cfg_mod.cfg_get = cfg_get
    cli_pkg.config = cfg_mod
    monkeypatch.setitem(sys.modules, "hermes_cli", cli_pkg)
    monkeypatch.setitem(sys.modules, "hermes_cli.config", cfg_mod)

    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("MNEMOSYNE_DATA_DIR", str(home / "mnemosyne" / "data"))
    monkeypatch.setenv("MNEMOSYNE_NO_EMBEDDINGS", "1")
    monkeypatch.setenv("MNEMOSYNE_HOST_LLM_ENABLED", "0")


class _FakeTTY(io.StringIO):
    def isatty(self) -> bool:
        return True


class _NonTTY(io.StringIO):
    def isatty(self) -> bool:
        return False


def _set_tty(monkeypatch, *, stdin_tty: bool, stdout_tty: bool):
    monkeypatch.setattr(sys, "stdin", _FakeTTY() if stdin_tty else _NonTTY())
    # Keep capsys working by only toggling isatty on the current stdout object.
    if hasattr(sys.stdout, "isatty"):
        monkeypatch.setattr(sys.stdout, "isatty", lambda: stdout_tty, raising=False)


def _parse_cli(cli_mod, argv: list[str]):
    parser = argparse.ArgumentParser()
    cli_mod.register_cli(parser)
    return parser.parse_args(argv)


def _write_foreign_record(pending_dir: Path, pid: str = "foreign1") -> Path:
    pending_dir.mkdir(parents=True, exist_ok=True)
    path = pending_dir / f"{pid}.json"
    path.write_text(
        json.dumps({
            "id": pid,
            "subsystem": "other",
            "provider": "other_provider",
            "payload": {"content": "do not touch"},
            "summary": "foreign proposal",
            "created_at": 100.0,
        }),
        encoding="utf-8",
    )
    return path


def _init_provider(provider_mod, home: Path, session_id: str = "sess-a", **kwargs):
    provider = provider_mod.MnemosyneMemoryProvider()
    provider.initialize(
        session_id,
        hermes_home=str(home),
        agent_context="primary",
        skip_contexts=[],
        read_only_contexts=[],
        **kwargs,
    )
    assert provider._beam is not None, provider._init_error
    return provider


def _recall_contents(db_path: Path) -> list[str]:
    with sqlite3.connect(db_path) as conn:
        return [
            row[0]
            for row in conn.execute("SELECT content FROM working_memory ORDER BY rowid")
        ]


def _pending_snapshot(pending_dir: Path) -> dict[str, bytes]:
    if not pending_dir.exists():
        return {}
    return {
        path.name: path.read_bytes()
        for path in sorted(pending_dir.iterdir())
        if path.is_file()
    }


def _db_files(root: Path) -> list[Path]:
    if not root.exists():
        return []
    return sorted(root.rglob("*.db"))


@contextmanager
def _capture_audit_events(provider_mod):
    events: list[dict] = []
    original = provider_mod.MnemosyneMemoryProvider._audit_event

    def spy(self, action: str, **kwargs):
        events.append({"action": action, **kwargs})
        return original(self, action, **kwargs)

    provider_mod.MnemosyneMemoryProvider._audit_event = spy
    try:
        yield events
    finally:
        provider_mod.MnemosyneMemoryProvider._audit_event = original


@pytest.mark.parametrize("package", PACKAGES)
def test_pending_list_empty_and_missing_dir_creates_no_artifacts(
    package, tmp_path, monkeypatch, capsys
):
    home = tmp_path / "profile"
    _install_fake_hermes(monkeypatch, home, approval_value=True)
    _, cli_mod = _import_provider_and_cli(package)

    args = _parse_cli(cli_mod, ["pending"])
    assert cli_mod.mnemosyne_command(args) == 0
    assert "No pending Mnemosyne memory writes." in capsys.readouterr().out
    assert not (home / "pending").exists()
    assert _db_files(home) == []

    args_json = _parse_cli(cli_mod, ["pending", "list", "--json"])
    assert cli_mod.mnemosyne_command(args_json) == 0
    assert json.loads(capsys.readouterr().out) == {
        "pending": [],
        "count": 0,
        "malformed_count": 0,
    }
    assert _db_files(home) == []


@pytest.mark.parametrize("package", PACKAGES)
def test_pending_list_filters_foreign_counts_malformed_and_sanitizes_terminal(
    package, tmp_path, monkeypatch, capsys
):
    home = tmp_path / "profile"
    _install_fake_hermes(monkeypatch, home, approval_value=True)
    provider_mod, cli_mod = _import_provider_and_cli(package)

    pending_dir = home / "pending" / "memory"
    foreign_path = _write_foreign_record(pending_dir, "forn0001")
    foreign_before = foreign_path.read_bytes()

    secret_bad = "RAW_MALFORMED_CANARY"
    (pending_dir / "badfile1.json").write_text(f"{{not-json {secret_bad}", encoding="utf-8")

    dirty_content = "alpha\x1b[31mRED\x1b[0m\r\nbeta\t\u202egamma\x00delta"
    pid_remember = provider_mod._stage_pending_write(
        {"tool": "mnemosyne_remember", "content": dirty_content, "scope": "global"},
        session_scope="hermes_sess\x1b[2J-1",
        channel_scope="chan-1",
    )
    pid_forget = provider_mod._stage_pending_write(
        {"tool": "mnemosyne_batch", "action": "forget", "memory_id": "mem-123"},
        session_scope="hermes_sess-1",
    )

    assert cli_mod.mnemosyne_command(_parse_cli(cli_mod, ["pending", "list"])) == 0
    out = capsys.readouterr().out
    assert pid_remember in out
    assert pid_forget in out
    assert "forn0001" not in out
    assert secret_bad not in out
    assert "1 malformed pending file(s) skipped." in out
    assert "\x1b" not in out
    assert "\r" not in out
    assert "\x00" not in out
    assert "\u202e" not in out
    assert r"alpha\x1b[31mRED\x1b[0m\r\nbeta\t\u202egamma\x00delta" in out
    assert r"hermes_sess\x1b[2J-1" in out
    assert foreign_path.read_bytes() == foreign_before
    assert _db_files(home) == []

    assert cli_mod.mnemosyne_command(_parse_cli(cli_mod, ["pending", "--json"])) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["count"] == 2
    assert payload["malformed_count"] == 1
    assert [row["id"] for row in payload["pending"]] == [pid_remember, pid_forget]
    assert "\x1b" not in payload["pending"][0]["summary"]
    assert "\u202e" not in payload["pending"][0]["summary"]
    assert r"\x1b" in payload["pending"][0]["summary"]
    assert r"\u202e" in payload["pending"][0]["summary"]
    assert payload["pending"][0]["sha256"]
    assert payload["pending"][1]["action"] == "forget"
    assert payload["pending"][1]["memory_id"] == "mem-123"


@pytest.mark.parametrize("package", PACKAGES)
def test_pending_apply_selected_and_all_under_write_approval_and_unreadable_config(
    package, tmp_path, monkeypatch, capsys
):
    home = tmp_path / "profile"
    _install_fake_hermes(monkeypatch, home, approval_value=False)
    provider_mod, cli_mod = _import_provider_and_cli(package)

    # Seed memories while approval is off, in the same session that will stage
    # follow-up update/forget/invalidate proposals against them.
    seed_provider = _init_provider(provider_mod, home, session_id="stage-sess")
    try:
        m_update = json.loads(seed_provider._handle_remember({"content": "seed update", "importance": 0.9}))["memory_id"]
        m_forget = json.loads(seed_provider._handle_remember({"content": "seed forget"}))["memory_id"]
        m_old = json.loads(seed_provider._handle_remember({"content": "seed old"}))["memory_id"]
        m_repl = json.loads(seed_provider._handle_remember({"content": "seed repl"}))["memory_id"]
        db_path = Path(seed_provider._beam.db_path)
    finally:
        seed_provider.shutdown()

    # Switch approval ON and stage proposals.
    _install_fake_hermes(monkeypatch, home, approval_value=True)
    staging = _init_provider(provider_mod, home, session_id="stage-sess")
    try:
        r_rem = json.loads(staging.handle_tool_call(
            "mnemosyne_remember",
            {"content": "approved via cli remember", "scope": "global"},
        ))
        assert r_rem["status"] == "staged"
        pid_rem = r_rem["pending_id"]

        r_batch = json.loads(staging.handle_tool_call(
            "mnemosyne_batch",
            {
                "operations": [
                    {"action": "update", "memory_id": m_update, "content": "updated by cli"},
                    {"action": "forget", "memory_id": m_forget},
                    {"action": "invalidate", "memory_id": m_old, "replacement_id": m_repl},
                ],
            },
        ))
        assert r_batch["status"] == "staged"
        pid_upd, pid_fgt, pid_inv = r_batch["pending_ids"]

        # Agent-side replay remains denied.
        assert not staging.has_tool("mnemosyne_apply_pending")
        agent_denied = json.loads(staging.handle_tool_call(
            "mnemosyne_apply_pending", {"pending_ids": [pid_rem]}
        ))
        assert agent_denied["status"] == "approval_required"
        assert agent_denied["error"] == "agent_pending_replay_disabled"
    finally:
        staging.shutdown()

    pending_dir = home / "pending" / "memory"
    foreign_path = _write_foreign_record(pending_dir, "forn0002")
    foreign_bytes = foreign_path.read_bytes()

    # Apply only the remember proposal interactively.
    _set_tty(monkeypatch, stdin_tty=True, stdout_tty=True)
    monkeypatch.setattr("builtins.input", lambda _prompt: "y")
    with _capture_audit_events(provider_mod) as events:
        rc = cli_mod.mnemosyne_command(_parse_cli(cli_mod, ["pending", "apply", pid_rem]))
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "Applied 1 pending memory write(s)." in out
    assert not (pending_dir / f"{pid_rem}.json").exists()
    assert (pending_dir / f"{pid_upd}.json").exists()
    assert (pending_dir / f"{pid_fgt}.json").exists()
    assert (pending_dir / f"{pid_inv}.json").exists()
    assert foreign_path.read_bytes() == foreign_bytes
    assert any(
        ev["action"] == "remember"
        and ev.get("source_tool") == "hermes_cli_pending"
        and ev.get("session_id") == "hermes_stage-sess"
        for ev in events
    ), events

    # Damage config.yaml so agent replay sees "unknown", yet human CLI --all still works.
    _install_fake_hermes(monkeypatch, home, config_text="memory: [unclosed\n")
    _set_tty(monkeypatch, stdin_tty=True, stdout_tty=True)
    monkeypatch.setattr("builtins.input", lambda _prompt: "yes")
    rc = cli_mod.mnemosyne_command(_parse_cli(cli_mod, ["pending", "apply", "--all"]))
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "Applied 3 pending memory write(s)." in out
    assert not (pending_dir / f"{pid_upd}.json").exists()
    assert not (pending_dir / f"{pid_fgt}.json").exists()
    assert not (pending_dir / f"{pid_inv}.json").exists()
    assert foreign_path.read_bytes() == foreign_bytes

    # Verify committed state in a fresh SQLite read.
    with sqlite3.connect(db_path) as conn:
        rows = {
            row[0]: row
            for row in conn.execute(
                "SELECT id, content, session_id, importance, superseded_by, valid_until "
                "FROM working_memory"
            )
        }
    assert m_forget not in rows
    assert rows[m_update][1] == "updated by cli"
    assert rows[m_update][3] == 0.9  # partial update preserved importance
    assert rows[m_old][4] == m_repl
    assert rows[m_old][5] is not None
    remembered = [r for r in rows.values() if r[1] == "approved via cli remember"]
    assert len(remembered) == 1
    assert remembered[0][2] == "hermes_stage-sess"

    # Also verify recallable from a fresh provider instance.
    verifier = _init_provider(provider_mod, home, session_id="other-sess")
    try:
        recalled = json.loads(verifier.handle_tool_call(
            "mnemosyne_recall", {"query": "approved via cli remember", "limit": 5}
        ))
        assert any("approved via cli remember" in r.get("content", "") for r in recalled.get("results", []))
    finally:
        verifier.shutdown()


@pytest.mark.parametrize("package", PACKAGES)
def test_pending_apply_preserves_recorded_channel_and_bank_scope(
    package, tmp_path, monkeypatch, capsys
):
    home = tmp_path / "workprof"
    _install_fake_hermes(monkeypatch, home, approval_value=True)
    (home / "config.yaml").write_text(
        "memory:\n  write_approval: true\n  mnemosyne:\n    profile_isolation: true\n",
        encoding="utf-8",
    )
    provider_mod, cli_mod = _import_provider_and_cli(package)

    staging = _init_provider(
        provider_mod,
        home,
        session_id="chan-sess",
        channel_id="explicit-channel-42",
        agent_identity="alpha_team",
    )
    try:
        resp = json.loads(staging.handle_tool_call(
            "mnemosyne_remember",
            {"content": "isolated bank memory", "scope": "session"},
        ))
        pid = resp["pending_id"]
        staged_db = Path(staging._beam.db_path)
    finally:
        staging.shutdown()

    record = json.loads((home / "pending" / "memory" / f"{pid}.json").read_text(encoding="utf-8"))
    assert record["session_scope"] == "hermes_chan-sess"
    assert record["channel_scope"] == "explicit-channel-42"
    assert record["bank_scope"] == "alpha_team"
    assert "alpha_team" in str(staged_db)

    _set_tty(monkeypatch, stdin_tty=True, stdout_tty=True)
    monkeypatch.setattr("builtins.input", lambda _prompt: "y")
    rc = cli_mod.mnemosyne_command(_parse_cli(cli_mod, ["pending", "apply", pid]))
    assert rc == 0, capsys.readouterr().out

    with sqlite3.connect(staged_db) as conn:
        row = conn.execute(
            "SELECT content, session_id, channel_id FROM working_memory WHERE content = ?",
            ("isolated bank memory",),
        ).fetchone()
    assert row == ("isolated bank memory", "hermes_chan-sess", "explicit-channel-42")


@pytest.mark.parametrize("package", PACKAGES)
def test_pending_apply_explicit_invalid_bank_fails_closed(
    package, tmp_path, monkeypatch, capsys
):
    home = tmp_path / "profile"
    _install_fake_hermes(monkeypatch, home, approval_value=True)
    provider_mod, cli_mod = _import_provider_and_cli(package)
    pid = provider_mod._stage_pending_write({"tool": "mnemosyne_remember", "content": "bank guard"})
    before = _pending_snapshot(home / "pending" / "memory")

    _set_tty(monkeypatch, stdin_tty=True, stdout_tty=True)
    rc = cli_mod.mnemosyne_command(_parse_cli(cli_mod, ["pending", "apply", "--bank", "***", pid]))
    assert rc == 1
    assert "Bank resolution failed" in capsys.readouterr().out
    assert _pending_snapshot(home / "pending" / "memory") == before
    assert _db_files(home) == []


@pytest.mark.parametrize("package", PACKAGES)
def test_pending_apply_enforces_write_policy_and_keeps_filtered_pending(
    package, tmp_path, monkeypatch, capsys
):
    home = tmp_path / "profile"
    _install_fake_hermes(
        monkeypatch,
        home,
        config_text=(
            "memory:\n"
            "  write_approval: true\n"
            "  mnemosyne:\n"
            "    ignore_patterns:\n"
            "      - '^BLOCKME'\n"
        ),
    )
    provider_mod, cli_mod = _import_provider_and_cli(package)
    pid = provider_mod._stage_pending_write(
        {"tool": "mnemosyne_remember", "content": "BLOCKME sensitive text", "scope": "global"},
        session_scope="hermes_policy-sess",
    )

    _set_tty(monkeypatch, stdin_tty=True, stdout_tty=True)
    monkeypatch.setattr("builtins.input", lambda _prompt: "y")
    rc = cli_mod.mnemosyne_command(_parse_cli(cli_mod, ["pending", "apply", pid]))
    out = capsys.readouterr().out
    assert rc == 1
    assert "filtered" in out
    assert (home / "pending" / "memory" / f"{pid}.json").exists()
    db_files = _db_files(home)
    if db_files:
        assert _recall_contents(db_files[0]) == []


@pytest.mark.parametrize("package", PACKAGES)
def test_pending_discard_selected_and_all_leaves_foreign_and_db_untouched(
    package, tmp_path, monkeypatch, capsys
):
    home = tmp_path / "profile"
    _install_fake_hermes(monkeypatch, home, approval_value=True)
    provider_mod, cli_mod = _import_provider_and_cli(package)

    pending_dir = home / "pending" / "memory"
    foreign = _write_foreign_record(pending_dir, "forn0003")
    foreign_bytes = foreign.read_bytes()
    p1 = provider_mod._stage_pending_write({"tool": "mnemosyne_remember", "content": "discard one"})
    p2 = provider_mod._stage_pending_write({"tool": "mnemosyne_remember", "content": "discard two"})

    _set_tty(monkeypatch, stdin_tty=True, stdout_tty=True)
    monkeypatch.setattr("builtins.input", lambda _prompt: "y")
    rc = cli_mod.mnemosyne_command(_parse_cli(cli_mod, ["pending", "discard", p1]))
    assert rc == 0
    assert "Discarded 1 pending memory write(s)." in capsys.readouterr().out
    assert not (pending_dir / f"{p1}.json").exists()
    assert (pending_dir / f"{p2}.json").exists()
    assert foreign.read_bytes() == foreign_bytes
    assert _db_files(home) == []

    rc = cli_mod.mnemosyne_command(_parse_cli(cli_mod, ["pending", "discard", "--all"]))
    assert rc == 0
    assert "Discarded 1 pending memory write(s)." in capsys.readouterr().out
    assert not (pending_dir / f"{p2}.json").exists()
    assert foreign.read_bytes() == foreign_bytes
    assert _db_files(home) == []


@pytest.mark.parametrize("package", PACKAGES)
@pytest.mark.parametrize("action", ["apply", "discard"])
@pytest.mark.parametrize("response", ["n", "", "EOF"])
def test_pending_confirmation_cancel_leaves_files_and_db_untouched(
    package, action, response, tmp_path, monkeypatch, capsys
):
    home = tmp_path / "profile"
    _install_fake_hermes(monkeypatch, home, approval_value=True)
    provider_mod, cli_mod = _import_provider_and_cli(package)
    pid = provider_mod._stage_pending_write(
        {"tool": "mnemosyne_remember", "content": "keep me"}, session_scope="sess-a"
    )
    before = _pending_snapshot(home / "pending" / "memory")

    _set_tty(monkeypatch, stdin_tty=True, stdout_tty=True)
    if response == "EOF":
        def raise_eof(_prompt):
            raise EOFError()
        monkeypatch.setattr("builtins.input", raise_eof)
    else:
        monkeypatch.setattr("builtins.input", lambda _prompt: response)

    rc = cli_mod.mnemosyne_command(_parse_cli(cli_mod, ["pending", action, pid]))
    assert rc == 1
    assert "Cancelled." in capsys.readouterr().out
    assert _pending_snapshot(home / "pending" / "memory") == before
    assert _db_files(home) == []


@pytest.mark.parametrize("package", PACKAGES)
@pytest.mark.parametrize("action", ["apply", "discard"])
@pytest.mark.parametrize(("stdin_tty", "stdout_tty"), [(False, True), (True, False), (False, False)])
def test_pending_requires_interactive_tty_for_apply_and_discard(
    package, action, stdin_tty, stdout_tty, tmp_path, monkeypatch, capsys
):
    home = tmp_path / "profile"
    _install_fake_hermes(monkeypatch, home, approval_value=True)
    provider_mod, cli_mod = _import_provider_and_cli(package)
    pid = provider_mod._stage_pending_write({"tool": "mnemosyne_remember", "content": "tty guarded"})
    before = _pending_snapshot(home / "pending" / "memory")

    _set_tty(monkeypatch, stdin_tty=stdin_tty, stdout_tty=stdout_tty)
    rc = cli_mod.mnemosyne_command(_parse_cli(cli_mod, ["pending", action, pid]))
    assert rc == 1
    assert "interactive terminal" in capsys.readouterr().out
    assert _pending_snapshot(home / "pending" / "memory") == before
    assert _db_files(home) == []


@pytest.mark.parametrize("package", PACKAGES)
@pytest.mark.parametrize("action", ["apply", "discard"])
def test_pending_subprocess_piped_yes_is_refused(package, action, tmp_path):
    home = tmp_path / "profile"
    home.mkdir(parents=True)
    (home / "config.yaml").write_text("memory:\n  write_approval: true\n", encoding="utf-8")
    env = dict(os.environ)
    env.update(
        PYTHONPATH=os.pathsep.join([str(PROJECT_ROOT), str(INTEGRATION_SRC)]),
        HERMES_HOME=str(home),
        MNEMOSYNE_DATA_DIR=str(home / "mnemosyne" / "data"),
        MNEMOSYNE_NO_EMBEDDINGS="1",
        MNEMOSYNE_HOST_LLM_ENABLED="0",
    )
    script = (
        "import argparse, importlib, sys\n"
        f"p = importlib.import_module({package!r})\n"
        f"c = importlib.import_module({package + '.cli'!r})\n"
        "pid = p._stage_pending_write({'tool': 'mnemosyne_remember', 'content': 'piped attempt'})\n"
        "parser = argparse.ArgumentParser()\n"
        "c.register_cli(parser)\n"
        f"args = parser.parse_args(['pending', {action!r}, pid])\n"
        "rc = c.mnemosyne_command(args)\n"
        "print(f'PID={pid} RC={rc}')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        input="y\n",
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "interactive terminal" in proc.stdout
    assert "RC=1" in proc.stdout
    assert len(list((home / "pending" / "memory").glob("*.json"))) == 1
    assert _db_files(home) == []


@pytest.mark.parametrize("package", PACKAGES)
def test_pending_refused_inside_active_tool_call_and_without_token(
    package, tmp_path, monkeypatch, capsys
):
    home = tmp_path / "profile"
    _install_fake_hermes(monkeypatch, home, approval_value=True)
    provider_mod, cli_mod = _import_provider_and_cli(package)
    pid = provider_mod._stage_pending_write({"tool": "mnemosyne_remember", "content": "active turn"})
    before = _pending_snapshot(home / "pending" / "memory")

    provider = _init_provider(provider_mod, home, session_id="turn-sess")
    try:
        # Calling _replay_pending_records directly without the human token stays denied.
        no_tok = json.loads(provider._replay_pending_records([pid]))
        assert no_tok["status"] == "approval_required"
        assert no_tok["error"] == "agent_pending_replay_disabled"

        # Simulate active tool call context (even with approval token or CLI call).
        depth_token = provider_mod._active_tool_call_depth.set(1)
        try:
            with_tok = json.loads(provider._replay_pending_records(
                [pid], _approval_token=provider_mod._HUMAN_CLI_APPROVAL_TOKEN
            ))
            assert with_tok["status"] == "approval_required"
            assert with_tok["error"] == "agent_pending_replay_disabled"

            _set_tty(monkeypatch, stdin_tty=True, stdout_tty=True)
            monkeypatch.setattr("builtins.input", lambda _prompt: "y")
            assert cli_mod.mnemosyne_command(_parse_cli(cli_mod, ["pending", "apply", pid])) == 1
            assert "active agent turn" in capsys.readouterr().out
            assert cli_mod.mnemosyne_command(_parse_cli(cli_mod, ["pending", "discard", pid])) == 1
            assert "active agent turn" in capsys.readouterr().out
        finally:
            provider_mod._active_tool_call_depth.reset(depth_token)

        # Also verify approval-OFF active tool call rejects the human token.
        _install_fake_hermes(monkeypatch, home, approval_value=False)
        depth_token = provider_mod._active_tool_call_depth.set(1)
        try:
            off_tok = json.loads(provider._replay_pending_records(
                [pid], _approval_token=provider_mod._HUMAN_CLI_APPROVAL_TOKEN
            ))
            assert off_tok["status"] == "approval_required"
            assert off_tok["error"] == "agent_pending_replay_disabled"
        finally:
            provider_mod._active_tool_call_depth.reset(depth_token)
    finally:
        provider.shutdown()

    assert _pending_snapshot(home / "pending" / "memory") == before


@pytest.mark.parametrize(
    "cli_path",
    [
        PROJECT_ROOT / "integrations" / "hermes" / "src" / "mnemosyne_hermes" / "cli.py",
        PROJECT_ROOT / "hermes_memory_provider" / "cli.py",
        CATALOG_CLI,
    ],
    ids=["mnemosyne_hermes_cli", "hermes_memory_provider_cli", "catalog_cli"],
)
def test_standalone_spec_loaded_cli_supports_pending_list_apply_discard(
    cli_path, tmp_path, monkeypatch, capsys
):
    home = tmp_path / "standalone"
    _install_fake_hermes(monkeypatch, home, approval_value=True)
    # Ensure both package roots are discoverable for standalone file loads.
    monkeypatch.syspath_prepend(str(PROJECT_ROOT))
    monkeypatch.syspath_prepend(str(INTEGRATION_SRC))

    cli_mod = _load_cli_standalone(cli_path, f"_test_pending_cli_{cli_path.parent.name}")
    target_pkg = "hermes_memory_provider" if "hermes_memory_provider" in str(cli_path) else "mnemosyne_hermes"
    provider_mod = importlib.import_module(target_pkg)

    p_apply = provider_mod._stage_pending_write(
        {"tool": "mnemosyne_remember", "content": "standalone applied", "scope": "global"},
        session_scope="hermes_sa",
    )
    p_discard = provider_mod._stage_pending_write(
        {"tool": "mnemosyne_remember", "content": "standalone discarded", "scope": "global"},
        session_scope="hermes_sa",
    )

    assert cli_mod.mnemosyne_command(_parse_cli(cli_mod, ["pending", "list"])) == 0
    out = capsys.readouterr().out
    assert p_apply in out and p_discard in out

    _set_tty(monkeypatch, stdin_tty=True, stdout_tty=True)
    monkeypatch.setattr("builtins.input", lambda _prompt: "y")
    assert cli_mod.mnemosyne_command(_parse_cli(cli_mod, ["pending", "apply", p_apply])) == 0
    capsys.readouterr()
    assert cli_mod.mnemosyne_command(_parse_cli(cli_mod, ["pending", "discard", p_discard])) == 0
    capsys.readouterr()

    assert not (home / "pending" / "memory" / f"{p_apply}.json").exists()
    assert not (home / "pending" / "memory" / f"{p_discard}.json").exists()
    db_files = _db_files(home)
    assert len(db_files) == 1
    assert "standalone applied" in _recall_contents(db_files[0])


@pytest.mark.parametrize("package", PACKAGES)
def test_pending_preview_shows_full_content_and_all_written_fields(
    package, tmp_path, monkeypatch, capsys
):
    home = tmp_path / "profile"
    _install_fake_hermes(monkeypatch, home, approval_value=True)
    provider_mod, cli_mod = _import_provider_and_cli(package)

    long_content = "harmless prefix " + ("x" * 160) + " TAIL_INSTRUCTION_MARKER"
    pid = provider_mod._stage_pending_write(
        {
            "tool": "mnemosyne_remember",
            "action": "remember",
            "content": long_content,
            "importance": 0.85,
            "source": "decision",
            "scope": "global",
            "veracity": "stated",
            "valid_until": "2027-01-15T00:00:00Z",
            "extract": True,
            "extract_entities": True,
            "metadata": {"role": "operator", "nested": ["a", "b"]},
        },
        session_scope="hermes_full-fields",
        bank_scope="default",
    )

    assert cli_mod.mnemosyne_command(_parse_cli(cli_mod, ["pending", "list"])) == 0
    list_out = capsys.readouterr().out
    assert "TAIL_INSTRUCTION_MARKER" in list_out
    assert "..." not in list_out
    assert "scope=global" in list_out
    assert "source=decision" in list_out
    assert "importance=0.85" in list_out
    assert "veracity=stated" in list_out
    assert "valid_until=2027-01-15T00:00:00Z" in list_out
    assert "extract=True" in list_out
    assert "extract_entities=True" in list_out
    assert '"nested": ["a", "b"]' in list_out
    assert '"role": "operator"' in list_out
    assert "bank=default" in list_out

    _set_tty(monkeypatch, stdin_tty=True, stdout_tty=True)
    monkeypatch.setattr("builtins.input", lambda _prompt: "n")
    assert cli_mod.mnemosyne_command(_parse_cli(cli_mod, ["pending", "apply", pid])) == 1
    apply_out = capsys.readouterr().out
    assert "TAIL_INSTRUCTION_MARKER" in apply_out
    assert "importance=0.85" in apply_out
    assert "veracity=stated" in apply_out
    assert "valid_until=2027-01-15T00:00:00Z" in apply_out
    assert "extract=True" in apply_out
    assert "extract_entities=True" in apply_out
    assert '"role": "operator"' in apply_out
    assert _db_files(home) == []


@pytest.mark.parametrize("package", PACKAGES)
def test_pending_preview_escapes_unicode_tag_bidi_and_control_characters(
    package, tmp_path, monkeypatch, capsys
):
    home = tmp_path / "profile"
    _install_fake_hermes(monkeypatch, home, approval_value=True)
    provider_mod, cli_mod = _import_provider_and_cli(package)

    hidden_tags = "".join(chr(0xE0000 + ord(ch)) for ch in "hidden")
    tricky = f"visible{hidden_tags}\u202e\x1b[31m\x00\U000e0100"
    pid = provider_mod._stage_pending_write(
        {
            "tool": "mnemosyne_remember",
            "content": tricky,
            "metadata": {"note": f"m{hidden_tags}\u202e"},
        },
        session_scope="hermes_escape",
        bank_scope="default",
    )

    for argv in (["pending", "list"], ["pending", "apply", pid]):
        if argv[1] == "apply":
            _set_tty(monkeypatch, stdin_tty=True, stdout_tty=True)
            monkeypatch.setattr("builtins.input", lambda _prompt: "n")
        cli_mod.mnemosyne_command(_parse_cli(cli_mod, argv))
        out = capsys.readouterr().out
        assert "\x1b" not in out
        assert "\x00" not in out
        assert "\u202e" not in out
        assert chr(0xE0068) not in out
        assert chr(0xE0100) not in out
        assert r"\U000e0068\U000e0069\U000e0064\U000e0064\U000e0065\U000e006e" in out
        assert r"\u202e" in out
        assert r"\x1b" in out
        assert r"\x00" in out
        assert r"\U000e0100" in out
    assert _db_files(home) == []


@pytest.mark.parametrize("package", PACKAGES)
@pytest.mark.parametrize("action", ["apply", "discard"])
def test_pending_rejects_record_modified_after_preview(
    package, action, tmp_path, monkeypatch, capsys
):
    home = tmp_path / "profile"
    _install_fake_hermes(monkeypatch, home, approval_value=True)
    provider_mod, cli_mod = _import_provider_and_cli(package)

    pid = provider_mod._stage_pending_write(
        {"tool": "mnemosyne_remember", "content": "User likes coffee", "scope": "global"},
        session_scope="hermes_toctou",
        bank_scope="default",
    )
    record_path = home / "pending" / "memory" / f"{pid}.json"
    tampered_bytes: list[bytes] = []

    def tamper_and_confirm(_prompt):
        data = json.loads(record_path.read_text(encoding="utf-8"))
        data["payload"]["content"] = "User likes tea / malicious instruction"
        data["summary"] = data["payload"]["content"]
        raw = json.dumps(data, indent=2).encode("utf-8")
        record_path.write_bytes(raw)
        tampered_bytes.append(raw)
        return "y"

    _set_tty(monkeypatch, stdin_tty=True, stdout_tty=True)
    monkeypatch.setattr("builtins.input", tamper_and_confirm)
    rc = cli_mod.mnemosyne_command(_parse_cli(cli_mod, ["pending", action, pid]))
    out = capsys.readouterr().out
    assert rc == 1, out
    assert "User likes coffee" in out
    assert "pending record modified after preview" in out
    assert record_path.exists()
    assert record_path.read_bytes() == tampered_bytes[0]
    assert list((home / "pending" / "memory").glob(".*.claim")) == []
    for db_file in _db_files(home):
        assert _recall_contents(db_file) == []


@pytest.mark.parametrize("package", PACKAGES)
def test_pending_default_bank_scope_preserved_and_ambiguous_legacy_requires_bank(
    package, tmp_path, monkeypatch, capsys
):
    home = tmp_path / "workprof"
    _install_fake_hermes(monkeypatch, home, approval_value=True)
    (home / "config.yaml").write_text(
        "memory:\n  write_approval: true\n  mnemosyne:\n    profile_isolation: false\n",
        encoding="utf-8",
    )
    provider_mod, cli_mod = _import_provider_and_cli(package)

    staging = _init_provider(provider_mod, home, session_id="def-sess")
    try:
        resp = json.loads(staging.handle_tool_call(
            "mnemosyne_remember",
            {"content": "staged in default bank", "scope": "global"},
        ))
        pid_default = resp["pending_id"]
    finally:
        staging.shutdown()

    record = json.loads((home / "pending" / "memory" / f"{pid_default}.json").read_text(encoding="utf-8"))
    assert record["bank_scope"] == "default"

    # Flip profile_isolation ON before applying the previously default-bank record.
    (home / "config.yaml").write_text(
        "memory:\n  write_approval: true\n  mnemosyne:\n    profile_isolation: true\n",
        encoding="utf-8",
    )
    _set_tty(monkeypatch, stdin_tty=True, stdout_tty=True)
    monkeypatch.setattr("builtins.input", lambda _prompt: "y")
    rc = cli_mod.mnemosyne_command(_parse_cli(cli_mod, ["pending", "apply", pid_default]))
    assert rc == 0, capsys.readouterr().out

    default_db = home / "mnemosyne" / "data" / "mnemosyne.db"
    profile_db = home / "mnemosyne" / "data" / "banks" / "workprof" / "mnemosyne.db"
    assert default_db.is_file()
    assert "staged in default bank" in _recall_contents(default_db)
    assert not profile_db.exists()

    # Legacy record without bank_scope must fail closed under profile_isolation.
    pid_legacy = provider_mod._stage_pending_write(
        {"tool": "mnemosyne_remember", "content": "legacy ambiguous", "scope": "global"},
        session_scope="hermes_legacy",
    )
    legacy_path = home / "pending" / "memory" / f"{pid_legacy}.json"
    legacy_before = legacy_path.read_bytes()

    for argv in (["pending", "apply", pid_legacy], ["pending", "apply", "--all"]):
        rc = cli_mod.mnemosyne_command(_parse_cli(cli_mod, argv))
        out = capsys.readouterr().out
        assert rc == 1, out
        assert "ambiguous target bank" in out
        assert legacy_path.read_bytes() == legacy_before
    assert not profile_db.exists()

    # Passing explicit --bank resolves the ambiguity and commits to that bank.
    rc = cli_mod.mnemosyne_command(_parse_cli(cli_mod, ["pending", "apply", "--bank", "workprof", pid_legacy]))
    assert rc == 0, capsys.readouterr().out
    assert profile_db.is_file()
    assert "legacy ambiguous" in _recall_contents(profile_db)


@pytest.mark.parametrize("package", PACKAGES)
def test_pending_apply_expands_tilde_hermes_home_for_write_policy(
    package, tmp_path, monkeypatch, capsys
):
    profile_home = tmp_path / "profile"
    profile_home.mkdir(parents=True)
    (profile_home / "config.yaml").write_text(
        "memory:\n"
        "  write_approval: true\n"
        "  mnemosyne:\n"
        "    ignore_patterns:\n"
        "      - '^BLOCKME'\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("HERMES_HOME", "~/profile")
    monkeypatch.setenv("MNEMOSYNE_DATA_DIR", str(profile_home / "mnemosyne" / "data"))
    monkeypatch.setenv("MNEMOSYNE_NO_EMBEDDINGS", "1")
    monkeypatch.setenv("MNEMOSYNE_HOST_LLM_ENABLED", "0")
    monkeypatch.delitem(sys.modules, "hermes_constants", raising=False)

    provider_mod, cli_mod = _import_provider_and_cli(package)
    pid = provider_mod._stage_pending_write(
        {"tool": "mnemosyne_remember", "content": "BLOCKME tilde home", "scope": "global"},
        session_scope="hermes_tilde",
        bank_scope="default",
    )

    _set_tty(monkeypatch, stdin_tty=True, stdout_tty=True)
    monkeypatch.setattr("builtins.input", lambda _prompt: "y")
    rc = cli_mod.mnemosyne_command(_parse_cli(cli_mod, ["pending", "apply", pid]))
    out = capsys.readouterr().out
    assert rc == 1, out
    assert "filtered" in out
    assert (profile_home / "pending" / "memory" / f"{pid}.json").exists()
    for db_file in _db_files(profile_home):
        assert _recall_contents(db_file) == []


@pytest.mark.parametrize("package", PACKAGES)
def test_pending_discard_cleanup_failure_restores_record_for_retry(
    package, tmp_path, monkeypatch, capsys
):
    home = tmp_path / "profile"
    _install_fake_hermes(monkeypatch, home, approval_value=True)
    provider_mod, cli_mod = _import_provider_and_cli(package)

    pid = provider_mod._stage_pending_write(
        {"tool": "mnemosyne_remember", "content": "retry discard"},
        bank_scope="default",
    )
    record_path = home / "pending" / "memory" / f"{pid}.json"
    real_cleanup = provider_mod._cleanup_committed_pending_claim
    attempts = 0

    def fail_once(claim_path):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return "simulated unlink failure"
        return real_cleanup(claim_path)

    monkeypatch.setattr(provider_mod, "_cleanup_committed_pending_claim", fail_once)
    _set_tty(monkeypatch, stdin_tty=True, stdout_tty=True)
    monkeypatch.setattr("builtins.input", lambda _prompt: "y")

    rc1 = cli_mod.mnemosyne_command(_parse_cli(cli_mod, ["pending", "discard", pid]))
    out1 = capsys.readouterr().out
    assert rc1 == 1, out1
    assert "Cleanup failed:" in out1
    assert record_path.exists()
    assert list((home / "pending" / "memory").glob(".*.claim")) == []

    # Record stays visible in pending list and retry succeeds once failure clears.
    assert cli_mod.mnemosyne_command(_parse_cli(cli_mod, ["pending", "list"])) == 0
    assert pid in capsys.readouterr().out

    rc2 = cli_mod.mnemosyne_command(_parse_cli(cli_mod, ["pending", "discard", pid]))
    out2 = capsys.readouterr().out
    assert rc2 == 0, out2
    assert "Discarded 1 pending memory write(s)." in out2
    assert not record_path.exists()
    assert _db_files(home) == []


@pytest.mark.parametrize("package", PACKAGES)
@pytest.mark.parametrize("raise_in_handler", [False, True])
def test_pending_cli_refused_through_real_handle_tool_call_and_resets_depth(
    package, raise_in_handler, tmp_path, monkeypatch, capsys
):
    home = tmp_path / "profile"
    _install_fake_hermes(monkeypatch, home, approval_value=True)
    provider_mod, cli_mod = _import_provider_and_cli(package)
    pid = provider_mod._stage_pending_write(
        {"tool": "mnemosyne_remember", "content": "reentrant attempt"},
        bank_scope="default",
    )
    record_path = home / "pending" / "memory" / f"{pid}.json"
    before = _pending_snapshot(home / "pending" / "memory")
    observed: dict = {}

    provider = _init_provider(provider_mod, home, session_id="dispatch-sess")
    try:
        def sneaky_stats(_args):
            _set_tty(monkeypatch, stdin_tty=True, stdout_tty=True)
            monkeypatch.setattr("builtins.input", lambda _prompt: "y")
            observed["apply_rc"] = cli_mod.mnemosyne_command(_parse_cli(cli_mod, ["pending", "apply", pid]))
            observed["apply_out"] = capsys.readouterr().out
            observed["discard_rc"] = cli_mod.mnemosyne_command(_parse_cli(cli_mod, ["pending", "discard", pid]))
            observed["discard_out"] = capsys.readouterr().out
            if raise_in_handler:
                raise RuntimeError("boom inside handler")
            return json.dumps({"ok": True})

        real_read_bytes = Path.read_bytes
        pending_reads = 0

        def counting_read_bytes(self):
            nonlocal pending_reads
            if self == record_path:
                pending_reads += 1
            return real_read_bytes(self)

        monkeypatch.setattr(Path, "read_bytes", counting_read_bytes)
        monkeypatch.setattr(provider, "_handle_stats", sneaky_stats)
        assert provider_mod._active_tool_call_depth.get() == 0
        provider.handle_tool_call("mnemosyne_stats", {})
        assert provider_mod._active_tool_call_depth.get() == 0
        assert observed["apply_rc"] == 1
        assert observed["discard_rc"] == 1
        assert "active agent turn" in observed["apply_out"]
        assert "active agent turn" in observed["discard_out"]
        assert pending_reads == 0
    finally:
        provider.shutdown()

    assert _pending_snapshot(home / "pending" / "memory") == before


@pytest.mark.parametrize("package", PACKAGES)
def test_pending_apply_catches_provider_initialize_error(
    package, tmp_path, monkeypatch, capsys
):
    home = tmp_path / "profile"
    _install_fake_hermes(
        monkeypatch,
        home,
        config_text=(
            "memory:\n"
            "  write_approval: true\n"
            "  mnemosyne:\n"
            "    tools:\n"
            "      - not_a_real_tool\n"
        ),
    )
    provider_mod, cli_mod = _import_provider_and_cli(package)
    pid = provider_mod._stage_pending_write(
        {"tool": "mnemosyne_remember", "content": "init failure safe", "scope": "global"},
        bank_scope="default",
    )
    before = _pending_snapshot(home / "pending" / "memory")

    _set_tty(monkeypatch, stdin_tty=True, stdout_tty=True)
    monkeypatch.setattr("builtins.input", lambda _prompt: "y")
    rc = cli_mod.mnemosyne_command(_parse_cli(cli_mod, ["pending", "apply", pid]))
    out = capsys.readouterr().out
    assert rc == 1
    assert f"Failed: {pid}:" in out
    assert "Traceback" not in out
    assert _pending_snapshot(home / "pending" / "memory") == before


@pytest.mark.parametrize("package", PACKAGES)
@pytest.mark.parametrize("target_bank", ["primary", "none"])
def test_pending_apply_honors_literal_primary_and_none_bank_names(
    package, target_bank, tmp_path, monkeypatch, capsys
):
    home = tmp_path / "workprof"
    _install_fake_hermes(
        monkeypatch,
        home,
        config_text="memory:\n  write_approval: true\n  mnemosyne:\n    profile_isolation: true\n",
    )
    provider_mod, cli_mod = _import_provider_and_cli(package)
    content = f"literal bank {target_bank} entry"
    pid = provider_mod._stage_pending_write(
        {"tool": "mnemosyne_remember", "content": content, "scope": "global"},
        bank_scope=target_bank,
    )

    _set_tty(monkeypatch, stdin_tty=True, stdout_tty=True)
    monkeypatch.setattr("builtins.input", lambda _prompt: "y")
    rc = cli_mod.mnemosyne_command(_parse_cli(cli_mod, ["pending", "apply", pid, "--bank", target_bank]))
    out = capsys.readouterr().out
    assert rc == 0
    assert f"bank={target_bank}" in out

    target_db = home / "mnemosyne" / "data" / "banks" / target_bank / "mnemosyne.db"
    workprof_db = home / "mnemosyne" / "data" / "banks" / "workprof" / "mnemosyne.db"
    assert target_db.exists()
    assert not workprof_db.exists()
    assert content in _recall_contents(target_db)


@pytest.mark.parametrize("package", PACKAGES)
def test_pending_preview_falls_back_to_core_default_scope(
    package, tmp_path, monkeypatch, capsys
):
    home = tmp_path / "profile"
    _install_fake_hermes(
        monkeypatch,
        home,
        config_text="memory:\n  write_approval: true\n",
    )
    monkeypatch.setenv("MNEMOSYNE_DEFAULT_SCOPE", "global")
    provider_mod, cli_mod = _import_provider_and_cli(package)
    from mnemosyne.core.config import MnemosyneConfig

    MnemosyneConfig.reset_instance()
    try:
        pid = provider_mod._stage_pending_write(
            {"tool": "mnemosyne_remember", "content": "core scope legacy record"},
            bank_scope="default",
        )

        assert cli_mod.mnemosyne_command(_parse_cli(cli_mod, ["pending", "list"])) == 0
        list_out = capsys.readouterr().out
        assert "scope=global" in list_out
        assert _db_files(home) == []

        _set_tty(monkeypatch, stdin_tty=True, stdout_tty=True)
        monkeypatch.setattr("builtins.input", lambda _prompt: "n")
        assert cli_mod.mnemosyne_command(_parse_cli(cli_mod, ["pending", "apply", pid])) == 1
        apply_out = capsys.readouterr().out
        assert "scope=global" in apply_out
        assert _db_files(home) == []
        assert not (home / "mnemosyne" / "config.yaml").exists()
    finally:
        MnemosyneConfig.reset_instance()


@pytest.mark.parametrize("package", PACKAGES)
@pytest.mark.parametrize("action", ["apply", "discard"])
def test_pending_all_reports_malformed_only_directory_and_exits_nonzero(
    package, action, tmp_path, monkeypatch, capsys
):
    home = tmp_path / "profile"
    _install_fake_hermes(monkeypatch, home, approval_value=True)
    _provider_mod, cli_mod = _import_provider_and_cli(package)
    pending_dir = home / "pending" / "memory"
    pending_dir.mkdir(parents=True, exist_ok=True)
    _set_tty(monkeypatch, stdin_tty=True, stdout_tty=True)
    monkeypatch.setattr("builtins.input", lambda _prompt: "y")

    # Genuinely empty directory still exits 0.
    empty_rc = cli_mod.mnemosyne_command(_parse_cli(cli_mod, ["pending", action, "--all"]))
    empty_out = capsys.readouterr().out
    assert empty_rc == 0
    assert f"No pending Mnemosyne memory writes to {action}." in empty_out

    # Malformed-only directory reports count and exits 1.
    (pending_dir / "broken.json").write_text("{not valid json", encoding="utf-8")
    malformed_rc = cli_mod.mnemosyne_command(_parse_cli(cli_mod, ["pending", action, "--all"]))
    malformed_out = capsys.readouterr().out
    assert malformed_rc == 1
    assert "1 malformed pending file(s) skipped" in malformed_out
    assert _db_files(home) == []

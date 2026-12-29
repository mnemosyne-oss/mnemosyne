"""Regression tests for per-home ownership gaps in mnemosyne_hermes (#1586).

Covers all four points filed as a follow-up to #1567:
  1. Pending auto-sleep skips when an unresolved-profile binding's database
     becomes read-only under a named profile, while still running when a
     different home becomes read-only on another database (Refs #1587).
  2. Explicit ``channel_id`` ownership is tracked per binding slot so another
     home initialized without a channel cannot make session switches overwrite
     the first home's explicit channel.
  3. Audit logs are owned per binding slot so each home writes audit events to
     its own database and initializing home B never closes or replaces home A's
     audit log.
  4. ``shutdown()`` clears and closes every tracked home's Beam/wrapper handles
     and audit logs without failing on nonexistent ``Mnemosyne.close()`` calls.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import sys
import types
from pathlib import Path
from unittest.mock import Mock

import pytest
from mnemosyne.core.config import MnemosyneConfig

import mnemosyne_hermes
from mnemosyne_hermes import MnemosyneMemoryProvider


@pytest.fixture
def fake_host(monkeypatch, tmp_path):
    """Minimal turn-scoped Hermes host stub with home and active profile."""
    state = {"home": None, "profile": None}

    consts = types.ModuleType("hermes_constants")
    consts.get_hermes_home = lambda: state["home"]
    consts.hermes_home_key = lambda home=None: str(
        home if home is not None else state["home"]
    )

    cli = types.ModuleType("hermes_cli")
    config = types.ModuleType("hermes_cli.config")
    config.load_config = lambda: {}
    config.cfg_get = lambda _cfg, *_keys, default=None: default
    profiles = types.ModuleType("hermes_cli.profiles")
    profiles.get_active_profile_name = lambda: state["profile"]
    cli.config = config
    cli.profiles = profiles

    monkeypatch.setitem(sys.modules, "hermes_constants", consts)
    monkeypatch.setitem(sys.modules, "hermes_cli", cli)
    monkeypatch.setitem(sys.modules, "hermes_cli.config", config)
    monkeypatch.setitem(sys.modules, "hermes_cli.profiles", profiles)
    monkeypatch.setenv("MNEMOSYNE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("MNEMOSYNE_NO_EMBEDDINGS", "1")
    monkeypatch.setenv("MNEMOSYNE_HOST_LLM_ENABLED", "0")
    monkeypatch.setenv("MNEMOSYNE_LLM_ENABLED", "false")
    MnemosyneConfig.reset_instance()
    try:
        yield state
    finally:
        MnemosyneConfig.reset_instance()


def _make_home(tmp_path: Path, name: str) -> Path:
    home = tmp_path / name
    home.mkdir(parents=True, exist_ok=True)
    return home


def _audit_rows(db_path: Path) -> list[tuple[str, str, str]]:
    with sqlite3.connect(str(db_path)) as conn:
        table = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='memory_audit_events'"
        ).fetchone()
        if table is None:
            return []
        return conn.execute(
            "SELECT action, memory_id, source_tool FROM memory_audit_events ORDER BY event_id"
        ).fetchall()


# ---------------------------------------------------------------------------
# Point 1: Auto-sleep read-only successor vs cross-home negative control
# ---------------------------------------------------------------------------


def test_auto_sleep_skips_same_home_read_only_successor_but_runs_across_other_home(
    tmp_path, fake_host, monkeypatch
):
    """Same-home read-only successor skips auto-sleep; other-home read-only does not."""
    home_a = _make_home(tmp_path, "home-a")
    home_b = _make_home(tmp_path, "home-b")

    # Negative control: Home A (writable, profile_isolation=True, profile=None)
    # queues auto-sleep, then Home B (read-only cron, DB B) becomes current.
    # Home A's auto-sleep MUST still consolidate DB A.
    provider = MnemosyneMemoryProvider()
    try:
        fake_host.update(home=str(home_a), profile=None)
        provider.initialize(
            "sess-a",
            hermes_home=str(home_a),
            agent_context="primary",
            profile_isolation=True,
            read_only_contexts=["cron"],
            auto_sleep=False,
        )
        beam_a = provider._beam
        assert beam_a is not None
        sleep_args = {"db_path": beam_a.db_path, "session_id": beam_a.session_id}
        snapshot = (2, 1, sleep_args, "default", "primary")

        ensure_lock = provider._ensure_beam_access_lock
        constructor = Mock(return_value=Mock())

        def lock_after_home_b_cron():
            monkeypatch.setattr(provider, "_ensure_beam_access_lock", ensure_lock)
            fake_host.update(home=str(home_b), profile="default")
            provider.initialize(
                "sess-b",
                hermes_home=str(home_b),
                agent_context="cron",
                profile_isolation=True,
                read_only_contexts=["cron"],
                auto_sleep=False,
            )
            monkeypatch.setattr(mnemosyne_hermes, "_get_beam_class", lambda: constructor)
            return ensure_lock()

        def capture(*_args):
            monkeypatch.setattr(
                provider, "_ensure_beam_access_lock", lock_after_home_b_cron
            )
            return snapshot

        monkeypatch.setattr(provider, "_auto_sleep_snapshot_locked", capture)
        fake_host.update(home=str(home_a), profile=None)
        provider._maybe_auto_sleep()
        assert constructor.called is True

        # Same-home read-only successor: Home A re-initializes with profile="default"
        # as read-only cron before the worker runs -> MUST skip consolidation.
        constructor_same_home = Mock(return_value=Mock())

        def lock_after_home_a_cron():
            monkeypatch.setattr(provider, "_ensure_beam_access_lock", ensure_lock)
            fake_host.update(home=str(home_a), profile="default")
            provider.initialize(
                "sess-a-cron",
                hermes_home=str(home_a),
                agent_context="cron",
                profile_isolation=True,
                read_only_contexts=["cron"],
                auto_sleep=False,
            )
            monkeypatch.setattr(
                mnemosyne_hermes, "_get_beam_class", lambda: constructor_same_home
            )
            return ensure_lock()

        def capture_same_home(*_args):
            monkeypatch.setattr(
                provider, "_ensure_beam_access_lock", lock_after_home_a_cron
            )
            return snapshot

        monkeypatch.setattr(provider, "_auto_sleep_snapshot_locked", capture_same_home)
        fake_host.update(home=str(home_a), profile=None)
        provider._maybe_auto_sleep()
        assert constructor_same_home.called is False
    finally:
        provider.shutdown()


# ---------------------------------------------------------------------------
# Point 2: Per-binding _channel_id_explicit
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("profile_isolation", [False, True])
def test_explicit_channel_id_is_isolated_per_home(
    tmp_path, fake_host, profile_isolation
):
    """Home B initialized without channel_id must not let switches overwrite home A's."""
    home_a = _make_home(tmp_path, "chan-a")
    home_b = _make_home(tmp_path, "chan-b")

    # Constructing while a host home is already resolvable must succeed.
    fake_host.update(home=str(home_a), profile="profile_a")
    provider = MnemosyneMemoryProvider()
    assert provider._channel_id_explicit is False

    try:
        provider.initialize(
            "SESS-A1",
            hermes_home=str(home_a),
            agent_identity="profile_a",
            channel_id="team-a",
            profile_isolation=profile_isolation,
            auto_sleep=False,
        )
        beam_a = provider._beam
        mem_a = provider._memory
        assert beam_a is not None
        assert beam_a.channel_id == "team-a"
        assert provider._channel_id_explicit is True

        # Home B initializes WITHOUT an explicit channel_id.
        fake_host.update(home=str(home_b), profile="profile_b")
        provider.initialize(
            "SESS-B1",
            hermes_home=str(home_b),
            agent_identity="profile_b",
            profile_isolation=profile_isolation,
            auto_sleep=False,
        )
        beam_b = provider._beam
        assert beam_b is not None
        assert beam_b.channel_id == "hermes_SESS-B1"
        assert provider._channel_id_explicit is False

        # Session switch and scoped turn on Home A must preserve channel_id="team-a".
        fake_host.update(home=str(home_a), profile="profile_a")
        assert provider._channel_id_explicit is True
        provider.on_session_switch("SESS-A2")
        assert beam_a.session_id == "hermes_SESS-A2"
        assert beam_a.channel_id == "team-a"
        if mem_a is not None:
            assert mem_a.session_id == "hermes_SESS-A2"
            assert mem_a.channel_id == "team-a"

        provider.sync_turn(
            "Home A scoped turn keeping explicit channel",
            "",
            session_id="SESS-A3",
        )
        with sqlite3.connect(str(beam_a.db_path)) as conn:
            rows_a = conn.execute(
                "SELECT session_id, channel_id FROM working_memory ORDER BY id"
            ).fetchall()
        assert rows_a == [("hermes_SESS-A3", "team-a")]
        assert beam_a.channel_id == "team-a"

        # Session switch on Home B must continue tracking Home B's session id.
        fake_host.update(home=str(home_b), profile="profile_b")
        assert provider._channel_id_explicit is False
        provider.on_session_switch("SESS-B2")
        assert beam_b.session_id == "hermes_SESS-B2"
        assert beam_b.channel_id == "hermes_SESS-B2"

        # Re-initializing Home A without channel_id clears only Home A's flag.
        fake_host.update(home=str(home_b), profile="profile_b")
        provider.initialize(
            "SESS-B3",
            hermes_home=str(home_b),
            agent_identity="profile_b",
            channel_id="team-b",
            profile_isolation=profile_isolation,
            auto_sleep=False,
        )
        beam_b_explicit = provider._beam
        assert beam_b_explicit is not None

        fake_host.update(home=str(home_a), profile="profile_a")
        provider.initialize(
            "SESS-A4",
            hermes_home=str(home_a),
            agent_identity="profile_a",
            profile_isolation=profile_isolation,
            auto_sleep=False,
        )
        beam_a_implicit = provider._beam
        assert beam_a_implicit is not None
        assert provider._channel_id_explicit is False
        provider.on_session_switch("SESS-A5")
        assert beam_a_implicit.channel_id == "hermes_SESS-A5"

        fake_host.update(home=str(home_b), profile="profile_b")
        assert provider._channel_id_explicit is True
        provider.on_session_switch("SESS-B4")
        assert beam_b_explicit.channel_id == "team-b"
    finally:
        provider.shutdown()


# ---------------------------------------------------------------------------
# Point 3: Per-binding _audit log
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("profile_isolation", [False, True])
def test_audit_log_is_isolated_per_home(tmp_path, fake_host, profile_isolation):
    """After home B initializes, home A's audit rows still land in home A's DB."""
    home_a = _make_home(tmp_path, "audit-a")
    home_b = _make_home(tmp_path, "audit-b")

    provider = MnemosyneMemoryProvider()
    try:
        fake_host.update(home=str(home_a), profile="profile_a")
        provider.initialize(
            "SESS-A",
            hermes_home=str(home_a),
            agent_identity="profile_a",
            profile_isolation=profile_isolation,
            auto_sleep=False,
        )
        beam_a = provider._beam
        audit_a = provider._audit
        assert beam_a is not None
        assert audit_a is not None

        # Initialize Home B under its own host profile while Home A stays live.
        fake_host.update(home=str(home_b), profile="profile_b")
        provider.initialize(
            "SESS-B",
            hermes_home=str(home_b),
            agent_identity="profile_b",
            profile_isolation=profile_isolation,
            auto_sleep=False,
        )

        # Home A's turn: audit handle must still be audit_a and write to DB A.
        fake_host.update(home=str(home_a), profile="profile_a")
        assert provider._audit is audit_a
        res_a = json.loads(
            provider.handle_tool_call(
                "mnemosyne_remember",
                {"content": "Home A audit event fact", "source": "fact"},
            )
        )
        assert res_a["status"] == "stored"

        # Home B's turn: audit handle must be distinct and write to DB B.
        fake_host.update(home=str(home_b), profile="profile_b")
        beam_b = provider._beam
        audit_b = provider._audit
        assert beam_b is not None
        assert audit_b is not None
        assert audit_b is not audit_a
        res_b = json.loads(
            provider.handle_tool_call(
                "mnemosyne_remember",
                {"content": "Home B audit event fact", "source": "fact"},
            )
        )
        assert res_b["status"] == "stored"

        # Uninitialized Home C: _audit_event must be a silent no-op.
        fake_host.update(home=str(tmp_path / "uninitialized-c"), profile="profile_c")
        assert provider._audit is None
        provider._audit_event("remember", memory_id="must-not-write")

        assert _audit_rows(Path(beam_a.db_path)) == [
            ("remember", res_a["memory_id"], "mnemosyne_remember")
        ]
        assert _audit_rows(Path(beam_b.db_path)) == [
            ("remember", res_b["memory_id"], "mnemosyne_remember")
        ]

        # Initialize Home C while Home A's turn is active: Home A's audit log
        # must stay open and untouched (prior bug closed self._audit before
        # binding routing switched to the initializing home).
        home_c = _make_home(tmp_path, "audit-c")
        fake_host.update(home=str(home_a), profile="profile_a")
        provider.initialize(
            "SESS-C",
            hermes_home=str(home_c),
            agent_identity="profile_a",
            profile_isolation=profile_isolation,
            auto_sleep=False,
        )
        assert provider._audit is audit_a
        assert audit_a._conn is not None
        res_a2 = json.loads(
            provider.handle_tool_call(
                "mnemosyne_remember",
                {"content": "Home A second audit event", "source": "fact"},
            )
        )
        assert res_a2["status"] == "stored"
        assert _audit_rows(Path(beam_a.db_path)) == [
            ("remember", res_a["memory_id"], "mnemosyne_remember"),
            ("remember", res_a2["memory_id"], "mnemosyne_remember"),
        ]

        # Re-initializing Home A closes only Home A's prior audit log.
        fake_host.update(home=str(home_a), profile="profile_a")
        provider.initialize(
            "SESS-A2",
            hermes_home=str(home_a),
            agent_identity="profile_a",
            profile_isolation=profile_isolation,
            auto_sleep=False,
        )
        assert audit_a._conn is None
        assert audit_b._conn is not None
        assert provider._audit is not None
        assert provider._audit is not audit_a
        assert provider._audit is not audit_b
    finally:
        provider.shutdown()


def test_same_home_isolated_profiles_keep_separate_channel_and_audit_ownership(
    tmp_path, fake_host
):
    """Two isolated profiles sharing one home isolate both channel_id_explicit and audit."""
    shared_home = _make_home(tmp_path, "shared-home")
    provider = MnemosyneMemoryProvider()
    try:
        fake_host.update(home=str(shared_home), profile="alpha")
        provider.initialize(
            "SESS-ALPHA-1",
            hermes_home=str(shared_home),
            agent_identity="alpha",
            channel_id="chan-alpha",
            profile_isolation=True,
            auto_sleep=False,
        )
        beam_alpha = provider._beam
        audit_alpha = provider._audit
        assert beam_alpha is not None and audit_alpha is not None

        fake_host.update(home=str(shared_home), profile="beta")
        provider.initialize(
            "SESS-BETA-1",
            hermes_home=str(shared_home),
            agent_identity="beta",
            profile_isolation=True,
            auto_sleep=False,
        )
        beam_beta = provider._beam
        audit_beta = provider._audit
        assert beam_beta is not None and audit_beta is not None
        assert audit_beta is not audit_alpha

        fake_host.update(home=str(shared_home), profile="alpha")
        provider.on_session_switch("SESS-ALPHA-2")
        assert beam_alpha.channel_id == "chan-alpha"
        res_alpha = json.loads(
            provider.handle_tool_call(
                "mnemosyne_remember",
                {"content": "Alpha isolated profile fact", "source": "fact"},
            )
        )
        assert res_alpha["status"] == "stored"

        fake_host.update(home=str(shared_home), profile="beta")
        provider.on_session_switch("SESS-BETA-2")
        assert beam_beta.channel_id == "hermes_SESS-BETA-2"
        res_beta = json.loads(
            provider.handle_tool_call(
                "mnemosyne_remember",
                {"content": "Beta isolated profile fact", "source": "fact"},
            )
        )
        assert res_beta["status"] == "stored"

        assert _audit_rows(Path(beam_alpha.db_path)) == [
            ("remember", res_alpha["memory_id"], "mnemosyne_remember")
        ]
        assert _audit_rows(Path(beam_beta.db_path)) == [
            ("remember", res_beta["memory_id"], "mnemosyne_remember")
        ]
    finally:
        provider.shutdown()


# ---------------------------------------------------------------------------
# Point 4: Shutdown cleans every home and closes handles without wrapper errors
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("profile_isolation", [False, True])
@pytest.mark.parametrize("shutdown_turn", ["home_b", "out_of_turn", "uninitialized"])
def test_shutdown_clears_and_closes_all_homes_without_debug_errors(
    tmp_path, fake_host, caplog, profile_isolation, shutdown_turn
):
    """shutdown() must clear and close every home's beam, handles, and audit log."""
    home_a = _make_home(tmp_path, "shut-a")
    home_b = _make_home(tmp_path, "shut-b")
    shared_a = tmp_path / "shared-a" / "mnemosyne.db"

    provider = MnemosyneMemoryProvider()
    fake_host.update(home=str(home_a), profile="profile_a")
    provider.initialize(
        "SESS-A",
        hermes_home=str(home_a),
        agent_identity="profile_a",
        profile_isolation=profile_isolation,
        shared_surface_path=str(shared_a),
        auto_sleep=False,
    )
    beam_a = provider._beam
    audit_a = provider._audit
    assert beam_a is not None and audit_a is not None

    fake_host.update(home=str(home_b), profile="profile_b")
    provider.initialize(
        "SESS-B",
        hermes_home=str(home_b),
        agent_identity="profile_b",
        profile_isolation=profile_isolation,
        auto_sleep=False,
    )
    beam_b = provider._beam
    audit_b = provider._audit
    assert beam_b is not None and audit_b is not None

    # Also open a shared-surface beam on Home A after Home B initialized.
    fake_host.update(home=str(home_a), profile="profile_a")
    provider._ensure_surface_beam()
    surface_a = provider._surface_beam
    assert surface_a is not None

    if shutdown_turn == "home_b":
        fake_host.update(home=str(home_b), profile="profile_b")
    elif shutdown_turn == "out_of_turn":
        fake_host.update(home=None, profile=None)
    else:
        fake_host.update(home=str(tmp_path / "never-init"), profile="ghost")

    with caplog.at_level(logging.DEBUG, logger="mnemosyne_hermes"):
        provider.shutdown()
        # Second shutdown must be a clean no-op.
        provider.shutdown()

    debug_messages = [record.getMessage() for record in caplog.records]
    assert not any("could not close" in msg for msg in debug_messages), debug_messages

    # No home's beam, memory, audit, or surface beam may stay set.
    for home, profile in (
        (str(home_a), "profile_a"),
        (str(home_b), "profile_b"),
        (None, None),
    ):
        fake_host.update(home=home, profile=profile)
        assert provider._beam is None
        assert provider._memory is None
        assert provider._audit is None
        assert provider._surface_beam is None

    for slot in provider.__dict__["_bindings"].values():
        assert slot.get("beam") is None
        assert slot.get("memory") is None
        assert slot.get("audit") is None

    # All provider-owned SQLite connections and audit connections are closed.
    for conn in (beam_a.conn, beam_b.conn, surface_a.conn):
        with pytest.raises(sqlite3.ProgrammingError):
            conn.execute("SELECT 1")
    assert audit_a._conn is None
    assert audit_b._conn is None


def test_reinitialize_same_home_closes_prior_handles_without_debug_error(
    tmp_path, fake_host, caplog
):
    """Re-initializing an isolated home closes its prior handle without AttributeError."""
    home_a = _make_home(tmp_path, "reinit-a")
    provider = MnemosyneMemoryProvider()
    try:
        fake_host.update(home=str(home_a), profile="profile_a")
        provider.initialize(
            "SESS-1",
            hermes_home=str(home_a),
            agent_identity="profile_a",
            profile_isolation=True,
            auto_sleep=False,
        )
        first_beam = provider._beam
        first_audit = provider._audit
        assert first_beam is not None and first_audit is not None

        with caplog.at_level(logging.DEBUG, logger="mnemosyne_hermes"):
            provider.initialize(
                "SESS-2",
                hermes_home=str(home_a),
                agent_identity="profile_a",
                profile_isolation=True,
                auto_sleep=False,
            )

        debug_messages = [record.getMessage() for record in caplog.records]
        assert not any("could not close" in msg for msg in debug_messages), debug_messages
        with pytest.raises(sqlite3.ProgrammingError):
            first_beam.conn.execute("SELECT 1")
        assert first_audit._conn is None
        assert provider._beam is not None
        assert provider._beam.conn.execute("SELECT 1").fetchone()[0] == 1
    finally:
        provider.shutdown()


def test_shutdown_clears_external_beam_without_closing_caller_connection(
    tmp_path, fake_host, monkeypatch
):
    """Externally supplied Beams are detached without calling close() or closing conn."""
    from mnemosyne.core.beam import BeamMemory

    class _ClosableBeam(BeamMemory):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.close_calls = 0

        def close(self) -> None:
            self.close_calls += 1
            self.conn.close()

    # 1. Ambient/out-of-turn injection (fake_host home=None) AND concrete-home
    # injection (after initializing a home, caller overrides _beam / _surface_beam).
    ambient_beam = _ClosableBeam(
        session_id="external-ambient", db_path=tmp_path / "external_ambient.db"
    )
    home_a = _make_home(tmp_path, "external-home-a")
    injected_home_beam = _ClosableBeam(
        session_id="external-home", db_path=tmp_path / "external_home.db"
    )
    injected_surface_beam = _ClosableBeam(
        session_id="external-surface", db_path=tmp_path / "external_surface.db"
    )
    provider = MnemosyneMemoryProvider()
    provider._beam = ambient_beam

    fake_host.update(home=str(home_a), profile="profile_a")
    provider.initialize(
        "SESS-A",
        hermes_home=str(home_a),
        agent_identity="profile_a",
        auto_sleep=False,
    )
    replaced_provider_conn = provider._beam.conn
    reinit_external_beam = _ClosableBeam(
        session_id="external-reinit", db_path=tmp_path / "external_reinit.db"
    )
    provider._beam = reinit_external_beam

    # Re-initializing home_a must detach reinit_external_beam without calling close(),
    # while closing the earlier provider-owned SQLite connection.
    provider.initialize(
        "SESS-A2",
        hermes_home=str(home_a),
        agent_identity="profile_a",
        auto_sleep=False,
    )
    assert reinit_external_beam.close_calls == 0
    assert reinit_external_beam.conn.execute("SELECT 1").fetchone()[0] == 1
    with pytest.raises(sqlite3.ProgrammingError):
        replaced_provider_conn.execute("SELECT 1")

    replaced_provider_conn_2 = provider._beam.conn
    provider._beam = injected_home_beam
    provider._surface_beam = injected_surface_beam

    try:
        provider.shutdown()
        assert provider._beam is None
        assert provider._surface_beam is None
        fake_host.update(home=None, profile=None)
        assert provider._beam is None

        # Provider's own replaced SQLite handle was closed, while caller-owned
        # Beams never had .close() called and keep live connections.
        with pytest.raises(sqlite3.ProgrammingError):
            replaced_provider_conn_2.execute("SELECT 1")

        for ext_beam in (
            ambient_beam,
            reinit_external_beam,
            injected_home_beam,
            injected_surface_beam,
        ):
            assert ext_beam.close_calls == 0
            assert ext_beam.conn.execute("SELECT 1").fetchone()[0] == 1
    finally:
        for ext_beam in (
            ambient_beam,
            reinit_external_beam,
            injected_home_beam,
            injected_surface_beam,
        ):
            ext_beam.conn.close()

    # Positive control: when the provider itself constructs a _ClosableBeam,
    # shutdown() DOES invoke its .close() method.
    monkeypatch.setattr(mnemosyne_hermes, "_get_beam_class", lambda: _ClosableBeam)
    owned_provider = MnemosyneMemoryProvider()
    fake_host.update(home=str(home_a), profile="profile_a")
    owned_provider.initialize(
        "SESS-OWNED",
        hermes_home=str(home_a),
        agent_identity="profile_a",
        auto_sleep=False,
    )
    owned_beam = owned_provider._beam
    assert isinstance(owned_beam, _ClosableBeam)
    owned_provider.shutdown()
    assert owned_beam.close_calls == 1
    with pytest.raises(sqlite3.ProgrammingError):
        owned_beam.conn.execute("SELECT 1")


@pytest.mark.parametrize("profile_isolation", [False, True])
def test_legacy_persona_handler_rebuilds_after_provider_reinit_and_shutdown(
    tmp_path, fake_host, monkeypatch, profile_isolation
):
    """Module-level _persona_adapter is invalidated when its provider Beam closes."""
    home_a = _make_home(tmp_path, "persona-home-a")
    home_b = _make_home(tmp_path, "persona-home-b")
    home_other = _make_home(tmp_path, "persona-home-other")

    provider = MnemosyneMemoryProvider()
    other_provider = MnemosyneMemoryProvider()
    monkeypatch.setattr(mnemosyne_hermes, "_provider", provider)
    monkeypatch.setattr(mnemosyne_hermes, "_persona_adapter", None)

    promote = mnemosyne_hermes._get_persona_handler("mnemosyne_persona_promote")
    list_personas = mnemosyne_hermes._get_persona_handler("mnemosyne_persona_list")

    try:
        fake_host.update(home=str(home_a), profile="profile_a")
        provider.initialize(
            "SESS-1",
            hermes_home=str(home_a),
            agent_identity="profile_a",
            profile_isolation=profile_isolation,
            auto_sleep=False,
        )
        first_beam = provider._beam
        assert first_beam is not None

        remembered = json.loads(
            provider.handle_tool_call(
                "mnemosyne_remember",
                {"content": "Prefers concise diffs and direct answers.", "source": "preference"},
            )
        )
        assert remembered["status"] == "stored"

        promoted = json.loads(
            promote(
                {
                    "memory_id": remembered["memory_id"],
                    "tier": "long_term",
                    "reason": "consistent style preference",
                }
            )
        )
        assert promoted["status"] == "ok"
        first_adapter = mnemosyne_hermes._persona_adapter
        assert first_adapter is not None
        assert first_adapter._beam is first_beam

        # Shutting down an unrelated provider instance must not drop provider's adapter.
        fake_host.update(home=str(home_other), profile="profile_other")
        other_provider.initialize(
            "SESS-OTHER",
            hermes_home=str(home_other),
            agent_identity="profile_other",
            profile_isolation=profile_isolation,
            auto_sleep=False,
        )
        other_provider.shutdown()
        assert mnemosyne_hermes._persona_adapter is first_adapter

        # Re-initializing home_a closes first_beam and must invalidate _persona_adapter
        # so the legacy handler rebuilds against second_beam instead of failing on a
        # closed SQLite connection.
        fake_host.update(home=str(home_a), profile="profile_a")
        provider.initialize(
            "SESS-2",
            hermes_home=str(home_a),
            agent_identity="profile_a",
            profile_isolation=profile_isolation,
            auto_sleep=False,
        )
        second_beam = provider._beam
        assert second_beam is not None and second_beam is not first_beam
        assert mnemosyne_hermes._persona_adapter is None

        listed = json.loads(list_personas({}))
        assert listed["status"] == "ok", listed
        assert listed["count"] == 1
        assert mnemosyne_hermes._persona_adapter is not None
        assert mnemosyne_hermes._persona_adapter._beam is second_beam

        # Initialize home_b on the same provider (also invalidates prior adapters),
        # re-populate _persona_adapter on home_a, then shut down during home_b's turn.
        fake_host.update(home=str(home_b), profile="profile_b")
        provider.initialize(
            "SESS-B",
            hermes_home=str(home_b),
            agent_identity="profile_b",
            profile_isolation=profile_isolation,
            auto_sleep=False,
        )
        fake_host.update(home=str(home_a), profile="profile_a")
        assert json.loads(list_personas({}))["status"] == "ok"
        assert mnemosyne_hermes._persona_adapter is not None
        assert mnemosyne_hermes._persona_adapter._beam is second_beam

        fake_host.update(home=str(home_b), profile="profile_b")
        provider.shutdown()
        assert mnemosyne_hermes._persona_adapter is None
    finally:
        other_provider.shutdown()
        provider.shutdown()

"""Acceptance cases for read-only cron on both Hermes providers (issue #1508)."""

import importlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from mnemosyne.core import beam as beam_module

QUERY = "violet otter observatory"
FACT = "The violet otter observatory opens on Thursday."


@pytest.fixture(params=["hermes_memory_provider", "mnemosyne_hermes"])
def provider_factory(request, tmp_path, monkeypatch):
    from mnemosyne.core.config import MnemosyneConfig

    home = tmp_path / "hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("MNEMOSYNE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("MNEMOSYNE_NO_EMBEDDINGS", "1")
    monkeypatch.setenv("MNEMOSYNE_HOST_LLM_ENABLED", "0")
    monkeypatch.setenv("MNEMOSYNE_LLM_ENABLED", "false")
    MnemosyneConfig.reset_instance()
    cls = importlib.import_module(request.param).MnemosyneMemoryProvider
    providers = []

    def make(**kwargs):
        provider = cls()
        providers.append(provider)
        provider.initialize(session_id="test-cron", hermes_home=str(home), **kwargs)
        return provider

    yield make
    for provider in reversed(providers):
        provider.shutdown()
    MnemosyneConfig.reset_instance()


def initialized_cron(make, read_only):
    seed = make(agent_context="primary")
    row_id = seed._beam.remember(FACT, importance=0.95, scope="global", source="decision")
    assert row_id
    before = records(seed._beam.conn)
    options = {"read_only_contexts": ["cron"]} if read_only else {"skip_contexts": []}
    cron = make(agent_context="cron", **options)
    assert cron._beam is not None
    assert Path(cron._beam.db_path) == Path(seed._beam.db_path)
    return cron, before


def records(connection):
    columns = "id, content, recall_count, last_recalled"
    return {
        tier: tuple(map(tuple, connection.execute(f"SELECT {columns} FROM {tier} ORDER BY id")))
        for tier in ("working_memory", "episodic_memory")
    }


def read(provider, path):
    if path == "recall":
        return provider.handle_tool_call("mnemosyne_recall", {"query": QUERY})
    return provider.prefetch(QUERY, session_id="test-cron")


def select_strategy(monkeypatch, provider, strategy):
    """Each recall strategy has its own guard for recall credit."""
    if strategy == "linear":
        monkeypatch.delenv("MNEMOSYNE_POLYPHONIC_RECALL", raising=False)
        return
    monkeypatch.setenv("MNEMOSYNE_POLYPHONIC_RECALL", "1")
    # The polyphonic voices need a vector to find the seeded fact.
    vector = np.zeros(beam_module.EMBEDDING_DIM, dtype=np.float32)
    vector[0] = 1.0
    conn = provider._beam.conn
    conn.execute(
        "INSERT OR REPLACE INTO memory_embeddings (memory_id, embedding_json, model) "
        "SELECT id, ?, 'test-model' FROM working_memory WHERE content = ?",
        (json.dumps(vector.tolist()), FACT),
    )
    conn.commit()
    monkeypatch.setattr(beam_module._embeddings, "available", lambda: True)
    monkeypatch.setattr(beam_module._embeddings, "embed_query", lambda query: vector)


def assert_read(monkeypatch, provider, path, strategy):
    real_recall = provider._beam.recall
    found = []

    def recall(*args, **kwargs):
        rows = real_recall(*args, **kwargs)
        found.extend(row.get("content") for row in rows)
        return rows

    monkeypatch.setattr(provider._beam, "recall", recall)
    answer = read(provider, path)
    # Recall must run and find the fact, or unchanged records prove nothing.
    assert FACT in found
    # The legacy provider's prefetch filters on linear-recall signals, which
    # polyphonic rows lack, so the fact does not reach the answer there.
    legacy = type(provider).__module__ == "hermes_memory_provider"
    if not (legacy and path == "prefetch" and strategy == "polyphonic"):
        assert FACT in answer


@pytest.mark.parametrize("strategy", ["linear", "polyphonic"])
@pytest.mark.parametrize("path", ["recall", "prefetch"])
def test_writable_cron_read_control(provider_factory, monkeypatch, strategy, path):
    provider, before = initialized_cron(provider_factory, read_only=False)
    select_strategy(monkeypatch, provider, strategy)
    assert_read(monkeypatch, provider, path, strategy)
    assert records(provider._beam.conn) != before


@pytest.mark.parametrize("strategy", ["linear", "polyphonic"])
@pytest.mark.parametrize("path", ["recall", "prefetch"])
def test_read_only_cron_reads_without_credit(provider_factory, monkeypatch, strategy, path):
    provider, before = initialized_cron(provider_factory, read_only=True)
    select_strategy(monkeypatch, provider, strategy)
    assert records(provider._beam.conn) == before
    assert_read(monkeypatch, provider, path, strategy)
    assert records(provider._beam.conn) == before


def test_read_only_cron_rejects_remember(provider_factory):
    provider, before = initialized_cron(provider_factory, read_only=True)
    answer = provider.handle_tool_call("mnemosyne_remember", {"content": "Synthetic tool write."})
    assert records(provider._beam.conn) == before
    assert "read-only" in answer.lower()
    names = {schema["name"] for schema in provider.get_tool_schemas()}
    assert "mnemosyne_recall" in names
    assert "mnemosyne_remember" not in names
    assert provider.has_tool("mnemosyne_recall")
    assert not provider.has_tool("mnemosyne_remember")


@pytest.mark.parametrize("hook", ["sync_turn", "on_memory_write"])
def test_read_only_cron_skips_write_hooks(provider_factory, hook):
    provider, before = initialized_cron(provider_factory, read_only=True)
    if hook == "sync_turn":
        provider.sync_turn("Synthetic scheduled turn.", "Synthetic response.", session_id="test-cron")
    else:
        provider.on_memory_write("add", "user", "Synthetic mirrored write.")
    assert records(provider._beam.conn) == before


def test_cron_is_skipped_by_default(provider_factory):
    assert provider_factory(agent_context="cron")._beam is None


def test_writable_cron_write_control(provider_factory):
    provider, before = initialized_cron(provider_factory, read_only=False)
    assert provider.has_tool("mnemosyne_remember")
    reply = json.loads(provider.handle_tool_call("mnemosyne_remember", {"content": "Synthetic tool write."}))
    assert not reply.get("error"), reply
    assert records(provider._beam.conn) != before


@pytest.mark.parametrize("source", ["env", "hermes-config"])
def test_cron_read_only_configuration(provider_factory, monkeypatch, tmp_path, source):
    if source == "env":
        monkeypatch.setenv("MNEMOSYNE_READ_ONLY_CONTEXTS", "cron")
    else:
        (tmp_path / "hermes" / "config.yaml").write_text(
            "memory:\n  mnemosyne:\n    read_only_contexts: [cron]\n", encoding="utf-8"
        )
    cron = provider_factory(agent_context="cron")
    assert cron._beam is not None
    assert "read-only" in cron.handle_tool_call("mnemosyne_forget", {}).lower()
    assert "read-only" in cron.handle_tool_call("mnemosyne_sleep", {}).lower()


@pytest.mark.parametrize("read_only", [True, False])
def test_cron_session_end_respects_read_only(provider_factory, monkeypatch, read_only):
    provider, before = initialized_cron(provider_factory, read_only)
    reserve_reflection = Mock(return_value={"status": "skipped"})
    hook = (
        "_reserve_reflection_budget_locked"
        if provider.__class__.__module__ == "mnemosyne_hermes"
        else "_reserve_reflection_budget"
    )
    monkeypatch.setattr(provider, "_reflect_disabled_for_cron", False)
    monkeypatch.setattr(provider, hook, reserve_reflection)
    provider.on_session_end([{"role": "user", "content": "Synthetic scheduled turn."}])
    if read_only:
        reserve_reflection.assert_not_called()
    else:
        reserve_reflection.assert_called_once_with("session_end")
    assert records(provider._beam.conn) == before


@pytest.mark.parametrize("provider_factory", ["mnemosyne_hermes"], indirect=True)
def test_packaged_prompt_uses_policy_from_retry(provider_factory, monkeypatch):
    provider, _ = initialized_cron(provider_factory, read_only=True)
    beam = provider._beam
    provider._beam = None

    def recover():
        provider._beam = beam

    monkeypatch.setattr(provider, "_maybe_retry_init", recover)
    prompt = provider.system_prompt_block()
    assert "Read-only" in prompt
    assert "mnemosyne_remember" not in prompt


def test_read_only_cron_prefetch_ignores_scheduler_envelope(provider_factory):
    provider, before = initialized_cron(provider_factory, read_only=True)
    envelope = (
        "[IMPORTANT: You are running as a scheduled cron job. "
        + "Dispatch instructions about a completely unrelated task, schedule and delivery. " * 3
        + "Use [SILENT] to suppress delivery.]\n\n"
        + "[CURRENT RUN TIME: Monday, 2026-12-21 07:47 UTC (UTC+00:00)]\n\n"
    )
    assert FACT in provider.prefetch(envelope + QUERY, session_id="test-cron")
    assert records(provider._beam.conn) == before


@pytest.mark.parametrize("hook", ["sync_turn", "on_session_end", "on_memory_write"])
def test_writable_hook_rechecks_policy_after_reinit(provider_factory, monkeypatch, tmp_path, hook):
    provider = provider_factory(agent_context="primary")
    # Simulate initialization winning the race immediately before the hook
    # acquires the lock. The new context has a real Beam in a different store.
    ensure_lock = provider._ensure_beam_access_lock
    successor = tmp_path / "successor"
    successor.mkdir()
    original_beam = provider._beam
    if hook == "on_session_end":
        reserve = Mock(return_value={"status": "skipped"})
        reserve_name = (
            "_reserve_reflection_budget_locked"
            if provider.__class__.__module__ == "mnemosyne_hermes"
            else "_reserve_reflection_budget"
        )
        monkeypatch.setattr(provider, reserve_name, reserve)

    def reinitialize_then_lock():
        monkeypatch.setattr(provider, "_ensure_beam_access_lock", ensure_lock)
        provider.initialize(
            "successor", agent_context="cron", hermes_home=str(successor),
            read_only_contexts=["cron"], reflect_disabled_for_cron=False,
        )
        monkeypatch.setattr(provider, "_reflect_disabled_for_cron", False)
        assert provider._beam is not None and provider._beam is not original_beam
        return ensure_lock()

    if hook == "sync_turn" and hasattr(provider, "_maybe_retry_init"):
        # The writable Beam is already initialized. Inject the switch at
        # capture, after the entry point’s separate initialization check.
        monkeypatch.setattr(provider, "_maybe_retry_init", lambda: None)
    monkeypatch.setattr(provider, "_ensure_beam_access_lock", reinitialize_then_lock)
    if hook == "sync_turn":
        provider.sync_turn("Synthetic old turn transcript.", "", session_id="old")
    elif hook == "on_memory_write":
        provider.on_memory_write("add", "user", "Synthetic old mirror.")
    else:
        provider.on_session_end([])
        reserve.assert_not_called()
    assert provider._beam is not original_beam
    assert records(provider._beam.conn) == {"working_memory": (), "episodic_memory": ()}


def test_read_only_cron_shared_bank_requires_opt_in(provider_factory, monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    legacy = importlib.import_module("hermes_memory_provider")
    monkeypatch.setattr(legacy, "_mnemosyne_root", tmp_path)
    old_path = tmp_path / "custom.db"
    provider = provider_factory(
        agent_context="primary", shared_surface_path=str(old_path), shared_surface_read=True
    )

    def call(tool, **args):
        return json.loads(provider.handle_tool_call(tool, args))

    def shared_records():
        with closing(sqlite3.connect(old_path)) as connection:
            return records(connection)

    assert call("mnemosyne_shared_remember", content=FACT)["status"] == "stored_shared"
    for tool in ("mnemosyne_shared_recall", "mnemosyne_recall"):
        before = shared_records()
        result = call(tool, query=QUERY)
        assert any(FACT in row["content"] for row in result["results"])
        assert shared_records() != before

    provider.initialize(
        "cron", hermes_home=str(tmp_path / "hermes"),
        agent_context="cron", read_only_contexts=["cron"],
    )
    for name in ("mnemosyne_shared_recall", "mnemosyne_shared_stats"):
        assert not provider.has_tool(name)
        assert "read-only" in call(name, query=QUERY)["error"]
    assert provider._surface_beam is None
    assert provider._shared_surface_path is None
    merged = call("mnemosyne_recall", query=QUERY)
    assert merged["shared_surface_read"] is False
    assert merged["results"] == []

    provider.initialize(
        "cron", hermes_home=str(tmp_path / "hermes"), agent_context="cron",
        read_only_contexts=["cron"], shared_surface_read=True,
        shared_surface_path=str(old_path),
    )
    before = shared_records()
    for name in ("mnemosyne_shared_recall", "mnemosyne_shared_stats"):
        assert provider.has_tool(name)
        result = call(name, query=QUERY)
        assert result["shared_db"] == str(old_path)
        if name == "mnemosyne_shared_recall":
            assert any(FACT in row["content"] for row in result["results"])
        assert shared_records() == before
    merged = call("mnemosyne_recall", query=QUERY)
    assert any(FACT in row["content"] for row in merged["results"])
    assert shared_records() == before



@pytest.mark.parametrize("trigger", ["auto_sleep", "session_end"])
@pytest.mark.parametrize("switch_to_read_only", [True, False])
def test_sleep_worker_rechecks_policy_after_snapshot(
    provider_factory, monkeypatch, tmp_path, switch_to_read_only, trigger
):
    provider = provider_factory(agent_context="primary")
    module = importlib.import_module(provider.__class__.__module__)
    ensure_lock = provider._ensure_beam_access_lock
    sleep_args = {"db_path": provider._beam.db_path, "session_id": provider._beam.session_id}
    snapshot = (2, 1, sleep_args)
    if module.__name__ == "mnemosyne_hermes":
        snapshot += ("default", "primary")

    sleep_beam = Mock()
    constructor = Mock(return_value=sleep_beam)

    def lock_for_worker():
        monkeypatch.setattr(provider, "_ensure_beam_access_lock", ensure_lock)
        if switch_to_read_only:
            provider.initialize(
                "cron", hermes_home=str(tmp_path / "hermes"),
                agent_context="cron", read_only_contexts=["cron"],
            )
            assert provider._beam is not None
            assert provider._is_read_only_context()
        monkeypatch.setattr(module, "_get_beam_class", lambda: constructor)
        return ensure_lock()

    def capture(*_args):
        # The next lock lookup is for the worker. Re-initialize before it runs.
        monkeypatch.setattr(provider, "_ensure_beam_access_lock", lock_for_worker)
        return snapshot

    if trigger == "auto_sleep":
        monkeypatch.setattr(provider, "_auto_sleep_snapshot_locked", capture)
        provider._maybe_auto_sleep()
    else:
        def reserve(*_args):
            monkeypatch.setattr(provider, "_ensure_beam_access_lock", lock_for_worker)
            return None

        reserve_name = (
            "_reserve_reflection_budget_locked"
            if module.__name__ == "mnemosyne_hermes" else "_reserve_reflection_budget"
        )
        monkeypatch.setattr(provider, reserve_name, reserve)
        provider.on_session_end([])
    if switch_to_read_only:
        assert provider._is_read_only_context()
    if trigger == "auto_sleep" and switch_to_read_only:
        constructor.assert_not_called()
        sleep_beam.sleep.assert_not_called()
    else:
        constructor.assert_called_once()
        assert {key: constructor.call_args.kwargs[key] for key in sleep_args} == sleep_args
        sleep_beam.sleep.assert_called_once_with()


@pytest.mark.parametrize("trigger", ["auto_sleep", "session_end"])
def test_packaged_consolidation_worker_ignores_other_home_read_only_binding(
    monkeypatch, tmp_path, trigger
):
    """A writable session's consolidation worker runs after another home binds read-only."""
    import sys
    import types
    import mnemosyne_hermes
    from mnemosyne.core.config import MnemosyneConfig

    home_a = tmp_path / "home-a"
    home_b = tmp_path / "home-b"
    home_a.mkdir()
    home_b.mkdir()
    monkeypatch.setenv("MNEMOSYNE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("MNEMOSYNE_NO_EMBEDDINGS", "1")
    monkeypatch.setenv("MNEMOSYNE_HOST_LLM_ENABLED", "0")
    monkeypatch.setenv("MNEMOSYNE_LLM_ENABLED", "false")
    MnemosyneConfig.reset_instance()

    turn = {"home": str(home_a), "profile": "profile_a"}
    consts = types.ModuleType("hermes_constants")
    consts.get_hermes_home = lambda: turn["home"]
    consts.hermes_home_key = lambda home=None: str(
        home if home is not None else turn["home"]
    )
    cli = types.ModuleType("hermes_cli")
    profiles = types.ModuleType("hermes_cli.profiles")
    profiles.get_active_profile_name = lambda: turn["profile"]
    cli.profiles = profiles
    monkeypatch.setitem(sys.modules, "hermes_constants", consts)
    monkeypatch.setitem(sys.modules, "hermes_cli", cli)
    monkeypatch.setitem(sys.modules, "hermes_cli.profiles", profiles)

    provider = mnemosyne_hermes.MnemosyneMemoryProvider()
    try:
        provider.initialize(
            "sess-a", hermes_home=str(home_a), agent_context="primary", auto_sleep=False
        )
        beam_a = provider._beam
        assert beam_a is not None
        sleep_args = {"db_path": beam_a.db_path, "session_id": beam_a.session_id}

        ensure_lock = provider._ensure_beam_access_lock
        sleep_beam = Mock()
        constructor = Mock(return_value=sleep_beam)

        def lock_for_worker():
            monkeypatch.setattr(provider, "_ensure_beam_access_lock", ensure_lock)
            # Another home initializes as read-only and becomes the active/ambient binding
            # before the consolidation worker acquires beam_lock.
            turn.update(home=str(home_b), profile="profile_b")
            provider.initialize(
                "sess-b",
                hermes_home=str(home_b),
                agent_context="cron",
                read_only_contexts=["cron"],
                auto_sleep=False,
            )
            assert provider._beam is not None
            assert provider._is_read_only_context()
            turn.update(home=None, profile=None)
            assert provider._is_read_only_context()
            monkeypatch.setattr(mnemosyne_hermes, "_get_beam_class", lambda: constructor)
            return ensure_lock()

        if trigger == "auto_sleep":
            snapshot = (2, 1, sleep_args, "default", "primary")

            def capture(*_args):
                monkeypatch.setattr(provider, "_ensure_beam_access_lock", lock_for_worker)
                return snapshot

            monkeypatch.setattr(provider, "_auto_sleep_snapshot_locked", capture)
            provider._maybe_auto_sleep()
        else:
            def reserve(*_args):
                monkeypatch.setattr(provider, "_ensure_beam_access_lock", lock_for_worker)
                return None

            monkeypatch.setattr(provider, "_reserve_reflection_budget_locked", reserve)
            provider.on_session_end([])

        constructor.assert_called_once()
        assert {key: constructor.call_args.kwargs[key] for key in sleep_args} == sleep_args
        sleep_beam.sleep.assert_called_once_with()
        home_b_db = provider._beam.db_path
        assert home_b_db != beam_a.db_path
        with closing(sqlite3.connect(home_b_db)) as conn:
            assert records(conn) == {"working_memory": (), "episodic_memory": ()}
    finally:
        provider.shutdown()
        MnemosyneConfig.reset_instance()


@pytest.mark.parametrize(
    ("init_profile", "schedule_profile"),
    [("default", "default"), ("default", None), (None, None)],
)
def test_packaged_auto_sleep_rechecks_origin_home_after_isolation_key_change(
    monkeypatch, tmp_path, init_profile, schedule_profile
):
    """Auto-sleep skips when the same home changes binding key to read-only before sleep."""
    import sys
    import types
    import mnemosyne_hermes
    from mnemosyne.core.config import MnemosyneConfig

    home = tmp_path / "hermes"
    home.mkdir()
    monkeypatch.setenv("MNEMOSYNE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("MNEMOSYNE_NO_EMBEDDINGS", "1")
    monkeypatch.setenv("MNEMOSYNE_HOST_LLM_ENABLED", "0")
    monkeypatch.setenv("MNEMOSYNE_LLM_ENABLED", "false")
    MnemosyneConfig.reset_instance()

    turn = {"home": str(home), "profile": init_profile}
    consts = types.ModuleType("hermes_constants")
    consts.get_hermes_home = lambda: turn["home"]
    consts.hermes_home_key = lambda value=None: str(
        value if value is not None else turn["home"]
    )
    cli = types.ModuleType("hermes_cli")
    profiles = types.ModuleType("hermes_cli.profiles")
    profiles.get_active_profile_name = lambda: turn["profile"]
    cli.profiles = profiles
    monkeypatch.setitem(sys.modules, "hermes_constants", consts)
    monkeypatch.setitem(sys.modules, "hermes_cli", cli)
    monkeypatch.setitem(sys.modules, "hermes_cli.profiles", profiles)

    provider = mnemosyne_hermes.MnemosyneMemoryProvider()
    try:
        provider.initialize(
            "sess-primary",
            hermes_home=str(home),
            agent_context="primary",
            profile_isolation=False,
            auto_sleep=False,
        )
        old_beam = provider._beam
        old_slot = provider._binding_slot()
        assert old_beam is not None
        assert not provider._is_read_only_context()
        sleep_args = {"db_path": old_beam.db_path, "session_id": old_beam.session_id}
        snapshot = (2, 1, sleep_args, "default", "primary")

        ensure_lock = provider._ensure_beam_access_lock
        sleep_beam = Mock()
        constructor = Mock(return_value=sleep_beam)

        def lock_for_worker():
            monkeypatch.setattr(provider, "_ensure_beam_access_lock", ensure_lock)
            turn["home"] = str(home)
            turn["profile"] = "default"
            provider.initialize(
                "sess-cron",
                hermes_home=str(home),
                agent_context="cron",
                profile_isolation=True,
                read_only_contexts=["cron"],
                auto_sleep=False,
            )
            assert provider._beam is not None
            assert provider._binding_slot() is not old_slot
            assert provider._beam.db_path == old_beam.db_path
            assert provider._is_read_only_context()
            monkeypatch.setattr(mnemosyne_hermes, "_get_beam_class", lambda: constructor)
            return ensure_lock()

        def capture(*_args):
            monkeypatch.setattr(provider, "_ensure_beam_access_lock", lock_for_worker)
            return snapshot

        monkeypatch.setattr(provider, "_auto_sleep_snapshot_locked", capture)
        if schedule_profile is None:
            turn["home"] = None
        turn["profile"] = schedule_profile
        provider._maybe_auto_sleep()

        constructor.assert_not_called()
        sleep_beam.sleep.assert_not_called()
    finally:
        provider.shutdown()
        MnemosyneConfig.reset_instance()


@pytest.mark.parametrize(
    ("before", "successor", "successor_fails", "consolidates"),
    [
        ((), "cron", False, False),
        ((), "primary", False, True),
        # The read-only successor's open fails; the worker could still open the file.
        ((), "cron", True, False),
        # An older read-only binding must not outlast a later writable init.
        (("cron",), None, False, True),
    ],
)
def test_packaged_auto_sleep_follows_latest_binding_of_unresolved_profile(
    monkeypatch, tmp_path, before, successor, successor_fails, consolidates
):
    """An isolated binding built without a profile name can be replaced under one.

    The newest initialization of the same home and database decides whether a
    pending auto-sleep may still run.
    """
    import sys
    import types
    import mnemosyne_hermes
    from mnemosyne.core.config import MnemosyneConfig
    from mnemosyne.core.memory import Mnemosyne

    home = tmp_path / "hermes"
    home.mkdir()
    monkeypatch.setenv("MNEMOSYNE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("MNEMOSYNE_NO_EMBEDDINGS", "1")
    monkeypatch.setenv("MNEMOSYNE_HOST_LLM_ENABLED", "0")
    monkeypatch.setenv("MNEMOSYNE_LLM_ENABLED", "false")
    MnemosyneConfig.reset_instance()

    turn = {"home": str(home), "profile": None}
    consts = types.ModuleType("hermes_constants")
    consts.get_hermes_home = lambda: turn["home"]
    consts.hermes_home_key = lambda value=None: str(
        value if value is not None else turn["home"]
    )
    cli = types.ModuleType("hermes_cli")
    profiles = types.ModuleType("hermes_cli.profiles")
    profiles.get_active_profile_name = lambda: turn["profile"]
    cli.profiles = profiles
    monkeypatch.setitem(sys.modules, "hermes_constants", consts)
    monkeypatch.setitem(sys.modules, "hermes_cli", cli)
    monkeypatch.setitem(sys.modules, "hermes_cli.profiles", profiles)

    provider = mnemosyne_hermes.MnemosyneMemoryProvider()

    def init(context, profile):
        turn["profile"] = profile
        provider.initialize(
            f"sess-{context}",
            hermes_home=str(home),
            agent_context=context,
            profile_isolation=True,
            read_only_contexts=["cron"],
            auto_sleep=False,
        )

    try:
        init("primary", None)
        for context in before:
            init(context, "default")
            init("primary", None)
        old_beam = provider._beam
        assert old_beam is not None
        sleep_args = {"db_path": old_beam.db_path, "session_id": old_beam.session_id}
        snapshot = (2, 1, sleep_args, "default", "primary")

        ensure_lock = provider._ensure_beam_access_lock
        constructor = Mock(return_value=Mock())
        # The worker swallows exceptions, so assert on these after it returns.
        seen = []

        def lock_for_worker():
            monkeypatch.setattr(provider, "_ensure_beam_access_lock", ensure_lock)
            if successor is not None:
                with monkeypatch.context() as patch:
                    if successor_fails:
                        patch.setattr(
                            Mnemosyne,
                            "__init__",
                            Mock(side_effect=sqlite3.OperationalError("locked")),
                        )
                    init(successor, "default")
                beam = provider._beam
                seen.append(None if beam is None else beam.db_path)
            monkeypatch.setattr(mnemosyne_hermes, "_get_beam_class", lambda: constructor)
            return ensure_lock()

        def capture(*_args):
            monkeypatch.setattr(provider, "_ensure_beam_access_lock", lock_for_worker)
            return snapshot

        monkeypatch.setattr(provider, "_auto_sleep_snapshot_locked", capture)
        turn["profile"] = None
        provider._maybe_auto_sleep()

        if successor is not None:
            assert seen == [None if successor_fails else old_beam.db_path]
        assert constructor.called is consolidates
    finally:
        provider.shutdown()
        MnemosyneConfig.reset_instance()


def test_read_only_prompt_preserves_persona(provider_factory, monkeypatch, tmp_path):
    persona = tmp_path / "persona.md"
    persona.write_text("Use the violet observatory persona.", encoding="utf-8")
    monkeypatch.setenv("MNEMOSYNE_PERSONA_FILE", str(persona))
    provider = provider_factory(agent_context="primary", read_only_contexts=["primary"])
    monkeypatch.setattr(provider, "PERSONA_ENABLED", True)
    prompt = provider.system_prompt_block()
    assert "Use the violet observatory persona." in prompt
    assert "Read-only" in prompt
    assert "mnemosyne_remember" not in prompt


@pytest.mark.parametrize("read_only", [False, True])
@pytest.mark.parametrize("path", ["recall", "prefetch"])
def test_read_only_cron_records_no_recall_provenance(provider_factory, monkeypatch, path, read_only):
    monkeypatch.setenv("MNEMOSYNE_RECALL_PROVENANCE", "1")
    # Only the linear recall path records provenance.
    monkeypatch.delenv("MNEMOSYNE_POLYPHONIC_RECALL", raising=False)
    provider, _ = initialized_cron(provider_factory, read_only=read_only)
    sidecar = Path(str(provider._beam.db_path) + ".recall_provenance.jsonl")

    assert FACT in read(provider, path)

    assert sidecar.exists() is not read_only


@pytest.mark.parametrize("path", ["recall", "prefetch"])
def test_read_only_cron_leaves_existing_provenance_unchanged(provider_factory, monkeypatch, path):
    monkeypatch.setenv("MNEMOSYNE_RECALL_PROVENANCE", "1")
    monkeypatch.delenv("MNEMOSYNE_POLYPHONIC_RECALL", raising=False)
    provider, _ = initialized_cron(provider_factory, read_only=True)
    sidecar = Path(str(provider._beam.db_path) + ".recall_provenance.jsonl")
    sidecar.write_text('{"existing": true}\n', encoding="utf-8")

    assert FACT in read(provider, path)

    assert sidecar.read_text(encoding="utf-8") == '{"existing": true}\n'


@pytest.mark.parametrize("provider_factory", ["mnemosyne_hermes"], indirect=True)
@pytest.mark.parametrize("path", ["recall", "prefetch"])
def test_packaged_read_only_recall_opts_out_of_provenance_itself(
    provider_factory, monkeypatch, path
):
    """Released Core 4.x logs untracked recalls unless the caller also opts out."""
    cron, _ = initialized_cron(provider_factory, read_only=True)
    real_recall = beam_module.BeamMemory.recall
    opted_out = []

    def spy(self, *args, **kwargs):
        opted_out.append(kwargs.get("_skip_provenance", False))
        return real_recall(self, *args, **kwargs)

    monkeypatch.setattr(beam_module.BeamMemory, "recall", spy)
    read(cron, path)
    assert opted_out and all(opted_out)


@pytest.mark.parametrize("context, configured", [("Cron", "cron"), ("cron", " CRON ")])
def test_read_only_context_match_ignores_case(provider_factory, context, configured):
    provider = provider_factory(agent_context=context, read_only_contexts=configured)
    result = json.loads(provider.handle_tool_call("mnemosyne_remember", {"content": FACT}))
    assert "read-only" in result["error"]
    assert provider._beam is not None


def test_core_registers_read_only_contexts_key(monkeypatch):
    from mnemosyne.core.config import ENV_VAR_MAP, get_config

    assert ENV_VAR_MAP["read_only_contexts"] == "MNEMOSYNE_READ_ONLY_CONTEXTS"
    monkeypatch.setenv("MNEMOSYNE_READ_ONLY_CONTEXTS", "cron")
    assert get_config().get("read_only_contexts") == "cron"


def _seed_label_filter_banks(provider_factory, monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    legacy = importlib.import_module("hermes_memory_provider")
    monkeypatch.setattr(legacy, "_mnemosyne_root", tmp_path)
    shared_path = tmp_path / "shared_labels.db"

    seed = provider_factory(
        agent_context="primary",
        shared_surface_path=str(shared_path),
        shared_surface_read=True,
    )
    seed._ensure_surface_beam()
    assert seed._surface_beam is not None

    cases = (
        ("match", "The orchid observatory schedule is pinned on the north board.", "stated", "instruction"),
        ("wrong_veracity", "An orchid observatory sketch was inferred from field notes.", "inferred", "instruction"),
        ("wrong_type", "The orchid observatory ledger artifact sits in cabinet three.", "stated", "artifact"),
    )
    private_ids = {}
    shared_ids = {}
    for label, content, veracity, memory_type in cases:
        pid = seed._beam.remember(
            f"Private: {content}",
            importance=0.95,
            scope="global",
            source="decision",
            veracity=veracity,
            memory_type=memory_type,
        )
        sid = seed._surface_beam.remember(
            f"Shared: {content}",
            importance=0.95,
            scope="global",
            source="decision",
            veracity=veracity,
            memory_type=memory_type,
        )
        assert pid and sid
        private_ids[label] = pid
        shared_ids[label] = sid

    private_path = Path(seed._beam.db_path)
    before_private = records(seed._beam.conn)
    before_shared = records(seed._surface_beam.conn)

    cron = provider_factory(
        agent_context="cron",
        read_only_contexts=["cron"],
        shared_surface_read=True,
        shared_surface_path=str(shared_path),
    )
    assert cron._beam is not None
    assert Path(cron._beam.db_path) == private_path
    return cron, private_path, shared_path, private_ids, shared_ids, before_private, before_shared


@pytest.mark.parametrize(
    ("label_filters", "expected_labels"),
    [
        pytest.param({"veracity": " stated "}, ("match", "wrong_type"), id="veracity-only"),
        pytest.param({"memory_type": " instruction "}, ("match", "wrong_veracity"), id="memory-type-only"),
        pytest.param(
            {"veracity": " stated ", "memory_type": " instruction "},
            ("match",),
            id="both-labels",
        ),
    ],
)
def test_read_only_cron_label_filters_preserve_tracking_and_provenance_suppression(
    provider_factory, monkeypatch, tmp_path, label_filters, expected_labels
):
    monkeypatch.setenv("MNEMOSYNE_RECALL_PROVENANCE", "1")
    monkeypatch.delenv("MNEMOSYNE_POLYPHONIC_RECALL", raising=False)
    (
        cron,
        private_path,
        shared_path,
        private_ids,
        shared_ids,
        before_private,
        before_shared,
    ) = _seed_label_filter_banks(provider_factory, monkeypatch, tmp_path)

    real_recall = beam_module.BeamMemory.recall
    seen_calls = []

    def spy_recall(self, *args, **kwargs):
        seen_calls.append((Path(self.db_path), dict(kwargs)))
        return real_recall(self, *args, **kwargs)

    monkeypatch.setattr(beam_module.BeamMemory, "recall", spy_recall)

    payload = json.loads(
        cron.handle_tool_call(
            "mnemosyne_recall",
            {"query": "orchid observatory", "limit": 10, **label_filters},
        )
    )
    assert "error" not in payload, payload
    expected_ids = {private_ids[k] for k in expected_labels} | {
        shared_ids[k] for k in expected_labels
    }
    assert {row["id"] for row in payload["results"]} == expected_ids

    assert {path for path, _ in seen_calls} == {private_path, shared_path}
    packaged = type(cron).__module__ == "mnemosyne_hermes"
    for _, kwargs in seen_calls:
        assert kwargs.get("_track_recall") is False
        if packaged:
            assert kwargs.get("_skip_provenance") is True
        for key, raw in label_filters.items():
            assert kwargs.get(key) == raw.strip()

    assert records(cron._beam.conn) == before_private
    with closing(sqlite3.connect(shared_path)) as conn:
        assert records(conn) == before_shared
    assert not Path(str(private_path) + ".recall_provenance.jsonl").exists()
    assert not Path(str(shared_path) + ".recall_provenance.jsonl").exists()


@pytest.mark.parametrize("target", ["private", "shared_eager", "shared_lazy"])
@pytest.mark.parametrize(
    "label_filters",
    [
        pytest.param({"veracity": "stated"}, id="veracity-only"),
        pytest.param({"memory_type": "instruction"}, id="memory-type-only"),
        pytest.param(
            {"veracity": "stated", "memory_type": "instruction"},
            id="both-labels",
        ),
    ],
)
def test_read_only_cron_label_filters_fail_closed_on_older_core_without_writes(
    provider_factory, monkeypatch, tmp_path, target, label_filters
):
    monkeypatch.setenv("MNEMOSYNE_RECALL_PROVENANCE", "1")
    monkeypatch.delenv("MNEMOSYNE_POLYPHONIC_RECALL", raising=False)
    (
        cron,
        private_path,
        shared_path,
        private_ids,
        shared_ids,
        before_private,
        before_shared,
    ) = _seed_label_filter_banks(provider_factory, monkeypatch, tmp_path)

    # Simulate Core 4.2.5 (has date/source on fact_recall, lacks veracity/memory_type).
    def legacy_425_fact_recall(
        query: str,
        top_k: int = 30,
        *,
        from_date=None,
        to_date=None,
        source=None,
        channel_id=None,
        author_id=None,
        author_type=None,
        _cross_session=None,
    ):
        return []

    older_recall_calls = []

    def wrap_older(beam):
        real_recall = beam.recall

        def spy_older(*args, **kwargs):
            older_recall_calls.append(dict(kwargs))
            return real_recall(*args, **kwargs)

        monkeypatch.setattr(beam, "fact_recall", legacy_425_fact_recall)
        monkeypatch.setattr(beam, "recall", spy_older)

    if target == "private":
        wrap_older(cron._beam)
    elif target == "shared_eager":
        cron._ensure_surface_beam()
        assert cron._surface_beam is not None
        wrap_older(cron._surface_beam)
    else:
        assert cron._surface_beam is None
        orig_ensure = cron._ensure_surface_beam

        def ensure_legacy_surface():
            orig_ensure()
            if cron._surface_beam is not None and not getattr(
                cron._surface_beam, "_legacy_wrapped", False
            ):
                wrap_older(cron._surface_beam)
                cron._surface_beam._legacy_wrapped = True

        monkeypatch.setattr(cron, "_ensure_surface_beam", ensure_legacy_surface)

    blocked = json.loads(
        cron.handle_tool_call(
            "mnemosyne_recall",
            {"query": "orchid observatory", "limit": 10, **label_filters},
        )
    )
    assert "error" in blocked
    assert "mnemosyne-memory" in blocked["error"]
    assert "results" not in blocked
    assert older_recall_calls == []
    assert records(cron._beam.conn) == before_private
    with closing(sqlite3.connect(shared_path)) as conn:
        assert records(conn) == before_shared
    assert not Path(str(private_path) + ".recall_provenance.jsonl").exists()
    assert not Path(str(shared_path) + ".recall_provenance.jsonl").exists()

    # Non-label filtered (source) and unfiltered read-only recalls remain supported
    # on Core 4.2.5 and still suppress recall credit and provenance.
    packaged = type(cron).__module__ == "mnemosyne_hermes"
    for allowed_args in (
        {"query": "orchid observatory", "limit": 10, "source": "decision"},
        {"query": "orchid observatory", "limit": 10},
    ):
        older_recall_calls.clear()
        ok = json.loads(cron.handle_tool_call("mnemosyne_recall", allowed_args))
        assert "error" not in ok, ok
        assert {row["id"] for row in ok["results"]} == (
            set(private_ids.values()) | set(shared_ids.values())
        )
        assert len(older_recall_calls) == 1
        assert older_recall_calls[0].get("_track_recall") is False
        if packaged:
            assert older_recall_calls[0].get("_skip_provenance") is True
    assert records(cron._beam.conn) == before_private
    with closing(sqlite3.connect(shared_path)) as conn:
        assert records(conn) == before_shared
    assert not Path(str(private_path) + ".recall_provenance.jsonl").exists()
    assert not Path(str(shared_path) + ".recall_provenance.jsonl").exists()

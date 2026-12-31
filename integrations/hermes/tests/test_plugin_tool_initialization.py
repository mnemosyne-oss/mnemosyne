"""Plugin-registered tools must use the initialized memory provider."""

from __future__ import annotations

import json
from unittest.mock import Mock
from concurrent.futures import ThreadPoolExecutor

import mnemosyne_hermes as plugin
from mnemosyne_hermes import MnemosyneMemoryProvider


class _Context:
    def __init__(self):
        self.tools = {}
        self.provider = None

    def register_memory_provider(self, provider):
        self.provider = provider

    def register_cli_command(self, **_kwargs):
        pass

    def register_tool(self, *, name, handler, **_kwargs):
        self.tools[name] = handler


class _BindingProvider:
    def __init__(self):
        self.identity = None
        self.beam = None

    def initialize(self, _session_id, *, agent_identity, **_kwargs):
        self.identity = agent_identity
        self.beam = object()

    def get_tool_schemas(self):
        return [
            {"name": "mnemosyne_remember"},
            {"name": "mnemosyne_sync_status"},
            {"name": "mnemosyne_persona_list"},
        ]

    def handle_tool_call(self, tool_name, arguments):
        return MnemosyneMemoryProvider._dispatch_tool_call_locked(self, tool_name, arguments)

    def _handle_remember(self, _arguments):
        return f"memory:{self.identity}:mnemosyne_remember"

    def _handle_sync_tool(self, tool_name, _arguments):
        return f"sync:{self.identity}:{tool_name}"

    def _handle_persona_tool(self, tool_name, _arguments):
        return f"persona:{self.identity}:{tool_name}"

    _handle_standalone_persona_tool = _handle_persona_tool


def test_register_uses_one_provider_per_call_for_manager_and_tools(monkeypatch):
    created = []

    class CountingProvider(MnemosyneMemoryProvider):
        def __init__(self):
            super().__init__()
            created.append(self)

    monkeypatch.setattr(plugin, "MnemosyneMemoryProvider", CountingProvider)
    monkeypatch.setattr(plugin, "_provider", None)

    context = _Context()
    plugin.register(context)

    assert len(created) == 1
    assert context.provider is created[0]
    assert plugin._provider is created[0]
    for tool_name in (
        "mnemosyne_remember",
        "mnemosyne_sync_status",
        "mnemosyne_persona_list",
    ):
        handler = context.tools[tool_name]
        bound = getattr(handler, "func", handler)
        assert getattr(bound, "__self__", None) is created[0]


def test_memory_provider_registration_returns_distinct_profile_instances(monkeypatch):
    monkeypatch.setattr(plugin, "MnemosyneMemoryProvider", _BindingProvider)
    monkeypatch.setattr(plugin, "_provider", None)

    profile_a = _Context()
    profile_b = _Context()
    plugin.register_memory_provider(profile_a)
    profile_a.provider.initialize("session-a", agent_identity="profile-a")
    beam_a = profile_a.provider.beam

    plugin.register_memory_provider(profile_b)
    profile_b.provider.initialize("session-b", agent_identity="profile-b")

    assert profile_a.provider is not profile_b.provider
    assert profile_a.provider.identity == "profile-a"
    assert profile_a.provider.beam is beam_a
    assert profile_b.provider.identity == "profile-b"
    assert plugin._provider is profile_a.provider


def test_repeated_and_concurrent_memory_provider_registrations_are_distinct(monkeypatch):
    monkeypatch.setattr(plugin, "MnemosyneMemoryProvider", _BindingProvider)
    monkeypatch.setattr(plugin, "_provider", None)

    contexts = [_Context() for _ in range(16)]
    with ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(plugin.register_memory_provider, contexts))

    providers = [context.provider for context in contexts]
    assert len({id(provider) for provider in providers}) == len(contexts)
    assert plugin._provider in providers


def test_register_handlers_stay_bound_after_later_profile_registration(monkeypatch):
    monkeypatch.setattr(plugin, "MnemosyneMemoryProvider", _BindingProvider)
    monkeypatch.setattr(plugin, "_provider", None)

    profile_a = _Context()
    plugin.register(profile_a)
    profile_a.provider.initialize("session-a", agent_identity="profile-a")

    profile_b = _Context()
    plugin.register(profile_b)
    profile_b.provider.initialize("session-b", agent_identity="profile-b")

    assert profile_a.provider is not profile_b.provider
    assert profile_a.tools["mnemosyne_remember"]({}) == (
        "memory:profile-a:mnemosyne_remember"
    )
    assert profile_a.tools["mnemosyne_sync_status"]({}) == (
        "sync:profile-a:mnemosyne_sync_status"
    )
    assert profile_a.tools["mnemosyne_persona_list"]({}) == (
        "persona:profile-a:mnemosyne_persona_list"
    )
    assert profile_b.tools["mnemosyne_remember"]({}) == (
        "memory:profile-b:mnemosyne_remember"
    )


def test_plugin_remember_without_prior_initialize_stores(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(plugin, "_provider", None)

    context = _Context()
    plugin.register(context)
    try:
        raw = context.tools["mnemosyne_remember"](
            {"content": "user prefers tea", "importance": 0.9, "scope": "global"}
        )
        data = json.loads(raw)

        assert data.get("status") != "memory_unavailable", data
        assert "not initialized" not in str(data).lower()
        assert data.get("status") == "stored"
        assert data.get("memory_id")
    finally:
        if context.provider is not None:
            context.provider.shutdown()


def test_plugin_first_write_respects_policy_loaded_by_lazy_initialization(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(plugin, "_provider", None)
    (tmp_path / "config.yaml").write_text(
        "memory:\n  mnemosyne:\n    read_only_contexts: primary\n", encoding="utf-8"
    )
    context = _Context()
    plugin.register(context)
    provider = context.provider
    try:
        assert provider._beam is None
        result = context.tools["mnemosyne_remember"]({"content": "Must not be stored."})
        assert "read-only" in json.loads(result)["error"]
        assert provider._beam is not None
        assert provider._beam.conn.execute("SELECT COUNT(*) FROM working_memory").fetchone()[0] == 0
    finally:
        provider.shutdown()


def test_registered_persona_callback_follows_resolved_policy(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(plugin, "_provider", None)
    context = _Context()
    plugin.register(context)
    provider = context.provider
    callback = context.tools["mnemosyne_persona_promote"]
    handler = Mock(return_value="called")
    monkeypatch.setattr(provider, "_handle_persona_tool", handler)
    try:
        provider.initialize("writable", hermes_home=str(tmp_path))
        assert callback({}) == "called"
        handler.assert_called_once_with("mnemosyne_persona_promote", {})
        handler.reset_mock()
        provider.initialize(
            "read-only", hermes_home=str(tmp_path), read_only_contexts=["primary"]
        )
        assert "read-only" in json.loads(callback({}))["error"]
        handler.assert_not_called()
    finally:
        provider.shutdown()


def test_standalone_sync_without_private_beam_respects_read_only(tmp_path, monkeypatch):
    from mnemosyne_hermes import sync_adapter

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(plugin, "_provider", None)
    adapter = Mock()
    adapter.handle_tool_call.return_value = '{"status": "ok"}'
    adapter_factory = Mock(return_value=adapter)
    monkeypatch.setattr(sync_adapter, "SyncAdapter", adapter_factory)
    context = _Context()
    plugin.register(context)
    provider = context.provider
    callback = context.tools["mnemosyne_sync_pull"]
    args = {"remote": "unused"}
    try:
        provider.initialize(
            "subagent", agent_context="subagent", hermes_home=str(tmp_path),
            shared_surface_path=str(tmp_path / "surface.db"),
        )
        assert provider._beam is None
        assert json.loads(callback(args))["status"] == "ok"
        adapter_factory.assert_called_once_with(provider._surface_beam, {})
        adapter.handle_tool_call.assert_called_once_with("mnemosyne_sync_pull", args)
        assert provider._beam is None

        provider.initialize(
            "read-only", hermes_home=str(tmp_path), read_only_contexts=["primary"]
        )
        assert "read-only" in json.loads(callback(args))["error"]
        adapter_factory.assert_called_once()
        adapter.handle_tool_call.assert_called_once()
    finally:
        provider.shutdown()


def test_standalone_sync_loads_read_only_config_without_initializing_private_beam(
    tmp_path, monkeypatch
):
    from mnemosyne_hermes import sync_adapter

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(plugin, "_provider", None)
    adapter_factory = Mock()
    monkeypatch.setattr(sync_adapter, "SyncAdapter", adapter_factory)
    (tmp_path / "config.yaml").write_text(
        "memory:\n  mnemosyne:\n    read_only_contexts: primary\n", encoding="utf-8"
    )
    context = _Context()
    plugin.register(context)
    provider = context.provider
    try:
        # A retained callback may have been registered before policy resolution.
        result = context.tools["mnemosyne_sync_pull"]({})
        assert "read-only" in json.loads(result)["error"]
        adapter_factory.assert_not_called()
        assert provider._beam is None
    finally:
        provider.shutdown()

"""Regression tests for standalone-plugin persona tool registration."""

import json

import mnemosyne_hermes as plugin
from mnemosyne_hermes import MnemosyneMemoryProvider, persona_adapter


class _Context:
    def __init__(self):
        self.tools = {}

    def register_memory_provider(self, provider):
        self.provider = provider

    def register_cli_command(self, **_kwargs):
        pass

    def register_tool(self, *, name, handler, **_kwargs):
        self.tools[name] = handler


class _Provider:
    def __init__(self):
        self._beam = object()

    def handle_tool_call(self, tool_name, arguments):
        return MnemosyneMemoryProvider._dispatch_tool_call_locked(self, tool_name, arguments)

    def _handle_persona_tool(self, tool_name, arguments):
        adapter = persona_adapter.PersonaAdapter(beam_instance=self._beam)
        return adapter.handle_tool_call(tool_name, arguments)

    _handle_standalone_persona_tool = _handle_persona_tool

    def get_tool_schemas(self):
        return [{"name": "mnemosyne_persona_promote", "description": ""}]


class _PersonaAdapter:
    received_beam = None

    def __init__(self, *, beam_instance):
        type(self).received_beam = beam_instance

    def handle_tool_call(self, _tool_name, _arguments):
        return '{"status": "ok"}'


def test_persona_tool_uses_plugin_registered_provider_beam(monkeypatch):
    """Persona tools share the standalone plugin provider's BeamMemory instance."""
    provider = _Provider()
    context = _Context()

    monkeypatch.setattr(plugin, "MnemosyneMemoryProvider", lambda: provider)
    monkeypatch.setattr(persona_adapter, "PersonaAdapter", _PersonaAdapter)
    monkeypatch.delattr(plugin, "_provider", raising=False)
    monkeypatch.setattr(plugin, "_persona_adapter", None)
    _PersonaAdapter.received_beam = None

    plugin.register(context)
    context.tools["mnemosyne_persona_promote"]({"memory_id": "memory-1"})

    assert _PersonaAdapter.received_beam is provider._beam


def test_plugin_registration_honors_tool_allowlist_before_initialize(tmp_path, monkeypatch):
    """Standalone PluginManager registration must not advertise excluded tools."""
    (tmp_path / "config.yaml").write_text(
        "memory:\n"
        "  mnemosyne:\n"
        "    tools:\n"
        "      - mnemosyne_remember\n"
        "      - mnemosyne_recall\n"
    )
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(plugin, "_provider", None)

    context = _Context()
    plugin.register(context)

    assert list(context.tools) == ["mnemosyne_remember", "mnemosyne_recall"]


def test_plugin_registration_without_allowlist_exposes_full_surface(monkeypatch):
    """Standalone PluginManager preserves the complete historical tool surface."""
    monkeypatch.delenv("HERMES_HOME", raising=False)
    monkeypatch.setattr(plugin, "_provider", None)

    context = _Context()
    plugin.register(context)

    assert list(context.tools) == [schema["name"] for schema in plugin.ALL_TOOL_SCHEMAS]


def test_standalone_persona_falls_back_when_private_beam_fails(tmp_path, monkeypatch):
    from mnemosyne.core.config import MnemosyneConfig

    def fail_private_beam():
        raise RuntimeError("Private store unavailable")

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("MNEMOSYNE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("MNEMOSYNE_NO_EMBEDDINGS", "1")
    monkeypatch.setattr(plugin, "_get_beam_class", fail_private_beam)
    monkeypatch.setattr(plugin, "_provider", None)
    MnemosyneConfig.reset_instance()
    context = _Context()
    plugin.register(context)
    provider = context.provider
    callback = context.tools["mnemosyne_persona_list"]
    try:
        provider.initialize("writable", hermes_home=str(tmp_path))
        assert provider._beam is None
        assert json.loads(callback({}))["status"] == "ok"

        provider.initialize(
            "read-only", hermes_home=str(tmp_path), read_only_contexts=["primary"]
        )
        assert provider._beam is None
        assert "read-only" in json.loads(callback({}))["error"]
    finally:
        provider.shutdown()
        MnemosyneConfig.reset_instance()

from __future__ import annotations

import importlib
import json
import logging

import pytest


SKIP_CONTEXTS = ("cron", "flush", "subagent", "background", "skill_loop")
REMEMBER_ARGS = {
    "content": "The observatory uses a copper telescope.",
    "extract": False,
    "extract_entities": False,
}


@pytest.fixture(params=["mnemosyne_hermes", "hermes_memory_provider"])
def provider_module(request):
    return importlib.import_module(request.param)


@pytest.fixture
def hermes_home(tmp_path, monkeypatch):
    home = tmp_path / "hermes"
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("MNEMOSYNE_DATA_DIR", str(home / "mnemosyne" / "data"))
    monkeypatch.delenv("MNEMOSYNE_SKIP_CONTEXTS", raising=False)
    monkeypatch.setenv("MNEMOSYNE_HOST_LLM_ENABLED", "0")
    return home


@pytest.fixture
def provider(provider_module, hermes_home):
    instance = provider_module.MnemosyneMemoryProvider()
    yield instance
    instance.shutdown()


def _initialize(provider, home, context, **kwargs):
    provider.initialize(
        context,
        hermes_home=str(home),
        profile_isolation=False,
        agent_identity="observatory",
        agent_context=context,
        auto_sleep=False,
        **kwargs,
    )


def _assert_unavailable(payload, reason_code, context=None):
    assert payload["status"] == "memory_unavailable"
    assert payload["reason_code"] == reason_code
    assert payload["error"] == f"Mnemosyne unavailable: {payload['reason']}"
    if context is not None:
        assert f"context={context}" in payload["reason"]
    if reason_code == "skipped_context":
        assert payload["reason"].endswith(
            "; set memory.mnemosyne.skip_contexts: [] "
            "(or a list without this context) to enable it for new sessions"
        )


@pytest.mark.parametrize("context", SKIP_CONTEXTS)
def test_normal_skipped_init(provider, hermes_home, context, caplog):
    with caplog.at_level(logging.DEBUG, logger=type(provider).__module__):
        _initialize(provider, hermes_home, context)
        assert provider.system_prompt_block() == ""
        decision_records = list(caplog.records)
        for tool in ("mnemosyne_remember", "mnemosyne_stats", "mnemosyne_diagnose"):
            payload = json.loads(provider.handle_tool_call(tool, REMEMBER_ARGS))
            _assert_unavailable(payload, "skipped_context", context)
            assert payload["tool"] == tool
        assert caplog.records == decision_records
    assert provider.system_prompt_block() == ""
    assert provider._beam is None
    assert not list(hermes_home.rglob("*.db"))


@pytest.mark.parametrize("context", SKIP_CONTEXTS)
def test_tool_without_initialize(
    provider, provider_module, hermes_home, context, caplog
):
    provider._agent_context = context
    provider._hermes_home = str(hermes_home)
    expected = (
        "skipped_context"
        if provider_module.__name__ == "mnemosyne_hermes"
        else "never_initialized"
    )
    with caplog.at_level(logging.DEBUG, logger=provider_module.__name__):
        first = json.loads(
            provider.handle_tool_call("mnemosyne_remember", REMEMBER_ARGS)
        )
        decision_records = list(caplog.records)
        second = json.loads(
            provider.handle_tool_call("mnemosyne_remember", REMEMBER_ARGS)
        )
        assert caplog.records == decision_records
    _assert_unavailable(
        first, expected, context if expected == "skipped_context" else None
    )
    assert second == first
    if expected == "never_initialized":
        assert first["reason"] == "Mnemosyne not initialized"
    assert provider.system_prompt_block() == ""
    assert provider._beam is None
    assert not list(hermes_home.rglob("*.db"))


@pytest.mark.parametrize("context", ("primary", "cron"))
def test_no_skip_decision_stays_never_initialized(
    provider, provider_module, hermes_home, context
):
    provider._agent_context = context
    provider._skip_contexts = set()
    if provider_module.__name__ == "mnemosyne_hermes":
        # Batch previews never run the lazy-init guard, even with a known context.
        payload = json.loads(
            provider.handle_tool_call(
                "mnemosyne_batch",
                {
                    "dry_run": True,
                    "operations": [{"action": "remember", "content": "x"}],
                },
            )
        )
        assert payload["error"] == "preview_unavailable"
        assert payload["reason_code"] == "never_initialized"
    else:
        payload = json.loads(
            provider.handle_tool_call("mnemosyne_remember", REMEMBER_ARGS)
        )
        _assert_unavailable(payload, "never_initialized")
        assert payload["reason"] == "Mnemosyne not initialized"
    assert provider.system_prompt_block() == ""
    assert provider._beam is None
    assert not list(hermes_home.rglob("*.db"))


@pytest.mark.parametrize("context", ("primary", "cron"))
def test_standalone_lazy_enabled_context(hermes_home, context):
    from mnemosyne_hermes import MnemosyneMemoryProvider

    provider = MnemosyneMemoryProvider()
    try:
        provider._agent_context = context
        provider._hermes_home = str(hermes_home)
        provider._skip_contexts = set()
        payload = json.loads(
            provider.handle_tool_call("mnemosyne_remember", REMEMBER_ARGS)
        )
        assert payload["status"] == "stored"
        assert "reason_code" not in payload
        assert "reason" not in payload
        assert provider._beam is not None
        assert "UNAVAILABLE" not in provider.system_prompt_block()
    finally:
        provider.shutdown()


def test_actual_init_failure(provider, hermes_home):
    db_path = hermes_home / "mnemosyne" / "data" / "mnemosyne.db"
    db_path.mkdir(parents=True)
    _initialize(provider, hermes_home, "primary")
    assert provider._init_error is not None
    payload = json.loads(provider.handle_tool_call("mnemosyne_remember", REMEMBER_ARGS))
    _assert_unavailable(payload, "init_failed")
    assert payload["reason"].startswith("OperationalError:")
    assert "UNAVAILABLE" in provider.system_prompt_block()
    provider._agent_context = "cron"
    assert (
        json.loads(provider.handle_tool_call("mnemosyne_remember", REMEMBER_ARGS))
        == payload
    )
    assert provider._beam is None
    assert db_path.is_dir()


@pytest.mark.parametrize("context", ("cron", "subagent"))
def test_primary_to_skip_reinit(provider, hermes_home, context, caplog):
    _initialize(provider, hermes_home, "primary")
    assert provider._beam is not None
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=type(provider).__module__):
        _initialize(provider, hermes_home, context)
        for _ in range(2):
            payload = json.loads(
                provider.handle_tool_call("mnemosyne_remember", REMEMBER_ARGS)
            )
            _assert_unavailable(payload, "reset_by_reinit", context)
    assert provider._beam is None
    prompt = provider.system_prompt_block()
    assert "UNAVAILABLE" in prompt
    assert f"context={context}" in prompt
    assert caplog.text.count("dropped a live beam") == 1
    assert "previous session=primary" in caplog.text

    _initialize(provider, hermes_home, "primary")
    recovered = json.loads(
        provider.handle_tool_call("mnemosyne_remember", REMEMBER_ARGS)
    )
    assert recovered["status"] == "stored"
    assert "reason_code" not in recovered
    assert "reason" not in recovered
    assert "UNAVAILABLE" not in provider.system_prompt_block()


@pytest.mark.parametrize("context", ("primary", "cron"))
def test_enabled_context(provider, hermes_home, context):
    kwargs = {"skip_contexts": []} if context == "cron" else {}
    _initialize(provider, hermes_home, context, **kwargs)
    payload = json.loads(provider.handle_tool_call("mnemosyne_remember", REMEMBER_ARGS))
    assert payload["status"] == "stored"
    assert "reason_code" not in payload
    assert "reason" not in payload
    assert "error" not in payload
    assert provider._beam is not None
    assert provider._beam.db_path == hermes_home / "mnemosyne" / "data" / "mnemosyne.db"
    assert "Active" in provider.system_prompt_block()
    assert "UNAVAILABLE" not in provider.system_prompt_block()


@pytest.mark.parametrize("initialize_skipped", (True, False), ids=("normal", "no-init"))
def test_refused_call_preserves_other_home(
    provider, provider_module, hermes_home, tmp_path, monkeypatch, initialize_skipped
):
    other_home = tmp_path / "other-home"
    other = provider_module.MnemosyneMemoryProvider()
    try:
        monkeypatch.setenv("MNEMOSYNE_DATA_DIR", str(other_home / "mnemosyne" / "data"))
        _initialize(other, other_home, "primary")
        stored = json.loads(other.handle_tool_call("mnemosyne_remember", REMEMBER_ARGS))
        assert stored["status"] == "stored"
        beam = other._beam
        binding = (other._hermes_home, other._session_id, other._agent_identity)
        slots = {
            key: dict(value) for key, value in getattr(other, "_bindings", {}).items()
        }
        count = beam.conn.execute("SELECT COUNT(*) FROM working_memory").fetchone()[0]
        monkeypatch.setenv(
            "MNEMOSYNE_DATA_DIR", str(hermes_home / "mnemosyne" / "data")
        )
        if initialize_skipped:
            _initialize(provider, hermes_home, "cron")
        else:
            provider._agent_context = "cron"
            provider._hermes_home = str(hermes_home)
        payload = json.loads(
            provider.handle_tool_call("mnemosyne_remember", REMEMBER_ARGS)
        )
        assert payload["status"] == "memory_unavailable"
        assert provider._beam is None
        assert not list(hermes_home.rglob("*.db"))
        assert other._beam is beam
        assert (other._hermes_home, other._session_id, other._agent_identity) == binding
        assert getattr(other, "_bindings", {}) == slots
        assert beam.db_path == other_home / "mnemosyne" / "data" / "mnemosyne.db"
        assert (
            beam.conn.execute("SELECT COUNT(*) FROM working_memory").fetchone()[0]
            == count
        )
        fetched = json.loads(
            other.handle_tool_call("mnemosyne_get", {"memory_id": stored["memory_id"]})
        )
        assert "error" not in fetched
        assert REMEMBER_ARGS["content"] in json.dumps(fetched)
    finally:
        other.shutdown()

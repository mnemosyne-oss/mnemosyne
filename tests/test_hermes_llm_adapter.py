"""Tests for the Hermes auxiliary LLM adapter."""

from __future__ import annotations

import sys
import types
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pytest

from mnemosyne.core.llm_backends import get_host_llm_backend


# ---------------------------------------------------------------------------
# Fake `agent` package — Hermes is not a test-time dependency.
# Patching `agent.auxiliary_client.call_llm` requires the dotted path to exist
# in sys.modules before unittest.mock can resolve it.
# ---------------------------------------------------------------------------

@pytest.fixture
def fake_agent_module(monkeypatch):
    """Inject a fake ``agent.auxiliary_client`` into sys.modules.

    Yields the auxiliary_client submodule so tests can attach call_llm /
    extract_content_or_reasoning mocks. Module is scrubbed on teardown so
    later tests see a clean slate.
    """
    agent_pkg = types.ModuleType("agent")
    aux_client = types.ModuleType("agent.auxiliary_client")
    agent_pkg.auxiliary_client = aux_client  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "agent", agent_pkg)
    monkeypatch.setitem(sys.modules, "agent.auxiliary_client", aux_client)
    yield aux_client


def _import_adapter():
    # Lazy import so the module-level adapter never references a missing
    # ``agent.*`` at collection time.
    from hermes_memory_provider import hermes_llm_adapter
    return hermes_llm_adapter


# ---------------------------------------------------------------------------
# HermesAuxLLMBackend.complete()
# ---------------------------------------------------------------------------

def test_complete_calls_call_llm_with_compression_task(fake_agent_module):
    """Adapter must invoke call_llm(task='compression', ...) with passed args."""
    captured = {}

    def fake_call_llm(**kwargs):
        captured.update(kwargs)
        return {"choices": [{"message": {"content": "Summary."}}]}

    fake_agent_module.call_llm = fake_call_llm

    adapter = _import_adapter()
    backend = adapter.HermesAuxLLMBackend()
    out = backend.complete(
        "the prompt",
        max_tokens=128,
        temperature=0.2,
        timeout=12.0,
    )
    assert out == "Summary."
    assert captured["task"] == "compression"
    assert captured["temperature"] == 0.2
    assert captured["max_tokens"] == 128
    assert captured["timeout"] == 12.0
    # System prompt + user prompt structure.
    msgs = captured["messages"]
    assert msgs[0]["role"] == "system"
    assert "memory consolidation engine" in msgs[0]["content"].lower()
    assert msgs[1] == {"role": "user", "content": "the prompt"}
    # Optional overrides not passed when None.
    assert "provider" not in captured
    assert "model" not in captured


def test_complete_passes_provider_and_model_overrides(fake_agent_module):
    captured = {}
    fake_agent_module.call_llm = lambda **kw: (captured.update(kw) or {"choices": [{"message": {"content": "ok"}}]})

    adapter = _import_adapter()
    backend = adapter.HermesAuxLLMBackend()
    backend.complete(
        "x",
        max_tokens=64,
        temperature=0.0,
        timeout=10.0,
        provider="openai-codex",
        model="gpt-5.1-mini",
    )
    assert captured["provider"] == "openai-codex"
    assert captured["model"] == "gpt-5.1-mini"


def test_complete_returns_none_when_agent_import_unavailable(monkeypatch):
    """No fake agent in sys.modules → adapter returns None, never raises."""
    monkeypatch.delitem(sys.modules, "agent", raising=False)
    monkeypatch.delitem(sys.modules, "agent.auxiliary_client", raising=False)

    adapter = _import_adapter()
    backend = adapter.HermesAuxLLMBackend()
    assert backend.complete("x", max_tokens=64, temperature=0.0, timeout=5.0) is None


def test_complete_returns_none_when_call_llm_raises(fake_agent_module):
    def boom(**kwargs):
        raise RuntimeError("hermes is angry")

    fake_agent_module.call_llm = boom

    adapter = _import_adapter()
    backend = adapter.HermesAuxLLMBackend()
    assert backend.complete("x", max_tokens=64, temperature=0.0, timeout=5.0) is None


def test_complete_returns_none_when_response_has_no_content(fake_agent_module):
    fake_agent_module.call_llm = lambda **kw: {"choices": [{"message": {"content": ""}}]}
    adapter = _import_adapter()
    backend = adapter.HermesAuxLLMBackend()
    assert backend.complete("x", max_tokens=64, temperature=0.0, timeout=5.0) is None


# ---------------------------------------------------------------------------
# _extract_content() shape parsing
# ---------------------------------------------------------------------------

def test_extract_content_prefers_hermes_canonical_helper(fake_agent_module):
    """When Hermes' helper exists, use it (handles reasoning models)."""
    fake_agent_module.extract_content_or_reasoning = lambda resp: "from-helper"
    adapter = _import_adapter()
    out = adapter._extract_content({"choices": [{"message": {"content": "from-shape"}}]})
    assert out == "from-helper"


def test_extract_content_falls_back_when_helper_returns_empty(fake_agent_module):
    fake_agent_module.extract_content_or_reasoning = lambda resp: ""
    adapter = _import_adapter()
    out = adapter._extract_content({"choices": [{"message": {"content": "from-shape"}}]})
    assert out == "from-shape"


def test_extract_content_handles_object_response(fake_agent_module):
    fake_agent_module.extract_content_or_reasoning = lambda resp: ""

    class Msg:
        content = "object-content"

    class Choice:
        message = Msg()

    class Resp:
        choices = [Choice()]

    adapter = _import_adapter()
    assert adapter._extract_content(Resp()) == "object-content"


def test_extract_content_handles_dict_response(fake_agent_module):
    fake_agent_module.extract_content_or_reasoning = lambda resp: ""
    adapter = _import_adapter()
    out = adapter._extract_content({"choices": [{"message": {"content": "dict-content"}}]})
    assert out == "dict-content"


def test_extract_content_handles_object_with_content_attr(fake_agent_module):
    fake_agent_module.extract_content_or_reasoning = lambda resp: ""

    class Resp:
        content = "wrapped-content"

    adapter = _import_adapter()
    assert adapter._extract_content(Resp()) == "wrapped-content"


def test_extract_content_returns_none_for_unrecognized_shape(fake_agent_module):
    fake_agent_module.extract_content_or_reasoning = lambda resp: ""
    adapter = _import_adapter()
    assert adapter._extract_content(object()) is None
    assert adapter._extract_content(None) is None
    assert adapter._extract_content({"unrelated": "shape"}) is None


@pytest.mark.parametrize("backend", ["bundled", "standalone", "llamacpp", "hermes-to-llamacpp"])
@pytest.mark.parametrize("finish_reason", ["length", "stop"])
def test_sleep_does_not_store_truncated_host_or_local_summary(
    tmp_path, monkeypatch, fake_agent_module, backend, finish_reason,
):
    from mnemosyne.core import local_llm
    from mnemosyne.core.beam import BeamMemory

    original = "The Atlas review is on May 21. Mira owns the checklist."
    partial = "The Atlas review is on"
    uses_fallback = backend == "hermes-to-llamacpp"
    local_summary = "Mira owns the checklist for the May 21 Atlas review."
    expected_summary = local_summary if uses_fallback else original
    content = partial if finish_reason == "length" else expected_summary
    response = {"choices": [{"finish_reason": finish_reason, "message": {"content": content}}]}
    calls = []

    def complete(**kwargs):
        calls.append("local" if backend == "llamacpp" or uses_fallback else "host")
        return response

    def truncated_host(**kwargs):
        calls.append("host")
        return {"choices": [{"finish_reason": "length", "message": {"content": partial}}]}

    def no_cloud(*args, **kwargs):
        pytest.fail("Consolidation must skip the remote tier after trying Hermes")

    monkeypatch.setattr(local_llm, "LLM_ENABLED", True)
    monkeypatch.setattr(local_llm, "host_llm_enabled", lambda *_: backend != "llamacpp")
    monkeypatch.setattr(local_llm, "LLM_BASE_URL", "")
    if backend == "llamacpp" or uses_fallback:
        monkeypatch.setattr(local_llm, "_llm_backend", "llamacpp")
        monkeypatch.setattr(local_llm, "_llm_available", True)
        model = types.SimpleNamespace(create_chat_completion=complete)
        monkeypatch.setattr(local_llm, "_load_llm", lambda: model)
    if backend != "llamacpp":
        if backend == "bundled" or uses_fallback:
            adapter = _import_adapter()
        else:
            checkout = Path(__file__).resolve().parents[1]
            source = checkout / "integrations/hermes/src/mnemosyne_hermes/hermes_llm_adapter.py"
            spec = spec_from_file_location("standalone_hermes_llm_adapter", source)
            adapter = module_from_spec(spec)
            spec.loader.exec_module(adapter)
        fake_agent_module.call_llm = truncated_host if uses_fallback else complete
        # The canonical helper must not salvage explicitly partial content.
        fake_agent_module.extract_content_or_reasoning = lambda reply: reply["choices"][0]["message"]["content"]
        if uses_fallback:
            monkeypatch.setattr(local_llm, "LLM_BASE_URL", "https://remote.invalid/v1")
            monkeypatch.delenv("MNEMOSYNE_FORCE_LOCAL", raising=False)
            monkeypatch.setattr(local_llm, "_call_remote_llm", no_cloud)
        else:
            monkeypatch.setattr(local_llm, "_call_local_llm", lambda prompt, **kwargs: None)
        assert adapter.register_hermes_host_llm()

    memory = BeamMemory(session_id="test", db_path=tmp_path / "memory.db")
    memory.agent_context = "cron"
    try:
        assert memory.remember(original, source="fixture", importance=0.9)
        result = memory.sleep(force=True)
        episodes = memory.conn.execute("SELECT content FROM episodic_memory").fetchall()
        expected_calls = ["host", "local"] if uses_fallback else ["local" if backend == "llamacpp" else "host"]
        assert calls == expected_calls
        assert len(episodes) == 1
        if finish_reason == "length":
            assert result["method"] == "aaak"
            assert episodes[0][0] != partial
            assert "May 21" in episodes[0][0] and "Mira" in episodes[0][0]
        else:
            assert result["method"] == "llm"
            assert episodes[0][0] == expected_summary
    finally:
        memory.conn.close()


def test_shmr_keeps_local_response_on_explicit_token_limit(monkeypatch):
    from mnemosyne import extraction
    from mnemosyne.core import local_llm, shmr

    content = "A local answer longer than ten characters."

    def no_cloud(*args, **kwargs):
        pytest.fail("SHMR must keep the existing local response")

    model = types.SimpleNamespace(create_chat_completion=lambda **kwargs: {
        "choices": [{"finish_reason": "length", "message": {"content": content}}],
    })
    monkeypatch.setattr(local_llm, "LLM_ENABLED", True)
    monkeypatch.setattr(local_llm, "_llm_backend", "llamacpp")
    monkeypatch.setattr(local_llm, "_load_llm", lambda: model)
    monkeypatch.setattr(extraction, "ExtractionClient", no_cloud)

    assert shmr._call_llm("Synthetic question.") == content


@pytest.mark.parametrize("finish_reason, expected", [("length", None), ("stop", "response")])
def test_extract_content_respects_finish_reason_on_objects(fake_agent_module, finish_reason, expected):
    fake_agent_module.extract_content_or_reasoning = lambda reply: "response"
    choice = types.SimpleNamespace(finish_reason=finish_reason)
    response = types.SimpleNamespace(choices=[choice])
    assert _import_adapter()._extract_content(response) == expected


# ---------------------------------------------------------------------------
# register/unregister
# ---------------------------------------------------------------------------

def test_register_hermes_host_llm_installs_backend(monkeypatch):
    adapter = _import_adapter()
    assert get_host_llm_backend() is None
    assert adapter.register_hermes_host_llm() is True
    backend = get_host_llm_backend()
    assert backend is not None
    assert backend.name == "hermes"
    # Cleanup happens via autouse fixture, but be explicit.
    adapter.unregister_hermes_host_llm()


def test_unregister_clears_backend():
    adapter = _import_adapter()
    adapter.register_hermes_host_llm()
    assert get_host_llm_backend() is not None
    adapter.unregister_hermes_host_llm()
    assert get_host_llm_backend() is None


def test_register_returns_false_when_mnemosyne_registry_missing(monkeypatch):
    """If the registry import fails, register returns False instead of raising."""
    adapter = _import_adapter()
    # Sabotage the import path used inside register_hermes_host_llm.
    monkeypatch.setitem(sys.modules, "mnemosyne.core.llm_backends", None)
    try:
        assert adapter.register_hermes_host_llm() is False
    finally:
        # Restore the real module so later tests see a working registry.
        monkeypatch.undo()

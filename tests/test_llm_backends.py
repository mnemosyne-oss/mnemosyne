"""Unit tests for the host LLM backend registry."""

from __future__ import annotations


import pytest

from mnemosyne.core import llm_backends
from mnemosyne.core.llm_backends import (
    CallableLLMBackend,
    call_host_llm,
    get_host_llm_backend,
    set_host_llm_backend,
)


def test_set_get_backend_round_trip():
    assert get_host_llm_backend() is None

    backend = CallableLLMBackend("test", lambda *a, **k: "ok")
    set_host_llm_backend(backend)
    try:
        assert get_host_llm_backend() is backend
    finally:
        set_host_llm_backend(None)

    assert get_host_llm_backend() is None


def test_call_host_llm_returns_none_without_backend():
    assert get_host_llm_backend() is None
    assert call_host_llm("anything", max_tokens=64) is None


def test_call_host_llm_passes_args_through():
    captured = {}

    def fake(prompt, *, max_tokens, temperature, timeout, provider=None, model=None):
        captured["prompt"] = prompt
        captured["max_tokens"] = max_tokens
        captured["temperature"] = temperature
        captured["timeout"] = timeout
        captured["provider"] = provider
        captured["model"] = model
        return "out"

    set_host_llm_backend(CallableLLMBackend("test", fake))
    try:
        result = call_host_llm(
            "hello",
            max_tokens=128,
            temperature=0.1,
            timeout=7.5,
            provider="openai-codex",
            model="gpt-5.1-mini",
        )
    finally:
        set_host_llm_backend(None)

    assert result == "out"
    assert captured == {
        "prompt": "hello",
        "max_tokens": 128,
        "temperature": 0.1,
        "timeout": 7.5,
        "provider": "openai-codex",
        "model": "gpt-5.1-mini",
    }


def test_call_host_llm_swallows_exception_returns_none():
    def boom(*a, **k):
        raise RuntimeError("provider exploded")

    set_host_llm_backend(CallableLLMBackend("test", boom))
    try:
        assert call_host_llm("anything", max_tokens=64) is None
    finally:
        set_host_llm_backend(None)


def test_callable_llm_backend_dispatches_to_func():
    seen = []

    def fake(prompt, *, max_tokens, temperature, timeout, provider=None, model=None):
        seen.append(prompt)
        return prompt.upper()

    backend = CallableLLMBackend("upper", fake)
    out = backend.complete(
        "hi",
        max_tokens=32,
        temperature=0.0,
        timeout=5.0,
    )
    assert out == "HI"
    assert seen == ["hi"]


def test_set_none_unregisters_backend():
    set_host_llm_backend(CallableLLMBackend("test", lambda *a, **k: "x"))
    assert get_host_llm_backend() is not None
    set_host_llm_backend(None)
    assert get_host_llm_backend() is None


def test_backend_registered_during_a_run_is_used_by_later_calls(tmp_path, monkeypatch):
    """The run snapshots the opt-in, not whether a backend already exists."""
    monkeypatch.setenv("MNEMOSYNE_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    monkeypatch.setenv("MNEMOSYNE_HOST_LLM_ENABLED", "true")
    previous = llm_backends.get_host_llm_backend()
    llm_backends.set_host_llm_backend(None)
    try:
        with llm_backends.beam_host_llm_config():
            llm_backends.set_host_llm_backend(
                llm_backends.CallableLLMBackend("late", lambda *a, **k: "x")
            )
            assert llm_backends.host_llm_enabled() is True
    finally:
        llm_backends.set_host_llm_backend(previous)


@pytest.mark.parametrize(
    "backend_name, profile, core, expected",
    [
        ("hermes", "true", "false", True),
        ("hermes", "false", "true", False),
        # The Hermes profile cannot grant delivery to another host's adapter.
        ("other-host", "true", "false", False),
        # An opt-out is honoured whichever adapter is registered.
        ("other-host", "false", "true", False),
        ("other-host", "true", "true", True),
    ],
)
def test_profile_opt_in_is_limited_to_the_hermes_adapter(
    tmp_path, monkeypatch, backend_name, profile, core, expected
):
    from mnemosyne.core import llm_backends

    home = tmp_path / "hermes"
    home.mkdir()
    (home / "config.yaml").write_text(
        f"memory:\n  mnemosyne:\n    host_llm_enabled: {profile}\n", encoding="utf-8"
    )
    monkeypatch.delenv("MNEMOSYNE_DATA_DIR", raising=False)
    monkeypatch.setenv("HERMES_HOME", str(home))
    (home / "mnemosyne").mkdir()
    (home / "mnemosyne" / "config.yaml").write_text(
        f"host_llm_enabled: {core}\n", encoding="utf-8"
    )
    backend = llm_backends.CallableLLMBackend(backend_name, lambda *a, **k: "x")
    previous = llm_backends.get_host_llm_backend()
    try:
        llm_backends.set_host_llm_backend(backend)
        assert llm_backends.host_llm_enabled() is expected
        # The same answer when the adapter registers after the snapshot.
        llm_backends.set_host_llm_backend(None)
        with llm_backends.beam_host_llm_config(str(home)):
            llm_backends.set_host_llm_backend(backend)
            assert llm_backends.host_llm_enabled() is expected
    finally:
        llm_backends.set_host_llm_backend(previous)


@pytest.mark.parametrize(
    "registered, during_check, after_check, expected",
    [
        # Replaced after the check: the adapter that passed still gets the call.
        ("hermes", "hermes", "other-host", ["hermes"]),
        # Replaced before the check: the answer must be about the captured one.
        ("other-host", "hermes", "hermes", []),
        # Replaced and put back while the check runs.
        ("other-host", "hermes", "other-host", []),
    ],
)
def test_host_call_goes_only_to_an_adapter_the_opt_in_covers(
    tmp_path, monkeypatch, registered, during_check, after_check, expected
):
    """Another thread may register a different adapter around the opt-in check."""
    from mnemosyne.core import llm_backends, local_llm

    home = tmp_path / "hermes"
    home.mkdir()
    (home / "config.yaml").write_text(
        "memory:\n  mnemosyne:\n    host_llm_enabled: true\n", encoding="utf-8"
    )
    monkeypatch.delenv("MNEMOSYNE_DATA_DIR", raising=False)
    monkeypatch.delenv("MNEMOSYNE_HOST_LLM_ENABLED", raising=False)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(local_llm, "LLM_ENABLED", True)

    called = []
    backends = {
        name: llm_backends.CallableLLMBackend(
            name, lambda *a, _name=name, **k: called.append(_name) or "text"
        )
        for name in ("hermes", "other-host")
    }
    real_check = local_llm.host_llm_enabled

    def check_while_another_host_registers(*args):
        llm_backends.set_host_llm_backend(backends[during_check])
        enabled = real_check(*args)
        llm_backends.set_host_llm_backend(backends[after_check])
        return enabled

    monkeypatch.setattr(local_llm, "host_llm_enabled", check_while_another_host_registers)
    previous = llm_backends.get_host_llm_backend()
    try:
        llm_backends.set_host_llm_backend(backends[registered])
        attempted, _ = local_llm._try_host_llm("prompt", max_tokens=16, temperature=0.0)
        assert called == expected
        assert attempted is bool(expected)
    finally:
        llm_backends.set_host_llm_backend(previous)


def test_call_host_llm_keeps_an_explicit_backend_that_is_falsy():
    class Falsy(CallableLLMBackend):
        def __bool__(self):
            return False

    set_host_llm_backend(CallableLLMBackend("other", lambda *a, **k: "other"))
    try:
        chosen = Falsy("hermes", lambda *a, **k: "chosen")
        assert call_host_llm("prompt", max_tokens=16, backend=chosen) == "chosen"
    finally:
        set_host_llm_backend(None)


@pytest.mark.parametrize("path", ["extraction", "model_refresh"])
def test_force_local_keeps_fallbacks_off_the_remote_endpoint(monkeypatch, path):
    from mnemosyne.core import extraction, local_llm, model_refresh

    monkeypatch.setenv("MNEMOSYNE_FORCE_LOCAL", "1")
    monkeypatch.setattr(local_llm, "LLM_ENABLED", True)
    monkeypatch.setattr(local_llm, "LLM_BASE_URL", "http://127.0.0.1:9/v1")
    monkeypatch.setattr(local_llm, "_try_host_llm", lambda *a, **k: (False, None))
    monkeypatch.setattr(local_llm, "_load_llm", lambda: None)
    sent = []
    monkeypatch.setattr(local_llm, "_call_remote_llm", lambda *a, **k: sent.append(1))

    if path == "extraction":
        extraction.extract_facts("Alice works at Acme Corp in Berlin since 2020.")
    else:
        monkeypatch.setattr(model_refresh, "sleep_model_refresh_enabled", lambda: True)
        model_refresh.infer_model_update_proposals([{"id": "m1", "content": "Alice likes tea."}])
    assert sent == []


@pytest.mark.parametrize("broken_file", ["core", "profile"])
@pytest.mark.parametrize(
    "content",
    [b"host_llm_enabled: false\n  broken: [\n", b"- not a mapping\n", b"\xff\xfe", None],
    ids=["invalid-yaml", "not-a-mapping", "not-utf-8", "a-directory"],
)
def test_unreadable_config_keeps_the_host_llm_off(tmp_path, monkeypatch, broken_file, content):
    """It may hold an opt-out, so the environment must not switch the host on."""
    core, home = tmp_path / "data", tmp_path / "home"
    core.mkdir()
    home.mkdir()
    monkeypatch.setenv("MNEMOSYNE_DATA_DIR", str(core))
    monkeypatch.setenv("MNEMOSYNE_HOST_LLM_ENABLED", "true")
    path = (core if broken_file == "core" else home) / "config.yaml"
    if content is None:
        path.mkdir()
    else:
        path.write_bytes(content)

    with llm_backends.beam_host_llm_config(str(home)):
        assert llm_backends.host_llm_enabled() is False


@pytest.mark.parametrize("content", [None, "", "# nothing set\n"], ids=["missing", "empty", "comment"])
def test_config_without_settings_leaves_the_environment_in_charge(tmp_path, monkeypatch, content):
    monkeypatch.setenv("MNEMOSYNE_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("MNEMOSYNE_HOST_LLM_ENABLED", "true")
    if content is not None:
        (tmp_path / "config.yaml").write_text(content, encoding="utf-8")

    with llm_backends.beam_host_llm_config(str(tmp_path / "home")):
        assert llm_backends.host_llm_enabled() is True

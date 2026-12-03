import importlib
import json
import os
import sqlite3
from contextlib import closing

import httpx
import pytest
import yaml

from mnemosyne.core import config, local_llm
from mnemosyne.core.llm_providers import resolve_provider_defaults


@pytest.fixture
def load_config(monkeypatch, tmp_path):
    try:
        with monkeypatch.context() as patched:
            for name in tuple(os.environ):
                if name.startswith(("MNEMOSYNE_LLM_", "MNEMOSYNE_HOST_LLM_")):
                    patched.delenv(name)
            patched.setenv("MNEMOSYNE_DATA_DIR", str(tmp_path / "config"))
            patched.setenv("MNEMOSYNE_LLM_ENABLED", "true")
            patched.setenv("MNEMOSYNE_NO_EMBEDDINGS", "1")

            def load(values=None, **env):
                for name, value in env.items():
                    patched.setenv(name, value)
                if values is not None:
                    path = config._default_config_path()
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(yaml.safe_dump(values), encoding="utf-8")
                module = importlib.reload(local_llm)
                # Reload replaces the shared fixture's no-inference loader.
                patched.setattr(module, "_load_llm", lambda: None)
                return module

            yield load
    finally:
        importlib.reload(local_llm)


def test_yaml_endpoint_and_model_enable_remote_llm(load_config):
    module = load_config({
        "llm_base_url": "  http://127.0.0.1:8080/v1///  ",
        "llm_model": "yaml-model",
    })

    assert module.LLM_BASE_URL == "http://127.0.0.1:8080/v1"
    assert module.LLM_REMOTE_MODEL == "yaml-model"
    assert module.llm_available() is True
    assert module.LLM_FALLBACK_BASE_URL == module.LLM_BASE_URL


def test_yaml_api_key_reaches_primary_and_fallback(load_config):
    module = load_config({"llm_api_key": "yaml-key"})

    assert module.LLM_API_KEY == "yaml-key"
    assert module.LLM_FALLBACK_API_KEY == "yaml-key"


def test_yaml_values_override_environment(load_config):
    module = load_config(
        {
            "llm_base_url": "http://127.0.0.1:8080/v1",
            "llm_model": "yaml-model",
            "llm_api_key": "yaml-key",
        },
        MNEMOSYNE_LLM_BASE_URL="http://127.0.0.1:9090/v1",
        MNEMOSYNE_LLM_MODEL="env-model",
        MNEMOSYNE_LLM_API_KEY="env-key",
    )

    assert (module.LLM_BASE_URL, module.LLM_REMOTE_MODEL, module.LLM_API_KEY) == (
        "http://127.0.0.1:8080/v1", "yaml-model", "yaml-key",
    )


def test_environment_values_remain_fallbacks(load_config):
    module = load_config(
        MNEMOSYNE_LLM_BASE_URL="http://127.0.0.1:9090/v1/",
        MNEMOSYNE_LLM_MODEL="env-model",
        MNEMOSYNE_LLM_API_KEY="env-key",
    )

    assert (module.LLM_BASE_URL, module.LLM_REMOTE_MODEL, module.LLM_API_KEY) == (
        "http://127.0.0.1:9090/v1", "env-model", "env-key",
    )
    assert not config._default_config_path().exists()


def test_unconfigured_import_keeps_empty_defaults_without_seeding(load_config):
    instance = config.MnemosyneConfig._instance
    module = load_config()

    assert (module.LLM_BASE_URL, module.LLM_REMOTE_MODEL, module.LLM_API_KEY) == (
        "", "", "",
    )
    assert module.llm_available() is False
    assert not config._default_config_path().parent.exists()
    assert config.MnemosyneConfig._instance is instance


@pytest.mark.parametrize("value", ["", None, " \t\n "], ids=["empty", "null", "whitespace"])
@pytest.mark.parametrize("with_env", [True, False], ids=["with-env", "without-env"])
def test_empty_yaml_values_fall_through_to_environment(load_config, value, with_env):
    env = {
        "MNEMOSYNE_LLM_BASE_URL": "http://127.0.0.1:9090/v1",
        "MNEMOSYNE_LLM_MODEL": "env-model",
        "MNEMOSYNE_LLM_API_KEY": "env-key",
    } if with_env else {}
    module = load_config(
        dict.fromkeys(("llm_base_url", "llm_model", "llm_api_key"), value),
        **env,
    )

    expected = ("http://127.0.0.1:9090/v1", "env-model", "env-key") if with_env else ("", "", "")
    assert (module.LLM_BASE_URL, module.LLM_REMOTE_MODEL, module.LLM_API_KEY) == expected


@pytest.mark.parametrize("value", ["", None, " \t\n "], ids=["empty", "null", "whitespace"])
@pytest.mark.parametrize("with_env", [True, False], ids=["with-env", "without-env"])
def test_empty_yaml_values_use_environment_before_provider(load_config, value, with_env):
    env = {
        "MNEMOSYNE_LLM_BASE_URL": "http://127.0.0.1:9090/v1",
        "MNEMOSYNE_LLM_MODEL": "env-model",
        "MNEMOSYNE_LLM_API_KEY": "env-key",
    } if with_env else {}
    module = load_config(
        dict.fromkeys(("llm_base_url", "llm_model", "llm_api_key"), value),
        MNEMOSYNE_LLM_PROVIDER="minimax",
        **env,
    )
    preset_url, preset_model = resolve_provider_defaults("minimax")

    assert module.LLM_BASE_URL == env.get("MNEMOSYNE_LLM_BASE_URL", preset_url)
    assert module.LLM_REMOTE_MODEL == env.get("MNEMOSYNE_LLM_MODEL", preset_model)
    assert module.LLM_API_KEY == env.get("MNEMOSYNE_LLM_API_KEY", "")


def test_yaml_scalar_values_are_strings(load_config):
    module = load_config({"llm_model": 123, "llm_api_key": 456})

    assert module.LLM_REMOTE_MODEL == "123"
    assert module.LLM_API_KEY == "456"


@pytest.mark.parametrize("fields", [
    ("llm_base_url", "llm_model"), ("llm_base_url",), ("llm_model",),
])
def test_provider_only_fills_values_missing_from_yaml(load_config, fields):
    values = {"llm_base_url": "http://127.0.0.1:8080/v1", "llm_model": "yaml-model"}
    explicit = {key: values[key] for key in fields}
    preset_url, preset_model = resolve_provider_defaults("minimax")
    module = load_config(explicit, MNEMOSYNE_LLM_PROVIDER="minimax")

    assert module.LLM_BASE_URL == explicit.get("llm_base_url", preset_url)
    assert module.LLM_REMOTE_MODEL == explicit.get("llm_model", preset_model)


def test_explicit_fallback_endpoint_and_key_remain_unchanged(load_config):
    module = load_config(
        {"llm_base_url": "http://127.0.0.1:8080/v1", "llm_api_key": "yaml-key"},
        MNEMOSYNE_LLM_FALLBACK_BASE_URL="http://127.0.0.1:9090/v1/",
        MNEMOSYNE_LLM_FALLBACK_API_KEY="fallback-key",
    )

    assert module.LLM_FALLBACK_BASE_URL == "http://127.0.0.1:9090/v1"
    assert module.LLM_FALLBACK_API_KEY == "fallback-key"


def test_remember_extract_persists_facts_with_yaml_only_endpoint(
    load_config, monkeypatch, tmp_path,
):
    from mnemosyne.core import beam as beam_module

    load_config({
        "llm_base_url": "http://127.0.0.1:8080/v1/",
        "llm_model": "yaml-model",
        "llm_api_key": "yaml-key",
    })
    facts = ["Riley was a coworker.", "Riley was good at orchestration and network defense."]
    requests = []

    def respond(request):
        requests.append(request)
        return httpx.Response(200, json={
            "choices": [{"message": {"content": json.dumps({"facts": facts})}}],
        })

    original_client = httpx.Client
    monkeypatch.setattr(
        httpx, "Client",
        lambda **kwargs: original_client(transport=httpx.MockTransport(respond), **kwargs),
    )
    monkeypatch.setattr(beam_module._embeddings, "available", lambda: False)
    beam = beam_module.BeamMemory(session_id="yaml-endpoint", db_path=tmp_path / "memory.db")
    try:
        memory_id = beam.remember(
            "I had a coworker named Riley. Riley was pretty good at orchestration and network defense.",
            extract=True,
        )
        assert memory_id is not None
        with closing(sqlite3.connect(beam.db_path)) as observer:
            stored_facts = observer.execute(
                "SELECT object FROM facts WHERE source_msg_id = ?", (memory_id,),
            ).fetchall()
            annotations = observer.execute(
                "SELECT value FROM annotations WHERE memory_id = ? AND kind = 'fact'",
                (memory_id,),
            ).fetchall()
        assert {row[0] for row in stored_facts} == set(facts)
        assert {row[0] for row in annotations} == set(facts)
        assert len(requests) == 1
        request = requests[0]
        assert str(request.url) == "http://127.0.0.1:8080/v1/chat/completions"
        assert request.headers["Authorization"] == "Bearer yaml-key"
        payload = json.loads(request.content)
        assert payload["model"] == "yaml-model"
        assert payload["temperature"] == 0.0
    finally:
        beam.conn.close()

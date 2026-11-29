"""Embedding settings must honor config.yaml, not only os.environ (#1061).

The embedding module froze model, key, URL and dimension from the environment
at import time, so a config-only deployment silently fell back to the local
default model with no key. These tests run a fresh interpreter so the
import-time constants are exercised, with the parent's env stripped.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


def _run(
    tmp_path,
    config_text: str | None,
    env_extra: dict | None = None,
    *,
    seed_first: bool = False,
) -> dict:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    if config_text is not None:
        (data_dir / "config.yaml").write_text(config_text, encoding="utf-8")
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("MNEMOSYNE_")
    }
    env.pop("HERMES_HOME", None)
    env.pop("OPENAI_API_KEY", None)
    env["MNEMOSYNE_DATA_DIR"] = str(data_dir)
    env["HOME"] = str(tmp_path / "home")
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
    if env_extra:
        env.update(env_extra)
    if seed_first:
        subprocess.run(
            [
                sys.executable, "-c",
                "from mnemosyne.cli import cmd_config; cmd_config(['set', 'cross_session', 'true'])",
            ],
            env=env,
            cwd=str(tmp_path),
            check=True,
            capture_output=True,
            text=True,
        )
        assert (data_dir / "config.yaml").is_file()
    script = (
        "import json\n"
        "from mnemosyne.core import embeddings as E\n"
        "print(json.dumps({\n"
        "  'model': E._DEFAULT_MODEL,\n"
        "  'dim': E.EMBEDDING_DIM,\n"
        "  'disabled': E._is_disabled(),\n"
        "  'api_model': E._is_api_model(E._DEFAULT_MODEL),\n"
        "  'available': E.available(),\n"
        "  'available_api': E.available_api(),\n"
        "  'base': E._effective_base_url(),\n"
        "  'credential': E._OPENAI_API_KEY,\n"
        "  'cleartext_refused': E._cleartext_refusal_applies(E._effective_base_url()),\n"
        "}))\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
    return json.loads(completed.stdout)


def test_config_only_embeddings_are_honored(tmp_path):
    result = _run(
        tmp_path,
        "\n".join(
            [
                "embedding_model: jina-embeddings-v4",
                "embedding_dim: 2048",
                "embedding_api_key: test-key",
                "embedding_api_url: https://embeddings.example.test/v1",
                "embeddings_via_api: true",
                "embeddings_off: false",
                "",
            ]
        ),
    )

    assert result == {
        "model": "jina-embeddings-v4",
        "dim": 2048,
        "disabled": False,
        "api_model": True,
        "available": True,
        "available_api": True,
        "base": "https://embeddings.example.test/v1",
        "credential": "test-key",
        "cleartext_refused": False,
    }


@pytest.mark.parametrize(
    "config, env, credential",
    [
        ("", {}, "synthetic-chat-key"),
        ("", {"MNEMOSYNE_EMBEDDING_INHERIT_OPENAI_KEY": "fales"}, "synthetic-chat-key"),
        ("embedding_inherit_openai_key: false\n", {}, ""),
        ("", {"MNEMOSYNE_EMBEDDING_INHERIT_OPENAI_KEY": "false"}, ""),
        (
            "embedding_inherit_openai_key: false\n",
            {"MNEMOSYNE_EMBEDDING_INHERIT_OPENAI_KEY": "true"},
            "",
        ),
        (
            "embedding_inherit_openai_key: false\nembedding_api_key: synthetic-yaml-key\n",
            {"MNEMOSYNE_EMBEDDING_API_KEY": "synthetic-env-key"},
            "synthetic-yaml-key",
        ),
        ("", {"MNEMOSYNE_EMBEDDING_API_KEY": "synthetic-env-key"}, "synthetic-env-key"),
        (
            "embedding_inherit_openai_key: false\n",
            {"MNEMOSYNE_EMBEDDING_API_KEY": "synthetic-env-key"},
            "synthetic-env-key",
        ),
    ],
)
def test_local_embedding_key_inheritance_is_explicit(tmp_path, config, env, credential):
    result = _run(
        tmp_path,
        "embedding_api_url: http://127.0.0.1:8080/v1\n" + config,
        env_extra={"OPENAI_API_KEY": "synthetic-chat-key", **env},
    )
    assert result["credential"] == credential
    assert result["cleartext_refused"] is bool(credential)


@pytest.mark.parametrize(
    "env_flag, credential",
    [
        ("fales", "synthetic-chat-key"),
        ("", "synthetic-chat-key"),
        (" OFF ", ""),
        ("yes", "synthetic-chat-key"),
    ],
)
def test_config_seed_preserves_embedding_key_inheritance(tmp_path, env_flag, credential):
    env = {
        "OPENAI_API_KEY": "synthetic-chat-key",
        "MNEMOSYNE_EMBEDDING_API_URL": "http://127.0.0.1:8080/v1",
        "MNEMOSYNE_EMBEDDING_INHERIT_OPENAI_KEY": env_flag,
    }
    unseeded = tmp_path / "unseeded"
    unseeded.mkdir()
    before = _run(unseeded, None, env_extra=env)
    assert not (unseeded / "data" / "config.yaml").exists()

    after = _run(tmp_path, None, env_extra=env, seed_first=True)

    assert before["credential"] == after["credential"] == credential
    assert before["cleartext_refused"] is after["cleartext_refused"] is bool(credential)


def test_known_model_dimension_is_not_overridden_by_the_seeded_default(tmp_path):
    result = _run(
        tmp_path,
        "embedding_model: BAAI/bge-base-en-v1.5\nembedding_dim: 384\n",
    )

    assert result["model"] == "BAAI/bge-base-en-v1.5"
    assert result["dim"] == 768


def test_env_values_apply_when_config_omits_the_key(tmp_path):
    result = _run(
        tmp_path,
        "embedding_model: BAAI/bge-small-en-v1.5\n",
        env_extra={
            "MNEMOSYNE_EMBEDDING_API_URL": "https://env.example.test/v1",
            "MNEMOSYNE_EMBEDDINGS_VIA_API": "1",
        },
    )

    assert result["base"] == "https://env.example.test/v1"
    assert result["api_model"] is True


def test_reading_embedding_config_does_not_seed_config_yaml(tmp_path):
    """Resolving embedding settings is a read: it must not create config.yaml.

    ``MnemosyneConfig`` seeds a config file on first access, so routing the
    import-time embedding constants through the shared singleton turned a read
    into a write and broke read-only commands (doctor asserts its data tree is
    unchanged) and every test that ran after one of them.
    """
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("MNEMOSYNE_")
    }
    env.pop("HERMES_HOME", None)
    env.pop("OPENAI_API_KEY", None)
    env["MNEMOSYNE_DATA_DIR"] = str(data_dir)
    env["HOME"] = str(tmp_path / "home")
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
    script = (
        "import json\n"
        "from mnemosyne.core import embeddings as E\n"
        "from mnemosyne.core import config as C\n"
        "print(json.dumps({\n"
        "  'model': E._DEFAULT_MODEL,\n"
        "  'peek': C.peek('embedding_model'),\n"
        "  'peek_bool': C.peek_bool('embeddings_via_api'),\n"
        "}))\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
    assert not (data_dir / "config.yaml").exists()

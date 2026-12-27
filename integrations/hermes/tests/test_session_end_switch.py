"""Off switch for session-end consolidation and the source log (#1571)."""

from __future__ import annotations

import logging

import pytest
from mnemosyne_hermes import MnemosyneMemoryProvider

ENV = "MNEMOSYNE_SESSION_END_CONSOLIDATION"
CAP_ENV = "MNEMOSYNE_REFLECT_MAX_CALLS_PER_SESSION"


@pytest.fixture(autouse=True)
def core_config(monkeypatch, tmp_path):
    from mnemosyne.core.config import MnemosyneConfig

    monkeypatch.delenv(ENV, raising=False)
    monkeypatch.delenv(CAP_ENV, raising=False)
    monkeypatch.setenv("MNEMOSYNE_NO_EMBEDDINGS", "1")
    monkeypatch.setenv("MNEMOSYNE_DATA_DIR", str(tmp_path / "data"))
    path = tmp_path / "mnemosyne-config.yaml"
    path.write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(MnemosyneConfig, "_instance", MnemosyneConfig(config_path=path))
    return path


def _use_core_yaml(monkeypatch, path, text):
    from mnemosyne.core.config import MnemosyneConfig

    path.write_text(text, encoding="utf-8")
    monkeypatch.setattr(MnemosyneConfig, "_instance", MnemosyneConfig(config_path=path))


def _initialize(tmp_path, **kwargs):
    provider = MnemosyneMemoryProvider()
    provider.initialize(
        "s1", hermes_home=str(tmp_path), agent_context="primary", platform="cli", **kwargs
    )
    return provider


def _ran_consolidation(provider, caplog):
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="mnemosyne_hermes"):
        provider.on_session_end([])
    return "running consolidation" in caplog.text


def test_session_end_consolidates_by_default(tmp_path, caplog):
    assert _ran_consolidation(_initialize(tmp_path), caplog)


@pytest.mark.parametrize("source", ["env", "hermes_yaml", "core_yaml", "kwarg"])
def test_switch_off_skips_session_end_without_spending_budget(
    source, monkeypatch, tmp_path, core_config, caplog
):
    kwargs = {}
    if source == "env":
        monkeypatch.setenv(ENV, "false")
    elif source == "hermes_yaml":
        (tmp_path / "config.yaml").write_text(
            "memory:\n  mnemosyne:\n    session_end_consolidation: false\n", encoding="utf-8"
        )
    elif source == "core_yaml":
        _use_core_yaml(monkeypatch, core_config, "session_end_consolidation: false\n")
    else:
        kwargs["session_end_consolidation"] = False
    provider = _initialize(tmp_path, **kwargs)

    assert not _ran_consolidation(provider, caplog)
    assert "session_end_consolidation_disabled" in caplog.text
    assert provider._reflect_calls_this_session == 0


def test_log_names_value_and_source(monkeypatch, tmp_path, caplog):
    monkeypatch.setenv(ENV, "false")
    with caplog.at_level(logging.INFO, logger="mnemosyne_hermes"):
        _initialize(tmp_path)

    assert f"session_end_consolidation=False (source: environment {ENV})" in caplog.text
    assert "max_calls_per_session=3 (source: default)" in caplog.text


def test_config_file_shadowing_env_is_warned(monkeypatch, tmp_path, core_config, caplog):
    _use_core_yaml(monkeypatch, core_config, "reflect_max_calls_per_session: 3\n")
    monkeypatch.setenv(CAP_ENV, "0")
    with caplog.at_level(logging.INFO, logger="mnemosyne_hermes"):
        provider = _initialize(tmp_path)

    assert provider._reflect_max_calls_per_session == 3
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any(CAP_ENV in m and str(core_config) in m for m in warnings)


def test_seeded_core_config_does_not_shadow_the_env_switch(monkeypatch, tmp_path):
    from mnemosyne.core.config import MnemosyneConfig

    seeded = MnemosyneConfig(config_path=tmp_path / "seeded.yaml")
    seeded.ensure_seeded()
    monkeypatch.setattr(MnemosyneConfig, "_instance", seeded)
    monkeypatch.setenv(ENV, "false")

    assert seeded.get("session_end_consolidation") == "false"

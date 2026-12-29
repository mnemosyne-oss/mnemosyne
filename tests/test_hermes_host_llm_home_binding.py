"""The host LLM opt-in stays with the home a provider was initialized in.

``hermes_home`` may be omitted. The ambient home can change before a
consolidation worker starts, and the worker must still read the first one.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INTEGRATION_SRC = PROJECT_ROOT / "integrations" / "hermes" / "src"


def _provider(module_name):
    for path in (PROJECT_ROOT, INTEGRATION_SRC):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    return importlib.import_module(module_name).MnemosyneMemoryProvider()


@pytest.mark.parametrize("module_name", ["hermes_memory_provider", "mnemosyne_hermes"])
def test_omitted_hermes_home_keeps_the_home_of_initialization(tmp_path, monkeypatch, module_name):
    first, later = tmp_path / "first", tmp_path / "later"
    first.mkdir()
    later.mkdir()
    monkeypatch.delenv("MNEMOSYNE_DATA_DIR", raising=False)
    monkeypatch.setenv("HERMES_HOME", str(first))
    provider = _provider(module_name)
    provider.initialize("session")
    try:
        monkeypatch.setenv("HERMES_HOME", str(later))

        assert provider._beam is not None
        assert provider._beam._host_llm_hermes_home == str(first)
    finally:
        provider.shutdown()


@pytest.mark.parametrize("module_name", ["hermes_memory_provider", "mnemosyne_hermes"])
def test_host_getter_without_a_home_falls_back_to_the_environment(tmp_path, monkeypatch, module_name):
    _provider(module_name)  # puts the module on the path
    module = importlib.import_module(module_name)
    monkeypatch.setitem(
        sys.modules, "hermes_constants", SimpleNamespace(get_hermes_home=lambda: None)
    )
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))

    assert module._ambient_hermes_home() == str(tmp_path)

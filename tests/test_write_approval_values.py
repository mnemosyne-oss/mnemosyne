"""#1588: an unrecognised ``memory.write_approval`` value counts as off and warns.

Run on both provider surfaces.
"""

from __future__ import annotations

import importlib
import logging
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INTEGRATION_SRC = PROJECT_ROOT / "integrations" / "hermes" / "src"
SWAPPED = ("mnemosyne", "mnemosyne_hermes", "hermes_memory_provider")


def _swapped_modules():
    return {n: m for n, m in sys.modules.items() if n.partition(".")[0] in SWAPPED}


@pytest.fixture(params=["hermes_memory_provider", "mnemosyne_hermes"])
def provider_module(request, monkeypatch):
    """Import a provider from source, then restore the module namespace."""
    saved = _swapped_modules()
    for name in saved:
        sys.modules.pop(name)
    # The repo-root __init__.py stub would otherwise shadow the core package.
    monkeypatch.syspath_prepend(str(PROJECT_ROOT))
    monkeypatch.syspath_prepend(str(INTEGRATION_SRC))
    module = importlib.import_module(request.param)
    monkeypatch.setattr(module, "_warned_approval_values", set())
    yield module
    for name in _swapped_modules():
        sys.modules.pop(name)
    sys.modules.update(saved)


def _warnings(caplog):
    return [
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.WARNING and "write_approval" in record.getMessage()
    ]


@pytest.mark.parametrize("raw, shown", [
    ("maybe", "'maybe'"),
    (1, "1"),
    (0, "0"),
    (1.0, "1.0"),
])
def test_unrecognised_value_is_off_and_warns(provider_module, caplog, raw, shown):
    assert provider_module._is_approval_on(raw) is False

    [message] = _warnings(caplog)
    assert shown in message
    assert "off" in message


@pytest.mark.parametrize("raw", [["on"], {"api_key": "sk-secret"}])
def test_unrecognised_container_is_named_by_type_only(provider_module, caplog, raw):
    assert provider_module._is_approval_on(raw) is False

    [message] = _warnings(caplog)
    assert type(raw).__name__ in message
    assert "sk-secret" not in message


def test_long_string_is_truncated(provider_module, caplog):
    assert provider_module._is_approval_on("x" * 500) is False

    [message] = _warnings(caplog)
    assert "x" * 33 not in message


@pytest.mark.parametrize("raw, expected", [
    (True, True),
    (False, False),
    (None, False),
    ("on", True),
    (" TRUE ", True),
    ("yes", True),
    ("1", True),
    ("approve", True),
    ("enabled", True),
    ("off", False),
    ("False", False),
    ("no", False),
    ("0", False),
    ("disabled", False),
    ("", False),
])
def test_recognised_value_does_not_warn(provider_module, caplog, raw, expected):
    assert provider_module._is_approval_on(raw) is expected
    assert _warnings(caplog) == []


def test_each_unrecognised_value_warns_once(provider_module, caplog):
    for raw in ("maybe", "maybe", 1, 1, "1.5", 1.5):
        provider_module._is_approval_on(raw)

    assert len(_warnings(caplog)) == 4

import importlib
from pathlib import Path

import pytest


@pytest.fixture(params=["mnemosyne_hermes", "hermes_memory_provider"])
def provider(request, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3]))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("MNEMOSYNE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("MNEMOSYNE_LLM_ENABLED", "false")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    provider = importlib.import_module(request.param).MnemosyneMemoryProvider()
    provider.initialize("example", hermes_home=str(tmp_path))
    try:
        yield provider
    finally:
        provider.shutdown()


@pytest.mark.parametrize("first, last", [("like", "hate"), ("hate", "like")])
@pytest.mark.parametrize("verb", ["like", "hate"])
def test_first_prefetch_after_reversal(provider, first, last, verb):
    item = "the blue dashboard layout"
    old, new = f"I {first} {item}", f"I {last} {item}"
    for text in (old, new):
        provider.sync_turn(text + ".", "Acknowledged.", session_id="example")

    result = provider.prefetch(f"What do I {verb} about {item}?", session_id="example")
    assert f"[Preference] {new}" in result
    assert f"[Preference] {old}" not in result
    rows = provider._beam.conn.execute("SELECT preference FROM memoria_preferences ORDER BY id")
    assert [row[0] for row in rows] == [old, new]

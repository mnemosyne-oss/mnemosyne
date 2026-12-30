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
@pytest.mark.parametrize("separator", [" ", "  ", "\t"])
def test_first_prefetch_after_reversal(provider, first, last, verb, separator):
    item = "the blue dashboard layout"
    old, new = f"I {first} {item}", f"I {last}{separator}{item}"
    for text in (old, new):
        provider.sync_turn(text + ".", "Acknowledged.", session_id="example")

    provider._beam.conn.execute(
        "INSERT INTO memoria_preferences (session_id, preference, topic, message_idx) VALUES (?, ?, ?, ?)",
        ("foreign", old, item, 999),
    )
    provider._beam.conn.commit()
    result = provider.prefetch(f"What do I {verb} about {item}?", session_id="example")
    # Prefetch may collapse whitespace; stored rows must preserve the original text.
    assert f"[Preference] I {last} {item}" in " ".join(result.split())
    assert f"[Preference] {old}" not in result
    rows = provider._beam.conn.execute(
        "SELECT preference FROM memoria_preferences WHERE session_id = ? ORDER BY id", (provider._beam.session_id,)
    )
    assert [row[0] for row in rows] == [old, new]

def test_prefetch_uses_message_order_across_sessions(provider):
    beam = provider._beam
    item = "the blue dashboard layout"
    old, new = f"I like {item}", f"I hate  {item}"
    # Replay the earlier message last, then add a higher index in another session.
    beam.extract_and_store_facts(new + ".", message_idx=20)
    beam.extract_and_store_facts(old + ".", message_idx=10)
    beam.conn.execute(
        "INSERT INTO memoria_preferences (session_id, preference, topic, message_idx) VALUES (?, ?, ?, ?)",
        ("foreign", old, item, 999),
    )
    beam.conn.commit()
    result = provider.prefetch(f"What do I like about {item}?", session_id="example")
    assert f"[Preference] I hate {item}" in " ".join(result.split())
    assert f"[Preference] {old}" not in result

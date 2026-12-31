"""Prefetch labels the trust tiers that are not the user's own statement."""

import pytest

from mnemosyne_hermes import MnemosyneMemoryProvider

_SUMMARY = "Zanzibar rollout summary: the deploy window moved to Thursday."


@pytest.fixture
def provider(tmp_path, monkeypatch):
    from mnemosyne.core import beam as beam_module

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("MNEMOSYNE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("MNEMOSYNE_LLM_ENABLED", "false")
    monkeypatch.setattr(beam_module._embeddings, "available", lambda: False)
    provider = MnemosyneMemoryProvider()
    provider.initialize("trust-label", hermes_home=str(tmp_path))
    yield provider
    provider.shutdown()


@pytest.mark.parametrize(
    ("stored", "label"),
    [
        ("DERIVED", "[DERIVED]"),
        ("EXTERNAL_WRITE", "[EXTERNAL_WRITE]"),
        ("IMPORTED", "[IMPORTED]"),
        ("STATED", None),
        (None, None),
        ("SOMETHING_ELSE", None),
    ],
)
def test_prefetch_labels_episodic_trust(provider, stored, label):
    mid = provider._beam.consolidate_to_episodic(
        _SUMMARY, [], scope="global", importance=0.95
    )
    provider._beam.conn.execute(
        "UPDATE episodic_memory SET trust_tier = ? WHERE id = ?", (stored, mid)
    )
    provider._beam.conn.commit()

    block = provider.prefetch("Zanzibar rollout deploy window", session_id="trust-label")

    line = next(line for line in block.splitlines() if "Zanzibar" in line)
    before_content = line.split("Zanzibar")[0]
    if label:
        assert label in before_content
    else:
        for unwanted in ("[STATED]", "[None]", "[SOMETHING_ELSE]", "[DERIVED]"):
            assert unwanted not in before_content

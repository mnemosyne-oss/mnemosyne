"""A conditional or hedged match is not a direct preference (#1501)."""

import pytest

from mnemosyne.core.beam import BeamMemory


@pytest.mark.parametrize(
    "content, expected",
    [
        ("I don't think I like the blue dashboard layout.", []),
        ("I don’t think I like the blue dashboard layout.", []),
        ("I do not think that I like the blue dashboard layout.", []),
        ("If I like the blue dashboard layout, I will keep it.", []),
        (
            "I don't think I like the blue dashboard layout but I love the green dashboard layout.",
            ["I love the green dashboard layout"],
        ),
        ("If I like the blue dashboard layout but I need more time to decide, I will call.", []),
        ("If I don't think I like the blue dashboard layout but I need more time to decide, I will call.", []),
        (
            "I don't think I like the blue dashboard layout but I think it is slow but I love the green dashboard layout.",
            ["I love the green dashboard layout"],
        ),
        (
            "I don't think I like " + "x" * 170 + " but I love the green dashboard layout.",
            ["I love the green dashboard layout"],
        ),
        ("I like the blue dashboard layout.", ["I like the blue dashboard layout"]),
        ("I don't like the blue dashboard layout.", ["I don't like the blue dashboard layout"]),
        ("If I like the blue dashboard layout, I will keep it. I love the green dashboard layout.",
         ["I love the green dashboard layout"]),
    ],
)
def test_qualified_preferences(tmp_path, monkeypatch, content, expected):
    monkeypatch.setenv("MNEMOSYNE_NO_EMBEDDINGS", "1")
    bank = BeamMemory(session_id="preferences", db_path=tmp_path / "memory.db")
    try:
        source = bank.remember(content)
        rows = bank.conn.execute("SELECT preference FROM memoria_preferences WHERE source_memory_id = ?", (source,))
        assert [row[0] for row in rows] == expected
        raw = bank.conn.execute("SELECT content FROM working_memory WHERE id = ?", (source,)).fetchone()
        assert raw[0] == content
    finally:
        bank.conn.close()

"""A conditional or hedged match is not a direct preference (#1501)."""

import pytest

from mnemosyne.core.beam import BeamMemory


@pytest.mark.parametrize(('opening', 'closing'), [('"', '"'), ("'", "'"), ('“', '”'), ('‘', '’')])
@pytest.mark.parametrize('after', ['', ' but I love the red dashboard layout'])
def test_recovery_respects_quotes(tmp_path, monkeypatch, opening, closing, after):
    text = ("I don't think I like the blue dashboard layout and Morgan said "
            f"{opening}It looks nice but I love the green dashboard layout{closing}{after}.")
    check_storage(tmp_path, monkeypatch, text, ['I love the red dashboard layout'] if after else [])


@pytest.mark.parametrize(
    "content, expected",
    [
        (
            "We gave 'em the report. I like the blue dashboard layout. Morgan said 'hello'.",
            ["I like the blue dashboard layout"],
        ),
        ("Morgan said 'Em, I like the blue dashboard layout.'", []),
        ("I don't think I like the blue dashboard layout.", []),
        ("I don’t think I like the blue dashboard layout.", []),
        ("I do not think that I like the blue dashboard layout.", []),
        ("If I like the blue dashboard layout, I will keep it.", []),
        ("Morgan: 'Em, I like the blue dashboard layout.'", []),
        ("Morgan: ‘Em, I like the blue dashboard layout.’", []),
        ("Unless I like the blue dashboard layout, I will change it.", []),
        ("Whether I like the blue dashboard layout is unclear.", []),
        ("If".ljust(64) + "I like the blue dashboard layout.", []),
        ("If".ljust(65) + "I like the blue dashboard layout.", ["I like the blue dashboard layout"]),
        ("If I don't think I like tea but I love coffee, remind me.", []),
        ("If I really don't think I like tea but I love coffee, remind me.", []),
        ("If I really, truly don't think I like tea but I love coffee, remind me.", []),
        # Use a longer object too: coffee alone is below the preference pattern minimum.
        ("If I don't think I like tea but I love strong coffee, remind me.", []),
        ("If I really don't think I like tea but I love strong coffee, remind me.", []),
        ("If I really, truly don't think I like tea but I love strong coffee, remind me.", []),
        ("I really, truly don't think I like tea but I love strong coffee.", ["I love strong coffee"]),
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
        (
            "I don't think I like " + "x" * 170
            + " but I love the green dashboard layout and I prefer the compact sidebar layout. I like the blue toolbar.",
            ["I love the green dashboard layout and I prefer the compact sidebar layout", "I like the blue toolbar"],
        ),
        ("I like the blue dashboard layout.", ["I like the blue dashboard layout"]),
        ("I don't like the blue dashboard layout.", ["I don't like the blue dashboard layout"]),
        ("If I like the blue dashboard layout, I will keep it. I love the green dashboard layout.",
         ["I love the green dashboard layout"]),
    ],
)
def test_qualified_preferences(tmp_path, monkeypatch, content, expected):
    check_storage(tmp_path, monkeypatch, content, expected)


def check_storage(tmp_path, monkeypatch, content, expected):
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

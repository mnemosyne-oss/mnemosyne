import tempfile
import unittest
from pathlib import Path

import pytest

from mnemosyne.core.beam import BeamMemory


class PreferenceSelectionTest(unittest.TestCase):
    def test_current_taste_before_limit_and_fallback(self):
        with tempfile.TemporaryDirectory() as home:
            mem = BeamMemory(session_id="one", db_path=Path(home) / "test.db")
            self.addCleanup(mem.conn.close)
            old = "I hate the blue dashboard layout"
            new = "I like the blue dashboard layout"
            other = "I hate the blue dashboard layout animation"
            third = "Bob hates the blue dashboard layout"
            for text in (old, new, other, third):
                mem.extract_and_store_facts(text + ".")
            mem.conn.execute(
                "INSERT INTO memoria_preferences (session_id, preference, topic, message_idx) VALUES (?, ?, ?, ?)",
                ("two", old, "the blue dashboard layout", 999),
            )
            result = mem._memoria_preference_retrieve("What do I hate about the blue dashboard layout?", top_k=1)
            self.assertEqual([f["preference"] for f in result["facts"]], [new])
            for query in ("dashboard", "xyzzy"):
                result = mem._memoria_preference_retrieve(query)
                self.assertCountEqual([f["preference"] for f in result["facts"]], [new, other, third])
                self.assertNotIn("[Preference] " + old + "\n", result["context"] + "\n")


def test_message_order_and_shared_topic(tmp_path):
    mem = BeamMemory(session_id="one", db_path=tmp_path / "test.db")
    prefix = "dashboard " * 6
    current = "I hate " + prefix + "blue"
    other = "I like " + prefix + "green"
    for idx, text in [(20, current), (10, "I like " + prefix + "blue"), (30, other)]:
        mem.extract_and_store_facts(text + ".", message_idx=idx)
    result = mem._memoria_preference_retrieve("like")
    assert [f["preference"] for f in result["facts"]] == [current, other]


@pytest.mark.parametrize('case', ['mixed', 'replay', 'assistant', 'orphan', 'delayed'])
def test_source_order_not_extraction_order(tmp_path, case):
    mem = BeamMemory(session_id='one', db_path=tmp_path / 'test.db')
    old = 'I like the blue dashboard layout'
    new = 'I hate the blue dashboard layout'
    expected = [new]
    if case == 'mixed':
        mem.extract_and_store_facts(old, message_idx=1)
        mem.remember(new)
        expected = []  # A message index cannot be compared to a timestamp.
    else:
        first = mem.remember(old)
        if case == 'delayed':
            mem.conn.execute('DELETE FROM memoria_preferences')
        second = mem.remember(('[ASSISTANT] ' if case == 'assistant' else '') + new)
        if case in ('replay', 'delayed'):
            mem.extract_and_store_facts(old, source_memory_id=first)
        else:
            if case == 'orphan':
                mem.conn.execute('DELETE FROM working_memory WHERE id = ?', (second,))
            expected = [old]
    for query in ('like', 'hate', 'xyzzy'):
        result = mem._memoria_preference_retrieve(query, top_k=1)
        assert [f['preference'] for f in result['facts']] == expected


def test_unicode_casefold(tmp_path):
    mem = BeamMemory(session_id="one", db_path=tmp_path / "test.db")
    mem.extract_and_store_facts("I like crème tarts.")
    mem.extract_and_store_facts("I hate CRÈME tarts.")
    result = mem._memoria_preference_retrieve("like")
    assert [f["preference"] for f in result["facts"]] == ["I hate CRÈME tarts"]
    mem.extract_and_store_facts("I love STRASSE signs.")
    # Test retrieval independently: the language detector routes ß to German.
    mem.conn.execute(
        "INSERT INTO memoria_preferences (session_id, preference, topic, message_idx) VALUES (?, ?, ?, ?)",
        ("one", "I hate Straße signs", "Straße signs", 5),
    )
    result = mem._memoria_preference_retrieve("love")
    assert [f["preference"] for f in result["facts"]] == ["I hate Straße signs"]


@pytest.mark.parametrize("suffix", ["", "X", "XY"])
def test_uncertain_truncation_does_not_revive_old_taste(tmp_path, suffix):
    mem = BeamMemory(session_id="one", db_path=tmp_path / "test.db")
    item = "dashboard " * 18 + "dashboards" + suffix
    assert len("I dislike " + item) == 200 + len(suffix)
    mem.extract_and_store_facts("I like " + item + ".")
    mem.extract_and_store_facts("I dislike " + item + ".")
    assert not mem._memoria_preference_retrieve("like", top_k=1)["facts"]
    assert not mem._memoria_preference_retrieve("like", top_k=10)["facts"]
    mem.extract_and_store_facts("I dislike " + item + " in green.")
    assert not mem._memoria_preference_retrieve("like")["facts"]
    mem.extract_and_store_facts("I love " + item + ".")
    result = mem._memoria_preference_retrieve("like")
    assert [f["preference"] for f in result["facts"]] == ["I love " + item]


def test_older_truncation_does_not_hide_recovered_taste(tmp_path):
    mem = BeamMemory(session_id="one", db_path=tmp_path / "test.db")
    prefix = "dashboard " * 18
    other = "I like " + prefix + "reports"
    item = prefix + "dashboardsX"
    current = "I love " + item
    # Resolving the older object forces the scan past the truncated dislike.
    for idx, text in enumerate([other, "I dislike " + item, current]):
        mem.extract_and_store_facts(text + ".", message_idx=idx)

    result = mem._memoria_preference_retrieve("dashboard")
    assert sorted(f["preference"] for f in result["facts"]) == sorted([current, other])

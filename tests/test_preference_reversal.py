import tempfile
import unittest
from pathlib import Path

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
                "INSERT INTO memoria_preferences (session_id, preference, message_idx) VALUES (?, ?, ?)",
                ("two", old, 999),
            )
            result = mem._memoria_preference_retrieve("What do I hate about the blue dashboard layout?", top_k=1)
            self.assertEqual([f["preference"] for f in result["facts"]], [new])
            for query in ("dashboard", "xyzzy"):
                result = mem._memoria_preference_retrieve(query)
                self.assertCountEqual([f["preference"] for f in result["facts"]], [new, other, third])
                self.assertNotIn("[Preference] " + old + "\n", result["context"] + "\n")

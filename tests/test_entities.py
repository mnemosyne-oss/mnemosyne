"""
Unit tests for Mnemosyne Entity Sketching System.

Tests:
- Levenshtein distance and similarity
- Regex entity extraction
- Fuzzy entity matching
- Triple storage for entities
"""

import sys
import os
import unittest
from unittest import mock

# Add mnemosyne to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from mnemosyne.core import entities
from mnemosyne.core.entities import (
    levenshtein_distance,
    similarity,
    extract_entities_regex,
    find_similar_entities,
    ENTITY_EXTRACTION_STOP_WORDS,
)


def _reference_edit_distance(left: str, right: str) -> int:
    """Compute an independent reference using the edit-distance recurrence."""
    previous = list(range(len(right) + 1))
    for row_index, left_char in enumerate(left, start=1):
        row = [row_index]
        for column, right_char in enumerate(right, start=1):
            row.append(min(
                previous[column] + 1,
                row[-1] + 1,
                previous[column - 1] + (left_char != right_char),
            ))
        previous = row
    return previous[-1]


class TestLevenshtein(unittest.TestCase):
    """Test pure Python Levenshtein implementation."""

    def test_exact_match(self):
        self.assertEqual(levenshtein_distance("hello", "hello"), 0)
        self.assertEqual(levenshtein_distance("", ""), 0)

    def test_single_insertion(self):
        self.assertEqual(levenshtein_distance("cat", "cats"), 1)

    def test_single_deletion(self):
        self.assertEqual(levenshtein_distance("cats", "cat"), 1)

    def test_single_substitution(self):
        self.assertEqual(levenshtein_distance("cat", "cut"), 1)

    def test_empty_string(self):
        self.assertEqual(levenshtein_distance("", "abc"), 3)
        self.assertEqual(levenshtein_distance("abc", ""), 3)

    def test_unicode(self):
        self.assertEqual(levenshtein_distance("café", "cafe"), 1)
        self.assertEqual(levenshtein_distance("日本", "日本語"), 1)

    def test_edit_distance_across_wide_unicode_patterns(self):
        for width in (63, 64, 127, 128, 129):
            with self.subTest(width=width):
                original = "界" * (width - 1) + "末"
                edited = "界" * (width - 2) + "あ末尾"
                self.assertEqual(levenshtein_distance(original, edited), 2)
                self.assertEqual(levenshtein_distance(edited, original), 2)

    def test_varied_unicode_edits_against_reference_near_dispatch_limit(self):
        for width in (127, 128, 129):
            original = ("aaé界😀İ🚃a\u0301" * 16)[:width]
            for position in (0, width // 2, width - 1):
                prefix = original[:position]
                suffix = original[position + 1:]
                cases = {
                    "insertion": prefix + "Ω" + original[position:],
                    "deletion": prefix + suffix,
                    "substitution": prefix + "Ω" + suffix,
                }
                for edit, edited in cases.items():
                    with self.subTest(width=width, position=position, edit=edit):
                        expected = _reference_edit_distance(original, edited)
                        self.assertEqual(levenshtein_distance(original, edited), expected)
                        self.assertEqual(levenshtein_distance(edited, original), expected)

    def test_shorter_argument_selects_the_path_at_128_and_129_characters(self):
        for width, uses_bit_vector in ((128, True), (129, False)):
            shorter = ("é界😀" * 43)[:width]
            longer = shorter + "Ω"
            for left, right in ((shorter, longer), (longer, shorter)):
                with self.subTest(width=width, first_length=len(left)):
                    with mock.patch.object(
                        entities,
                        "_bit_vector_edit_distance",
                        wraps=entities._bit_vector_edit_distance,
                    ) as bit_vector:
                        self.assertEqual(levenshtein_distance(left, right), 1)
                        if uses_bit_vector:
                            bit_vector.assert_called_once_with(longer, shorter)
                        else:
                            bit_vector.assert_not_called()


class TestSimilarity(unittest.TestCase):
    """Test prefix-biased similarity function."""

    def test_exact_match(self):
        self.assertEqual(similarity("Abdias", "Abdias"), 1.0)

    def test_similar_names(self):
        # Abdias vs Abdias J. — should be high similarity
        self.assertGreater(similarity("Abdias", "Abdias J."), 0.8)
        # With prefix boost, should be even higher
        self.assertGreater(similarity("Abdias", "Abdias Moya"), 0.7)

    def test_different_names(self):
        # Abdias vs Abdul — should be lower
        self.assertLess(similarity("Abdias", "Abdul"), 0.8)
        self.assertGreater(similarity("Abdias", "Abdul"), 0.3)  # Some prefix overlap

    def test_completely_different(self):
        self.assertLess(similarity("Abdias", "Zebra"), 0.3)

    def test_case_insensitive(self):
        self.assertEqual(similarity("ABDIAS", "abdias"), 1.0)

    def test_short_strings(self):
        self.assertEqual(similarity("A", "A"), 1.0)
        self.assertEqual(similarity("A", "B"), 0.0)

    def test_partial_prefix(self):
        # "Abd" should match "Abdias" reasonably
        self.assertGreater(similarity("Abd", "Abdias"), 0.5)


class TestRegexEntityExtraction(unittest.TestCase):
    """Test regex-based entity extraction."""

    def test_simple_name(self):
        result = extract_entities_regex("I met Abdias yesterday.")
        self.assertIn("Abdias", result)

    def test_multiple_names(self):
        result = extract_entities_regex("Abdias and Maya went to New York.")
        self.assertIn("Abdias", result)
        self.assertIn("Maya", result)
        self.assertIn("New York", result)

    def test_name_inside_quotes_still_extracts(self):
        # Quotes do not block \b, so a capitalized name inside them still
        # comes from the capitalized patterns.
        result = extract_entities_regex('She said "Hello World" to everyone.')
        self.assertIn("Hello World", result)

    def test_quoted_span_is_not_an_entity(self):
        # A quoted span is dialogue. Only the punctuation-bearing and
        # lowercase values were ever unique to the quote patterns, and they
        # are the ones that dodged the stop-word filter ('okay,' != 'okay').
        result = extract_entities_regex(
            "'Mira,' she said. 'The room is quiet now.'"
        )
        self.assertNotIn("Mira,", result)
        self.assertNotIn("The room is quiet now.", result)
        # The bare capitalized word is still a candidate; the fragment is not.
        self.assertIn("Mira", result)
        # Double quotes, and a value no capitalized pattern can reproduce, so
        # this one bites if the double-quote pattern ever comes back. The
        # comma is what let it dodge the stop-word filter before.
        self.assertNotIn(
            "okay, fine",
            extract_entities_regex('She whispered "okay, fine" and left.'),
        )

    def test_name_in_a_quoted_sentence_is_no_longer_swallowed(self):
        # The span used to be stored whole, and the substring post-filter then
        # dropped the name inside it for being part of a longer entity.
        result = extract_entities_regex("'Talia pauses.' Then she smiled.")
        self.assertIn("Talia", result)
        self.assertNotIn("Talia pauses.", result)

    def test_no_entities(self):
        result = extract_entities_regex("the quick brown fox jumps")
        # All lowercase, no entities expected
        self.assertEqual(len(result), 0)

    def test_at_mention(self):
        result = extract_entities_regex("Contact @abdias for help.")
        # @mentions capture the word after @, not the @ itself
        self.assertIn("abdias", result)

    def test_tagged_all_caps_is_kept(self):
        for text in ("contact @NASA", "contact #NASA", "@NASA called", "(#NASA)", "ask @NASA, please"):
            with self.subTest(text=text):
                self.assertEqual(extract_entities_regex(text), ["NASA"])

    def test_all_caps_tag_length_limit(self):
        for tag in ("@", "#"):
            with self.subTest(tag=tag):
                self.assertEqual(extract_entities_regex(tag + "A" * 30), ["A" * 30])
                self.assertEqual(extract_entities_regex(tag + "A" * 31), [])

    def test_untagged_all_caps_is_filtered(self):
        for text in ("contact NASA", "contact @ NASA"):
            with self.subTest(text=text):
                self.assertEqual(extract_entities_regex(text), [])

    def test_all_caps_tag_inside_a_word_is_filtered(self):
        for text in ("write to me@NASA.gov", "written in C#NET", "see x_#NASA", "room 5#NASA"):
            with self.subTest(text=text):
                self.assertNotIn("NASA", extract_entities_regex(text))
                self.assertNotIn("NET", extract_entities_regex(text))

    def test_several_all_caps_tags(self):
        for text, expected in (
            ("@NASA and #ESA", ["ESA", "NASA"]),
            ("@NASA and #NASA", ["NASA"]),
            ("@NASA and #NASAL", ["NASA", "NASAL"]),
            ("@NASA Ames", ["NASA Ames"]),
        ):
            with self.subTest(text=text):
                self.assertEqual(extract_entities_regex(text), expected)

    def test_all_caps_tags_accepted_as_a_trade_off(self):
        """Agreed on #1128: #TODO and hex colours are kept like any other tag."""
        self.assertEqual(extract_entities_regex("#TODO fix"), ["TODO"])
        self.assertEqual(extract_entities_regex("color #FFF"), ["FFF"])

    def test_hashtag(self):
        result = extract_entities_regex("This is #ImportantNews today.")
        # Hashtags capture the word after #, not the # itself
        self.assertIn("ImportantNews", result)

    def test_stop_words_filtered(self):
        result = extract_entities_regex("The Quick Brown Fox")
        # "The" is filtered as a stop word, and with the any-word-stopword filter,
        # "The Quick Brown Fox" is also dropped because "The" contaminates it.
        self.assertNotIn("The", result)
        self.assertNotIn("The Quick Brown Fox", result)
        self.assertIn("Quick", result)
        self.assertIn("Brown", result)
        self.assertIn("Fox", result)

    def test_mixed_content(self):
        result = extract_entities_regex(
            "Abdias said: 'The Mnemosyne project is #Awesome. "
            "Contact @support or visit New York.'"
        )
        self.assertIn("Abdias", result)
        # "The Mnemosyne" is dropped because "The" is a stopword contaminating the phrase
        self.assertNotIn("The Mnemosyne", result)
        self.assertIn("Awesome", result)  # from #Awesome
        self.assertIn("support", result)  # from @support
        self.assertIn("New York", result)


class TestPositionFilter(unittest.TestCase):
    """MNEMOSYNE_ENTITY_POSITION_FILTER: opt-in drop of single capitalized
    words capitalized by position rather than as names."""

    def _on(self):
        return mock.patch.dict(os.environ, {"MNEMOSYNE_ENTITY_POSITION_FILTER": "1"})

    def test_off_by_default_keeps_sentence_initial_subjects(self):
        # Positive control for the default: a fact that opens with its
        # subject keeps the name.
        with mock.patch.dict(os.environ):
            os.environ.pop("MNEMOSYNE_ENTITY_POSITION_FILTER", None)
            self.assertEqual(
                extract_entities_regex("Jane is an architect. Jane uses AutoCAD daily."),
                ["AutoCAD", "Jane"],
            )
            self.assertEqual(extract_entities_regex("Maya went home."), ["Maya"])

    def test_falsy_values_leave_it_off(self):
        for value in ("", "0", "false", "off", "no"):
            with mock.patch.dict(
                os.environ, {"MNEMOSYNE_ENTITY_POSITION_FILTER": value}
            ):
                self.assertEqual(extract_entities_regex("Maya went home."), ["Maya"])

    def test_truthy_values_turn_it_on(self):
        for value in ("1", "true", "YES", " on "):
            with mock.patch.dict(
                os.environ, {"MNEMOSYNE_ENTITY_POSITION_FILTER": value}
            ):
                self.assertEqual(extract_entities_regex("Maya went home."), [])

    def test_sentence_initial_word_is_dropped(self):
        with self._on():
            self.assertEqual(
                extract_entities_regex(
                    "Honestly we went out. Guess it works. Sounds good."
                ),
                [],
            )
            self.assertEqual(extract_entities_regex("I told Maya about it."), ["Maya"])
            # Multi-word names, @mentions and hashtags are untouched.
            self.assertEqual(extract_entities_regex("New York is loud."), ["New York"])
            self.assertEqual(
                extract_entities_regex("Ping @Maya about #Release."),
                ["Maya", "Release"],
            )

    def test_name_after_known_abbreviation_is_retained(self):
        """The opt-in rule must not treat a name prefix's dot as a sentence end."""
        cases = [
            ("I met Dr. Smith yesterday.", ["Dr", "Smith"]),
            ("I met Mr. Jones yesterday.", ["Jones", "Mr"]),
            ("I met Mrs. Patel yesterday.", ["Mrs", "Patel"]),
            ("I visited St. Louis yesterday.", ["Louis", "St"]),
            ("I met Prof. Weber yesterday.", ["Prof", "Weber"]),
            ("I met Ms. Chen yesterday.", ["Chen", "Ms"]),
            ("Dr. Smith arrived.", ["Smith"]),
            ("I met dr. Smith yesterday.", ["Smith"]),
            ("I met DR. Smith yesterday.", ["Smith"]),
            ("I met Dr.\tSmith yesterday.", ["Dr", "Smith"]),
        ]
        with self._on():
            for text, expected in cases:
                with self.subTest(text=text):
                    self.assertEqual(extract_entities_regex(text), expected)

    def test_abbreviation_exception_does_not_cross_sentence_boundaries(self):
        """An unknown word, newline or closing quote must keep the position drop."""
        cases = [
            ("I met Alex. Maya waved.", ["Alex"]),
            ("I met OtherDr. Maya waved.", ["OtherDr"]),
            ("I met Dr.. Maya waved.", ["Dr"]),
            ("I met Dr.J. Maya waved.", ["Dr"]),
            ("I met Dr.\nMaya waved.", ["Dr"]),
            ("I met Dr.\r\nMaya waved.", ["Dr"]),
            ("I met Dr. \nMaya waved.", ["Dr"]),
            ("The tag was 'Dr.' Maya waved.", ["Dr"]),
            ("I met Dr! Maya waved.", ["Dr"]),
            ("I met Dr? Maya waved.", ["Dr"]),
        ]
        with self._on():
            for text, expected in cases:
                with self.subTest(text=text):
                    self.assertEqual(extract_entities_regex(text), expected)

    def test_sentence_opening_name_is_lost(self):
        # The accepted cost: a single-word name that only ever opens a
        # sentence does not extract from that text.
        with self._on():
            self.assertEqual(extract_entities_regex("Maya went home."), [])
            self.assertEqual(
                extract_entities_regex("Maya went home. We all miss Maya."), ["Maya"]
            )

    def test_speaker_prefix_is_a_sentence_start(self):
        with self._on():
            self.assertEqual(extract_entities_regex("[USER] Guess I did that."), [])
            self.assertEqual(
                extract_entities_regex("[USER] I told Maya about it."), ["Maya"]
            )
            # A bracket closing mid-sentence is not a speaker prefix.
            self.assertEqual(
                extract_entities_regex("[USER] She said [note] Maya was late."),
                ["Maya"],
            )

    def test_closed_emphasis_span_is_a_sentence_start(self):
        with self._on():
            self.assertEqual(
                extract_entities_regex("*I smile.* Guess it works."), []
            )

    def test_contraction_stem_is_dropped(self):
        with self._on():
            self.assertEqual(extract_entities_regex("[ASSISTANT] Don't worry."), [])
            self.assertEqual(extract_entities_regex("and then Haven't we all."), [])
            # A possessive keeps its name.
            self.assertEqual(
                extract_entities_regex("I love Maya's cooking."), ["Maya"]
            )

    def test_quoted_phrase_accepts_horizontal_whitespace(self):
        """Extra spaces or tabs must not turn a quoted heading into a name."""
        cases = [
            'Read the "Guarded  canonical calls" section first.',
            'Read the "Guarded\tcanonical calls" section first.',
            'Read the “Guarded \t canonical calls” section first.',
        ]
        with self._on():
            for text in cases:
                with self.subTest(text=text):
                    self.assertEqual(extract_entities_regex(text), [])

    def test_curly_quoted_sentence_openers_match_straight_quotes(self):
        """Opening typographic quotes must not hide a sentence boundary."""
        cases = [
            '“Honestly, we went out.”',
            '‘Honestly, we went out.’',
            '[USER] “Honestly, I told Maya.”',
            '*I smile.* “Guess it works.”',
        ]
        expected = [[], [], ["Maya"], []]
        with self._on():
            for text, names in zip(cases, expected):
                with self.subTest(text=text):
                    self.assertEqual(extract_entities_regex(text), names)

    def test_quote_whitespace_changes_preserve_names_and_line_boundaries(self):
        """Quoted names, possessives and lists remain separate from headings."""
        cases = [
            ('I met “Maya” yesterday.', ["Maya"]),
            ('I filed “Maya’s notes” yesterday.', ["Maya"]),
            ('I met “Alice”, “Maya” and “Priya” yesterday.', ["Alice", "Maya", "Priya"]),
            ('I read "Maya\narrived today" twice.', ["Maya"]),
            ('I met “Maya,” yesterday.', ["Maya"]),
        ]
        with self._on():
            for text, expected in cases:
                with self.subTest(text=text):
                    self.assertEqual(extract_entities_regex(text), expected)

    def test_word_opening_a_quoted_phrase_is_dropped(self):
        with self._on():
            # Title case of a quoted heading.
            self.assertEqual(
                extract_entities_regex(
                    'Read the "Guarded canonical calls" section first.'
                ),
                [],
            )
            self.assertEqual(
                extract_entities_regex('the word "Python" appears twice.'),
                ["Python"],
            )
            # A quoted name alone, a quoted possessive and a quoted list keep
            # their names; a name later in the quote does too.
            self.assertEqual(
                extract_entities_regex(
                    "he named the boat 'Alice' and filed \"Maya's notes\" "
                    "under ['Bob', 'Priya']."
                ),
                ["Alice", "Bob", "Maya", "Priya"],
            )
            self.assertEqual(
                extract_entities_regex('The sign read "ask Maya first" twice.'),
                ["Maya"],
            )
            # Accepted cost: a name opening a quoted phrase is lost from
            # that text.
            self.assertEqual(
                extract_entities_regex('The sign read "Maya was here" twice.'), []
            )


class TestFindSimilarEntities(unittest.TestCase):
    """Test fuzzy entity matching against known entities."""

    def test_fuzzy_match_preserves_tie_order_after_unicode_lowercasing(self):
        names = ["I\u0307pet", "I\u0307pen", "i\u0307pek"]
        self.assertEqual(
            find_similar_entities("İpek", names, threshold=0.8),
            [("i\u0307pek", 1.0), ("I\u0307pet", 0.8), ("I\u0307pen", 0.8)],
        )

    def test_exact_match(self):
        known = ["Abdias", "Maya", "Mnemosyne"]
        result = find_similar_entities("Abdias", known, threshold=0.8)
        self.assertEqual(result, [("Abdias", 1.0)])

    def test_fuzzy_match(self):
        known = ["Abdias", "Maya", "Mnemosyne"]
        result = find_similar_entities("Abdias J.", known, threshold=0.8)
        self.assertIn(("Abdias", 0.8999999999999999), result)

    def test_no_match_below_threshold(self):
        known = ["Abdias", "Maya"]
        result = find_similar_entities("Zebra", known, threshold=0.8)
        self.assertEqual(len(result), 0)

    def test_multiple_matches(self):
        known = ["Abdias Moya", "Abdias J.", "Maya"]
        result = find_similar_entities("Abdias", known, threshold=0.7)
        # Should match both Abdias variants
        self.assertGreaterEqual(len(result), 1)

    def test_case_insensitive_match(self):
        known = ["Abdias"]
        result = find_similar_entities("ABDIAS", known, threshold=0.8)
        self.assertEqual(result, [("Abdias", 1.0)])


class TestStopWords(unittest.TestCase):
    """Test stop words set."""

    def test_common_stop_words_present(self):
        self.assertIn("the", ENTITY_EXTRACTION_STOP_WORDS)
        self.assertIn("and", ENTITY_EXTRACTION_STOP_WORDS)
        self.assertIn("for", ENTITY_EXTRACTION_STOP_WORDS)

    def test_case_insensitive(self):
        # Stop words are lowercase
        self.assertIn("The".lower(), ENTITY_EXTRACTION_STOP_WORDS)


class TestEdgeCases(unittest.TestCase):
    """Test edge cases and error handling."""

    def test_empty_string_extraction(self):
        result = extract_entities_regex("")
        self.assertEqual(len(result), 0)

    def test_whitespace_only(self):
        result = extract_entities_regex("   \n\t  ")
        self.assertEqual(len(result), 0)

    def test_similarity_with_empty(self):
        self.assertEqual(similarity("", ""), 1.0)
        # Empty vs non-empty: prefix match with length ratio 0.0 < 0.3 guard
        # returns 0.0 (an empty string is NOT 70% similar to any entity)
        self.assertEqual(similarity("abc", ""), 0.0)
        self.assertEqual(similarity("", "abc"), 0.0)

    def test_levenshtein_with_none(self):
        # Should handle None gracefully or raise TypeError
        with self.assertRaises((TypeError, AttributeError)):
            levenshtein_distance(None, "abc")


if __name__ == "__main__":
    unittest.main()

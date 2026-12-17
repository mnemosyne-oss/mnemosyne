#!/usr/bin/env python3
"""Tests for Temporal Parser module."""

import sys
import os
import unittest
import tempfile
from datetime import date, datetime

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("MNEMOSYNE_DATA_DIR", tempfile.mkdtemp())


class TestTemporalParser(unittest.TestCase):
    def test_extract_absolute_date(self):
        from mnemosyne.core.temporal_parser import extract_temporal
        result = extract_temporal("Meeting was on 2026-05-15")
        self.assertIsNotNone(result)
        self.assertEqual(result["event_date"], "2026-05-15")
        self.assertEqual(result["event_date_precision"], "day")

    def test_extract_relative_date(self):
        from mnemosyne.core.temporal_parser import extract_temporal
        result = extract_temporal("I had a meeting yesterday")
        self.assertIsNotNone(result)
        self.assertEqual(result["event_date_precision"], "day")

    def test_extract_day_reference(self):
        from mnemosyne.core.temporal_parser import extract_temporal
        result = extract_temporal("Discussed this last Monday")
        self.assertIsNotNone(result)
        self.assertEqual(result["event_date_precision"], "day")

    def test_extract_interval(self):
        from mnemosyne.core.temporal_parser import extract_temporal
        result = extract_temporal("We deployed 2 days ago")
        self.assertIsNotNone(result)
        self.assertEqual(result["event_date_precision"], "day")

    def test_extract_named_time(self):
        from mnemosyne.core.temporal_parser import extract_temporal
        result = extract_temporal("Had coffee this morning")
        self.assertIsNotNone(result)

    def test_vague_reference(self):
        from mnemosyne.core.temporal_parser import extract_temporal
        result = extract_temporal("recently updated the server")
        self.assertIsNotNone(result)

    def test_no_temporal_reference(self):
        from mnemosyne.core.temporal_parser import extract_temporal
        result = extract_temporal("The database password is hunter2")
        self.assertIsNotNone(result)
        self.assertIsNone(result.get("event_date"))

    def test_parse_nl_date_absolute(self):
        from mnemosyne.core.temporal_parser import parse_nl_date
        result = parse_nl_date("2026-05-15")
        self.assertIsNotNone(result)
        self.assertEqual(result[0].year, 2026)

    def test_parse_nl_date_relative(self):
        from mnemosyne.core.temporal_parser import parse_nl_date
        result = parse_nl_date("yesterday")
        self.assertIsNotNone(result)

    def test_parse_nl_date_invalid(self):
        from mnemosyne.core.temporal_parser import parse_nl_date
        result = parse_nl_date("not a date at all")
        self.assertIsNone(result)

    def test_extract_temporal_tags(self):
        from mnemosyne.core.temporal_parser import extract_temporal
        result = extract_temporal("Last Monday we discussed the API design")
        self.assertIsNotNone(result)
        self.assertIn("temporal_tags", result)
        self.assertGreater(len(result["temporal_tags"]), 0)

    def test_multi_date_extraction(self):
        from mnemosyne.core.temporal_parser import extract_temporal
        result = extract_temporal("Deployed v2 on 2026-01-15 and v3 yesterday")
        self.assertIsNotNone(result)


@pytest.mark.parametrize("text, expected", [
    ("02.09.2026", date(2026, 9, 2)),
    ("02.09.2026.", date(2026, 9, 2)),
    ("fixed on 02.09.2026.", date(2026, 9, 2)),
    ("fixed on 02.09.2026. Yesterday it broke", date(2026, 9, 2)),
    ("2026-05-20 then September 2026", date(2026, 5, 20)),
    ("2.9.2026", date(2026, 9, 2)),
    ("2 September 2026", date(2026, 9, 2)),
    ("2nd Sep 2026", date(2026, 9, 2)),
    ("2026/09/02", date(2026, 9, 2)),
    ("1st January 2026", date(2026, 1, 1)),
    ("3rd OCT 2026", date(2026, 10, 3)),
    ("4th Dec 2026", date(2026, 12, 4)),
    ("29.02.2024", date(2024, 2, 29)),
    ("29 February 2024", date(2024, 2, 29)),
    ("2024/02/29", date(2024, 2, 29)),
    ("30  November 2026", date(2026, 11, 30)),
    ("30 \t November 2026", date(2026, 11, 30)),
    ("30th  Nov 2026", date(2026, 11, 30)),
])
def test_parse_explicit_day_formats(text, expected):
    from mnemosyne.core.temporal_parser import parse_nl_date

    result = parse_nl_date(text, datetime(2027, 12, 3))
    assert result == (
        expected,
        "day",
        [expected.isoformat(), f"week-{expected.isocalendar()[1]}-{expected.year}",
         expected.strftime("%A").lower()],
    )


@pytest.mark.parametrize("text, expected", [
    ("September 2026", date(2026, 9, 1)),
    ("Sep 2026", date(2026, 9, 1)),
    ("MAY 2026", date(2026, 5, 1)),
    ("31  November 2026 then September 2026", date(2026, 9, 1)),
    ("31st \t November 2026 then Sep 2026", date(2026, 9, 1)),
    ("31  November 2026 then 29th \t February 2026 then Sep 2026", date(2026, 9, 1)),
    ("September 2026 then 31  November 2026", date(2026, 9, 1)),
    ("Sep 2026 then 29th  February 2026", date(2026, 9, 1)),
])
def test_parse_explicit_month_formats(text, expected):
    from mnemosyne.core.temporal_parser import parse_nl_date

    assert parse_nl_date(text, datetime(2027, 12, 3)) == (
        expected, "month", [f"{expected.year}-{expected.month:02d}"],
    )


@pytest.mark.parametrize("text", [
    "31.02.2026", "29.02.2026", "2026/13/40", "2026/02/29",
    "02.09.0000", "2026/00/02", "2 September 0000", "September 0000",
    "29 February 2026", "31 November 2026", "32 September 2026",
    "31st November 2026", "32nd September 2026", "33rd September 2026",
    "29th February 2026", "29. February 2026",
    "29.  February 2026", "29.   February 2026", "29.\tFebruary 2026",
    "29. \t February 2026",
])
def test_invalid_explicit_dates_fall_through(text):
    from mnemosyne.core.temporal_parser import parse_nl_date

    reference = datetime(2027, 12, 3)
    assert parse_nl_date(text, reference) is None
    assert parse_nl_date(f"{text}, today", reference) == parse_nl_date("today", reference)


@pytest.mark.parametrize("text", [
    "31  November 2026",
    "31   November 2026",
    "31\tNovember 2026",
    "31 \t November 2026",
    "31st  November 2026",
    "32nd \t Sep 2026",
    "33rd   September 2026",
    "29th\t\tFebruary 2026",
    "31  November 2026 then 29th \t February 2026",
])
def test_invalid_day_prefix_whitespace_falls_through(text):
    from mnemosyne.core.temporal_parser import extract_temporal

    reference = datetime(2027, 12, 3)
    assert extract_temporal(f"{text}, today", reference) == {
        "event_date": "2027-12-03",
        "event_date_precision": "day",
        "temporal_tags": ["2027-12-03", "friday"],
        "primary_signal": "2027-12-03",
    }
    assert extract_temporal(text, reference) == {
        "event_date": None,
        "event_date_precision": "unknown",
        "temporal_tags": [],
        "primary_signal": None,
    }


@pytest.mark.parametrize("text", [
    "v1.2.3.2026", "1.2.3.2026", "v1.2.2026-beta", "10.0.0.1",
    "build 1.2.2026.4", "build 1.2.2026.x", "102.09.2026", "02.09.20260", "02.09.26",
])
def test_dotted_non_dates_are_not_extracted(text):
    from mnemosyne.core.temporal_parser import extract_temporal

    result = extract_temporal(text, datetime(2027, 12, 3))
    assert result["event_date"] is None
    assert result["event_date_precision"] == "unknown"


@pytest.mark.parametrize("text, expected", [
    ("2026-05-20", date(2026, 5, 20)),
    ("May 20, 2026", date(2026, 5, 20)),
    ("May 20", date(2027, 5, 20)),
])
@pytest.mark.parametrize("prefix", [
    "", "02.09.2026 then ", "2 September 2026 then ",
    "2026/09/02 then ", "September 2026 then ",
])
def test_existing_absolute_dates_keep_precedence(text, expected, prefix):
    from mnemosyne.core.temporal_parser import parse_nl_date

    assert parse_nl_date(prefix + text, datetime(2027, 12, 3)) == (
        expected,
        "day",
        [expected.isoformat(), f"week-{expected.isocalendar()[1]}-{expected.year}",
         expected.strftime("%A").lower()],
    )


@pytest.mark.parametrize("text, tags", [
    ("September 2026, today", ["2026-09"]),
    ("September 2026, yesterday", ["2026-09"]),
    ("Sep 2026, today", ["2026-09"]),
    ("Sep 2026, yesterday", ["2026-09"]),
    ("today morning, September 2026", ["2026-09", "morning"]),
    ("yesterday morning, September 2026", ["2026-09", "morning"]),
    ("today morning, Sep 2026", ["2026-09", "morning"]),
    ("yesterday morning, Sep 2026", ["2026-09", "morning"]),
])
def test_explicit_month_keeps_precedence_over_relative_dates(text, tags):
    from mnemosyne.core.temporal_parser import extract_temporal

    assert extract_temporal(text, datetime(2027, 12, 3)) == {
        "event_date": "2026-09-01",
        "event_date_precision": "month",
        "temporal_tags": tags,
        "primary_signal": "2026-09",
    }


@pytest.mark.parametrize("text, expected_date, precision, tags", [
    ("fixed on 02.09.2026", "2026-09-02", "day",
     ["2026-09-02", "week-36-2026", "wednesday"]),
    ("02.09.2026.", "2026-09-02", "day",
     ["2026-09-02", "week-36-2026", "wednesday"]),
    ("fixed on 02.09.2026.", "2026-09-02", "day",
     ["2026-09-02", "week-36-2026", "wednesday"]),
    ("fixed on 02.09.2026. Yesterday it broke", "2026-09-02", "day",
     ["2026-09-02", "week-36-2026", "wednesday"]),
    ("fixed on 2.9.2026", "2026-09-02", "day",
     ["2026-09-02", "week-36-2026", "wednesday"]),
    ("fixed on 2 September 2026", "2026-09-02", "day",
     ["2026-09-02", "week-36-2026", "wednesday"]),
    ("fixed on 2nd Sep 2026", "2026-09-02", "day",
     ["2026-09-02", "week-36-2026", "wednesday"]),
    ("fixed on 2026/09/02", "2026-09-02", "day",
     ["2026-09-02", "week-36-2026", "wednesday"]),
    ("fixed in September 2026", "2026-09-01", "month", ["2026-09"]),
    ("Maintenance 31.2.2026, 11.6.2026, September 2026", "2026-09-01", "month",
     ["2026-09"]),
])
def test_extract_explicit_date_formats(text, expected_date, precision, tags):
    from mnemosyne.core.temporal_parser import extract_temporal

    assert extract_temporal(text, datetime(2027, 12, 3)) == {
        "event_date": expected_date,
        "event_date_precision": precision,
        "temporal_tags": tags,
        "primary_signal": tags[0],
    }


@pytest.mark.parametrize("text, event_date, precision, tags", [
    ("Release fixed on 02.09.2026", "2026-09-02", "day",
     ["2026-09-02", "week-36-2026", "wednesday"]),
    ("Release fixed on 2 September 2026", "2026-09-02", "day",
     ["2026-09-02", "week-36-2026", "wednesday"]),
    ("Release fixed on 2026/09/02", "2026-09-02", "day",
     ["2026-09-02", "week-36-2026", "wednesday"]),
    ("Release fixed in September 2026", "2026-09-01", "month", ["2026-09"]),
])
def test_remember_persists_explicit_date_formats(
    tmp_path, monkeypatch, text, event_date, precision, tags
):
    """remember() stores the exact date, precision and tags (literal expectations)."""
    import json
    import sqlite3

    import mnemosyne.core.beam as bm

    monkeypatch.setattr(bm._embeddings, "available", lambda: False)
    db_path = tmp_path / "memory.db"
    memory = bm.BeamMemory(session_id="temporal-persist", db_path=db_path)
    memory_id = memory.remember(text, source="user", extract_entities=False)
    memory.conn.close()

    # Reopen the database from disk to prove the values were committed.
    conn = sqlite3.connect(str(db_path))
    try:
        row = conn.execute(
            "SELECT event_date, event_date_precision, temporal_tags "
            "FROM working_memory WHERE id = ?",
            (memory_id,),
        ).fetchone()
    finally:
        conn.close()

    assert row is not None
    assert row[0] == event_date
    assert row[1] == precision
    assert json.loads(row[2]) == tags


@pytest.mark.parametrize("text, expected", [
    ("Installed pkg-10.5.2026-1 on the staging server", None),
    ("Installed pkg-10.5.2026-1 on 11.6.2026", date(2026, 6, 11)),
    ("Installed 10.5.2026 on the staging server", date(2026, 5, 10)),
    ("Installed pkg-10.5.2026 on staging", None),
    ("Installed 10.5.2026-rc1 on staging", None),
    ("Installed my-pkg-10.5.2026 on staging", None),
    ("Maintenance 10.5.2026-11.6.2026", date(2026, 5, 10)),
    ("Maintenance 10.5.2026-11 June 2026", date(2026, 5, 10)),
    ("Maintenance 10.5.2026-2026-06-11", date(2026, 5, 10)),
    ("Maintenance 10.5.2026-11/6/2026", date(2026, 5, 10)),
    ("Installed 10.5.2026-11.6.2026rc1 on 12.7.2026", date(2026, 7, 12)),
])
def test_dotted_date_embedded_in_package_token_is_skipped(text, expected):
    from mnemosyne.core.temporal_parser import extract_temporal, parse_nl_date

    reference = datetime(2027, 12, 3)
    result = parse_nl_date(text, reference)
    if expected is None:
        assert result is None
        assert extract_temporal(text, reference) == {
            "event_date": None,
            "event_date_precision": "unknown",
            "temporal_tags": [],
            "primary_signal": None,
        }
    else:
        assert result == (
            expected,
            "day",
            [expected.isoformat(), f"week-{expected.isocalendar()[1]}-{expected.year}",
             expected.strftime("%A").lower()],
        )


@pytest.mark.parametrize("text, event_date, precision", [
    ("Installed pkg-10.5.2026-1 on the staging server", None, "unknown"),
    ("Installed pkg-10.5.2026-1 on 11.6.2026", "2026-06-11", "day"),
    ("Installed 10.5.2026 on the staging server", "2026-05-10", "day"),
])
def test_remember_skips_dotted_date_embedded_in_package_token(
    tmp_path, monkeypatch, text, event_date, precision
):
    """remember() persists only the standalone dotted date, if any."""
    import sqlite3

    import mnemosyne.core.beam as bm

    monkeypatch.setattr(bm._embeddings, "available", lambda: False)
    db_path = tmp_path / "memory.db"
    memory = bm.BeamMemory(session_id="temporal-pkg-token", db_path=db_path)
    memory_id = memory.remember(text, source="user", extract_entities=False)
    memory.conn.close()

    # Reopen the database from disk to prove the values were committed.
    conn = sqlite3.connect(str(db_path))
    try:
        row = conn.execute(
            "SELECT event_date, event_date_precision "
            "FROM working_memory WHERE id = ?",
            (memory_id,),
        ).fetchone()
    finally:
        conn.close()

    assert row is not None
    assert row[0] == event_date
    assert row[1] == precision


@pytest.mark.parametrize("text, expected", [
    # A range anchored by a later ISO/slash date keeps its dotted first date,
    # even when an invalid dotted date comes earlier in the text.
    ("31.2.2026 and 10.5.2026-2026-06-11", date(2026, 5, 10)),
    ("31.2.2026 and 10.5.2026-11/6/2026", date(2026, 5, 10)),
    # Ranges whose second half uses the newer formats keep the first date.
    ("Maintenance 10.5.2026-2026/06/11", date(2026, 5, 10)),
    ("31.2.2026 and 10.5.2026-2026/06/11", date(2026, 5, 10)),
    ("Maintenance 10.5.2026-June 2026", date(2026, 5, 10)),
    ("31.2.2026 and 10.5.2026-June 2026", date(2026, 5, 10)),
    ("31.2.2026 and 10.5.2026-11 June 2026", date(2026, 5, 10)),
    ("31.2.2026 and 10.5.2026-11.June 2026", date(2026, 5, 10)),
    ("31.2.2026 and 10.5.2026-11th Jun 2026", date(2026, 5, 10)),
    # An ISO-anchored range wins over an earlier standalone dotted date,
    # as ISO dates win over dotted ones.
    ("9.4.2026 then 10.5.2026-2026-06-11", date(2026, 5, 10)),
    # A compound token stays a compound token.
    ("Installed pkg-10.5.2026-2026-06-11", date(2026, 6, 11)),
    # A suffixed fragment is no range end, so the standalone date wins.
    ("Installed 10.5.2026-2026/06/11rc1 on 12.7.2026", date(2026, 7, 12)),
    ("Installed 10.5.2026-2026-06-11rc1 on 12.7.2026", date(2026, 7, 12)),
    ("Installed 10.5.2026-11/6/2026rc1 on 12.7.2026", date(2026, 7, 12)),
])
def test_dotted_range_keeps_first_date(text, expected):
    from mnemosyne.core.temporal_parser import parse_nl_date

    assert parse_nl_date(text, datetime(2027, 12, 3)) == (
        expected,
        "day",
        [expected.isoformat(), f"week-{expected.isocalendar()[1]}-{expected.year}",
         expected.strftime("%A").lower()],
    )


@pytest.mark.parametrize("text, expected", [
    # An invalid second date ends no range, so it does not take precedence
    # over a later valid date of the same form.
    ("Draft 10.5.2026-2026-02-29; confirmed 2026-06-11", date(2026, 6, 11)),
    ("Draft 10.5.2026-2/30/2026; confirmed 6/11/2026", date(2026, 6, 11)),
    ("Draft 10.5.2026-13/13/2026; confirmed 6/11/2026", date(2026, 6, 11)),
    # The same text with a valid second date keeps the range's first date.
    ("Draft 10.5.2026-2026-03-01; confirmed 2026-06-11", date(2026, 5, 10)),
    ("Draft 10.5.2026-3/1/2026; confirmed 6/11/2026", date(2026, 5, 10)),
    # The dotted branch stops at the invalid 31.2.2026, so the YYYY/MM/DD
    # branch must look past the invalid range end to the later valid date.
    ("31.2.2026 and 10.5.2026-2026/02/29; confirmed 2026/06/11", date(2026, 6, 11)),
    ("31.2.2026 and 10.5.2026-2026/03/01; confirmed 2026/06/11", date(2026, 5, 10)),
])
def test_invalid_range_end_does_not_hide_later_date(text, expected):
    from mnemosyne.core.temporal_parser import parse_nl_date

    result = parse_nl_date(text, datetime(2027, 12, 3))
    assert result is not None
    assert result[0] == expected
    assert result[1] == "day"


@pytest.mark.parametrize("text, expected", [
    # An invalid range end in any form the dotted branch accepts as a
    # continuation does not hide a later valid date of another form.
    ("10.5.2026-2026-02-29; confirmed 11 June 2026", date(2026, 6, 11)),
    ("10.5.2026-2026/02/29; confirmed 11 June 2026", date(2026, 6, 11)),
    ("10.5.2026-2/30/2026; confirmed 11 June 2026", date(2026, 6, 11)),
    ("10.5.2026-30/2/2026; confirmed 11 June 2026", date(2026, 6, 11)),
    ("10.5.2026-31 February 2026; confirmed 2026/06/11", date(2026, 6, 11)),
    ("10.5.2026-31. February 2026; confirmed 2026/06/11", date(2026, 6, 11)),
    ("10.5.2026-31 Feb; confirmed 11 June 2026", date(2026, 6, 11)),
    ("10.5.2026-29.2.2026; confirmed 11 June 2026", date(2026, 6, 11)),
    ("10.5.2026-2026-02-29; confirmed 11.6.2026", date(2026, 6, 11)),
    ("10.5.2026-31.2.2026; confirmed 11.6.2026", date(2026, 6, 11)),
    ("10.5.2026-2/30/2026; confirmed 2026/06/11", date(2026, 6, 11)),
    # The same texts with a valid range end keep the range's first date.
    ("10.5.2026-2026-03-01; confirmed 11 June 2026", date(2026, 5, 10)),
    ("10.5.2026-2026/03/01; confirmed 11 June 2026", date(2026, 5, 10)),
    ("10.5.2026-3/1/2026; confirmed 11 June 2026", date(2026, 5, 10)),
    ("10.5.2026-30/3/2026; confirmed 11 June 2026", date(2026, 5, 10)),
    ("10.5.2026-31 March 2026; confirmed 2026/06/11", date(2026, 5, 10)),
    ("10.5.2026-31. March 2026; confirmed 2026/06/11", date(2026, 5, 10)),
    ("10.5.2026-31 Mar; confirmed 11 June 2026", date(2026, 5, 10)),
    ("10.5.2026-1.3.2026; confirmed 11 June 2026", date(2026, 5, 10)),
    ("10.5.2026-June 2026; confirmed 2026/07/11", date(2026, 5, 10)),
    ("10.5.2026-2026-03-01; confirmed 11.6.2026", date(2026, 5, 10)),
    # Without any other valid date, a range with an invalid end still yields
    # its first date, as before.
    ("10.5.2026-2026-02-29", date(2026, 5, 10)),
    ("10.5.2026-2026/02/29", date(2026, 5, 10)),
    ("10.5.2026-2/30/2026", date(2026, 5, 10)),
    ("10.5.2026-31 February 2026", date(2026, 5, 10)),
    ("10.5.2026-29.2.2026", date(2026, 5, 10)),
    ("10.5.2026-31 Feb and nothing else", date(2026, 5, 10)),
    # A relative date is no reason to drop the first date.
    ("10.5.2026-2026-02-29, noted today", date(2026, 5, 10)),
    # The fallback ranks below every absolute date, also an earlier one.
    ("11 June 2026, then 10.5.2026-2026-02-29", date(2026, 6, 11)),
])
def test_dotted_range_with_invalid_end_yields_to_later_date(text, expected):
    from mnemosyne.core.temporal_parser import parse_nl_date

    assert parse_nl_date(text, datetime(2027, 12, 3)) == (
        expected,
        "day",
        [expected.isoformat(), f"week-{expected.isocalendar()[1]}-{expected.year}",
         expected.strftime("%A").lower()],
    )


@pytest.mark.parametrize("text, expected", [
    # An invalid range end of the same form as the later valid date: the
    # YYYY/MM/DD and month-year scans go past it.
    ("10.5.2026-2026/02/29; confirmed 2026/06/11",
     (date(2026, 6, 11), "day")),
    ("10.5.2026-June 0000; confirmed July 2026", (date(2026, 7, 1), "month")),
    # Valid range ends keep the first date.
    ("10.5.2026-2026/03/01; confirmed 2026/06/11",
     (date(2026, 5, 10), "day")),
    ("10.5.2026-June 2026; confirmed July 2026", (date(2026, 5, 10), "day")),
    # Without another date, the first date is still the fallback.
    ("10.5.2026-June 0000", (date(2026, 5, 10), "day")),
])
def test_invalid_range_end_scan_continues_in_same_form(text, expected):
    from mnemosyne.core.temporal_parser import parse_nl_date

    result = parse_nl_date(text, datetime(2027, 12, 3))
    assert result is not None
    assert (result[0], result[1]) == expected


@pytest.mark.parametrize("text, reference, expected", [
    # A yearless "29 Feb" end takes the year of the range's first date, not
    # the reference year. 2028 is a leap year, 2027 is not.
    ("10.5.2028-29 Feb; confirmed 11 June 2028", datetime(2027, 12, 3),
     date(2028, 5, 10)),
    ("10.5.2027-29 Feb; confirmed 11 June 2027", datetime(2028, 12, 3),
     date(2027, 6, 11)),
    # Without another date the invalid end leaves the first date as fallback.
    ("10.5.2027-29 Feb", datetime(2028, 12, 3), date(2027, 5, 10)),
])
def test_yearless_range_end_uses_first_dates_year(text, reference, expected):
    from mnemosyne.core.temporal_parser import parse_nl_date

    assert parse_nl_date(text, reference) == (
        expected,
        "day",
        [expected.isoformat(), f"week-{expected.isocalendar()[1]}-{expected.year}",
         expected.strftime("%A").lower()],
    )


@pytest.mark.parametrize("text, expected", [
    ("2.September 2026", date(2026, 9, 2)),
    ("2. September 2026", date(2026, 9, 2)),
    ("am 2.Sep 2026 behoben", date(2026, 9, 2)),
    ("31 November 2026 then 2 September 2026", date(2026, 9, 2)),
    ("31st Nov 2026, 2nd Sep 2026", date(2026, 9, 2)),
])
def test_day_first_month_name_variants(text, expected):
    from mnemosyne.core.temporal_parser import parse_nl_date

    assert parse_nl_date(text, datetime(2027, 12, 3)) == (
        expected,
        "day",
        [expected.isoformat(), f"week-{expected.isocalendar()[1]}-{expected.year}",
         expected.strftime("%A").lower()],
    )


@pytest.mark.parametrize("text", ["31.November 2026", "29.Feb 2026"])
def test_invalid_dotted_day_without_space_falls_through(text):
    from mnemosyne.core.temporal_parser import parse_nl_date

    assert parse_nl_date(text, datetime(2027, 12, 3)) is None


@pytest.mark.parametrize("text, expected", [
    ("this may 2000 times", None),
    ("results may 2026 differ", None),
    ("costs mar 1500 EUR", None),
    ("May 2026", date(2026, 5, 1)),
    ("fixed in Mar 2026", date(2026, 3, 1)),
    ("this may 2000 times, Sep 2026", date(2026, 9, 1)),
])
def test_ambiguous_month_words_need_capital(text, expected):
    from mnemosyne.core.temporal_parser import parse_nl_date

    result = parse_nl_date(text, datetime(2027, 12, 3))
    if expected is None:
        assert result is None
    else:
        assert result == (expected, "month", [f"{expected.year}-{expected.month:02d}"])


@pytest.mark.parametrize("text, expected", [
    ("Installed pkg-2-10.5.2026 on staging", None),
    ("Installed my_pkg-1-2-10.5.2026 on staging", None),
    ("Installed pkg-2-10.5.2026 on 11.6.2026", date(2026, 6, 11)),
    ("Maintenance 9.4.2026-10.5.2026", date(2026, 4, 9)),
    ("Build 2-10.5.2026", date(2026, 5, 10)),
])
def test_dotted_date_in_multi_piece_compound_is_skipped(text, expected):
    from mnemosyne.core.temporal_parser import parse_nl_date

    result = parse_nl_date(text, datetime(2027, 12, 3))
    if expected is None:
        assert result is None
    else:
        assert result is not None and result[0] == expected and result[1] == "day"


@pytest.mark.parametrize("text, expected", [
    # Compound exclusion through the range helper, not only the dotted loop.
    ("Installed pkg-2-10.5.2026-2026-06-11", (date(2026, 6, 11), "day")),
    ("2-10.5.2026-2026-06-11", (date(2026, 5, 10), "day")),
    # Lowercase may/mar is no range end; capitalised or unambiguous is.
    ("Installed 10.5.2026-may 2026 differ on 12.7.2026", (date(2026, 7, 12), "day")),
    ("Installed 10.5.2026-mar 2026 build on 12.7.2026", (date(2026, 7, 12), "day")),
    ("Maintenance 10.5.2026-May 2026", (date(2026, 5, 10), "day")),
    ("Maintenance 10.5.2026-Mar 2026", (date(2026, 5, 10), "day")),
    ("Maintenance 10.5.2026-june 2026", (date(2026, 5, 10), "day")),
    # Unicode case expansion must not switch the capital check off.
    ("\u0130 results may 2026 differ", None),
    ("\u0130 costs mar 1500 EUR", None),
    ("\u0130 fixed in May 2026", (date(2026, 5, 1), "month")),
    ("\u0130 fixed in Mar 2026", (date(2026, 3, 1), "month")),
    # A non-ASCII letter in the compound prefix behaves like an ASCII one.
    ("Installed pkg\u0130-2-10.5.2026-June 2026", (date(2026, 6, 1), "month")),
    ("Installed pkgi-2-10.5.2026-June 2026", (date(2026, 6, 1), "month")),
    ("Installed pkg\u0130-2-10.5.2026-11 June 2026", (date(2026, 6, 11), "day")),
    ("Installed pkgi-2-10.5.2026-11 June 2026", (date(2026, 6, 11), "day")),
    # A Unicode case-folding look-alike of "sep" is no month.
    ("\u017fep 2026", None),
    # Look-alikes ("\u017fep" with long s, "Apr\u0131l" with dotless i) are no
    # range end and no date; the ASCII spellings are.
    ("31.2.2026 and 10.5.2026-11 \u017fep 2026", None),
    ("31.2.2026 and 10.5.2026-11 Sep 2026", (date(2026, 5, 10), "day")),
    ("31.2.2026 and 10.5.2026-11 Apr\u0131l 2026", None),
    ("31.2.2026 and 10.5.2026-11 April 2026", (date(2026, 5, 10), "day")),
    ("Installed 10.5.2026-\u017fep 2026 on 12.7.2026", (date(2026, 7, 12), "day")),
    ("Installed 10.5.2026-Sep 2026 on 12.7.2026", (date(2026, 5, 10), "day")),
    ("Installed 10.5.2026-Apr\u0131l 2026 on 12.7.2026", (date(2026, 7, 12), "day")),
    ("Installed 10.5.2026-April 2026 on 12.7.2026", (date(2026, 5, 10), "day")),
    # Day-first continuations without an invalid dotted prefix: the dotted
    # scan reaches the continuation check, guarding _MONTH_NAMES_RE's ASCII
    # scope independently of the invalid-prefix cases above.
    ("Installed 10.5.2026-11 \u017fep 2026 on 12.7.2026", (date(2026, 7, 12), "day")),
    ("Installed 10.5.2026-11.\u017fep 2026 on 12.7.2026", (date(2026, 7, 12), "day")),
    ("Installed 10.5.2026-11 Apr\u0131l 2026 on 12.7.2026", (date(2026, 7, 12), "day")),
    ("Installed 10.5.2026-11 Sep 2026 on 12.7.2026", (date(2026, 5, 10), "day")),
    ("Installed 10.5.2026-11.Sep 2026 on 12.7.2026", (date(2026, 5, 10), "day")),
    ("Installed 10.5.2026-11 April 2026 on 12.7.2026", (date(2026, 5, 10), "day")),
    ("Apr\u0131l 2026", None),
    ("2 Apr\u0131l 2026", None),
    ("2 April 2026", (date(2026, 4, 2), "day")),
])
def test_range_helper_case_and_compound_handling(text, expected):
    from mnemosyne.core.temporal_parser import parse_nl_date

    result = parse_nl_date(text, datetime(2027, 12, 3))
    if expected is None:
        assert result is None
    else:
        assert result is not None and (result[0], result[1]) == expected


if __name__ == "__main__":
    unittest.main()


@pytest.mark.parametrize("digits", [63, 64, 65, 200])
@pytest.mark.parametrize("suffix", ["", "-2026-06-11", "-2026/06/11", "-11 June 2026"])
def test_long_compound_token_is_not_a_date(digits, suffix):
    """A letter at the start of a long hyphenated token still marks a compound.

    The backward scan is bounded; a token that runs past the bound is treated
    as a compound rather than as letter-free, so its dotted fragment never
    becomes a date or a range's first date.
    """
    from mnemosyne.core.temporal_parser import parse_nl_date

    text = "pkg" + "0" * digits + "-10.5.2026" + suffix
    result = parse_nl_date(text, datetime(2027, 12, 3))
    if suffix:
        # The continuation is a date of its own, not a range end.
        assert result is not None and result[0] == date(2026, 6, 11)
    else:
        assert result is None


@pytest.mark.parametrize("text, expected", [
    # A letter-free token of exactly the scan bound, after whitespace, is no
    # compound: the dotted date counts, also as a range's first date.
    ("v " + "1" * 64 + "-10.5.2026", date(2026, 5, 10)),
    ("v " + "1" * 64 + "-10.5.2026-2026-06-11", date(2026, 5, 10)),
    # A longer one is treated as a compound; a continuation is then a date
    # of its own.
    ("v " + "1" * 65 + "-10.5.2026", None),
    ("v " + "1" * 65 + "-10.5.2026-2026-06-11", date(2026, 6, 11)),
    # The same at the start of the text, where the scan ends at the text's
    # start (64 digits) or at the bound on its first character (65 digits).
    ("1" * 64 + "-10.5.2026", date(2026, 5, 10)),
    ("1" * 64 + "-10.5.2026-2026-06-11", date(2026, 5, 10)),
    ("1" * 65 + "-10.5.2026", None),
    ("1" * 65 + "-10.5.2026-2026-06-11", date(2026, 6, 11)),
])
def test_scan_bound_for_letter_free_token(text, expected):
    from mnemosyne.core.temporal_parser import parse_nl_date

    result = parse_nl_date(text, datetime(2027, 12, 3))
    if expected is None:
        assert result is None
    else:
        assert result is not None and result[0] == expected

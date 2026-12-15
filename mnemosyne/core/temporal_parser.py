"""
Natural Language Temporal Parser for Mnemosyne
===============================================
Extracts temporal references from natural language text and resolves
them to concrete dates. Supports:

- Absolute dates: "May 20, 2026", "2026-05-20", "20/05/2026",
  "02.09.2026" / "2.9.2026" (day-first), "2 September 2026" / "2nd Sep 2026",
  "2026/09/02", "September 2026" (month precision)
- Relative dates: "today", "yesterday", "tomorrow"
- Day references: "last Monday", "this Monday", "next Monday"
- Week/month/year: "this week", "last month", "next year"
- Intervals: "2 days ago", "in 3 weeks"
- Named times: "morning", "afternoon", "evening"
- Vague: "recently", "lately", "a while ago"

Port of memory system's temporal-extraction.mjs to Python.

Usage:
    from mnemosyne.core.temporal_parser import extract_temporal, parse_nl_date
    
    result = extract_temporal("I met with Denis last Monday morning")
    # Returns: {
    #     "event_date": "2026-05-18",
    #     "event_date_precision": "day",
    #     "temporal_tags": ["monday", "2026-05-18", "week-21-2026", "morning"],
    # }
"""

import re
from datetime import datetime, timedelta, date
from typing import Optional, Dict, List, Tuple


# Day name → weekday number (Monday=0, Sunday=6 per Python)
DAY_MAP = {
    "monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3,
    "friday": 4, "saturday": 5, "sunday": 6,
    "mon": 0, "tue": 1, "wed": 2, "thu": 3, "fri": 4, "sat": 5, "sun": 6,
}

MONTH_MAP = {
    "january": 1, "february": 2, "march": 3, "april": 4,
    "may": 5, "june": 6, "july": 7, "august": 8,
    "september": 9, "october": 10, "november": 11, "december": 12,
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}

NAMED_TIMES = {
    "morning": (6, 12),
    "afternoon": (12, 17),
    "evening": (17, 21),
    "night": (21, 6),
    "midnight": (0, 1),
    "noon": (12, 13),
    "dawn": (5, 7),
    "dusk": (18, 21),
}


def _resolve_relative_day(
    reference: datetime,
    day_name: str,
    qualifier: str = "this",  # this, last, next
) -> date:
    """
    Resolve a day name reference to an actual date.
    
    Args:
        reference: Reference datetime
        day_name: Day name (e.g., "monday")
        qualifier: "this", "last", or "next"
        
    Returns:
        Resolved date
    """
    target_wd = DAY_MAP.get(day_name.lower())
    if target_wd is None:
        return reference.date()
    
    current_wd = reference.weekday()
    
    if qualifier == "this":
        # This Monday = most recent past or current Monday if today
        diff = (current_wd - target_wd) % 7
        if diff == 0:
            return reference.date()  # Today is the target day
        return (reference - timedelta(days=diff)).date()
    
    elif qualifier == "last":
        # Last Monday = Monday of the PREVIOUS week
        # Formula: days_since_last = ((current_wd - target_wd + 7) % 7) + 7
        # From Monday: 0+7=7 days. From Tuesday: 1+7=8 days. From Sunday: 6+7=13 days.
        diff = ((current_wd - target_wd + 7) % 7) + 7
        return (reference - timedelta(days=diff)).date()
    
    elif qualifier == "next":
        # Next Monday = the upcoming Monday
        diff = (target_wd - current_wd) % 7
        if diff == 0:
            diff = 7  # "Next Monday" when today is Monday = 7 days from now
        return (reference + timedelta(days=diff)).date()
    
    return reference.date()


# Month names are matched with ASCII-only case folding ("(?a:...)"): under
# re.IGNORECASE, Unicode folding would also accept look-alikes such as "ſep"
# (long s) or "Aprıl" (dotless i), which are no month names.
_MONTH_NAMES_RE = (
    r"(?a:january|february|march|april|may|june|july|august|"
    r"september|october|november|december|"
    r"jan|feb|mar|apr|jun|jul|aug|sep|oct|nov|dec)"
)

# Month names for the month-only form ("June 2026"). The ambiguous words
# "may" and "mar" count only with a capital M, as in the month-only branch of
# parse_nl_date; "march" is unambiguous and listed before "Mar".
_MONTH_ONLY_NAMES_RE = (
    r"(?a:january|february|march|(?-i:M)(?:ay|ar)|april|june|july|august|"
    r"september|october|november|december|"
    r"jan|feb|apr|jun|jul|aug|sep|oct|nov|dec)"
)

# What may follow the '-' after a dotted date for the pair to count as a
# date range (so the range's first date is kept): every absolute form the
# parser accepts as a range's second date. That is a full dotted date, an
# ISO date, a slash date, a YYYY/MM/DD date, a day-first month-name date
# ("11 June", "11. June", "11.June") or a month-precision date
# ("June 2026"). The dotted form carries the same trailing guards as the
# dotted-date search itself, and the other numeric forms the same trailing
# word boundary as their own parsers, so "11.6.2026rc1" or "2026/06/11rc1"
# does not count as a range continuation. The named groups let
# _range_continuation_is_valid check the date itself; a day-first month
# name may carry a year ("11 June 2026") or not ("11 June").
_RANGE_CONTINUATION_RE = re.compile(
    r"(?:(?P<dot_d>\d{1,2})\.(?P<dot_m>\d{1,2})\.(?P<dot_y>\d{4})(?!\w)(?!\.\w)"
    r"|(?P<iso_y>\d{4})-(?P<iso_m>\d{2})-(?P<iso_d>\d{2})\b"
    r"|(?P<ymd_y>\d{4})/(?P<ymd_m>\d{2})/(?P<ymd_d>\d{2})\b"
    r"|(?P<sl_a>\d{1,2})/(?P<sl_b>\d{1,2})/(?P<sl_y>\d{2,4})\b"
    r"|(?P<dm_d>\d{1,2})(?:(?:st|nd|rd|th)?\s+|\.\s*)"
    r"(?P<dm_m>" + _MONTH_NAMES_RE + r")\b(?:\s+(?P<dm_y>\d{4})\b)?"
    r"|(?P<my_m>" + _MONTH_ONLY_NAMES_RE + r")\s+(?P<my_y>\d{4})\b)",
    re.IGNORECASE,
)


def _range_continuation_is_valid(m: "re.Match[str]", first_year: int) -> bool:
    """Whether a _RANGE_CONTINUATION_RE match is a valid calendar date.

    Each form is read as its own branch of parse_nl_date reads it (the slash
    form with the same day-first heuristic). A day-first month name without
    a year ("31 Feb") takes the year of the range's first date.
    """
    try:
        if m.group("dot_d"):
            date(int(m.group("dot_y")), int(m.group("dot_m")), int(m.group("dot_d")))
        elif m.group("iso_y"):
            date(int(m.group("iso_y")), int(m.group("iso_m")), int(m.group("iso_d")))
        elif m.group("ymd_y"):
            date(int(m.group("ymd_y")), int(m.group("ymd_m")), int(m.group("ymd_d")))
        elif m.group("sl_a"):
            a, b, y = int(m.group("sl_a")), int(m.group("sl_b")), int(m.group("sl_y"))
            if y < 100:
                y += 2000
            if a > 12:
                date(y, b, a)
            else:
                date(y, a, b)
        elif m.group("dm_d"):
            month = MONTH_MAP.get(m.group("dm_m").lower())
            if month is None:
                return False
            year = int(m.group("dm_y")) if m.group("dm_y") else first_year
            date(year, month, int(m.group("dm_d")))
        else:
            month = MONTH_MAP.get(m.group("my_m").lower())
            if month is None:
                return False
            date(int(m.group("my_y")), month, 1)
    except ValueError:
        return False
    return True


def _day_result(d: date) -> Tuple[date, str, List[str]]:
    """The (date, "day", tags) result every day-precision branch returns."""
    week_num = d.isocalendar()[1]
    return (
        d,
        "day",
        [d.strftime("%Y-%m-%d"), f"week-{week_num}-{d.year}", d.strftime("%A").lower()],
    )


# Month names that are also common English words; see the month-only branch.
_AMBIGUOUS_MONTH_WORDS = frozenset({"may", "mar"})

# How far back _hyphen_token_has_letter looks: enough for any realistic
# package or build name, while keeping each check bounded on long input.
_HYPHEN_TOKEN_SCAN_LIMIT = 64


def _hyphen_token_has_letter(text: str, dash_index: int) -> bool:
    """Whether the hyphen-joined token before text[dash_index] (a '-') has a letter.

    Scans back over word characters (letter/digit/'_') and '-', so every
    piece of a compound such as "pkg-2-" is seen, stopping at '.' or
    whitespace. A date range's second date ("10.5.2026-11.6.2026") meets the
    first date's '.' after only digits, so it does not count as a compound.
    The scan covers at most _HYPHEN_TOKEN_SCAN_LIMIT characters. A token
    that runs past that bound counts as having a letter: its start was not
    seen, and no date range has that long a letter-free piece before a date.
    """
    i = dash_index - 1
    stop = max(-1, dash_index - 1 - _HYPHEN_TOKEN_SCAN_LIMIT)
    while i > stop and (text[i] in "_-" or text[i].isalnum()):
        if text[i].isalpha():
            return True
        i -= 1
    # Bound reached inside the token: treat it as a compound.
    return i == stop and stop >= 0 and (text[i] in "_-" or text[i].isalnum())


def _dotted_range_start(text: str, start: int) -> Optional[date]:
    """The first date of a dotted-date range that the match at `start` ends.

    Returns the dotted date when a valid standalone dotted date sits
    immediately before `start`, joined by '-': that dotted date is the
    range's first date and is returned in place of this continuation,
    mirroring the dotted branch's right-hand range exception. Returning
    the date itself (rather than deferring to the dotted branch) keeps the
    range's first date even when the dotted branch stops early on an
    invalid dotted date elsewhere in the text. Returns None otherwise.
    Only a short window before `start` is examined: a dotted date plus
    its '-' is at most 11 characters.
    """
    if start < 2 or text[start - 1] != "-":
        return None
    window_start = max(0, start - 12)
    m = re.search(
        r"(?<![\w.])(\d{1,2})\.(\d{1,2})\.(\d{4})(?!\w)(?!\.\w)-\Z",
        text[window_start:start],
    )
    if not m:
        return None
    try:
        first = date(int(m.group(3)), int(m.group(2)), int(m.group(1)))
    except ValueError:
        return None  # Invalid dotted date: not a range start
    dotted_start = window_start + m.start()
    # An embedded dotted fragment (letter in the hyphen-joined token before
    # its own preceding '-') is part of a compound token, not a range start.
    if (
        dotted_start > 0
        and text[dotted_start - 1] == "-"
        and _hyphen_token_has_letter(text, dotted_start - 1)
    ):
        return None
    return first


def parse_nl_date(
    text: str,
    reference: datetime = None,
) -> Optional[Tuple[date, str, List[str]]]:
    """
    Parse a natural language date expression and return (date, precision, tags).
    
    Args:
        text: Natural language text to parse
        reference: Reference datetime (default: now)
        
    Returns:
        (event_date, precision, temporal_tags) or None if no date found
    """
    if reference is None:
        reference = datetime.now()
    
    text_lower = text.lower().strip()
    
    # ---- Absolute dates ----
    # ISO format: 2026-05-20
    for m in re.finditer(r'\b(\d{4})-(\d{2})-(\d{2})\b', text):
        range_start = _dotted_range_start(text, m.start())
        try:
            d = date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        except ValueError:
            if range_start is not None:
                # Invalid second date of a dotted range ("10.5.2026-2026-02-29"):
                # skip it so a later valid date still counts.
                continue
            break  # Invalid date like 2026-02-29: fall through
        # A valid range's second date following a dotted first date
        # ("10.5.2026-2026-06-11"): return the range's first date instead.
        if range_start is not None:
            return _day_result(range_start)
        return _day_result(d)
    
    # US/EU format: 05/20/2026 or 20/05/2026
    for m in re.finditer(r'\b(\d{1,2})/(\d{1,2})/(\d{2,4})\b', text):
        range_start = _dotted_range_start(text, m.start())
        try:
            a, b, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
            if y < 100:
                y += 2000
            # Heuristic: if first number > 12, it's day/month/year (EU)
            if a > 12:
                d = date(y, b, a)
            else:
                d = date(y, a, b)
        except ValueError:
            if range_start is not None:
                # Invalid second date of a dotted range ("10.5.2026-2/30/2026"):
                # skip it so a later valid date still counts.
                continue
            break  # Invalid date: fall through
        # Valid range continuation of a dotted first date
        # ("10.5.2026-11/6/2026"): return the range's first date instead.
        if range_start is not None:
            return _day_result(range_start)
        return _day_result(d)
    
    # Named month + day: "May 20, 2026" or "May 20"
    m = re.search(
        r'\b(january|february|march|april|may|june|july|august|'
        r'september|october|november|december|'
        r'jan|feb|mar|apr|jun|jul|aug|sep|oct|nov|dec)\s+(\d{1,2})(?:st|nd|rd|th)?'
        r'(?:,?\s*(\d{4}))?\b',
        text_lower
    )
    if m:
        try:
            month = MONTH_MAP.get(m.group(1), 1)
            day_num = int(m.group(2))
            year = int(m.group(3)) if m.group(3) else reference.year
            d = date(year, month, day_num)
            week_num = d.isocalendar()[1]
            return (
                d,
                "day",
                [d.strftime("%Y-%m-%d"), f"week-{week_num}-{d.year}", d.strftime("%A").lower()]
            )
        except ValueError:
            pass  # Invalid date like Feb 30, fall through
    
    # A dotted range whose second date is invalid ("10.5.2026-2026-02-29")
    # is kept only as a last resort: any later valid absolute date wins, and
    # without one the range's first date is returned as before.
    invalid_range_first: Optional[date] = None
    invalid_range_end_at = -1
    for m in re.finditer(r'(?<![\w.])(\d{1,2})\.(\d{1,2})\.(\d{4})(?!\w)(?!\.\w)', text):
        if m.start() == invalid_range_end_at:
            continue  # The invalid dotted second date of the range just seen
        # Skip a dotted fragment embedded in a hyphenated compound token
        # (e.g. the version in "pkg-10.5.2026-1"): it is part of that token,
        # not a standalone date. A trailing sentence period is fine.
        # Left: '-' immediately before, with a letter anywhere in the
        # hyphen-joined token before that '-' (e.g. "pkg" in
        # "pkg-10.5.2026" or "pkg-2-10.5.2026"). The scan stops at '.' or
        # whitespace and is bounded. A date range's second date
        # ("10.5.2026-11.6.2026") reaches the first date's '.' after only
        # digits, so it is kept.
        if m.start() > 0 and text[m.start() - 1] == "-":
            if _hyphen_token_has_letter(text, m.start() - 1):
                continue
        # Right: '-' + word/digit immediately after, unless what follows
        # the '-' starts another date (any supported form: a range's
        # first date is kept). The dotted form requires the usual
        # trailing guards, so "11.6.2026rc1" is a version token, kept out.
        continuation = None
        if (
            m.end() + 1 < len(text)
            and text[m.end()] == "-"
            and (text[m.end() + 1].isalnum() or text[m.end() + 1] == "_")
        ):
            continuation = _RANGE_CONTINUATION_RE.match(text, m.end() + 1)
            if continuation is None:
                continue
        try:
            d = date(int(m.group(3)), int(m.group(2)), int(m.group(1)))
        except ValueError:
            break  # Invalid first candidate: stop, fall through to later branches
        if continuation is not None and not _range_continuation_is_valid(
            continuation, d.year
        ):
            # Invalid second date: no range. Look on for a valid date and
            # fall back to this first date only if none follows.
            if invalid_range_first is None:
                invalid_range_first = d
            invalid_range_end_at = continuation.start()
            continue
        week_num = d.isocalendar()[1]
        return (
            d,
            "day",
            [d.strftime("%Y-%m-%d"), f"week-{week_num}-{d.year}", d.strftime("%A").lower()]
        )

    # The month-name branches below match the original text case-insensitively
    # (ASCII folding only, see _MONTH_NAMES_RE) rather than text_lower: lowercasing can change the length ("İ" becomes
    # "i" plus a combining dot), so positions in text_lower would not line up
    # with the original. Range and compound checks and the "May" capital
    # check therefore all see the original characters.
    text_stripped = text.strip()

    # Day-first month name: "2 September 2026", "2nd Sep 2026", and the
    # German-style dotted day "2. September 2026" / "2.September 2026".
    day_first_matches = list(re.finditer(
        r'\b(\d{1,2})(?:(?:st|nd|rd|th)?\s+|\.\s*)'
        r'((?a:january|february|march|april|may|june|july|august|'
        r'september|october|november|december|'
        r'jan|feb|mar|apr|jun|jul|aug|sep|oct|nov|dec))\s+(\d{4})\b',
        text_stripped,
        re.IGNORECASE,
    ))
    for m in day_first_matches:
        # Validate the month name before anything is returned, including a
        # range start (the regex is ASCII-folded, so this is a safety net).
        month = MONTH_MAP.get(m.group(2).lower())
        if month is None:
            continue
        try:
            d = date(int(m.group(3)), month, int(m.group(1)))
        except ValueError:
            continue  # Impossible day like "31 November": try the next one
        # Only a valid second date makes a range; return its first date.
        range_start = _dotted_range_start(text_stripped, m.start())
        if range_start is not None:
            return _day_result(range_start)
        return _day_result(d)

    for m in re.finditer(r'\b(\d{4})/(\d{2})/(\d{2})\b', text):
        range_start = _dotted_range_start(text, m.start())
        try:
            d = date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        except ValueError:
            if range_start is not None:
                # Invalid second date of a dotted range ("10.5.2026-2026/02/29"):
                # skip it so a later valid date still counts.
                continue
            break  # Invalid date: fall through
        # Only a valid second date makes a range; return its first date.
        if range_start is not None:
            return _day_result(range_start)
        return _day_result(d)

    # "29. February 2026" is a dotted day; lookbehinds cannot cover variable
    # whitespace, so record where each digit-dot-whitespace run ends instead.
    dotted_day_ends = {m.end() for m in re.finditer(r'\d\.\s+', text_stripped)}
    day_span_idx = 0
    for m in re.finditer(
        r'(?<!\d\s)(?<!\d(?:st|nd|rd|th)\s)'
        r'\b((?a:january|february|march|april|may|june|july|august|'
        r'september|october|november|december|'
        r'jan|feb|mar|apr|jun|jul|aug|sep|oct|nov|dec))\s+(\d{4})\b',
        text_stripped,
        re.IGNORECASE,
    ):
        # Both match lists are ordered by start; advance past day spans that end
        # at or before this month so the scan stays linear.
        while (
            day_span_idx < len(day_first_matches)
            and day_first_matches[day_span_idx].end() <= m.start()
        ):
            day_span_idx += 1
        if m.start() in dotted_day_ends:
            continue
        if (
            day_span_idx < len(day_first_matches)
            and day_first_matches[day_span_idx].start() <= m.start()
        ):
            continue
        month_name = m.group(1).lower()
        # "may" and "mar" are also ordinary words ("results may 2000 ..."):
        # as a bare month they need a capital letter.
        if month_name in _AMBIGUOUS_MONTH_WORDS and not m.group(1)[0].isupper():
            continue
        month = MONTH_MAP.get(month_name)
        if month is None:
            continue  # Not a known month name (safety net)
        range_start = _dotted_range_start(text_stripped, m.start())
        try:
            d = date(int(m.group(2)), month, 1)
        except ValueError:
            if range_start is not None:
                # Invalid second date of a dotted range ("10.5.2026-June 0000"):
                # skip it so a later valid date still counts.
                continue
            break
        # Only a valid second date makes a range; return its first date.
        if range_start is not None:
            return _day_result(range_start)
        return (d, "month", [f"{d.year}-{d.month:02d}"])

    # No other absolute date: a dotted range with an invalid second date
    # still yields its first date.
    if invalid_range_first is not None:
        return _day_result(invalid_range_first)

    # ---- Relative dates ----
    if re.search(r'\btoday\b', text_lower):
        d = reference.date()
        return (d, "day", [str(d), d.strftime("%A").lower()])
    
    if re.search(r'\byesterday\b', text_lower):
        d = (reference - timedelta(days=1)).date()
        return (d, "day", [str(d), d.strftime("%A").lower(), "yesterday"])
    
    if re.search(r'\btomorrow\b', text_lower):
        d = (reference + timedelta(days=1)).date()
        return (d, "day", [str(d), d.strftime("%A").lower(), "tomorrow"])
    
    if re.search(r'\bday before yesterday\b', text_lower) or re.search(r'\bday\s+before\s+yesterday\b', text_lower):
        d = (reference - timedelta(days=2)).date()
        return (d, "day", [str(d)])
    
    # ---- Day references: "last Monday", "this Monday", "next Monday" ----
    m = re.search(
        r'\b(last|this|next)\s+(monday|tuesday|wednesday|thursday|friday|saturday|sunday|mon|tue|wed|thu|fri|sat|sun)\b',
        text_lower
    )
    if m:
        qualifier = m.group(1)
        day_name = m.group(2)
        d = _resolve_relative_day(reference, day_name, qualifier)
        week_num = d.isocalendar()[1]
        return (
            d,
            "day",
            [str(d), f"week-{week_num}-{d.year}", day_name, qualifier]
        )
    
    # Bare day name: "on Monday"
    m = re.search(
        r'\b(on\s+)?(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b',
        text_lower
    )
    if m:
        day_name = m.group(2)
        d = _resolve_relative_day(reference, day_name, "this")
        week_num = d.isocalendar()[1]
        return (
            d,
            "day",
            [str(d), f"week-{week_num}-{d.year}", day_name]
        )
    
    # ---- Week/Month/Year references ----
    # "this week", "last month", "next year"
    m = re.search(
        r'\b(this|last|next)\s+(week|month|year)\b',
        text_lower
    )
    if m:
        qualifier = m.group(1)
        unit = m.group(2)
        
        if qualifier == "this":
            if unit == "week":
                d = reference.date()
                return (d, "week", [f"week-{d.isocalendar()[1]}-{d.year}", "this-week"])
            elif unit == "month":
                d = reference.date()
                return (d, "month", [f"{d.year}-{d.month:02d}", "this-month"])
            elif unit == "year":
                d = reference.date()
                return (d, "year", [str(d.year), "this-year"])
        
        elif qualifier == "last":
            if unit == "week":
                d = (reference - timedelta(weeks=1)).date()
                return (d, "week", [f"week-{d.isocalendar()[1]}-{d.year}", "last-week"])
            elif unit == "month":
                # Last month
                if reference.month == 1:
                    d = date(reference.year - 1, 12, 1)
                else:
                    d = date(reference.year, reference.month - 1, 1)
                return (d, "month", [f"{d.year}-{d.month:02d}", "last-month"])
            elif unit == "year":
                d = date(reference.year - 1, 1, 1)
                return (d, "year", [str(d.year), "last-year"])
        
        elif qualifier == "next":
            if unit == "week":
                d = (reference + timedelta(weeks=1)).date()
                return (d, "week", [f"week-{d.isocalendar()[1]}-{d.year}", "next-week"])
            elif unit == "month":
                if reference.month == 12:
                    d = date(reference.year + 1, 1, 1)
                else:
                    d = date(reference.year, reference.month + 1, 1)
                return (d, "month", [f"{d.year}-{d.month:02d}", "next-month"])
            elif unit == "year":
                d = date(reference.year + 1, 1, 1)
                return (d, "year", [str(d.year), "next-year"])
    
    # ---- Interval: "2 days ago", "in 3 weeks", "3 hours ago" ----
    m = re.search(
        r'\b(\d+)\s+(second|minute|hour|day|week|month|year)s?\s+(ago|before|earlier|back)\b',
        text_lower
    )
    if m:
        num = int(m.group(1))
        unit = m.group(2)
        direction = m.group(3)
        
        delta_args = {}
        if unit == "second":
            delta_args["seconds"] = num
        elif unit == "minute":
            delta_args["minutes"] = num
        elif unit == "hour":
            delta_args["hours"] = num
        elif unit == "day":
            delta_args["days"] = num
        elif unit == "week":
            delta_args["weeks"] = num
        elif unit == "month":
            delta_args["days"] = num * 30
        elif unit == "year":
            delta_args["days"] = num * 365
        
        if direction in ("ago", "back", "before", "earlier"):
            try:
                d = (reference - timedelta(**delta_args)).date()
            except (OverflowError, ValueError):
                return None  # Extreme values like 999999 days
        else:
            try:
                d = (reference + timedelta(**delta_args)).date()
            except (OverflowError, ValueError):
                return None
        
        return (d, "day" if unit in ("day", "hour") else "week",
                [str(d), f"{num}-{unit}s-ago"])
    
    # "in 3 weeks" (future)
    m = re.search(
        r'\bin\s+(\d+)\s+(second|minute|hour|day|week|month|year)s?\b',
        text_lower
    )
    if m:
        num = int(m.group(1))
        unit = m.group(2)
        delta_args = {}
        if unit == "second": delta_args["seconds"] = num
        elif unit == "minute": delta_args["minutes"] = num
        elif unit == "hour": delta_args["hours"] = num
        elif unit == "day": delta_args["days"] = num
        elif unit == "week": delta_args["weeks"] = num
        elif unit == "month": delta_args["days"] = num * 30
        elif unit == "year": delta_args["days"] = num * 365
        
        try:
            d = (reference + timedelta(**delta_args)).date()
        except (OverflowError, ValueError):
            return None
        return (d, "day" if unit in ("day", "hour") else "week",
                [str(d), f"in-{num}-{unit}s"])
    
    # ---- Vague references ----
    if re.search(r'\b(recently|lately|not long ago)\b', text_lower):
        return (reference.date(), "relative", ["recently"])
    
    if re.search(r'\b(a while ago|some time ago|long ago)\b', text_lower):
        return (reference.date(), "relative", ["vague"])
    
    return None


def extract_temporal(
    text: str,
    reference: datetime = None,
) -> Dict:
    """
    Extract temporal information from text and return structured result.
    """
    result = parse_nl_date(text, reference)
    
    # Check for named time of day even when no date found
    tags = []
    text_lower = text.lower()
    for time_name in NAMED_TIMES:
        if time_name in text_lower:
            tags.append(time_name)
            break
    
    if result is None:
        return {
            "event_date": None,
            "event_date_precision": "unknown",
            "temporal_tags": tags,
            "primary_signal": tags[0] if tags else None,
        }
    
    event_date, precision, parsed_tags = result
    all_tags = parsed_tags + tags
    
    return {
        "event_date": event_date.isoformat() if event_date else None,
        "event_date_precision": precision,
        "temporal_tags": all_tags,
        "primary_signal": all_tags[0] if all_tags else None,
    }


def extract_date_from_text(
    text: str,
    reference: datetime = None,
) -> Optional[str]:
    """
    Convenience: extract just the ISO date string from text.
    
    Returns:
        "YYYY-MM-DD" or None
    """
    info = extract_temporal(text, reference)
    return info.get("event_date")

"""Synthetic tests for the per-session repeat filter."""

import pytest

from mnemosyne_hermes.note_duplicates import Recent

NOTE = "Set QUUX_FLUSH_BATCH=8 before calling zorblat_sync."


def row(content=NOTE, id="m1"):
    return {"id": id, "content": content}


def given(*contents):
    recent = Recent()
    for content in contents:
        recent.remember(row(content))
    return recent


@pytest.mark.parametrize(
    "again",
    [
        NOTE,
        "  set QUUX_FLUSH_BATCH = 8 before calling the zorblat_sync!  ",
        "Note: please set `QUUX_FLUSH_BATCH=8` before calling zorblat_sync",
        "Before calling zorblat_sync, set QUUX_FLUSH_BATCH=8.",
    ],
)
def test_rewordings_repeat_across_ids(again):
    assert given(NOTE).repeated(row(again, id="other"))


@pytest.mark.parametrize(
    "first, second",
    [
        (NOTE, NOTE.replace("=8", "=16")),
        (NOTE, NOTE.replace("QUUX_FLUSH", "quux_flush")),
        (NOTE, NOTE.replace("before", "after")),
        (NOTE, "Do not set QUUX_FLUSH_BATCH=8 before calling zorblat_sync."),
        (NOTE, "Correction: " + NOTE),
        (NOTE, NOTE + " On Windows also restart the worker."),
        ("Use alpha instead of beta.", "Use beta instead of alpha."),
        ("Run zap with -v.", "Run zap with -V."),
        ("Keep retries > 3.", "Keep retries < 3."),
        ("If red, use alpha; if blue, use beta.", "If blue, use alpha; if red, use beta."),
    ],
)
def test_changed_meaning_is_new(first, second):
    assert not given(first).repeated(row(second))


def test_negation_spellings_match():
    recent = given("Don't call zorblat_sync inside a transaction.")
    assert recent.repeated(row("Never call zorblat_sync inside a transaction."))


@pytest.mark.parametrize(
    "revision",
    [
        NOTE.replace("=8", "=16"),
        "QUUX_FLUSH_BATCH=32 is what large ledgers need now.",
        "zorblat_sync no longer reads QUUX_FLUSH_BATCH.",
    ],
)
def test_going_back_after_a_revision_is_news(revision):
    assert not given(NOTE, revision).repeated(row())


def test_unrelated_note_does_not_reopen_an_old_one():
    recent = given(NOTE, "Restart zorblat_sync after rotating the ledger key.")
    assert recent.repeated(row())


def test_remembering_again_makes_it_current():
    assert given(NOTE, NOTE.replace("=8", "=16"), NOTE).repeated(row())


def test_bounded_and_oldest_forgotten_first():
    recent = given(*(f"Use widget{i} for gadget{i}." for i in range(65)))
    assert not recent.repeated(row("Use widget0 for gadget0."))
    assert recent.repeated(row("Use widget64 for gadget64."))


def test_long_notes_match_only_verbatim():
    long = "padding " * 1100
    recent = given(long + "8")
    assert recent.repeated(row(long + "8"))
    assert not recent.repeated(row(long + "9"))


def test_sessions_are_separate_and_bad_rows_ignored():
    assert not Recent().repeated(row())
    recent = given(NOTE)
    for bad in (None, "text", {}, {"content": 3}, {"content": "  "}):
        recent.remember(bad)
        assert not recent.repeated(bad)
    assert recent.repeated(row())

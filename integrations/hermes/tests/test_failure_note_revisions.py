"""Synthetic regression tests for plain-prose note revisions."""

import pytest

from mnemosyne_hermes.note_duplicates import Recent

A = "For timeout retry with exponential backoff."
B = "For timeout use a local cache instead."


def row(content, id="m1"):
    return {"id": id, "content": content}


def given(*contents):
    recent = Recent()
    for content in contents:
        recent.remember(row(content))
    return recent


def test_plain_prose_revision_allows_return_to_earlier_advice():
    recent = given(A, B)
    assert not recent.repeated(row(A, id="returning"))


def test_plain_prose_revision_can_be_remembered_again():
    recent = given(A, B)
    recent.remember(row(A, id="returning"))
    assert recent.repeated(row(A, id="later"))


def test_plain_prose_revision_still_suppresses_the_replacement_itself():
    assert given(A, B).repeated(row(B, id="other"))


@pytest.mark.parametrize(
    "unrelated",
    [
        "For large uploads use a local cache instead.",
        "Use a local cache instead for invoices.",
        "For disk errors use a local cache instead.",
    ],
)
def test_unrelated_corrective_advice_does_not_invalidate_earlier_note(unrelated):
    recent = given(A, unrelated)
    assert recent.repeated(row(A, id="later"))


@pytest.mark.parametrize(
    "unrelated",
    [
        "Always use a local cache instead for invoices.",
        "For billing retry uploads with a local cache instead.",
    ],
)
def test_only_shared_generic_instruction_words_do_not_reopen_note(unrelated):
    recent = given("Always use exponential backoff for timeout retries.", unrelated)
    assert recent.repeated(row("Always use exponential backoff for timeout retries."))


@pytest.mark.parametrize(
    "other",
    [
        "For permission use a local administrator instead.",
        "For permission use a local cache instead.",
        "For timeout reports use a local cache instead.",
    ],
)
def test_overlapping_remedies_do_not_change_a_different_subject(other):
    note = "For timeout use a local cache."
    assert given(note, other).repeated(row(note))


@pytest.mark.parametrize(
    ("first", "later"),
    [
        ("For timeout use a local cache.", "For the timeout use no local cache."),
        ("For the timeout use a local cache.", "For timeout use no local cache."),
        (
            "Use exponential backoff for timeout.",
            "Use a local cache instead for timeout.",
        ),
        (
            "Use exponential backoff for the timeout.",
            "Use a local cache instead for timeout.",
        ),
        (A, "Use a local cache instead for timeout."),
        ("Keep the cache for five minutes.", "Keep the cache for ten minutes."),
        ("Keep the cache for an hour.", "Keep the cache for a day."),
    ],
)
def test_same_subject_revision_reopens_earlier_note(first, later):
    assert not given(first, later).repeated(row(first, id="returning"))


@pytest.mark.parametrize(
    ("first", "later"),
    [
        (
            "Use exponential backoff for timeout.",
            "Use a local cache instead for invoices.",
        ),
        ("Use a local cache for timeout.", "Use a local cache instead for invoices."),
        ("Use a local cache for timeout.", "Use no local cache for the permission."),
        (
            "For the timeout use a local cache.",
            "For the permission use no local cache.",
        ),
    ],
)
def test_different_subject_does_not_reopen_earlier_note(first, later):
    assert given(first, later).repeated(row(first, id="later"))


def test_shared_condition_word_alone_does_not_reopen_note():
    note = "For timeout retry after failure."
    recent = given(note, "After lunch use a local cache instead.")
    assert recent.repeated(row(note))

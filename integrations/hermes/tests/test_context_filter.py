"""Unit tests for the pure opt-in context filter (synthetic data only)."""

from __future__ import annotations

import copy

import pytest

from mnemosyne_hermes.context_filter import filter_context

USE = "Use pnpm for atlas builds."
DO_NOT_USE = "Do not use pnpm for atlas builds."
ASK = "How should atlas builds run?"


def _row(content, trust="STATED", **extra):
    return {"content": content, "trust_tier": trust, **extra}


def _kept(contents, query):
    return [r["content"] for r in filter_context([_row(c) for c in contents], query)]


@pytest.mark.parametrize("echo", [
    USE,
    "  Use pnpm\n for   atlas builds. ",
])
def test_whole_prompt_echo_is_withheld(echo):
    assert _kept([echo, "Atlas builds run nightly."], USE) == ["Atlas builds run nightly."]


@pytest.mark.parametrize("prompt,content", [
    ("Use pnpm for atlas builds.", "Use PNPM for atlas builds."),
    ("Atlas config lives in /srv/Atlas", "Atlas config lives in /srv/atlas"),
    ("Atlas flag is --fast", "Atlas flag is -fast"),
    (USE, "Use pnpm for atlas builds. The lockfile is pinned."),
])
def test_near_echo_is_kept(prompt, content):
    assert _kept([content], prompt) == [content]


@pytest.mark.parametrize("question", [
    "What is the orchid port?",
    "what is the orchid port",
    "Do we use pnpm for atlas builds",
    "アトラスのポートは何ですか？",
])
def test_question_echo_is_kept(question):
    assert _kept([question], question) == [question]


@pytest.mark.parametrize("negative", [
    DO_NOT_USE,
    "Don't use pnpm for atlas builds",
    "Don’t use pnpm for atlas builds.",
    "Never use pnpm for atlas builds.",
])
def test_direct_opposites_are_both_withheld(negative):
    unrelated = "Atlas builds run nightly."
    assert _kept([USE, unrelated, negative], ASK) == [unrelated]


@pytest.mark.parametrize("prompt,opposing", [(USE, DO_NOT_USE), (DO_NOT_USE, USE)])
def test_prompt_withholds_opposing_row(prompt, opposing):
    agreeing = prompt.rstrip(".")
    assert _kept([opposing, agreeing], prompt) == [agreeing]


@pytest.mark.parametrize("other", [
    "Do not use pnpm for orchid builds.",
    "Do not use PNPM for atlas builds.",
    "Do not use pnpm for atlas builds on Windows.",
    "Do not use pnpm for atlas builds unless offline.",
    "Do not use pnpm for atlas builds. Use npm.",
    "Do not use pnpm for atlas builds?",
    "Avoid pnpm for atlas builds.",
])
def test_non_direct_opposites_are_kept(other):
    assert _kept([USE, other], ASK) == [USE, other]


@pytest.mark.parametrize("positive,negative", [
    ("Use only pnpm for atlas builds.", "Do not use only pnpm for atlas builds."),
    ("Use npm and pnpm for atlas.", "Do not use npm and pnpm for atlas."),
    ("Read /srv/Atlas/config.", "Do not read /srv/atlas/config."),
    ("Pass --fast to atlas.", "Do not pass -fast to atlas."),
])
def test_scope_and_identifier_differences_are_kept(positive, negative):
    assert _kept([positive, negative], ASK) == [positive, negative]


@pytest.mark.parametrize("marker", [{"trust": "CANONICAL"}, {"tier": "canonical"}])
def test_canonical_rows_are_kept_and_do_not_withhold_others(marker):
    canonical = _row(USE, **marker)
    ordinary = _row(DO_NOT_USE)
    assert filter_context([canonical], USE) == [canonical]
    assert filter_context([canonical], DO_NOT_USE) == [canonical]
    assert filter_context([canonical, ordinary], ASK) == [canonical, ordinary]
    # Unresolved ordinary rows are withheld; the canonical row still stands.
    assert filter_context([canonical, _row(USE), ordinary], ASK) == [canonical]


def test_different_trust_tiers_do_not_cancel_each_other():
    rows = [_row(USE), _row(DO_NOT_USE, trust="IMPORTED")]
    assert filter_context(rows, ASK) == rows
    # The live prompt still outranks an opposing ordinary row of any tier.
    assert filter_context(rows, USE) == []


def test_input_is_not_mutated_and_identity_and_order_survive():
    rows = [_row("Zeta note."), _row(USE), _row("Alpha note."), _row(DO_NOT_USE), _row(None)]
    before = copy.deepcopy(rows)
    result = filter_context(rows, ASK)
    assert rows == before
    assert [id(r) for r in result] == [id(rows[0]), id(rows[2]), id(rows[4])]


def test_potentially_capped_result_cannot_hide_a_note(monkeypatch):
    from mnemosyne.core import beam

    monkeypatch.setattr(beam, "RECALL_CONTENT_CAP", len(DO_NOT_USE), raising=False)
    assert _kept([USE, DO_NOT_USE], ASK) == [USE, DO_NOT_USE]
    assert _kept([DO_NOT_USE], DO_NOT_USE) == [DO_NOT_USE]
    assert _kept([DO_NOT_USE], USE) == [DO_NOT_USE]


# Raw captures may be stored clipped (sync_turn and identity limits), so their
# text is never evidence, however short the stored row is.
RAW_MARKERS = [
    ("[USER] ", {}),
    ("[ASSISTANT] ", {}),
    ("[IDENTITY] ", {}),
    ("  [user] ", {}),
    ("[USER] ", {"source": "conversation"}),
    ("[ASSISTANT] ", {"source": "conversation"}),
    ("[IDENTITY] ", {"source": "identity"}),
    ("", {"source": "conversation"}),
    ("", {"source": "identity"}),
]


@pytest.mark.parametrize("prefix,extra", RAW_MARKERS)
def test_raw_capture_is_never_classified(prefix, extra):
    positive = _row(prefix + USE, **extra)
    negative = _row(prefix + DO_NOT_USE, **extra)

    # Prompt echo and direct opposite of the prompt.
    assert filter_context([positive], USE) == [positive]
    assert filter_context([negative], USE) == [negative]
    # Opposing raw captures.
    assert filter_context([positive, negative], ASK) == [positive, negative]
    # A raw capture is no evidence against an ordinary row either.
    assert filter_context([_row(USE), negative], ASK) == [_row(USE), negative]
    assert filter_context([positive, _row(DO_NOT_USE)], ASK) == [positive, _row(DO_NOT_USE)]
    # Nor does it rescue ordinary rows that oppose each other.
    assert filter_context([_row(USE), positive, _row(DO_NOT_USE)], ASK) == [positive]


def test_empty_inputs():
    assert filter_context([], USE) == []
    assert _kept([USE, ""], "") == [USE, ""]

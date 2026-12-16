"""English function words are not topical evidence for canonical prefetch.

Follow-up to #1263 (German function words). The English controls come from
the short task-checkpoint reproduction on #1137 and from a long-lived English
bank where ``with``/``that``/``can``/``too`` pairs admitted unrelated
``task:progress`` slots into automatic context.
"""
from __future__ import annotations

import pytest

from mnemosyne.core.canonical import CanonicalStore
from mnemosyne_hermes import (
    MnemosyneMemoryProvider,
    _canonical_prefetch_rows,
    _canonical_recall_rows,
)


PRINTER = "Printer setup is awaiting approval; do not run the installation tool."


@pytest.fixture(autouse=True)
def clear_configuration(monkeypatch):
    for key in (
        "MNEMOSYNE_PREFETCH_CANONICAL_GENERIC_TOKENS",
        "MNEMOSYNE_PREFETCH_CANONICAL_EXTRA_GENERIC_TOKENS",
        "MNEMOSYNE_PREFETCH_MIN_DISTINCTIVE_TOKENS",
        "MNEMOSYNE_PREFETCH_MIN_QUERY_COVERAGE",
        "MNEMOSYNE_PREFETCH_CANONICAL_RARE_TOKEN_MAX_FREQUENCY",
    ):
        monkeypatch.delenv(key, raising=False)


@pytest.fixture
def store(tmp_path):
    result = CanonicalStore(db_path=tmp_path / "canonical.db")
    yield result
    result.conn.close()


def seed(store, rows, owner="default", category="task:progress"):
    for name, body in rows:
        store.remember(owner, category, name, body)


def names(store, query, *, limit=3):
    return [row["canonical_name"] for row in _canonical_prefetch_rows(store, "default", query, limit=limit)]


@pytest.mark.parametrize(("query", "expected"), [
    # Unrelated: shares only ``not`` + ``tool`` with the checkpoint.
    ("Are we definitely not just using the tool wrong?", []),
    # Topical positive and unrelated negative from the #1137 report.
    ("Where did we leave printer setup?", ["printer-setup"]),
    ("What is the weather like?", []),
])
def test_short_checkpoint_controls_from_1137(store, query, expected):
    seed(store, [("printer-setup", PRINTER)])

    assert names(store, query) == expected


def test_function_word_pair_does_not_inject_an_unrelated_checkpoint(store):
    seed(store, [
        ("api-arch", "DONE: arch candidates merged with all checks green; that branch is gone too."),
        ("site-redesign", "DONE: redesign live with the new logo; can revisit copy later."),
    ])

    query = "Could you see if that hindsight memory usage is too much, can we stick with mnemosyne?"

    assert names(store, query, limit=10) == []


def test_function_words_cannot_crowd_content_out_of_top_three(store):
    seed(store, [(f"a_wrong_{i}", f"that should be shipped with care, step {i}") for i in range(4)])
    seed(store, [("z_backup", "Nightly backup goes to the offsite NAS bucket")])

    assert names(store, "that should go with the nightly backup NAS") == ["z_backup"]


@pytest.mark.parametrize(("body", "query"), [
    # Named entities containing a listed word still match on their content.
    ("The Who concert tickets are in the drawer", "Who concert tickets"),
    ("This Is Spinal Tap quotes collection", "Spinal Tap quotes"),
    # Ambiguous nouns/dates deliberately stay eligible.
    ("Will and testament are kept at the attorney's office", "where is my will"),
    ("Dentist appointment moved to May", "when is the dentist in May"),
    ("Don prefers the window seat on flights", "which seat does Don prefer"),
    # Ordinary English content positives.
    ("Deploy pipeline configuration lives in infra/ci", "deploy pipeline"),
])
def test_english_content_positives_survive(store, body, query):
    seed(store, [("target", body)], category="preference")

    assert names(store, query) == ["target"]


def test_explicit_recall_keeps_its_own_generic_tokens(store):
    body = "That should be shipped with care."
    seed(store, [("care", body)])
    query = "that is fine with me"

    assert names(store, query) == []
    assert [r["canonical_name"] for r in _canonical_recall_rows(store, "default", query)] == ["care"]


def test_replacement_configuration_remains_authoritative(store, monkeypatch):
    seed(store, [("care", "That should be shipped with care.")])
    monkeypatch.setenv("MNEMOSYNE_PREFETCH_CANONICAL_GENERIC_TOKENS", "sampleowner")

    assert names(store, "that is fine with me") == ["care"]


def test_rendered_prefetch_omits_function_word_checkpoint(tmp_path):
    provider = MnemosyneMemoryProvider()
    provider.initialize("canonical-english-function-words", hermes_home=str(tmp_path),
                        agent_identity="default", profile_isolation=False)
    try:
        assert provider._beam is not None
        canonical = CanonicalStore(db_path=provider._beam.db_path, conn=provider._beam.conn)
        provider._beam.canonical = canonical
        seed(canonical, [("printer-setup", PRINTER)])

        assert provider.prefetch("Are we definitely not just using the tool wrong?") == ""
        block = provider.prefetch("Where did we leave printer setup?")
        assert PRINTER in block
        assert "[CANONICAL]" in block
    finally:
        provider.shutdown()

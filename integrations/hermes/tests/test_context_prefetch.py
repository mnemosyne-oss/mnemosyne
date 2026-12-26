"""Provider contract for the opt-in context-aware prefetch filter.

``MNEMOSYNE_HERMES_CONTEXT_FILTER=1`` filters automatic prefetch after ranking
and before semantic dedup and top-k. It suppresses whole-prompt declarative
echoes and withholds narrow same-subject direct opposites. Canonical facts are
authoritative, and explicit recall is unaffected.

Only the Beam recall result is substituted; ranking, gating, dedup, rendering
and the canonical store are real. All rows are synthetic.
"""

from __future__ import annotations

import copy
import json
import re

import pytest
from mnemosyne.core.canonical import CanonicalStore

import mnemosyne_hermes
from mnemosyne_hermes import MnemosyneMemoryProvider

FLAG = "MNEMOSYNE_HERMES_CONTEXT_FILTER"

USE = "Use pnpm for atlas builds."
DO_NOT_USE = "Do not use pnpm for atlas builds."
ARTIFACTS = "Atlas builds publish nightly artifacts."
QUESTION = "Which package manager for atlas builds?"
ECHO = "Atlas builds use the shared cache."
ECHO_EXTENDED = "Atlas builds use the shared cache on the release runner."


class FakeBeam:
    """Return the same ranked rows, as fresh copies, for every recall."""

    def __init__(self, rows):
        self.rows = rows
        self.returned = []
        self.queries = []

    def recall(self, *args, **kwargs):
        self.queries.append(args[0] if args else kwargs["query"])
        batch = copy.deepcopy(self.rows)
        self.returned.append(batch)
        return batch


@pytest.fixture(autouse=True)
def clear_configuration(monkeypatch):
    for key in (
        FLAG,
        "MNEMOSYNE_PREFETCH_CONTENT_CHARS",
        "MNEMOSYNE_PREFETCH_CANONICAL_GENERIC_TOKENS",
        "MNEMOSYNE_PREFETCH_CANONICAL_EXTRA_GENERIC_TOKENS",
        "MNEMOSYNE_PREFETCH_MIN_DISTINCTIVE_TOKENS",
        "MNEMOSYNE_PREFETCH_MIN_QUERY_COVERAGE",
        "MNEMOSYNE_PREFETCH_CANONICAL_RARE_TOKEN_MAX_FREQUENCY",
    ):
        monkeypatch.delenv(key, raising=False)


def _rows(*contents):
    """Build ordinary recall rows ranked in the order given."""
    return [
        {
            "id": f"row-{index}",
            "content": content,
            "source": "fact",
            "importance": 0.5,
            "score": 0.95 - index * 0.02,
            "keyword_score": 0.8,
            "trust_tier": "STATED",
        }
        for index, content in enumerate(contents)
    ]


def _provider(*contents):
    provider = MnemosyneMemoryProvider()
    provider._beam = FakeBeam(_rows(*contents))
    provider._agent_context = "primary"
    return provider


def _contents(block):
    """Return the memory text of each rendered line, without its metadata."""
    return [
        re.sub(r"^.*?\(importance [^)]*\)(?: \[[^\]]*\])* ", "", line)
        for line in block.splitlines()[1:]
    ]


def _prefetch_off_and_on(monkeypatch, provider, query):
    monkeypatch.delenv(FLAG, raising=False)
    off = provider.prefetch(query)
    monkeypatch.setenv(FLAG, "1")
    on = provider.prefetch(query)
    return off, on


@pytest.mark.parametrize("value", [None, "", "0", "invalid"])
def test_filter_is_off_unless_enabled(monkeypatch, value):
    if value is not None:
        monkeypatch.setenv(FLAG, value)

    echoed = _contents(_provider(ECHO, ARTIFACTS).prefetch(ECHO))
    opposed = _contents(_provider(USE, ARTIFACTS).prefetch(DO_NOT_USE))

    assert echoed == [ECHO, ARTIFACTS]
    assert opposed == [USE, ARTIFACTS]


@pytest.mark.parametrize(
    "stored",
    [ECHO, "  Atlas   builds use\tthe shared\ncache.  "],
    ids=["identical", "whitespace-variant"],
)
def test_declarative_prompt_echo_is_suppressed(monkeypatch, stored):
    provider = _provider(stored, ARTIFACTS)

    off, on = _prefetch_off_and_on(monkeypatch, provider, ECHO)

    assert _contents(off) == [ECHO, ARTIFACTS]
    assert _contents(on) == [ARTIFACTS]


def test_echo_is_removed_before_dedup_so_the_longer_fact_survives(monkeypatch):
    provider = _provider(ECHO, ECHO_EXTENDED)

    off, on = _prefetch_off_and_on(monkeypatch, provider, ECHO)

    assert _contents(off) == [ECHO]
    assert _contents(on) == [ECHO_EXTENDED]


def test_only_echo_leaves_no_context_block(monkeypatch):
    monkeypatch.setenv(FLAG, "1")

    assert _provider(ECHO).prefetch(ECHO) == ""


@pytest.mark.parametrize("pair", [(USE, DO_NOT_USE), (DO_NOT_USE, USE)])
def test_direct_opposites_are_both_withheld_before_dedup(monkeypatch, pair):
    provider = _provider(*pair, ARTIFACTS)

    off, on = _prefetch_off_and_on(monkeypatch, provider, "pnpm atlas builds")

    # Dedup alone keeps the higher-ranked side, so filtering after it would
    # no longer see the conflict.
    assert _contents(off) == [pair[0], ARTIFACTS]
    assert _contents(on) == [ARTIFACTS]


@pytest.mark.parametrize(
    ("prompt", "opposing"),
    [(USE, DO_NOT_USE), (DO_NOT_USE, USE)],
    ids=["positive-prompt", "negative-prompt"],
)
def test_memory_opposing_the_prompt_is_withheld(monkeypatch, prompt, opposing):
    provider = _provider(opposing, ARTIFACTS)

    off, on = _prefetch_off_and_on(monkeypatch, provider, prompt)

    assert _contents(off) == [opposing, ARTIFACTS]
    assert _contents(on) == [ARTIFACTS]


def test_filtered_rows_do_not_consume_top_k_slots(monkeypatch):
    useful = [
        ARTIFACTS,
        "Atlas builds require Python tooling checks.",
        "Atlas builds cache wheels remotely.",
        "Atlas builds notify release channel.",
        "Atlas builds archive coverage reports.",
    ]
    provider = _provider(USE, DO_NOT_USE, *useful)

    off, on = _prefetch_off_and_on(monkeypatch, provider, "atlas builds")

    assert _contents(off) == [USE, *useful[:4]]
    assert _contents(on) == useful


@pytest.mark.parametrize(
    ("query", "contents"),
    [
        (QUESTION, [QUESTION, USE]),
        (QUESTION, [USE, ARTIFACTS]),
        ("pnpm atlas builds", [USE, "Do not use pnpm for harbor builds."]),
        ("pnpm atlas builds", [USE, "Do not use pnpm for atlas builds on Windows."]),
        ("pnpm atlas builds", ["Do not use pnpm for atlas builds on Windows.", USE]),
        ("pnpm atlas builds", [USE, "Do not use pnpm for atlas builds?"]),
        ("pnpm atlas builds", [USE, "Avoid slow mirrors when pnpm runs atlas builds."]),
    ],
    ids=[
        "question-echo-is-not-suppressed",
        "known-answer-to-question",
        "distinct-subjects",
        "qualification-ranked-second",
        "qualification-ranked-first",
        "opposing-question",
        "similar-but-not-opposite",
    ],
)
def test_unrelated_and_uncertain_context_is_unchanged(monkeypatch, query, contents):
    provider = _provider(*contents)

    off, on = _prefetch_off_and_on(monkeypatch, provider, query)

    assert contents[0] in _contents(off)
    assert on == off


@pytest.mark.parametrize(
    ("prompt", "ordinary"),
    [
        (USE, []),
        ("pnpm atlas builds", [DO_NOT_USE]),
        (DO_NOT_USE, []),
    ],
    ids=["echoed-by-prompt", "opposed-by-memory", "opposed-by-prompt"],
)
def test_canonical_fact_is_preserved(monkeypatch, tmp_path, prompt, ordinary):
    provider = _provider(*ordinary, ARTIFACTS)
    store = CanonicalStore(db_path=tmp_path / "canonical.db")
    store.remember(provider._canonical_owner(), "workflow", "atlas-package-manager", USE)
    provider._beam.canonical = store
    monkeypatch.setenv(FLAG, "1")

    block = provider.prefetch(prompt)

    canonical_lines = [line for line in block.splitlines() if "[CANONICAL]" in line]
    assert _contents("header\n" + "\n".join(canonical_lines)) == [USE]
    assert ARTIFACTS in _contents(block)


@pytest.mark.parametrize(
    ("prefix", "source"),
    [
        ("[USER] ", "conversation"),
        ("[IDENTITY] ", "identity"),
        ("", "conversation"),
        ("", "identity"),
    ],
    ids=["user", "identity", "bare-conversation", "bare-identity"],
)
@pytest.mark.parametrize(
    ("query", "texts"),
    [
        (ECHO, [ECHO]),
        (USE, [DO_NOT_USE]),
        ("pnpm atlas builds", [USE, DO_NOT_USE]),
    ],
    ids=["echo", "opposes-prompt", "opposing-captures"],
)
def test_raw_capture_is_left_alone(monkeypatch, prefix, source, query, texts):
    provider = _provider(*(prefix + text for text in texts), ARTIFACTS)
    for row in provider._beam.rows[:-1]:
        row["source"] = source

    off, on = _prefetch_off_and_on(monkeypatch, provider, query)

    assert texts[0] in off
    assert on == off


class CapturingBeam:
    """Record the writes sync_turn makes, with their real stored form."""

    author_id = "test-author"

    def __init__(self, *, session_id, db_path):
        self.session_id = session_id
        self.channel_id = session_id
        self.writes = []

    def remember(self, **kwargs):
        self.writes.append(kwargs)
        return f"capture-{len(self.writes)}"


def _captured(monkeypatch, tmp_path, user, assistant):
    """Return the rows sync_turn stores for one synthetic turn."""
    from mnemosyne.core.config import MnemosyneConfig

    config_path = tmp_path / "mnemosyne-config.yaml"
    config_path.write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(MnemosyneConfig, "_instance", MnemosyneConfig(config_path=config_path))
    monkeypatch.delenv("MNEMOSYNE_DISABLE_IDENTITY_CAPTURE", raising=False)
    monkeypatch.setattr(mnemosyne_hermes, "_get_beam_class", lambda: CapturingBeam)
    monkeypatch.setattr(MnemosyneMemoryProvider, "_init_audit_log", lambda self: None)
    provider = MnemosyneMemoryProvider()
    try:
        provider.initialize(
            "session-1",
            hermes_home=str(tmp_path),
            agent_context="primary",
            auto_sleep=False,
            sync_roles=["user", "assistant"],
        )
        provider._verbatim_ledger = None
        provider.sync_turn(user, assistant)
        return [(write["content"], write["source"]) for write in provider._beam.writes]
    finally:
        provider.shutdown()


def _prefetch_captures(monkeypatch, captures, query):
    provider = _provider(*(content for content, _ in captures))
    for row, (_, source) in zip(provider._beam.rows, captures):
        row["source"] = source
    return _prefetch_off_and_on(monkeypatch, provider, query)


def test_clipped_sync_turn_capture_is_not_read_as_an_opposite(monkeypatch, tmp_path):
    said = DO_NOT_USE[:-1] + " unless the mirror is offline."
    clipped = DO_NOT_USE[:-1]
    monkeypatch.setenv("MNEMOSYNE_SYNC_TURN_USER_LIMIT", str(len(clipped)))
    monkeypatch.setenv("MNEMOSYNE_SYNC_TURN_ASSISTANT_LIMIT", str(len(clipped)))

    captures = _captured(monkeypatch, tmp_path, said, said)

    # Stored well below the recall cap, yet the qualification is already gone.
    assert captures == [
        (f"[USER] {clipped}", "conversation"),
        (f"[ASSISTANT] {clipped}", "conversation"),
    ]
    for query in (USE, clipped):
        off, on = _prefetch_captures(monkeypatch, captures, query)
        assert clipped in off
        assert on == off


def test_short_sync_turn_and_identity_captures_are_not_echo_filtered(monkeypatch, tmp_path):
    said = "I'm proud that atlas builds use pnpm."

    captures = _captured(monkeypatch, tmp_path, said, "Noted for the atlas builds.")

    assert (f"[USER] {said}", "conversation") in captures
    assert (f"[IDENTITY] {said}", "identity") in captures
    off, on = _prefetch_captures(monkeypatch, captures, said)
    assert said in off
    assert on == off


def test_filter_adds_no_recall_and_does_not_mutate_rows(monkeypatch):
    provider = _provider(ECHO, USE, DO_NOT_USE, ARTIFACTS)
    monkeypatch.setenv(FLAG, "1")

    provider.prefetch(ECHO)

    assert provider._beam.queries == [ECHO]
    assert provider._beam.returned == [provider._beam.rows]


@pytest.mark.parametrize(
    ("query", "contents"),
    [
        (ECHO, [ECHO, ARTIFACTS]),
        (DO_NOT_USE, [USE, ARTIFACTS]),
        ("pnpm atlas builds", [USE, DO_NOT_USE]),
    ],
    ids=["echo", "opposes-prompt", "opposing-memories"],
)
def test_explicit_recall_is_not_filtered(monkeypatch, query, contents):
    provider = _provider(*contents)
    monkeypatch.setenv(FLAG, "1")

    response = json.loads(provider._handle_recall({"query": query}))

    assert [row["content"] for row in response["results"]] == contents

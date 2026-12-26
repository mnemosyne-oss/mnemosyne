"""Trust resolution for the opt-in context filter (#1530; synthetic data only).

Default linear ``BeamMemory.recall`` omits ``trust_tier``, so these tests use a
real Beam wherever the shape of its rows matters.
"""

from __future__ import annotations

import copy

import pytest
from mnemosyne.core.beam import BeamMemory

from mnemosyne_hermes import MnemosyneMemoryProvider
from mnemosyne_hermes.context_filter import filter_context, resolve_missing_trust

FLAG = "MNEMOSYNE_HERMES_CONTEXT_FILTER"
USE = "Use pnpm for atlas builds."
DO_NOT_USE = "Do not use pnpm for atlas builds."
ARTIFACTS = "Atlas builds publish nightly pnpm artifacts."
QUERY = "pnpm atlas builds"


@pytest.fixture
def beam(tmp_path, monkeypatch):
    monkeypatch.setenv("MNEMOSYNE_NO_EMBEDDINGS", "1")
    monkeypatch.setenv("MNEMOSYNE_DISABLE_MEMORIA_EXTRACTION", "1")
    for key in (
        "MNEMOSYNE_POLYPHONIC_RECALL",
        "MNEMOSYNE_CROSS_SESSION",
        "MNEMOSYNE_FACT_RECALL_ENABLED",
        "MNEMOSYNE_PREFETCH_MIN_DISTINCTIVE_TOKENS",
        "MNEMOSYNE_PREFETCH_MIN_QUERY_COVERAGE",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv(FLAG, "1")
    return BeamMemory(session_id="hermes_alpha", db_path=tmp_path / "trust.db")


def _remember(beam, content, trust="STATED", **kwargs):
    return beam.remember(
        content, source="fact", importance=0.8, trust_tier=trust, **kwargs
    )


def _provider(beam):
    provider = MnemosyneMemoryProvider()
    provider._beam = beam
    provider._agent_context = "primary"
    return provider


def _spy(monkeypatch, beam, name):
    calls = []
    original = getattr(beam, name)

    def wrapper(*args, **kwargs):
        calls.append((beam.session_id, args))
        return original(*args, **kwargs)

    monkeypatch.setattr(beam, name, wrapper)
    return calls


def _contents(rows):
    return {row["content"] for row in rows}


@pytest.mark.parametrize("trust", ["STATED", "IMPORTED"])
def test_same_tier_opposites_from_real_recall_are_withheld(beam, trust):
    for content in (USE, DO_NOT_USE):
        _remember(beam, content, trust)
    _remember(beam, ARTIFACTS)
    rows = beam.recall(QUERY)
    assert _contents(rows) == {USE, DO_NOT_USE, ARTIFACTS}
    assert all("trust_tier" not in row for row in rows)

    trust_by_row = resolve_missing_trust(rows, QUERY, beam)

    assert sorted(trust_by_row.values()) == [trust, trust]
    assert _contents(filter_context(rows, QUERY, trust_by_row)) == {ARTIFACTS}


def test_mixed_tier_opposites_from_real_recall_are_kept(beam):
    _remember(beam, USE, "STATED")
    _remember(beam, DO_NOT_USE, "IMPORTED")
    rows = beam.recall(QUERY)

    trust_by_row = resolve_missing_trust(rows, QUERY, beam)

    assert {row["content"]: trust_by_row[id(row)] for row in rows} == {
        USE: "STATED", DO_NOT_USE: "IMPORTED",
    }
    assert filter_context(rows, QUERY, trust_by_row) == rows


def test_provider_withholds_same_tier_opposites(beam):
    for content in (USE, DO_NOT_USE, ARTIFACTS):
        _remember(beam, content)

    block = _provider(beam).prefetch(QUERY)

    assert ARTIFACTS in block
    assert USE not in block
    assert DO_NOT_USE not in block


def test_provider_does_not_withhold_mixed_tier_opposites(beam, monkeypatch):
    _remember(beam, USE, "STATED")
    _remember(beam, DO_NOT_USE, "IMPORTED")
    _remember(beam, ARTIFACTS)
    provider = _provider(beam)

    filtered = provider.prefetch(QUERY)
    monkeypatch.delenv(FLAG)

    # Semantic dedup still runs afterwards, exactly as without the filter.
    assert USE in filtered or DO_NOT_USE in filtered
    assert filtered == provider.prefetch(QUERY)


def test_provider_resolves_trust_inside_the_requested_session(beam, monkeypatch):
    for content in (USE, DO_NOT_USE, ARTIFACTS):
        _remember(beam, content)
    beam.session_id = "hermes_home"
    recalls = _spy(monkeypatch, beam, "recall")
    gets = _spy(monkeypatch, beam, "get")

    block = _provider(beam).prefetch(QUERY, session_id="alpha")

    assert ARTIFACTS in block
    assert USE not in block
    assert DO_NOT_USE not in block
    assert len(recalls) == 1
    assert [session for session, _ in gets] == ["hermes_alpha"] * 2
    assert beam.session_id == "hermes_home"


def test_filter_off_reads_no_trust(beam, monkeypatch):
    for content in (USE, DO_NOT_USE):
        _remember(beam, content)
    gets = _spy(monkeypatch, beam, "get")
    monkeypatch.delenv(FLAG)

    assert _provider(beam).prefetch(QUERY)
    assert gets == []


def test_resolution_reads_only_opposing_rows_and_mutates_nothing(beam, monkeypatch):
    opposing = {_remember(beam, USE), _remember(beam, DO_NOT_USE)}
    _remember(beam, ARTIFACTS)
    _remember(beam, "Run pnpm audit for atlas builds.")
    rows = beam.recall(QUERY)
    assert len(rows) == 4
    before = copy.deepcopy(rows)
    changes = beam.conn.total_changes
    recalls = _spy(monkeypatch, beam, "recall")
    gets = _spy(monkeypatch, beam, "get")

    filter_context(rows, QUERY, resolve_missing_trust(rows, QUERY, beam))

    assert {args[0] for _, args in gets} == opposing
    assert len(gets) == 2
    assert recalls == []
    assert rows == before
    assert beam.conn.total_changes == changes


def test_global_row_from_another_session_is_proven(beam):
    _remember(beam, USE, scope="global")
    beam.session_id = "hermes_beta"
    _remember(beam, DO_NOT_USE)
    rows = beam.recall(QUERY)
    assert _contents(rows) == {USE, DO_NOT_USE}

    assert filter_context(rows, QUERY, resolve_missing_trust(rows, QUERY, beam)) == []


def test_row_outside_the_current_session_is_not_proven(beam):
    for content in (USE, DO_NOT_USE):
        _remember(beam, content)
    rows = beam.recall(QUERY)
    beam.session_id = "hermes_beta"

    assert resolve_missing_trust(rows, QUERY, beam) == {}


class StubBeam:
    """Serve fixed ``get`` results; any other access is an AttributeError."""

    session_id = "hermes_alpha"

    def __init__(self, stored):
        self.stored = stored
        self.reads = 0

    def get(self, memory_id):
        self.reads += 1
        result = self.stored.get(memory_id)
        if isinstance(result, Exception):
            raise result
        return result


def _recalled(memory_id, content, **extra):
    return {"id": memory_id, "content": content, "tier": "working", "scope": "session", **extra}


def _stored(memory_id, content, **extra):
    return {
        "id": memory_id, "content": content, "memory_store": "working",
        "scope": "session", "session_id": "hermes_alpha", "trust_tier": "STATED", **extra,
    }


@pytest.mark.parametrize("other", [
    None,
    RuntimeError("synthetic read failure"),
    _stored("b", DO_NOT_USE, id="c"),
    _stored("b", DO_NOT_USE, memory_store="episodic"),
    _stored("b", DO_NOT_USE + " "),
    _stored("b", DO_NOT_USE, scope="global"),
    _stored("b", DO_NOT_USE, session_id="hermes_beta"),
    _stored("b", DO_NOT_USE, trust_tier=None),
    _stored("b", DO_NOT_USE, trust_tier="UNRECOGNIZED"),
], ids=["missing", "error", "id", "tier", "content", "scope", "session", "null-trust", "unknown-trust"])
def test_unproven_trust_never_hides_either_row(other):
    rows = [_recalled("a", USE), _recalled("b", DO_NOT_USE)]
    stub = StubBeam({"a": _stored("a", USE), "b": other})

    trust_by_row = resolve_missing_trust(rows, QUERY, stub)

    assert trust_by_row == {id(rows[0]): "STATED"}
    assert filter_context(rows, QUERY, trust_by_row) == rows


def test_exact_proof_and_explicit_trust_are_comparable():
    rows = [_recalled("a", USE), _recalled("b", DO_NOT_USE, trust_tier="STATED")]
    stub = StubBeam({"a": _stored("a", USE)})

    assert filter_context(rows, QUERY, resolve_missing_trust(rows, QUERY, stub)) == []
    assert stub.reads == 1  # Explicit trust needs no lookup.


def test_lookups_are_bounded():
    contents = [USE, DO_NOT_USE] * 20
    rows = [_recalled(str(i), content) for i, content in enumerate(contents)]
    stub = StubBeam({})

    assert resolve_missing_trust(rows, QUERY, stub) == {}
    assert stub.reads == 16


def test_two_argument_call_does_not_assume_equal_trust():
    rows = [_recalled("a", USE), _recalled("b", DO_NOT_USE)]

    assert filter_context(rows, QUERY) == rows
    # The live prompt needs no trust comparison.
    assert filter_context(rows, USE) == []


def test_unrecognized_explicit_tiers_are_not_evidence():
    rows = [_recalled("a", USE, trust_tier="unknown"), _recalled("b", DO_NOT_USE, trust_tier="unknown")]
    assert filter_context(rows, QUERY) == rows

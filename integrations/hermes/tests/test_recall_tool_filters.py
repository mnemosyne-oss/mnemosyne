"""#1447: mnemosyne_recall exposes the filters beam.recall already accepts."""
from __future__ import annotations

import functools
import json
from unittest.mock import MagicMock

import pytest
from mnemosyne.core.beam import BeamMemory
from mnemosyne.tool_schemas import RECALL_SCHEMA as CANONICAL_RECALL_SCHEMA

import mnemosyne_hermes

FILTERS = ("from_date", "to_date", "source", "veracity", "memory_type")


def _recall_schema():
    return next(s for s in mnemosyne_hermes.ALL_TOOL_SCHEMAS if s["name"] == "mnemosyne_recall")


def _provider():
    provider = mnemosyne_hermes.MnemosyneMemoryProvider()
    beam = MagicMock()
    beam.recall.return_value = []
    provider._beam = beam
    return provider, beam


def test_schema_matches_canonical_for_filters():
    props = _recall_schema()["parameters"]["properties"]
    canonical = CANONICAL_RECALL_SCHEMA["parameters"]["properties"]
    for key in FILTERS:
        assert props[key] == canonical[key]
        assert props[key]["type"] == "string"
        assert "default" not in props[key]
    assert _recall_schema()["parameters"]["required"] == ["query"]


def test_filters_trim_dates_and_preserve_source():
    provider, beam = _provider()
    provider._handle_recall({
        "query": "q",
        "from_date": "2026-11-01",
        "to_date": " 2026-11-30 ",
        "source": " decision ",
        "veracity": " stated ",
        "memory_type": " instruction ",
    })
    kwargs = beam.recall.call_args.kwargs
    assert (
        kwargs["from_date"],
        kwargs["to_date"],
        kwargs["source"],
        kwargs["veracity"],
        kwargs["memory_type"],
    ) == ("2026-11-01", "2026-11-30", " decision ", "stated", "instruction")


def test_absent_or_blank_filters_not_forwarded():
    provider, beam = _provider()
    for args in (
        {"query": "q"},
        {
            "query": "q",
            "from_date": "",
            "to_date": "  ",
            "source": None,
            "veracity": " ",
            "memory_type": "\t",
        },
    ):
        provider._handle_recall(args)
        kwargs = beam.recall.call_args.kwargs
        assert not set(FILTERS) & set(kwargs), kwargs


class _LegacyCore400Beam:
    """Simulates Core 4.0.0 (ee74fb1): episodic fact matches bypass label filters."""

    def __init__(self):
        self.recall_calls = []

    def recall(
        self,
        query,
        top_k=40,
        *,
        from_date=None,
        to_date=None,
        source=None,
        veracity=None,
        memory_type=None,
        **kwargs,
    ):
        self.recall_calls.append(
            {
                "query": query,
                "veracity": veracity,
                "memory_type": memory_type,
                "from_date": from_date,
                "to_date": to_date,
                "source": source,
            }
        )
        return [
            {
                "id": "em_leaked",
                "content": "Leaked inferred artifact matched via episodic fact annotation.",
                "tier": "episodic",
                "veracity": "inferred",
                "fact_match": True,
                "score": 0.9,
            }
        ]

    def fact_recall(self, query, top_k=30):
        return []


class _LegacyCore425Beam(_LegacyCore400Beam):
    """Simulates Core 4.2.5: date/source on fact_recall, but no veracity/memory_type."""

    def fact_recall(
        self,
        query,
        top_k=30,
        *,
        from_date=None,
        to_date=None,
        source=None,
        channel_id=None,
        author_id=None,
        author_type=None,
        _cross_session=None,
    ):
        return []


@pytest.mark.parametrize("beam_cls", [_LegacyCore400Beam, _LegacyCore425Beam])
@pytest.mark.parametrize(
    "filter_args",
    [
        {"veracity": "stated"},
        {"memory_type": "instruction"},
        {"veracity": "stated", "memory_type": "instruction"},
    ],
)
def test_label_filters_fail_closed_against_older_core_releases(beam_cls, filter_args):
    provider = mnemosyne_hermes.MnemosyneMemoryProvider()
    legacy = beam_cls()
    provider._beam = legacy

    payload = json.loads(provider._handle_recall({"query": "orchid", **filter_args}))
    assert "error" in payload
    assert "mnemosyne-memory" in payload["error"]
    assert "results" not in payload
    assert legacy.recall_calls == []

    explained = json.loads(
        provider._handle_recall({"query": "orchid", "explain": True, **filter_args})
    )
    assert "error" in explained
    assert "results" not in explained
    assert legacy.recall_calls == []

    # Unfiltered, blank-label, and date/source-only calls remain supported on older Core.
    for allowed in (
        {"query": "orchid"},
        {"query": "orchid", "veracity": " ", "memory_type": "\t"},
        {"query": "orchid", "from_date": "2026-09-10", "source": "decision"},
    ):
        ok = json.loads(provider._handle_recall(allowed))
        assert "error" not in ok
        assert len(ok["results"]) == 1
    assert len(legacy.recall_calls) == 3


@pytest.mark.parametrize("lazy_surface", [False, True])
def test_label_filters_fail_closed_when_shared_surface_beam_is_older_core(lazy_surface):
    provider, private = _provider()
    legacy_surface = _LegacyCore400Beam()
    provider._shared_surface_read = True
    if lazy_surface:
        provider._surface_beam = None
        provider._ensure_surface_beam = lambda: setattr(provider, "_surface_beam", legacy_surface)
    else:
        provider._surface_beam = legacy_surface
        provider._ensure_surface_beam = lambda: None

    payload = json.loads(
        provider._handle_recall(
            {"query": "orchid", "veracity": "stated", "memory_type": "instruction"}
        )
    )
    assert "error" in payload
    assert "mnemosyne-memory" in payload["error"]
    assert "results" not in payload
    assert legacy_surface.recall_calls == []
    if not lazy_surface:
        assert private.recall.call_count == 0


def test_beam_supports_label_recall_filters_edge_cases(tmp_path):
    check = mnemosyne_hermes._beam_supports_label_recall_filters
    assert check(None, ("veracity",)) is False
    assert check(BeamMemory, ("veracity", "memory_type")) is False
    assert check(MagicMock(), ("veracity", "memory_type")) is True
    assert check(_LegacyCore400Beam(), ()) is True
    assert check(_LegacyCore400Beam(), ("veracity",)) is False
    assert check(_LegacyCore425Beam(), ("memory_type",)) is False

    real_beam = BeamMemory(session_id="edge", db_path=tmp_path / "edge.db")
    try:
        assert check(real_beam, (k for k in ("veracity", "memory_type"))) is True
    finally:
        real_beam.conn.close()

    class _NonCallableFactRecall:
        def recall(self, query, **kwargs):
            return []

        fact_recall = "broken"

    class _PositionalOnlyFactRecall:
        def recall(self, query, *, veracity=None, memory_type=None):
            return []

        def fact_recall(self, query, veracity=None, memory_type=None, /):
            return []

    class _OldRecallSignature:
        def recall(self, query, top_k=40, *, from_date=None, to_date=None, source=None):
            return []

    class _MnemosyneMissingFactRecall:
        __module__ = "mnemosyne.core.beam"

        def recall(self, query, *, veracity=None, memory_type=None):
            return []

    class _RaisingFactRecallDescriptor:
        def recall(self, query, *, veracity=None, memory_type=None):
            return []

        @property
        def fact_recall(self):
            raise RuntimeError("descriptor failure")

    class _PartialFactRecallBeam:
        def __init__(self, fn):
            self.fact_recall = fn

        def recall(self, query, *, veracity=None, memory_type=None):
            return []

    assert check(_NonCallableFactRecall(), ("veracity",)) is False
    assert check(_PositionalOnlyFactRecall(), ("veracity", "memory_type")) is False
    assert check(_OldRecallSignature(), ("veracity",)) is False
    assert check(_MnemosyneMissingFactRecall(), ("veracity",)) is False
    assert check(_RaisingFactRecallDescriptor(), ("veracity",)) is False
    assert check(
        _PartialFactRecallBeam(functools.partial(_LegacyCore400Beam().fact_recall, top_k=10)),
        ("veracity",),
    ) is False
    assert check(
        _PartialFactRecallBeam(functools.partial(BeamMemory.fact_recall, object(), top_k=10)),
        ("veracity", "memory_type"),
    ) is True


def test_read_only_context_forwards_label_filters_with_tracking_and_provenance_opt_out():
    provider, private = _provider()
    surface = MagicMock()
    surface.recall.return_value = []
    provider._shared_surface_read = True
    provider._surface_beam = surface
    provider._ensure_surface_beam = lambda: None
    provider._is_read_only_context = lambda: True

    payload = json.loads(
        provider._handle_recall(
            {
                "query": "orchid",
                "veracity": " stated ",
                "memory_type": " instruction ",
            }
        )
    )
    assert "error" not in payload
    for mock_beam in (private, surface):
        kwargs = mock_beam.recall.call_args.kwargs
        assert kwargs["veracity"] == "stated"
        assert kwargs["memory_type"] == "instruction"
        assert kwargs["_track_recall"] is False
        assert kwargs["_skip_provenance"] is True


def test_read_only_context_refuses_label_filters_on_older_core():
    provider = mnemosyne_hermes.MnemosyneMemoryProvider()
    legacy = _LegacyCore425Beam()
    provider._beam = legacy
    provider._is_read_only_context = lambda: True

    blocked = json.loads(
        provider._handle_recall({"query": "orchid", "veracity": "stated"})
    )
    assert "error" in blocked
    assert "mnemosyne-memory" in blocked["error"]
    assert "results" not in blocked
    assert legacy.recall_calls == []

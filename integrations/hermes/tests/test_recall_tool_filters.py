"""#1447: mnemosyne_recall exposes the filters beam.recall already accepts."""
from __future__ import annotations

from unittest.mock import MagicMock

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

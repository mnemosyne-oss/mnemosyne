"""mnemosyne_shared_remember must persist the veracity it is given.

The schema advertises ``veracity`` for shared writes, but the handler never
forwarded it, so every shared row was stored as ``unknown``. These tests use a
real temporary shared DB and the public tool dispatcher; nothing is mocked.
"""

import inspect
import sqlite3
from contextlib import closing

import pytest

from mnemosyne.core.media_tool import remember_media_tool
from mnemosyne.mcp_tools import _TOOL_HANDLERS, get_tool_definitions, handle_tool_call

# Handlers that hand the whole arguments dict to another function read their
# properties there.
_DELEGATES = {"mnemosyne_remember_media": remember_media_tool}

# Properties read through a shared helper rather than by name in the handler.
_HELPER_READS = {"bank": "_resolve_bank(arguments)"}

# Known handlers that drop an advertised property. Each entry is a defect with
# its own fix; it is listed so this guard still catches every new one.
_KNOWN_DROPPED = {
    "mnemosyne_triple_add": {"valid_until", "supersede"},
}


@pytest.fixture
def shared_db(tmp_path, monkeypatch):
    path = tmp_path / "shared" / "mnemosyne.db"
    monkeypatch.setenv("MNEMOSYNE_SHARED_DB_PATH", str(path))
    monkeypatch.setenv("MNEMOSYNE_NO_EMBEDDINGS", "1")
    return path


def _stored_veracity(db_path, memory_id):
    with closing(sqlite3.connect(db_path)) as conn:
        row = conn.execute(
            "SELECT veracity FROM working_memory WHERE id = ?", (memory_id,)
        ).fetchone()
    assert row is not None, f"no working_memory row for {memory_id}"
    return row[0]


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        ("stated", "stated"),
        ("inferred", "inferred"),
        ("tool", "tool"),
        ("imported", "imported"),
        ("unknown", "unknown"),
        ("bogus", "unknown"),
    ],
)
def test_shared_remember_preserves_veracity(shared_db, given, expected):
    stored = handle_tool_call(
        "mnemosyne_shared_remember",
        {"content": f"Shared veracity probe {given}", "kind": "meta", "veracity": given},
    )
    assert stored["status"] == "stored_shared", stored
    memory_id = stored["memory_id"]

    assert _stored_veracity(shared_db, memory_id) == expected

    recalled = handle_tool_call(
        "mnemosyne_shared_recall", {"query": f"veracity probe {given}", "limit": 10}
    )
    match = [r for r in recalled["results"] if r.get("id") == memory_id]
    assert match, recalled
    assert match[0]["veracity"] == expected


def test_shared_remember_defaults_veracity_to_unknown(shared_db):
    stored = handle_tool_call(
        "mnemosyne_shared_remember", {"content": "Shared veracity default probe"}
    )
    assert stored["status"] == "stored_shared", stored
    assert _stored_veracity(shared_db, stored["memory_id"]) == "unknown"


def test_every_schema_property_reaches_handler():
    """Each advertised tool property must be read by its handler.

    A property the schema offers but the handler never reads is silently
    discarded, which is how ``shared_remember`` lost ``veracity``.
    """
    dropped = {}
    for tool in get_tool_definitions():
        name = tool["name"]
        schema = tool.get("input_schema") or tool.get("inputSchema") or {}
        source = inspect.getsource(_TOOL_HANDLERS[name])
        if name in _DELEGATES:
            source += inspect.getsource(_DELEGATES[name])
        for prop in schema.get("properties", {}):
            if f'"{prop}"' in source or f"'{prop}'" in source:
                continue
            if prop in _HELPER_READS and _HELPER_READS[prop] in source:
                continue
            if prop in _KNOWN_DROPPED.get(name, set()):
                continue
            dropped.setdefault(name, []).append(prop)
    assert dropped == {}, f"schema properties no handler reads: {dropped}"


def test_known_dropped_entries_are_still_dropped():
    """Remove a _KNOWN_DROPPED entry once its handler reads the property."""
    for name, props in _KNOWN_DROPPED.items():
        source = inspect.getsource(_TOOL_HANDLERS[name])
        for prop in props:
            assert f'"{prop}"' not in source and f"'{prop}'" not in source, (
                f"{name} now reads {prop!r}; drop it from _KNOWN_DROPPED"
            )

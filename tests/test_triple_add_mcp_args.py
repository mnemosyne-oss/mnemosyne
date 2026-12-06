"""mnemosyne_triple_add must forward valid_until and supersede (#1457).

TRIPLE_ADD_SCHEMA advertises both properties and TripleStore.add accepts
both, but the MCP handler's TripleStore branch dropped them: an explicit
expiry was stored as NULL, and ``supersede: false`` was ignored, so a second
value for the same subject+predicate closed the first.

These tests drive the real handler with MNEMOSYNE_DATA_DIR pinned to
tmp_path and read the rows back from the bank DB the handler wrote to.
"""
from __future__ import annotations

import sqlite3

import pytest


@pytest.fixture()
def triple_add(tmp_path, monkeypatch):
    monkeypatch.setenv("MNEMOSYNE_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("MNEMOSYNE_NO_EMBEDDINGS", "1")

    from mnemosyne.mcp_tools import _create_instance, handle_tool_call

    def add(**arguments):
        result = handle_tool_call("mnemosyne_triple_add", arguments)
        assert result["status"] == "added", result
        assert result["store"] == "triples", result
        return result

    def rows(subject):
        mem = _create_instance(bank="default")
        db_path = mem.beam.db_path if hasattr(mem.beam, "db_path") else mem.db_path
        with sqlite3.connect(db_path) as conn:
            return conn.execute(
                "SELECT predicate, object, valid_until FROM triples "
                "WHERE subject = ? ORDER BY rowid",
                (subject,),
            ).fetchall()

    return add, rows


def test_valid_until_is_stored(triple_add):
    add, rows = triple_add
    add(subject="alice", predicate="works_at", object="Acme", valid_until="2027-01-01")
    assert rows("alice") == [("works_at", "Acme", "2027-01-01")]


def test_empty_valid_until_stores_no_expiry(triple_add):
    add, rows = triple_add
    add(subject="alice", predicate="works_at", object="Acme", valid_until="")
    assert rows("alice") == [("works_at", "Acme", None)]


def test_supersede_false_keeps_prior_values_open(triple_add):
    add, rows = triple_add
    add(subject="alice", predicate="speaks", object="English", supersede=False)
    add(subject="alice", predicate="speaks", object="French", supersede=False)
    assert rows("alice") == [("speaks", "English", None), ("speaks", "French", None)]


def test_supersede_defaults_to_closing_prior_value(triple_add):
    add, rows = triple_add
    add(subject="alice", predicate="lives_in", object="Paris", valid_from="2026-01-01")
    add(subject="alice", predicate="lives_in", object="Berlin", valid_from="2026-06-01")
    assert rows("alice") == [
        ("lives_in", "Paris", "2026-06-01"),
        ("lives_in", "Berlin", None),
    ]


def test_backdated_write_keeps_the_later_value_intact(triple_add):
    add, rows = triple_add
    add(subject="alice", predicate="works_at", object="Acme",
        valid_from="2026-12-01", valid_until="2027-01-01")
    add(subject="alice", predicate="works_at", object="Beta", valid_from="2026-06-01")
    assert rows("alice") == [
        ("works_at", "Acme", "2027-01-01"),
        ("works_at", "Beta", "2026-12-01"),
    ]


def test_supersede_closes_a_prior_value_with_a_later_expiry(triple_add):
    add, rows = triple_add
    add(subject="alice", predicate="works_at", object="Acme",
        valid_from="2026-01-01", valid_until="2027-01-01")
    add(subject="alice", predicate="works_at", object="Beta", valid_from="2026-12-01")
    assert rows("alice") == [
        ("works_at", "Acme", "2026-12-01"),
        ("works_at", "Beta", None),
    ]

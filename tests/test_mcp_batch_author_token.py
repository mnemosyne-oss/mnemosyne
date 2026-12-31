"""Regression: per-operation batch author_id cannot spoof an MCP token identity."""

from __future__ import annotations

import pytest

from mnemosyne.mcp_tools import _create_instance, handle_tool_call


@pytest.fixture
def token_env(tmp_path, monkeypatch):
    monkeypatch.setenv("MNEMOSYNE_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("MNEMOSYNE_AUTHOR_ID", raising=False)
    monkeypatch.delenv("MNEMOSYNE_AUTHOR_TYPE", raising=False)
    monkeypatch.setattr(
        "mnemosyne.runtime_context.get_request_token_name", lambda: "token-A"
    )
    return tmp_path


@pytest.fixture
def plain_env(tmp_path, monkeypatch):
    monkeypatch.setenv("MNEMOSYNE_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("MNEMOSYNE_AUTHOR_ID", raising=False)
    monkeypatch.delenv("MNEMOSYNE_AUTHOR_TYPE", raising=False)
    monkeypatch.setattr(
        "mnemosyne.runtime_context.get_request_token_name", lambda: None
    )
    return tmp_path


def _row_for(text):
    mem = _create_instance(bank="default")
    try:
        return mem.beam.conn.execute(
            "SELECT author_id, author_type FROM working_memory WHERE content = ?",
            (text,),
        ).fetchone()
    finally:
        mem.conn.close()


def _count_rows(text):
    mem = _create_instance(bank="default")
    try:
        return mem.beam.conn.execute(
            "SELECT COUNT(*) FROM working_memory WHERE content = ?", (text,)
        ).fetchone()[0]
    finally:
        mem.conn.close()


def test_batch_conflicting_operation_author_rejected_before_write(token_env):
    with pytest.raises(ValueError, match="conflicts with the authenticated identity"):
        handle_tool_call("mnemosyne_batch", {
            "operations": [
                {"action": "remember", "content": "spoofed batch row",
                 "author_id": "token-B"},
            ],
        })
    assert _count_rows("spoofed batch row") == 0


def test_batch_conflicting_operation_author_rejected_in_dry_run(token_env):
    mem = _create_instance(bank="default")
    try:
        ok = handle_tool_call("mnemosyne_batch", {
            "dry_run": True,
            "operations": [
                {"action": "remember", "content": "dry run allowed",
                 "author_id": "token-A"},
            ],
        })
        assert ok["status"] == "dry_run", ok
        result = handle_tool_call("mnemosyne_batch", {
            "dry_run": True,
            "operations": [
                {"action": "remember", "content": "spoofed dry run",
                 "author_id": "token-B"},
            ],
        })
        assert result["status"] == "error"
        assert result["error"] == "preview_unavailable"
    finally:
        mem.conn.close()
    assert _count_rows("spoofed dry run") == 0


def test_batch_matching_operation_author_allowed(token_env):
    result = handle_tool_call("mnemosyne_batch", {
        "operations": [
            {"action": "remember", "content": "matched token row",
             "author_id": "token-A"},
        ],
    })
    assert result["status"] == "ok", result
    mem = _create_instance(bank="default")
    try:
        row = mem.beam.conn.execute(
            "SELECT author_id FROM working_memory WHERE content = ?",
            ("matched token row",),
        ).fetchone()
        assert row[0] == "token-A"
    finally:
        mem.conn.close()


def test_batch_type_only_operation_keeps_token_author(token_env):
    result = handle_tool_call("mnemosyne_batch", {
        "operations": [
            {"action": "remember", "content": "type only token row",
             "author_type": "human"},
        ],
    })
    assert result["status"] == "ok", result
    mem = _create_instance(bank="default")
    try:
        row = mem.beam.conn.execute(
            "SELECT author_id, author_type FROM working_memory WHERE content = ?",
            ("type only token row",),
        ).fetchone()
        assert tuple(row) == ("token-A", "human")
    finally:
        mem.conn.close()


def test_mcp_remember_duplicate_replaces_explicit_author(plain_env):
    first = handle_tool_call("mnemosyne_remember", {
        "content": "duplicate mcp remember",
        "author_id": "alice",
        "author_type": "human",
    })
    assert first["status"] == "stored", first
    second = handle_tool_call("mnemosyne_remember", {
        "content": "duplicate mcp remember",
        "author_id": "bot",
        "author_type": "agent",
    })
    assert second["status"] == "stored", second
    assert tuple(_row_for("duplicate mcp remember")) == ("bot", "agent")


def test_mcp_batch_duplicate_replaces_explicit_batch_author(plain_env):
    first = handle_tool_call("mnemosyne_batch", {
        "author_id": "alice",
        "author_type": "human",
        "operations": [
            {"action": "remember", "content": "duplicate mcp batch"},
        ],
    })
    assert first["status"] == "ok", first
    second = handle_tool_call("mnemosyne_batch", {
        "author_id": "bot",
        "author_type": "agent",
        "operations": [
            {"action": "remember", "content": "duplicate mcp batch"},
        ],
    })
    assert second["status"] == "ok", second
    assert tuple(_row_for("duplicate mcp batch")) == ("bot", "agent")


def test_mcp_remember_type_only_keeps_token_author(token_env):
    first = handle_tool_call("mnemosyne_remember", {
        "content": "type only mcp remember",
        "author_type": "human",
    })
    assert first["status"] == "stored", first
    assert tuple(_row_for("type only mcp remember")) == ("token-A", "human")

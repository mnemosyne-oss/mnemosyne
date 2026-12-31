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
    result = handle_tool_call("mnemosyne_batch", {
        "dry_run": True,
        "operations": [
            {"action": "remember", "content": "spoofed dry run",
             "author_id": "token-B"},
        ],
    })
    assert result["status"] == "error"
    assert result["error"] == "preview_unavailable"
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

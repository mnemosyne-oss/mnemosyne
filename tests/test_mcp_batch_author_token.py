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


@pytest.fixture
def env_author(tmp_path, monkeypatch):
    monkeypatch.setenv("MNEMOSYNE_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("MNEMOSYNE_AUTHOR_ID", "env-author")
    monkeypatch.setenv("MNEMOSYNE_AUTHOR_TYPE", "env-type")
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


def test_batch_valid_operation_before_conflict_writes_nothing(token_env):
    with pytest.raises(ValueError, match="conflicts with the authenticated identity"):
        handle_tool_call("mnemosyne_batch", {
            "operations": [
                {"action": "remember", "content": "valid before conflict",
                 "author_id": "token-A"},
                {"action": "remember", "content": "conflict after valid",
                 "author_id": "token-B"},
            ],
        })
    assert _count_rows("valid before conflict") == 0
    assert _count_rows("conflict after valid") == 0
    result = handle_tool_call("mnemosyne_batch", {
        "operations": [
            {"action": "remember", "content": "valid after rejection",
             "author_id": "token-A"},
        ],
    })
    assert result["status"] == "ok", result
    assert _count_rows("valid after rejection") == 1


def test_mcp_remember_explicit_half_is_null_with_env_defaults(env_author):
    id_only = handle_tool_call("mnemosyne_remember", {
        "content": "mcp id only env",
        "author_id": "explicit-id",
    })
    assert id_only["status"] == "stored", id_only
    assert tuple(_row_for("mcp id only env")) == ("explicit-id", None)
    type_only = handle_tool_call("mnemosyne_remember", {
        "content": "mcp type only env",
        "author_type": "explicit-type",
    })
    assert type_only["status"] == "stored", type_only
    assert tuple(_row_for("mcp type only env")) == (None, "explicit-type")


def test_mcp_batch_explicit_half_is_null_with_env_defaults(env_author):
    batch_id = handle_tool_call("mnemosyne_batch", {
        "author_id": "batch-default-id",
        "operations": [{"action": "remember", "content": "batch default id env"}],
    })
    assert batch_id["status"] == "ok", batch_id
    assert tuple(_row_for("batch default id env")) == ("batch-default-id", None)
    batch_type = handle_tool_call("mnemosyne_batch", {
        "author_type": "batch-default-type",
        "operations": [{"action": "remember", "content": "batch default type env"}],
    })
    assert batch_type["status"] == "ok", batch_type
    assert tuple(_row_for("batch default type env")) == (None, "batch-default-type")
    op_id = handle_tool_call("mnemosyne_batch", {
        "operations": [{
            "action": "remember", "content": "batch op id env",
            "author_id": "batch-op-id",
        }],
    })
    assert op_id["status"] == "ok", op_id
    assert tuple(_row_for("batch op id env")) == ("batch-op-id", None)
    op_type = handle_tool_call("mnemosyne_batch", {
        "operations": [{
            "action": "remember", "content": "batch op type env",
            "author_type": "batch-op-type",
        }],
    })
    assert op_type["status"] == "ok", op_type
    assert tuple(_row_for("batch op type env")) == (None, "batch-op-type")


def test_mcp_batch_same_call_precedence_and_isolation(env_author):
    result = handle_tool_call("mnemosyne_batch", {
        "author_id": "batch-default",
        "author_type": "batch-default-type",
        "operations": [
            {"action": "remember", "content": "mixed batch id only",
             "author_id": "op-id"},
            {"action": "remember", "content": "mixed batch type only",
             "author_type": "op-type"},
            {"action": "remember", "content": "mixed batch unstamped"},
        ],
    })
    assert result["status"] == "ok", result
    expected = {
        "mixed batch id only": ("op-id", None),
        "mixed batch type only": (None, "op-type"),
        "mixed batch unstamped": ("batch-default", "batch-default-type"),
    }
    for content, pair in expected.items():
        assert tuple(_row_for(content)) == pair


def test_mcp_unstamped_duplicate_preserves_author(env_author):
    first = handle_tool_call("mnemosyne_remember", {
        "content": "unstamped duplicate remember",
        "author_id": "alice",
        "author_type": "human",
    })
    assert first["status"] == "stored", first
    second = handle_tool_call("mnemosyne_remember", {
        "content": "unstamped duplicate remember",
    })
    assert second["status"] == "stored", second
    assert tuple(_row_for("unstamped duplicate remember")) == ("alice", "human")
    first_batch = handle_tool_call("mnemosyne_batch", {
        "author_id": "alice",
        "author_type": "human",
        "operations": [{"action": "remember", "content": "unstamped duplicate batch"}],
    })
    assert first_batch["status"] == "ok", first_batch
    second_batch = handle_tool_call("mnemosyne_batch", {
        "operations": [{"action": "remember", "content": "unstamped duplicate batch"}],
    })
    assert second_batch["status"] == "ok", second_batch
    assert tuple(_row_for("unstamped duplicate batch")) == ("alice", "human")

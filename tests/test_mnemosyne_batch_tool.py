import json
from pathlib import Path

import pytest

from hermes_memory_provider import MnemosyneMemoryProvider
from mnemosyne.core.beam import BeamMemory


def _beam(tmp_path):
    return BeamMemory(session_id="test_provider", db_path=Path(tmp_path) / "test.db")


def _provider(tmp_path):
    provider = MnemosyneMemoryProvider()
    provider._beam = _beam(tmp_path)
    provider._session_id = "test_provider"
    provider._agent_context = "primary"
    return provider


def _count_matching(beam, text):
    row = beam.conn.execute(
        "SELECT COUNT(*) FROM working_memory WHERE content = ?",
        (text,),
    ).fetchone()
    return row[0]


def test_batch_schema_registered_and_dispatches(tmp_path):
    provider = _provider(tmp_path)
    names = {schema["name"] for schema in provider.get_tool_schemas()}
    assert "mnemosyne_batch" in names

    result = json.loads(provider.handle_tool_call("mnemosyne_batch", {
        "operations": [{"action": "remember", "content": "batch dispatch"}],
    }))
    assert result["status"] == "ok"
    assert result["results"][0]["status"] == "stored"


def test_batch_multiple_remember_returns_ids(tmp_path):
    provider = _provider(tmp_path)
    result = json.loads(provider.handle_tool_call("mnemosyne_batch", {
        "operations": [
            {"action": "remember", "content": "batch alpha"},
            {"action": "remember", "content": "batch beta"},
        ],
    }))

    assert result["status"] == "ok"
    ids = [item["memory_id"] for item in result["results"]]
    assert len(ids) == 2
    assert all(ids)
    assert provider._beam.get(ids[0])["content"] == "batch alpha"
    assert provider._beam.get(ids[1])["content"] == "batch beta"


def test_batch_update_and_invalidate(tmp_path):
    provider = _provider(tmp_path)
    update_id = provider._beam.remember("batch old", importance=0.3)
    invalidate_id = provider._beam.remember("batch expires", importance=0.3)

    result = json.loads(provider.handle_tool_call("mnemosyne_batch", {
        "operations": [
            {"action": "update", "memory_id": update_id, "content": "batch new", "importance": "0.8"},
            {"action": "invalidate", "memory_id": invalidate_id},
        ],
    }))

    assert result["status"] == "ok"
    assert [item["status"] for item in result["results"]] == ["updated", "invalidated"]
    updated = provider._beam.get(update_id)
    assert updated["content"] == "batch new"
    assert updated["importance"] == 0.8
    invalidated = provider._beam.conn.execute(
        "SELECT valid_until FROM working_memory WHERE id = ?",
        (invalidate_id,),
    ).fetchone()
    assert invalidated[0]


def test_batch_update_then_invalidate_with_replacement_preserves_outer_transaction(tmp_path):
    provider = _provider(tmp_path)
    target_id = provider._beam.remember("batch replacement target", importance=0.3)
    replacement_id = provider._beam.remember("batch replacement", importance=0.3)

    result = json.loads(provider.handle_tool_call("mnemosyne_batch", {
        "operations": [
            {
                "action": "update",
                "memory_id": target_id,
                "content": "batch replacement target updated",
            },
            {
                "action": "invalidate",
                "memory_id": target_id,
                "replacement_id": replacement_id,
            },
        ],
    }))

    assert result["status"] == "ok"
    assert [item["status"] for item in result["results"]] == ["updated", "invalidated"]
    target = provider._beam.get(target_id)
    assert target["content"] == "batch replacement target updated"
    row = provider._beam.conn.execute(
        "SELECT valid_until, superseded_by FROM working_memory WHERE id = ?", (target_id,)
    ).fetchone()
    assert row[0] is not None
    assert row[1] == replacement_id


def test_batch_extract_remember_uses_provider_default_scope(tmp_path):
    provider = _provider(tmp_path)
    provider._default_scope = "session"

    result = json.loads(provider.handle_tool_call("mnemosyne_batch", {
        "operations": [
            {"action": "remember", "content": "scope parity extract", "extract": True},
        ],
    }))

    assert result["status"] == "ok"
    memory_id = result["results"][0]["memory_id"]
    row = provider._beam.conn.execute(
        "SELECT scope FROM working_memory WHERE id = ?",
        (memory_id,),
    ).fetchone()
    assert row[0] == "session"


def test_batch_failure_rolls_back_earlier_remember(tmp_path):
    provider = _provider(tmp_path)
    result = json.loads(provider.handle_tool_call("mnemosyne_batch", {
        "operations": [
            {"action": "remember", "content": "rollback me"},
            {"action": "update", "memory_id": "missing", "content": "x"},
        ],
    }))

    assert result["status"] == "error"
    assert result["failed_index"] == 1
    assert result["action"] == "update"
    assert _count_matching(provider._beam, "rollback me") == 0


def test_batch_failure_rolls_back_earlier_update(tmp_path):
    provider = _provider(tmp_path)
    memory_id = provider._beam.remember("before update", importance=0.3)

    result = json.loads(provider.handle_tool_call("mnemosyne_batch", {
        "operations": [
            {"action": "update", "memory_id": memory_id, "content": "after update"},
            {"action": "forget", "memory_id": "missing"},
        ],
    }))

    assert result["status"] == "error"
    assert result["failed_index"] == 1
    assert result["action"] == "forget"
    assert provider._beam.get(memory_id)["content"] == "before update"


@pytest.mark.parametrize("rejected_action", ["remember", "update"])
def test_batch_policy_rejection_rolls_back_all_operations(
    tmp_path, rejected_action
):
    from mnemosyne.batch_tool import apply_beam_batch, validate_batch_operations
    from mnemosyne.core.filters import WritePolicySnapshot

    beam = _beam(tmp_path)
    target_id = beam.remember("unchanged update target")
    rejected = {
        "action": rejected_action,
        "content": "ISSUE821 rejected batch content",
    }
    if rejected_action == "update":
        rejected["memory_id"] = target_id
    normalized = validate_batch_operations([
        {"action": "remember", "content": "must roll back"},
        rejected,
    ])

    result = apply_beam_batch(
        beam,
        normalized,
        write_policy=WritePolicySnapshot((r"^ISSUE821",), "strict"),
    )

    assert result == {
        "status": "error",
        "error": "batch_failed",
        "failed_index": 1,
        "action": rejected_action,
    }
    assert _count_matching(beam, "must roll back") == 0
    assert beam.get(target_id)["content"] == "unchanged update target"


def test_batch_audit_events_emit_only_after_successful_commit(tmp_path):
    provider = _provider(tmp_path)
    events = []
    provider._audit_event = lambda name, **kwargs: events.append((name, kwargs))

    failed = json.loads(provider.handle_tool_call("mnemosyne_batch", {
        "operations": [
            {"action": "remember", "content": "audit rollback"},
            {"action": "update", "memory_id": "missing", "content": "x"},
        ],
    }))
    assert failed["status"] == "error"
    assert events == []

    ok = json.loads(provider.handle_tool_call("mnemosyne_batch", {
        "operations": [
            {"action": "remember", "content": "audit commit"},
        ],
    }))
    assert ok["status"] == "ok"
    assert [event[0] for event in events] == ["remember"]


def test_batch_audit_failure_after_commit_preserves_success(tmp_path, caplog):
    provider = _provider(tmp_path)
    canary = "/private/audit/path\ncanary"

    def fail_audit(action, **_kwargs):
        raise RuntimeError(canary)

    provider._audit_event = fail_audit
    result = json.loads(provider.handle_tool_call("mnemosyne_batch", {
        "operations": [
            {"action": "remember", "content": "audit failure stays committed"},
        ],
    }))

    assert result["status"] == "ok"
    memory_id = result["results"][0]["memory_id"]
    assert provider._beam is not None
    assert provider._beam.get(memory_id)["content"] == "audit failure stays committed"
    assert "mnemosyne_batch audit publication failed" in caplog.text
    assert canary not in caplog.text


def test_mcp_wrapper_replay_failure_after_commit_preserves_success(
    tmp_path, monkeypatch, caplog
):
    from mnemosyne import mcp_tools

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("MNEMOSYNE_DATA_DIR", str(tmp_path / "data"))
    canary = "/private/replay/path\ncanary"

    def fail_replay(self):
        raise RuntimeError(canary)

    monkeypatch.setattr(mcp_tools._WrapperBatchAdapter, "replay_wrapper_events", fail_replay)
    result = mcp_tools.handle_tool_call("mnemosyne_batch", {
        "operations": [
            {"action": "remember", "content": "replay failure stays committed"},
        ],
    })

    assert result is not None
    assert result["status"] == "ok"
    memory_id = result["results"][0]["memory_id"]
    memory = mcp_tools._create_instance(bank="default")
    assert memory.beam.get(memory_id)["content"] == "replay failure stays committed"
    assert "mnemosyne_batch wrapper replay failed" in caplog.text
    assert canary not in caplog.text


def test_batch_dry_run_writes_nothing(tmp_path):
    provider = _provider(tmp_path)
    existing_id = provider._beam.remember("dry existing", importance=0.3)
    result = json.loads(provider.handle_tool_call("mnemosyne_batch", {
        "dry_run": True,
        "operations": [
            {"action": "remember", "content": "dry new"},
            {"action": "update", "memory_id": existing_id, "content": "dry changed"},
        ],
    }))

    assert result["status"] == "dry_run"
    assert [item["status"] for item in result["results"]] == ["would_store", "would_update"]
    assert _count_matching(provider._beam, "dry new") == 0
    assert provider._beam.get(existing_id)["content"] == "dry existing"


def test_batch_unknown_action_rejected_before_mutation(tmp_path):
    provider = _provider(tmp_path)
    result = json.loads(provider.handle_tool_call("mnemosyne_batch", {
        "operations": [
            {"action": "remember", "content": "should not write"},
            {"action": "search", "query": "x"},
        ],
    }))

    assert result["status"] == "error"
    assert result["failed_index"] == 1
    assert _count_matching(provider._beam, "should not write") == 0


def test_batch_explicit_null_op_author_falls_back_to_default(tmp_path, monkeypatch):
    """#926 (CodeRabbit F3): explicit null op authors must NOT defeat the
    batch default.

    ``validate_batch_operations`` copies the whole op into ``payload``, so a
    payload carrying ``author_id: None`` used to hit
    ``payload.get("author_id", default)`` -> None (key present, value null)
    and clobber the resolved batch/env default. The lookup must use
    ``payload.get("author_id") or default`` (same for author_type).
    """
    provider = _provider(tmp_path)
    monkeypatch.setenv("MNEMOSYNE_AUTHOR_ID", "batch-default-author")
    monkeypatch.setenv("MNEMOSYNE_AUTHOR_TYPE", "profile")
    result = json.loads(provider.handle_tool_call("mnemosyne_batch", {
        "operations": [
            {"action": "remember", "content": "explicit null op author",
             "author_id": None, "author_type": None},
        ],
    }))

    assert result["status"] == "ok"
    memory_id = result["results"][0]["memory_id"]
    row = provider._beam.conn.execute(
        "SELECT author_id, author_type FROM working_memory WHERE id = ?",
        (memory_id,),
    ).fetchone()
    assert tuple(row) == ("batch-default-author", "profile"), tuple(row)


def test_batch_half_authored_op_does_not_mix_batch_default_type(tmp_path, monkeypatch):
    """A per-op author stamp is atomic: an explicit ``author_id`` keeps its
    (missing/null) type instead of borrowing the batch/env ``author_type``.
    Mixing halves of two identities is what the consolidation path rejects."""
    provider = _provider(tmp_path)
    monkeypatch.setenv("MNEMOSYNE_AUTHOR_ID", "batch-default-author")
    monkeypatch.setenv("MNEMOSYNE_AUTHOR_TYPE", "profile")
    result = json.loads(provider.handle_tool_call("mnemosyne_batch", {
        "operations": [
            {"action": "remember", "content": "op author, null type",
             "author_id": "op-author", "author_type": None},
        ],
    }))

    assert result["status"] == "ok"
    memory_id = result["results"][0]["memory_id"]
    row = provider._beam.conn.execute(
        "SELECT author_id, author_type FROM working_memory WHERE id = ?",
        (memory_id,),
    ).fetchone()
    assert tuple(row) == ("op-author", None), tuple(row)


def test_batch_partial_op_stamp_does_not_borrow_beam_identity(tmp_path):
    """A populated Beam identity must not fill an explicit missing half."""
    provider = _provider(tmp_path)
    provider._beam.author_id = "reader"
    provider._beam.author_type = "profile"
    result = json.loads(provider.handle_tool_call("mnemosyne_batch", {
        "operations": [
            {"action": "remember", "content": "partial op stamp",
             "author_id": "op"},
        ],
    }))
    assert result["status"] == "ok"
    memory_id = result["results"][0]["memory_id"]
    row = provider._beam.conn.execute(
        "SELECT author_id, author_type FROM working_memory WHERE id = ?",
        (memory_id,),
    ).fetchone()
    assert tuple(row) == ("op", None), tuple(row)
    assert (provider._beam.author_id, provider._beam.author_type) == ("reader", "profile")


def test_batch_requires_exact_ids_for_destructive_ops(tmp_path):
    provider = _provider(tmp_path)
    for action in ("update", "forget", "invalidate"):
        op = {"action": action}
        if action == "update":
            op["content"] = "x"
        result = json.loads(provider.handle_tool_call("mnemosyne_batch", {
            "operations": [op],
        }))
        assert result["status"] == "error"
        assert result["failed_index"] == 0
        assert result["action"] == action

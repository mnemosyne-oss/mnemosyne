"""Regression tests for issue #1407: sleep() must not leak session-scoped rows into global summaries."""

import sqlite3
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from mnemosyne.core import llm_conflict_detector as lcd
from mnemosyne.core.beam import BeamMemory


def test_sleep_separates_session_and_global_rows_sharing_a_source(tmp_path, monkeypatch):
    monkeypatch.setenv("MNEMOSYNE_NO_EMBEDDINGS", "1")
    monkeypatch.setenv("MNEMOSYNE_LLM_ENABLED", "false")
    db_path = str(tmp_path / "mixed_scope.db")

    writer = BeamMemory(session_id="thread-alpha", db_path=db_path)
    other = BeamMemory(session_id="thread-beta", db_path=db_path)
    writer.remember(
        "Private launch codename SAPPHIRE for the alpha team",
        source="conversation",
        scope="session",
    )
    writer.remember(
        "Public lunch choice is noodles on Friday",
        source="conversation",
        scope="global",
    )

    conn = sqlite3.connect(db_path)
    before_episodic = conn.execute("SELECT id, session_id, scope FROM episodic_memory").fetchall()
    before_claims = conn.execute(
        "SELECT id, consolidated_at, consolidation_claimed_at FROM working_memory ORDER BY id"
    ).fetchall()
    conn.close()

    preview = writer.sleep(dry_run=True, force=True)
    assert preview["status"] == "dry_run"
    assert preview["items_consolidated"] == 2
    assert preview["summaries_created"] == 2

    conn = sqlite3.connect(db_path)
    after_dry_episodic = conn.execute("SELECT id, session_id, scope FROM episodic_memory").fetchall()
    after_dry_claims = conn.execute(
        "SELECT id, consolidated_at, consolidation_claimed_at FROM working_memory ORDER BY id"
    ).fetchall()
    conn.close()

    assert before_episodic == []
    assert after_dry_episodic == []
    assert before_claims == after_dry_claims
    assert all(c_at is None and cl_at is None for _, c_at, cl_at in after_dry_claims)

    result = writer.sleep(force=True)
    assert result["status"] == "consolidated"
    assert result["items_consolidated"] == 2
    assert result["summaries_created"] == 2

    conn = sqlite3.connect(db_path)
    rows = conn.execute(
        "SELECT id, session_id, scope, content FROM episodic_memory WHERE session_id = ? ORDER BY scope",
        ("thread-alpha",),
    ).fetchall()
    conn.close()

    by_scope = {scope: (row_id, sess_id, content) for row_id, sess_id, scope, content in rows}
    assert set(by_scope) == {"global", "session"}

    session_summary_id, session_owner, session_content = by_scope["session"]
    global_summary_id, global_owner, global_content = by_scope["global"]
    assert session_owner == "thread-alpha"
    assert global_owner == "thread-alpha"
    assert "SAPPHIRE" in session_content
    assert "noodles" not in session_content
    assert "noodles" in global_content
    assert "SAPPHIRE" not in global_content

    # Negative leak checks across full recall and episodic-only recall
    private_hits = other.recall("SAPPHIRE launch codename", top_k=10)
    assert not any("SAPPHIRE" in (h.get("content") or "") for h in private_hits)
    private_summary_hits = other.recall(
        "SAPPHIRE launch codename", top_k=10, source="sleep_consolidation"
    )
    assert {h["id"] for h in private_summary_hits} == set()

    # Positive episodic summary visibility checks by exact summary ID
    other_global_summaries = other.recall(
        "noodles Friday lunch", top_k=10, source="sleep_consolidation"
    )
    assert global_summary_id in {h["id"] for h in other_global_summaries}
    assert session_summary_id not in {h["id"] for h in other_global_summaries}

    owner_private_summaries = writer.recall(
        "SAPPHIRE launch codename", top_k=10, source="sleep_consolidation"
    )
    assert session_summary_id in {h["id"] for h in owner_private_summaries}

    owner_global_summaries = writer.recall(
        "noodles Friday lunch", top_k=10, source="sleep_consolidation"
    )
    assert global_summary_id in {h["id"] for h in owner_global_summaries}


@pytest.mark.parametrize(
    "older_scope,newer_scope,verdict,expected_calls,expected_resolved,scenario",
    [
        pytest.param("session", "global", True, 1, 1, "normal", id="session-to-global"),
        pytest.param(None, "global", True, 1, 1, "normal", id="legacy-null-to-global"),
        pytest.param("global", "session", True, 0, 0, "normal", id="global-to-session"),
        pytest.param("session", "global", False, 1, 0, "normal", id="negative-verdict"),
        pytest.param("session", "global", True, 1, 1, "empty-group", id="empty-private-group"),
        pytest.param("session", "global", True, 1, 0, "provenance-failure", id="provenance-rollback"),
    ],
)
def test_sleep_conflict_supersession_respects_scope(
    tmp_path, monkeypatch, caplog, older_scope, newer_scope, verdict, expected_calls,
    expected_resolved, scenario,
):
    monkeypatch.setenv("MNEMOSYNE_NO_EMBEDDINGS", "1")
    monkeypatch.setenv("MNEMOSYNE_LLM_ENABLED", "false")
    db_path = tmp_path / "conflict.db"
    writer = BeamMemory(session_id="owner", db_path=db_path)
    other = BeamMemory(session_id="other", db_path=db_path)
    private_text = "Orion launch window opens on Thursday at dawn. The SAPPHIRE rehearsal follows breakfast."
    global_text = "Friday evening is the revised window for the Orion launch. Rehearsal is cancelled."
    unrelated = "AMBER identifies the private budget worksheet."
    older_text = global_text if older_scope == "global" else private_text
    newer_text = global_text if newer_scope == "global" else private_text
    older_time = datetime.now(timezone.utc) - timedelta(days=4)
    rows = [
        ("older", older_text, "conversation", older_time.isoformat(), writer.session_id, older_scope, 0.8),
        ("newer", newer_text, "conversation", (older_time + timedelta(hours=5)).isoformat(),
         writer.session_id, newer_scope, 0.8),
    ]
    if scenario != "empty-group":
        rows.append(
            ("unrelated", unrelated, "conversation", (older_time + timedelta(hours=6)).isoformat(),
             writer.session_id, "session", 0.8)
        )
    writer.conn.executemany(
        "INSERT INTO working_memory (id,content,source,timestamp,session_id,scope,importance) VALUES (?,?,?,?,?,?,?)",
        rows,
    )
    if scenario == "provenance-failure":
        writer.conn.execute("""
            CREATE TRIGGER reject_scope_conflict_provenance BEFORE INSERT ON memory_validations
            WHEN NEW.validator = 'llm_conflict' AND EXISTS (
                SELECT 1 FROM working_memory
                WHERE id = NEW.memory_id AND superseded_by = 'newer' AND valid_until IS NOT NULL
            )
            BEGIN
                SELECT RAISE(ABORT, 'reject scope conflict provenance');
            END
        """)
    writer.conn.commit()
    monkeypatch.setattr(writer, "_embedding_map", lambda ids: {
        row_id: np.array([1.0, 0.0]) for row_id in ids if row_id in ("older", "newer")
    })
    monkeypatch.setattr(lcd, "LLM_CONFLICT_DETECTION_ENABLED", True)
    monkeypatch.setattr(lcd, "conflict_endpoint_is_safe", lambda: True)
    calls = []

    def validate(older, newer, **_kwargs):
        calls.append((older, newer))
        return verdict, 0.98, "Potentially mixed SAPPHIRE verdict text", "valid"

    monkeypatch.setattr(lcd, "validate_conflict_pair", validate)
    result = writer.sleep(force=True)

    assert calls == [(older_text, newer_text)] * expected_calls
    assert result["conflicts_resolved"] == expected_resolved
    assert result["conflicts_detected_only"] == expected_calls - expected_resolved
    older = writer.conn.execute(
        "SELECT valid_until, superseded_by, consolidation_claimed_at FROM working_memory WHERE id='older'"
    ).fetchone()
    assert (older["valid_until"] is not None) == bool(expected_resolved)
    assert older["superseded_by"] == ("newer" if expected_resolved else None)
    assert older["consolidation_claimed_at"] is None
    validations = writer.conn.execute("SELECT new_content FROM memory_validations").fetchall()
    assert [row["new_content"] for row in validations] == [global_text] * expected_resolved
    if scenario == "provenance-failure":
        assert "Conflict validation/persistence failed (IntegrityError)" in caplog.text
    summaries = {
        row["scope"]: (row["id"], row["content"])
        for row in writer.conn.execute("SELECT id, scope, content FROM episodic_memory")
    }
    if scenario == "empty-group":
        assert set(summaries) == {"global"}
        assert result["summaries_created"] == 1
    else:
        assert set(summaries) == {"global", "session"}
        assert result["summaries_created"] == 2
        assert "AMBER" in summaries["session"][1]
        assert ("SAPPHIRE" in summaries["session"][1]) is (not expected_resolved)
    assert "Friday" in summaries["global"][1]
    assert "SAPPHIRE" not in summaries["global"][1]
    visible = other.recall("Orion launch window", top_k=10, source="sleep_consolidation")
    assert {row["id"] for row in visible} == {summaries["global"][0]}
    assert not any("SAPPHIRE" in row["content"] for row in other.recall("SAPPHIRE rehearsal", top_k=10))


def test_sleep_keeps_single_scope_null_scope_and_all_sessions_isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("MNEMOSYNE_NO_EMBEDDINGS", "1")
    monkeypatch.setenv("MNEMOSYNE_LLM_ENABLED", "false")
    db_path = str(tmp_path / "null_scope.db")

    # Session 1: mixed legacy NULL-scope row + explicit session row + global row sharing a source
    null_writer = BeamMemory(session_id="thread-null", db_path=db_path)
    # Session 2: session-only control (second eligible private session)
    private_writer = BeamMemory(session_id="thread-private-only", db_path=db_path)
    # Session 3: global-only control
    global_writer = BeamMemory(session_id="thread-global-only", db_path=db_path)
    runner = BeamMemory(session_id="maintenance-runner", db_path=db_path)
    other = BeamMemory(session_id="thread-other", db_path=db_path)

    null_id = null_writer.remember(
        "Legacy secret token ORION99 stored with null scope",
        source="conversation",
        scope="session",
    )
    null_writer.conn.execute(
        "UPDATE working_memory SET scope = NULL WHERE id = ?",
        (null_id,),
    )
    null_writer.conn.commit()
    null_writer.remember(
        "Explicit private passcode VEGA88 stored with session scope",
        source="conversation",
        scope="session",
    )
    null_writer.remember(
        "Shared office wifi guest room",
        source="conversation",
        scope="global",
    )

    private_writer.remember(
        "Private roadmap codename PHOENIX42",
        source="notes",
        scope="session",
    )
    private_writer.remember(
        "Private budget target ATLAS77",
        source="notes",
        scope="session",
    )

    global_writer.remember(
        "Company holiday schedule Monday",
        source="announcements",
        scope="global",
    )
    global_writer.remember(
        "Company townhall meeting Thursday",
        source="announcements",
        scope="global",
    )

    conn = sqlite3.connect(db_path)
    before_episodic = conn.execute("SELECT id FROM episodic_memory").fetchall()
    before_claims = conn.execute(
        "SELECT id, consolidated_at, consolidation_claimed_at FROM working_memory ORDER BY id"
    ).fetchall()
    conn.close()

    preview = runner.sleep_all_sessions(dry_run=True, force=True)
    assert preview["sessions_consolidated"] == 3
    assert preview["summaries_created"] == 4

    conn = sqlite3.connect(db_path)
    after_dry_episodic = conn.execute("SELECT id FROM episodic_memory").fetchall()
    after_dry_claims = conn.execute(
        "SELECT id, consolidated_at, consolidation_claimed_at FROM working_memory ORDER BY id"
    ).fetchall()
    conn.close()

    assert before_episodic == []
    assert after_dry_episodic == []
    assert before_claims == after_dry_claims
    assert all(c_at is None and cl_at is None for _, c_at, cl_at in after_dry_claims)

    applied = runner.sleep_all_sessions(force=True)
    assert applied["sessions_consolidated"] == 3
    assert applied["items_consolidated"] == 7
    assert applied["summaries_created"] == 4

    conn = sqlite3.connect(db_path)
    ep_rows = conn.execute(
        "SELECT id, session_id, scope, content FROM episodic_memory"
    ).fetchall()
    conn.close()
    assert len(ep_rows) == 4

    thread_null_rows = [
        (rid, scope, content)
        for rid, sess, scope, content in ep_rows
        if sess == "thread-null"
    ]
    assert len(thread_null_rows) == 2
    assert {scope for _, scope, _ in thread_null_rows} == {"session", "global"}

    null_session_rows = [
        (rid, sess, scope, content)
        for rid, sess, scope, content in ep_rows
        if "ORION99" in content
    ]
    assert len(null_session_rows) == 1
    null_summary_id, null_owner, null_scope, null_content = null_session_rows[0]
    assert null_scope == "session"
    assert null_owner == "thread-null"
    assert "VEGA88" in null_content
    assert "wifi" not in null_content

    wifi_rows = [rid for rid, sess, scope, content in ep_rows if "wifi" in content and scope == "global" and sess == "thread-null"]
    assert len(wifi_rows) == 1
    wifi_summary_id = wifi_rows[0]

    private_ctrl_rows = [
        (rid, sess, scope, content)
        for rid, sess, scope, content in ep_rows
        if "PHOENIX42" in content and "ATLAS77" in content
    ]
    assert len(private_ctrl_rows) == 1
    private_ctrl_id, private_ctrl_owner, private_ctrl_scope, _ = private_ctrl_rows[0]
    assert private_ctrl_scope == "session"
    assert private_ctrl_owner == "thread-private-only"

    global_ctrl_rows = [
        (rid, sess, scope, content)
        for rid, sess, scope, content in ep_rows
        if "holiday" in content and "townhall" in content
    ]
    assert len(global_ctrl_rows) == 1
    global_ctrl_id, global_ctrl_owner, global_ctrl_scope, _ = global_ctrl_rows[0]
    assert global_ctrl_scope == "global"
    assert global_ctrl_owner == "thread-global-only"

    # Negative recall assertions across sessions (unfiltered + episodic-only)
    for token in ("ORION99 secret token", "VEGA88 passcode", "PHOENIX42 roadmap", "ATLAS77 budget"):
        leaked = other.recall(token, top_k=10)
        assert not any(
            secret in (h.get("content") or "")
            for secret in ("ORION99", "VEGA88", "PHOENIX42", "ATLAS77")
            for h in leaked
        )
        leaked_ep = other.recall(token, top_k=10, source="sleep_consolidation")
        assert {h["id"] for h in leaked_ep} == set()

    # The two private sessions must also stay isolated from each other
    cross_1 = null_writer.recall("PHOENIX42 roadmap", top_k=10)
    assert not any("PHOENIX42" in (h.get("content") or "") for h in cross_1)
    cross_2 = private_writer.recall("ORION99 VEGA88", top_k=10)
    assert not any(
        secret in (h.get("content") or "")
        for secret in ("ORION99", "VEGA88")
        for h in cross_2
    )

    # Positive summary-ID visibility checks
    assert null_summary_id in {
        h["id"]
        for h in null_writer.recall(
            "ORION99 secret token", top_k=10, source="sleep_consolidation"
        )
    }
    assert null_summary_id in {
        h["id"]
        for h in null_writer.recall(
            "VEGA88 passcode", top_k=10, source="sleep_consolidation"
        )
    }
    assert private_ctrl_id in {
        h["id"]
        for h in private_writer.recall(
            "PHOENIX42 roadmap", top_k=10, source="sleep_consolidation"
        )
    }
    assert wifi_summary_id in {
        h["id"]
        for h in other.recall(
            "office wifi guest room", top_k=10, source="sleep_consolidation"
        )
    }
    assert global_ctrl_id in {
        h["id"]
        for h in other.recall(
            "Company holiday townhall", top_k=10, source="sleep_consolidation"
        )
    }

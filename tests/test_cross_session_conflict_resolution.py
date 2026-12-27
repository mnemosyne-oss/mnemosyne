"""Tests for cross-session global contradiction resolution.

The pass resolves factual contradictions among `scope='global'` memories across
different sessions so recall/prefetch stop co-presenting the stale and current
versions. Conflict *detection* needs embeddings, which are unavailable in CI
(`MNEMOSYNE_NO_EMBEDDINGS=1`), so the tests stub `BeamMemory._detect_conflicts`
to return a deterministic cross-session pair and assert the resolution (cross-
session `invalidate` + recall filtering) is real and non-vacuous.
"""

from __future__ import annotations

import os
import sqlite3
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

from mnemosyne.core.beam import BeamMemory


@pytest.fixture
def temp_db():
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir) / "test.db"


@pytest.fixture
def disable_llm(monkeypatch):
    monkeypatch.setattr("mnemosyne.core.local_llm.llm_available", lambda: False)
    # pin the deterministic linear recall path (recall needs embeddings for the
    # polyphonic path; the linear path works under MNEMOSYNE_NO_EMBEDDINGS).
    monkeypatch.setenv("MNEMOSYNE_POLYPHONIC_RECALL", "0")


@pytest.fixture
def confirm_llm(monkeypatch):
    """Enable LLM adjudication with a validator that confirms every pair."""
    import mnemosyne.core.llm_conflict_detector as lcd
    monkeypatch.setattr(lcd, "LLM_CONFLICT_DETECTION_ENABLED", True)
    monkeypatch.setattr(
        lcd, "validate_conflict_pair",
        lambda older, newer, session_id=None, db_path=None: (True, 0.9, "new", "valid"),
    )


def _stub_detect_pair(*ids):
    return lambda items, similarity_threshold=0.88, min_gap_hours=1.0: [
        (ids[i], ids[i + 1]) for i in range(len(ids) - 1)
    ]


def test_global_contradiction_resolved_across_sessions(
    temp_db, monkeypatch, disable_llm, confirm_llm,
):
    """Two contrary `global` facts in different sessions both surface from a
    third session; after resolution the older is superseded and recall returns
    only the newer."""
    monkeypatch.setenv("MNEMOSYNE_CROSS_SESSION_CONFLICT_RESOLUTION", "1")
    A = BeamMemory(session_id="tA", db_path=temp_db)
    B = BeamMemory(session_id="tB", db_path=temp_db)
    C = BeamMemory(session_id="tC", db_path=temp_db)

    blue = A.remember("[USER] favorite color is blue", source="conversation",
                      importance=0.7, scope="global")
    green = B.remember("[USER] favorite color is green now", source="conversation",
                       importance=0.7, scope="global")

    before = {r["id"] for r in C.recall("favorite color", top_k=10)}
    assert blue in before and green in before, "sanity: both global rows surface cross-session"

    C._detect_conflicts = _stub_detect_pair(blue, green)
    res = C.resolve_cross_session_conflicts()
    assert res["status"] == "resolved"
    assert res["invalidated"] == 1 and res["conflicts_resolved"] == 1

    after = {r["id"] for r in C.recall("favorite color", top_k=10)}
    assert blue not in after and green in after, "loser hidden, winner remains"

    row = C.conn.execute(
        "SELECT superseded_by FROM working_memory WHERE id = ?", (blue,)
    ).fetchone()
    assert row is not None and row[0] == green, "older row marked superseded by newer"


def test_disabled_by_default_noop(temp_db, disable_llm):
    """Without the feature flag the pass is a no-op (opt-in behavior)."""
    A = BeamMemory(session_id="tA", db_path=temp_db)
    b = A.remember("[USER] favorite color is blue", source="conversation",
                   importance=0.7, scope="global")
    A.remember("[USER] favorite color is green now", source="conversation",
               importance=0.7, scope="global")
    A._detect_conflicts = _stub_detect_pair(b, "replacement")
    res = A.resolve_cross_session_conflicts()
    assert res["status"] == "disabled"
    row = A.conn.execute(
        "SELECT superseded_by FROM working_memory WHERE id = ?", (b,)
    ).fetchone()
    assert row[0] is None


def test_session_private_rows_not_scanned(temp_db, monkeypatch, disable_llm):
    """Session-private (non-global) rows are never considered or mutated."""
    monkeypatch.setenv("MNEMOSYNE_CROSS_SESSION_CONFLICT_RESOLUTION", "1")
    A = BeamMemory(session_id="tA", db_path=temp_db)
    private = A.remember("[USER] a private thought", source="conversation",
                         importance=0.5, scope="session")
    A._detect_conflicts = lambda items, similarity_threshold=0.88, min_gap_hours=1.0: []
    res = A.resolve_cross_session_conflicts()
    assert res["rows_scanned"] == 0, "only global rows should be selected"
    row = A.conn.execute(
        "SELECT superseded_by FROM working_memory WHERE id = ?", (private,)
    ).fetchone()
    assert row[0] is None


def test_llm_branch_confirms_and_declines(temp_db, monkeypatch, disable_llm):
    """With LLM conflict detection on, a confirmed pair is resolved and a
    declined pair is left untouched (the LLM gate is the context/ambiguity
    backstop)."""
    monkeypatch.setenv("MNEMOSYNE_CROSS_SESSION_CONFLICT_RESOLUTION", "1")
    import mnemosyne.core.llm_conflict_detector as lcd
    monkeypatch.setattr(lcd, "LLM_CONFLICT_DETECTION_ENABLED", True)

    A = BeamMemory(session_id="tA", db_path=temp_db)
    B = BeamMemory(session_id="tB", db_path=temp_db)
    C = BeamMemory(session_id="tC", db_path=temp_db)

    # confirmed
    blue = A.remember("[USER] favorite color is blue", source="conversation",
                      importance=0.7, scope="global")
    green = B.remember("[USER] favorite color is green now", source="conversation",
                       importance=0.7, scope="global")
    C._detect_conflicts = _stub_detect_pair(blue, green)
    monkeypatch.setattr(lcd, "validate_conflict_pair",
                        lambda older, newer, session_id, db_path: (True, 0.9, "green", "valid"))
    assert C.resolve_cross_session_conflicts()["invalidated"] == 1

    # declined (different context / complement): nothing superseded
    b2 = A.remember("[USER] favorite color is mauve", source="conversation",
                    importance=0.7, scope="global")
    g2 = B.remember("[USER] favorite color is green now", source="conversation",
                    importance=0.7, scope="global")
    C2 = BeamMemory(session_id="tC2", db_path=temp_db)
    C2._detect_conflicts = _stub_detect_pair(b2, g2)
    monkeypatch.setattr(lcd, "validate_conflict_pair",
                        lambda older, newer, session_id, db_path: (False, 0.2, None, "valid"))
    res = C2.resolve_cross_session_conflicts()
    assert res["invalidated"] == 0 and res["conflicts_resolved"] == 0


def test_min_gap_hours_parametrizes_detection(temp_db, monkeypatch, disable_llm):
    """The cross-session pass forwards a relaxed min_gap_hours to detection."""
    monkeypatch.setenv("MNEMOSYNE_CROSS_SESSION_CONFLICT_RESOLUTION", "1")
    A = BeamMemory(session_id="tA", db_path=temp_db)
    seen = {}
    A._detect_conflicts = lambda items, similarity_threshold=0.88, min_gap_hours=1.0: (
        seen.update(min_gap_hours=min_gap_hours, items=len(items)) or []
    )
    A.remember("[USER] favorite color is blue", source="conversation",
               importance=0.7, scope="global")
    A.remember("[USER] favorite color is green now", source="conversation",
               importance=0.7, scope="global")
    A.resolve_cross_session_conflicts()
    assert seen.get("min_gap_hours") == 0.0, "cross-session default gap is 0"


def test_sleep_retirement_guard_excludes_superseded(temp_db, monkeypatch, disable_llm):
    """A superseded-but-unconsolidated working row is not folded into a fresh
    episodic summary (retirement guard)."""
    A = BeamMemory(session_id="tA", db_path=temp_db)
    normal = A.remember("[USER] alpha normal memory", source="conversation", importance=0.6)
    stale = A.remember("[USER] beta stale memory", source="conversation", importance=0.6)
    replacement = A.remember("[USER] gamma correction memory", source="conversation", importance=0.6)
    A.invalidate(stale, replacement_id=replacement)  # sets superseded_by

    A.sleep(force=True)

    c_normal = A.conn.execute(
        "SELECT consolidated_at FROM working_memory WHERE id = ?", (normal,)
    ).fetchone()
    c_stale = A.conn.execute(
        "SELECT consolidated_at FROM working_memory WHERE id = ?", (stale,)
    ).fetchone()
    assert c_normal[0] is not None, "normal row should be consolidated"
    assert c_stale[0] is None, "superseded row must not be consolidated"


def test_dry_run_reports_and_does_not_mutate(temp_db, monkeypatch, disable_llm):
    """Default dry run reports aggregate candidate counts without superseding
    memories or calling the LLM; it does not list individual pairs."""
    monkeypatch.setenv("MNEMOSYNE_CROSS_SESSION_CONFLICT_RESOLUTION", "1")
    A = BeamMemory(session_id="tA", db_path=temp_db)
    B = BeamMemory(session_id="tB", db_path=temp_db)
    C = BeamMemory(session_id="tC", db_path=temp_db)
    blue = A.remember("[USER] favorite color is blue", source="conversation",
                      importance=0.7, scope="global")
    green = B.remember("[USER] favorite color is green now", source="conversation",
                       importance=0.7, scope="global")
    C._detect_conflicts = _stub_detect_pair(blue, green)
    res = C.resolve_cross_session_conflicts(dry_run=True)
    assert res["status"] == "dry_run"
    assert res["pairs_flagged"] >= 1
    assert res["invalidated"] == 0
    row = C.conn.execute(
        "SELECT superseded_by FROM working_memory WHERE id = ?", (blue,)
    ).fetchone()
    assert row[0] is None, "dry run must not supersede"


def test_dry_run_llm_eval_switches_llm_without_mutating(temp_db, monkeypatch, disable_llm):
    """`llm_eval=True` invokes the validator and reports aggregate preview counts
    without superseding memories. Validation can record costs; a later apply
    may observe different state or model responses. The default dry run makes
    no LLM calls."""
    monkeypatch.setenv("MNEMOSYNE_CROSS_SESSION_CONFLICT_RESOLUTION", "1")
    import mnemosyne.core.llm_conflict_detector as lcd
    monkeypatch.setattr(lcd, "LLM_CONFLICT_DETECTION_ENABLED", True)

    A = BeamMemory(session_id="tA", db_path=temp_db)
    B = BeamMemory(session_id="tB", db_path=temp_db)
    blue = A.remember("[USER] favorite color is blue", source="conversation",
                      importance=0.7, scope="global")
    green = B.remember("[USER] favorite color is green now", source="conversation",
                       importance=0.7, scope="global")
    C = BeamMemory(session_id="tC", db_path=temp_db)
    C._detect_conflicts = _stub_detect_pair(blue, green)

    # default dry run: deterministic, LLM never consulted even when the flag is on
    calls = []
    def _confirm(older, newer, session_id, db_path):
        """Stub LLM validator: records the pair and always confirms it."""
        calls.append((older, newer))
        return True, 0.9, "now", "valid"
    monkeypatch.setattr(lcd, "validate_conflict_pair", _confirm)
    res = C.resolve_cross_session_conflicts(dry_run=True)
    assert res["llm_validations"] == 0 and len(calls) == 0
    assert res["conflicts_resolved"] == 1

    # evaluated preview: confirmation counted without superseding memory
    confirmed = C.resolve_cross_session_conflicts(dry_run=True, llm_eval=True)
    assert confirmed["llm_validations"] >= 1
    assert confirmed["conflicts_resolved"] == 1
    assert confirmed["invalidated"] == 0
    row = C.conn.execute(
        "SELECT superseded_by FROM working_memory WHERE id = ?", (blue,)).fetchone()
    assert row[0] is None, "llm_eval dry run must not supersede"

    # evaluated preview with a controlled negative validator result
    C2 = BeamMemory(session_id="tC2", db_path=temp_db)
    C2._detect_conflicts = _stub_detect_pair(blue, green)
    monkeypatch.setattr(lcd, "validate_conflict_pair",
                        lambda older, newer, session_id, db_path: (False, 0.2, None, "valid"))
    declined = C2.resolve_cross_session_conflicts(dry_run=True, llm_eval=True)
    assert declined["llm_validations"] >= 1
    assert declined["conflicts_resolved"] == 0
    assert declined["invalidated"] == 0


def test_source_grouping_excludes_different_sources(temp_db, monkeypatch, disable_llm):
    """Contradictory global rows carrying different `source` values land in
    separate groups, so no pair is flagged (the grouping contract the resolver
    relies on)."""
    monkeypatch.setenv("MNEMOSYNE_CROSS_SESSION_CONFLICT_RESOLUTION", "1")
    A = BeamMemory(session_id="tA", db_path=temp_db)
    a1 = A.remember("[USER] favorite color is blue", source="conversation",
                    importance=0.7, scope="global")
    a2 = A.remember("[USER] favorite color is green now", source="notes",
                    importance=0.7, scope="global")
    A._detect_conflicts = _stub_detect_pair(a1, a2)
    res = A.resolve_cross_session_conflicts()
    assert res["pairs_flagged"] == 0
    assert res["invalidated"] == 0
    assert res["status"] == "no_op"


def test_episodic_global_rows_are_scanned(temp_db, monkeypatch, disable_llm):
    """`scope='global'` episodic rows are included in the candidate scan (the
    `_embedding_map` episodic branch has real coverage here)."""
    monkeypatch.setenv("MNEMOSYNE_CROSS_SESSION_CONFLICT_RESOLUTION", "1")
    A = BeamMemory(session_id="tA", db_path=temp_db)
    wm = A.remember("[USER] favorite color is blue", source="conversation",
                    importance=0.7, scope="global")
    ep = A.consolidate_to_episodic(
        "[USER] favorite color is green now", source_wm_ids=[wm],
        source="conversation", importance=0.7, scope="global",
    )
    A._detect_conflicts = _stub_detect_pair(wm, ep)
    assert A.resolve_cross_session_conflicts(dry_run=True)["rows_scanned"] == 2
    assert A.resolve_cross_session_conflicts(dry_run=True)["invalidated"] == 0


def test_detect_conflicts_min_gap_threshold(temp_db, disable_llm):
    """Direct (non-stubbed) test of `_detect_conflicts` gap logic: a pair closer
    than `min_gap_hours` is rejected while the same content separated by more
    than `min_gap_hours` is flagged."""
    A = BeamMemory(session_id="tA", db_path=temp_db)

    def rows_with_gap(gap_hours):
        older_ts = (datetime.now() - timedelta(hours=gap_hours)).isoformat()
        return [
            {"id": "older", "content": "favorite color is blue for the car",
             "timestamp": older_ts, "superseded_by": None},
            {"id": "newer", "content": "my favorite color choice is green grass everywhere",
             "timestamp": datetime.now().isoformat(), "superseded_by": None},
        ]

    # Inject embeddings directly (CI has no embedder).
    A._embedding_map = lambda ids: {
        "older": np.array([0.0, 1.0], dtype=np.float32),
        "newer": np.array([0.0, 1.0], dtype=np.float32),
    }
    close = rows_with_gap(0.4)   # < 1h apart
    far = rows_with_gap(3.0)     # > 1h apart
    assert A._detect_conflicts(close, min_gap_hours=1.0) == []
    conflicts = A._detect_conflicts(far, min_gap_hours=1.0)
    assert len(conflicts) == 1 and conflicts[0] == ("older", "newer")


def test_dry_run_and_apply_chained_counts_match(
    temp_db, monkeypatch, disable_llm, confirm_llm,
):
    """A dry run and an explicit apply report identical conflict counts for
    chained candidate pairs ((A,B),(B,C)) — the chain guard must apply in both
    modes, so a dry run truly reports what an apply will do."""
    monkeypatch.setenv("MNEMOSYNE_CROSS_SESSION_CONFLICT_RESOLUTION", "1")
    A = BeamMemory(session_id="tA", db_path=temp_db)
    ids = [A.remember(f"[USER] favorite color is variant number {i}",
                      source="conversation", importance=0.7, scope="global")
           for i in range(3)]
    A._detect_conflicts = _stub_detect_pair(*ids)  # -> [(id0,id1),(id1,id2)]
    dry = A.resolve_cross_session_conflicts(dry_run=True)
    app = A.resolve_cross_session_conflicts(dry_run=False)
    assert dry["conflicts_resolved"] == app["conflicts_resolved"] == 1
    assert app["invalidated"] == 1
    # id1 became a replacement and must not itself be superseded (no orphans).
    r1 = A.conn.execute(
        "SELECT superseded_by FROM working_memory WHERE id = ?", (ids[1],)
    ).fetchone()
    assert r1[0] is None, "replacement row must stay live"
    r0 = A.conn.execute(
        "SELECT superseded_by FROM working_memory WHERE id = ?", (ids[0],)
    ).fetchone()
    assert r0[0] == ids[1]


def test_llm_validation_cap_bounds_calls(temp_db, monkeypatch, disable_llm):
    """With LLM confirmation on, an apply runs at most `max_llm_validations`
    LLM calls per invocation — independent of candidate count — so a provider
    tool never issues unbounded LLM round-trips while its shared lock is held."""
    monkeypatch.setenv("MNEMOSYNE_CROSS_SESSION_CONFLICT_RESOLUTION", "1")
    import mnemosyne.core.llm_conflict_detector as lcd
    monkeypatch.setattr(lcd, "LLM_CONFLICT_DETECTION_ENABLED", True)

    A = BeamMemory(session_id="tA", db_path=temp_db)
    ids = [A.remember(f"[USER] favorite color is variant number {i}",
                      source="conversation", importance=0.7, scope="global")
           for i in range(4)]
    # Two non-chained pairs: (id0,id1) and (id2,id3).
    A._detect_conflicts = (
        lambda items, similarity_threshold=0.88, min_gap_hours=1.0: [(ids[0], ids[1]), (ids[2], ids[3])]
    )
    calls = {"n": 0}
    monkeypatch.setattr(
        lcd, "validate_conflict_pair",
        lambda older, newer, session_id=None, db_path=None: (
            calls.__setitem__("n", calls["n"] + 1) or (True, 0.9, "new", "valid")
        ),
    )
    res = A.resolve_cross_session_conflicts(max_llm_validations=1)
    assert calls["n"] == 1, "LLM validation calls must be capped"
    assert res["llm_validations"] == 1
    assert res["invalidated"] == 1
    assert res["llm_cap_reached"] is True


def test_bank_scan_failure_returns_failed(temp_db, monkeypatch, disable_llm):
    """If a bank query fails, resolution is aborted with an explicit status and
    nothing is mutated (no silent single-bank resolution). The failed result
    carries the SAME key shape as the success paths (including
    ``skipped_cached``), so consumers can rely on a uniform contract."""
    monkeypatch.setenv("MNEMOSYNE_CROSS_SESSION_CONFLICT_RESOLUTION", "1")
    A = BeamMemory(session_id="tA", db_path=temp_db)
    A.remember("[USER] favorite color is blue", source="conversation",
               importance=0.7, scope="global")
    A.conn.execute("DROP TABLE episodic_memory")
    A.conn.commit()
    A._detect_conflicts = _stub_detect_pair("x", "y")
    res = A.resolve_cross_session_conflicts()
    assert res["status"] == "failed"
    assert res["invalidated"] == 0 and res["conflicts_resolved"] == 0
    # The failed path must report skipped_cached (no cache was consulted or
    # skipped on this abort), matching the success-path result shape.
    assert res["skipped_cached"] == 0
    for key in ("pairs_flagged", "rows_scanned", "llm_validations",
                "llm_cap_reached", "candidates_truncated", "message"):
        assert key in res, f"the failed result must carry {key}"
    row = A.conn.execute("SELECT COUNT(*) FROM working_memory").fetchone()
    assert row[0] == 1, "nothing may be mutated on a failed scan"


def test_max_candidates_negative_normalized(temp_db, monkeypatch, disable_llm):
    """A negative `max_candidates` override is normalized to a positive bound
    (never an unbounded LIMIT) and truncation is reported."""
    monkeypatch.setenv("MNEMOSYNE_CROSS_SESSION_CONFLICT_RESOLUTION", "1")
    A = BeamMemory(session_id="tA", db_path=temp_db)
    for i in range(3):
        A.remember(f"[USER] favorite color variant {i}", source="conversation",
                   importance=0.7, scope="global")
    A._detect_conflicts = lambda items, similarity_threshold=0.88, min_gap_hours=1.0: []
    res = A.resolve_cross_session_conflicts(max_candidates=-5)
    assert res["rows_scanned"] == 1, "negative cap must clamp to a positive bound"
    assert res["candidates_truncated"] is True


def test_max_candidates_exact_not_truncated(temp_db, monkeypatch, disable_llm):
    """An exactly-full bank (rows == max_candidates) is not flagged as truncated."""
    monkeypatch.setenv("MNEMOSYNE_CROSS_SESSION_CONFLICT_RESOLUTION", "1")
    A = BeamMemory(session_id="tA", db_path=temp_db)
    A.remember("[USER] favorite color is green", source="conversation",
               importance=0.7, scope="global")
    A._detect_conflicts = lambda items, similarity_threshold=0.88, min_gap_hours=1.0: []
    res = A.resolve_cross_session_conflicts(max_candidates=1)
    assert res["rows_scanned"] == 1
    assert res["candidates_truncated"] is False


def _insert_episodic_dup(A, mem_id, content, source="conversation"):
    """Insert an episodic row that reuses a working-memory id (id collision
    across banks: `id` is only unique per bank)."""
    now = datetime.now().isoformat()
    A.conn.execute(
        "INSERT INTO episodic_memory "
        "(id, content, source, timestamp, session_id, importance, metadata_json,"
        " summary_of, valid_until, superseded_by, scope, recall_count,"
        " last_recalled, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (mem_id, content, source, now, "tA", 0.7, "{}", None,
         None, None, "global", 0, None, now),
    )
    A.conn.commit()


def test_max_llm_validations_negative_normalized(temp_db, monkeypatch, disable_llm):
    """A negative `max_llm_validations` override is clamped to >= 1 so it does
    not trigger the cap immediately and still permits LLM-confirmed resolution."""
    monkeypatch.setenv("MNEMOSYNE_CROSS_SESSION_CONFLICT_RESOLUTION", "1")
    import mnemosyne.core.llm_conflict_detector as lcd
    monkeypatch.setattr(lcd, "LLM_CONFLICT_DETECTION_ENABLED", True)

    A = BeamMemory(session_id="tA", db_path=temp_db)
    ids = [A.remember(f"[USER] favorite color variant {i}", source="conversation",
                      importance=0.7, scope="global") for i in range(2)]
    A._detect_conflicts = (
        lambda items, similarity_threshold=0.88, min_gap_hours=1.0: [(ids[0], ids[1])]
    )
    calls = {"n": 0}
    monkeypatch.setattr(
        lcd, "validate_conflict_pair",
        lambda older, newer, session_id=None, db_path=None: (
            calls.__setitem__("n", calls["n"] + 1) or (True, 0.9, "new", "valid")
        ),
    )
    res = A.resolve_cross_session_conflicts(max_llm_validations=-5)
    assert calls["n"] == 1, "negative cap must clamp to at least 1 validation"
    assert res["invalidated"] == 1
    assert res["llm_cap_reached"] is False


def test_invalidate_respects_bank(temp_db, disable_llm):
    """`invalidate(..., bank=...)` supersedes only the named bank's row even when
    an identical id exists in the other bank."""
    A = BeamMemory(session_id="tA", db_path=temp_db)
    stale = A.remember("[USER] favorite color is blue", source="conversation",
                       importance=0.7, scope="global")
    repl = A.remember("[USER] favorite color is green now", source="conversation",
                      importance=0.7, scope="global")
    _insert_episodic_dup(A, stale, "[USER] favorite color is blue")

    assert A.invalidate(stale, replacement_id=repl, bank="episodic_memory") is True
    w = A.conn.execute(
        "SELECT superseded_by FROM working_memory WHERE id = ?", (stale,)
    ).fetchone()
    e = A.conn.execute(
        "SELECT superseded_by FROM episodic_memory WHERE id = ?", (stale,)
    ).fetchone()
    assert w[0] is None, "bank binding must not supersede the working copy"
    assert e[0] == repl, "the episodic copy must be superseded"


def test_duplicate_id_across_banks_not_cross_resolved(
    temp_db, monkeypatch, disable_llm, confirm_llm,
):
    """A duplicate id across banks makes the detector's pair ambiguous: the
    resolver must not cross-supersede the other bank's row."""
    monkeypatch.setenv("MNEMOSYNE_CROSS_SESSION_CONFLICT_RESOLUTION", "1")
    A = BeamMemory(session_id="tA", db_path=temp_db)
    blue = A.remember("[USER] favorite color is blue", source="conversation",
                      importance=0.7, scope="global")
    green = A.remember("[USER] favorite color is green now", source="conversation",
                       importance=0.7, scope="global")
    _insert_episodic_dup(A, blue, "[USER] favorite color is blue")
    A._detect_conflicts = _stub_detect_pair(blue, green)

    res = A.resolve_cross_session_conflicts()
    assert res["status"] == "no_op"
    assert res["invalidated"] == 0
    w = A.conn.execute(
        "SELECT superseded_by FROM working_memory WHERE id = ?", (blue,)
    ).fetchone()
    e = A.conn.execute(
        "SELECT superseded_by FROM episodic_memory WHERE id = ?", (blue,)
    ).fetchone()
    assert w[0] is None and e[0] is None, "ambiguous duplicate id must not cross-supersede"


def test_duplicate_id_across_sources_skipped(
    temp_db, monkeypatch, disable_llm, confirm_llm,
):
    """Ambiguity is computed across ALL scanned rows (before grouping): a
    duplicate id in another bank with a *different* source still makes every
    pair touching that id unactionable."""
    monkeypatch.setenv("MNEMOSYNE_CROSS_SESSION_CONFLICT_RESOLUTION", "1")
    A = BeamMemory(session_id="tA", db_path=temp_db)
    blue = A.remember("[USER] favorite color is blue", source="conversation",
                      importance=0.7, scope="global")
    green = A.remember("[USER] favorite color is green now", source="conversation",
                       importance=0.7, scope="global")
    # Episodic duplicate of blue with a different source (separate group, but
    # 'blue' must still be treated as ambiguous globally).
    _insert_episodic_dup(A, blue, "[USER] favorite color is blue", source="import")
    A._detect_conflicts = _stub_detect_pair(blue, green)

    res = A.resolve_cross_session_conflicts()
    assert res["invalidated"] == 0 and res["conflicts_resolved"] == 0
    w = A.conn.execute(
        "SELECT superseded_by FROM working_memory WHERE id = ?", (blue,)
    ).fetchone()
    e = A.conn.execute(
        "SELECT superseded_by FROM episodic_memory WHERE id = ?", (blue,)
    ).fetchone()
    assert w[0] is None and e[0] is None, "cross-source duplicate id must not resolve"


def test_invalidate_preserves_existing_successor(temp_db, disable_llm):
    """Supersession is atomic on an active target: once a row already has a
    successor (e.g. a concurrent resolver won the race), a later invalidate()
    must not overwrite it, and returns False."""
    A = BeamMemory(session_id="tA", db_path=temp_db)
    old = A.remember("[USER] favorite color is blue", source="conversation",
                     importance=0.7, scope="global")
    new = A.remember("[USER] favorite color is green now", source="conversation",
                     importance=0.7, scope="global")
    other = A.remember("[USER] favorite color is magenta", source="conversation",
                       importance=0.7, scope="global")
    assert A.invalidate(old, replacement_id=other) is True
    # A later attempt must not overwrite the existing successor.
    assert A.invalidate(old, replacement_id=new) is False
    row = A.conn.execute(
        "SELECT superseded_by FROM working_memory WHERE id = ?", (old,)
    ).fetchone()
    assert row[0] == other, "existing successor must be preserved"


def test_resolver_scan_judges_offset_expiry_chronologically(temp_db, monkeypatch, disable_llm):
    """Review on #1113 (fifth round): the resolver's candidate scan must use
    the same julianday eligibility as every other surface. A legacy row
    storing an offset-bearing expiry that is already past (18:30+07:00 =
    11:30Z at a 12:00Z-class now) sorts lexically AFTER a UTC now string,
    so the old text comparison scanned the dead row as a live candidate and
    could supersede it; a still-future offset value that sorts lexically
    BEFORE now must stay scannable.
    """
    monkeypatch.setenv("MNEMOSYNE_CROSS_SESSION_CONFLICT_RESOLUTION", "1")
    A = BeamMemory(session_id="tR", db_path=temp_db)
    dead = A.remember("[USER] stale global fact", source="conversation",
                      importance=0.7, scope="global")
    alive = A.remember("[USER] live global fact", source="conversation",
                       importance=0.7, scope="global")
    # Control row: keeps the source group at >=2 members once the dead row is
    # filtered, so _detect_conflicts actually runs and the capture below is
    # non-vacuous (a group of one is skipped before the detector is called).
    control = A.remember("[USER] control global fact", source="conversation",
                         importance=0.7, scope="global")
    now = datetime.now(timezone.utc)
    dead_stored = (now - timedelta(minutes=30)).astimezone(
        timezone(timedelta(hours=7))).isoformat()
    alive_stored = (now + timedelta(hours=1)).astimezone(
        timezone(timedelta(hours=-5))).isoformat()
    # Fixture sanity: both values mislead a lexical comparison in opposite
    # directions, so a text-compare scan gets BOTH verdicts wrong.
    assert dead_stored > now.isoformat()
    assert alive_stored < now.isoformat()
    A.conn.execute("UPDATE working_memory SET valid_until = ? WHERE id = ?",
                   (dead_stored, dead))
    A.conn.execute("UPDATE working_memory SET valid_until = ? WHERE id = ?",
                   (alive_stored, alive))
    A.conn.commit()

    scanned_ids = set()

    def _capture(items, similarity_threshold=0.88, min_gap_hours=1.0):
        scanned_ids.update(i["id"] for i in items)
        return []

    A._detect_conflicts = _capture
    res = A.resolve_cross_session_conflicts(dry_run=True)
    assert res["status"] == "dry_run"
    assert res["rows_scanned"] == 2, (
        "only the two live rows may enter the candidate scan")
    assert scanned_ids, "capture must have run (control keeps the group non-vacuous)"
    assert dead not in scanned_ids, (
        "an expired row must never enter the candidate scan")
    assert alive in scanned_ids, (
        "a chronologically future expiry must stay scannable")
    assert control in scanned_ids


def test_resolver_scan_uses_utc_now_under_non_utc_host(temp_db, monkeypatch, disable_llm):
    """The scan's ``now`` operand must be aware UTC on any host. Under a
    far-west host clock a row that expired 30 minutes ago in UTC could sit
    inside the host's naive-local offset window and scan as active; the
    julianday comparison against aware-UTC now excludes it everywhere.
    """
    if not hasattr(time, "tzset"):
        pytest.skip("time.tzset() unavailable on this platform")
    original = os.environ.get("TZ")
    monkeypatch.setenv("TZ", "America/Los_Angeles")
    try:
        time.tzset()
        # The fixture is only meaningful if the host clock really moved west
        # of UTC — on a UTC-parked environment (e.g. missing tzdata, where
        # tzset() silently keeps UTC) the old naive-local comparison would
        # pass untested, so skip rather than claim a green (review on #1142).
        host_offset = datetime.now().astimezone().utcoffset()
        if host_offset is None or host_offset >= timedelta(0):
            pytest.skip(
                f"TZ=America/Los_Angeles did not take effect (offset {host_offset}); "
                "this test needs a west-of-UTC host clock to be non-vacuous")
        monkeypatch.setenv("MNEMOSYNE_CROSS_SESSION_CONFLICT_RESOLUTION", "1")
        A = BeamMemory(session_id="tW", db_path=temp_db)
        expired = A.remember("[USER] recently expired global", source="conversation",
                             importance=0.7, scope="global")
        # Two live control rows: the source group stays at >=2 members even
        # after correct filtering, so the detector runs and the capture
        # below observes real candidate sets either way.
        ctl1 = A.remember("[USER] still-live global one", source="conversation",
                          importance=0.7, scope="global")
        ctl2 = A.remember("[USER] still-live global two", source="conversation",
                          importance=0.7, scope="global")
        past_naive = (datetime.now(timezone.utc) - timedelta(minutes=30)
                      ).replace(tzinfo=None).isoformat()
        A.conn.execute("UPDATE working_memory SET valid_until = ? WHERE id = ?",
                       (past_naive, expired))
        A.conn.commit()

        scanned_ids = set()

        def _capture(items, similarity_threshold=0.88, min_gap_hours=1.0):
            scanned_ids.update(i["id"] for i in items)
            return []

        A._detect_conflicts = _capture
        res = A.resolve_cross_session_conflicts(dry_run=True)
        assert res["status"] == "dry_run"
        # Pre-fix, the host-local naive now (~7h behind UTC under
        # America/Los_Angeles) read the UTC-expired row as live: rows_scanned
        # was 3 and the expired id reached the detector's items. The UTC now
        # must scan only the two live controls.
        assert res["rows_scanned"] == 2, (
            "only the live control rows may enter the candidate scan")
        assert scanned_ids == {ctl1, ctl2}, (
            "a UTC-expired row must not scan as a live candidate on a "
            "west-of-UTC host")
    finally:
        if original is None:
            monkeypatch.delenv("TZ", raising=False)
        else:
            monkeypatch.setenv("TZ", original)
        time.tzset()


def test_reject_cached_then_skipped(temp_db, monkeypatch):
    """#714 follow-up: an LLM-rejected pair is cached with a TTL and later
    runs skip re-validating it (the perpetual LLM re-validation churn)."""
    A = BeamMemory(session_id="tCRA", db_path=temp_db)
    B = BeamMemory(session_id="tCRB", db_path=temp_db)
    a1 = A.remember("[USER] favorite color is blue", source="conversation",
                    importance=0.7, scope="global")
    b1 = B.remember("[USER] favorite color is green now", source="conversation",
                    importance=0.7, scope="global")

    monkeypatch.setenv("MNEMOSYNE_CROSS_SESSION_CONFLICT_RESOLUTION", "1")
    import mnemosyne.core.llm_conflict_detector as lcd
    monkeypatch.setattr(lcd, "LLM_CONFLICT_DETECTION_ENABLED", True)
    monkeypatch.setattr(lcd, "validate_conflict_pair",
                        lambda older, newer, session_id, db_path: (False, 0.2, None, "valid"))

    # run 1: LLM rejects -> nothing invalidated, pair persisted to the cache.
    C1 = BeamMemory(session_id="tCRA", db_path=temp_db)
    C1._detect_conflicts = _stub_detect_pair(a1, b1)
    r1 = C1.resolve_cross_session_conflicts()
    assert r1["llm_validations"] == 1
    assert r1["skipped_cached"] == 0
    assert r1["invalidated"] == 0

    # run 2: the same rejected pair is now served from the cache (no LLM call).
    C2 = BeamMemory(session_id="tCRA", db_path=temp_db)
    C2._detect_conflicts = _stub_detect_pair(a1, b1)
    r2 = C2.resolve_cross_session_conflicts()
    assert r2["llm_validations"] == 0
    assert r2["skipped_cached"] == 1
    assert r2["invalidated"] == 0

    # the reject was persisted with a TTL.
    rows = _cache_rows(temp_db)
    assert len(rows) == 1
    assert rows[0]["verdict"] == "reject"
    assert rows[0]["expires_at"]


def test_dry_run_reports_cache_without_mutating(temp_db, monkeypatch):
    """#714 follow-up: a dry run reads the cache (reports the skip) but never
    writes it — dry runs stay read-only."""
    A = BeamMemory(session_id="tCRD", db_path=temp_db)
    B = BeamMemory(session_id="tCRD2", db_path=temp_db)
    a1 = A.remember("[USER] favorite color is blue", source="conversation",
                    importance=0.7, scope="global")
    b1 = B.remember("[USER] favorite color is green now", source="conversation",
                    importance=0.7, scope="global")
    monkeypatch.setenv("MNEMOSYNE_CROSS_SESSION_CONFLICT_RESOLUTION", "1")
    import mnemosyne.core.llm_conflict_detector as lcd
    monkeypatch.setattr(lcd, "LLM_CONFLICT_DETECTION_ENABLED", True)
    monkeypatch.setattr(lcd, "validate_conflict_pair",
                        lambda older, newer, session_id, db_path: (False, 0.2, None, "valid"))

    # seed the cache with an apply.
    C1 = BeamMemory(session_id="tCRD", db_path=temp_db)
    C1._detect_conflicts = _stub_detect_pair(a1, b1)
    C1.resolve_cross_session_conflicts()
    assert len(_cache_rows(temp_db)) == 1

    # a dry run reports the skip but adds no row.
    C2 = BeamMemory(session_id="tCRD", db_path=temp_db)
    C2._detect_conflicts = _stub_detect_pair(a1, b1)
    r = C2.resolve_cross_session_conflicts(dry_run=True)
    assert r["skipped_cached"] == 1
    assert len(_cache_rows(temp_db)) == 1


def test_expired_verdict_is_readjudicated(temp_db, monkeypatch):
    """#714 follow-up: once the TTL elapses the pair is re-validated."""
    A = BeamMemory(session_id="tCRE", db_path=temp_db)
    B = BeamMemory(session_id="tCRE2", db_path=temp_db)
    a1 = A.remember("[USER] favorite color is blue", source="conversation",
                    importance=0.7, scope="global")
    b1 = B.remember("[USER] favorite color is green now", source="conversation",
                    importance=0.7, scope="global")
    monkeypatch.setenv("MNEMOSYNE_CROSS_SESSION_CONFLICT_RESOLUTION", "1")
    import mnemosyne.core.llm_conflict_detector as lcd
    monkeypatch.setattr(lcd, "LLM_CONFLICT_DETECTION_ENABLED", True)
    monkeypatch.setattr(lcd, "validate_conflict_pair",
                        lambda older, newer, session_id, db_path: (False, 0.2, None, "valid"))

    C1 = BeamMemory(session_id="tCRE", db_path=temp_db)
    C1._detect_conflicts = _stub_detect_pair(a1, b1)
    C1.resolve_cross_session_conflicts()
    assert len(_cache_rows(temp_db)) == 1

    # expire the verdict in place.
    conn = sqlite3.connect(temp_db)
    conn.execute("UPDATE cross_session_verdict_cache SET expires_at = '2000-01-01'")
    conn.commit()
    conn.close()

    C2 = BeamMemory(session_id="tCRE", db_path=temp_db)
    C2._detect_conflicts = _stub_detect_pair(a1, b1)
    r2 = C2.resolve_cross_session_conflicts()
    assert r2["skipped_cached"] == 0
    assert r2["llm_validations"] == 1  # re-adjudicated after expiry


def _cache_rows(db_path):
    """Read back every row of the verdict cache using a fresh, independent
    connection (so the caller's open transaction cannot affect the view)."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        rows = [dict(r) for r in conn.execute("SELECT * FROM cross_session_verdict_cache")]
    finally:
        conn.close()
    return rows


@pytest.fixture
def cache_pair(temp_db, monkeypatch):
    """Use real global memories; stub only detection and external LLM verdicts."""
    import mnemosyne.core.llm_conflict_detector as lcd

    monkeypatch.setenv("MNEMOSYNE_CROSS_SESSION_CONFLICT_RESOLUTION", "1")
    monkeypatch.setattr(lcd, "LLM_CONFLICT_DETECTION_ENABLED", True)
    monkeypatch.setattr(lcd, "validate_conflict_pair",
                        lambda *a, **kw: (False, 0.2, None, "valid"))
    older = BeamMemory(session_id="cache-older", db_path=temp_db)
    newer = BeamMemory(session_id="cache-newer", db_path=temp_db)
    ids = (
        older.remember("[USER] cache fact one", source="conversation",
                       importance=0.7, scope="global"),
        newer.remember("[USER] cache fact two", source="conversation",
                       importance=0.7, scope="global"),
    )
    older._detect_conflicts = _stub_detect_pair(*ids)
    return older, newer, ids


@pytest.mark.parametrize("raw,days", [
    (None, 30), ("7", 7), ("invalid", 30), ("0", 1), ("-2", 1),
])
def test_cache_persisted_ttl_honors_configuration(cache_pair, monkeypatch, raw, days):
    """Ignoring TTL configuration must change the independently read expiry."""
    resolver, _, ids = cache_pair
    name = "MNEMOSYNE_CROSS_SESSION_VERDICT_TTL_DAYS"
    if raw is None:
        monkeypatch.delenv(name, raising=False)
    else:
        monkeypatch.setenv(name, raw)

    result = resolver.resolve_cross_session_conflicts()
    assert result["llm_validations"] == 1
    rows = _cache_rows(resolver.db_path)
    assert len(rows) == 1
    row = rows[0]
    assert (row["older_id"], row["newer_id"]) == ids
    assert row["verdict"] == "reject"
    assert (datetime.fromisoformat(row["expires_at"])
            - datetime.fromisoformat(row["decided_at"])) == timedelta(days=days)


@pytest.mark.parametrize("llm_eval", [False, True])
def test_cache_legacy_schema_is_read_only_until_apply(cache_pair, llm_eval):
    """Preview must not migrate; apply must revalidate an actual unsigned row."""
    resolver, _, ids = cache_pair
    resolver.conn.execute(
        "CREATE TABLE cross_session_verdict_cache ("
        "older_id TEXT NOT NULL, newer_id TEXT NOT NULL, verdict TEXT NOT NULL, "
        "confidence REAL, decided_at TEXT NOT NULL, expires_at TEXT NOT NULL, "
        "PRIMARY KEY (older_id, newer_id))")
    resolver.conn.execute(
        "INSERT INTO cross_session_verdict_cache VALUES (?, ?, 'reject', 0.9, ?, ?)",
        (*ids, "2000-01-01T00:00:00+00:00", "9999-01-01T00:00:00+00:00"))
    resolver.conn.commit()

    with sqlite3.connect(resolver.db_path) as reader:
        before_schema = reader.execute(
            "SELECT sql FROM sqlite_master WHERE name='cross_session_verdict_cache'"
        ).fetchone()[0]
    before_rows = _cache_rows(resolver.db_path)
    preview = resolver.resolve_cross_session_conflicts(dry_run=True, llm_eval=llm_eval)
    assert preview["status"] == "dry_run"
    assert preview["skipped_cached"] == 0
    assert preview["llm_validations"] == int(llm_eval)
    assert not resolver.conn.in_transaction
    with sqlite3.connect(resolver.db_path) as reader:
        assert reader.execute(
            "SELECT sql FROM sqlite_master WHERE name='cross_session_verdict_cache'"
        ).fetchone()[0] == before_schema
    assert _cache_rows(resolver.db_path) == before_rows

    applied = resolver.resolve_cross_session_conflicts()
    assert applied["llm_validations"] == 1
    assert applied["skipped_cached"] == 0
    assert not resolver.conn.in_transaction
    with sqlite3.connect(resolver.db_path) as reader:
        assert "content_sig" in {r[1] for r in reader.execute(
            "PRAGMA table_info(cross_session_verdict_cache)")}
    rows = _cache_rows(resolver.db_path)
    assert len(rows) == 1
    assert (rows[0]["older_id"], rows[0]["newer_id"]) == ids
    assert rows[0]["content_sig"]
    assert rows[0]["confidence"] == 0.2  # actual re-adjudication replaces 0.9
    cached = resolver.resolve_cross_session_conflicts()
    assert cached["llm_validations"] == 0 and cached["skipped_cached"] == 1


@pytest.mark.parametrize("failure", ["lookup", "flush", "after_commit_flush"])
def test_cache_failure_preserves_result_and_caller_transaction(
        cache_pair, monkeypatch, failure):
    """An optional-cache exception cannot fail resolution or commit caller work."""
    resolver, _, ids = cache_pair
    resolver.conn.execute("CREATE TABLE caller_marker (value TEXT)")
    resolver.conn.commit()
    failures = []

    def fail_cache(*args, **kwargs):
        """Inject a genuine cache error at the chosen I/O boundary."""
        failures.append(failure)
        raise sqlite3.OperationalError("injected optional-cache failure")

    target = "_csverdict_cached_rejects" if failure == "lookup" else "_csverdict_flush"
    monkeypatch.setattr(resolver, target, fail_cache)
    if failure == "after_commit_flush":
        resolver.conn.execute("BEGIN DEFERRED")
        resolver.conn.execute("INSERT INTO caller_marker VALUES ('caller-owned')")

    result = resolver.resolve_cross_session_conflicts()
    assert result["status"] == "no_op"
    assert result["llm_validations"] == 1
    assert result["invalidated"] == result["conflicts_resolved"] == 0
    assert result["skipped_cached"] == 0
    assert result["llm_cap_reached"] is False
    with sqlite3.connect(resolver.db_path) as reader:
        assert reader.execute("SELECT * FROM caller_marker").fetchall() == []
        retained = reader.execute(
            "SELECT id FROM working_memory WHERE superseded_by IS NULL AND id IN (?, ?)",
            ids).fetchall()
        assert {row[0] for row in retained} == set(ids)

    if failure == "after_commit_flush":
        assert resolver.conn.in_transaction
        assert failures == [], "flush must wait for the caller's commit"
        resolver.conn.commit()  # cache-hook failure must not undo or raise after commit
        assert not resolver.conn.in_transaction
        with sqlite3.connect(resolver.db_path) as reader:
            assert reader.execute("SELECT * FROM caller_marker").fetchall() == [
                ("caller-owned",)]
    else:
        assert not resolver.conn.in_transaction
    assert failures == [failure], "the injected failure path must actually execute"
    with sqlite3.connect(resolver.db_path) as reader:
        table = reader.execute(
            "SELECT 1 FROM sqlite_master WHERE name='cross_session_verdict_cache'"
        ).fetchone()
    if failure == "lookup":
        assert len(_cache_rows(resolver.db_path)) == 1  # lookup failure still validates/writes
    else:
        assert table is None  # failed flush cannot pretend its verdict was saved


def test_cached_reject_does_not_consume_uncached_validation_budget(cache_pair, monkeypatch):
    """A cache hit before a fresh contradiction must leave its sole LLM slot free."""
    import mnemosyne.core.llm_conflict_detector as lcd

    resolver, newer, cached_ids = cache_pair
    assert resolver.resolve_cross_session_conflicts()["llm_validations"] == 1
    before_cache = _cache_rows(resolver.db_path)
    fresh_ids = (
        resolver.remember("[USER] fresh fact before", source="conversation",
                          importance=0.7, scope="global"),
        newer.remember("[USER] fresh fact after", source="conversation",
                       importance=0.7, scope="global"),
    )
    resolver._detect_conflicts = lambda *a, **kw: [cached_ids, fresh_ids]
    validations = []

    def confirm_fresh(older, newer, **kwargs):
        """Make the uncached pair's real supersession observable."""
        validations.append((older, newer))
        return True, 0.99, None, "valid"

    monkeypatch.setattr(lcd, "validate_conflict_pair", confirm_fresh)
    result = resolver.resolve_cross_session_conflicts(max_llm_validations=1)
    assert result["skipped_cached"] == 1
    assert result["llm_validations"] == 1
    assert result["llm_cap_reached"] is False
    assert result["status"] == "resolved"
    assert result["invalidated"] == result["conflicts_resolved"] == 1
    assert validations == [("[USER] fresh fact before", "[USER] fresh fact after")]
    assert _cache_rows(resolver.db_path) == before_cache
    with sqlite3.connect(resolver.db_path) as reader:
        rows = dict(reader.execute(
            "SELECT id, superseded_by FROM working_memory"))
    assert rows[fresh_ids[0]] == fresh_ids[1]
    assert rows[fresh_ids[1]] is None
    assert all(rows[mid] is None for mid in cached_ids)


def test_failed_validation_not_cached(temp_db, monkeypatch):
    """A FAILED validation (provider unavailable / malformed response) is a
    distinct status from a valid negative verdict and must NOT be cached:
    the next apply retries the validation instead of trusting a 30-day
    reject for an attempt that never reached a verdict."""
    A = BeamMemory(session_id="tCRF", db_path=temp_db)
    B = BeamMemory(session_id="tCRF2", db_path=temp_db)
    a1 = A.remember("[USER] favorite color is blue", source="conversation",
                    importance=0.7, scope="global")
    b1 = B.remember("[USER] favorite color is green now", source="conversation",
                    importance=0.7, scope="global")
    monkeypatch.setenv("MNEMOSYNE_CROSS_SESSION_CONFLICT_RESOLUTION", "1")
    import mnemosyne.core.llm_conflict_detector as lcd
    monkeypatch.setattr(lcd, "LLM_CONFLICT_DETECTION_ENABLED", True)

    states = iter(["failed", "valid"])

    def _stateful(older, newer, session_id=None, db_path=None):
        """Stateful validator: cycles through the given verdict statuses."""
        return (False, 0.2, None, next(states))

    monkeypatch.setattr(lcd, "validate_conflict_pair", _stateful)

    # run 1: the validation FAILS -> nothing is cached.
    C1 = BeamMemory(session_id="tCRF", db_path=temp_db)
    C1._detect_conflicts = _stub_detect_pair(a1, b1)
    r1 = C1.resolve_cross_session_conflicts()
    assert r1["llm_validations"] == 1
    assert r1["invalidated"] == 0

    # the table must not even exist: a failed validation writes nothing.
    conn = sqlite3.connect(str(temp_db))
    try:
        exists = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' "
            "AND name='cross_session_verdict_cache'").fetchone()
    finally:
        conn.close()
    assert exists is None, "a failed validation must not create the cache"

    # run 2: the pair is re-validated (not skipped from a cached reject);
    # the now-valid verdict IS persisted for later runs.
    C2 = BeamMemory(session_id="tCRF", db_path=temp_db)
    C2._detect_conflicts = _stub_detect_pair(a1, b1)
    r2 = C2.resolve_cross_session_conflicts()
    assert r2["llm_validations"] == 1, "the failed pair must be retried"
    assert r2["skipped_cached"] == 0
    assert len(_cache_rows(temp_db)) == 1


def test_content_edit_invalidates_cached_verdict(temp_db, monkeypatch):
    """A cached verdict is bound to the content snapshots of both memories:
    updating either memory's content (update_working keeps the id) makes the
    verdict stale — the pair is re-adjudicated and the stale row replaced,
    even though the pair ids and TTL are unchanged."""
    A = BeamMemory(session_id="tCRG", db_path=temp_db)
    B = BeamMemory(session_id="tCRG2", db_path=temp_db)
    a1 = A.remember("[USER] favorite color is blue", source="conversation",
                    importance=0.7, scope="global")
    b1 = B.remember("[USER] favorite color is green now", source="conversation",
                    importance=0.7, scope="global")
    monkeypatch.setenv("MNEMOSYNE_CROSS_SESSION_CONFLICT_RESOLUTION", "1")
    import mnemosyne.core.llm_conflict_detector as lcd
    monkeypatch.setattr(lcd, "LLM_CONFLICT_DETECTION_ENABLED", True)
    monkeypatch.setattr(lcd, "validate_conflict_pair",
                        lambda older, newer, session_id, db_path: (False, 0.2, None, "valid"))

    C1 = BeamMemory(session_id="tCRG", db_path=temp_db)
    C1._detect_conflicts = _stub_detect_pair(a1, b1)
    r1 = C1.resolve_cross_session_conflicts()
    assert r1["llm_validations"] == 1 and r1["skipped_cached"] == 0
    assert len(_cache_rows(temp_db)) == 1

    # edit one side of the pair (id retained, content changed).
    assert A.update_working(a1, content="[USER] favorite color is blue AND red")

    # the stale verdict is re-adjudicated (not reused) and its row replaced.
    C2 = BeamMemory(session_id="tCRG", db_path=temp_db)
    C2._detect_conflicts = _stub_detect_pair(a1, b1)
    r2 = C2.resolve_cross_session_conflicts()
    assert r2["llm_validations"] == 1, "a stale verdict must be re-adjudicated"
    assert r2["skipped_cached"] == 0
    rows = _cache_rows(temp_db)
    assert len(rows) == 1, "the stale row must be replaced, not duplicated"
    assert rows[0]["content_sig"] is not None
    assert rows[0]["verdict"] == "reject"

    # and the NEW content is now what the cache trusts: an unchanged rerun
    # skips without an LLM call.
    C3 = BeamMemory(session_id="tCRG", db_path=temp_db)
    C3._detect_conflicts = _stub_detect_pair(a1, b1)
    r3 = C3.resolve_cross_session_conflicts()
    assert r3["llm_validations"] == 0 and r3["skipped_cached"] == 1


def test_migrated_null_signature_re_adjudicated(temp_db, monkeypatch):
    """A legacy verdict row migrated WITHOUT a content_sig (NULL) must read
    as stale — re-adjudicated and its row replaced with a real signature —
    never trusted as a cache hit (the migration adds the column without
    populating existing rows)."""
    monkeypatch.setenv("MNEMOSYNE_CROSS_SESSION_CONFLICT_RESOLUTION", "1")
    import mnemosyne.core.llm_conflict_detector as lcd
    monkeypatch.setattr(lcd, "LLM_CONFLICT_DETECTION_ENABLED", True)

    A = BeamMemory(session_id="tCRL", db_path=temp_db)
    B = BeamMemory(session_id="tCRL2", db_path=temp_db)
    a1 = A.remember("[USER] favorite color is blue", source="conversation",
                    importance=0.7, scope="global")
    b1 = B.remember("[USER] favorite color is green now", source="conversation",
                    importance=0.7, scope="global")
    monkeypatch.setattr(lcd, "validate_conflict_pair",
                        lambda older, newer, session_id, db_path: (False, 0.2, None, "valid"))

    # seed the cache with one valid reject ...
    C1 = BeamMemory(session_id="tCRL", db_path=temp_db)
    C1._detect_conflicts = _stub_detect_pair(a1, b1)
    r1 = C1.resolve_cross_session_conflicts()
    assert r1["llm_validations"] == 1 and r1["skipped_cached"] == 0

    # ... then simulate the apply-time migration leaving the row
    # unsigned (NULL content_sig).
    legacy = sqlite3.connect(str(temp_db))
    legacy.execute("UPDATE cross_session_verdict_cache SET content_sig = NULL")
    legacy.commit()
    legacy.close()

    # a NULL signature must NOT be trusted as a hit.
    C2 = BeamMemory(session_id="tCRL", db_path=temp_db)
    C2._detect_conflicts = _stub_detect_pair(a1, b1)
    r2 = C2.resolve_cross_session_conflicts()
    assert r2["llm_validations"] == 1, "a NULL signature must be re-adjudicated"
    assert r2["skipped_cached"] == 0
    rows = _cache_rows(temp_db)
    assert len(rows) == 1 and rows[0]["content_sig"] is not None, (
        "the migrated row must be replaced with a signed one")


def test_content_sig_embedded_delimiter_no_collision(temp_db, monkeypatch):
    """The content-sig encoding must be delimiter-free.

    The old implementation hashed ``older + "<newline>---<newline>" + newer``
    (ACTUAL newline characters), which let a different pair whose text embeds
    that delimiter sequence collide on the same signature. This test pins the
    collision with real newlines and drives the SAME collision through the
    integration path: if the signature function regressed to the old
    delimiter encoding, the second (colliding) pair would be served from the
    cache instead of re-adjudicated.
    """
    from mnemosyne.core.beam import _csverdict_content_sig
    import hashlib

    sep = "\n---\n"  # the former delimiter (real newline characters)
    # Two DIFFERENT pairs whose concatenated contents are IDENTICAL under
    # the old delimiter encoding (the collision it could not prevent).
    pair_a = ("[USER] X", "[USER] Y" + sep + "[USER] Z")
    pair_b = ("[USER] X" + sep + "[USER] Y", "[USER] Z")
    assert pair_a != pair_b
    # The old encoding really does collide on this pair (documents why it
    # was unsafe); a regression to it must make this test fail.
    old_sig = lambda o, n: hashlib.sha256(f"{o}{sep}{n}".encode("utf-8")).hexdigest()
    assert old_sig(*pair_a) == old_sig(*pair_b)
    # The current JSON (length-delimited) encoding must not collide:
    assert _csverdict_content_sig(*pair_a) != _csverdict_content_sig(*pair_b)

    monkeypatch.setenv("MNEMOSYNE_CROSS_SESSION_CONFLICT_RESOLUTION", "1")
    import mnemosyne.core.llm_conflict_detector as lcd
    monkeypatch.setattr(lcd, "LLM_CONFLICT_DETECTION_ENABLED", True)
    monkeypatch.setattr(lcd, "validate_conflict_pair",
                        lambda older, newer, session_id, db_path: (False, 0.2, None, "valid"))

    A = BeamMemory(session_id="tCRM", db_path=temp_db)
    B = BeamMemory(session_id="tCRM2", db_path=temp_db)
    a1 = A.remember(pair_a[0], source="conversation",
                    importance=0.7, scope="global")
    b1 = B.remember(pair_a[1], source="conversation",
                    importance=0.7, scope="global")

    C1 = BeamMemory(session_id="tCRM", db_path=temp_db)
    C1._detect_conflicts = _stub_detect_pair(a1, b1)
    r1 = C1.resolve_cross_session_conflicts()
    assert r1["llm_validations"] == 1 and r1["skipped_cached"] == 0

    # An edit that moves the delimiter across the pair boundary changes the
    # pair to pair_b — the pair that collides with pair_a under the OLD
    # encoding. Under a regressed (delimiter) signature it would be served
    # from the cache; with the current encoding it must be re-adjudicated.
    assert A.update_working(a1, content=pair_b[0])
    assert B.update_working(b1, content=pair_b[1])
    C2 = BeamMemory(session_id="tCRM", db_path=temp_db)
    C2._detect_conflicts = _stub_detect_pair(a1, b1)
    r2 = C2.resolve_cross_session_conflicts()
    assert r2["llm_validations"] == 1, (
        "a pair that collides with the cached pair under the old "
        "delimiter encoding must still be re-adjudicated")
    assert r2["skipped_cached"] == 0


def test_cache_write_does_not_block_second_connection(temp_db, monkeypatch):
    """Cache writes must not hold the writer lock across a later LLM
    validation call: with a caller-owned deferred transaction and two
    rejected pairs (default WAL journal), a separate connection must be
    able to become a WRITER during the second validation. (timeout=0 so a
    regression fails fast instead of waiting out the default 5s busy
    timeout.) The flush is queued through the after-commit hook — visible
    from a third connection after the caller commits, and absent after the
    caller rolls back (the cache must not outlive its transaction)."""
    monkeypatch.setenv("MNEMOSYNE_CROSS_SESSION_CONFLICT_RESOLUTION", "1")
    import mnemosyne.core.llm_conflict_detector as lcd
    monkeypatch.setattr(lcd, "LLM_CONFLICT_DETECTION_ENABLED", True)

    A = BeamMemory(session_id="tCRH", db_path=temp_db)
    B = BeamMemory(session_id="tCRH2", db_path=temp_db)
    a1 = A.remember("[USER] fact one", source="conversation",
                    importance=0.7, scope="global")
    a2 = A.remember("[USER] fact two", source="conversation",
                    importance=0.7, scope="global")
    b1 = B.remember("[USER] fact one changed", source="conversation",
                    importance=0.7, scope="global")
    b2 = B.remember("[USER] fact two changed", source="conversation",
                    importance=0.7, scope="global")
    # A FRESH pair, uncached in either phase: each phase queues its own
    # reject, so the rollback phase verifies the discard of a verdict that
    # was actually queued (not an empty second phase).
    a3 = A.remember("[USER] fact three", source="conversation",
                    importance=0.7, scope="global")
    b3 = B.remember("[USER] fact three changed", source="conversation",
                    importance=0.7, scope="global")

    calls = {"n": 0}
    second_writes = []

    def _validate(older, newer, session_id=None, db_path=None):
        """Validator that performs a concurrent writer write on the 2nd call."""
        calls["n"] += 1
        if calls["n"] == 2:
            conn2 = sqlite3.connect(str(temp_db), timeout=0)
            try:
                conn2.execute(
                    "INSERT OR IGNORE INTO working_memory "
                    "(id, content, source, timestamp, session_id, scope) "
                    "VALUES ('tcrh-writer', '[USER] concurrent write', "
                    "'conversation', '2026-11-11T00:00:00', 'tCRH', 'global')")
                conn2.commit()
                second_writes.append(True)
            finally:
                conn2.close()
        return (False, 0.2, None, "valid")

    monkeypatch.setattr(lcd, "validate_conflict_pair", _validate)

    def _cache_count():
        """Row count of the verdict cache via an independent connection."""
        conn = sqlite3.connect(str(temp_db))
        try:
            return conn.execute(
                "SELECT COUNT(*) FROM cross_session_verdict_cache").fetchone()[0]
        except sqlite3.OperationalError:
            return 0  # the table does not exist yet
        finally:
            conn.close()

    def _run(pairs):
        """Open a resolver on the deferred transaction with the given pairs."""
        C = BeamMemory(session_id="tCRH", db_path=temp_db)
        C._detect_conflicts = (
            lambda items, similarity_threshold=0.88, min_gap_hours=1.0:
            pairs)
        # caller-owned deferred transaction (as the Hermes provider does).
        C.conn.execute("BEGIN DEFERRED")
        return C

    # Phase 1: commit path.
    C = _run([(a1, b1), (a2, b2)])
    try:
        r = C.resolve_cross_session_conflicts()
        assert r["llm_validations"] == 2
        assert r["invalidated"] == 0
        assert second_writes == [True], (
            "a second connection must be able to write while the apply is "
            "validating: the cache must not hold the writer lock across a "
            "validate_conflict_pair call")
        # the flush must NOT have written yet: it is queued behind the
        # caller's transaction, which still owns the writer lock.
        assert _cache_count() == 0, (
            "the flush must run after the caller's commit, not inside it")
        # the caller commits its transaction; the after-commit hook fires
        # and the flush writes on its own connection.
        C.conn.commit()
        # visible from an independent connection, without the caller
        # having committed anything cache-related itself.
        check = sqlite3.connect(str(temp_db), timeout=5.0)
        try:
            n = check.execute(
                "SELECT COUNT(*) FROM cross_session_verdict_cache").fetchone()[0]
        finally:
            check.close()
        assert n == 2, "the after-commit flush must persist both reject verdicts"
    finally:
        C.conn.close()

    # Phase 2: rollback path — the flush must NOT run for a transaction
    # the caller rolled back (the cache must not outlive it). Phase 2 uses
    # a FRESH uncached pair so it queues its own reject; the assertion
    # below proves that queued verdict is discarded on rollback (verified
    # from an independent connection), rather than an empty second phase.
    calls["n"] = 0
    C2 = _run([(a3, b3)])
    try:
        r2 = C2.resolve_cross_session_conflicts()
        assert r2["llm_validations"] == 1, (
            "the fresh pair must be validated and its reject queued")
        assert r2["skipped_cached"] == 0
        assert C2.conn.in_transaction
        assert _cache_count() == 2  # still only phase-1's verdicts (flush queued)
        C2.conn.rollback()
        # From an independent connection: the fresh verdict must be absent
        # (rollback dropped the queued flush), phase-1's rows intact.
        check2 = sqlite3.connect(str(temp_db), timeout=5.0)
        try:
            n2 = check2.execute(
                "SELECT COUNT(*) FROM cross_session_verdict_cache").fetchone()[0]
            fresh = check2.execute(
                "SELECT COUNT(*) FROM cross_session_verdict_cache "
                "WHERE older_id=? AND newer_id=?", (a3, b3)).fetchone()[0]
        finally:
            check2.close()
        assert n2 == 2 and fresh == 0, (
            "a rolled-back transaction must not flush its queued verdicts")
    finally:
        C2.conn.close()


def test_flush_waits_for_caller_commit_after_confirmed_pair(temp_db, monkeypatch):
    """Flush timing with a MIXED confirmed + rejected pair (the case a
    pure reject run never exercises): the confirmation's invalidate()
    legitimately holds the writer lock, but the reject's cache flush must
    still be queued as an after-commit hook and fire ONLY after the
    caller commits — and not at all if the caller rolls back."""
    monkeypatch.setenv("MNEMOSYNE_CROSS_SESSION_CONFLICT_RESOLUTION", "1")
    import mnemosyne.core.llm_conflict_detector as lcd
    monkeypatch.setattr(lcd, "LLM_CONFLICT_DETECTION_ENABLED", True)

    A = BeamMemory(session_id="tCRN", db_path=temp_db)
    B = BeamMemory(session_id="tCRN2", db_path=temp_db)
    a1 = A.remember("[USER] favorite color is blue", source="conversation",
                    importance=0.7, scope="global")
    b1 = B.remember("[USER] favorite color is green now", source="conversation",
                    importance=0.7, scope="global")
    a2 = A.remember("[USER] fact two", source="conversation",
                    importance=0.7, scope="global")
    b2 = B.remember("[USER] fact two changed", source="conversation",
                    importance=0.7, scope="global")
    # A FRESH pair, uncached in either phase: the rollback phase queues its
    # own reject, so it verifies the discard of a verdict that was actually
    # queued (not an empty second phase).
    a3 = A.remember("[USER] fact three", source="conversation",
                    importance=0.7, scope="global")
    b3 = B.remember("[USER] fact three changed", source="conversation",
                    importance=0.7, scope="global")

    def _validate(older, newer, session_id=None, db_path=None):
        """Validator: the mixed pair confirms, every other pair rejects."""
        # The mixed pair (favorite color) is CONFIRMED — its invalidate()
        # legitimately takes the writer lock; every other pair is REJECTED
        # (queued for the cache). Content-based so phase ordering (and the
        # fresh rollback pair) is handled uniformly.
        if older == "[USER] favorite color is blue":
            return (True, 0.95, None, "valid")
        return (False, 0.2, None, "valid")

    monkeypatch.setattr(lcd, "validate_conflict_pair", _validate)

    def _cache_count():
        """Row count of the verdict cache via an independent connection."""
        conn = sqlite3.connect(str(temp_db))
        try:
            return conn.execute(
                "SELECT COUNT(*) FROM cross_session_verdict_cache").fetchone()[0]
        except sqlite3.OperationalError:
            return 0
        finally:
            conn.close()

    def _run(pairs):
        """Open a resolver on the deferred transaction with the given pairs."""
        C = BeamMemory(session_id="tCRN", db_path=temp_db)
        C._detect_conflicts = (
            lambda items, similarity_threshold=0.88, min_gap_hours=1.0:
            pairs)
        C.conn.execute("BEGIN DEFERRED")
        return C

    # commit path: the flush is queued, fires only on the caller's commit.
    # Pair (a1,b1) is the MIXED confirmed one (its invalidate() takes the
    # writer lock); pair (a2,b2) is rejected and queued for the cache.
    C = _run([(a1, b1), (a2, b2)])
    try:
        r = C.resolve_cross_session_conflicts()
        assert r["llm_validations"] == 2
        assert r["conflicts_resolved"] == 1 and r["invalidated"] == 1
        assert _cache_count() == 0, (
            "with the caller's transaction still open the flush must wait")
        C.conn.commit()
        check = sqlite3.connect(str(temp_db), timeout=5.0)
        try:
            n = check.execute(
                "SELECT COUNT(*) FROM cross_session_verdict_cache").fetchone()[0]
        finally:
            check.close()
        assert n == 1, "the after-commit flush must persist the reject verdict"
    finally:
        C.conn.close()

    # rollback path: the FRESH uncached pair (a3,b3) is validated and its
    # reject queued; the rollback must drop that queued verdict (verified
    # from an independent connection) rather than an empty second phase.
    C2 = _run([(a3, b3)])
    try:
        r2 = C2.resolve_cross_session_conflicts()
        assert r2["llm_validations"] == 1, (
            "the fresh pair must be validated and its reject queued")
        assert r2["skipped_cached"] == 0
        assert C2.conn.in_transaction
        assert _cache_count() == 1  # still only phase-1's verdict (flush queued)
        C2.conn.rollback()
        check2 = sqlite3.connect(str(temp_db), timeout=5.0)
        try:
            n2 = check2.execute(
                "SELECT COUNT(*) FROM cross_session_verdict_cache").fetchone()[0]
            fresh = check2.execute(
                "SELECT COUNT(*) FROM cross_session_verdict_cache "
                "WHERE older_id=? AND newer_id=?", (a3, b3)).fetchone()[0]
        finally:
            check2.close()
        assert n2 == 1 and fresh == 0, (
            "a rolled-back transaction must not flush its queued verdicts")
    finally:
        C2.conn.close()


def test_dry_run_cold_and_evaluated_preview(temp_db, monkeypatch):
    """Dry-run cache contract: a cold plain preview creates no table; an
    evaluated (llm_eval) uncached rejection persists no row; a cached
    preview preserves the complete row, including content_sig, confidence,
    decided_at and expires_at (row counts alone could not catch an
    overwrite of any of those)."""
    A = BeamMemory(session_id="tCRI", db_path=temp_db)
    B = BeamMemory(session_id="tCRI2", db_path=temp_db)
    a1 = A.remember("[USER] favorite color is blue", source="conversation",
                    importance=0.7, scope="global")
    b1 = B.remember("[USER] favorite color is green now", source="conversation",
                    importance=0.7, scope="global")
    monkeypatch.setenv("MNEMOSYNE_CROSS_SESSION_CONFLICT_RESOLUTION", "1")
    import mnemosyne.core.llm_conflict_detector as lcd
    monkeypatch.setattr(lcd, "LLM_CONFLICT_DETECTION_ENABLED", True)
    monkeypatch.setattr(lcd, "validate_conflict_pair",
                        lambda older, newer, session_id, db_path: (False, 0.2, None, "valid"))

    def _table_exists():
        conn = sqlite3.connect(str(temp_db))
        try:
            return conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' "
                "AND name='cross_session_verdict_cache'").fetchone()
        finally:
            conn.close()

    # 1. cold plain preview: no table is created (reads never create
    #    schema) and nothing is skipped.
    C0 = BeamMemory(session_id="tCRI", db_path=temp_db)
    C0._detect_conflicts = _stub_detect_pair(a1, b1)
    r0 = C0.resolve_cross_session_conflicts(dry_run=True)
    assert r0["skipped_cached"] == 0
    assert _table_exists() is None, (
        "a cold plain preview must not create the cache table")

    # 2. seed with an apply.
    C1 = BeamMemory(session_id="tCRI", db_path=temp_db)
    C1._detect_conflicts = _stub_detect_pair(a1, b1)
    C1.resolve_cross_session_conflicts()
    assert len(_cache_rows(temp_db)) == 1
    before = _cache_rows(temp_db)[0]

    # 3. evaluated uncached rejection (fresh pair): persists no row and
    #    leaves the seeded row untouched.
    a2 = A.remember("[USER] favorite food is pasta", source="conversation",
                    importance=0.7, scope="global")
    b2 = B.remember("[USER] favorite food is ramen now", source="conversation",
                    importance=0.7, scope="global")
    C2 = BeamMemory(session_id="tCRI", db_path=temp_db)
    C2._detect_conflicts = _stub_detect_pair(a2, b2)
    r2 = C2.resolve_cross_session_conflicts(dry_run=True, llm_eval=True)
    assert r2["llm_validations"] == 1
    rows = _cache_rows(temp_db)
    assert len(rows) == 1, "an evaluated dry-run rejection must persist no verdict"
    assert rows[0] == before

    # 4. cached preview: reports the skip and preserves the complete row.
    C3 = BeamMemory(session_id="tCRI", db_path=temp_db)
    C3._detect_conflicts = _stub_detect_pair(a1, b1)
    r3 = C3.resolve_cross_session_conflicts(dry_run=True)
    assert r3["skipped_cached"] == 1
    after = _cache_rows(temp_db)
    assert len(after) == 1
    assert after[0] == before, "a cached preview must preserve the full row"

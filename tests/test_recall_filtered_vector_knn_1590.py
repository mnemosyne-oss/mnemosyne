"""Regression tests for filtered episodic vector KNN recall (#1590).

In the sqlite-vec ``pure`` KNN path of ``BeamMemory.recall``, episodic vector
candidate selection previously requested ``max(top_k * 3, 20)`` nearest
neighbors from ``vec_episodes`` without applying episodic eligibility filters,
filtering only when hydrating ``episodic_memory`` rows afterward. When 20+
nearer episodes failed the active filter (``veracity``, ``memory_type``,
``source``, date/channel/author/session scope, or active-row lifecycle), a
filtered ``top_k=5`` recall missed eligible vector matches that had no lexical
overlap with the query.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from unittest.mock import patch

import numpy as np
import pytest

import mnemosyne.core.beam as beam_module
from mnemosyne.core.beam import (
    BeamMemory,
    _in_memory_vec_search,
    _vec_search,
    _vec_search_with_blobs,
)
from mnemosyne.core.memory import Mnemosyne
from mnemosyne.mcp_tools import handle_tool_call

# Zero lexical overlap between query, target, and distractors so ONLY the
# episodic vector arm can surface the target.
QUERY = "why did the nightly backup fail"
TARGET_CONTENT = "volume mount missing after host reboot"
DISTRACTOR_PREFIX = "unrelated telemetry packet sequence item"


def _query_vector(dim: int | None = None) -> np.ndarray:
    width = dim or beam_module.EMBEDDING_DIM
    vec = np.zeros(width, dtype=np.float32)
    vec[0] = 1.0
    return vec


def _target_vector(dim: int | None = None) -> np.ndarray:
    """Unit vector strictly further than ``_query_vector`` in float32, int8, and bit,
    while scoring well above ``EM_VEC_ADMIT`` (0.62) in every encoding."""
    width = dim or beam_module.EMBEDDING_DIM
    vec = np.zeros(width, dtype=np.float32)
    vec[0] = 0.9
    spread = min(16, width - 1)
    tail_val = float(np.sqrt((1.0 - 0.81) / spread))
    vec[1 : 1 + spread] = tail_val
    return vec


def _install_stub_embeddings(monkeypatch: pytest.MonkeyPatch, dim: int | None = None):
    q_vec = _query_vector(dim)
    t_vec = _target_vector(dim)

    def fake_embed_query(_text: str) -> np.ndarray:
        return q_vec.copy()

    def fake_embed(texts):
        if isinstance(texts, str):
            texts = [texts]
        out = []
        for text in texts:
            if text == TARGET_CONTENT:
                out.append(t_vec.copy())
            else:
                out.append(q_vec.copy())
        return np.stack(out) if out else np.empty((0, len(q_vec)), dtype=np.float32)

    monkeypatch.setattr(beam_module._embeddings, "available", lambda: True)
    monkeypatch.setattr(beam_module._embeddings, "embed_query", fake_embed_query)
    monkeypatch.setattr(beam_module._embeddings, "embed", fake_embed)
    return q_vec, t_vec


def _assert_active_pure_sqlite_vec(beam: BeamMemory, expected_min_rows: int) -> None:
    """Prove sqlite-vec is active in pure KNN mode so tests are never vacuous."""
    assert beam_module._SQLITE_VEC_AVAILABLE is True, "sqlite_vec extension must be loaded"
    assert beam_module._vec_available(beam.conn) is True, "vec_episodes must be active"
    assert beam_module._classify_vec_store_regime(beam.conn, "vec_episodes") == "pure"
    vec_count = beam.conn.execute("SELECT COUNT(*) FROM vec_episodes").fetchone()[0]
    assert vec_count >= expected_min_rows


def _seed_episodic_neighbors(
    beam: BeamMemory,
    *,
    distractor_count: int = 21,
    distractor_overrides: dict | None = None,
    target_overrides: dict | None = None,
) -> str:
    """Insert ``distractor_count`` exact-match ineligible episodes plus 1 slightly
    further eligible episode, populating ``vec_episodes`` and ``memory_embeddings``."""
    q_vec = _query_vector()
    t_vec = _target_vector()
    now_iso = "2026-09-10T12:00:00+00:00"

    base_distractor = {
        "source": "noise",
        "timestamp": now_iso,
        "importance": 0.7,
        "session_id": beam.session_id,
        "scope": "global",
        "veracity": "inferred",
        "memory_type": "artifact",
        "channel_id": "chan-noise",
        "author_id": "bot-noise",
        "author_type": "agent",
        "valid_until": None,
        "superseded_by": None,
    }
    if distractor_overrides:
        base_distractor.update(distractor_overrides)

    base_target = {
        "source": "wanted",
        "timestamp": now_iso,
        "importance": 0.7,
        "session_id": beam.session_id,
        "scope": "global",
        "veracity": "stated",
        "memory_type": "instruction",
        "channel_id": "chan-wanted",
        "author_id": "alice",
        "author_type": "human",
        "valid_until": None,
        "superseded_by": None,
    }
    if target_overrides:
        base_target.update(target_overrides)

    q_json = json.dumps(q_vec.tolist())
    t_json = json.dumps(t_vec.tolist())

    for idx in range(distractor_count):
        mid = f"ep-dist-{idx:04d}"
        cur = beam.conn.execute(
            """
            INSERT INTO episodic_memory (
                id, content, source, timestamp, importance, session_id, scope,
                veracity, memory_type, channel_id, author_id, author_type,
                valid_until, superseded_by
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                mid,
                f"{DISTRACTOR_PREFIX} {idx}",
                base_distractor["source"],
                base_distractor["timestamp"],
                base_distractor["importance"],
                base_distractor["session_id"],
                base_distractor["scope"],
                base_distractor["veracity"],
                base_distractor["memory_type"],
                base_distractor["channel_id"],
                base_distractor["author_id"],
                base_distractor["author_type"],
                base_distractor["valid_until"],
                base_distractor["superseded_by"],
            ),
        )
        beam_module._vec_table_insert(
            beam.conn, "vec_episodes", int(cur.lastrowid), q_vec.tolist(), commit=False
        )
        beam.conn.execute(
            "INSERT OR REPLACE INTO memory_embeddings (memory_id, embedding_json, model) VALUES (?, ?, 'stub')",
            (mid, q_json),
        )

    target_id = "ep-target-wanted"
    cur = beam.conn.execute(
        """
        INSERT INTO episodic_memory (
            id, content, source, timestamp, importance, session_id, scope,
            veracity, memory_type, channel_id, author_id, author_type,
            valid_until, superseded_by
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            target_id,
            TARGET_CONTENT,
            base_target["source"],
            base_target["timestamp"],
            base_target["importance"],
            base_target["session_id"],
            base_target["scope"],
            base_target["veracity"],
            base_target["memory_type"],
            base_target["channel_id"],
            base_target["author_id"],
            base_target["author_type"],
            base_target["valid_until"],
            base_target["superseded_by"],
        ),
    )
    beam_module._vec_table_insert(
        beam.conn, "vec_episodes", int(cur.lastrowid), t_vec.tolist(), commit=False
    )
    beam.conn.execute(
        "INSERT OR REPLACE INTO memory_embeddings (memory_id, embedding_json, model) VALUES (?, ?, 'stub')",
        (target_id, t_json),
    )
    beam.conn.commit()
    return target_id


@pytest.mark.parametrize(
    ("recall_kwargs", "distractor_overrides", "target_overrides"),
    [
        ({"veracity": "stated"}, None, None),
        ({"memory_type": "instruction"}, None, None),
        ({"source": "wanted"}, None, None),
        (
            {"veracity": "stated", "memory_type": "instruction", "source": "wanted"},
            None,
            None,
        ),
        ({"topic": "wanted"}, None, None),
        (
            {"from_date": "2026-09-10"},
            {"timestamp": "2026-09-09T12:00:00+00:00"},
            {"timestamp": "2026-09-10T12:00:00+00:00"},
        ),
        (
            {"to_date": "2026-09-10"},
            {"timestamp": "2026-09-11T12:00:00+00:00"},
            {"timestamp": "2026-09-10T12:00:00+00:00"},
        ),
        ({"channel_id": "chan-wanted"}, None, None),
        ({"author_id": "alice"}, None, None),
        ({"author_type": "human"}, None, None),
        # Session scope eligibility on an unfiltered call: 21 nearer foreign-session
        # episodes must not hide the caller session's own episode.
        (
            {},
            {"session_id": "foreign-session", "scope": "session"},
            {"session_id": "knn-elig", "scope": "session"},
        ),
        # Lifecycle eligibility on an unfiltered call: 21 nearer superseded or
        # expired episodes must not hide the active episode.
        (
            {},
            {"superseded_by": "ep-replacement"},
            {"superseded_by": None},
        ),
        (
            {},
            {"valid_until": (datetime.now(timezone.utc) - timedelta(days=2)).isoformat()},
            {"valid_until": (datetime.now(timezone.utc) + timedelta(days=2)).isoformat()},
        ),
    ],
    ids=[
        "veracity",
        "memory_type",
        "source",
        "combined_labels_and_source",
        "topic",
        "from_date",
        "to_date",
        "channel_id",
        "author_id",
        "author_type",
        "session_scope",
        "superseded",
        "expired_valid_until",
    ],
)
def test_filtered_recall_finds_episodic_vector_hit_beyond_initial_knn_window(
    tmp_path, monkeypatch, recall_kwargs, distractor_overrides, target_overrides
):
    pytest.importorskip("sqlite_vec")
    monkeypatch.setenv("MNEMOSYNE_POLYPHONIC_RECALL", "0")
    monkeypatch.setenv("MNEMOSYNE_FACT_RECALL_ENABLED", "0")
    _install_stub_embeddings(monkeypatch)

    beam = BeamMemory(session_id="knn-elig", db_path=tmp_path / "beam.db")
    target_id = _seed_episodic_neighbors(
        beam,
        distractor_count=21,
        distractor_overrides=distractor_overrides,
        target_overrides=target_overrides,
    )
    _assert_active_pure_sqlite_vec(beam, expected_min_rows=22)

    # At top_k=5, max(top_k * 3, 20) == 20, so the 21 nearer ineligible rows
    # completely saturate an unfiltered KNN prefix.
    results_k5 = beam.recall(QUERY, top_k=5, **recall_kwargs)
    assert [row["id"] for row in results_k5] == [target_id]
    assert results_k5[0]["tier"] == "episodic"
    assert results_k5[0]["fts_score"] == 0.0
    assert results_k5[0]["dense_score"] >= beam_module.EM_VEC_ADMIT

    # Consistency between top_k=5 and top_k=8 (from the #1590 reproduction table).
    results_k8 = beam.recall(QUERY, top_k=8, **recall_kwargs)
    assert [row["id"] for row in results_k8] == [target_id]


@pytest.mark.parametrize("vec_type", ["float32", "int8", "bit"])
def test_filtered_recall_recovers_episodic_match_across_all_vec0_encodings(
    tmp_path, monkeypatch, vec_type
):
    pytest.importorskip("sqlite_vec")
    monkeypatch.setenv("MNEMOSYNE_POLYPHONIC_RECALL", "0")
    monkeypatch.setattr(beam_module, "VEC_TYPE", vec_type)
    _install_stub_embeddings(monkeypatch)

    beam = BeamMemory(session_id=f"enc-{vec_type}", db_path=tmp_path / f"{vec_type}.db")
    assert beam_module._vec_table_type_strict(beam.conn) == vec_type
    target_id = _seed_episodic_neighbors(beam, distractor_count=25)
    _assert_active_pure_sqlite_vec(beam, expected_min_rows=26)

    for filter_kwargs in (
        {"veracity": "stated"},
        {"memory_type": "instruction"},
        {"source": "wanted"},
    ):
        results = beam.recall(QUERY, top_k=5, **filter_kwargs)
        assert [row["id"] for row in results] == [target_id], (vec_type, filter_kwargs)
        assert results[0]["dense_score"] >= beam_module.EM_VEC_ADMIT


def test_filtered_recall_finds_episodic_match_beyond_sqlite_vec_4096_knn_ceiling(
    tmp_path, monkeypatch
):
    """Even when >4096 nearer ineligible episodes sit in vec_episodes, filtered
    recall at top_k=5 still finds the eligible vector match without hitting
    sqlite-vec's k<=4096 ceiling."""
    pytest.importorskip("sqlite_vec")
    monkeypatch.setenv("MNEMOSYNE_POLYPHONIC_RECALL", "0")
    dim = 32
    monkeypatch.setattr(beam_module, "EMBEDDING_DIM", dim)
    monkeypatch.setattr(beam_module, "VEC_TYPE", "float32")
    q_vec, t_vec = _install_stub_embeddings(monkeypatch, dim=dim)

    beam = BeamMemory(session_id="beyond-4096", db_path=tmp_path / "large.db")
    now_iso = "2026-09-10T12:00:00+00:00"
    q_json = json.dumps(q_vec.tolist())
    t_json = json.dumps(t_vec.tolist())

    distractor_rows = [
        (
            i,
            f"d-{i:05d}",
            f"{DISTRACTOR_PREFIX} {i}",
            "noise",
            now_iso,
            0.6,
            "beyond-4096",
            "global",
            "inferred",
            "artifact",
        )
        for i in range(1, 4105)
    ]
    with beam.conn:
        beam.conn.executemany(
            """
            INSERT INTO episodic_memory (
                rowid, id, content, source, timestamp, importance, session_id,
                scope, veracity, memory_type
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            distractor_rows
            + [
                (
                    4105,
                    "target-4105",
                    TARGET_CONTENT,
                    "wanted",
                    now_iso,
                    0.8,
                    "beyond-4096",
                    "global",
                    "stated",
                    "instruction",
                )
            ],
        )
        beam.conn.executemany(
            "INSERT INTO vec_episodes(rowid, embedding) VALUES (?, ?)",
            [(i, q_json) for i in range(1, 4105)] + [(4105, t_json)],
        )

    _assert_active_pure_sqlite_vec(beam, expected_min_rows=4105)

    for filter_kwargs in (
        {"veracity": "stated"},
        {"memory_type": "instruction"},
        {"source": "wanted"},
    ):
        results = beam.recall(QUERY, top_k=5, _track_recall=False, **filter_kwargs)
        assert [row["id"] for row in results] == ["target-4105"]


def test_mnemosyne_sdk_and_mcp_tool_filtered_recall_recover_episodic_vector_match(
    tmp_path, monkeypatch
):
    """End-to-end coverage through Mnemosyne.recall() and MCP mnemosyne_recall."""
    pytest.importorskip("sqlite_vec")
    monkeypatch.setenv("MNEMOSYNE_POLYPHONIC_RECALL", "0")
    monkeypatch.setenv("MNEMOSYNE_ENHANCED_RECALL", "0")
    _install_stub_embeddings(monkeypatch)

    mem = Mnemosyne(session_id="e2e-1590", db_path=str(tmp_path / "e2e.db"))
    target_id = _seed_episodic_neighbors(mem.beam, distractor_count=22)
    _assert_active_pure_sqlite_vec(mem.beam, expected_min_rows=23)

    for filter_kwargs in (
        {"veracity": "stated"},
        {"memory_type": "instruction"},
        {"source": "wanted"},
    ):
        sdk_results = mem.recall(QUERY, top_k=5, **filter_kwargs)
        assert [row["id"] for row in sdk_results] == [target_id]

    with patch("mnemosyne.mcp_tools._create_instance", return_value=mem):
        for tool_args in (
            {"query": QUERY, "limit": 5, "veracity": " stated "},
            {"query": QUERY, "limit": 5, "memory_type": " instruction "},
            {"query": QUERY, "limit": 5, "source": "wanted"},
        ):
            payload = handle_tool_call("mnemosyne_recall", tool_args)
            assert [row["id"] for row in payload["results"]] == [target_id]


def test_unfiltered_common_case_keeps_single_knn_pass_without_subquery_scan(
    tmp_path, monkeypatch
):
    """When the initial KNN window already yields k eligible episodes (or the
    whole vec_episodes table has < k rows), no second filtered vec0 scan runs."""
    pytest.importorskip("sqlite_vec")
    monkeypatch.setenv("MNEMOSYNE_POLYPHONIC_RECALL", "0")
    _install_stub_embeddings(monkeypatch)

    beam = BeamMemory(session_id="fast-path", db_path=tmp_path / "fast.db")
    # 25 eligible rows: initial k=20 window has 20/20 eligible rows.
    _seed_episodic_neighbors(
        beam,
        distractor_count=24,
        distractor_overrides={
            "veracity": "stated",
            "memory_type": "instruction",
            "source": "wanted",
        },
    )
    _assert_active_pure_sqlite_vec(beam, expected_min_rows=25)

    statements: list[str] = []
    beam.conn.set_trace_callback(statements.append)
    try:
        results = beam.recall(QUERY, top_k=5, _track_recall=False)
    finally:
        beam.conn.set_trace_callback(None)

    assert len(results) == 5
    vec_match_queries = [
        sql for sql in statements if "FROM vec_episodes" in sql and "MATCH" in sql
    ]
    assert len(vec_match_queries) == 1
    assert "rowid IN" not in vec_match_queries[0]


def test_blobless_vec_search_and_in_memory_fallback_apply_eligibility_before_k(
    tmp_path, monkeypatch
):
    """Direct _vec_search fallback and non-sqlite-vec _in_memory_vec_search must
    also apply episodic eligibility before truncating to k."""
    pytest.importorskip("sqlite_vec")
    monkeypatch.setenv("MNEMOSYNE_POLYPHONIC_RECALL", "0")
    q_vec, _ = _install_stub_embeddings(monkeypatch)

    beam = BeamMemory(session_id="fallbacks", db_path=tmp_path / "fallbacks.db")
    target_id = _seed_episodic_neighbors(beam, distractor_count=25)
    _assert_active_pure_sqlite_vec(beam, expected_min_rows=26)
    target_rowid = beam.conn.execute(
        "SELECT rowid FROM episodic_memory WHERE id = ?", (target_id,)
    ).fetchone()[0]

    # 1) Direct _vec_search with eligibility_sql
    vec_only = _vec_search(
        beam.conn,
        q_vec.tolist(),
        k=20,
        eligibility_sql="veracity = ? AND memory_type = ?",
        eligibility_params=("stated", "instruction"),
    )
    assert [row["rowid"] for row in vec_only] == [target_rowid]

    # 2) Direct _vec_search_with_blobs with eligibility_sql
    blob_rows, _ = _vec_search_with_blobs(
        beam.conn,
        q_vec.tolist(),
        k=20,
        eligibility_sql="source = ?",
        eligibility_params=("wanted",),
    )
    assert [row["rowid"] for row in blob_rows] == [target_rowid]

    # 3) Non-sqlite-vec _in_memory_vec_search fallback inside BeamMemory.recall
    in_mem_rows = _in_memory_vec_search(
        beam.conn,
        q_vec,
        k=20,
        eligibility_sql="veracity = ?",
        eligibility_params=("stated",),
    )
    assert [row["rowid"] for row in in_mem_rows] == [target_rowid]

    monkeypatch.setattr(beam_module, "_vec_available", lambda _conn: False)
    fallback_recall = beam.recall(QUERY, top_k=5, veracity="stated", _track_recall=False)
    assert [row["id"] for row in fallback_recall] == [target_id]


def test_adversarial_edge_cases_generators_transactions_and_enhanced_cache(
    tmp_path, monkeypatch
):
    """Exercise single-use iterator params, transaction/deferred-batch boundaries,
    closed-connection interrupt preservation, helper signature guards, and
    enhanced-recall cache invalidation across v34 -> v35."""
    pytest.importorskip("sqlite_vec")
    monkeypatch.setenv("MNEMOSYNE_POLYPHONIC_RECALL", "0")
    q_vec, _ = _install_stub_embeddings(monkeypatch)

    # 1) _supports_eligibility_kwargs adversarial callables
    check = beam_module._supports_eligibility_kwargs
    assert check(None) is False
    assert check("not_callable") is False
    assert check(BeamMemory) is False
    assert check(lambda conn, emb, k=20: []) is False

    def _positional_only(conn, emb, k=20, eligibility_sql=None, eligibility_params=(), /):
        return []

    assert check(_positional_only) is False
    assert check(lambda *a, **kw: []) is True
    assert check(_vec_search) is True
    assert check(_vec_search_with_blobs) is True
    assert check(_in_memory_vec_search) is True

    beam = BeamMemory(session_id="adv-1590", db_path=tmp_path / "adv.db")
    target_id = _seed_episodic_neighbors(beam, distractor_count=25)
    _assert_active_pure_sqlite_vec(beam, expected_min_rows=26)
    target_rowid = beam.conn.execute(
        "SELECT rowid FROM episodic_memory WHERE id = ?", (target_id,)
    ).fetchone()[0]

    # 2) Single-use generator eligibility_params must not exhaust between
    # the fast probe filter and the rowid IN (...) replenishment query.
    blob_rows, _ = _vec_search_with_blobs(
        beam.conn,
        q_vec.tolist(),
        k=20,
        eligibility_sql="veracity = ? AND memory_type = ?",
        eligibility_params=(val for val in ("stated", "instruction")),
    )
    assert [row["rowid"] for row in blob_rows] == [target_rowid]
    assert not beam.conn.in_transaction

    plain_rows = _vec_search(
        beam.conn,
        q_vec.tolist(),
        k=20,
        eligibility_sql="veracity = ? AND source = ?",
        eligibility_params=(val for val in ("stated", "wanted")),
    )
    assert [row["rowid"] for row in plain_rows] == [target_rowid]
    assert not beam.conn.in_transaction

    # 3) Outer transaction and _deferred_commits boundaries stay intact.
    beam.conn.execute("BEGIN")
    try:
        in_tx = beam.recall(QUERY, top_k=5, veracity="stated", _track_recall=False)
        assert [row["id"] for row in in_tx] == [target_id]
        assert beam.conn.in_transaction
    finally:
        beam.conn.rollback()
    assert not beam.conn.in_transaction

    with beam_module._deferred_commits(beam.conn):
        in_batch = beam.recall(QUERY, top_k=5, source="wanted")
        assert [row["id"] for row in in_batch] == [target_id]
    assert not beam.conn.in_transaction

    # 4) Closed connection inside _episodic_vec_snapshot preserves KeyboardInterrupt.
    import sqlite3 as _sqlite3

    ephemeral = _sqlite3.connect(":memory:")
    with pytest.raises(KeyboardInterrupt, match="mid-snapshot interrupt"):
        with beam_module._episodic_vec_snapshot(ephemeral, True):
            ephemeral.close()
            raise KeyboardInterrupt("mid-snapshot interrupt")

    # 5) Enhanced recall (MNEMOSYNE_ENHANCED_RECALL=1) finds the filtered match
    # and does not reuse a stale v34 empty-result cache entry.
    monkeypatch.setenv("MNEMOSYNE_ENHANCED_RECALL", "1")
    mem = Mnemosyne(session_id="adv-1590", db_path=str(tmp_path / "adv.db"))
    with monkeypatch.context() as stale_ctx:
        stale_ctx.setattr(BeamMemory, "_ENHANCED_RECALL_CACHE_VERSION", 34)
        stale_ctx.setattr(
            beam_module,
            "_vec_search_with_blobs",
            lambda conn, emb, k=20: ([], None),
        )
        assert mem.recall(QUERY, top_k=5, veracity="stated") == []

    fresh = mem.recall(QUERY, top_k=5, veracity="stated")
    assert [row["id"] for row in fresh] == [target_id]


"""Regression coverage for enhanced-recall cache request isolation (#513)."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import sqlite3
from contextlib import closing, nullcontext
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from mnemosyne.core import beam as beam_module
from mnemosyne.core.beam import BeamMemory
from mnemosyne.core.config import MnemosyneConfig, get_config
from mnemosyne.core.query_cache import QueryCache


@pytest.fixture(autouse=True)
def reset_config_singleton():
    """Do not leak a temporary config directory into later test modules."""
    MnemosyneConfig.reset_instance()
    yield
    MnemosyneConfig.reset_instance()


@pytest.fixture
def enhanced(monkeypatch, tmp_path: Path):
    """A deterministic enhanced-recall instance whose base pipeline is observable."""
    monkeypatch.setenv("MNEMOSYNE_ENHANCED_RECALL", "1")
    monkeypatch.setattr(
        beam_module, "resolve_beam_runtime", lambda: SimpleNamespace(cross_session=False, polyphonic_recall=False)
    )
    memory = BeamMemory(session_id="session-a", db_path=tmp_path / "memories.db")
    calls = []

    def fake_recall(query, top_k=40, **kwargs):
        calls.append((query, top_k, kwargs.copy()))
        if kwargs.get("explain"):
            return {
                "query": query,
                "top_k": top_k,
                "engine": "linear",
                "results": [{"id": "explained", "content": query, "score": 1.0}],
                "explain": {"trace": "kept"},
            }
        return [{"id": f"result-{len(calls)}", "content": query, "score": 1.0}]

    memory.recall = fake_recall
    yield memory, calls
    memory.conn.close()
    if getattr(memory, "_query_cache", None) is not None:
        memory._query_cache.close()


def _call(memory: BeamMemory, query: str = "private query", **kwargs):
    return memory.recall_enhanced(
        query,
        use_weibull=False,
        use_mmr=False,
        use_intent=False,
        use_synonyms=False,
        **kwargs,
    )


def _close_memory(memory: BeamMemory | None) -> None:
    if memory is None:
        return
    try:
        cache = getattr(memory, "_query_cache", None)
        if cache is not None:
            cache.close()
    finally:
        memory.conn.close()


def test_transactional_enhanced_recall_keeps_shared_cache_separate(enhanced):
    memory, calls = enhanced
    warmed = _call(memory, "weather forecast")
    assert _call(memory, "weather forecast") == warmed
    assert len(calls) == 1

    memory.conn.execute("BEGIN")
    try:
        assert _call(memory, "weather forecast") != warmed
        _call(memory, "train timetable")
        assert len(calls) == 3
    finally:
        memory.conn.rollback()

    assert _call(memory, "weather forecast") == warmed
    assert len(calls) == 3
    _call(memory, "train timetable")
    assert len(calls) == 4


def test_real_enhanced_recall_respects_rollback_without_warming_shared_cache(
    monkeypatch, tmp_path: Path,
):
    monkeypatch.setenv("MNEMOSYNE_ENHANCED_RECALL", "1")
    monkeypatch.setenv("MNEMOSYNE_NO_EMBEDDINGS", "1")
    memory = BeamMemory(session_id="session-a", db_path=tmp_path / "memories.db")
    try:
        committed = memory.remember("orchestra rehearsal schedule")
        memory.conn.execute("BEGIN IMMEDIATE")
        with beam_module._deferred_commits(memory.conn, immediate=True):
            draft = memory.remember("bookshop timetable revision")
            results = _call(memory, "bookshop timetable", _track_recall=False)
            assert draft in {row["id"] for row in results}
            assert not (tmp_path / "query_cache.db").exists()
        memory.conn.rollback()

        results = _call(memory, "bookshop timetable", _track_recall=False)
        assert draft not in {row["id"] for row in results}
        results = _call(memory, "orchestra rehearsal", _track_recall=False)
        assert committed in {row["id"] for row in results}
        assert (tmp_path / "query_cache.db").is_file()
    finally:
        if memory.conn.in_transaction:
            memory.conn.rollback()
        _close_memory(memory)


def test_enhanced_recall_does_not_store_results_from_an_old_cache_generation(
    enhanced, monkeypatch,
):
    memory, calls = enhanced
    cache_path = memory.db_path.parent / "query_cache.db"
    memory._query_cache = QueryCache(db_path=cache_path)
    peer = QueryCache(db_path=cache_path)
    base_recall = memory.recall

    def recall_during_cache_refresh(query, top_k, **kwargs):
        rows = base_recall(query, top_k=top_k, **kwargs)
        peer.invalidate()
        return rows

    try:
        with monkeypatch.context() as patch:
            patch.setattr(memory, "recall", recall_during_cache_refresh)
            assert _call(memory, "weather forecast") == [
                {"id": "result-1", "content": "weather forecast", "score": 1.0},
            ]

        # Inspect both stores before a second lookup can replace the entry.
        assert memory._query_cache.stats()["size"] == 0
        with closing(sqlite3.connect(cache_path)) as observer:
            assert observer.execute("SELECT COUNT(*) FROM query_cache").fetchone()[0] == 0

        fresh = _call(memory, "weather forecast")
        assert _call(memory, "weather forecast") == fresh
        assert len(calls) == 2
        with closing(sqlite3.connect(cache_path)) as observer:
            assert observer.execute("SELECT COUNT(*) FROM query_cache").fetchone()[0] == 1
    finally:
        peer.close()


@pytest.mark.parametrize("engine", ["linear", "linear-facts", "polyphonic-warm", "polyphonic-cold"])
@pytest.mark.parametrize("track_recall", [False, True], ids=["read-only", "tracked"])
def test_enhanced_recall_preserves_caller_transaction(
    monkeypatch, tmp_path: Path, engine: str, track_recall: bool,
):
    monkeypatch.setenv("MNEMOSYNE_ENHANCED_RECALL", "1")
    monkeypatch.setenv("MNEMOSYNE_NO_EMBEDDINGS", "1")
    monkeypatch.setenv("MNEMOSYNE_POLYPHONIC_RECALL", "1" if engine.startswith("polyphonic") else "0")
    monkeypatch.setenv("MNEMOSYNE_VOICE_TEMPORAL", "1")
    monkeypatch.setenv("MNEMOSYNE_FACT_RECALL_ENABLED", "1" if engine == "linear-facts" else "0")
    memory = BeamMemory(session_id="session-a", db_path=tmp_path / "memories.db")
    try:
        memory_id = memory.remember("Recent rehearsal schedule for the orchestra", importance=1.0)
        query = "recent orchestra rehearsal"
        memory.conn.execute("CREATE TABLE recall_transaction_fixture (value INTEGER)")
        memory.conn.commit()
        if engine != "polyphonic-cold":
            assert memory_id in {row["id"] for row in _call(memory, query, _track_recall=track_recall)}
            assert memory._query_cache.stats()["size"] == 1
        baseline = memory.conn.execute(
            "SELECT recall_count FROM working_memory WHERE id = ?", (memory_id,),
        ).fetchone()[0]
        assert baseline == (0 if engine == "polyphonic-cold" else int(track_recall))

        memory.conn.execute("BEGIN IMMEDIATE")
        memory.conn.execute("INSERT INTO recall_transaction_fixture VALUES (1)")
        results = _call(memory, query, _track_recall=track_recall)
        assert memory_id in {row["id"] for row in results}
        assert memory.conn.in_transaction
        assert memory.conn.execute(
            "SELECT recall_count FROM working_memory WHERE id = ?", (memory_id,),
        ).fetchone()[0] == baseline + int(track_recall)
        memory.conn.rollback()

        with closing(sqlite3.connect(memory.db_path)) as observer:
            assert observer.execute("SELECT value FROM recall_transaction_fixture").fetchall() == []
            assert observer.execute(
                "SELECT recall_count FROM working_memory WHERE id = ?", (memory_id,),
            ).fetchone()[0] == baseline

        if engine == "polyphonic-cold":
            assert getattr(memory, "_polyphonic_engine", None) is None
            results = _call(memory, query, _track_recall=track_recall)
            assert memory_id in {row["id"] for row in results}
            assert not memory.conn.in_transaction
            assert memory._polyphonic_engine is not None
            with closing(sqlite3.connect(memory.db_path)) as observer:
                assert observer.execute(
                    "SELECT recall_count FROM working_memory WHERE id = ?", (memory_id,),
                ).fetchone()[0] == baseline + int(track_recall)
    finally:
        if memory.conn.in_transaction:
            memory.conn.rollback()
        _close_memory(memory)


def test_unreadable_marker_bypasses_enhanced_cache_without_log_spam(
    enhanced, monkeypatch, caplog
):
    memory, calls = enhanced
    marker_reads = []
    cache_calls = []

    class CacheSpy:
        def snapshot_generation(self):
            cache_calls.append(("snapshot",))
            return (0, None)

        def get_opaque(self, key):
            cache_calls.append(("get", key))

        def put_opaque(self, key, results, *, expected_generation):
            cache_calls.append(("put", key, results, expected_generation))

        def close(self):
            pass

    memory._query_cache = CacheSpy()
    conn_type = type(memory.conn)
    real_execute = conn_type.execute

    def execute_without_user_version(conn, sql, parameters=(), *args, **kwargs):
        normalized = (
            sql.strip().rstrip(";").casefold() if isinstance(sql, str) else ""
        )
        if normalized == "pragma user_version":
            marker_reads.append(sql)
            raise RuntimeError("marker header unreadable")
        return real_execute(conn, sql, parameters, *args, **kwargs)

    monkeypatch.setattr(conn_type, "execute", execute_without_user_version)
    monkeypatch.setattr(beam_module, "_unknown_marker_warning_emitted", False)

    with caplog.at_level(logging.DEBUG, logger="mnemosyne.core.beam"):
        first = _call(memory, "unknown marker")
        second = _call(memory, "unknown marker")

    assert len(marker_reads) == 2
    assert len(calls) == 2
    assert first != second
    assert cache_calls == []
    marker_warnings = [
        record for record in caplog.records
        if record.levelno == logging.WARNING
        and "vec store format marker unreadable" in record.getMessage()
    ]
    assert len(marker_warnings) == 1
    assert not any(
        record.levelno == logging.INFO
        and "full-scan blob scoring this call" in record.getMessage()
        for record in caplog.records
    )


@pytest.mark.parametrize("previous_version", range(6, 34))
def test_cache_version_bump_invalidates_prior_candidate_and_cap_entries(
    enhanced, monkeypatch, tmp_path: Path, previous_version: int
):
    """Every prior cache generation misses under the current recall contract.

    Version 6 predates staged FTS candidate selection, version 7 predates
    vector admission/ranking, version 8 predates the cap as cache material,
    version 9 predates the polyphonic query prefix, version 10 predates
    polyphonic session scope before voice limits, and version 11 predates
    hash-independent polyphonic order. Version 12 predates veracity and
    memory_type filters before voice limits. Version 13 predates hydration of
    the first eligible tier. Version 14 predates bind-budget-independent
    linear candidate ordering. Version 15 predates the recency-decay age clamp.
    Version 16 predates strongest-path and scoped active-seed selection.
    Version 17 predates local input caps and their effective cache policy.
    Version 18 predates Cyrillic ё/е normalization.
    Version 19 predates the bounded CJK supplement.
    Version 20 predates Python 3.10 UTC-Z temporal admission.
    Version 21 predates the full polyphonic top_k, and version 22 predates
    the CJK FTS index upgrade. Version 23 predates recovery of unranked Han
    expansion hits. Version 24 predates saturation based on regular FTS
    matches. Version 25 predates supplemental episodic Kana recall.
    Version 26 predates counting only visible ranked hits toward its cap.
    Version 27 predates end-of-day inclusion in date-filtered recall.
    Version 28 predates date and source filtering of episodic fact matches.
    Version 29 predates date and source filtering of the opt-in fact merge.
    Version 30 predates filtering linear FTS candidates before the pool limit.
    Version 31 predates checking unfiltered MATCH presence when the eligible pool is empty.
    Version 32 predates the opt-in CJK bigram query-coverage floor.
    Version 33 predates veracity and memory_type filters across linear FTS, episodic facts, and opt-in fact recall.
    The ``v2:`` key prefix stays fixed for QueryCache.
    """
    memory, calls = enhanced

    with monkeypatch.context() as ctx:
        ctx.setattr(type(memory), "_ENHANCED_RECALL_CACHE_VERSION", previous_version)
        stale = _call(memory, "alpha query")
    assert len(calls) == 1
    stale_id = stale[0]["id"]

    # The current-version digest differs from every stale key: cache miss.
    fresh = _call(memory, "alpha query")
    assert len(calls) == 2  # base recall ran; the stale entry was not reused
    assert not any(r.get("id") == stale_id for r in fresh)
    assert memory._query_cache is not None
    cache_keys = [
        row[0]
        for row in memory._query_cache._conn.execute("SELECT normalized FROM query_cache")
    ]
    assert len(cache_keys) == 2
    assert all(key.startswith("v2:") for key in cache_keys)

    # The current-version entry is now cached and reused.
    again = _call(memory, "alpha query")
    assert len(calls) == 2
    assert again == fresh


@pytest.mark.parametrize("enabled", [False, True], ids=["opted-out", "opted-in"])
def test_raw_fact_fallback_invalidates_only_opted_in_legacy_cache(enhanced, monkeypatch, enabled):
    memory, calls = enhanced
    monkeypatch.setenv("MNEMOSYNE_FACT_RECALL_ENABLED", "1" if enabled else "0")
    query = "where does Bob work"

    def dump_legacy_key(payload, **options):
        # Recreate the prior Boolean with every other part of the production key fixed.
        payload["active"]["fact_recall"] = enabled
        return json.dumps(payload, **options)

    with monkeypatch.context() as legacy:
        legacy.setattr(beam_module, "json", SimpleNamespace(dumps=dump_legacy_key))
        legacy_results = _call(memory, query)

    current_results = _call(memory, query)
    if enabled:
        assert current_results != legacy_results
    else:
        assert current_results == legacy_results
    assert _call(memory, query) == current_results
    assert len(calls) == (2 if enabled else 1)


@pytest.mark.parametrize("enabled", [False, True], ids=["linear", "polyphonic"])
@pytest.mark.parametrize(
    "legacy_polyphonic_value", [True, "gated_memoria_rrf", "gated_memoria_weighted_rrf"])
def test_polyphonic_memoria_rrf_invalidates_only_polyphonic_legacy_cache(
    enhanced, monkeypatch, enabled, legacy_polyphonic_value,
):
    memory, calls = enhanced
    monkeypatch.setenv("MNEMOSYNE_POLYPHONIC_RECALL", "1" if enabled else "0")
    query = "What is the response time of Zephyr?"

    def dump_legacy_key(payload, **options):
        # Recreate the old Boolean and the markers that predate weighted
        # diversity and the duplicate refill (#1283).
        payload["active"]["polyphonic_recall"] = legacy_polyphonic_value if enabled else False
        return json.dumps(payload, **options)

    with monkeypatch.context() as legacy:
        legacy.setattr(beam_module, "json", SimpleNamespace(dumps=dump_legacy_key))
        legacy_results = _call(memory, query)

    current_results = _call(memory, query)
    if enabled:
        assert current_results != legacy_results
    else:
        assert current_results == legacy_results
    assert _call(memory, query) == current_results
    assert len(calls) == (2 if enabled else 1)


def test_successful_invalidate_clears_persisted_enhanced_recall_cache(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("MNEMOSYNE_ENHANCED_RECALL", "1")
    monkeypatch.setenv("MNEMOSYNE_NO_EMBEDDINGS", "1")
    monkeypatch.setattr(
        beam_module, "resolve_beam_runtime", lambda: SimpleNamespace(cross_session=False, polyphonic_recall=False)
    )
    db_path = tmp_path / "memories.db"
    memory = None
    fresh = None
    try:
        memory = BeamMemory(session_id="session-a", db_path=db_path)
        memory_id = memory.remember(
            "issue 550 persistent cache invalidation sentinel",
            source="test",
            importance=1.0,
        )
        warm = _call(memory, "issue 550 persistent cache invalidation sentinel", top_k=3)
        assert memory_id in {result["id"] for result in warm}
        assert _call(memory, "issue 550 persistent cache invalidation sentinel", top_k=3) == warm
        assert memory._query_cache is not None

        cache_version = memory._query_cache.stats()["version"]
        assert memory.invalidate("missing-memory") is False
        assert memory._query_cache.stats()["version"] == cache_version

        assert memory.invalidate(memory_id) is True
        assert memory._query_cache.stats()["version"] == cache_version + 1
        current = _call(memory, "issue 550 persistent cache invalidation sentinel", top_k=3)
        assert memory_id not in {result["id"] for result in current}

        fresh = BeamMemory(session_id="session-a", db_path=db_path)
        reloaded = _call(fresh, "issue 550 persistent cache invalidation sentinel", top_k=3)
        assert memory_id not in {result["id"] for result in reloaded}
    finally:
        try:
            _close_memory(fresh)
        finally:
            _close_memory(memory)


def test_successful_forget_working_clears_persisted_enhanced_recall_cache(
    monkeypatch, tmp_path: Path
):
    monkeypatch.setenv("MNEMOSYNE_ENHANCED_RECALL", "1")
    monkeypatch.setenv("MNEMOSYNE_NO_EMBEDDINGS", "1")
    monkeypatch.setattr(
        beam_module, "resolve_beam_runtime", lambda: SimpleNamespace(cross_session=False, polyphonic_recall=False)
    )
    db_path = tmp_path / "memories.db"
    memory = forgetter = fresh = None
    try:
        memory = BeamMemory(session_id="session-a", db_path=db_path)
        memory_id = memory.remember("issue 553 forget cache sentinel", source="test")
        warm = _call(memory, "issue 553 forget cache sentinel", top_k=3)
        assert memory_id in {result["id"] for result in warm}
        assert memory._query_cache is not None
        warm_cache_stats = memory._query_cache.stats()
        assert _call(memory, "issue 553 forget cache sentinel", top_k=3) == warm
        assert memory._query_cache.stats()["hits"] == warm_cache_stats["hits"] + 1
        cache_version = memory._query_cache.stats()["version"]

        assert memory.forget_working("missing-memory") is False
        assert memory._query_cache.stats()["version"] == cache_version

        local_id = memory.remember("issue 553 local-cache forget sentinel", source="test")
        local_warm = _call(memory, "issue 553 local-cache forget sentinel", top_k=3)
        assert local_id in {result["id"] for result in local_warm}
        local_version = memory._query_cache.stats()["version"]
        assert memory.forget_working(local_id) is True
        assert memory._query_cache.stats()["version"] == local_version + 1
        assert local_id not in {
            result["id"]
            for result in _call(memory, "issue 553 local-cache forget sentinel", top_k=3)
        }

        forgetter = BeamMemory(session_id="session-a", db_path=db_path)
        assert not hasattr(forgetter, "_query_cache")
        assert forgetter.forget_working(memory_id) is True

        fresh = BeamMemory(session_id="session-a", db_path=db_path)
        assert memory_id not in {
            result["id"] for result in _call(fresh, "issue 553 forget cache sentinel", top_k=3)
        }
    finally:
        try:
            _close_memory(fresh)
        finally:
            try:
                _close_memory(forgetter)
            finally:
                _close_memory(memory)


def test_failed_cross_session_forget_keeps_cache_and_memory(
    monkeypatch, tmp_path: Path
):
    monkeypatch.setenv("MNEMOSYNE_ENHANCED_RECALL", "1")
    monkeypatch.setenv("MNEMOSYNE_NO_EMBEDDINGS", "1")
    monkeypatch.setattr(
        beam_module, "resolve_beam_runtime", lambda: SimpleNamespace(cross_session=False, polyphonic_recall=False)
    )
    owner = other = None
    try:
        db_path = tmp_path / "memories.db"
        owner = BeamMemory(session_id="session-a", db_path=db_path)
        memory_id = owner.remember("issue 553 private forget sentinel", source="test")
        assert memory_id in {
            row["id"] for row in _call(owner, "issue 553 private forget sentinel", top_k=3)
        }

        other = BeamMemory(session_id="session-b", db_path=db_path)
        other_warm = _call(other, "issue 553 private forget sentinel", top_k=3)
        assert memory_id not in {result["id"] for result in other_warm}
        assert other._query_cache is not None
        cache_version = other._query_cache.stats()["version"]
        assert other.forget_working(memory_id) is False
        assert other._query_cache.stats()["version"] == cache_version
        assert memory_id not in {
            result["id"]
            for result in _call(other, "issue 553 private forget sentinel", top_k=3)
        }
        assert owner.get(memory_id) is not None
        assert memory_id in {
            row["id"] for row in _call(owner, "issue 553 private forget sentinel", top_k=3)
        }
    finally:
        _close_memory(other)
        _close_memory(owner)


def test_invalidate_without_local_query_cache_clears_persisted_enhanced_recall_cache(
    monkeypatch, tmp_path: Path
):
    monkeypatch.setenv("MNEMOSYNE_ENHANCED_RECALL", "1")
    monkeypatch.setenv("MNEMOSYNE_NO_EMBEDDINGS", "1")
    monkeypatch.setattr(
        beam_module, "resolve_beam_runtime", lambda: SimpleNamespace(cross_session=False, polyphonic_recall=False)
    )
    db_path = tmp_path / "memories.db"
    source = None
    invalidator = None
    fresh = None
    try:
        source = BeamMemory(session_id="session-a", db_path=db_path)
        memory_id = source.remember(
            "issue 554 cross-instance persistent cache invalidation sentinel",
            source="test",
            importance=1.0,
        )
        warm = _call(source, "issue 554 cross-instance persistent cache invalidation sentinel", top_k=3)
        assert memory_id in {result["id"] for result in warm}
        assert source._query_cache is not None

        cache_db = db_path.parent / "query_cache.db"
        assert cache_db.is_file()
        invalidator = BeamMemory(session_id="session-a", db_path=db_path)
        assert not hasattr(invalidator, "_query_cache")
        assert invalidator.invalidate(memory_id) is True

        fresh = BeamMemory(session_id="session-a", db_path=db_path)
        reloaded = _call(fresh, "issue 554 cross-instance persistent cache invalidation sentinel", top_k=3)
        assert memory_id not in {result["id"] for result in reloaded}
    finally:
        try:
            _close_memory(fresh)
        finally:
            try:
                _close_memory(invalidator)
            finally:
                _close_memory(source)


def test_remember_without_local_query_cache_clears_persisted_enhanced_recall_cache(
    monkeypatch, tmp_path: Path
):
    """A fresh writer must evict A's persisted result before fresh C recalls."""
    monkeypatch.setenv("MNEMOSYNE_ENHANCED_RECALL", "1")
    monkeypatch.setenv("MNEMOSYNE_NO_EMBEDDINGS", "1")
    monkeypatch.setattr(
        beam_module, "resolve_beam_runtime", lambda: SimpleNamespace(cross_session=False, polyphonic_recall=False)
    )
    db_path = tmp_path / "memories.db"
    source = None
    writer = None
    fresh = None
    try:
        source = BeamMemory(session_id="session-a", db_path=db_path)
        source_id = source.remember(
            "issue 556 persisted remember cache sentinel baseline",
            source="test",
            importance=1.0,
        )
        warm = _call(source, "issue 556 persisted remember cache sentinel", top_k=3)
        assert source_id in {result["id"] for result in warm}
        assert source._query_cache is not None
        assert (db_path.parent / "query_cache.db").is_file()

        writer = BeamMemory(session_id="session-a", db_path=db_path)
        assert not hasattr(writer, "_query_cache")
        inserted_id = writer.remember(
            "issue 556 persisted remember cache sentinel inserted",
            source="test",
            importance=1.0,
        )

        fresh = BeamMemory(session_id="session-a", db_path=db_path)
        reloaded = _call(fresh, "issue 556 persisted remember cache sentinel", top_k=3)
        assert inserted_id in {result["id"] for result in reloaded}
    finally:
        try:
            _close_memory(fresh)
        finally:
            try:
                _close_memory(writer)
            finally:
                _close_memory(source)


def test_dedup_remember_without_local_query_cache_evicts_persisted_result(
    monkeypatch, tmp_path: Path
):
    """A fresh dedup writer must refresh the persisted result that exposes its update."""
    monkeypatch.setenv("MNEMOSYNE_ENHANCED_RECALL", "1")
    monkeypatch.setenv("MNEMOSYNE_NO_EMBEDDINGS", "1")
    monkeypatch.setattr(
        beam_module, "resolve_beam_runtime", lambda: SimpleNamespace(cross_session=False, polyphonic_recall=False)
    )
    db_path = tmp_path / "memories.db"
    source = None
    writer = None
    fresh = None
    try:
        source = BeamMemory(session_id="session-a", db_path=db_path)
        memory_id = source.remember(
            "issue 556 dedup persisted cache sentinel",
            source="initial",
            importance=0.1,
        )
        warm = _call(source, "issue 556 dedup persisted cache sentinel", top_k=3)
        assert next(result for result in warm if result["id"] == memory_id)["source"] == "initial"
        assert source._query_cache is not None
        assert (db_path.parent / "query_cache.db").is_file()

        writer = BeamMemory(session_id="session-a", db_path=db_path)
        assert not hasattr(writer, "_query_cache")
        assert writer.remember(
            "issue 556 dedup persisted cache sentinel",
            source="updated",
            importance=1.0,
        ) == memory_id

        fresh = BeamMemory(session_id="session-a", db_path=db_path)
        reloaded = _call(fresh, "issue 556 dedup persisted cache sentinel", top_k=3)
        updated = next(result for result in reloaded if result["id"] == memory_id)
        assert updated["source"] == "updated"
        assert updated["importance"] == 1.0
    finally:
        try:
            _close_memory(fresh)
        finally:
            try:
                _close_memory(writer)
            finally:
                _close_memory(source)


def test_remember_invalidates_persisted_cache_when_post_commit_trim_raises(
    monkeypatch, tmp_path: Path
):
    """A trim failure must propagate only after the committed write evicts cache."""
    monkeypatch.setenv("MNEMOSYNE_ENHANCED_RECALL", "1")
    monkeypatch.setenv("MNEMOSYNE_NO_EMBEDDINGS", "1")
    monkeypatch.setattr(
        beam_module, "resolve_beam_runtime", lambda: SimpleNamespace(cross_session=False, polyphonic_recall=False)
    )
    db_path = tmp_path / "memories.db"
    source = None
    writer = None
    fresh = None
    query = "issue 556 trim failure persisted cache sentinel"
    try:
        source = BeamMemory(session_id="session-a", db_path=db_path)
        source_id = source.remember(f"{query} baseline", source="test", importance=1.0)
        warm = _call(source, query, top_k=3)
        assert source_id in {result["id"] for result in warm}
        assert source._query_cache is not None
        assert (db_path.parent / "query_cache.db").is_file()

        writer = BeamMemory(session_id="session-a", db_path=db_path)
        assert not hasattr(writer, "_query_cache")

        def fail_trim():
            raise RuntimeError("trim failed after insert commit")

        monkeypatch.setattr(writer, "_trim_working_memory", fail_trim)
        with pytest.raises(RuntimeError, match="trim failed after insert commit"):
            writer.remember(f"{query} inserted", source="test", importance=1.0)

        fresh = BeamMemory(session_id="session-a", db_path=db_path)
        reloaded = _call(fresh, query, top_k=3)
        assert {result["content"] for result in reloaded} != {
            result["content"] for result in warm
        }
        assert f"{query} inserted" in {result["content"] for result in reloaded}
    finally:
        try:
            _close_memory(fresh)
        finally:
            try:
                _close_memory(writer)
            finally:
                _close_memory(source)


def test_dedup_invalidates_before_enrichment(monkeypatch, tmp_path: Path):
    """Dedup writes evict cache before their post-commit enrichment begins."""
    memory = BeamMemory(session_id="session-a", db_path=tmp_path / "memories.db")
    calls = []
    try:
        monkeypatch.setattr(
            memory,
            "_invalidate_query_cache_after_remember_commit",
            lambda: calls.append("invalidate"),
        )
        monkeypatch.setattr(
            memory,
            "_ingest_graph_and_veracity",
            lambda *args: calls.append("enrich"),
        )
        memory.remember("issue 556 dedup invalidation timing", source="test")
        calls.clear()

        memory.remember("issue 556 dedup invalidation timing", source="updated")

        assert calls.index("invalidate") < calls.index("enrich")
    finally:
        _close_memory(memory)


def _publish_peer_cache_entry(cache_path: Path) -> int:
    # Simulate another client publishing an unrelated result from its own
    # snapshot. Recalls on the enrichment connection bypass the shared cache.
    peer = QueryCache(db_path=cache_path)
    try:
        key = "v2:" + hashlib.sha256(b"peer weather forecast").hexdigest()
        peer.put_opaque(key, [{"id": "forecast"}])
        return peer._conn.execute("SELECT COUNT(*) FROM query_cache").fetchone()[0]
    finally:
        peer.close()


def test_remember_finally_invalidates_cache_refilled_during_enrichment(monkeypatch, tmp_path: Path):
    """Post-commit enrichment cannot leave a newly warmed result behind."""
    monkeypatch.setenv("MNEMOSYNE_ENHANCED_RECALL", "1")
    monkeypatch.setenv("MNEMOSYNE_NO_EMBEDDINGS", "1")
    monkeypatch.setattr(
        beam_module, "resolve_beam_runtime", lambda: SimpleNamespace(cross_session=False, polyphonic_recall=False)
    )
    db_path = tmp_path / "memories.db"
    memory = None
    try:
        memory = BeamMemory(session_id="session-a", db_path=db_path)
        query = "issue 566 post commit enrichment cache refill"
        baseline = f"{query} baseline"
        memory.remember(baseline, source="initial", importance=0.1)
        _call(memory, query, top_k=3)
        assert memory._query_cache._conn.execute("SELECT COUNT(*) FROM query_cache").fetchone()[0] == 1

        refilled_rows = []

        def refill_during_enrichment(*args):
            _call(memory, query, top_k=3)
            refilled_rows.append(_publish_peer_cache_entry(tmp_path / "query_cache.db"))

        monkeypatch.setattr(memory, "_ingest_graph_and_veracity", refill_during_enrichment)

        assert memory.remember(baseline, source="updated", importance=1.0)
        assert refilled_rows == [1]
        assert memory._query_cache._conn.execute("SELECT COUNT(*) FROM query_cache").fetchone()[0] == 0
    finally:
        _close_memory(memory)


def test_new_remember_finally_invalidates_cache_refilled_during_enrichment(monkeypatch, tmp_path: Path):
    """New inserts receive the same final eviction after enrichment refills cache."""
    monkeypatch.setenv("MNEMOSYNE_ENHANCED_RECALL", "1")
    monkeypatch.setenv("MNEMOSYNE_NO_EMBEDDINGS", "1")
    monkeypatch.setattr(
        beam_module, "resolve_beam_runtime", lambda: SimpleNamespace(cross_session=False, polyphonic_recall=False)
    )
    db_path = tmp_path / "memories.db"
    memory = None
    try:
        memory = BeamMemory(session_id="session-a", db_path=db_path)
        query = "issue 566 new insert enrichment cache refill"
        memory.remember(f"{query} baseline", source="initial", importance=0.1)
        _call(memory, query, top_k=3)
        assert memory._query_cache._conn.execute("SELECT COUNT(*) FROM query_cache").fetchone()[0] == 1

        refilled_rows = []

        def refill_during_enrichment(*args):
            _call(memory, query, top_k=3)
            refilled_rows.append(_publish_peer_cache_entry(tmp_path / "query_cache.db"))

        monkeypatch.setattr(memory, "_ingest_graph_and_veracity", refill_during_enrichment)

        memory.remember(f"{query} inserted", source="new", importance=1.0)
        assert refilled_rows == [1]
        assert memory._query_cache._conn.execute("SELECT COUNT(*) FROM query_cache").fetchone()[0] == 0
    finally:
        _close_memory(memory)


def test_new_remember_finally_invalidates_cache_refilled_during_enrichment_exception(
    monkeypatch, tmp_path: Path
):
    """A post-commit enrichment error must evict its real cache refill for fresh C."""
    monkeypatch.setenv("MNEMOSYNE_ENHANCED_RECALL", "1")
    monkeypatch.setenv("MNEMOSYNE_NO_EMBEDDINGS", "1")
    monkeypatch.setattr(
        beam_module, "resolve_beam_runtime", lambda: SimpleNamespace(cross_session=False, polyphonic_recall=False)
    )
    db_path = tmp_path / "memories.db"
    writer = None
    fresh = None
    try:
        writer = BeamMemory(session_id="session-a", db_path=db_path)
        query = "issue 566 new insert enrichment exception cache refill"
        inserted_id = "issue-566-new-enrichment-exception"
        writer.remember(f"{query} baseline", source="initial", importance=0.1)
        _call(writer, query, top_k=3)
        assert writer._query_cache._conn.execute(
            "SELECT COUNT(*) FROM query_cache"
        ).fetchone()[0] == 1

        refilled_rows = []

        def refill_then_raise(memory_id, *args):
            refilled = _call(writer, query, top_k=3)
            assert memory_id in {result["id"] for result in refilled}
            refilled_rows.append(_publish_peer_cache_entry(tmp_path / "query_cache.db"))
            raise RuntimeError("new enrichment failed after cache refill")

        monkeypatch.setattr(writer, "_ingest_graph_and_veracity", refill_then_raise)
        with pytest.raises(RuntimeError, match="new enrichment failed after cache refill"):
            writer.remember(
                f"{query} inserted",
                source="new",
                importance=1.0,
                memory_id=inserted_id,
            )

        assert refilled_rows == [1]
        assert writer.conn.execute(
            "SELECT content FROM working_memory WHERE id = ?", (inserted_id,)
        ).fetchone()["content"] == f"{query} inserted"

        fresh = BeamMemory(session_id="session-a", db_path=db_path)
        assert not hasattr(fresh, "_query_cache")
        fresh._query_cache = QueryCache(db_path=db_path.parent / "query_cache.db")
        assert fresh._query_cache._conn.execute(
            "SELECT COUNT(*) FROM query_cache"
        ).fetchone()[0] == 0
        reloaded = _call(fresh, query, top_k=3)
        assert inserted_id in {result["id"] for result in reloaded}
    finally:
        try:
            _close_memory(fresh)
        finally:
            _close_memory(writer)


def test_dedup_remember_finally_invalidates_cache_refilled_during_enrichment_exception(
    monkeypatch, tmp_path: Path
):
    """A dedup enrichment error must evict its real cache refill for fresh C."""
    monkeypatch.setenv("MNEMOSYNE_ENHANCED_RECALL", "1")
    monkeypatch.setenv("MNEMOSYNE_NO_EMBEDDINGS", "1")
    monkeypatch.setattr(
        beam_module, "resolve_beam_runtime", lambda: SimpleNamespace(cross_session=False, polyphonic_recall=False)
    )
    db_path = tmp_path / "memories.db"
    writer = None
    fresh = None
    try:
        writer = BeamMemory(session_id="session-a", db_path=db_path)
        query = "issue 566 dedup enrichment exception cache refill"
        memory_id = writer.remember(query, source="initial", importance=0.1)
        _call(writer, query, top_k=3)
        assert writer._query_cache._conn.execute(
            "SELECT COUNT(*) FROM query_cache"
        ).fetchone()[0] == 1

        refilled_rows = []

        def refill_then_raise(enriched_id, *args):
            refilled = _call(writer, query, top_k=3)
            assert enriched_id in {result["id"] for result in refilled}
            refilled_rows.append(_publish_peer_cache_entry(tmp_path / "query_cache.db"))
            raise RuntimeError("dedup enrichment failed after cache refill")

        monkeypatch.setattr(writer, "_ingest_graph_and_veracity", refill_then_raise)
        with pytest.raises(RuntimeError, match="dedup enrichment failed after cache refill"):
            writer.remember(query, source="updated", importance=1.0)

        assert refilled_rows == [1]
        assert dict(
            writer.conn.execute(
                "SELECT source, importance FROM working_memory WHERE id = ?", (memory_id,)
            ).fetchone()
        ) == {"source": "updated", "importance": 1.0}

        fresh = BeamMemory(session_id="session-a", db_path=db_path)
        assert not hasattr(fresh, "_query_cache")
        fresh._query_cache = QueryCache(db_path=db_path.parent / "query_cache.db")
        assert fresh._query_cache._conn.execute(
            "SELECT COUNT(*) FROM query_cache"
        ).fetchone()[0] == 0
        reloaded = _call(fresh, query, top_k=3)
        updated = next(result for result in reloaded if result["id"] == memory_id)
        assert updated["source"] == "updated"
        assert updated["importance"] == 1.0
    finally:
        try:
            _close_memory(fresh)
        finally:
            _close_memory(writer)


def test_new_remember_write_survives_post_commit_cache_invalidation_failure(
    monkeypatch, tmp_path: Path, caplog
):
    memory = BeamMemory(session_id="session-a", db_path=tmp_path / "memories.db")

    def fail_invalidation():
        raise RuntimeError("cache unavailable")

    try:
        monkeypatch.setattr(memory, "_invalidate_query_cache", fail_invalidation)
        with caplog.at_level(logging.WARNING, logger=beam_module.__name__):
            memory_id = memory.remember(
                "issue 556 new write survives cache invalidation failure",
                source="test",
                importance=1.0,
            )

        row = memory.conn.execute(
            "SELECT content, source, importance FROM working_memory WHERE id = ?", (memory_id,)
        ).fetchone()
        assert row is not None
        assert dict(row) == {
            "content": "issue 556 new write survives cache invalidation failure",
            "source": "test",
            "importance": 1.0,
        }
        assert "query-cache invalidation failed after commit" in caplog.text
    finally:
        _close_memory(memory)


def test_dedup_remember_write_survives_post_commit_cache_invalidation_failure(
    monkeypatch, tmp_path: Path, caplog
):
    memory = BeamMemory(session_id="session-a", db_path=tmp_path / "memories.db")

    def fail_invalidation():
        raise RuntimeError("cache unavailable")

    try:
        memory_id = memory.remember(
            "issue 556 dedup write survives cache invalidation failure",
            source="initial",
            importance=0.1,
        )
        monkeypatch.setattr(memory, "_invalidate_query_cache", fail_invalidation)
        with caplog.at_level(logging.WARNING, logger=beam_module.__name__):
            assert memory.remember(
                "issue 556 dedup write survives cache invalidation failure",
                source="updated",
                importance=1.0,
            ) == memory_id

        row = memory.conn.execute(
            "SELECT source, importance FROM working_memory WHERE id = ?", (memory_id,)
        ).fetchone()
        assert row is not None
        assert dict(row) == {"source": "updated", "importance": 1.0}
        assert "query-cache invalidation failed after commit" in caplog.text
    finally:
        _close_memory(memory)


@pytest.mark.parametrize("operation", ["invalidate", "forget_working"])
def test_post_commit_mutations_survive_query_cache_invalidation_failure(
    monkeypatch, tmp_path: Path, caplog, operation: str
):
    """#594: a committed public mutation is never reported as a cache failure."""
    memory = BeamMemory(session_id="session-a", db_path=tmp_path / "memories.db")

    def fail_invalidation(cache):
        raise RuntimeError("cache unavailable")

    try:
        memory_id = memory.remember(
            f"issue 594 {operation} cache invalidation failure sentinel", source="test"
        )
        cache = QueryCache(db_path=tmp_path / "query_cache.db")
        if operation == "forget_working":
            cache.close()  # Finalization must report errors from the sibling cache path.
        else:
            memory._query_cache = cache
        monkeypatch.setattr(QueryCache, "invalidate", fail_invalidation)

        with caplog.at_level(logging.WARNING, logger=beam_module.__name__):
            if operation == "invalidate":
                assert memory.invalidate(memory_id) is True
                row = memory.conn.execute(
                    "SELECT valid_until FROM working_memory WHERE id = ?", (memory_id,)
                ).fetchone()
                assert row is not None
                assert row["valid_until"] is not None
            else:
                assert memory.forget_working(memory_id) is True
                row = memory.conn.execute(
                    "SELECT 1 FROM working_memory WHERE id = ?", (memory_id,)
                ).fetchone()
                assert row is None

        if operation == "forget_working":
            assert "memory deletion committed but query-cache erasure failed (RuntimeError)" in caplog.text
            assert "query-cache recovery procedure in the security guide" in caplog.text
        else:
            assert (
                f"{operation}: query-cache invalidation failed after commit "
                "(RuntimeError): cache unavailable"
            ) in caplog.text
    finally:
        _close_memory(memory)


@pytest.mark.parametrize("operation", ["invalidate", "forget_working"])
def test_mutations_keep_cache_invalidation_errors_before_caller_commit(
    monkeypatch, tmp_path: Path, operation: str
):
    """#594's warning-only contract starts only after this instance commits."""
    memory = BeamMemory(session_id="session-a", db_path=tmp_path / "memories.db")

    def fail_invalidation():
        raise RuntimeError("cache unavailable")

    try:
        memory_id = memory.remember(
            f"issue 594 {operation} caller transaction sentinel", source="test"
        )
        replacement_id = memory.remember(
            "issue 594 caller transaction replacement sentinel", source="test"
        )
        monkeypatch.setattr(memory, "_invalidate_query_cache", fail_invalidation)
        memory.conn.execute("BEGIN")

        with pytest.raises(RuntimeError, match="cache unavailable"):
            if operation == "invalidate":
                memory.invalidate(memory_id, replacement_id=replacement_id)
            else:
                memory.forget_working(memory_id)

        assert memory.conn.in_transaction
        memory.conn.rollback()
        if operation == "invalidate":
            row = memory.conn.execute(
                "SELECT valid_until FROM working_memory WHERE id = ?", (memory_id,)
            ).fetchone()
            assert row is not None
            assert row["valid_until"] is None
        else:
            assert memory.get(memory_id) is not None
    finally:
        if memory.conn.in_transaction:
            memory.conn.rollback()
        _close_memory(memory)


@pytest.mark.parametrize("outcome", ["commit", "rollback"])
@pytest.mark.parametrize("exit_style", ["explicit", "context"])
def test_forget_cleanup_follows_outer_transaction_after_cache_error(
    monkeypatch, tmp_path: Path, outcome: str, exit_style: str,
):
    monkeypatch.setenv("MNEMOSYNE_JOURNAL_MODE", "wal")
    memory = BeamMemory(session_id="session-a", db_path=tmp_path / "memories.db")
    try:
        memory_id = memory.remember("A fixture for the cleanup lifecycle")
        cache = memory._query_cache = QueryCache(db_path=tmp_path / "query_cache.db")
        cache.put("weather forecast", [{"id": "forecast"}])
        cache_wal = tmp_path / "query_cache.db-wal"
        assert cache_wal.stat().st_size > 0
        invalidation_attempts = []
        real_invalidation = cache.invalidate

        def invalidate_once_unavailable():
            invalidation_attempts.append(memory.conn.in_transaction)
            if len(invalidation_attempts) == 1:
                raise RuntimeError("temporary cache failure")
            real_invalidation()

        monkeypatch.setattr(cache, "invalidate", invalidate_once_unavailable)
        connection_context = memory.conn if exit_style == "context" else nullcontext()
        expected_exit = (
            pytest.raises(ValueError, match="rollback fixture")
            if exit_style == "context" and outcome == "rollback" else nullcontext()
        )
        with expected_exit, connection_context:
            memory.conn.execute("BEGIN IMMEDIATE")
            with pytest.raises(RuntimeError, match="temporary cache failure"):
                memory.forget_working(memory_id)
            assert invalidation_attempts == [True]
            assert cache._conn.execute("SELECT COUNT(*) FROM query_cache").fetchone()[0] == 1
            if exit_style == "explicit":
                (memory.conn.commit if outcome == "commit" else memory.conn.rollback)()
            elif outcome == "rollback":
                raise ValueError("rollback fixture")

        cached_rows = cache._conn.execute("SELECT COUNT(*) FROM query_cache").fetchone()[0]
        if outcome == "commit":
            assert invalidation_attempts == [True, False]
            assert cached_rows == 0
            assert cache_wal.stat().st_size == 0
            assert memory.get(memory_id) is None
        else:
            assert memory.get(memory_id) is not None
            assert cached_rows == 1
            memory.conn.execute("BEGIN")
            memory.conn.commit()
            assert invalidation_attempts == [True]
    finally:
        if memory.conn.in_transaction:
            memory.conn.rollback()
        _close_memory(memory)


@pytest.mark.parametrize("memory_store", ["working", "episodic"])
def test_invalidate_without_replacement_keeps_cache_failure_in_caller_transaction(
    monkeypatch, tmp_path: Path, memory_store: str
):
    """#594: caller-owned invalidations must remain rollbackable on cache failure."""
    memory = BeamMemory(session_id="session-a", db_path=tmp_path / "memories.db")

    def fail_invalidation():
        raise RuntimeError("cache unavailable")

    try:
        if memory_store == "working":
            memory_id = memory.remember(
                "issue 594 caller transaction working invalidation sentinel", source="test"
            )
            table = "working_memory"
        else:
            memory_id = memory.consolidate_to_episodic(
                "issue 594 caller transaction episodic invalidation sentinel",
                source_wm_ids=[],
                source="test",
            )
            table = "episodic_memory"

        monkeypatch.setattr(memory, "_invalidate_query_cache", fail_invalidation)
        memory.conn.execute("BEGIN")

        with pytest.raises(RuntimeError, match="cache unavailable"):
            memory.invalidate(memory_id)

        assert memory.conn.in_transaction
        memory.conn.rollback()
        row = memory.conn.execute(
            f"SELECT valid_until FROM {table} WHERE id = ?", (memory_id,)
        ).fetchone()
        assert row is not None
        assert row["valid_until"] is None
    finally:
        if memory.conn.in_transaction:
            memory.conn.rollback()
        _close_memory(memory)


def test_invalidate_keeps_cache_invalidation_error_during_deferred_commit(
    monkeypatch, tmp_path: Path
):
    """A deferred batch has not committed when invalidate() returns."""
    memory = BeamMemory(session_id="session-a", db_path=tmp_path / "memories.db")

    def fail_invalidation():
        raise RuntimeError("cache unavailable")

    try:
        memory_id = memory.remember("issue 594 deferred invalidate sentinel", source="test")
        monkeypatch.setattr(memory, "_invalidate_query_cache", fail_invalidation)

        with pytest.raises(RuntimeError, match="cache unavailable"):
            with beam_module._deferred_commits(memory.conn):
                assert memory.invalidate(memory_id) is True

        row = memory.conn.execute(
            "SELECT valid_until FROM working_memory WHERE id = ?", (memory_id,)
        ).fetchone()
        assert row is not None
        assert row["valid_until"] is None
    finally:
        if memory.conn.in_transaction:
            memory.conn.rollback()
        _close_memory(memory)


def test_successful_invalidate_episodic_memory_invalidates_enhanced_recall_cache(
    monkeypatch, tmp_path: Path
):
    monkeypatch.setenv("MNEMOSYNE_ENHANCED_RECALL", "1")
    monkeypatch.setenv("MNEMOSYNE_NO_EMBEDDINGS", "1")
    monkeypatch.setattr(
        beam_module, "resolve_beam_runtime", lambda: SimpleNamespace(cross_session=False, polyphonic_recall=False)
    )
    memory = None
    fresh = None
    try:
        memory = BeamMemory(session_id="session-a", db_path=tmp_path / "memories.db")
        episodic_id = memory.consolidate_to_episodic(
            "issue 550 episodic cache invalidation sentinel",
            source_wm_ids=[],
            source="test",
            importance=1.0,
        )

        warm = _call(memory, "issue 550 episodic cache invalidation sentinel", top_k=3)
        episodic_result = next(result for result in warm if result["id"] == episodic_id)
        assert episodic_result["tier"] == "episodic"
        assert memory._query_cache is not None

        cache_version = memory._query_cache.stats()["version"]
        assert memory.invalidate(episodic_id) is True
        assert memory._query_cache.stats()["version"] == cache_version + 1
        fresh = BeamMemory(session_id="session-a", db_path=memory.db_path)
        current = _call(fresh, "issue 550 episodic cache invalidation sentinel", top_k=3)
        assert fresh._query_cache is not None
        assert episodic_id not in {result["id"] for result in current}
    finally:
        try:
            _close_memory(fresh)
        finally:
            _close_memory(memory)


def test_v2_request_digest_is_opaque_persisted_and_exact_hits_once(enhanced):
    memory, calls = enhanced

    first = _call(memory, "private query", top_k=3)
    second = _call(memory, "private query", top_k=3)

    assert first == second
    assert len(calls) == 1
    assert memory._query_cache is not None
    rows = memory._query_cache._conn.execute("SELECT normalized FROM query_cache").fetchall()
    assert len(rows) == 1
    key = rows[0][0]
    assert key.startswith("v2:")
    assert len(key) == len("v2:") + 64
    assert all(character in "0123456789abcdef" for character in key[3:])
    assert "private query" not in key
    assert "session-a" not in key
    assert str(memory.db_path) not in key


def test_v2_prefixed_natural_language_uses_normalization_after_reload(tmp_path: Path):
    db_path = tmp_path / "query-cache.db"
    cache = QueryCache(db_path=db_path)
    natural_query = "v2: hello world"
    equivalent_query = "WORLD v2: HELLO"
    legacy_query = "v2: zebra"
    legacy_equivalent = "zebra v2:"
    natural_results = [{"id": "natural", "content": natural_query, "score": 1.0}]
    legacy_results = [{"id": "legacy", "content": legacy_query, "score": 1.0}]

    cache.put(natural_query, natural_results, embedding=[1.0])
    cache.put(legacy_query, legacy_results, embedding=[1.0])

    assert cache.get(equivalent_query, embedding=[1.0]) == natural_results
    assert cache.get(legacy_equivalent, embedding=[1.0]) == legacy_results
    assert cache._opaque == {}
    assert cache._normalize(natural_query) in cache._tier1
    assert cache._normalize(legacy_query) in cache._tier1
    cache.close()

    reloaded = QueryCache(db_path=db_path)
    try:
        assert reloaded.get(equivalent_query, embedding=[1.0]) == natural_results
        assert reloaded.get(legacy_equivalent, embedding=[1.0]) == legacy_results
        assert reloaded._opaque == {}
        assert reloaded._normalize(natural_query) in reloaded._tier1
        assert reloaded._normalize(legacy_query) in reloaded._tier1
    finally:
        reloaded.close()


def test_effective_request_variants_do_not_cross_hit(enhanced):
    memory, calls = enhanced
    base = {
        "top_k": 3,
        "source": "email",
        "channel_id": "channel-a",
        "author_id": "author-a",
        "author_type": "agent",
        "veracity": "stated",
        "memory_type": "fact",
        "topic": "security",
        "from_date": "2026-01-01",
        "to_date": "2026-01-31",
        "temporal_weight": 0.3,
        "query_time": datetime(2026, 1, 15, tzinfo=timezone.utc),
        "temporal_halflife": 12.0,
        "vec_weight": 0.2,
        "fts_weight": 0.7,
        "importance_weight": 0.1,
        "use_associative": True,
        "associative_depth": 2,
        "mmr_lambda": 0.4,
    }
    _call(memory, **base)
    assert len(calls) == 1

    variants = [
        {"top_k": 4},
        {"source": "slack"},
        {"channel_id": "channel-b"},
        {"author_id": "author-b"},
        {"author_type": "human"},
        {"veracity": "inferred"},
        {"memory_type": "preference"},
        {"topic": "operations"},
        {"from_date": "2026-01-02"},
        {"to_date": "2026-02-01"},
        {"temporal_weight": 0.4},
        {"query_time": datetime(2026, 1, 16, tzinfo=timezone.utc)},
        {"temporal_halflife": 24.0},
        {"vec_weight": 0.3},
        {"use_associative": False},
        {"associative_depth": 3},
        {"mmr_lambda": 0.8},
    ]
    for change in variants:
        _call(memory, **(base | change))

    assert len(calls) == 1 + len(variants)


def test_pipeline_flags_and_process_ranking_configuration_change_digest(enhanced, monkeypatch):
    memory, _ = enhanced
    runtime = SimpleNamespace(cross_session=False, polyphonic_recall=False)
    common = dict(
        original_query="private query",
        expanded_query="private query",
        top_k=3,
        runtime=runtime,
        use_weibull=False,
        use_mmr=False,
        use_intent=False,
        use_synonyms=False,
        use_associative=False,
        associative_depth=1,
        mmr_lambda=0.7,
        recall_kwargs={},
    )
    monkeypatch.delenv("MNEMOSYNE_CROSS_TIER_DEDUP", raising=False)
    monkeypatch.setattr(beam_module, "weibull_boost", object())
    baseline = memory._enhanced_recall_cache_key(**common)

    assert memory._enhanced_recall_cache_key(**(common | {"use_mmr": True})) != baseline
    assert memory._enhanced_recall_cache_key(**(common | {"use_weibull": True})) != baseline
    assert memory._enhanced_recall_cache_key(**(common | {"use_intent": True})) != baseline
    assert memory._enhanced_recall_cache_key(**(common | {"use_synonyms": True})) != baseline
    assert memory._enhanced_recall_cache_key(**(common | {"use_associative": True})) != baseline

    with monkeypatch.context() as context:
        context.setattr(beam_module, "TIER2_DAYS", beam_module.TIER2_DAYS + 1)
        assert memory._enhanced_recall_cache_key(**common) != baseline
    assert memory._enhanced_recall_cache_key(**common) == baseline

    with monkeypatch.context() as context:
        context.setenv("MNEMOSYNE_CROSS_TIER_DEDUP", "0")
        assert memory._enhanced_recall_cache_key(**common) != baseline
    assert memory._enhanced_recall_cache_key(**common) == baseline

    with monkeypatch.context() as context:
        context.setattr(beam_module, "weibull_boost", None)
        assert memory._enhanced_recall_cache_key(**common) != baseline
    assert memory._enhanced_recall_cache_key(**common) == baseline


@pytest.mark.parametrize("restart", [False, True])
def test_cyrillic_normalization_rejects_persisted_main_generation_18(
    enhanced, monkeypatch, restart
):
    """Main's prior generation misses after integration, including a Beam restart."""
    memory, calls = enhanced
    query = "свеклы"
    with monkeypatch.context() as ctx:
        ctx.setattr(type(memory), "_ENHANCED_RECALL_CACHE_VERSION", 18)
        stale = _call(memory, query)
    keys = [row[0] for row in memory._query_cache._conn.execute(
        "SELECT normalized FROM query_cache"
    )]
    assert len(keys) == 1
    target = memory
    try:
        if restart:
            _close_memory(memory)
            target = BeamMemory(session_id=memory.session_id, db_path=memory.db_path)
            target.recall = memory.recall
            target._query_cache = QueryCache(db_path=memory.db_path.parent / "query_cache.db")
        assert target._query_cache.get_opaque(keys[0])[0]["id"] == stale[0]["id"]
        fresh = _call(target, query)
        assert len(calls) == 2
        assert fresh[0]["id"] != stale[0]["id"]
        assert _call(target, query) == fresh
        assert len(calls) == 2
    finally:
        if target is not memory:
            _close_memory(target)


@pytest.mark.parametrize("restart", [False, True])
@pytest.mark.parametrize("store", ["working", "episodic"])
@pytest.mark.parametrize("query,content", [
    ("свеклы", "Свёкла тушёная хранится отдельно"),
    ("свёклы", "Свекла тушеная хранится отдельно"),
    ("СВЁКЛЫ", "Свекла тушеная хранится отдельно"),
])
def test_real_cyrillic_recall_replaces_stale_generation_18(
    monkeypatch, tmp_path, restart, store, query, content
):
    """A persisted pre-fold miss is recomputed into a real match and cached."""
    monkeypatch.setenv("MNEMOSYNE_ENHANCED_RECALL", "1")
    monkeypatch.setenv("MNEMOSYNE_POLYPHONIC_RECALL", "0")
    monkeypatch.setenv("MNEMOSYNE_NO_EMBEDDINGS", "1")
    monkeypatch.delenv("MNEMOSYNE_LEXICAL_GATE_MIN", raising=False)
    memory = BeamMemory(session_id="cyrillic-cache", db_path=tmp_path / "memories.db")
    target = memory
    try:
        if store == "working":
            wanted = memory.remember(content, source="test", importance=0.8)
            unrelated = memory.remember("Автобус отправляется утром", source="test")
        else:
            wanted = memory.consolidate_to_episodic(content, source_wm_ids=[], source="test")
            unrelated = memory.consolidate_to_episodic(
                "Автобус отправляется утром", source_wm_ids=[], source="test"
            )
        # Reproduce the actual pre-fold result, rather than faking recall.
        assert beam_module._cyrillic_score(query, content) == pytest.approx(0.6)
        with monkeypatch.context() as ctx:
            ctx.setattr(type(memory), "_ENHANCED_RECALL_CACHE_VERSION", 18)
            ctx.setattr(beam_module, "_normalize_cyrillic_text", lambda text: text.lower())
            assert beam_module._cyrillic_score(query, content) == pytest.approx(0.0)
            stale = _call(memory, query)
        assert stale == []
        keys = [row[0] for row in memory._query_cache._conn.execute(
            "SELECT normalized FROM query_cache"
        )]
        assert len(keys) == 1
        if restart:
            _close_memory(memory)
            target = BeamMemory(session_id=memory.session_id, db_path=memory.db_path)
            target._query_cache = QueryCache(db_path=memory.db_path.parent / "query_cache.db")
        assert target._query_cache.get_opaque(keys[0]) == []
        misses = target._query_cache.stats()["misses"]
        fresh = _call(target, query)
        assert [row["id"] for row in fresh] == [wanted]
        assert fresh[0]["content"] == content
        assert unrelated not in {row["id"] for row in fresh}
        assert target._query_cache.stats()["misses"] == misses + 1
        hits = target._query_cache.stats()["hits"]
        assert _call(target, query) == fresh
        assert target._query_cache.stats()["hits"] == hits + 1
        table = "working_memory" if store == "working" else "episodic_memory"
        assert target.conn.execute(
            f"SELECT content FROM {table} WHERE id=?", (wanted,)
        ).fetchone()[0] == content
    finally:
        if target is not memory:
            _close_memory(target)
        _close_memory(memory)


def test_cjk_bigram_recomputes_persisted_empty_generation_32(monkeypatch, tmp_path):
    monkeypatch.setenv("MNEMOSYNE_ENHANCED_RECALL", "1")
    monkeypatch.setenv("MNEMOSYNE_POLYPHONIC_RECALL", "0")
    monkeypatch.setenv("MNEMOSYNE_WM_CJK_BIGRAM", "1")
    monkeypatch.setenv("MNEMOSYNE_NO_EMBEDDINGS", "1")
    monkeypatch.delenv("MNEMOSYNE_LEXICAL_GATE_MIN", raising=False)
    query = "定時実行のバッチが前回の処理と重なって二重に動かないようにするには、どんな方法がありますか？"
    note = (
        "cronジョブの重複実行対策として、ジョブ開始時にファイルロックを使い排他制御を行う。"
        "ロック取得に失敗した場合は前回の実行が残っているとみなし、そのまま終了してログに警告を出力する。"
        "実行時間が長引くケースに備え、タイムアウトは三十分に設定する。"
        "定義は毎日二時に起動し、同一ホストで複数台が動く場合は対象ホストを限定すること。"
    )
    db_path = tmp_path / "memories.db"
    previous = BeamMemory(session_id="cjk-cache", db_path=db_path)
    try:
        wanted = previous.remember(note, source="fact", importance=0.5)
        with monkeypatch.context() as legacy:
            legacy.setattr(BeamMemory, "_ENHANCED_RECALL_CACHE_VERSION", 32)
            # Generation 32 used Jaccard without the query-coverage floor.
            legacy.setattr(beam_module, "_cjk_lexical_terms", lambda _text: set())
            assert _call(previous, query, _track_recall=False) == []
        keys = previous._query_cache._conn.execute("SELECT normalized FROM query_cache").fetchall()
        assert len(keys) == 1
        stale_key = keys[0][0]
    finally:
        _close_memory(previous)

    upgraded = BeamMemory(session_id="cjk-cache", db_path=db_path)
    try:
        upgraded._query_cache = QueryCache(db_path=tmp_path / "query_cache.db")
        assert upgraded._query_cache.get_opaque(stale_key) == []
        misses = upgraded._query_cache.stats()["misses"]
        fresh = _call(upgraded, query, _track_recall=False)
        assert [row["id"] for row in fresh] == [wanted]
        assert fresh[0]["content"] == note
        assert upgraded._query_cache.stats()["misses"] == misses + 1
        hits = upgraded._query_cache.stats()["hits"]
        assert _call(upgraded, query, _track_recall=False) == fresh
        assert upgraded._query_cache.stats()["hits"] == hits + 1
    finally:
        _close_memory(upgraded)


def test_enhanced_cache_key_version_bump_invalidates_literal_flag_ranking_change(
    enhanced, monkeypatch
):
    """The literal-flag ranking adjustment must invalidate pre-change cache entries.

    ``recall_enhanced()`` resolves its request against an opaque digest before
    the literal-flag selection rule runs. The algorithm ``version`` is part of
    that hashed payload, so bumping it after a ranking change means a result
    cached under the previous version can never be returned for the updated
    algorithm. The ``v2:`` key prefix is preserved so the key still uses the
    exact-only opaque cache path (``_is_opaque_v2_key``).
    """
    memory, calls = enhanced

    # Run once under the previous algorithm version so the cache holds a
    # bonus-only ranked result, keyed through the real request path.
    with monkeypatch.context() as ctx:
        ctx.setattr(type(memory), "_ENHANCED_RECALL_CACHE_VERSION", 3)
        stale = memory.recall_enhanced(
            "--force",
            use_weibull=False,
            use_mmr=False,
            use_intent=False,
            use_synonyms=False,
        )
    assert len(calls) == 1
    stale_id = stale[0]["id"]

    assert memory._ENHANCED_RECALL_CACHE_VERSION >= 4

    # The current-version digest differs from the stale v3 key: cache miss.
    fresh = memory.recall_enhanced(
        "--force",
        use_weibull=False,
        use_mmr=False,
        use_intent=False,
        use_synonyms=False,
    )
    assert len(calls) == 2  # base recall ran; the stale v2 result was not reused
    assert fresh[0]["id"] != stale_id

    # The current-version entry is now cached and reused.
    again = memory.recall_enhanced(
        "--force",
        use_weibull=False,
        use_mmr=False,
        use_intent=False,
        use_synonyms=False,
    )
    assert len(calls) == 2
    assert again == fresh


def test_private_enhanced_cache_key_weight_fallback_honors_yaml_over_env(
    enhanced, monkeypatch, tmp_path: Path
):
    """Private cache-key fallback uses the same YAML-resolved weights as scoring."""
    memory, _ = enhanced
    data_dir = tmp_path / "config"
    data_dir.mkdir()
    (data_dir / "config.yaml").write_text(
        "vec_weight: 0\nfts_weight: 1\nimportance_weight: 0\n"
    )
    monkeypatch.setenv("MNEMOSYNE_DATA_DIR", str(data_dir))
    monkeypatch.setenv("MNEMOSYNE_VEC_WEIGHT", "1")
    monkeypatch.setenv("MNEMOSYNE_FTS_WEIGHT", "0")
    monkeypatch.setenv("MNEMOSYNE_IMPORTANCE_WEIGHT", "1")
    MnemosyneConfig.reset_instance()
    common = dict(
        original_query="private query",
        expanded_query="private query",
        top_k=3,
        runtime=SimpleNamespace(cross_session=False, polyphonic_recall=False),
        use_weibull=False,
        use_mmr=False,
        use_intent=False,
        use_synonyms=False,
        use_associative=False,
        associative_depth=1,
        mmr_lambda=0.7,
        recall_kwargs={},
    )
    try:
        expected_weights = beam_module._resolve_recall_weights(None, None, None).as_tuple()
        assert expected_weights == (0.0, 1.0, 0.0)

        fallback_key = memory._enhanced_recall_cache_key(**common)
        expected_key = memory._enhanced_recall_cache_key(**common, weights=expected_weights)

        assert fallback_key == expected_key
    finally:
        MnemosyneConfig.reset_instance()


def test_private_enhanced_cache_key_normalizes_intent_adjustment_fallback(
    enhanced, monkeypatch, tmp_path: Path
):
    """The direct key helper retains scorer-equivalent safe weights."""
    memory, _ = enhanced
    data_dir = tmp_path / "config"
    data_dir.mkdir()
    (data_dir / "config.yaml").write_text("cross_session: false\n")
    monkeypatch.setenv("MNEMOSYNE_DATA_DIR", str(data_dir))
    monkeypatch.setenv("MNEMOSYNE_QUERY_INTENT", "1")
    monkeypatch.setattr(beam_module, "classify_intent", lambda query: object())
    monkeypatch.setattr(beam_module, "adjust_weights", lambda **kwargs: (0.0, 0.0, 0.0))
    MnemosyneConfig.reset_instance()
    common = dict(
        original_query="private query",
        expanded_query="private query",
        top_k=3,
        runtime=SimpleNamespace(cross_session=False, polyphonic_recall=False),
        use_weibull=False,
        use_mmr=False,
        use_intent=True,
        use_synonyms=False,
        use_associative=False,
        associative_depth=1,
        mmr_lambda=0.7,
        recall_kwargs={},
    )
    try:
        fallback_key = memory._enhanced_recall_cache_key(**common)
        expected_key = memory._enhanced_recall_cache_key(
            **common, weights=(0.5, 0.3, 0.2)
        )
        assert fallback_key == expected_key
    finally:
        MnemosyneConfig.reset_instance()


def test_enhanced_recall_skips_env_intent_adjustment_when_disabled(enhanced, monkeypatch):
    """An explicit use_intent=False wins over the process-level intent flag."""
    memory, calls = enhanced
    monkeypatch.setenv("MNEMOSYNE_QUERY_INTENT", "1")
    monkeypatch.setattr(beam_module, "classify_intent", lambda query: object())
    adjust_calls = []

    def record_adjustment(*args, **kwargs):
        adjust_calls.append((args, kwargs))
        return (0.0, 1.0, 0.0)

    monkeypatch.setattr(beam_module, "adjust_weights", record_adjustment)

    results = memory.recall_enhanced(
        "explicitly disabled query intent",
        use_weibull=False,
        use_mmr=False,
        use_intent=False,
        use_synonyms=False,
    )

    assert results
    assert adjust_calls == []
    assert calls[0][2]["_resolved_weights"].as_tuple() == (
        beam_module._resolve_recall_weights(None, None, None).as_tuple()
    )


def test_enhanced_recall_reloaded_weight_snapshot_misses_cache_and_changes_key(
    enhanced, monkeypatch, tmp_path: Path
):
    """A cache key is bound to the one effective config-resolved weight snapshot."""
    memory, calls = enhanced
    data_dir = tmp_path / "config"
    data_dir.mkdir()
    config_path = data_dir / "config.yaml"
    config_path.write_text("vec_weight: 0\nfts_weight: 1\nimportance_weight: 0\n")
    monkeypatch.setenv("MNEMOSYNE_DATA_DIR", str(data_dir))
    monkeypatch.setenv("MNEMOSYNE_VEC_WEIGHT", "1")
    monkeypatch.setenv("MNEMOSYNE_FTS_WEIGHT", "0")
    monkeypatch.setenv("MNEMOSYNE_IMPORTANCE_WEIGHT", "1")
    MnemosyneConfig.reset_instance()

    original_key = memory._enhanced_recall_cache_key
    original_resolver = beam_module._resolve_recall_weights
    observed = []
    resolutions = []

    def capture_resolver(*args, **kwargs):
        snapshot = original_resolver(*args, **kwargs)
        resolutions.append(snapshot)
        return snapshot

    def capture_key(*args, **kwargs):
        observed.append(kwargs["weights"])
        return original_key(*args, **kwargs)

    monkeypatch.setattr(beam_module, "_resolve_recall_weights", capture_resolver)
    monkeypatch.setattr(memory, "_enhanced_recall_cache_key", capture_key)
    _call(memory, "reloadable cache weights")
    _call(memory, "reloadable cache weights")
    assert len(calls) == 1
    assert len(resolutions) == 2
    assert observed == [(0.0, 1.0, 0.0), (0.0, 1.0, 0.0)]

    config_path.write_text("vec_weight: 1\nfts_weight: 0\nimportance_weight: 0\n")
    get_config().reload()
    _call(memory, "reloadable cache weights")
    assert len(calls) == 2
    assert len(resolutions) == 3
    assert observed[-1] == (1.0, 0.0, 0.0)


def test_enhanced_recall_reload_boundary_uses_one_complete_weight_generation(
    enhanced, monkeypatch, tmp_path: Path
):
    """A reload at the snapshot boundary reaches cache and recall as one generation."""
    memory, calls = enhanced
    data_dir = tmp_path / "config"
    data_dir.mkdir()
    config_path = data_dir / "config.yaml"
    new_generation = (0.0, 1.0, 0.0)
    config_path.write_text("vec_weight: 1\nfts_weight: 0\nimportance_weight: 0\n")
    monkeypatch.setenv("MNEMOSYNE_DATA_DIR", str(data_dir))
    MnemosyneConfig.reset_instance()
    config = get_config()
    original_maybe_reload = config._maybe_reload
    original_resolver = beam_module._resolve_recall_weights
    reads = 0
    weight_resolution_reads = []
    in_weight_resolution = False
    observed_key_weights = []
    original_key = memory._enhanced_recall_cache_key

    def reload_at_snapshot_boundary():
        nonlocal reads
        reads += 1
        original_maybe_reload()
        if in_weight_resolution:
            config_path.write_text("vec_weight: 0\nfts_weight: 1\nimportance_weight: 0\n")
            config.reload()

    def capture_resolver(*args, **kwargs):
        nonlocal in_weight_resolution
        start_reads = reads
        in_weight_resolution = True
        try:
            return original_resolver(*args, **kwargs)
        finally:
            in_weight_resolution = False
            weight_resolution_reads.append(reads - start_reads)

    def capture_key(*args, **kwargs):
        observed_key_weights.append(kwargs["weights"])
        return original_key(*args, **kwargs)

    monkeypatch.setattr(config, "_maybe_reload", reload_at_snapshot_boundary)
    monkeypatch.setattr(beam_module, "_resolve_recall_weights", capture_resolver)
    monkeypatch.setattr(memory, "_enhanced_recall_cache_key", capture_key)
    _call(memory, "atomic enhanced snapshot")

    base_weights = calls[0][2]["_resolved_weights"].as_tuple()
    assert weight_resolution_reads == [1]
    assert base_weights == new_generation
    assert observed_key_weights == [base_weights]


def test_enhanced_nonfinite_yaml_weight_uses_finite_cache_material_and_score(
    enhanced, monkeypatch, tmp_path: Path
):
    """A YAML .inf weight cannot reach enhanced cache material or base scoring."""
    memory, calls = enhanced
    data_dir = tmp_path / "config"
    data_dir.mkdir()
    (data_dir / "config.yaml").write_text(
        "vec_weight: .inf\nfts_weight: 0.3\nimportance_weight: 0.2\n"
    )
    monkeypatch.setenv("MNEMOSYNE_DATA_DIR", str(data_dir))
    MnemosyneConfig.reset_instance()
    observed = []
    original_key = memory._enhanced_recall_cache_key

    def capture_key(*args, **kwargs):
        observed.append((kwargs["weights"], kwargs["recall_kwargs"].copy()))
        return original_key(*args, **kwargs)

    monkeypatch.setattr(memory, "_enhanced_recall_cache_key", capture_key)
    results = _call(memory, "finite enhanced cache")

    base_weights = calls[0][2]["_resolved_weights"].as_tuple()
    assert base_weights == pytest.approx((0.5, 0.3, 0.2))
    assert observed[0][0] == pytest.approx(base_weights)
    assert all(math.isfinite(value) for value in observed[0][0])
    assert all(math.isfinite(observed[0][1][key]) for key in (
        "vec_weight", "fts_weight", "importance_weight",
    ))
    assert math.isfinite(results[0]["score"])


def test_enhanced_cache_key_uses_effective_finite_temporal_halflife(enhanced):
    """Invalid temporal inputs use the same safe default in recall and cache."""
    memory, calls = enhanced
    common = dict(
        original_query="nonfinite temporal cache key",
        expanded_query="nonfinite temporal cache key",
        top_k=3,
        runtime=SimpleNamespace(cross_session=False, polyphonic_recall=False),
        use_weibull=False,
        use_mmr=False,
        use_intent=False,
        use_synonyms=False,
        use_associative=False,
        associative_depth=1,
        mmr_lambda=0.7,
        weights=(0.5, 0.3, 0.2),
    )

    def key_for(temporal_halflife: float) -> str:
        return memory._enhanced_recall_cache_key(
            **common,
            recall_kwargs={"temporal_halflife": temporal_halflife},
        )

    default_key = key_for(24.0)
    for invalid in (float("inf"), float("-inf"), float("nan"), 0.0):
        assert key_for(invalid) == default_key
        _call(memory, f"invalid temporal sentinel {invalid!r}", temporal_halflife=invalid)
        assert calls[-1][2]["temporal_halflife"] == 24.0

    assert key_for(48.0) != default_key


@pytest.mark.parametrize(
    "huge_weight", [10 ** 10_000, -(10 ** 10_000)], ids=["positive", "negative"]
)
def test_enhanced_extreme_python_int_uses_defaults_and_finite_cache_material(
    enhanced, monkeypatch, huge_weight
):
    """Enhanced recall sanitizes one overflowing explicit weight before cache use."""
    memory, calls = enhanced
    observed = []
    original_key = memory._enhanced_recall_cache_key

    def capture_key(*args, **kwargs):
        key = original_key(*args, **kwargs)
        observed.append((key, kwargs["weights"], kwargs["recall_kwargs"].copy()))
        return key

    monkeypatch.setattr(memory, "_enhanced_recall_cache_key", capture_key)
    results = _call(
        memory,
        "extreme enhanced weight sentinel",
        vec_weight=huge_weight,
        fts_weight=0.8,
        importance_weight=0.2,
    )

    base_weights = calls[0][2]["_resolved_weights"].as_tuple()
    assert base_weights == (0.5, 0.3, 0.2)
    assert observed[0][1] == base_weights
    assert all(math.isfinite(value) for value in observed[0][1])
    assert all(math.isfinite(observed[0][2][key]) for key in (
        "vec_weight", "fts_weight", "importance_weight",
    ))
    assert "nan" not in repr(observed[0]).lower()
    assert "inf" not in repr(observed[0]).lower()
    assert all(math.isfinite(result["score"]) for result in results)



def test_sessions_cross_session_and_sibling_databases_are_isolated(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("MNEMOSYNE_ENHANCED_RECALL", "1")
    runtime = SimpleNamespace(cross_session=False, polyphonic_recall=False)
    monkeypatch.setattr(beam_module, "resolve_beam_runtime", lambda: runtime)
    db_a = tmp_path / "a.db"
    session_a = BeamMemory(session_id="session-a", db_path=db_a)
    session_b = BeamMemory(session_id="session-b", db_path=db_a)
    sibling = BeamMemory(session_id="session-a", db_path=tmp_path / "b.db")
    calls = {"a": 0, "b": 0, "sibling": 0}

    def fake(label):
        def recall(query, top_k=40, **kwargs):
            calls[label] += 1
            return [{"id": label, "content": label, "score": 1.0}]
        return recall

    session_a.recall = fake("a")
    session_b.recall = fake("b")
    sibling.recall = fake("sibling")
    try:
        _call(session_a)
        _call(session_a)
        _call(session_b)
        _call(sibling)
        assert calls == {"a": 1, "b": 1, "sibling": 1}

        runtime.cross_session = True
        _call(session_a)
        assert calls["a"] == 2
    finally:
        for memory in (session_a, session_b, sibling):
            memory.conn.close()
            if getattr(memory, "_query_cache", None) is not None:
                memory._query_cache.close()


def test_bypass_and_explain_never_read_or_write_the_cache(enhanced):
    memory, calls = enhanced

    cached = _call(memory, "bypass query")
    bypassed = _call(memory, "bypass query", use_cache=False)
    assert len(calls) == 2
    assert bypassed[0]["id"] != cached[0]["id"]
    assert _call(memory, "bypass query") == cached
    assert len(calls) == 2

    normal = _call(memory, "explain query")
    explained = _call(memory, "explain query", explain=True)
    assert explained["engine"] == "linear"
    assert explained["explain"] == {"trace": "kept"}
    assert len(calls) == 4
    assert _call(memory, "explain query") == normal
    assert len(calls) == 4


def test_legacy_entries_and_every_opaque_access_path_are_exact_only(enhanced):
    memory, calls = enhanced
    cache = QueryCache(max_size=20)
    legacy_key = "session-a\x1f0\x1fprivate query"
    cache.put(legacy_key, [{"id": "legacy", "content": "legacy", "score": 1.0}], embedding=[1.0])
    memory._query_cache = cache

    assert _call(memory)[0]["id"] != "legacy"
    assert len(calls) == 1

    opaque = "v2:" + hashlib.sha256(b"request-a").hexdigest()
    different = "v2:" + hashlib.sha256(b"request-b").hexdigest()
    cache.put(opaque, [{"id": "opaque", "content": "opaque", "score": 1.0}])
    cache.put("semantic source", [{"id": "semantic", "content": "semantic", "score": 1.0}], embedding=[1.0])

    assert cache.get(opaque, embedding=[1.0])[0]["id"] == "opaque"
    assert cache.get_opaque(opaque)[0]["id"] == "opaque"
    assert cache.get(different, embedding=[1.0]) is None
    assert cache.get_opaque(different) is None
    assert cache.tier2_hits == 0
    assert cache.tier3_hits == 0
    assert cache.tier4_hits == 0


def test_consolidate_to_episodic_invalidates_warmed_v3_cache(monkeypatch, tmp_path):
    """#427 regression: consolidation changes dense-pool eligibility, so a
    warmed enhanced-recall entry must not be served after it."""
    monkeypatch.setenv("MNEMOSYNE_ENHANCED_RECALL", "1")
    monkeypatch.setenv("MNEMOSYNE_NO_EMBEDDINGS", "1")
    monkeypatch.setattr(
        beam_module, "resolve_beam_runtime", lambda: SimpleNamespace(cross_session=False, polyphonic_recall=False)
    )
    memory = None
    try:
        memory = BeamMemory(session_id="session-a", db_path=tmp_path / "memories.db")
        wm_id = memory.remember("consolidation cache sentinel alpha", source="fact")

        warm = _call(memory, "consolidation cache sentinel alpha", top_k=3)
        assert any(r["id"] == wm_id for r in warm)
        assert memory._query_cache is not None

        # Prove the warmed entry is actually a cache hit: a second identical
        # call must NOT recompute (recall call count stays flat).
        recall_calls = []
        orig_recall = memory.recall
        memory.recall = lambda query, top_k=40, **kwargs: (
            recall_calls.append(1), orig_recall(query, top_k=top_k, **kwargs))[1]
        again = _call(memory, "consolidation cache sentinel alpha", top_k=3)
        assert again == warm
        assert len(recall_calls) == 0  # served from cache, no recompute

        cache_version = memory._query_cache.stats()["version"]
        episodic_id = memory.consolidate_to_episodic(
            "consolidation cache sentinel alpha (summary)",
            source_wm_ids=[wm_id],
            source="test",
            importance=0.6,
        )
        assert episodic_id

        # Consolidation must have invalidated the warmed entry.
        assert memory._query_cache.stats()["version"] == cache_version + 1

        # The next request recomputes instead of serving the stale entry.
        refreshed = _call(memory, "consolidation cache sentinel alpha", top_k=3)
        assert refreshed is not None
        assert len(recall_calls) == 1  # recomputed, not served from cache
    finally:
        _close_memory(memory)


@pytest.mark.parametrize("fail_method", ["_ingest_graph_and_veracity", "_emit_event"])
def test_consolidate_enrichment_failure_still_invalidates_warmed_v3_cache(
    monkeypatch, tmp_path, fail_method
):
    """The finally-block invalidation must also fire when consolidation
    enrichment (graph/veracity or event emission) raises."""
    monkeypatch.setenv("MNEMOSYNE_ENHANCED_RECALL", "1")
    monkeypatch.setenv("MNEMOSYNE_NO_EMBEDDINGS", "1")
    monkeypatch.setattr(
        beam_module, "resolve_beam_runtime", lambda: SimpleNamespace(cross_session=False, polyphonic_recall=False)
    )
    memory = None
    try:
        memory = BeamMemory(session_id="session-a", db_path=tmp_path / "memories.db")
        wm_id = memory.remember("consolidation failure sentinel delta", source="fact")

        # Warm the enhanced-recall cache, then prove it is a real hit.
        _call(memory, "consolidation failure sentinel delta", top_k=3)
        assert memory._query_cache is not None
        recall_calls = []
        orig_recall = memory.recall
        memory.recall = lambda query, top_k=40, **kwargs: (
            recall_calls.append(1), orig_recall(query, top_k=top_k, **kwargs))[1]
        again = _call(memory, "consolidation failure sentinel delta", top_k=3)
        assert again is not None
        assert len(recall_calls) == 0  # served from cache, no recompute

        cache_version = memory._query_cache.stats()["version"]

        # Make the enrichment step raise; the finally block must still
        # invalidate the cache before the exception propagates.
        def _boom(*_args, **_kwargs):
            raise RuntimeError(f"{fail_method} exploded (test)")

        monkeypatch.setattr(memory, fail_method, _boom)
        with pytest.raises(RuntimeError, match="exploded"):
            memory.consolidate_to_episodic(
                "consolidation failure sentinel delta (summary)",
                source_wm_ids=[wm_id],
                source="test",
                importance=0.6,
            )

        # finally-block invalidation ran despite the failure.
        assert memory._query_cache.stats()["version"] == cache_version + 1

        # The next request recomputes instead of serving the stale entry.
        refreshed = _call(memory, "consolidation failure sentinel delta", top_k=3)
        assert refreshed is not None
        assert len(recall_calls) == 1  # recomputed, not served from cache
    finally:
        _close_memory(memory)


def test_reclaim_orphans_invalidates_warmed_v3_cache(monkeypatch, tmp_path):
    """reclaim_orphans clears consolidated_at, re-admitting rows to the
    default dense pool; warmed entries must be dropped."""
    monkeypatch.setenv("MNEMOSYNE_ENHANCED_RECALL", "1")
    monkeypatch.setenv("MNEMOSYNE_NO_EMBEDDINGS", "1")
    monkeypatch.setattr(
        beam_module, "resolve_beam_runtime", lambda: SimpleNamespace(cross_session=False, polyphonic_recall=False)
    )
    memory = None
    try:
        memory = BeamMemory(session_id="session-a", db_path=tmp_path / "memories.db")
        wm_id = memory.remember("orphan reclaim cache sentinel beta", source="fact")

        # Plant a stale claim (consolidated but no episodic summary).
        from datetime import datetime, timedelta
        stale = (datetime.now() - timedelta(hours=48)).isoformat()
        memory.conn.execute(
            "UPDATE working_memory SET consolidated_at = ?, consolidation_claimed_at = ? "
            "WHERE id = ?",
            (stale, stale, wm_id),
        )
        memory.conn.commit()

        # Warm the enhanced-recall cache for this query.
        _call(memory, "orphan reclaim cache sentinel beta", top_k=3)
        assert memory._query_cache is not None

        # Prove the warmed entry is a real cache hit (no recompute on an
        # identical call), then instrument recall for the post-mutation check.
        recall_calls = []
        orig_recall = memory.recall
        memory.recall = lambda query, top_k=40, **kwargs: (
            recall_calls.append(1), orig_recall(query, top_k=top_k, **kwargs))[1]
        again = _call(memory, "orphan reclaim cache sentinel beta", top_k=3)
        assert again is not None
        assert len(recall_calls) == 0  # served from cache, no recompute

        cache_version = memory._query_cache.stats()["version"]

        result = memory.reclaim_orphans(stale_after_seconds=3600)
        assert result["status"] == "reclaimed"
        assert memory._query_cache.stats()["version"] == cache_version + 1

        # The next request must recompute, not serve the stale entry.
        _call(memory, "orphan reclaim cache sentinel beta", top_k=3)
        assert len(recall_calls) == 1  # recomputed, not served from cache
    finally:
        _close_memory(memory)


def test_degrade_episodic_invalidates_warmed_v3_cache(monkeypatch, tmp_path):
    """degrade_episodic() mutates episodic content/embeddings; a warmed
    enhanced-recall entry must be invalidated even when called directly
    (not only via sleep()). The test plants a real tier-2 row old enough
    to be degraded, so the mutation actually happens."""
    monkeypatch.setenv("MNEMOSYNE_ENHANCED_RECALL", "1")
    monkeypatch.setenv("MNEMOSYNE_NO_EMBEDDINGS", "1")
    monkeypatch.setattr(
        beam_module, "resolve_beam_runtime", lambda: SimpleNamespace(cross_session=False, polyphonic_recall=False)
    )
    memory = None
    try:
        memory = BeamMemory(session_id="session-a", db_path=tmp_path / "memories.db")
        memory.remember("degrade cache sentinel epsilon", source="fact")

        # Plant an old tier-2 episodic row (older than TIER3_DAYS=180) so
        # degrade_episodic() really performs a tier2->tier3 transition.
        old_ts = (datetime.now() - timedelta(days=400)).isoformat()
        memory.conn.execute(
            "INSERT INTO episodic_memory (id, content, source, timestamp, session_id, "
            "importance, tier, created_at) VALUES (?, ?, ?, ?, ?, ?, 2, ?)",
            ("old-tier2-row", "old episodic content epsilon " * 5, "fact",
             old_ts, "session-a", 0.5, old_ts),
        )
        memory.conn.commit()

        # Warm the enhanced-recall cache for this query.
        _call(memory, "degrade cache sentinel epsilon", top_k=3)
        assert memory._query_cache is not None

        # Prove the warmed entry is a real cache hit (no recompute on an
        # identical call), then instrument recall for the post-mutation check.
        recall_calls = []
        orig_recall = memory.recall
        memory.recall = lambda query, top_k=40, **kwargs: (
            recall_calls.append(1), orig_recall(query, top_k=top_k, **kwargs))[1]
        again = _call(memory, "degrade cache sentinel epsilon", top_k=3)
        assert again is not None
        assert len(recall_calls) == 0  # served from cache, no recompute

        cache_version = memory._query_cache.stats()["version"]

        result = memory.degrade_episodic(dry_run=False)
        assert result["status"] == "degraded"
        assert result["tier2_to_tier3"] == 1  # the planted row really degraded
        tier = memory.conn.execute(
            "SELECT tier FROM episodic_memory WHERE id = ?", ("old-tier2-row",)
        ).fetchone()
        assert tier is not None and tier[0] == 3
        assert memory._query_cache.stats()["version"] == cache_version + 1

        # The next request must recompute, not serve the stale entry.
        _call(memory, "degrade cache sentinel epsilon", top_k=3)
        assert len(recall_calls) == 1  # recomputed, not served from cache
    finally:
        _close_memory(memory)


def test_sleep_invalidates_warmed_v3_cache(monkeypatch, tmp_path):
    """sleep() flips consolidated_at and writes summaries — both change
    dense-pool eligibility; a warmed entry must be invalidated."""
    monkeypatch.setenv("MNEMOSYNE_ENHANCED_RECALL", "1")
    monkeypatch.setenv("MNEMOSYNE_NO_EMBEDDINGS", "1")
    monkeypatch.setattr(
        beam_module, "resolve_beam_runtime", lambda: SimpleNamespace(cross_session=False, polyphonic_recall=False)
    )
    memory = None
    try:
        memory = BeamMemory(session_id="session-a", db_path=tmp_path / "memories.db")
        # sleep() only consolidates rows older than WORKING_MEMORY_TTL_HOURS//2.
        old_ts = (datetime.now() - timedelta(hours=200)).isoformat()
        memory.conn.execute(
            "INSERT INTO working_memory (id, content, source, timestamp, session_id) "
            "VALUES (?, ?, ?, ?, ?)",
            ("old-sleep-row", "sleep cache sentinel gamma", "conversation", old_ts, "session-a"),
        )
        memory.conn.commit()

        # Warm the enhanced-recall cache for this query.
        _call(memory, "sleep cache sentinel gamma", top_k=3)
        assert memory._query_cache is not None

        # Prove the warmed entry is a real cache hit (no recompute on an
        # identical call), then instrument recall for the post-mutation check.
        recall_calls = []
        orig_recall = memory.recall
        memory.recall = lambda query, top_k=40, **kwargs: (
            recall_calls.append(1), orig_recall(query, top_k=top_k, **kwargs))[1]
        again = _call(memory, "sleep cache sentinel gamma", top_k=3)
        assert again is not None
        assert len(recall_calls) == 0  # served from cache, no recompute

        cache_version = memory._query_cache.stats()["version"]

        result = memory.sleep(dry_run=False)
        assert result["status"] == "consolidated"
        assert memory._query_cache.stats()["version"] >= cache_version + 1

        # The next request must recompute, not serve the stale entry.
        _call(memory, "sleep cache sentinel gamma", top_k=3)
        assert len(recall_calls) == 1  # recomputed, not served from cache
    finally:
        _close_memory(memory)


@pytest.mark.parametrize("restart", [False, True])
def test_input_cap_cache_generation_rejects_prior_generation_17_results(
    enhanced, monkeypatch, restart
):
    """Isolate generation invalidation; real cap-driven ranking is tested separately."""
    memory, calls = enhanced
    with monkeypatch.context() as context:
        context.setattr(type(memory), "_ENHANCED_RECALL_CACHE_VERSION", 17)
        stale = _call(memory)
    keys = [row[0] for row in memory._query_cache._conn.execute(
        "SELECT normalized FROM query_cache"
    )]
    assert len(keys) == 1
    if restart:
        memory._query_cache.close()
        memory._query_cache = QueryCache(db_path=memory.db_path.parent / "query_cache.db")
    assert memory._query_cache.get_opaque(keys[0])[0]["id"] == stale[0]["id"]
    fresh = _call(memory)
    assert len(calls) == 2
    assert fresh[0]["id"] != stale[0]["id"]
    assert _call(memory) == fresh
    assert len(calls) == 2


@pytest.mark.parametrize("cap", ["MNEMOSYNE_EMBEDDING_MAX_CHARS", "MNEMOSYNE_EMBEDDING_MAX_BYTES"])
def test_disabled_cap_values_share_effective_outer_cache_policy(enhanced, monkeypatch, cap):
    memory, calls = enhanced
    monkeypatch.delenv(cap, raising=False)
    first = _call(memory)
    for value in ("0", "-1", "", "invalid"):
        monkeypatch.setenv(cap, value)
        assert _call(memory) == first
    assert len(calls) == 1


def test_persistent_cache_does_not_reuse_main_16_graph_ranking(monkeypatch, tmp_path: Path):
    """Restart invalidates the actual predecessor's cached weaker graph path.

    The real graph-selection regressions live in test_polyphonic_graph_strongest_path;
    this test isolates persistence and recomputation at the enhanced-cache boundary.
    """
    monkeypatch.setenv("MNEMOSYNE_ENHANCED_RECALL", "1")
    monkeypatch.setattr(
        beam_module, "resolve_beam_runtime", lambda: SimpleNamespace(cross_session=False, polyphonic_recall=False)
    )
    db_path = tmp_path / "memories.db"
    cache_path = tmp_path / "query_cache.db"
    calls = []

    def build_memory(score):
        memory = BeamMemory(session_id="session-a", db_path=db_path)
        memory._query_cache = QueryCache(db_path=cache_path)

        def recall(query, top_k=40, **kwargs):
            calls.append(query)
            return [{"id": "target", "content": "graph cache sentinel", "score": score}]

        memory.recall = recall
        return memory

    with monkeypatch.context() as ctx:
        ctx.setattr(BeamMemory, "_ENHANCED_RECALL_CACHE_VERSION", 16)
        old = build_memory(0.2)
        try:
            assert _call(old)[0]["score"] == 0.2
            assert _call(old)[0]["score"] == 0.2
            assert len(calls) == 1
        finally:
            _close_memory(old)

    probe = QueryCache(db_path=cache_path)
    try:
        keys = [row[0] for row in probe._conn.execute("SELECT normalized FROM query_cache")]
        assert len(keys) == 1
        assert probe.get_opaque(keys[0])[0]["score"] == 0.2
    finally:
        probe.close()

    fresh = build_memory(0.4)
    try:
        misses = fresh._query_cache.stats()["misses"]
        assert _call(fresh)[0]["score"] == 0.4
        assert len(calls) == 2
        assert fresh._query_cache.stats()["misses"] == misses + 1
        assert _call(fresh)[0]["score"] == 0.4
        assert len(calls) == 2
        assert fresh._query_cache.stats()["misses"] == misses + 1
    finally:
        _close_memory(fresh)


def test_warm_persistent_cache_does_not_serve_a_pre_clamp_score(monkeypatch, tmp_path: Path):
    """A generation-15 entry holding an inflated score must be recomputed, not served.

    Legacy local-naive rows read as future-dated on a host with a positive UTC offset, so the
    pre-clamp decay returned above 1.0 and that value was written into the persistent
    enhanced-recall cache. The clamp changes the score without changing the query, so the cache
    generation is the only thing that can invalidate the entry. Reproduced across a restart over
    the same QueryCache database: the pre-clamp score must not survive it, or a warm cache keeps
    serving the bonus until the entry expires.

    The assertions are about observed cache behaviour rather than about the version constant, so
    that neither a cache which stops persisting nor one which stops reading can satisfy them: the
    stale entry must be on disk and retrievable under its own key, the restarted instance must
    miss, and the second of two identical requests must not run recall again.
    """
    monkeypatch.setenv("MNEMOSYNE_ENHANCED_RECALL", "1")
    monkeypatch.setattr(
        beam_module, "resolve_beam_runtime", lambda: SimpleNamespace(cross_session=False, polyphonic_recall=False)
    )

    legacy_stamp = (
        datetime.now(timezone.utc) + timedelta(hours=9)
    ).replace(tzinfo=None).isoformat()
    cache_path = tmp_path / "query_cache.db"

    def build_memory(decay, seen_keys=None, calls=None):
        memory = BeamMemory(session_id="session-a", db_path=tmp_path / "memories.db")
        memory._query_cache = QueryCache(db_path=cache_path)
        if calls is None:
            calls = []

        def fake_recall(query, top_k=40, **kwargs):
            calls.append(query)
            return [
                {"id": "legacy-future-row", "content": query, "score": decay(legacy_stamp)}
            ]

        memory.recall = fake_recall

        if seen_keys is not None:
            real_get_opaque = memory._query_cache.get_opaque

            def spy_get_opaque(key):
                value = real_get_opaque(key)
                seen_keys.append((key, value is not None))
                return value

            memory._query_cache.get_opaque = spy_get_opaque
        return memory

    def release(memory: BeamMemory) -> None:
        memory._query_cache.close()
        memory.conn.close()

    def ask(memory: BeamMemory):
        return memory.recall_enhanced(
            "legacy query",
            use_weibull=False,
            use_mmr=False,
            use_intent=False,
            use_synonyms=False,
        )

    def pre_clamp_decay(timestamp_str, halflife_hours=beam_module.RECENCY_HALFLIFE_HOURS):
        """The pre-#1329 behaviour: no age clamp, so a future timestamp scores > 1.0."""
        ts = beam_module._parse_iso_datetime_utc(timestamp_str)
        age_hours = (datetime.now(timezone.utc) - ts).total_seconds() / 3600.0
        return math.exp(-age_hours / halflife_hours)

    # Generation 15 + pre-clamp scoring: the entry is written holding the bonus.
    stale_keys: list = []
    with monkeypatch.context() as ctx:
        ctx.setattr(BeamMemory, "_ENHANCED_RECALL_CACHE_VERSION", 15)
        stale = build_memory(pre_clamp_decay, stale_keys)
        try:
            stale_score = ask(stale)[0]["score"]
        finally:
            release(stale)
    assert stale_score > 1.0, f"setup did not reproduce the pre-clamp bonus: {stale_score}"
    assert [hit for _key, hit in stale_keys] == [False], (
        f"the cold generation-15 request was expected to miss once, got {stale_keys}"
    )
    stale_key = stale_keys[-1][0]

    # The stale entry must be on disk and retrievable under its own key, or the restart below
    # would pass for the wrong reason: a cache holding nothing never serves anything.
    probe = QueryCache(db_path=cache_path)
    try:
        assert probe.stats()["size"] >= 1, "the generation-15 entry was not persisted"
        assert probe.get_opaque(stale_key) is not None, (
            "the generation-15 entry is not retrievable from the restarted cache database"
        )
    finally:
        probe.close()

    # Restart over the same persistent cache with the clamped decay.
    fresh_keys: list = []
    fresh_calls: list = []
    fresh = build_memory(beam_module._recency_decay, fresh_keys, fresh_calls)
    try:
        corrected = ask(fresh)[0]["score"]
        calls_after_first = len(fresh_calls)
        repeats = ask(fresh)[0]["score"]
    finally:
        release(fresh)

    fresh_key = fresh_keys[0][0]
    assert fresh_key != stale_key, (
        "the cache key did not change between generations, so the stale entry could still be served"
    )
    assert [hit for _key, hit in fresh_keys] == [False, True], (
        "expected the first current-generation request to miss and the second to hit; got "
        f"{[hit for _key, hit in fresh_keys]}"
    )
    assert corrected == pytest.approx(1.0), (
        f"the warm cache served {corrected!r} instead of recomputing; the current generation must "
        "invalidate entries written under the pre-clamp ranking"
    )
    assert repeats == pytest.approx(corrected)
    assert calls_after_first >= 1
    assert len(fresh_calls) == calls_after_first, (
        f"recall ran {len(fresh_calls)} times across two identical requests "
        f"({calls_after_first} after the first); the second request must be a cache hit, "
        "otherwise a cache that never reads would pass this test"
    )


@pytest.mark.parametrize(("setting", "changed", "equivalent"), [
    ("MNEMOSYNE_WM_CJK_BIGRAM", "1", " YeS "),
    ("MNEMOSYNE_WM_VEC_WEIGHT", "0.7", "0.70"),
    ("MNEMOSYNE_WM_SEM_GATE", "0.95", "0.950"),
])
def test_working_memory_recall_settings_partition_enhanced_cache(
    enhanced, monkeypatch, setting, changed, equivalent,
):
    memory, calls = enhanced
    monkeypatch.delenv(setting, raising=False)
    initial = _call(memory, "耐火レンガの断熱")
    assert _call(memory, "耐火レンガの断熱") == initial
    assert len(calls) == 1

    monkeypatch.setenv(setting, changed)
    updated = _call(memory, "耐火レンガの断熱")
    assert updated != initial
    assert len(calls) == 2

    monkeypatch.setenv(setting, equivalent)
    assert _call(memory, "耐火レンガの断熱") == updated
    assert len(calls) == 2

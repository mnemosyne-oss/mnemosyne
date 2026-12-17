"""#979: consolidated working-memory rows must be reachable by the dense voice.

The default dense candidate predicate excludes `consolidated_at IS NOT NULL`
rows. On an additive store, where consolidation is the normal state of older
working memory, that shrinks the vector voice to "written since the last
sleep" while the archive stays reachable only through FTS5 - a silent loss of
the dense arm exactly where history lives. `MNEMOSYNE_DENSE_INCLUDE_CONSOLIDATED=1`
opts the consolidated rows back into the dense pool of both arms; the default
is unchanged.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
import pytest

from mnemosyne.core import beam as beam_module
from mnemosyne.core.beam import BeamMemory, _dense_consolidated_exclusion

ENV = "MNEMOSYNE_DENSE_INCLUDE_CONSOLIDATED"


def _unit(seed: int) -> np.ndarray:
    rng = np.random.RandomState(seed)
    v = rng.randn(beam_module.EMBEDDING_DIM).astype(np.float32)
    return v / np.linalg.norm(v)


def _seed_consolidated_row(beam: BeamMemory, query_vec: np.ndarray) -> None:
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
    # No shared tokens with the query: the lexical arms cannot surface it.
    # The embedding matches the query exactly: only the dense voice can.
    beam.conn.execute(
        "INSERT INTO working_memory "
        "(id, content, source, timestamp, importance, session_id, scope) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        ("archived", "wug qlorf mboseo", "fact", now, 0.7, "s-979", "session"),
    )
    beam.conn.execute(
        "UPDATE working_memory SET consolidated_at = ? WHERE id = 'archived'", (now,)
    )
    beam.conn.execute(
        "INSERT INTO memory_embeddings (memory_id, embedding_json, model) "
        "VALUES (?, ?, ?)",
        ("archived", json.dumps(query_vec.astype(np.float32).tolist()), "test-model"),
    )
    beam.conn.commit()


def test_helper_default_excludes_opt_in_clears(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    assert _dense_consolidated_exclusion() == " AND consolidated_at IS NULL"
    monkeypatch.setenv(ENV, "1")
    assert _dense_consolidated_exclusion() == ""


def test_polyphonic_shares_the_same_switch(monkeypatch):
    from mnemosyne.core.polyphonic_recall import _env_enabled

    monkeypatch.delenv(ENV, raising=False)
    assert _env_enabled(ENV) is False
    monkeypatch.setenv(ENV, "on")
    assert _env_enabled(ENV) is True


@pytest.mark.parametrize("opt_in", [False, True])
def test_linear_recall_dense_predicate_follows_the_switch(tmp_path, monkeypatch, opt_in):
    beam = BeamMemory(session_id="s-979", db_path=tmp_path / "m.db")
    query_vec = _unit(11)
    _seed_consolidated_row(beam, query_vec)
    monkeypatch.setattr(beam_module._embeddings, "available", lambda: True)
    monkeypatch.setattr(beam_module._embeddings, "embed_query", lambda _q: query_vec)
    if opt_in:
        monkeypatch.setenv(ENV, "1")
    else:
        monkeypatch.delenv(ENV, raising=False)

    seen = {}
    real = beam_module._wm_vec_search

    def spy(conn, query_embedding, k=20, **kwargs):
        seen["where_sql"] = kwargs.get("where_sql") or ""
        return real(conn, query_embedding, k=k, **kwargs)

    monkeypatch.setattr(beam_module, "_wm_vec_search", spy)
    # Second consolidated row WITH lexical overlap on the query: the linear
    # scorer blends dense evidence into lexically matched rows only, so this
    # is the row that can show a functional dense_score difference. The
    # zero-overlap "archived" row stays for the polyphonic end-to-end test.
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
    beam.conn.execute(
        "INSERT INTO working_memory "
        "(id, content, source, timestamp, importance, session_id, scope) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        ("archived-lexical", "zulu yankee archiving notes", "fact", now, 0.7, "s-979", "session"),
    )
    beam.conn.execute(
        "UPDATE working_memory SET consolidated_at = ? WHERE id = 'archived-lexical'", (now,)
    )
    beam.conn.execute(
        "INSERT INTO memory_embeddings (memory_id, embedding_json, model) "
        "VALUES (?, ?, ?)",
        ("archived-lexical", json.dumps(query_vec.astype(np.float32).tolist()), "test-model"),
    )
    beam.conn.commit()
    results = beam.recall("zulu yankee", top_k=5)
    assert seen["where_sql"], "the dense pool was never queried"
    assert ("consolidated_at IS NULL" in seen["where_sql"]) is (not opt_in)
    # Functional half of the predicate assertion: with the opt-in the dense
    # voice must score the consolidated row; without it the row may still
    # surface lexically via FTS but must carry no dense evidence.
    archived = [r for r in results if r.get("id") == "archived-lexical"]
    if opt_in:
        assert archived, "the consolidated row was not recalled despite the dense match"
        assert float(archived[0].get("dense_score") or 0.0) > 0.0
    else:
        assert not archived or float(archived[0].get("dense_score") or 0.0) == 0.0


def test_enhanced_recall_cache_is_fresh_across_toggle_flips(monkeypatch, tmp_path):
    """unset -> enabled -> disabled must each compute, never replay a cached state.

    The toggle changes which rows the dense pool admits inside recall(),
    which recall_enhanced() may serve from its request cache, so the
    effective boolean belongs in the cache key next to the other toggles.
    """
    from types import SimpleNamespace

    monkeypatch.setenv("MNEMOSYNE_ENHANCED_RECALL", "1")
    monkeypatch.setattr(
        beam_module, "resolve_beam_runtime", lambda: SimpleNamespace(cross_session=False)
    )
    memory = BeamMemory(session_id="s-979", db_path=tmp_path / "cache.db")
    calls: list = []

    def fake_recall(query, top_k=40, **kwargs):
        calls.append((query, top_k))
        return [{"id": f"result-{len(calls)}", "content": query, "score": 1.0}]

    memory.recall = fake_recall
    try:
        def run() -> tuple[list, int]:
            out = memory.recall_enhanced(
                "cache isolation query",
                use_weibull=False, use_mmr=False, use_intent=False,
                use_synonyms=False,
            )
            return [r["id"] for r in out], len(calls)

        # A same-state repeat may replay; a state TRANSITION must never
        # replay the OTHER state's entry. Before the toggle entered the key
        # material, enabling returned the unset-state result from cache and
        # disabling returned the enabled-state result (consolidated rows the
        # current setting would not admit).
        monkeypatch.delenv(ENV, raising=False)
        assert run() == (["result-1"], 1), "first call must compute"
        assert run() == (["result-1"], 1), "identical request must hit the cache (fixture sanity)"
        monkeypatch.setenv(ENV, "1")
        assert run() == (["result-2"], 2), "enabling the toggle must not replay the unset-state cache entry"
        monkeypatch.delenv(ENV, raising=False)
        result, computed = run()
        assert result == ["result-1"], "disabling must not serve the enabled-state entry"
        assert computed == 2, "the original unset-state entry may be replayed again"
        monkeypatch.setenv(ENV, "1")
        assert run() == (["result-2"], 2), "the enabled-state entry must still be intact"
    finally:
        cache = getattr(memory, "_query_cache", None)
        if cache is not None:
            cache.close()
        memory.conn.close()


def test_dense_native_vec_working_selection_not_json_fallback(tmp_path, monkeypatch):
    """Native sqlite-vec selection is covered SEPARATELY from the JSON fallback.

    The functional test above seeds memory_embeddings, which is exactly what
    the compatibility fallback reads, so a broken native query could fall
    through to the fallback and still pass there. Here the vec_working table
    is populated with the same backfill the diagnose repair uses, the JSON
    fallback is trapped, and recall under the opt-in must score the
    consolidated row from the native table alone.
    """
    pytest.importorskip("sqlite_vec")
    beam = BeamMemory(session_id="s-979", db_path=tmp_path / "native.db")
    if not beam_module._wm_vec_available(beam.conn):
        pytest.skip("sqlite-vec vec_working table unavailable")
    query_vec = _unit(11)
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
    beam.conn.execute(
        "INSERT INTO working_memory "
        "(id, content, source, timestamp, importance, session_id, scope) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        ("archived-native", "zulu yankee archive note", "fact", now, 0.7, "s-979", "session"),
    )
    beam.conn.execute(
        "UPDATE working_memory SET consolidated_at = ? WHERE id = 'archived-native'", (now,)
    )
    beam.conn.execute(
        "INSERT INTO memory_embeddings (memory_id, embedding_json, model) "
        "VALUES (?, ?, ?)",
        ("archived-native", json.dumps(query_vec.astype(np.float32).tolist()), "test-model"),
    )
    beam.conn.commit()
    report = beam_module.repair_vec_working(beam.conn)
    assert report.get("inserted", 0) >= 1, "backfill must put the row in vec_working"

    monkeypatch.setenv(ENV, "1")
    monkeypatch.setattr(beam_module._embeddings, "available", lambda: True)
    monkeypatch.setattr(beam_module._embeddings, "embed_query", lambda _q: query_vec)
    fallback_calls: list = []
    real_fallback = beam_module._wm_vec_search_fallback

    def spy(*args, **kwargs):
        fallback_calls.append(args)
        return real_fallback(*args, **kwargs)

    monkeypatch.setattr(beam_module, "_wm_vec_search_fallback", spy)

    results = beam.recall("zulu yankee", top_k=5)
    native = [r for r in results if r.get("id") == "archived-native"]
    assert native, "the consolidated row was not recalled via native vec_working"
    assert float(native[0].get("dense_score") or 0.0) > 0.0
    assert not fallback_calls, (
        "native vec_working selection must not consult the JSON fallback"
    )


@pytest.mark.parametrize("opt_in", [False, True])
def test_polyphonic_dense_voice_follows_the_switch(tmp_path, monkeypatch, opt_in):
    beam = BeamMemory(session_id="s-979", db_path=tmp_path / "m.db")
    query_vec = _unit(11)
    _seed_consolidated_row(beam, query_vec)
    monkeypatch.setattr(beam_module._embeddings, "available", lambda: True)
    monkeypatch.setattr(beam_module._embeddings, "embed_query", lambda _q: query_vec)
    monkeypatch.setenv("MNEMOSYNE_POLYPHONIC_RECALL", "1")
    if opt_in:
        monkeypatch.setenv(ENV, "1")
    else:
        monkeypatch.delenv(ENV, raising=False)

    results = beam.recall("zulu yankee", top_k=5)
    ids = {r.get("id") for r in results}
    assert ("archived" in ids) is opt_in


# --- single-instance toggle sequences (CodeRabbit thread on #1387, dplush
# review): each state runs a REAL recall through ONE live BeamMemory, so the
# sequence also proves no predicate or cache state sticks to the instance and
# that un-setting restores the default pool.

def _seed_dense_pair(beam: BeamMemory, query_vec: np.ndarray) -> None:
    """One consolidated row with lexical overlap + one fresh control row.

    The consolidated row ("archived-lexical") is the opt-in target: it can
    surface lexically, so the dense_score is the observable. The fresh row
    ("fresh") is inside the default pool at every step and guards against a
    change that simply breaks the whole dense arm.
    """
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
    for mid, content, consolidated in (
        ("archived-lexical", "zulu yankee archiving notes", True),
        ("fresh", "zulu yankee current note", False),
    ):
        beam.conn.execute(
            "INSERT INTO working_memory "
            "(id, content, source, timestamp, importance, session_id, scope) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (mid, content, "fact", now, 0.7, "s-979", "session"),
        )
        if consolidated:
            beam.conn.execute(
                "UPDATE working_memory SET consolidated_at = ? WHERE id = ?", (now, mid)
            )
        beam.conn.execute(
            "INSERT INTO memory_embeddings (memory_id, embedding_json, model) "
            "VALUES (?, ?, ?)",
            (mid, json.dumps(query_vec.astype(np.float32).tolist()), "test-model"),
        )
    beam.conn.commit()


def test_linear_toggle_sequence_on_one_instance(tmp_path, monkeypatch):
    beam = BeamMemory(session_id="s-979", db_path=tmp_path / "seq-linear.db")
    query_vec = _unit(11)
    _seed_dense_pair(beam, query_vec)
    monkeypatch.setattr(beam_module._embeddings, "available", lambda: True)
    monkeypatch.setattr(beam_module._embeddings, "embed_query", lambda _q: query_vec)

    def dense_of(mid: str) -> float | None:
        for r in beam.recall("zulu yankee", top_k=5):
            if r.get("id") == mid:
                return float(r.get("dense_score") or 0.0)
        return None

    monkeypatch.delenv(ENV, raising=False)
    assert dense_of("archived-lexical") in (0.0, None)
    fresh = dense_of("fresh")
    assert fresh is not None and fresh > 0.0

    monkeypatch.setenv(ENV, "1")
    archived = dense_of("archived-lexical")
    assert archived is not None and archived > 0.0
    fresh = dense_of("fresh")
    assert fresh is not None and fresh > 0.0

    monkeypatch.delenv(ENV, raising=False)
    assert dense_of("archived-lexical") in (0.0, None), (
        "un-setting must restore the default pool on the SAME instance"
    )
    fresh = dense_of("fresh")
    assert fresh is not None and fresh > 0.0


def test_native_toggle_sequence_on_one_instance(tmp_path, monkeypatch):
    pytest.importorskip("sqlite_vec")
    beam = BeamMemory(session_id="s-979", db_path=tmp_path / "seq-native.db")
    if not beam_module._wm_vec_available(beam.conn):
        pytest.skip("sqlite-vec vec_working table unavailable")
    query_vec = _unit(11)
    _seed_dense_pair(beam, query_vec)
    report = beam_module.repair_vec_working(beam.conn)
    assert report.get("inserted", 0) >= 2, "both rows must land in vec_working"
    monkeypatch.setattr(beam_module._embeddings, "available", lambda: True)
    monkeypatch.setattr(beam_module._embeddings, "embed_query", lambda _q: query_vec)
    fallback_calls: list = []
    real_fallback = beam_module._wm_vec_search_fallback

    def spy(*args, **kwargs):
        fallback_calls.append(args)
        return real_fallback(*args, **kwargs)

    monkeypatch.setattr(beam_module, "_wm_vec_search_fallback", spy)

    def dense_of(mid: str) -> float | None:
        for r in beam.recall("zulu yankee", top_k=5):
            if r.get("id") == mid:
                return float(r.get("dense_score") or 0.0)
        return None

    monkeypatch.delenv(ENV, raising=False)
    assert dense_of("archived-lexical") in (0.0, None)
    monkeypatch.setenv(ENV, "1")
    got = dense_of("archived-lexical")
    assert got is not None and got > 0.0, (
        "native vec_working must score the row once opted in"
    )
    monkeypatch.delenv(ENV, raising=False)
    assert dense_of("archived-lexical") in (0.0, None)
    assert not fallback_calls, (
        "the sequence must stay on the native path, not drift to the JSON fallback"
    )


def test_polyphonic_toggle_sequence_on_one_instance(tmp_path, monkeypatch):
    beam = BeamMemory(session_id="s-979", db_path=tmp_path / "seq-poly.db")
    query_vec = _unit(11)
    # "archived" here has NO lexical overlap: presence in the voice-fused
    # result set is the observable, not a dense_score blend.
    _seed_consolidated_row(beam, query_vec)
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
    beam.conn.execute(
        "INSERT INTO working_memory "
        "(id, content, source, timestamp, importance, session_id, scope) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        ("fresh", "zulu yankee current note", "fact", now, 0.7, "s-979", "session"),
    )
    beam.conn.execute(
        "INSERT INTO memory_embeddings (memory_id, embedding_json, model) "
        "VALUES (?, ?, ?)",
        ("fresh", json.dumps(query_vec.astype(np.float32).tolist()), "test-model"),
    )
    beam.conn.commit()
    monkeypatch.setattr(beam_module._embeddings, "available", lambda: True)
    monkeypatch.setattr(beam_module._embeddings, "embed_query", lambda _q: query_vec)
    monkeypatch.setenv("MNEMOSYNE_POLYPHONIC_RECALL", "1")

    def recalled(mid: str) -> bool:
        return mid in {r.get("id") for r in beam.recall("zulu yankee", top_k=10)}

    monkeypatch.delenv(ENV, raising=False)
    assert not recalled("archived")
    assert recalled("fresh")
    monkeypatch.setenv(ENV, "1")
    assert recalled("archived"), "the dense voice must reach the consolidated original"
    assert recalled("fresh")
    monkeypatch.delenv(ENV, raising=False)
    assert not recalled("archived"), (
        "un-setting must close the archive again on the SAME instance"
    )


def _seed_filtered_consolidated_row(
    memory, row_id, timestamp, *, source="decision", session="current", scope="session", cosine=1.0
):
    query, orthogonal = np.eye(2, beam_module.EMBEDDING_DIM, dtype=np.float32)
    embedding = cosine * query + np.sqrt(1 - cosine**2) * orthogonal
    content = f"copper telescope calibration record {row_id}"
    memory.conn.execute(
        "INSERT INTO working_memory "
        "(id, content, source, timestamp, session_id, scope, consolidated_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        (row_id, content, source, timestamp, session, scope, timestamp),
    )
    memory.conn.execute(
        "INSERT INTO memory_embeddings (memory_id, embedding_json, model) VALUES (?, ?, 'test-model')",
        (row_id, json.dumps(embedding.tolist())),
    )


def _filter_recall(memory, monkeypatch, route, row_count):
    query_vec = np.eye(1, beam_module.EMBEDDING_DIM, dtype=np.float32)[0]
    monkeypatch.setenv(ENV, "1")
    monkeypatch.setenv("MNEMOSYNE_POLYPHONIC_RECALL", "1" if route == "polyphonic" else "0")
    monkeypatch.setenv("MNEMOSYNE_VOICE_VECTOR", "1")
    monkeypatch.setattr(beam_module._embeddings, "available", lambda: True)
    monkeypatch.setattr(beam_module._embeddings, "embed_query", lambda _query: query_vec)

    fell_back = False
    real_fallback = beam_module._wm_vec_search_fallback

    def observe_fallback(*args, **kwargs):
        nonlocal fell_back
        fell_back = True
        return real_fallback(*args, **kwargs)

    monkeypatch.setattr(beam_module, "_wm_vec_search_fallback", observe_fallback)
    if route == "native":
        pytest.importorskip("sqlite_vec")
        if not beam_module._wm_vec_available(memory.conn):
            pytest.skip("sqlite-vec vec_working table unavailable")
        assert beam_module.repair_vec_working(memory.conn)["inserted"] == row_count

    def recall(top_k=20, cross_session=False, **filters):
        nonlocal fell_back
        fell_back = False
        rows = memory.recall(
            "copper telescope calibration", top_k=top_k, _cross_session=cross_session,
            _track_recall=False, **filters,
        )
        assert fell_back is (route == "json")
        if route == "polyphonic":
            return {row["id"]: bool(row.get("voice_scores", {}).get("vector")) for row in rows}
        return {row["id"]: (row.get("dense_score") or 0) > 0 for row in rows}

    return recall


@pytest.mark.parametrize("route", ["json", "native", "polyphonic"])
def test_opt_in_preserves_dense_recall_filters(tmp_path, monkeypatch, route):
    memory = BeamMemory(session_id="current", db_path=tmp_path / "filtered.db")
    day = "2026-09-10"
    midday = f"{day}T12:00:00+00:00"
    window = {"from_date": day, "to_date": day}
    eligible_decisions = {"day-start", "day-end", "global"}

    try:
        _seed_filtered_consolidated_row(memory, "day-start", f"{day}T00:00:00+00:00")
        _seed_filtered_consolidated_row(memory, "day-end", f"{day}T23:59:59.999+00:00")
        _seed_filtered_consolidated_row(memory, "global", midday, session="other", scope="global")
        _seed_filtered_consolidated_row(memory, "foreign-local", midday, session="other")
        _seed_filtered_consolidated_row(memory, "before", "2026-09-09T12:00:00+00:00")
        _seed_filtered_consolidated_row(memory, "after", "2026-09-11T12:00:00+00:00")
        _seed_filtered_consolidated_row(memory, "different-source", midday, source="manual")
        _seed_filtered_consolidated_row(memory, "raw", midday, source="conversation")
        _seed_filtered_consolidated_row(memory, "honcho", midday, source="honcho_message")
        memory.conn.commit()
        recall = _filter_recall(memory, monkeypatch, route, 9)

        undated = recall()
        assert undated["before"] and undated["after"]
        dated = recall(**window)
        assert not {"before", "after", "foreign-local"} & dated.keys()
        assert {row_id for row_id, dense in dated.items() if dense} == (
            eligible_decisions | {"different-source"}
        )
        cross_session = recall(cross_session=True, **window)
        assert cross_session["foreign-local"]
        assert not {"before", "after"} & cross_session.keys()

        assert recall(source="decision", **window) == dict.fromkeys(eligible_decisions, True)
        assert recall(topic="decision", **window) == dict.fromkeys(eligible_decisions, True)
        assert recall(source="conversation", **window) == {"raw": True}
        assert recall(topic="honcho_message", **window) == {"honcho": True}
    finally:
        memory.conn.close()


@pytest.mark.parametrize("route", ["json", "native", "polyphonic"])
def test_opt_in_filters_before_dense_candidate_cutoff(tmp_path, monkeypatch, route):
    memory = BeamMemory(session_id="current", db_path=tmp_path / "cutoff.db")
    day = "2026-09-10"
    midday = f"{day}T12:00:00+00:00"
    window = {"from_date": day, "to_date": day}
    distractors_per_filter = 64

    try:
        _seed_filtered_consolidated_row(memory, "eligible", midday, cosine=0.8)
        # Each group exceeds the dense candidate limit if admitted.
        for index in range(distractors_per_filter):
            _seed_filtered_consolidated_row(memory, f"before-{index}", "2026-09-09T12:00:00+00:00")
            _seed_filtered_consolidated_row(memory, f"foreign-{index}", midday, session="other")
        memory.conn.commit()
        recall = _filter_recall(memory, monkeypatch, route, 1 + 2 * distractors_per_filter)
        assert recall(top_k=1, **window) == {"eligible": True}

        for index in range(distractors_per_filter):
            _seed_filtered_consolidated_row(memory, f"other-source-{index}", midday, source="manual")
        memory.conn.commit()
        if route == "native":
            assert beam_module.repair_vec_working(memory.conn)["inserted"] == distractors_per_filter
        assert recall(top_k=1, source="decision", **window) == {"eligible": True}
        assert recall(top_k=1, topic="decision", **window) == {"eligible": True}
    finally:
        memory.conn.close()


def test_same_id_twin_does_not_shadow_working_dense_content(tmp_path, monkeypatch):
    """A working-row dense hit must hydrate the working row, not its twin.

    dplush #1387 repro: the same id can exist in both tiers with different
    content. Once the opt-in admits consolidated working rows to the dense
    pool, the working row is usually the ONLY dense evidence for such an id,
    yet the untyped hydration order checked episodic first and returned the
    sibling's text - content the score was never computed from. With the
    vector hit pinned to its producing tier, the result must carry the
    working row's content and tier label.

    The episodic twin must be VISIBLE (correct session_id/importance columns)
    and must carry its own, WEAKER native vector evidence. Two constraints
    make this mandatory: memory_embeddings is keyed by memory_id, so a
    shared row would score both tiers identically, and the JSON fallback
    reads the episodic tier first - an equal score never dislodges it
    (strict > in the dedup), so the working pin would never be exercised.
    Seeding vec_episodes gives the episodic tier an independent, lower
    score that the working numpy hit can strictly beat.
    """
    pytest.importorskip("sqlite_vec")
    beam = BeamMemory(session_id="s-979", db_path=tmp_path / "twin.db")
    if not beam_module._vec_available(beam.conn):
        pytest.skip("sqlite-vec vec_episodes table unavailable")
    query_vec = _unit(11)
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
    # Consolidated working row: dense-only match (no shared query tokens),
    # full-strength embedding in the memory_embeddings fallback store.
    beam.conn.execute(
        "INSERT INTO working_memory "
        "(id, content, source, timestamp, importance, session_id, scope) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        ("twin-row", "wug qlorf mboseo", "fact", now, 0.7, "s-979", "session"),
    )
    beam.conn.execute(
        "UPDATE working_memory SET consolidated_at = ? WHERE id = 'twin-row'", (now,)
    )
    beam.conn.execute(
        "INSERT INTO memory_embeddings (memory_id, embedding_json, model) "
        "VALUES (?, ?, ?)",
        ("twin-row", json.dumps(query_vec.astype(np.float32).tolist()), "test-model"),
    )
    # Visible episodic twin with DIFFERENT content and no lexical overlap
    # with the query, so it cannot be the source of the dense evidence.
    # Column order: session_id then importance (CodeRabbit #1387 - a swapped
    # seed made the twin invisible and let the test pass on the fallback
    # to the working row without ever exercising the producing-tier pin).
    beam.conn.execute(
        "INSERT INTO episodic_memory "
        "(id, content, source, timestamp, session_id, importance, scope) "
        "VALUES (?, ?, 'user', ?, 's-979', 0.5, 'session')",
        ("twin-row", "episodic decoy note", now),
    )
    # Independent, weaker episodic vector evidence: cosine 0.8 to the query
    # (sim 0.9 - above EM_VEC_ADMIT, strictly below the working hit's 1.0),
    # stored in the native table the episodic voice scans first.
    twin_rowid = beam.conn.execute(
        "SELECT rowid FROM episodic_memory WHERE id = 'twin-row'"
    ).fetchone()[0]
    weaker = 0.8 * query_vec + 0.6 * _unit(14)
    weaker = weaker / np.linalg.norm(weaker)
    beam_module._vec_insert(beam.conn, int(twin_rowid), weaker.astype(np.float32).tolist())
    beam.conn.commit()

    monkeypatch.setenv(ENV, "1")
    monkeypatch.setenv("MNEMOSYNE_POLYPHONIC_RECALL", "1")
    monkeypatch.setattr(beam_module._embeddings, "available", lambda: True)
    monkeypatch.setattr(beam_module._embeddings, "embed_query", lambda _q: query_vec)

    results = beam.recall("zulu yankee", top_k=5)
    hits = [r for r in results if r.get("id") == "twin-row"]
    assert len(hits) == 1, "the two tiers must fuse into one result for a shared id"
    assert hits[0]["tier"] == "working", (
        "the shared-id hit must be pinned to the tier whose embedding "
        "produced the dense evidence, before any content claim"
    )
    assert hits[0]["content"] == "wug qlorf mboseo", (
        "a working-row dense score must not return the episodic twin's text"
    )

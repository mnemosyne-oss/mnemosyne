"""Regression tests for working-memory semantic admission in hybrid recall (#1500).

Verifies that strong semantic paraphrases in working memory qualify without
requiring lexical overlap first, while preserving:
- zero-result abstention on unrelated queries below both thresholds,
- exact-term lexical matching with or without embeddings,
- hybrid ranking order (exact + semantic > partial lexical + semantic > paraphrase),
- all scope, validity, lifecycle, source, and literal-flag eligibility filters,
- safe rejection of malformed, mismatched, zero-norm, and non-finite vectors.
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

from mnemosyne.core import beam as beam_module
from mnemosyne.core.beam import (
    BeamMemory,
    _lexical_relevance,
    _recall_tokens,
    _wm_sem_gate,
    _wm_vec_search,
)
from mnemosyne.core.recall_diagnostics import (
    get_recall_diagnostics,
    reset_recall_diagnostics,
)
from mnemosyne.core.verbatim_ledger import (
    CAPTURE_KEY,
    CaptureProof,
    ExclusionSnapshot,
    _Generation,
    content_hash,
)


BICYCLE_FACT = "Fahrräder dürfen im Innenhof abgestellt werden."
PARAPHRASE_QUERY = "Wo kann ich mein Rad parken?"
UNRELATED_QUERY = "Wie spät ist der nächste Zug nach Hamburg?"


def _unit_axis(axis: int = 0, dim: int | None = None) -> np.ndarray:
    width = dim or beam_module.EMBEDDING_DIM
    vec = np.zeros(width, dtype=np.float32)
    vec[axis] = 1.0
    return vec


def _vec_with_cosine(cos_sim: float, dim: int | None = None) -> np.ndarray:
    """Return a unit vector whose cosine similarity with axis 0 equals *cos_sim*."""
    width = dim or beam_module.EMBEDDING_DIM
    vec = np.zeros(width, dtype=np.float32)
    clamped = max(-1.0, min(1.0, float(cos_sim)))
    vec[0] = clamped
    vec[1] = math.sqrt(max(0.0, 1.0 - clamped * clamped))
    return vec


def _insert_wm(
    memory: BeamMemory,
    mem_id: str,
    content: str,
    *,
    importance: float = 0.5,
    source: str = "fact",
    scope: str = "session",
    session_id: str | None = None,
    timestamp: str | None = None,
    veracity: str = "stated",
    memory_type: str = "fact",
    channel_id: str | None = None,
    author_id: str | None = None,
    author_type: str | None = None,
) -> None:
    ts = timestamp or datetime.now(timezone.utc).replace(tzinfo=None).isoformat()
    memory.conn.execute(
        """
        INSERT INTO working_memory (
            id, session_id, content, source, timestamp, importance, recall_count,
            scope, veracity, memory_type, channel_id, author_id, author_type
        )
        VALUES (?, ?, ?, ?, ?, ?, 0, ?, ?, ?, ?, ?, ?)
        """,
        (
            mem_id,
            session_id if session_id is not None else memory.session_id,
            content,
            source,
            ts,
            importance,
            scope,
            veracity,
            memory_type,
            channel_id,
            author_id,
            author_type,
        ),
    )


def _setup_mock_query_vec(monkeypatch, vec_by_query):
    monkeypatch.setattr(beam_module._embeddings, "available", lambda: True)
    if callable(vec_by_query):
        monkeypatch.setattr(beam_module._embeddings, "embed_query", vec_by_query)
    else:
        monkeypatch.setattr(
            beam_module._embeddings, "embed_query", lambda _q: vec_by_query
        )


@pytest.fixture
def default_em_vec_admit(monkeypatch):
    """Pin EM_VEC_ADMIT to its default so shell overrides do not skew default tests."""
    monkeypatch.setattr(beam_module, "EM_VEC_ADMIT", 0.62)


@pytest.mark.parametrize("backend", ["int8", "float32", "bit", "json_fallback"])
def test_issue_1500_paraphrase_qualifies_by_default_and_unrelated_abstains(
    tmp_path: Path, monkeypatch, default_em_vec_admit, backend: str
):
    """Issue #1500: zero-lexical German paraphrase qualifies by default across all backends."""
    monkeypatch.delenv("MNEMOSYNE_WM_SEM_GATE", raising=False)
    monkeypatch.delenv("MNEMOSYNE_WM_VEC_WEIGHT", raising=False)
    monkeypatch.delenv("MNEMOSYNE_POLYPHONIC_RECALL", raising=False)

    # Confirm the issue's paraphrase truly has zero lexical overlap.
    tokens = _recall_tokens(PARAPHRASE_QUERY.lower())
    assert _lexical_relevance(tokens, BICYCLE_FACT, PARAPHRASE_QUERY.lower()) == 0.0

    if backend == "json_fallback":
        monkeypatch.setattr(beam_module, "_wm_vec_available", lambda _conn: False)
    else:
        pytest.importorskip("sqlite_vec")
        monkeypatch.setattr(beam_module, "VEC_TYPE", backend)

    memory = BeamMemory(session_id="issue-1500", db_path=tmp_path / f"{backend}.db")
    try:
        if backend != "json_fallback":
            if not beam_module._wm_vec_available(memory.conn):
                pytest.skip("sqlite-vec working table unavailable")
            assert (
                beam_module._effective_vec_type(memory.conn, "vec_working") == backend
            )

        # Use a fixed embedding vector with controlled cosine similarities:
        # paraphrase ~ 0.85 (well above default threshold), unrelated control ~ 0.25.
        target_vec = _unit_axis(0)
        paraphrase_vec = _vec_with_cosine(0.85)
        unrelated_vec = _vec_with_cosine(0.25)

        _insert_wm(memory, "bike-rule", BICYCLE_FACT, importance=0.5)
        beam_module._store_working_embedding(
            memory.conn, "bike-rule", target_vec.tolist()
        )
        memory.conn.commit()

        _setup_mock_query_vec(
            monkeypatch,
            lambda q: paraphrase_vec if q == PARAPHRASE_QUERY else unrelated_vec,
        )

        # Paraphrase with zero shared content words must qualify by default.
        hits = memory.recall(PARAPHRASE_QUERY, top_k=5, _track_recall=False)
        assert [h["id"] for h in hits] == ["bike-rule"]
        assert hits[0]["tier"] == "working"
        assert hits[0]["keyword_score"] == 0.0
        assert hits[0]["dense_score"] > 0.0

        # Raising vector weight smoothly boosts the admitted paraphrase's hybrid score.
        monkeypatch.setenv("MNEMOSYNE_WM_VEC_WEIGHT", "0.80")
        boosted_hits = memory.recall(PARAPHRASE_QUERY, top_k=5, _track_recall=False)
        assert [h["id"] for h in boosted_hits] == ["bike-rule"]
        assert boosted_hits[0]["score"] > hits[0]["score"]
        monkeypatch.delenv("MNEMOSYNE_WM_VEC_WEIGHT", raising=False)

        # Unrelated control below both lexical and semantic thresholds returns zero results.
        unrelated_hits = memory.recall(UNRELATED_QUERY, top_k=5, _track_recall=False)
        assert unrelated_hits == []

        # Explicitly disabling the semantic gate (0) restores lexical-only rejection.
        monkeypatch.setenv("MNEMOSYNE_WM_SEM_GATE", "0")
        assert memory.recall(PARAPHRASE_QUERY, top_k=5, _track_recall=False) == []
    finally:
        memory.conn.close()


def test_semantic_gate_default_matches_em_vec_admit_and_respects_boundaries(
    tmp_path: Path, monkeypatch
):
    """Default WM semantic threshold follows EM_VEC_ADMIT and enforces exact >= boundary."""
    monkeypatch.delenv("MNEMOSYNE_WM_SEM_GATE", raising=False)
    assert _wm_sem_gate() == pytest.approx(beam_module.EM_VEC_ADMIT)

    monkeypatch.setattr(beam_module, "EM_VEC_ADMIT", 0.72)
    assert _wm_sem_gate() == pytest.approx(0.72)

    monkeypatch.setattr(beam_module, "EM_VEC_ADMIT", 0.62)
    memory = BeamMemory(session_id="boundary", db_path=tmp_path / "boundary.db")
    try:
        _insert_wm(memory, "target", BICYCLE_FACT)
        memory.conn.commit()
        q_vec = _unit_axis(0)
        _setup_mock_query_vec(monkeypatch, q_vec)

        # Just below default 0.62 -> rejected.
        monkeypatch.setattr(
            beam_module,
            "_wm_vec_search",
            lambda _conn, _emb, **_kw: [{"id": "target", "sim": 0.6199}],
        )
        assert memory.recall(PARAPHRASE_QUERY, top_k=5, _track_recall=False) == []

        # Exactly at default 0.62 -> admitted (inclusive).
        monkeypatch.setattr(
            beam_module,
            "_wm_vec_search",
            lambda _conn, _emb, **_kw: [{"id": "target", "sim": 0.62}],
        )
        hits = memory.recall(PARAPHRASE_QUERY, top_k=5, _track_recall=False)
        assert [h["id"] for h in hits] == ["target"]
        assert hits[0]["dense_score"] == pytest.approx(0.62, abs=1e-4)

        # Explicit env override raises threshold above 0.62.
        monkeypatch.setenv("MNEMOSYNE_WM_SEM_GATE", "0.80")
        assert memory.recall(PARAPHRASE_QUERY, top_k=5, _track_recall=False) == []

        monkeypatch.setattr(
            beam_module,
            "_wm_vec_search",
            lambda _conn, _emb, **_kw: [{"id": "target", "sim": 0.80}],
        )
        hits_override = memory.recall(PARAPHRASE_QUERY, top_k=5, _track_recall=False)
        assert [h["id"] for h in hits_override] == ["target"]

        # Negative cosine similarity never qualifies.
        monkeypatch.delenv("MNEMOSYNE_WM_SEM_GATE", raising=False)
        monkeypatch.setattr(
            beam_module,
            "_wm_vec_search",
            lambda _conn, _emb, **_kw: [{"id": "target", "sim": -0.95}],
        )
        assert memory.recall(PARAPHRASE_QUERY, top_k=5, _track_recall=False) == []
    finally:
        memory.conn.close()


def test_lexical_keyword_match_still_works_without_embeddings_or_with_low_cosine(
    tmp_path: Path, monkeypatch, default_em_vec_admit
):
    """Exact-term lexical matches still qualify when embeddings are absent or orthogonal."""
    monkeypatch.delenv("MNEMOSYNE_WM_SEM_GATE", raising=False)
    memory = BeamMemory(session_id="lexical-ok", db_path=tmp_path / "lexical.db")
    try:
        _insert_wm(memory, "bike-rule", BICYCLE_FACT)
        memory.conn.commit()

        # Without embeddings.
        monkeypatch.setattr(beam_module._embeddings, "available", lambda: False)
        hits_no_emb = memory.recall("Fahrräder Innenhof", top_k=5, _track_recall=False)
        assert [h["id"] for h in hits_no_emb] == ["bike-rule"]

        # With embeddings returning orthogonal (0.0) similarity.
        _setup_mock_query_vec(monkeypatch, _unit_axis(0))
        monkeypatch.setattr(
            beam_module,
            "_wm_vec_search",
            lambda _conn, _emb, **_kw: [{"id": "bike-rule", "sim": 0.0}],
        )
        hits_low_vec = memory.recall("Fahrräder Innenhof", top_k=5, _track_recall=False)
        assert [h["id"] for h in hits_low_vec] == ["bike-rule"]
        assert hits_low_vec[0]["keyword_score"] > 0.0
    finally:
        memory.conn.close()


def test_hybrid_ranking_preserves_exact_term_and_partial_lexical_ordering(
    tmp_path: Path, monkeypatch, default_em_vec_admit
):
    """Exact-term > partial-lexical+semantic > stronger paraphrase > weaker paraphrase."""
    monkeypatch.delenv("MNEMOSYNE_WM_SEM_GATE", raising=False)
    monkeypatch.delenv("MNEMOSYNE_WM_VEC_WEIGHT", raising=False)
    memory = BeamMemory(session_id="hybrid-rank", db_path=tmp_path / "rank.db")
    try:
        # 3-token query: "rad", "parken", "garage" (min_relevance = 0.50).
        query = "Rad parken Garage"
        _insert_wm(
            memory,
            "exact-hit",
            "Man kann das Rad in der Garage parken.",
            importance=0.5,
        )
        _insert_wm(
            memory,
            "partial-fts-hit",
            "Abstellplatz in der Garage verfügbar.",
            importance=0.5,
        )
        _insert_wm(memory, "strong-paraphrase", BICYCLE_FACT, importance=0.5)
        _insert_wm(
            memory,
            "weaker-paraphrase",
            "Zweiräder stehen im Hof hinter dem Tor.",
            importance=0.5,
        )
        memory.conn.commit()

        # Verify partial-fts-hit shares 1/3 tokens (< 0.50 min_relevance) while paraphrases share 0.
        q_tokens = _recall_tokens(query.lower())
        assert (
            0.0
            < _lexical_relevance(
                q_tokens, "Abstellplatz in der Garage verfügbar.", query.lower()
            )
            < 0.5
        )
        assert _lexical_relevance(q_tokens, BICYCLE_FACT, query.lower()) == 0.0

        _setup_mock_query_vec(monkeypatch, _unit_axis(0))
        monkeypatch.setattr(
            beam_module,
            "_wm_vec_search",
            lambda _conn, _emb, **_kw: [
                {"id": "exact-hit", "sim": 0.85},
                {"id": "partial-fts-hit", "sim": 0.85},
                {"id": "strong-paraphrase", "sim": 0.85},
                {"id": "weaker-paraphrase", "sim": 0.65},
            ],
        )

        hits = memory.recall(query, top_k=10, _track_recall=False)
        assert [h["id"] for h in hits] == [
            "exact-hit",
            "partial-fts-hit",
            "strong-paraphrase",
            "weaker-paraphrase",
        ]
        by_id = {h["id"]: h for h in hits}
        # Partial FTS hit admitted via semantic gate keeps its partial lexical signal
        # rather than having relevance zeroed out because it was in wm_ranks.
        assert by_id["partial-fts-hit"]["keyword_score"] == pytest.approx(
            1 / 3, abs=1e-3
        )
        assert by_id["partial-fts-hit"]["score"] > by_id["strong-paraphrase"]["score"]
        assert by_id["strong-paraphrase"]["score"] > by_id["weaker-paraphrase"]["score"]
    finally:
        memory.conn.close()


def test_ineligible_rows_remain_blocked_even_at_cosine_one(
    tmp_path: Path, monkeypatch, default_em_vec_admit
):
    """Scope, expiry, supersession, invalidation, deletion, consolidation, dialog, and filters hold."""
    monkeypatch.delenv("MNEMOSYNE_WM_SEM_GATE", raising=False)
    monkeypatch.setattr(beam_module, "_wm_vec_available", lambda _conn: False)
    memory = BeamMemory(session_id="sess-owner", db_path=tmp_path / "elig.db")
    try:
        query_vec = _unit_axis(0)
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        old_ts = (now - timedelta(days=30)).isoformat()
        recent_ts = now.isoformat()

        # One eligible row that should be the sole survivor.
        _insert_wm(
            memory,
            "eligible",
            BICYCLE_FACT,
            source="fact",
            scope="session",
            session_id="sess-owner",
            timestamp=recent_ts,
            veracity="stated",
            memory_type="fact",
        )
        # Ineligible rows covering every filter/lifecycle axis, ALL with cosine == 1.0.
        _insert_wm(
            memory,
            "foreign-sess",
            BICYCLE_FACT,
            session_id="sess-other",
            scope="session",
        )
        _insert_wm(memory, "expired", BICYCLE_FACT)
        _insert_wm(memory, "superseded", BICYCLE_FACT)
        _insert_wm(memory, "to-invalidate", BICYCLE_FACT)
        _insert_wm(memory, "to-forget", BICYCLE_FACT)
        _insert_wm(memory, "consolidated", BICYCLE_FACT)
        _insert_wm(memory, "dialog-conv", BICYCLE_FACT, source="conversation")
        _insert_wm(memory, "dialog-honcho", BICYCLE_FACT, source="honcho_message")
        _insert_wm(memory, "self-echo", BICYCLE_FACT, source="conversation")
        _insert_wm(
            memory,
            "wrong-veracity",
            BICYCLE_FACT,
            veracity="inferred",
            timestamp=recent_ts,
        )
        _insert_wm(
            memory,
            "wrong-type",
            BICYCLE_FACT,
            memory_type="preference",
            timestamp=recent_ts,
        )
        _insert_wm(memory, "too-old", BICYCLE_FACT, timestamp=old_ts)

        all_ids = [
            "eligible",
            "foreign-sess",
            "expired",
            "superseded",
            "to-invalidate",
            "to-forget",
            "consolidated",
            "dialog-conv",
            "dialog-honcho",
            "self-echo",
            "wrong-veracity",
            "wrong-type",
            "too-old",
        ]
        for mid in all_ids:
            beam_module._store_working_embedding(memory.conn, mid, query_vec.tolist())

        memory.conn.execute(
            "UPDATE working_memory SET valid_until = '2000-01-01T00:00:00' WHERE id = 'expired'"
        )
        memory.conn.execute(
            "UPDATE working_memory SET superseded_by = 'eligible' WHERE id = 'superseded'"
        )
        memory.conn.execute(
            "UPDATE working_memory SET consolidated_at = ? WHERE id = 'consolidated'",
            (recent_ts,),
        )
        memory.conn.commit()

        assert memory.invalidate("to-invalidate") is True
        assert memory.forget_working("to-forget") is True
        echo_nonce = "fresh-capture-self-echo"
        memory.conn.execute(
            "UPDATE working_memory SET metadata_json = ? WHERE id = 'self-echo'",
            (json.dumps({CAPTURE_KEY: echo_nonce}),),
        )
        memory.conn.commit()
        proof = CaptureProof(
            "self-echo",
            "sess-owner",
            content_hash(BICYCLE_FACT),
            content_hash(BICYCLE_FACT),
            echo_nonce,
        )

        _setup_mock_query_vec(monkeypatch, query_vec)
        hits = memory.recall(
            PARAPHRASE_QUERY,
            top_k=20,
            veracity="stated",
            memory_type="fact",
            from_date=(now - timedelta(days=1)).strftime("%Y-%m-%d"),
            exclude_captures=ExclusionSnapshot(_Generation(), (proof,)),
            _track_recall=False,
        )
        assert [h["id"] for h in hits] == ["eligible"]

        # With explicit source="conversation", self-echo capture is still excluded
        # while the non-captured dialog row qualifies.
        conv_hits = memory.recall(
            PARAPHRASE_QUERY,
            top_k=20,
            source="conversation",
            exclude_captures=ExclusionSnapshot(_Generation(), (proof,)),
            _track_recall=False,
        )
        assert [h["id"] for h in conv_hits] == ["dialog-conv"]
    finally:
        memory.conn.close()


def test_malformed_vectors_and_blank_queries_never_admit_or_crash(
    tmp_path: Path, monkeypatch, default_em_vec_admit
):
    """Dimension mismatch, zero-norm, NaN/Inf embeddings, and blank queries fail closed."""
    monkeypatch.delenv("MNEMOSYNE_WM_SEM_GATE", raising=False)
    monkeypatch.setattr(beam_module, "_wm_vec_available", lambda _conn: False)
    memory = BeamMemory(session_id="edge-vec", db_path=tmp_path / "edge.db")
    try:
        good_vec = _unit_axis(0)
        _insert_wm(memory, "valid-target", BICYCLE_FACT)
        beam_module._store_working_embedding(
            memory.conn, "valid-target", good_vec.tolist()
        )

        bad_payloads = {
            "bad-json": "{corrupt",
            "wrong-dim": json.dumps([1.0, 0.0]),
            "nested-2d": json.dumps([[1.0] + [0.0] * (beam_module.EMBEDDING_DIM - 1)]),
            "zero-norm": json.dumps([0.0] * beam_module.EMBEDDING_DIM),
            "nan-row": json.dumps(
                [float("nan")] + [0.0] * (beam_module.EMBEDDING_DIM - 1)
            ),
            "inf-row": json.dumps(
                [float("inf")] + [0.0] * (beam_module.EMBEDDING_DIM - 1)
            ),
        }
        for bad_id, payload in bad_payloads.items():
            _insert_wm(memory, bad_id, f"Unrelated row {bad_id}")
            memory.conn.execute(
                "INSERT INTO memory_embeddings (memory_id, embedding_json, model) VALUES (?, ?, ?)",
                (bad_id, payload, "test"),
            )
        memory.conn.commit()

        # Valid query vector admits only valid-target; corrupt/NaN/Inf rows do not poison sort.
        _setup_mock_query_vec(monkeypatch, good_vec)
        hits = memory.recall(PARAPHRASE_QUERY, top_k=10, _track_recall=False)
        assert [h["id"] for h in hits] == ["valid-target"]

        # Direct _wm_vec_search with a plain Python list query vector works on fallback too.
        list_hits = _wm_vec_search(memory.conn, good_vec.tolist(), k=5)
        assert [h["id"] for h in list_hits] == ["valid-target"]

        # Malformed query embeddings fail closed without crashing.
        bad_queries = [
            np.zeros(beam_module.EMBEDDING_DIM, dtype=np.float32),
            np.array(
                [float("nan")] + [0.0] * (beam_module.EMBEDDING_DIM - 1),
                dtype=np.float32,
            ),
            np.array(
                [float("inf")] + [0.0] * (beam_module.EMBEDDING_DIM - 1),
                dtype=np.float32,
            ),
            np.array(
                [1.0, 0.0, 0.0], dtype=np.float32
            ),  # dimension mismatch with all rows
            np.array([], dtype=np.float32),  # empty
        ]
        for bad_q in bad_queries:
            _setup_mock_query_vec(monkeypatch, bad_q)
            assert memory.recall(PARAPHRASE_QUERY, top_k=10, _track_recall=False) == []

        # Blank / whitespace-only queries never admit via semantic gate.
        _setup_mock_query_vec(monkeypatch, good_vec)
        assert memory.recall("", top_k=10, _track_recall=False) == []
        assert memory.recall("   \t\n  ", top_k=10, _track_recall=False) == []

        # Non-finite mocked vector scores never bypass the semantic gate.
        for non_finite in (float("nan"), float("inf"), float("-inf")):
            monkeypatch.setattr(
                beam_module,
                "_wm_vec_search",
                lambda _conn, _emb, _nf=non_finite, **_kw: [
                    {"id": "valid-target", "sim": _nf}
                ],
            )
            assert memory.recall(PARAPHRASE_QUERY, top_k=10, _track_recall=False) == []
    finally:
        memory.conn.close()


def test_literal_flag_collision_still_rejected_with_cosine_one(
    tmp_path: Path, monkeypatch, default_em_vec_admit
):
    """Literal CLI flag invariant still blocks bare-component rows despite cosine == 1.0."""
    monkeypatch.delenv("MNEMOSYNE_WM_SEM_GATE", raising=False)
    monkeypatch.setattr(beam_module, "_wm_vec_available", lambda _conn: False)
    memory = BeamMemory(session_id="flag-guard", db_path=tmp_path / "flag.db")
    try:
        q_vec = _unit_axis(0)
        _insert_wm(memory, "bare-collision", "The force field calibration is complete.")
        _insert_wm(memory, "exact-flag", "Deploy with --force only after review.")
        beam_module._store_working_embedding(
            memory.conn, "bare-collision", q_vec.tolist()
        )
        beam_module._store_working_embedding(memory.conn, "exact-flag", q_vec.tolist())
        memory.conn.commit()

        _setup_mock_query_vec(monkeypatch, q_vec)
        hits = memory.recall("--force", top_k=5, _track_recall=False)
        assert [h["id"] for h in hits] == ["exact-flag"]
    finally:
        memory.conn.close()


def test_semantically_admitted_wm_row_records_wm_vec_diagnostics_and_explain(
    tmp_path: Path, monkeypatch, default_em_vec_admit
):
    """Semantically admitted WM rows attribute to wm_vec in diagnostics and explain."""
    monkeypatch.delenv("MNEMOSYNE_WM_SEM_GATE", raising=False)
    monkeypatch.setattr(beam_module, "_wm_vec_available", lambda _conn: False)
    reset_recall_diagnostics()
    memory = BeamMemory(session_id="diag-wm-vec", db_path=tmp_path / "diag.db")
    try:
        q_vec = _unit_axis(0)
        _insert_wm(memory, "bike-rule", BICYCLE_FACT)
        beam_module._store_working_embedding(memory.conn, "bike-rule", q_vec.tolist())
        memory.conn.commit()

        _setup_mock_query_vec(monkeypatch, q_vec)
        payload = memory.recall(PARAPHRASE_QUERY, top_k=5, explain=True)
        assert [h["id"] for h in payload["results"]] == ["bike-rule"]
        snap = get_recall_diagnostics()
        assert snap["by_tier"]["wm_vec"]["total_hits"] == 1
        assert snap["by_tier"]["wm_fts"]["total_hits"] == 0
        assert snap["totals"]["calls_using_wm_fallback"] == 0
        candidates = payload["explain"]["candidates"]
        assert len(candidates) == 1
        assert candidates[0]["source_path"] == "wm_vec"
    finally:
        reset_recall_diagnostics()
        memory.conn.close()


def test_explicit_sem_gate_guards_partial_fts_blank_query_and_non_finite_sim(
    tmp_path: Path, monkeypatch
):
    """Even with MNEMOSYNE_WM_SEM_GATE explicitly set, edge cases remain sound."""
    monkeypatch.setenv("MNEMOSYNE_WM_SEM_GATE", "0.62")
    monkeypatch.setattr(beam_module, "_wm_vec_available", lambda _conn: False)
    memory = BeamMemory(
        session_id="explicit-edge", db_path=tmp_path / "explicit_edge.db"
    )
    try:
        q_vec = _unit_axis(0)
        _insert_wm(memory, "target", "Abstellplatz in der Garage verfügbar.")
        beam_module._store_working_embedding(memory.conn, "target", q_vec.tolist())
        memory.conn.commit()
        _setup_mock_query_vec(monkeypatch, q_vec)

        # Blank / whitespace-only query must abstain even with semantic gate active.
        assert memory.recall("   ", top_k=5, _track_recall=False) == []

        # Non-finite +inf vector similarity must not satisfy gate_sim >= sem_gate.
        monkeypatch.setattr(
            beam_module,
            "_wm_vec_search",
            lambda _conn, _emb, **_kw: [{"id": "target", "sim": float("inf")}],
        )
        assert memory.recall(PARAPHRASE_QUERY, top_k=5, _track_recall=False) == []

        # Partial FTS hit admitted via semantic gate preserves its partial lexical score.
        monkeypatch.setattr(
            beam_module,
            "_wm_vec_search",
            lambda _conn, _emb, **_kw: [{"id": "target", "sim": 0.85}],
        )
        hits = memory.recall("Rad parken Garage", top_k=5, _track_recall=False)
        assert [h["id"] for h in hits] == ["target"]
        assert hits[0]["keyword_score"] == pytest.approx(1 / 3, abs=1e-3)
    finally:
        memory.conn.close()


def test_wm_vec_search_sqlite_rejects_non_finite_and_mismatched_queries(
    tmp_path: Path, monkeypatch, default_em_vec_admit
):
    """sqlite-vec working-memory search handles NaN/Inf/zero/empty/mismatched query vectors."""
    pytest.importorskip("sqlite_vec")
    monkeypatch.delenv("MNEMOSYNE_WM_SEM_GATE", raising=False)
    memory = BeamMemory(session_id="sqlite-edge", db_path=tmp_path / "sqlite_edge.db")
    try:
        if not beam_module._wm_vec_available(memory.conn):
            pytest.skip("sqlite-vec working table unavailable")
        good_vec = _unit_axis(0)
        _insert_wm(memory, "target", BICYCLE_FACT)
        beam_module._store_working_embedding(memory.conn, "target", good_vec.tolist())
        memory.conn.commit()

        bad_queries = [
            np.zeros(beam_module.EMBEDDING_DIM, dtype=np.float32),
            np.array(
                [float("nan")] + [0.0] * (beam_module.EMBEDDING_DIM - 1),
                dtype=np.float32,
            ),
            np.array(
                [float("inf")] + [0.0] * (beam_module.EMBEDDING_DIM - 1),
                dtype=np.float32,
            ),
            np.array(
                [float("-inf")] + [0.0] * (beam_module.EMBEDDING_DIM - 1),
                dtype=np.float32,
            ),
            np.array([1.0, 0.0], dtype=np.float32),
            np.array([], dtype=np.float32),
            np.ones((1, beam_module.EMBEDDING_DIM), dtype=np.float32),
        ]
        where_sql = "wm.superseded_by IS NULL"
        for bad_q in bad_queries:
            assert (
                beam_module._wm_vec_search_sqlite(
                    memory.conn,
                    bad_q,
                    k=5,
                    where_sql=where_sql,
                    verify_gate_cosine=True,
                )
                == []
            )

        direct_hits = beam_module._wm_vec_search_sqlite(
            memory.conn,
            good_vec,
            k=5,
            where_sql=where_sql,
            verify_gate_cosine=True,
        )
        assert [h["id"] for h in direct_hits] == ["target"]

        fallback_calls = 0

        def _forbid_fallback(*_args, **_kwargs):
            nonlocal fallback_calls
            fallback_calls += 1
            raise AssertionError("_wm_vec_search_fallback must not be called")

        monkeypatch.setattr(beam_module, "_wm_vec_search_fallback", _forbid_fallback)
        _setup_mock_query_vec(monkeypatch, good_vec)
        hits = memory.recall(PARAPHRASE_QUERY, top_k=5, _track_recall=False)
        assert fallback_calls == 0
        assert [h["id"] for h in hits] == ["target"]
    finally:
        memory.conn.close()

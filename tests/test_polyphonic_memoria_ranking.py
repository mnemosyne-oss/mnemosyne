"""Regression tests for MEMORIA gating and RRF fusion in polyphonic recall (#1299).

Pre-fix:
- Linear recall gated ``memoria_retrieve()`` behind ``_lexical_relevance_for_query >= 0.35``
  and let it compete with other candidates within ``top_k``.
- Polyphonic recall skipped the relevance check and unconditionally inserted the
  MEMORIA entry at slot 0 with a hardcoded score of 0.95 after ``top_k`` slicing,
  producing ``top_k + 1`` results led by an unrelated fact (for example a unit-hint
  match like ``gamma_ms: 5ms`` for a Zephyr query).

Post-fix:
- Both recall paths share ``BeamMemory._retrieve_gated_memoria`` (>= 0.35 lexical
  relevance floor).
- On the polyphonic path, admitted MEMORIA entries participate in
  ``PolyphonicRecallEngine._combine_voices`` as a ranked ``"memoria"`` voice
  (``1 / (60 + rank)``), pass through the same veracity multiplier (``inferred``)
  and ``top_k`` truncation, and recall-count attribution runs only for working
  and episodic rows that survive the final ``top_k`` cut.
"""

from __future__ import annotations

import numpy as np
import pytest

import mnemosyne.core.beam as bm


def _unit(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 0 else vec


def _vec_for_topic(text: str) -> np.ndarray:
    """Deterministic embeddings separating Zephyr/parking rows from unrelated rows."""
    low = text.lower()
    vec = np.zeros(384, dtype=np.float32)
    if "zephyr" in low or "park" in low or "garage" in low:
        vec[:192] = 1.0
    elif "gamma" in low:
        vec[192:] = 1.0
    else:
        vec[:128] = 1.0
        vec[128:256] = 0.5
    return _unit(vec)


@pytest.fixture
def poly_beam(tmp_path, monkeypatch):
    monkeypatch.setattr(bm._embeddings, "available", lambda: True)
    monkeypatch.setattr(bm._embeddings, "embed_query", _vec_for_topic)
    monkeypatch.setattr(
        bm._embeddings,
        "embed",
        lambda texts: np.stack([_vec_for_topic(t) for t in texts]),
    )
    monkeypatch.setenv("MNEMOSYNE_POLYPHONIC_RECALL", "1")
    monkeypatch.delenv("MNEMOSYNE_VERACITY_MULTIPLIER", raising=False)
    for voice in ("VECTOR", "TEMPORAL", "GRAPH", "FACT"):
        monkeypatch.delenv(f"MNEMOSYNE_VOICE_{voice}", raising=False)
    beam = bm.BeamMemory(session_id="memoria-poly", db_path=tmp_path / "memory.db")
    try:
        yield beam
    finally:
        beam.conn.close()


def _recall_counts(beam: bm.BeamMemory) -> dict[str, int]:
    return dict(
        beam.conn.execute(
            "SELECT id, recall_count FROM working_memory WHERE recall_count > 0"
        ).fetchall()
    )


def test_repro_unrelated_stub_memoria_is_dropped_at_top_k_1(poly_beam, monkeypatch):
    """Exact #1299 repro: unrelated MEMORIA fact must not appear or exceed top_k."""
    park_id = poly_beam.remember(
        "I parked on level 3 of the airport garage", source="user"
    )
    monkeypatch.setattr(
        poly_beam,
        "memoria_retrieve",
        lambda query, top_k: {"source": "facts", "context": "unit price: 5 kg"},
    )

    results = poly_beam.recall("where did I park", top_k=1)

    assert len(results) == 1
    assert results[0]["id"] == park_id
    assert results[0]["tier"] == "working"
    assert _recall_counts(poly_beam) == {park_id: 1}


@pytest.mark.parametrize("polyphonic", ["0", "1"], ids=["linear", "polyphonic"])
def test_real_sql_unrelated_same_unit_fact_is_excluded(poly_beam, monkeypatch, polyphonic):
    """Real Beam + MEMORIA SQL negative control: same-unit ms hint with zero lexical overlap."""
    monkeypatch.setenv("MNEMOSYNE_POLYPHONIC_RECALL", polyphonic)
    query = "What is the response time of Zephyr?"
    gamma_id = poly_beam.remember("gamma_ms is 5ms in staging.", source="user")
    zephyr_id = poly_beam.remember(
        "Zephyr response time was recorded during the benchmark.", source="user"
    )

    # Confirm the real MEMORIA SQL path actually triggers on the ms unit hint.
    raw_memoria = poly_beam.memoria_retrieve(query, top_k=3)
    assert raw_memoria["source"] == "memoria_facts"
    assert "gamma_ms" in raw_memoria["context"]
    assert raw_memoria["facts"][0]["source_memory_id"] == gamma_id

    results = poly_beam.recall(query, top_k=1)

    assert len(results) == 1
    assert results[0]["id"] == zephyr_id
    assert results[0]["tier"] == "working"
    assert all(r["tier"] != "memoria" for r in results)
    assert _recall_counts(poly_beam) == {zephyr_id: 1}


def test_real_sql_positive_same_unit_fact_participates_in_rrf_and_honors_top_k(poly_beam):
    """Real Beam + MEMORIA SQL positive control: relevant fact enters via RRF voice."""
    query = "What is the response time of Zephyr?"
    poly_beam.remember("gamma_ms is 5ms in staging.", source="user")
    zephyr_id = poly_beam.remember(
        "Zephyr response time is 42ms after cache tuning.",
        source="user",
        veracity="stated",
    )

    raw_memoria = poly_beam.memoria_retrieve(query, top_k=3)
    assert raw_memoria["source"] == "memoria_facts"
    assert "zephyr" in raw_memoria["context"].lower()

    # With room in top_k, both the real memory and the RRF-ranked MEMORIA entry appear.
    results = poly_beam.recall(query, top_k=5)
    assert len(results) <= 5
    memoria_rows = [r for r in results if r["tier"] == "memoria"]
    assert len(memoria_rows) == 1
    memoria_row = memoria_rows[0]
    expected_rrf = 1.0 / 61.0
    assert memoria_row["voice_scores"] == {"memoria": pytest.approx(expected_rrf)}
    assert memoria_row["score"] == pytest.approx(expected_rrf * bm.INFERRED_WEIGHT)
    assert memoria_row["score"] < 0.05  # RRF scale, never hardcoded 0.95 or linear 0.6
    # Corroborated stated memory outranks the single-voice inferred MEMORIA entry.
    assert results[0]["id"] == zephyr_id
    assert _recall_counts(poly_beam) == {
        r["id"]: 1 for r in results if r["tier"] == "working"
    }

    # With top_k=1, output never exceeds top_k and the higher-scoring memory wins.
    top1 = poly_beam.recall(query, top_k=1)
    assert len(top1) == 1
    assert top1[0]["id"] == zephyr_id


def test_top_k_1_competition_higher_scoring_memory_wins(poly_beam, monkeypatch):
    """At top_k=1 with vector-only voice, a stated/unknown rank-1 memory beats inferred MEMORIA."""
    for voice in ("TEMPORAL", "GRAPH", "FACT"):
        monkeypatch.setenv(f"MNEMOSYNE_VOICE_{voice}", "0")
    query = "What is the response time of Zephyr?"
    zephyr_id = poly_beam.remember(
        "Zephyr response time is 42ms after cache tuning.",
        source="user",
        veracity="stated",
    )

    results = poly_beam.recall(query, top_k=1)

    assert len(results) == 1
    assert results[0]["id"] == zephyr_id
    assert results[0]["tier"] == "working"
    assert _recall_counts(poly_beam) == {zephyr_id: 1}


def test_top_k_1_competition_relevant_memoria_beats_lower_scoring_memory_and_withholds_credit(
    poly_beam, monkeypatch
):
    """When relevant MEMORIA outranks a lower-veracity single-voice memory, the displaced
    memory is omitted from top_k=1 and receives zero recall credit."""
    for voice in ("TEMPORAL", "GRAPH", "FACT"):
        monkeypatch.setenv(f"MNEMOSYNE_VOICE_{voice}", "0")
    query = "What is the response time of Zephyr?"
    zephyr_id = poly_beam.remember(
        "Zephyr response time is 42ms after cache tuning.",
        source="import",
        veracity="imported",
    )

    top1 = poly_beam.recall(query, top_k=1)

    assert len(top1) == 1
    assert top1[0]["tier"] == "memoria"
    assert top1[0]["voice_scores"] == {"memoria": pytest.approx(1.0 / 61.0)}
    assert top1[0]["score"] == pytest.approx((1.0 / 61.0) * bm.INFERRED_WEIGHT)
    # Displaced working memory must NOT be credited with a recall.
    assert _recall_counts(poly_beam) == {}

    # With top_k=2 both fit, MEMORIA leads imported single-voice row, and the row gets credited.
    top2 = poly_beam.recall(query, top_k=2)
    assert [r["tier"] for r in top2] == ["memoria", "working"]
    assert top2[1]["id"] == zephyr_id
    assert _recall_counts(poly_beam) == {zephyr_id: 1}


def test_relevant_memoria_ranks_mid_list_and_respects_top_k_and_credit(tmp_path, monkeypatch):
    """Across many unknown-veracity memories, inferred MEMORIA (0.7/61) ranks below
    ranks 1..9 (0.8/61..0.8/69) and above rank 10+ (<= 0.8/70), never exceeds top_k,
    and credits only the working memories actually returned."""
    base = np.ones(384, dtype=np.float32)
    base /= np.linalg.norm(base)
    monkeypatch.setattr(bm._embeddings, "available", lambda: True)
    monkeypatch.setattr(bm._embeddings, "embed_query", lambda text: base)
    monkeypatch.setattr(
        bm._embeddings,
        "embed",
        lambda texts: np.stack([base for _ in texts]),
    )
    monkeypatch.setenv("MNEMOSYNE_POLYPHONIC_RECALL", "1")
    monkeypatch.delenv("MNEMOSYNE_VERACITY_MULTIPLIER", raising=False)
    for voice in ("TEMPORAL", "GRAPH", "FACT"):
        monkeypatch.setenv(f"MNEMOSYNE_VOICE_{voice}", "0")

    beam = bm.BeamMemory(session_id="memoria-rank", db_path=tmp_path / "rank.db")
    try:
        for i in range(15):
            beam.remember(
                f"zephyr entry{i} alpha{i} bravo{i} charlie{i} delta{i}",
                source="user",
                dedupe=False,
            )
        monkeypatch.setattr(
            beam,
            "memoria_retrieve",
            lambda query, top_k: {
                "source": "facts",
                "context": "zephyr response time: 42ms",
            },
        )

        results = beam.recall("What is the response time of Zephyr?", top_k=12)

        assert len(results) == 12
        memoria_positions = [i for i, r in enumerate(results) if r["tier"] == "memoria"]
        assert memoria_positions == [9]
        returned_working = {r["id"]: 1 for r in results if r["tier"] == "working"}
        assert len(returned_working) == 11
        assert _recall_counts(beam) == returned_working
    finally:
        beam.conn.close()


def test_veracity_multiplier_disabled_uses_raw_rrf_score_for_memoria(poly_beam, monkeypatch):
    """With MNEMOSYNE_VERACITY_MULTIPLIER=0, MEMORIA carries raw RRF 1/61."""
    monkeypatch.setenv("MNEMOSYNE_VERACITY_MULTIPLIER", "0")
    for voice in ("TEMPORAL", "GRAPH", "FACT"):
        monkeypatch.setenv(f"MNEMOSYNE_VOICE_{voice}", "0")
    query = "What is the response time of Zephyr?"
    poly_beam.remember(
        "Zephyr response time is 42ms after cache tuning.",
        source="user",
        veracity="stated",
    )

    results = poly_beam.recall(query, top_k=5)
    memoria_row = next(r for r in results if r["tier"] == "memoria")
    assert memoria_row["score"] == pytest.approx(1.0 / 61.0)
    assert memoria_row["voice_scores"] == {"memoria": pytest.approx(1.0 / 61.0)}


def test_top_k_zero_returns_empty_even_with_relevant_memoria(poly_beam):
    """top_k=0 must return empty results and zero credits even when MEMORIA matches."""
    query = "What is the response time of Zephyr?"
    poly_beam.remember(
        "Zephyr response time is 42ms after cache tuning.",
        source="user",
    )

    assert poly_beam.recall(query, top_k=0) == []
    assert _recall_counts(poly_beam) == {}


def test_relevant_memoria_survives_when_all_other_voices_are_disabled(poly_beam, monkeypatch):
    """When only the gated MEMORIA voice matches, it survives scope/hydration and returns."""
    for voice in ("VECTOR", "TEMPORAL", "GRAPH", "FACT"):
        monkeypatch.setenv(f"MNEMOSYNE_VOICE_{voice}", "0")
    query = "What is the response time of Zephyr?"
    poly_beam.remember(
        "Zephyr response time is 42ms after cache tuning.",
        source="user",
    )

    results = poly_beam.recall(query, top_k=1)

    assert len(results) == 1
    assert results[0]["tier"] == "memoria"
    assert results[0]["id"] == "memoria_memoria_facts"
    assert results[0]["voice_scores"] == {"memoria": pytest.approx(1.0 / 61.0)}
    assert results[0]["score"] == pytest.approx((1.0 / 61.0) * bm.INFERRED_WEIGHT)
    assert _recall_counts(poly_beam) == {}


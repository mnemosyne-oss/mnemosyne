"""End-to-end absolute cosine floor: producer -> row -> prefetch gate.

The RRF rank rescale (PR #1386) makes the prefetch topic gate blind to
absolute relevance: a vector-only row at rank 2 carries a signal of ~0.98
however unrelated it is. The fix carries the raw dense cosine from the
vector voice onto every polyphonic row (``vector_cosine``) and floors the
vector voice at the gate on the same KIND of absolute standard the episodic
ANN voice already applies (``EM_VEC_ADMIT``). These tests exercise the real
producer wiring, not stubs:

- a store run with ``MNEMOSYNE_POLYPHONIC_RECALL=1`` and no sqlite-vec
  extension (so the numpy/JSON paths of the vector voice execute), proving
  the carry lands on recall rows and the gate admits the relevant fact and
  rejects the unrelated one through ``render_bank_source``;
- the episodic sqlite-vec admission floor (``EM_VEC_ADMIT``) exercised at
  the voice level on a real vec store, pinning that injected rows are held
  to at least the same absolute cosine the ANN path already demands.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

import mnemosyne.core.beam as bm
from mnemosyne.core.prefetch import PrefetchProfile, render_bank_source

DIM = 64


def _vec(cos: float, sin: float) -> list[float]:
    v = [0.0] * DIM
    v[0] = cos
    v[1] = sin
    return v


def _unit(cos: float, sin: float) -> np.ndarray:
    return np.asarray(_vec(cos, sin), dtype=np.float32)


QUERY_UNIT = _unit(1.0, 0.0)  # cosine against (cos, sin, 0..) is exactly cos


@pytest.fixture
def temp_db(tmp_path):
    return tmp_path / "floor.db"


@pytest.fixture
def fake_embeddings(monkeypatch):
    """Deterministic embedder: every write gets the query vector, the test
    then pins exact per-row vectors via memory_embeddings."""
    monkeypatch.setattr(bm._embeddings, "available", lambda: True)
    monkeypatch.setattr(bm._embeddings, "embed",
                        lambda texts: [QUERY_UNIT.copy() for _ in texts])
    monkeypatch.setattr(bm._embeddings, "embed_query",
                        lambda text: QUERY_UNIT.copy())
    monkeypatch.setattr("mnemosyne.core.local_llm.llm_available", lambda: False)


def _pin_embedding(beam, memory_id, cos):
    sin = math.sqrt(max(0.0, 1.0 - cos * cos))
    beam.conn.execute(
        "UPDATE memory_embeddings SET embedding_json=? WHERE memory_id=?",
        (json.dumps(_vec(cos, sin)), memory_id),
    )
    beam.conn.commit()


def test_recall_rows_carry_vector_cosine_and_gate_floors_it(
    temp_db, monkeypatch, fake_embeddings
):
    """Public path (no sqlite-vec): the numpy WM/EM paths run, rows carry
    their raw cosine, and render_bank_source admits the 0.75 row while the
    rank-1 0.30 row is dropped by the absolute floor."""
    monkeypatch.setenv("MNEMOSYNE_POLYPHONIC_RECALL", "1")
    monkeypatch.delenv("MNEMOSYNE_PREFETCH_MIN_VECTOR_COSINE", raising=False)
    monkeypatch.delenv("MNEMOSYNE_RRF_NORM_K", raising=False)

    beam = bm.BeamMemory(session_id="floor-e2e", db_path=temp_db)
    good = beam.remember(
        "Kegeling presses were rebuilt in 2026-05", source="fact",
        importance=0.6,
    )
    bad = beam.remember(
        "Kitchen tiles were re grouted in the beige pantry", source="fact",
        importance=0.6,
    )
    _pin_embedding(beam, good, 0.75)
    _pin_embedding(beam, bad, 0.30)

    results = beam.recall("presses rebuilt timeline", top_k=10)
    by_id = {r.get("id") or r.get("memory_id"): r for r in results}
    assert good in by_id and bad in by_id, f"rows lost: {list(by_id)}"
    # Producer contract: the raw cosine reaches the row on both tiers.
    assert by_id[good]["vector_cosine"] == pytest.approx(0.75, abs=1e-5)
    assert by_id[bad]["vector_cosine"] == pytest.approx(0.30, abs=1e-5)
    # Polyphonic engine ran (voice_scores keyed by voice names).
    assert set(by_id[good]["voice_scores"]) & {"vector", "graph", "fact", "temporal"}

    block = render_bank_source(
        beam, "presses rebuilt timeline", "floor-e2e",
        PrefetchProfile(name="floor-e2e"),
    )
    assert "Kegeling presses" in block
    assert "Kitchen tiles" not in block

    # Operator override: a lowered floor admits the 0.30 row again.
    monkeypatch.setenv("MNEMOSYNE_PREFETCH_MIN_VECTOR_COSINE", "0.25")
    block_loose = render_bank_source(
        beam, "presses rebuilt timeline", "floor-e2e",
        PrefetchProfile(name="floor-e2e"),
    )
    assert "Kitchen tiles" in block_loose


def test_episodic_ann_admission_floor_matches_the_gate_standard(
    temp_db, monkeypatch, fake_embeddings
):
    """The episodic sqlite-vec voice drops candidates below EM_VEC_ADMIT
    before fusion, so ANN-shaped rows reach the gate already at or above the
    default floor standard; the gate must not starve them. (Numpy-fallback
    rows below the floor are the case the gate floor catches -- covered by
    the store test above.)"""
    sqlite_vec = pytest.importorskip("sqlite_vec")

    beam = bm.BeamMemory(session_id="floor-ann", db_path=temp_db)
    conn = beam.conn
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)
    conn.execute("DROP TABLE IF EXISTS vec_episodes")
    conn.execute(
        "CREATE VIRTUAL TABLE vec_episodes USING vec0(embedding float[64])"
    )
    conn.execute("PRAGMA user_version = 0")
    conn.commit()
    assert bm._classify_vec_store_regime(conn, "vec_episodes") in (
        "legacy", "pure",
    )

    monkeypatch.delenv("MNEMOSYNE_VOICE_VECTOR", raising=False)
    from mnemosyne.core.polyphonic_recall import PolyphonicRecallEngine

    admitted_id = None
    rejected_id = None
    for label, cos in (
        ("the valve manifold was pressure tested", 0.70),
        ("a random shopping list for Tuesday", 0.40),
    ):
        monkeypatch.setattr(
            bm._embeddings, "embed", lambda texts, c=cos: [_unit(c, math.sqrt(1 - c * c)) for _ in texts]
        )
        mid = beam.consolidate_to_episodic(label, [], source="selected")
        if cos >= bm.EM_VEC_ADMIT:
            admitted_id = mid
        else:
            rejected_id = mid

    engine = PolyphonicRecallEngine(db_path=beam.db_path, conn=conn)
    voice = engine._vector_voice(QUERY_UNIT)
    hits = {r.memory_id: r for r in voice}
    assert admitted_id in hits, "at/above-floor episodic rows must survive admission"
    assert rejected_id not in hits, "below-floor episodic rows must not be admitted"
    assert hits[admitted_id].metadata["cosine_similarity"] == pytest.approx(
        0.70, abs=1e-5
    )
    # A voice-admitted row clears the gate's default floor standard by
    # construction: both standards default to 0.62, so the gate floor must
    # not drop it on top of the ANN admission.
    row_scores = {"vector": 1.0 / 61.0}
    from mnemosyne.core.prefetch import _prefetch_vector_cosine_ok

    row = {"voice_scores": row_scores, "vector_cosine": 0.70}
    assert _prefetch_vector_cosine_ok(row) is True
    row_low = {"voice_scores": row_scores, "vector_cosine": 0.61}
    assert _prefetch_vector_cosine_ok(row_low) is False

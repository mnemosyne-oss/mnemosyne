"""A large ``top_k`` must not cost recall its episodic vector candidates.

sqlite-vec rejects a KNN ``k`` above 4096. The episodic search asks for
``top_k * 3``, so every ``top_k`` from 1366 up hit that limit and recall went on
without any episodic vector candidate (#1576).
"""
import numpy as np
import pytest

import mnemosyne.core.beam as beam_module
from mnemosyne.core.beam import BeamMemory, _vec_search, _vec_search_with_blobs

QUERY = "why did the nightly backup fail"
# Shares no word with the query, so only the vector arm can find it.
TARGET = "volume mount missing after host reboot"


def _vector(axis):
    vector = np.zeros(beam_module.EMBEDDING_DIM, dtype=np.float32)
    vector[axis] = 1.0
    return vector


@pytest.fixture
def memory_with_target(tmp_path, monkeypatch):
    embeddings = beam_module._embeddings
    monkeypatch.setattr(embeddings, "available", lambda: True)
    monkeypatch.setattr(embeddings, "embed_query", lambda text: _vector(0))
    monkeypatch.setattr(
        embeddings, "embed", lambda texts: np.stack([_vector(0) for _ in texts])
    )
    beam = BeamMemory(session_id="knn-limit", db_path=tmp_path / "beam.db")
    if not beam_module._vec_available(beam.conn):
        pytest.skip("sqlite-vec not available")
    target_id = beam.consolidate_to_episodic(TARGET, [])
    return beam, target_id


@pytest.mark.parametrize("top_k", [1365, 1366, 5000])
def test_recall_keeps_episodic_vector_hit_at_large_top_k(memory_with_target, top_k):
    beam, target_id = memory_with_target

    results = beam.recall(QUERY, top_k=top_k)

    assert target_id in [result["id"] for result in results]


@pytest.mark.parametrize("search", [_vec_search, _vec_search_with_blobs])
def test_vec_search_caps_k_at_the_sqlite_vec_limit(memory_with_target, search):
    beam, _ = memory_with_target

    found = search(beam.conn, _vector(0).tolist(), k=4097)
    rows = found[0] if search is _vec_search_with_blobs else found

    assert len(rows) == 1

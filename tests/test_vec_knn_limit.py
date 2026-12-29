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


def _two_axis_vector(cos_theta):
    vector = np.zeros(beam_module.EMBEDDING_DIM, dtype=np.float32)
    vector[0] = cos_theta
    vector[1] = float(np.sqrt(max(0.0, 1.0 - cos_theta * cos_theta)))
    return vector


@pytest.mark.parametrize(
    ("filter_kwarg", "match_value", "other_value"),
    [
        ("veracity", "stated", "inferred"),
        ("memory_type", "instruction", "artifact"),
        ("source", "wanted", "other"),
    ],
)
def test_filtered_recall_finds_episodic_vector_hit_past_knn_limit(
    tmp_path, monkeypatch, filter_kwarg, match_value, other_value
):
    """21 closer ineligible neighbors must not hide a matching vector hit (#1590)."""
    near = _two_axis_vector(1.0)
    far = _two_axis_vector(0.9)
    vectors_by_text = {}
    embeddings = beam_module._embeddings
    monkeypatch.setattr(embeddings, "available", lambda: True)
    monkeypatch.setattr(embeddings, "embed_query", lambda text: near)
    monkeypatch.setattr(
        embeddings,
        "embed",
        lambda texts: np.stack([vectors_by_text.get(t, near) for t in texts]),
    )
    beam = BeamMemory(session_id="knn-filter", db_path=tmp_path / "beam.db")
    if not beam_module._vec_available(beam.conn):
        pytest.skip("sqlite-vec not available")

    def _insert(text, vector, value):
        vectors_by_text[text] = vector
        row_id = beam.consolidate_to_episodic(
            text,
            [],
            source=value if filter_kwarg == "source" else "consolidation",
            veracity=value if filter_kwarg == "veracity" else None,
        )
        if filter_kwarg == "memory_type":
            beam.conn.execute(
                "UPDATE episodic_memory SET memory_type = ? WHERE id = ?",
                (value, row_id),
            )
            beam.conn.commit()
        return row_id

    for i in range(21):
        _insert(f"filler cabinet hinge number {i}", near, other_value)
    target_id = _insert(TARGET, far, match_value)

    assert beam_module._classify_vec_store_regime(beam.conn, "vec_episodes") == "pure"
    seen_eligibility = []
    if beam_module._vec_supports_rowid_in():
        real_search = beam_module._vec_search_with_blobs
        target_attr = "_vec_search_with_blobs"
    else:
        real_search = beam_module._vec_legacy_scan_with_blobs
        target_attr = "_vec_legacy_scan_with_blobs"

    def _spy_search(conn, embedding, k=20, **kwargs):
        seen_eligibility.append(kwargs.get("eligibility_sql"))
        return real_search(conn, embedding, k=k, **kwargs)

    monkeypatch.setattr(beam_module, target_attr, _spy_search)

    results = beam.recall(
        QUERY,
        top_k=5,
        _track_recall=False,
        **{filter_kwarg: match_value},
    )
    assert seen_eligibility and all(sql for sql in seen_eligibility)
    assert [result["id"] for result in results] == [target_id]

    none_results = beam.recall(
        QUERY,
        top_k=5,
        _track_recall=False,
        **{filter_kwarg: "no-such-value"},
    )
    assert none_results == []


@pytest.mark.skipif(
    not beam_module._vec_supports_rowid_in(),
    reason="sqlite-vec rowid IN pre-filter requires SQLite >= 3.38.0",
)
def test_vec_search_with_blobs_forwards_eligibility_to_fallback(tmp_path, monkeypatch):
    """When the blob query fails, the _vec_search fallback must keep eligibility filters."""
    beam = BeamMemory(session_id="knn-fallback", db_path=tmp_path / "beam.db")
    if not beam_module._vec_available(beam.conn):
        pytest.skip("sqlite-vec not available")
    seen = {}

    def _fake_vec_search(conn, embedding, k=20, **kwargs):
        seen["k"] = k
        seen["eligibility_sql"] = kwargs.get("eligibility_sql")
        seen["eligibility_params"] = kwargs.get("eligibility_params")
        return [{"rowid": 42, "distance": 0.1}]

    import sqlite3

    real_execute = beam.conn.execute

    def _fail_blob_select(sql, *args, **kwargs):
        if isinstance(sql, str) and "SELECT rowid, distance, embedding FROM vec_episodes" in sql:
            raise sqlite3.OperationalError("simulated blob query failure")
        return real_execute(sql, *args, **kwargs)

    monkeypatch.setattr(beam_module, "_vec_search", _fake_vec_search)
    monkeypatch.setattr(beam.conn, "execute", _fail_blob_select)

    rows, q_blob = _vec_search_with_blobs(
        beam.conn,
        _vector(0).tolist(),
        k=7,
        eligibility_sql="veracity = ?",
        eligibility_params=("stated",),
    )
    assert q_blob is None
    assert rows == [{"rowid": 42, "distance": 0.1}]
    assert seen == {
        "k": 7,
        "eligibility_sql": "veracity = ?",
        "eligibility_params": ("stated",),
    }


def test_filtered_recall_uses_eligible_scan_without_sqlite_vtab_in(tmp_path, monkeypatch):
    """On SQLite < 3.38.0, filtered recall routes through the eligible scan instead of failing."""
    near = _two_axis_vector(1.0)
    far = _two_axis_vector(0.9)
    vectors_by_text = {}
    embeddings = beam_module._embeddings
    monkeypatch.setattr(embeddings, "available", lambda: True)
    monkeypatch.setattr(embeddings, "embed_query", lambda text: near)
    monkeypatch.setattr(
        embeddings,
        "embed",
        lambda texts: np.stack([vectors_by_text.get(t, near) for t in texts]),
    )
    beam = BeamMemory(session_id="knn-old-sqlite", db_path=tmp_path / "beam.db")
    if not beam_module._vec_available(beam.conn):
        pytest.skip("sqlite-vec not available")
    assert beam_module._classify_vec_store_regime(beam.conn, "vec_episodes") == "pure"

    for i in range(21):
        text = f"filler cabinet hinge number {i}"
        vectors_by_text[text] = near
        beam.consolidate_to_episodic(text, [], veracity="inferred")
    vectors_by_text[TARGET] = far
    target_id = beam.consolidate_to_episodic(TARGET, [], veracity="stated")

    monkeypatch.setattr(beam_module, "_vec_supports_rowid_in", lambda: False)
    scan_calls = []
    real_scan = beam_module._vec_legacy_scan_with_blobs

    def _spy_scan(conn, embedding, k=20, **kwargs):
        scan_calls.append(kwargs.get("eligibility_sql"))
        return real_scan(conn, embedding, k=k, **kwargs)

    monkeypatch.setattr(beam_module, "_vec_legacy_scan_with_blobs", _spy_scan)

    results = beam.recall(QUERY, top_k=5, _track_recall=False, veracity="stated")
    assert scan_calls and all(scan_calls)
    assert [result["id"] for result in results] == [target_id]

    import sqlite3

    with pytest.raises(sqlite3.OperationalError, match="3.38.0"):
        _vec_search(
            beam.conn,
            near.tolist(),
            k=5,
            eligibility_sql="veracity = ?",
            eligibility_params=("stated",),
        )


@pytest.mark.parametrize("search", [_vec_search, _vec_search_with_blobs])
@pytest.mark.parametrize("bad_sql", [None, "", "   "])
def test_vec_search_rejects_eligibility_params_without_sql(
    memory_with_target, search, bad_sql
):
    beam, _ = memory_with_target
    with pytest.raises(ValueError, match="eligibility_sql"):
        search(
            beam.conn,
            _vector(0).tolist(),
            k=5,
            eligibility_sql=bad_sql,
            eligibility_params=("stated",),
        )


@pytest.mark.skipif(
    not beam_module._vec_supports_rowid_in(),
    reason="sqlite-vec rowid IN pre-filter requires SQLite >= 3.38.0",
)
@pytest.mark.parametrize("search", [_vec_search, _vec_search_with_blobs])
@pytest.mark.parametrize("vec_type", ["int8", "float32", "bit"])
def test_vec_search_applies_eligibility_before_knn_limit(
    tmp_path, monkeypatch, search, vec_type
):
    """Both KNN helpers must filter before k across int8, float32, and bit."""
    monkeypatch.setattr(beam_module, "VEC_TYPE", vec_type)
    near = _two_axis_vector(1.0)
    far = _two_axis_vector(0.9)
    vectors_by_text = {}
    embeddings = beam_module._embeddings
    monkeypatch.setattr(embeddings, "available", lambda: True)
    monkeypatch.setattr(
        embeddings,
        "embed",
        lambda texts: np.stack([vectors_by_text.get(t, near) for t in texts]),
    )
    beam = BeamMemory(session_id="knn-filter-type", db_path=tmp_path / f"{vec_type}.db")
    if not beam_module._vec_available(beam.conn):
        pytest.skip("sqlite-vec not available")
    assert beam_module._vec_table_type_strict(beam.conn) == vec_type

    for i in range(21):
        text = f"filler cabinet hinge number {i}"
        vectors_by_text[text] = near
        beam.consolidate_to_episodic(text, [], veracity="inferred")
    vectors_by_text[TARGET] = far
    target_id = beam.consolidate_to_episodic(TARGET, [], veracity="stated")
    target_rowid = beam.conn.execute(
        "SELECT rowid FROM episodic_memory WHERE id = ?", (target_id,)
    ).fetchone()[0]

    found = search(
        beam.conn,
        near.tolist(),
        k=5,
        eligibility_sql="veracity = ?",
        eligibility_params=("stated",),
    )
    rows = found[0] if search is _vec_search_with_blobs else found
    assert [row["rowid"] for row in rows] == [target_rowid]
    if search is _vec_search_with_blobs:
        assert all(row.get("blob") is not None for row in rows)
        if vec_type in ("int8", "bit"):
            assert found[1] is not None
        else:
            assert found[1] is None


@pytest.mark.parametrize("search", [_vec_search, _vec_search_with_blobs])
def test_vec_search_caps_k_at_the_sqlite_vec_limit(memory_with_target, search):
    beam, _ = memory_with_target

    found = search(beam.conn, _vector(0).tolist(), k=4097)
    rows = found[0] if search is _vec_search_with_blobs else found

    assert len(rows) == 1

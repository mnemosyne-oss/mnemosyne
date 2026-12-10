"""Explicit recall: canonical arm scored on the beam's dense scale (opt-in).

Default off: the pinned broad merge is unchanged (see
test_explicit_recall_preserves_broad_canonical_merge). With
MNEMOSYNE_RECALL_CANONICAL_SEMANTIC=1 a canonical row carries the same dense
similarity the beam rows report, is admitted only when it is at least as close
to the query as the weakest beam hit, and is inserted without reordering the
beam. The fixtures use a deterministic offline embedder, so the tests need no
model and no network.
"""

from __future__ import annotations

import json
import re

import pytest

np = pytest.importorskip("numpy")

import mnemosyne_hermes as mh  # noqa: E402
from mnemosyne_hermes import (  # noqa: E402
    _CANONICAL_VECTOR_CACHE,
    MnemosyneMemoryProvider,
    _canonical_dense_rows,
    _merge_canonical_by_dense,
)

DIM = 64
SYNONYMS = {"automobile": "car", "vehicle": "car", "petrol": "fuel"}


def _tokens(text):
    return [SYNONYMS.get(t, t) for t in re.findall(r"[a-z0-9]+", text.lower())]


class FakeEmbedder:
    """Bag-of-words hashing embedder with a small synonym map; counts calls."""

    def __init__(self):
        self.embedded_texts = []
        self.fail = False
        # Scripted vectors for tests that need an exact cosine.
        self.fixed = {}
        # When set, documents embed as this text: a second backend that
        # places the same body somewhere else.
        self.doc_override = None

    def _vec(self, text):
        if text in self.fixed:
            return np.asarray(self.fixed[text], dtype=float)
        v = np.zeros(DIM)
        for t in _tokens(text):
            v[sum(ord(c) * (i + 1) for i, c in enumerate(t)) % DIM] += 1.0
        return v

    def embed_query(self, text):
        if self.fail:
            raise RuntimeError("embedder down")
        return self._vec(text)

    def embed(self, texts):
        if self.fail:
            raise RuntimeError("embedder down")
        self.embedded_texts.extend(texts)
        return np.vstack([self._vec(self.doc_override or t) for t in texts])

    def cos(self, a, b):
        va, vb = self._vec(a), self._vec(b)
        return float(va @ vb / ((np.linalg.norm(va) * np.linalg.norm(vb)) or 1.0))


class FakeBeam:
    def __init__(self, results):
        self.results = results

    def recall(self, *args, **kwargs):
        return list(self.results)


class FakeCanonicalStore:
    def __init__(self, rows):
        self.rows = rows

    def list(self, owner_id):
        return list(self.rows) if owner_id == "default" else []


@pytest.fixture
def emb(monkeypatch):
    import mnemosyne.core.embeddings as real

    fake = FakeEmbedder()
    monkeypatch.setattr(real, "embed", fake.embed)
    monkeypatch.setattr(real, "embed_query", fake.embed_query)
    _CANONICAL_VECTOR_CACHE.clear()
    monkeypatch.delenv("MNEMOSYNE_RECALL_CANONICAL_SEMANTIC", raising=False)
    yield fake
    _CANONICAL_VECTOR_CACHE.clear()


def _beam_row(emb, query, text, score):
    return {"content": text, "source": "fact", "score": score, "dense_score": emb.cos(query, text)}


def _provider(beam_rows, canonical_rows):
    p = MnemosyneMemoryProvider()
    p._beam = FakeBeam(beam_rows)
    p._beam.canonical = FakeCanonicalStore(canonical_rows)
    p._agent_context = "primary"
    return p


def _recall(p, query, limit=5):
    return json.loads(p.handle_tool_call("mnemosyne_recall", {"query": query, "limit": limit}))["results"]


QUERY = "Caldrin research lens"
UNRELATED = {"name": "geology", "category": "model:user", "body": "Caldrin catalogs basalt formations and coastal erosion."}


def test_default_path_keeps_the_absolute_canonical_score(emb):
    """Differential baseline: flag off, the unrelated canonical row wins by scale."""
    beam = [_beam_row(emb, QUERY, "Caldrin research lens notes on volcanic soil", 0.31)]
    results = _recall(_provider(beam, [UNRELATED]), QUERY)
    assert results[0]["canonical_name"] == "geology"
    assert results[0]["score"] >= 0.72


def test_flag_on_unrelated_canonical_row_does_not_outrank_a_closer_beam_hit(emb, monkeypatch):
    monkeypatch.setenv("MNEMOSYNE_RECALL_CANONICAL_SEMANTIC", "1")
    beam = [_beam_row(emb, QUERY, "Caldrin research lens notes on volcanic soil", 0.31)]
    results = _recall(_provider(beam, [UNRELATED]), QUERY)
    assert [r["content"] for r in results] == ["Caldrin research lens notes on volcanic soil"]


def test_flag_on_admits_a_paraphrase_canonical_row_the_lexical_arm_cannot_see(emb, monkeypatch):
    monkeypatch.setenv("MNEMOSYNE_RECALL_CANONICAL_SEMANTIC", "1")
    query = "Which automobile rule applies"
    weak = _beam_row(emb, query, "School timetable rule for form three", 0.2)
    rule = {"name": "car-rule", "category": "model:user", "body": "Prefer a car and keep the rule simple"}
    results = _recall(_provider([weak], [rule]), query)
    assert results[0]["canonical_name"] == "car-rule"
    assert results[0]["dense_score"] > weak["dense_score"]
    assert results[1]["content"] == weak["content"]


def test_merge_keeps_beam_order_and_never_compares_raw_scores():
    beam = [
        {"content": "a", "score": 0.40, "dense_score": 0.9},
        {"content": "b", "score": 0.30, "dense_score": 0.5},
        {"content": "c", "score": 0.20, "dense_score": 0.4},
    ]
    canon = [{"content": "x", "score": 0.97, "dense_score": 0.6, "canonical_name": "x"}]
    merged = _merge_canonical_by_dense(beam, canon)
    assert [r["content"] for r in merged] == ["a", "x", "b", "c"]
    assert merged[1]["score"] == 0.30  # takes its neighbour's score, not 0.97
    assert merged[0]["score"] >= merged[1]["score"] >= merged[2]["score"] >= merged[3]["score"]


def test_returns_none_without_a_dense_reference_so_the_old_merge_stays(emb, monkeypatch):
    monkeypatch.setenv("MNEMOSYNE_RECALL_CANONICAL_SEMANTIC", "1")
    store = FakeCanonicalStore([UNRELATED])
    assert _canonical_dense_rows(store, "default", QUERY, [{"content": "no dense", "score": 0.3}]) is None
    # handler falls back to the existing broad merge
    results = _recall(_provider([{"content": "no dense", "score": 0.3}], [UNRELATED]), QUERY)
    assert results[0]["canonical_name"] == "geology"


def test_embedder_failure_falls_back_and_never_raises(emb, monkeypatch):
    monkeypatch.setenv("MNEMOSYNE_RECALL_CANONICAL_SEMANTIC", "1")
    beam = [_beam_row(emb, QUERY, "Caldrin research lens notes", 0.31)]
    emb.fail = True
    store = FakeCanonicalStore([UNRELATED])
    assert _canonical_dense_rows(store, "default", QUERY, beam) is None
    assert _recall(_provider(beam, [UNRELATED]), QUERY)[0]["canonical_name"] == "geology"


def test_vectors_are_cached_per_body_and_refreshed_when_the_body_changes(emb):
    beam = [_beam_row(emb, QUERY, "Caldrin research lens notes", 0.31)]
    row = dict(UNRELATED)
    store = FakeCanonicalStore([row])
    _canonical_dense_rows(store, "default", QUERY, beam)
    _canonical_dense_rows(store, "default", QUERY, beam)
    assert emb.embedded_texts == [row["body"]]
    row["body"] = "Caldrin now studies glaciers."
    _canonical_dense_rows(store, "default", QUERY, beam)
    assert emb.embedded_texts == [UNRELATED["body"], "Caldrin now studies glaciers."]


def test_explain_reports_how_many_canonical_rows_were_admitted(emb, monkeypatch):
    monkeypatch.setenv("MNEMOSYNE_RECALL_CANONICAL_SEMANTIC", "1")
    query = "Which automobile rule applies"
    weak = _beam_row(emb, query, "School timetable rule for form three", 0.2)
    rule = {"name": "car-rule", "category": "model:user", "body": "Prefer a car and keep the rule simple"}
    p = _provider([weak], [rule])
    p._beam.recall = lambda *a, **k: {"results": [weak], "explain": {}}
    out = json.loads(p.handle_tool_call("mnemosyne_recall", {"query": query, "limit": 5, "explain": True}))
    assert out["explain"]["provider"]["canonical_dense_admitted"] == 1


# --- Review findings on PR 1472 (reproduced by a maintainer, 2026-12-08) ----


def _unit(*components):
    v = np.zeros(DIM)
    v[: len(components)] = components
    return v / np.linalg.norm(v)


def _scripted_pair(emb, query, body, cosine):
    """Script the query and one canonical body so their cosine is exact."""
    emb.fixed[query] = _unit(1.0, 0.0)
    emb.fixed[body] = _unit(cosine, (1.0 - cosine**2) ** 0.5)


def test_flag_on_keeps_a_lexical_only_core_hit_when_no_dense_score_is_comparable(emb, monkeypatch):
    """Finding 1: dense_score 0.0 on an unembedded beam row is a placeholder.

    An unrelated canonical row at cosine 0.10 must not replace the exact
    lexical hit, which reports no measured similarity.
    """
    monkeypatch.setenv("MNEMOSYNE_RECALL_CANONICAL_SEMANTIC", "1")
    query = "exact lexical phrase"
    hit = "exact lexical phrase appears here in plain words"
    unrelated = {"name": "geology", "category": "model:user", "body": "basalt formations and coastal erosion"}
    _scripted_pair(emb, query, unrelated["body"], 0.10)
    beam = [{"content": hit, "source": "fact", "score": 0.5, "dense_score": 0.0}]
    results = _recall(_provider(beam, [unrelated]), query, limit=1)
    assert [r["content"] for r in results] == [hit]


def test_lexical_only_hit_keeps_its_place_ahead_of_an_admitted_canonical_row(emb, monkeypatch):
    """Finding 1, mixed list: only measured beam rows can be displaced."""
    monkeypatch.setenv("MNEMOSYNE_RECALL_CANONICAL_SEMANTIC", "1")
    query = "exact lexical phrase"
    lexical = {"content": "exact lexical phrase in plain words", "source": "fact", "score": 0.6, "dense_score": 0.0}
    measured = {"content": "a weakly related note", "source": "fact", "score": 0.4, "dense_score": 0.2}
    close = {"name": "close", "category": "model:user", "body": "a closely related canonical summary"}
    _scripted_pair(emb, query, close["body"], 0.5)
    results = _recall(_provider([lexical, measured], [close]), query)
    assert [r["content"] for r in results] == [lexical["content"], close["body"], measured["content"]]


def test_merge_never_displaces_a_beam_row_without_a_measured_dense_score():
    beam = [
        {"content": "lexical", "score": 0.40, "dense_score": 0.0},
        {"content": "no key", "score": 0.35},
        {"content": "measured", "score": 0.30, "dense_score": 0.3},
    ]
    canon = [{"content": "x", "score": 0.97, "dense_score": 0.6, "canonical_name": "x"}]
    merged = _merge_canonical_by_dense(beam, canon)
    assert [r["content"] for r in merged] == ["lexical", "no key", "x", "measured"]


def test_cached_vectors_are_not_reused_after_the_embedding_backend_changes(emb, monkeypatch):
    """Finding 2: the cache is scoped to the effective embedding backend."""
    import mnemosyne.core.embeddings as real

    state = {"url": "http://backend-a.invalid/v1"}
    monkeypatch.setattr(real, "_is_api_model", lambda *_a, **_k: True)
    monkeypatch.setattr(real, "_effective_base_url", lambda: state["url"])
    beam = [_beam_row(emb, QUERY, "Caldrin notes on volcanic soil", 0.31)]
    close = {"name": "lens", "category": "model:user", "body": "Caldrin research lens catalogue"}
    store = FakeCanonicalStore([close])

    first = _canonical_dense_rows(store, "default", QUERY, beam)
    assert [r["canonical_name"] for r in first] == ["lens"]

    state["url"] = "http://backend-b.invalid/v1"
    emb.doc_override = "zzqx wvut"  # backend B places the same body far from the query
    second = _canonical_dense_rows(store, "default", QUERY, beam)
    assert second == []
    assert emb.embedded_texts == [close["body"], close["body"]]


def test_cached_vectors_are_not_reused_after_the_document_prefix_changes(emb, monkeypatch):
    """Finding 5: the document prefix is part of the vector's identity."""
    beam = [_beam_row(emb, QUERY, "Caldrin notes on volcanic soil", 0.31)]
    close = {"name": "lens", "category": "model:user", "body": "Caldrin research lens catalogue"}
    store = FakeCanonicalStore([close])
    _canonical_dense_rows(store, "default", QUERY, beam)
    _canonical_dense_rows(store, "default", QUERY, beam)
    assert emb.embedded_texts == [close["body"]]  # same prefix: reused

    monkeypatch.setenv("MNEMOSYNE_EMBEDDING_DOC_PREFIX", "passage: ")
    _canonical_dense_rows(store, "default", QUERY, beam)
    assert emb.embedded_texts == [close["body"], close["body"]]  # new prefix: re-embedded


def test_dense_merge_completes_when_canonical_rows_outnumber_the_cache(emb, monkeypatch):
    """Finding 3: the cap bounds what is kept, never what the current call needs."""
    monkeypatch.setattr(mh, "_CANONICAL_VECTOR_CACHE_MAX", 4)
    rows = [
        {"name": f"filler{i}", "category": "model:user", "body": f"filler entry {i} about basalt"}
        for i in range(6)
    ]
    rows.append({"name": "lens", "category": "model:user", "body": "Caldrin research lens catalogue"})
    beam = [_beam_row(emb, QUERY, "Caldrin notes on volcanic soil", 0.31)]
    store = FakeCanonicalStore(rows)

    first = _canonical_dense_rows(store, "default", QUERY, beam)
    assert first is not None
    assert [r["canonical_name"] for r in first][0] == "lens"
    assert len(_CANONICAL_VECTOR_CACHE) <= 4

    before = len(emb.embedded_texts)
    second = _canonical_dense_rows(store, "default", QUERY, beam)
    assert second is not None
    assert len(emb.embedded_texts) - before == len(rows) - 4  # only the overflow is embedded again


def test_cache_drops_vectors_of_bodies_that_are_gone(emb):
    beam = [_beam_row(emb, QUERY, "Caldrin notes on volcanic soil", 0.31)]
    row = {"name": "lens", "category": "model:user", "body": "Caldrin research lens catalogue"}
    store = FakeCanonicalStore([row])
    _canonical_dense_rows(store, "default", QUERY, beam)
    row["body"] = "Caldrin now studies glaciers"
    _canonical_dense_rows(store, "default", QUERY, beam)
    assert len(_CANONICAL_VECTOR_CACHE) == 1


SHORT = "Atlas deployment approved"
LONG = "Atlas deployment approved only after security review"


@pytest.mark.parametrize("canonical_rows", [[], [UNRELATED]], ids=["empty-store", "nothing-admitted"])
def test_flag_on_keeps_every_beam_result_when_no_canonical_row_is_admitted(emb, monkeypatch, canonical_rows):
    """Finding 4: an empty admission result leaves the beam list as it was."""
    monkeypatch.setenv("MNEMOSYNE_RECALL_CANONICAL_SEMANTIC", "1")
    query = "Atlas deployment approval"
    beam = [_beam_row(emb, query, SHORT, 0.40), _beam_row(emb, query, LONG, 0.30)]
    flag_on = _recall(_provider(list(beam), canonical_rows), query)
    monkeypatch.delenv("MNEMOSYNE_RECALL_CANONICAL_SEMANTIC")
    flag_off = _recall(_provider(list(beam), []), query)
    assert [r["content"] for r in flag_off] == [SHORT, LONG]
    assert [r["content"] for r in flag_on] == [SHORT, LONG]


def test_unmeasured_tail_row_keeps_its_slot_when_the_list_is_cut(emb, monkeypatch):
    """Finding 6: not being displaced in order is not enough, the cut to `limit` must spare it too."""
    monkeypatch.setenv("MNEMOSYNE_RECALL_CANONICAL_SEMANTIC", "1")
    query = "exact lexical phrase"
    measured = {"content": "a weakly related note", "source": "fact", "score": 0.4, "dense_score": 0.2}
    lexical = {"content": "exact lexical phrase in plain words", "source": "fact", "score": 0.3, "dense_score": 0.0}
    close = {"name": "close", "category": "model:user", "body": "a closely related canonical summary"}
    _scripted_pair(emb, query, close["body"], 0.5)
    results = _recall(_provider([measured, lexical], [close]), query, limit=2)
    assert [r["content"] for r in results] == [close["body"], lexical["content"]]


def test_unmeasured_row_that_extends_a_canonical_row_survives_deduplication(emb, monkeypatch):
    """Finding 8: deduplication runs before the cut, so it must not drop the longer unmeasured row.

    The conversation row holds the qualification ("only after security review") that the short
    canonical row lacks. Containment would call it a duplicate of the canonical row. A canonical row
    covering an ordinary row does not make a longer ordinary row redundant.
    """
    monkeypatch.setenv("MNEMOSYNE_RECALL_CANONICAL_SEMANTIC", "1")
    query = "release clearance"
    measured = {"content": "a weakly related note", "source": "fact", "score": 0.4, "dense_score": 0.2}
    extension = {
        "content": "Atlas deployment approved only after security review; release clearance pending",
        "source": "conversation", "score": 0.3, "dense_score": 0.0,
    }
    canon = {"name": "atlas", "category": "model:user", "body": "Atlas deployment approved"}
    _scripted_pair(emb, query, canon["body"], 0.5)
    results = _recall(_provider([measured, extension], [canon]), query, limit=2)
    assert [r["content"] for r in results] == [canon["body"], extension["content"]]
    wide = _recall(_provider([measured, extension], [canon]), query, limit=5)
    assert [r["content"] for r in wide] == [canon["body"], measured["content"], extension["content"]]


def test_near_duplicate_of_a_canonical_row_is_still_dropped(emb, monkeypatch):
    """The finding 8 fix must keep removing a true duplicate of an admitted canonical row."""
    monkeypatch.setenv("MNEMOSYNE_RECALL_CANONICAL_SEMANTIC", "1")
    query = "release clearance"
    measured = {"content": "a weakly related note", "source": "fact", "score": 0.4, "dense_score": 0.2}
    duplicate = {"content": "Atlas deployment approved", "source": "conversation", "score": 0.3, "dense_score": 0.0}
    canon = {"name": "atlas", "category": "model:user", "body": "Atlas deployment approved"}
    _scripted_pair(emb, query, canon["body"], 0.5)
    results = _recall(_provider([measured, duplicate], [canon]), query, limit=5)
    assert [r["content"] for r in results] == [canon["body"], measured["content"]]


@pytest.mark.parametrize(
    ("limit", "expected"),
    [(4, ["u1", "m1", "u2", "m2"]), (3, ["u1", "m1", "u2"]), (2, ["u1", "u2"]), (1, ["u1"]), (0, [])],
)
def test_truncation_gives_unmeasured_rows_their_slots_first(limit, expected):
    rows = [
        {"content": "u1", "dense_score": 0.0},
        {"content": "m1", "dense_score": 0.9},
        {"content": "u2"},
        {"content": "m2", "dense_score": 0.5},
        {"content": "m3", "dense_score": 0.4},
    ]
    assert [r["content"] for r in mh._truncate_keeping_unmeasured(rows, limit)] == expected


@pytest.mark.parametrize(
    ("vec_type", "dense_path"), [("bit", False), ("int8", True), ("float32", True)]
)
def test_bit_storage_scores_are_not_compared_with_cosines(emb, monkeypatch, vec_type, dense_path):
    """Finding 7: bit storage reports a Hamming proxy as dense_score, not a cosine.

    The comparison is only valid against genuine cosines, so with bit storage
    the existing merge runs. int8 and float32 rows are scored by exact blob
    cosine and keep the dense path.
    """
    import mnemosyne.core.beam as core_beam

    monkeypatch.setenv("MNEMOSYNE_RECALL_CANONICAL_SEMANTIC", "1")
    monkeypatch.setattr(core_beam, "_effective_vec_type", lambda conn, table="vec_episodes": vec_type)
    beam = [_beam_row(emb, QUERY, "Caldrin research lens notes on volcanic soil", 0.31)]
    p = _provider(beam, [UNRELATED])
    p._beam.conn = object()
    results = _recall(p, QUERY)
    if dense_path:
        assert [r["content"] for r in results] == ["Caldrin research lens notes on volcanic soil"]
    else:
        assert results[0]["canonical_name"] == "geology"


# --- Finding 9: a word-only beam row is placed by its stored vector ---------


class FakeBeamWithStoredVectors(FakeBeam):
    """A beam with the real tables the core writes for a working row: `memory_embeddings` and `working_memory`."""

    def __init__(self, results):
        super().__init__(results)
        import sqlite3

        self.conn = sqlite3.connect(":memory:")
        self.conn.execute(
            "CREATE TABLE memory_embeddings (memory_id TEXT PRIMARY KEY, embedding_json TEXT NOT NULL, "
            "model TEXT, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)"
        )
        self.conn.execute("CREATE TABLE working_memory (id TEXT PRIMARY KEY, content TEXT, validated_at TIMESTAMP)")

    def store(self, memory_id, cosine_to_query, model=None, raw=None,
              embedded_at="2026-01-01 10:00:00", validated_at=None):
        import mnemosyne.core.embeddings as real

        vector = list(_unit(cosine_to_query, (1.0 - cosine_to_query**2) ** 0.5))
        payload = raw if raw is not None else json.dumps([float(x) for x in vector])
        self.conn.execute(
            "INSERT INTO memory_embeddings VALUES (?, ?, ?, ?)",
            (memory_id, payload, model or real._DEFAULT_MODEL, embedded_at),
        )
        self.conn.execute(
            "INSERT OR REPLACE INTO working_memory VALUES (?, ?, ?)", (memory_id, "", validated_at)
        )


P_QUERY = "Caldrin research lens"
P_CANON = {"name": "lens", "category": "model:user", "body": "Caldrin catalogs the research lens collection"}


def _stored_vector_setup(emb, lexical_cosine, **store_kwargs):
    """A word-only row (dense_score 0.0), a measured row at 0.30 and a canonical row at 0.60."""
    lexical = {"id": "L1", "content": "[USER] please remind me about the garden watering rota", "source": "conversation",
               "score": 0.11, "dense_score": 0.0, "tier": "working"}
    measured = {"id": "M1", "content": "Basalt formations erode along the northern coast", "source": "fact",
                "score": 0.09, "dense_score": 0.30, "tier": "working"}
    _scripted_pair(emb, P_QUERY, P_CANON["body"], 0.60)
    p = _provider([lexical, measured], [P_CANON])
    p._beam = FakeBeamWithStoredVectors([lexical, measured])
    p._beam.canonical = FakeCanonicalStore([P_CANON])
    if lexical_cosine is not None:
        p._beam.store("L1", lexical_cosine, **store_kwargs)
    return p, lexical["content"], measured["content"]


def test_word_only_row_that_is_less_close_than_a_canonical_row_is_placed_behind_it(emb, monkeypatch):
    """Before: a word-only row has no measured cosine, so it kept the top slot whatever its meaning.

    Its stored vector is the beam's own measurement, so the canonical row at 0.60 now goes ahead of
    a word-only row at 0.40.
    """
    monkeypatch.setenv("MNEMOSYNE_RECALL_CANONICAL_SEMANTIC", "1")
    p, lexical, measured = _stored_vector_setup(emb, 0.40)
    results = _recall(p, P_QUERY)
    assert [r["content"] for r in results] == [P_CANON["body"], lexical, measured]


def test_word_only_row_that_is_closer_than_the_canonical_row_keeps_the_top_slot(emb, monkeypatch):
    monkeypatch.setenv("MNEMOSYNE_RECALL_CANONICAL_SEMANTIC", "1")
    p, lexical, measured = _stored_vector_setup(emb, 0.90)
    results = _recall(p, P_QUERY)
    assert [r["content"] for r in results] == [lexical, P_CANON["body"], measured]


@pytest.mark.parametrize(
    "setup",
    [
        pytest.param({"lexical_cosine": None}, id="no-stored-vector"),
        pytest.param({"lexical_cosine": 0.40, "model": "another/embedding-model"}, id="other-model"),
        pytest.param({"lexical_cosine": 0.40, "raw": "not json"}, id="bad-json"),
        pytest.param({"lexical_cosine": 0.40, "raw": "[0.1, 0.2, 0.3]"}, id="wrong-dimension"),
        pytest.param({"lexical_cosine": 0.40, "raw": json.dumps([0.0] * DIM)}, id="zero-vector"),
    ],
)
def test_an_unusable_stored_vector_leaves_the_row_unmeasured(emb, monkeypatch, setup):
    """No usable measurement means the earlier rule: the word-only row is never displaced."""
    monkeypatch.setenv("MNEMOSYNE_RECALL_CANONICAL_SEMANTIC", "1")
    p, lexical, measured = _stored_vector_setup(emb, **setup)
    results = _recall(p, P_QUERY)
    assert [r["content"] for r in results] == [lexical, P_CANON["body"], measured]


def test_episodic_rows_are_not_looked_up_in_the_working_vector_table(emb, monkeypatch):
    monkeypatch.setenv("MNEMOSYNE_RECALL_CANONICAL_SEMANTIC", "1")
    p, lexical, measured = _stored_vector_setup(emb, 0.40)
    p._beam.results[0]["tier"] = "episodic"
    results = _recall(p, P_QUERY)
    assert [r["content"] for r in results] == [lexical, P_CANON["body"], measured]


def test_measuring_a_word_only_row_costs_no_embedder_call(emb, monkeypatch):
    monkeypatch.setenv("MNEMOSYNE_RECALL_CANONICAL_SEMANTIC", "1")
    p, lexical, measured = _stored_vector_setup(emb, 0.40)
    _recall(p, P_QUERY)
    assert lexical not in emb.embedded_texts
    assert measured not in emb.embedded_texts


def test_a_measured_word_only_row_still_keeps_its_slot_when_the_list_is_cut(emb, monkeypatch):
    """The stored vector only decides placement. The row has still no beam measurement, so it is kept."""
    monkeypatch.setenv("MNEMOSYNE_RECALL_CANONICAL_SEMANTIC", "1")
    p, lexical, _measured = _stored_vector_setup(emb, 0.20)  # less close than the measured row (0.30)
    results = _recall(p, P_QUERY, limit=2)
    assert [r["content"] for r in results] == [P_CANON["body"], lexical]


def test_the_stored_vector_cosine_is_not_added_to_the_returned_rows(emb, monkeypatch):
    monkeypatch.setenv("MNEMOSYNE_RECALL_CANONICAL_SEMANTIC", "1")
    p, lexical, _measured = _stored_vector_setup(emb, 0.40)
    row = next(r for r in _recall(p, P_QUERY) if r["content"] == lexical)
    assert row["dense_score"] == 0.0
    assert not [k for k in row if k.startswith("_") or "probe" in k]


def test_merge_places_a_row_by_its_probe_value_only_when_it_has_no_measured_score():
    beam = [
        {"id": "L1", "content": "l", "score": 0.4, "dense_score": 0.0},
        {"id": "M1", "content": "m", "score": 0.3, "dense_score": 0.5},
    ]
    canon = [{"content": "x", "score": 0.97, "dense_score": 0.6, "canonical_name": "x"}]
    assert [r["content"] for r in _merge_canonical_by_dense(beam, canon)] == ["l", "x", "m"]
    assert [r["content"] for r in _merge_canonical_by_dense(beam, canon, probe={"L1": 0.4})] == ["x", "l", "m"]
    assert [r["content"] for r in _merge_canonical_by_dense(beam, canon, probe={"L1": 0.9})] == ["l", "x", "m"]
    # a measured row ignores the probe
    assert [r["content"] for r in _merge_canonical_by_dense(beam, canon, probe={"M1": 0.1})] == ["l", "x", "m"]


def test_one_unusable_stored_vector_does_not_discard_the_usable_ones(emb, monkeypatch):
    monkeypatch.setenv("MNEMOSYNE_RECALL_CANONICAL_SEMANTIC", "1")
    p, lexical, measured = _stored_vector_setup(emb, 0.40)
    bad = {"id": "L2", "content": "[USER] another word-only note about tide tables", "source": "conversation",
           "score": 0.10, "dense_score": 0.0, "tier": "working"}
    p._beam.results.insert(0, bad)
    p._beam.store("L2", 0.50, raw="[0.1, 0.2]")  # wrong dimension: this row stays unmeasured
    results = _recall(p, P_QUERY)
    assert [r["content"] for r in results] == [bad["content"], P_CANON["body"], lexical, measured]


# --- Finding 10: a stored vector must be known to be fresh -----------------


@pytest.mark.parametrize(
    ("setup", "placed"),
    [
        pytest.param({"validated_at": None}, True, id="never-validated"),
        pytest.param({"validated_at": "2026-01-01 09:59:59"}, True, id="validated-before-the-vector"),
        pytest.param({"validated_at": "2026-01-02 08:00:00"}, False, id="content-updated-after-the-vector"),
        pytest.param({"validated_at": "2026-01-01 10:00:00"}, False, id="same-second-cannot-be-ordered"),
    ],
)
def test_a_vector_older_than_the_last_validation_is_not_used_for_placement(emb, monkeypatch, setup, placed):
    """Finding 10: `mnemosyne_validate update` rewrites `content` and leaves the old vector in place.

    The beam never re-reads that vector for an unmeasured row, but the placement does, so a stored
    cosine of 0.40 would put the canonical row ahead of the updated answer. A row whose vector is not
    known to be newer than its last validation is left unmeasured, as before.
    """
    monkeypatch.setenv("MNEMOSYNE_RECALL_CANONICAL_SEMANTIC", "1")
    p, lexical, measured = _stored_vector_setup(emb, 0.40, **setup)
    results = [r["content"] for r in _recall(p, P_QUERY)]
    if placed:
        assert results == [P_CANON["body"], lexical, measured]
    else:
        assert results == [lexical, P_CANON["body"], measured]


def test_a_vector_written_after_the_validation_is_used_again(emb, monkeypatch):
    """A reindex or a core update re-embeds the row: the new vector is newer than the validation."""
    monkeypatch.setenv("MNEMOSYNE_RECALL_CANONICAL_SEMANTIC", "1")
    p, lexical, measured = _stored_vector_setup(
        emb, 0.40, embedded_at="2026-01-03 12:00:00", validated_at="2026-01-02 08:00:00"
    )
    assert [r["content"] for r in _recall(p, P_QUERY)] == [P_CANON["body"], lexical, measured]


@pytest.mark.parametrize("drop", ["working_memory", "validated_at"])
def test_a_store_that_cannot_show_freshness_leaves_the_row_unmeasured(emb, monkeypatch, drop):
    """No `working_memory` table, or one without `validated_at`: freshness cannot be established."""
    monkeypatch.setenv("MNEMOSYNE_RECALL_CANONICAL_SEMANTIC", "1")
    p, lexical, measured = _stored_vector_setup(emb, 0.40)
    if drop == "working_memory":
        p._beam.conn.execute("DROP TABLE working_memory")
    else:
        p._beam.conn.execute("ALTER TABLE working_memory DROP COLUMN validated_at")
    assert [r["content"] for r in _recall(p, P_QUERY)] == [lexical, P_CANON["body"], measured]


# --- Finding 11: the placement must survive a later sort by score ----------


def _score_sorted(rows):
    """What the shared-surface step does: a stable sort by score, highest first."""
    return sorted(rows, key=lambda r: r.get("score") or 0.0, reverse=True)


@pytest.mark.parametrize(
    "scores",
    [
        pytest.param((0.05, 0.09, 0.07), id="unmeasured-row-scores-below-the-next-row"),
        pytest.param((0.11, 0.09, 0.07), id="score-monotonic-beam"),
        pytest.param((0.05, 0.20, 0.01), id="a-later-row-scores-far-above-the-neighbour"),
    ],
)
def test_a_canonical_row_stays_ahead_of_every_row_it_was_placed_before_after_a_score_sort(scores):
    """Finding 11: the core returns beam rows out of score order (25 of 92 lists on the synthetic bank).

    Copying only the neighbour's score lets a later, higher-scored row jump above the canonical row.
    """
    beam = [
        {"id": "L1", "content": "l", "score": scores[0], "dense_score": 0.0},
        {"id": "M1", "content": "m1", "score": scores[1], "dense_score": 0.30},
        {"id": "M2", "content": "m2", "score": scores[2], "dense_score": 0.20},
    ]
    canon = [{"content": "x", "score": 0.97, "dense_score": 0.6, "canonical_name": "x"}]
    merged = _merge_canonical_by_dense(beam, canon, probe={"L1": 0.4})
    assert [r["content"] for r in merged] == ["x", "l", "m1", "m2"]
    assert [r["content"] for r in _score_sorted(merged)][0] == "x"


def test_the_stored_vector_placement_survives_the_shared_surface_sort(emb, monkeypatch):
    """End to end through the handler: a shared surface is read, then the merged list is sorted by score."""
    monkeypatch.setenv("MNEMOSYNE_RECALL_CANONICAL_SEMANTIC", "1")
    p, lexical, measured = _stored_vector_setup(emb, 0.40)
    p._beam.results[0]["score"] = 0.05  # the word-only row scores below the measured row that follows it
    p._shared_surface_read = True
    p._shared_surface_bank = "shared"
    p._ensure_surface_beam = lambda: None
    p._surface_beam = FakeBeam([{"content": "a shared note", "source": "fact", "score": 0.01, "dense_score": 0.2}])
    results = _recall(p, P_QUERY)
    order = [r["content"] for r in results]
    assert order.index(P_CANON["body"]) < order.index(lexical)
    assert order.index(P_CANON["body"]) < order.index(measured)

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

    def _vec(self, text):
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
        return np.vstack([self._vec(t) for t in texts])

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
    weak = _beam_row(emb, query, "School timetable for form three", 0.2)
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
    weak = _beam_row(emb, query, "School timetable for form three", 0.2)
    rule = {"name": "car-rule", "category": "model:user", "body": "Prefer a car and keep the rule simple"}
    p = _provider([weak], [rule])
    p._beam.recall = lambda *a, **k: {"results": [weak], "explain": {}}
    out = json.loads(p.handle_tool_call("mnemosyne_recall", {"query": query, "limit": 5, "explain": True}))
    assert out["explain"]["provider"]["canonical_dense_admitted"] == 1

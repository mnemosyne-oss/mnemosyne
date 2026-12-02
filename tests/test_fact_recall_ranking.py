"""Tests for fact_recall() ranking + content (raw `facts` source).

Covers the fix where fact hits were scored by a flat stored confidence (the FTS
rank was discarded) and surfaced with only the object as content. After the fix:

  * content is the full subject-predicate-object triple, and
  * the score reflects FTS relevance (rank position) combined with confidence,
    so two equal-confidence facts no longer collapse to the same score.
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from mnemosyne.core.beam import BeamMemory


def _insert_fact(beam, fact_id, subject, predicate, obj, confidence):
    beam.conn.execute(
        "INSERT INTO facts (fact_id, session_id, subject, predicate, object, "
        "timestamp, source_msg_id, confidence) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (fact_id, "test", subject, predicate, obj,
         "2026-01-01T00:00:00", "msg1", confidence),
    )
    beam.conn.commit()


def test_fact_recall_full_triple_content_and_relevance_scoring():
    with tempfile.TemporaryDirectory() as tmp:
        beam = BeamMemory(session_id="test", db_path=str(Path(tmp) / "facts.db"))

        # Two facts with the SAME confidence, both matching the query term.
        _insert_fact(beam, "f1", "python", "is", "a language", 0.6)
        _insert_fact(beam, "f2", "java", "is", "a language too", 0.6)

        results = beam.fact_recall("language", top_k=10)

        assert len(results) == 2, results

        # content is the full subject-predicate-object triple, not the bare object.
        contents = {r["content"] for r in results}
        assert "python is a language" in contents, contents
        assert "java is a language too" in contents, contents
        assert "a language" not in contents  # never the bare object alone
        # subject is preserved in every hit's content.
        assert all(r["content"].startswith(r["subject"]) for r in results)

        # Equal confidence, but the score is no longer a flat constant: FTS rank
        # position now differentiates the two hits (pre-fix both were 0.6).
        scores = [round(r["score"], 6) for r in results]
        assert len(set(scores)) > 1, f"expected relevance-differentiated scores, got {scores}"
        # scores stay within (0, confidence]; relevance in (0, 1].
        assert all(0.0 < s <= 0.6 + 1e-9 for s in scores), scores


@pytest.mark.parametrize(
    ("query", "answer", "fact"),
    [
        (
            "greenhouse humidity alarm",
            "The greenhouse humidity alarm triggers above eighty percent.",
            ("Supergreenhouse calendar", "lists", "paint delivery"),
        ),
        (
            "greenhouse humidity alarm",
            "The greenhouse humidity alarm triggers above eighty percent.",
            ("Greenhouse inventory", "lists", "copper shelving"),
        ),
        (
            "uses greenhouse humidity alarm",
            "The greenhouse humidity alarm triggers above eighty percent.",
            ("Workshop ceiling", "uses", "acoustic tiles"),
        ),
        (
            "alarm lists",
            "The alarm lists all humidity threshold violations.",
            ("Office supply inventory", "lists", "stationery"),
        ),
        (
            "where does Bob work",
            "Bob's work is based in the downtown office.",
            ("Bobby", "works at", "OtherCorp"),
        ),
        (
            "where does Bob work",
            "Bob's work is based in the downtown office.",
            ("Bob", "manages", "OtherCorp"),
        ),
        (
            "where does Bob work",
            "Bob's work is based in the downtown office.",
            ("Carol", "works with", "Bob"),
        ),
        (
            "where does Bob work",
            "Bob's work is based in the downtown office.",
            ("Bob", "displays works by", "Jane"),
        ),
        (
            "where does Bob work in winter",
            "Bob's winter work is based in the downtown office.",
            ("Bob", "works at", "OtherCorp"),
        ),
    ],
)
def test_weak_raw_fact_cannot_displace_relevant_recall(tmp_path, monkeypatch, query, answer, fact):
    """The optional raw-fact arm must not promote an incidental LIKE match."""
    beam = BeamMemory(session_id="test", db_path=tmp_path / "facts.db")
    memory_id = beam.remember(answer, source="synthetic-note", importance=0.3)
    _insert_fact(beam, "unrelated", *fact, 0.7)

    monkeypatch.setenv("MNEMOSYNE_FACT_RECALL_ENABLED", "0")
    assert [row["id"] for row in beam.recall(query, top_k=1)] == [memory_id]

    monkeypatch.setenv("MNEMOSYNE_FACT_RECALL_ENABLED", "1")
    assert [row["id"] for row in beam.recall(query, top_k=1)] == [memory_id]
    assert "cf_unrelated" not in {row["id"] for row in beam.recall(query, top_k=10)}


@pytest.mark.parametrize(
    ("query", "fact"),
    [
        ("greenhouse humidity alarm", ("Greenhouse humidity alarm", "triggers above", "eighty percent")),
        ("where does Alice work", ("Alice", "works at", "BigCorp")),
        ("where does Bob work", ("Bob", "works at", "BigCorp")),
        ("Where does John work?", ("John", "works_at", "BigCorp")),
        ("where does Ivy study", ("Ivy", "studies at", "City College")),
        ("where does Joan teach", ("Joan", "teaches at", "City College")),
    ],
    ids=[
        "full-fts-match", "named-lookup", "three-letter-name", "four-letter-name",
        "ies-inflection", "es-inflection",
    ],
)
def test_relevant_raw_fact_remains_recallable(tmp_path, monkeypatch, query, fact):
    beam = BeamMemory(session_id="test", db_path=tmp_path / "facts.db")
    _insert_fact(beam, "relevant", *fact, 0.7)
    monkeypatch.setenv("MNEMOSYNE_FACT_RECALL_ENABLED", "1")

    results = beam.recall(query, top_k=1)
    assert [row["id"] for row in results] == ["cf_relevant"]


if __name__ == "__main__":  # allow direct execution without pytest
    test_fact_recall_full_triple_content_and_relevance_scoring()
    print("ok")

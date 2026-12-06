"""Working-memory embedding coverage is distinct from ANN backfill coverage."""

import json

import pytest

from mnemosyne import diagnose
from mnemosyne.core import beam as beam_module


def _entry(summary, check):
    return next(e for e in summary["entries"] if e["check"] == check)


@pytest.mark.parametrize("embedded", (0, 4, 10))
@pytest.mark.parametrize("fallback_only", (False, True))
def test_diagnose_reports_unembedded_working_rows(
    tmp_path, monkeypatch, embedded, fallback_only
):
    pytest.importorskip("sqlite_vec")
    monkeypatch.setattr(diagnose, "LOG_DIR", tmp_path / "logs")
    monkeypatch.setenv("MNEMOSYNE_NO_EMBEDDINGS", "1")
    monkeypatch.setenv("MNEMOSYNE_DATA_DIR", str(tmp_path / "data"))
    db_path = tmp_path / "working.db"
    beam = beam_module.BeamMemory(db_path=db_path, session_id="coverage-test")
    if not beam_module._wm_vec_available(beam.conn):
        pytest.skip("sqlite-vec working table unavailable")
    for i in range(10):
        beam.conn.execute(
            "INSERT INTO working_memory (id, content, source, timestamp, session_id, scope, importance) "
            "VALUES (?, ?, 'test', '2026-12-06T00:00:00', 'coverage-test', 'global', 0.5)",
            (f"synthetic-{i}", f"synthetic content {i}"),
        )
    beam.conn.commit()
    vector = [1.0] + [0.0] * (beam_module.EMBEDDING_DIM - 1)
    for i in range(embedded):
        beam_module._store_working_embedding(beam.conn, f"synthetic-{i}", vector)
    beam.conn.commit()
    if fallback_only:
        monkeypatch.setattr(beam_module, "_wm_vec_available", lambda _conn: False)

    coverage = beam_module.vec_working_coverage(beam.conn)
    assert coverage["working_memory_rows"] == 10
    assert coverage["working_embedding_rows"] == embedded
    assert coverage["working_memory_without_embedding"] == 10 - embedded
    assert coverage["missing_vec_working_rows"] == 0
    assert coverage["status"] == (
        "fallback_only" if fallback_only and embedded else
        "no_vectors" if not embedded else "complete"
    )

    summary = diagnose.run_diagnostics(db_path=db_path)
    assert _entry(summary, "working_memory_without_embedding")["status"] == str(10 - embedded)
    with open(summary["log_path"], encoding="utf-8") as log:
        logged = next(
            json.loads(line) for line in log
            if '"check": "working_memory_without_embedding"' in line
        )
    assert logged["status"] == str(10 - embedded)
    findings = summary["key_findings"]
    if embedded < 10:
        assert any(f"{10 - embedded} working-memory rows have no stored embedding" in f for f in findings)
        assert not any("Working-memory sqlite-vec coverage complete:" in f for f in findings)
    else:
        assert not any("working-memory rows have no stored embedding" in f for f in findings)
        if not fallback_only:
            assert any("Working-memory sqlite-vec coverage complete:" in f for f in findings)
    if fallback_only and embedded:
        assert any("memory_embeddings fallback" in f for f in findings)
    # No new failed check for a supported embedding-disabled configuration.
    assert _entry(summary, "working_memory_without_embedding")["status"] not in {"NO", "ERROR"}


def test_diagnose_empty_store_has_zero_unembedded_rows(tmp_path, monkeypatch):
    monkeypatch.setattr(diagnose, "LOG_DIR", tmp_path / "logs")
    db_path = tmp_path / "empty.db"
    beam = beam_module.BeamMemory(db_path=db_path)
    coverage = beam_module.vec_working_coverage(beam.conn)
    assert coverage["status"] == "empty"
    assert coverage["working_memory_without_embedding"] == 0
    summary = diagnose.run_diagnostics(db_path=db_path)
    assert _entry(summary, "working_memory_without_embedding")["status"] == "0"
    assert not any("working-memory rows have no stored embedding" in f for f in summary["key_findings"])


def test_repair_does_not_create_missing_embeddings(tmp_path, monkeypatch):
    pytest.importorskip("sqlite_vec")
    monkeypatch.setattr(diagnose, "LOG_DIR", tmp_path / "logs")
    db_path = tmp_path / "repair.db"
    beam = beam_module.BeamMemory(db_path=db_path)
    if not beam_module._wm_vec_available(beam.conn):
        pytest.skip("sqlite-vec working table unavailable")
    for memory_id in ("embedded", "vectorless"):
        beam.conn.execute(
            "INSERT INTO working_memory (id, content, source) VALUES (?, ?, 'test')",
            (memory_id, memory_id),
        )
    vector = [1.0] + [0.0] * (beam_module.EMBEDDING_DIM - 1)
    beam.conn.execute(
        "INSERT INTO memory_embeddings (memory_id, embedding_json, model) VALUES (?, ?, 'test')",
        ("embedded", json.dumps(vector)),
    )
    beam.conn.commit()
    summary = diagnose.run_diagnostics(db_path=db_path, repair_vec_working=True)
    assert _entry(summary, "vec_working_repair_status")["status"] == "repaired"
    assert _entry(summary, "working_memory_without_embedding")["status"] == "1"
    assert not any("Working-memory sqlite-vec coverage complete:" in f for f in summary["key_findings"])
    assert beam.conn.execute("SELECT COUNT(*) FROM memory_embeddings").fetchone()[0] == 1


def test_coverage_count_is_unknown_if_embedding_query_fails(tmp_path):
    beam = beam_module.BeamMemory(db_path=tmp_path / "query.db")
    beam.conn.execute(
        "INSERT INTO working_memory (id, content, source) VALUES ('missing', 'synthetic', 'test')"
    )
    beam.conn.commit()

    class FailingEmbeddingQuery:
        def execute(self, query, *args):
            if "JOIN memory_embeddings" in query:
                raise RuntimeError("synthetic count failure")
            return beam.conn.execute(query, *args)

    coverage = beam_module.vec_working_coverage(FailingEmbeddingQuery())
    assert "memory_embeddings_error" in coverage
    assert coverage["working_memory_without_embedding"] is None
    assert coverage["working_memory_rows"] == 1


def test_diagnose_does_not_invent_zero_when_coverage_query_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(diagnose, "LOG_DIR", tmp_path / "logs")
    db_path = tmp_path / "query.db"
    beam_module.BeamMemory(db_path=db_path)
    original = beam_module.vec_working_coverage

    def failed_query(conn):
        result = original(conn)
        result["memory_embeddings_error"] = "synthetic count failure"
        result["working_memory_without_embedding"] = None
        return result

    monkeypatch.setattr(beam_module, "vec_working_coverage", failed_query)
    summary = diagnose.run_diagnostics(db_path=db_path)
    assert _entry(summary, "working_memory_without_embedding")["status"] == "UNKNOWN"
    assert not any("working-memory rows have no stored embedding" in f for f in summary["key_findings"])

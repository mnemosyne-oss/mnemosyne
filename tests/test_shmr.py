"""SHMR regression tests for issue #762.

`_embed()` used to pass a ``str`` to ``embeddings.embed()``, which expects a
``List[str]`` and iterates it per item.  A ``str`` is iterated per character,
so the returned vector became ``dim * len(text)`` instead of ``dim``; the
clustering step then crashed with a dimension mismatch whenever two candidates
had different text lengths.  These tests pin the fixed contracts:

- ``_embed()`` hands ``embed()`` a list and returns a flat ``(EMBEDDING_DIM,)``
  vector regardless of input length.
- ``_cluster_by_similarity()`` tolerates variable-length candidate texts.
- ``harmonize()`` degrades gracefully when embeddings are disabled.
"""
import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest

from mnemosyne import extraction
from mnemosyne.core import local_llm, shmr
from mnemosyne.core.beam import BeamMemory


def _fake_embed_module(monkeypatch):
    """Replace ``shmr._embeddings.embed`` with a faithful fastembed stand-in.

    Mirrors the real contract that made the bug observable: a ``str`` argument
    is iterated per character (as ``embeddings.embed`` does with ``for t in
    texts``), while a list produces one vector per item.
    """
    seen = []

    def fake_embed(texts):
        seen.append(texts)
        if isinstance(texts, str):
            texts = list(texts)
        return np.stack(
            [np.full(shmr.EMBEDDING_DIM, 0.5, dtype=np.float32) for _ in texts]
        )

    monkeypatch.setattr(shmr._embeddings, "embed", fake_embed)
    return seen


def test_embed_passes_list_and_returns_fixed_dim(monkeypatch):
    seen = _fake_embed_module(monkeypatch)

    emb = shmr._embed("finished")

    assert isinstance(seen[-1], list)
    assert seen[-1] == ["finished"]
    assert emb.shape == (shmr.EMBEDDING_DIM,)


def test_embed_fixed_dim_independent_of_text_length(monkeypatch):
    _fake_embed_module(monkeypatch)

    shapes = {
        shmr._embed(t).shape
        for t in ("a", "long text here", "finished")
    }
    assert shapes == {(shmr.EMBEDDING_DIM,)}


def test_embed_falls_back_to_zero_vector_for_missing_or_empty_results(monkeypatch):
    expected = np.zeros(shmr.EMBEDDING_DIM, dtype=np.float32)

    for response in (None, np.empty((0, shmr.EMBEDDING_DIM), dtype=np.float32)):
        monkeypatch.setattr(shmr._embeddings, "embed", lambda texts: response)
        emb = shmr._embed("finished")

        assert emb.shape == (shmr.EMBEDDING_DIM,)
        assert emb.dtype == np.float32
        np.testing.assert_array_equal(emb, expected)


def test_cluster_by_similarity_tolerates_variable_length_texts(monkeypatch):
    _fake_embed_module(monkeypatch)

    candidates = [
        {"embedding": shmr._embed("short"), "content": "a"},
        {"embedding": shmr._embed("a considerably longer episodic recollection"), "content": "b"},
        {"embedding": shmr._embed("finished"), "content": "c"},
    ]

    clusters = shmr._cluster_by_similarity(candidates, threshold=0.1)

    assert isinstance(clusters, list)
    assert sum(len(c) for c in clusters) == len(candidates)


def test_harmonize_degrades_gracefully_without_embeddings(tmp_path, monkeypatch):
    monkeypatch.setattr(shmr._embeddings, "embed", lambda texts: None)
    db_path = str(tmp_path / "shmr.db")
    beam = BeamMemory(session_id="shmr-test", db_path=db_path)

    conn = beam.conn
    for i, subject in enumerate(("alice", "bob", "carol")):
        conn.execute(
            "INSERT INTO facts (fact_id, session_id, subject, predicate, object, timestamp)"
            " VALUES (?, 'shmr-test', ?, 'likes', ?, datetime('now'))",
            (f"f{i}", subject, f"item {i}"),
        )
    conn.commit()

    result = shmr.harmonize(beam)

    assert isinstance(result, dict)
    assert "clusters_found" in result


@pytest.fixture
def shmr_llm_disabled(monkeypatch):
    """Fail immediately if SHMR attempts to dispatch to either LLM backend."""
    def unexpected_backend(*args, **kwargs):
        pytest.fail("SHMR reached an LLM backend while disabled")

    monkeypatch.setattr(local_llm, "LLM_ENABLED", False)
    monkeypatch.setattr(local_llm, "_call_local_llm", unexpected_backend)
    monkeypatch.setattr(extraction, "ExtractionClient", unexpected_backend)


def test_harmonize_skips_llm_when_disabled(tmp_path, monkeypatch, shmr_llm_disabled):
    _fake_embed_module(monkeypatch)
    beam = BeamMemory(session_id="shmr-disabled", db_path=str(tmp_path / "shmr.db"))
    try:
        beam.conn.executemany(
            "INSERT INTO facts (fact_id, session_id, subject, predicate, object, timestamp)"
            " VALUES (?, 'shmr-disabled', ?, 'likes', ?, datetime('now'))",
            [("f1", "Alice", "oranges"), ("f2", "Bob", "apples")],
        )
        beam.conn.commit()

        result = shmr.harmonize(beam, max_iterations=1)
    finally:
        beam.conn.close()

    assert result["clusters_found"] == 1
    assert result["beliefs_generated"] == 0
    assert result["status"] == "no_convergence"


def test_reflect_skips_llm_when_disabled(shmr_llm_disabled):
    assert shmr.reflect(None, "Name the color.", facts=[{"content": "The color is blue."}]) is None


@pytest.mark.parametrize(
    ("local_response", "expected_response", "expected_calls"),
    [
        ("", "The recorded color is blue.", ["local", "cloud client", "cloud chat"]),
        ("The local answer is blue.", "The local answer is blue.", ["local"]),
    ],
    ids=["fallback", "local-success"],
)
def test_reflect_tries_local_first_when_enabled(
    monkeypatch, local_response, expected_response, expected_calls
):
    calls = []

    def call_local(prompt):
        calls.append("local")
        return local_response

    class StubExtractionClient:
        def __init__(self, *, model):
            calls.append("cloud client")

        def chat(self, messages, *, temperature):
            calls.append("cloud chat")
            return "The recorded color is blue."

    monkeypatch.setattr(local_llm, "LLM_ENABLED", True)
    monkeypatch.setattr(local_llm, "_call_local_llm", call_local)
    monkeypatch.setattr(extraction, "ExtractionClient", StubExtractionClient)

    result = shmr.reflect(None, "Name the color.", facts=[{"content": "The color is blue."}])

    assert result == expected_response
    assert calls == expected_calls


@pytest.mark.parametrize(
    ("enabled", "expected_response", "expected_calls"),
    [
        ("true", "The recorded color is blue.", ["cloud client", "cloud chat"]),
        ("false", None, []),
    ],
    ids=["enabled", "disabled"],
)
def test_reflect_respects_llm_switch_when_local_import_fails(
    tmp_path, enabled, expected_response, expected_calls
):
    script = textwrap.dedent(
        f"""
        from mnemosyne import extraction
        from mnemosyne.core import shmr

        calls = []

        class StubExtractionClient:
            def __init__(self, *, model):
                calls.append("cloud client")

            def chat(self, messages, *, temperature):
                calls.append("cloud chat")
                return "The recorded color is blue."

        extraction.ExtractionClient = StubExtractionClient
        try:
            from mnemosyne.core import local_llm
        except ValueError as exc:
            assert "invalid literal for int()" in str(exc), exc
        else:
            raise AssertionError("local LLM import unexpectedly succeeded")

        result = shmr.reflect(None, "Name the color.", facts=[{{"content": "The color is blue."}}])
        assert result == {expected_response!r}, result
        assert calls == {expected_calls!r}, calls
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        # Isolated from the runner's config.yaml and MNEMOSYNE_* settings: the
        # switch also reads config.yaml, so an operator llm_enabled: false
        # would otherwise flip the enabled case.
        env={
            **{k: v for k, v in os.environ.items() if not k.startswith("MNEMOSYNE_")},
            "HOME": str(tmp_path),
            "HERMES_HOME": str(tmp_path),
            "MNEMOSYNE_DATA_DIR": str(tmp_path),
            "MNEMOSYNE_LLM_ENABLED": enabled,
            "MNEMOSYNE_LLM_N_THREADS": "",
        },
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_reflect_honors_yaml_llm_off_when_local_import_fails(tmp_path):
    """#1157/#1427: the import-failure branch must honor config.yaml too, not only the env."""
    (tmp_path / "config.yaml").write_text("llm_enabled: false\n", encoding="utf-8")
    script = textwrap.dedent(
        """
        from mnemosyne import extraction
        from mnemosyne.core import shmr

        calls = []

        class StubExtractionClient:
            def __init__(self, *, model):
                calls.append("cloud client")

            def chat(self, messages, *, temperature):
                calls.append("cloud chat")
                return "The recorded color is blue."

        extraction.ExtractionClient = StubExtractionClient
        try:
            from mnemosyne.core import local_llm
        except ValueError as exc:
            assert "invalid literal for int()" in str(exc), exc
        else:
            raise AssertionError("local LLM import unexpectedly succeeded")

        result = shmr.reflect(None, "Name the color.", facts=[{"content": "The color is blue."}])
        assert result is None, result
        assert calls == [], calls
        """
    )
    env = {k: v for k, v in os.environ.items() if not k.startswith("MNEMOSYNE_")}
    env.update(
        HOME=str(tmp_path), HERMES_HOME=str(tmp_path), MNEMOSYNE_DATA_DIR=str(tmp_path),
        MNEMOSYNE_LLM_N_THREADS="",
    )
    result = subprocess.run(
        [sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr

"""Concurrent embed callers must share one model instance and stay serialized.

Two production wedges shaped these guards: threads racing the lazy init each
built a full TextEmbedding() (one ORT pool each), and unsynchronized
model.embed() calls parked threads inside native ORT/tokenizer frames with an
RSS ratchet. _MODEL_INIT_LOCK makes the lazy init double-checked; _EMBED_LOCK
makes embed calls single-flight. Both mechanisms are pinned here with fakes,
so the suite never downloads a model.
"""

import threading
import time

import numpy as np
import pytest

from mnemosyne.core import embeddings

N_THREADS = 8


@pytest.fixture(autouse=True)
def _pin_local_backend(monkeypatch):
    monkeypatch.setattr(embeddings, "_DEFAULT_MODEL", "BAAI/bge-small-en-v1.5")
    monkeypatch.setattr(embeddings, "_is_fastembed_available", lambda: True)
    for name in (
        "MNEMOSYNE_NO_EMBEDDINGS",
        "MNEMOSYNE_SKIP_EMBEDDINGS",
        "MNEMOSYNE_EMBEDDINGS_OFF",
        "MNEMOSYNE_EMBEDDINGS_VIA_API",
        "MNEMOSYNE_EMBEDDING_API_URL",
        "MNEMOSYNE_EMBEDDING_API_KEY",
        "OPENAI_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(embeddings, "_OPENAI_API_KEY", "")
    monkeypatch.setattr(embeddings, "_MODEL_INIT_FAILURE", None)
    embeddings._embed_query_cached.cache_clear()
    yield
    embeddings._embed_query_cached.cache_clear()


def _run_threads(fn):
    """Run fn(i) on N daemon threads released by one barrier; fail on any error.

    Daemon threads keep a lock regression (a worker parked forever) from
    blocking interpreter exit — the assertion failure surfaces and pytest ends.
    """
    barrier = threading.Barrier(N_THREADS)
    results = [None] * N_THREADS
    errors = []

    def worker(i):
        try:
            barrier.wait(timeout=10)
            results[i] = fn(i)
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(N_THREADS)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60)
    assert not errors, errors
    assert all(r is not None for r in results)
    return results


def test_racing_lazy_init_constructs_exactly_one_model(monkeypatch):
    constructions = []

    class FakeTextEmbedding:
        def __init__(self, **kwargs):
            constructions.append(1)
            # Hold the init open so every racing thread is inside the
            # constructor at once; only the lock keeps the count at one.
            time.sleep(0.2)

        def embed(self, texts):
            return [np.ones(4, dtype=np.float32) for _ in texts]

    monkeypatch.setattr(embeddings, "TextEmbedding", FakeTextEmbedding)
    monkeypatch.setattr(embeddings, "_embedding_model", None)

    _run_threads(lambda i: embeddings.embed_query(f"unique probe {i}"))
    assert len(constructions) == 1


def test_concurrent_embed_calls_are_single_flight(monkeypatch):
    class TrackedModel:
        def __init__(self):
            self._lock = threading.Lock()
            self.active = 0
            self.max_active = 0

        def embed(self, texts):
            with self._lock:
                self.active += 1
                self.max_active = max(self.max_active, self.active)
            # Hold the window open so unsynchronized callers would overlap.
            time.sleep(0.05)
            with self._lock:
                self.active -= 1
            return [np.ones(4, dtype=np.float32) for _ in texts]

    model = TrackedModel()
    monkeypatch.setattr(embeddings, "_embedding_model", model)

    _run_threads(lambda i: embeddings.embed_query(f"unique probe {i}"))
    # The document call site carries the same lock: a regression there must
    # fail this test too, so exercise both embed call sites.
    _run_threads(lambda i: embeddings.embed([f"unique doc {i}"]))
    assert model.max_active == 1


def test_failed_init_is_shared_with_waiters(monkeypatch):
    """A failed load raises once for every queued caller, not once per caller.

    The first caller runs the attempt loop and records the failure; callers
    queued on the lock raise from that record while the cooldown is fresh.
    """
    constructions = []

    class FailingTextEmbedding:
        def __init__(self, **kwargs):
            constructions.append(1)
            time.sleep(0.1)
            raise RuntimeError("boom (provider unreachable)")

    monkeypatch.setattr(embeddings, "TextEmbedding", FailingTextEmbedding)
    monkeypatch.setattr(embeddings, "_embedding_model", None)

    outcomes = []
    barrier = threading.Barrier(N_THREADS)

    def worker(i):
        barrier.wait(timeout=10)
        try:
            embeddings.embed_query(f"unique probe {i}")
            outcomes.append("ok")
        except RuntimeError as exc:
            outcomes.append("shared" if "boom (provider unreachable)" in str(exc) else "other")

    threads = [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(N_THREADS)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60)

    assert len(constructions) == 1
    assert outcomes == ["shared"] * N_THREADS

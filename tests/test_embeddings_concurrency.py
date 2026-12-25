"""Concurrent embed callers must share one model instance and stay serialized.

Two production wedges shaped these guards: threads racing the lazy init each
built a full TextEmbedding() (one ORT pool each), and unsynchronized
model.embed() calls parked threads inside native ORT/tokenizer frames with an
RSS ratchet. _MODEL_INIT_LOCK makes the lazy init double-checked; _EMBED_LOCK
makes embed calls single-flight. A failed load is shared with queued callers
for a short cooldown, and recovery after the cooldown clears the record. All
mechanisms are pinned here with fakes, so the suite never downloads a model.
"""

import threading
import time

import numpy as np
import pytest

from mnemosyne.core import embeddings

E_FILE_ = embeddings.__file__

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


def test_init_races_construct_one_model(monkeypatch):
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


class TrackedModel:
    """embed() returns a lazy generator that tracks activity during iteration.

    With an eager list the tracking window closes before the caller consumes
    the result, so moving `list(...)` outside _EMBED_LOCK would go unnoticed.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self.active = 0
        self.max_active = 0

    def embed(self, texts):
        return self._embed(len(texts))

    def _embed(self, n):
        with self._lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            for _ in range(n):
                # Widen the window so unlocked iteration would overlap.
                time.sleep(0.01)
                yield np.ones(4, dtype=np.float32)
        finally:
            with self._lock:
                self.active -= 1


def test_mixed_query_and_doc_calls_share_the_embed_lock(monkeypatch):
    """Query and document callers must share one _EMBED_LOCK, and iteration
    must stay inside it. Mixed workers against one counter catch two locks,
    and the lazy generator catches iteration moved outside the lock."""
    model = TrackedModel()
    monkeypatch.setattr(embeddings, "_embedding_model", model)

    def worker(i):
        if i % 2 == 0:
            return embeddings.embed_query(f"unique probe {i}")
        return embeddings.embed([f"unique doc {i}"])

    _run_threads(worker)
    assert model.max_active == 1


class FakeTime:
    """Controllable clock for the embeddings module: monotonic() reads the
    state dict, sleep() advances it instead of stalling the test."""

    def __init__(self, state):
        self._state = state

    def monotonic(self):
        return self._state["t"]

    def sleep(self, seconds):
        self._state["t"] += seconds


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


def test_failed_init_recovers_after_cooldown(monkeypatch):
    """Across the cooldown boundary the init retries once, clears the failure
    record, and later callers reuse the successful model."""
    state = {"t": 0.0}
    monkeypatch.setattr(embeddings, "time", FakeTime(state))
    constructions = []

    class FlakyTextEmbedding:
        def __init__(self, **kwargs):
            constructions.append(len(constructions) + 1)
            if len(constructions) == 1:
                raise RuntimeError("boom (provider unreachable)")

        def embed(self, texts):
            return [np.full(4, len(constructions), dtype=np.float32) for _ in texts]

    monkeypatch.setattr(embeddings, "TextEmbedding", FlakyTextEmbedding)
    monkeypatch.setattr(embeddings, "_embedding_model", None)

    # t=0: the first load fails and records the failure.
    with pytest.raises(RuntimeError, match="boom"):
        embeddings.embed_query("probe a")
    assert constructions == [1]
    assert embeddings._MODEL_INIT_FAILURE is not None
    import sys as _sys
    dbg = ["DBG modfile_fork:", "mnpr/fork" in E_FILE_, "constr:", len(constructions),
           "fail_set:", embeddings._MODEL_INIT_FAILURE is not None,
           "model_none:", embeddings._embedding_model is None]
    with open("/tmp/mn_dbg.txt", "a") as f:
        f.write(" ".join(str(x) for x in dbg) + "\n")

    # t=10, inside the 30 s cooldown: the failure is shared, no new attempt.
    state["t"] = 10.0
    with pytest.raises(RuntimeError, match="cooldown"):
        embeddings.embed_query("probe b")
    assert constructions == [1]
    import sys as _sys
    dbg = ["DBG modfile_fork:", "mnpr/fork" in E_FILE_, "constr:", len(constructions),
           "fail_set:", embeddings._MODEL_INIT_FAILURE is not None,
           "model_none:", embeddings._embedding_model is None]
    with open("/tmp/mn_dbg.txt", "a") as f:
        f.write(" ".join(str(x) for x in dbg) + "\n")

    # t=31, cooldown expired: the init retries and succeeds.
    state["t"] = 31.0
    vec = embeddings.embed_query("probe c")
    import sys as _sys
    dbg = ["DBG modfile_fork:", "mnpr/fork" in E_FILE_, "constr:", len(constructions),
           "fail_set:", embeddings._MODEL_INIT_FAILURE is not None,
           "model_none:", embeddings._embedding_model is None]
    with open("/tmp/mn_dbg.txt", "a") as f:
        f.write(" ".join(str(x) for x in dbg) + "\n")

    assert constructions == [1, 2]
    assert embeddings._MODEL_INIT_FAILURE is None
    assert vec is not None and vec.shape == (4,)

    # Later callers reuse the successful model without a new construction.
    vec2 = embeddings.embed_query("probe d")
    assert constructions == [1, 2]
    assert vec2 is not None

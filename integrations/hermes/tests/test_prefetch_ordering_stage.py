"""Optional deadline-bounded ordering stage for automatic prefetch (#1421).

The stage runs after filtering, canonical selection and deduplication, just
before the five-row cut. It is opt-in, prefetch-only, keeps canonical priority,
and falls back to the stock order on an exhausted budget, a call still in
flight, a timeout or an error. Each case runs in both recall modes: linear
results (keyword/fts/dense signals) and polyphonic results (voice_scores).
"""
from __future__ import annotations

import threading
import time

import pytest

from mnemosyne_hermes import MnemosyneMemoryProvider


class FakeBeam:
    author_id = "test-author"

    def __init__(self, results):
        self.results = results

    def recall(self, *args, **kwargs):
        return [dict(row) for row in self.results]


@pytest.fixture(autouse=True)
def clear_prefetch_configuration(monkeypatch):
    for key in (
        "MNEMOSYNE_PREFETCH_CANONICAL_GENERIC_TOKENS",
        "MNEMOSYNE_PREFETCH_CANONICAL_EXTRA_GENERIC_TOKENS",
        "MNEMOSYNE_PREFETCH_MIN_DISTINCTIVE_TOKENS",
        "MNEMOSYNE_PREFETCH_MIN_QUERY_COVERAGE",
        "MNEMOSYNE_PREFETCH_CANONICAL_RARE_TOKEN_MAX_FREQUENCY",
    ):
        monkeypatch.delenv(key, raising=False)


QUERY = "harbor lantern schedule details"
TOPICS = ("alpha", "bravo", "charlie")
# Distinct wording per row, so the existing near-duplicate filter keeps all three.
_TEXT = {
    "alpha": "Harbor lantern schedule: the winter rota starts Monday, posted on board alpha.",
    "bravo": "Keepers asked for lantern schedule changes after storms; see board bravo for the harbor notes.",
    "charlie": "Old harbor records list every lantern schedule since 1910 in the archive at board charlie.",
}


def _row(mode: str, topic: str, score: float) -> dict:
    row = {
        "content": _TEXT[topic],
        "source": "conversation",
        "importance": 0.5,
        "timestamp": "2026-11-01T09:00:00Z",
        "trust_tier": "STATED",
    }
    if mode == "polyphonic":
        row["score"] = score / 30
        row["voice_scores"] = {"vector": score / 60, "temporal": score / 60}
    else:
        row["score"] = score
        row["fts_score"] = score
    return row


def _provider(mode: str) -> MnemosyneMemoryProvider:
    provider = MnemosyneMemoryProvider()
    provider._beam = FakeBeam([_row(mode, topic, 0.9 - i * 0.1) for i, topic in enumerate(TOPICS)])
    provider._agent_context = "primary"
    return provider


def _rendered_order(block: str) -> list[str]:
    return [topic for line in block.splitlines() for topic in TOPICS if f"board {topic}" in line]


MODES = pytest.mark.parametrize("mode", ["linear", "polyphonic"])


@MODES
def test_without_a_stage_prefetch_keeps_the_stock_order(mode):
    assert _rendered_order(_provider(mode).prefetch(QUERY)) == list(TOPICS)


@MODES
def test_on_time_stage_reorders_the_candidates(mode):
    provider = _provider(mode)
    seen = {}

    def reverse(query, candidates, remaining):
        seen.update(query=query, count=len(candidates), remaining=remaining)
        return list(reversed(range(len(candidates))))

    provider.set_prefetch_ordering_stage(reverse, timeout_seconds=2.0)
    block = provider.prefetch(QUERY)

    assert _rendered_order(block) == list(reversed(TOPICS))
    assert seen["query"] == QUERY
    assert seen["count"] == 3
    assert 0 < seen["remaining"] <= 2.0


@MODES
def test_stage_receives_a_read_only_view(mode):
    provider = _provider(mode)
    errors = []

    def mutate(query, candidates, remaining):
        try:
            candidates[0]["content"] = "rewritten"
        except TypeError as exc:
            errors.append(exc)
        return None

    provider.set_prefetch_ordering_stage(mutate, timeout_seconds=2.0)
    block = provider.prefetch(QUERY)

    assert errors, "candidate rows must be read-only"
    assert "rewritten" not in block
    assert _rendered_order(block) == list(TOPICS)


@MODES
def test_timeout_renders_the_stock_order_and_discards_the_late_result(mode):
    provider = _provider(mode)
    release = threading.Event()
    returned = threading.Event()

    def slow(query, candidates, remaining):
        release.wait(5)
        returned.set()
        return list(reversed(range(len(candidates))))

    provider.set_prefetch_ordering_stage(slow, timeout_seconds=0.2)
    started = time.monotonic()
    block = provider.prefetch(QUERY)
    elapsed = time.monotonic() - started

    assert _rendered_order(block) == list(TOPICS)
    assert elapsed < 2.0
    release.set()
    assert returned.wait(5)
    _wait_until_idle(provider)
    assert _rendered_order(provider.prefetch(QUERY)) == list(reversed(TOPICS))


@MODES
def test_error_renders_the_stock_order(mode):
    provider = _provider(mode)

    def broken(query, candidates, remaining):
        raise RuntimeError("ordering backend unavailable")

    provider.set_prefetch_ordering_stage(broken, timeout_seconds=2.0)

    assert _rendered_order(provider.prefetch(QUERY)) == list(TOPICS)


def _wait_until_idle(provider):
    lock = provider._prefetch_ordering_stage._in_flight
    for _ in range(100):
        if lock.acquire(blocking=False):
            lock.release()
            return
        time.sleep(0.05)
    raise AssertionError("ordering call did not finish")


@MODES
def test_second_prefetch_skips_the_stage_while_the_first_call_runs(mode):
    provider = _provider(mode)
    release = threading.Event()
    calls = []

    def slow(query, candidates, remaining):
        calls.append(query)
        release.wait(5)
        return list(reversed(range(len(candidates))))

    provider.set_prefetch_ordering_stage(slow, timeout_seconds=0.2)
    assert _rendered_order(provider.prefetch(QUERY)) == list(TOPICS)
    assert _rendered_order(provider.prefetch(QUERY)) == list(TOPICS)
    assert len(calls) == 1, "only one invocation may be in flight per provider"

    release.set()
    _wait_until_idle(provider)
    assert _rendered_order(provider.prefetch(QUERY)) == list(reversed(TOPICS))
    assert len(calls) == 2


@MODES
def test_exhausted_budget_skips_the_stage(mode, monkeypatch):
    provider = _provider(mode)
    calls = []
    provider.set_prefetch_ordering_stage(
        lambda q, c, r: calls.append(r) or [2, 1, 0], timeout_seconds=0.05
    )
    original_recall = provider._beam.recall

    def slow_recall(*args, **kwargs):
        time.sleep(0.1)
        return original_recall(*args, **kwargs)

    monkeypatch.setattr(provider._beam, "recall", slow_recall)

    assert _rendered_order(provider.prefetch(QUERY)) == list(TOPICS)
    assert calls == []


@MODES
def test_invalid_indexes_are_ignored_and_omitted_rows_keep_stock_order(mode):
    provider = _provider(mode)
    provider.set_prefetch_ordering_stage(
        lambda q, c, r: [2, 2, 99, -1, "0", True], timeout_seconds=2.0
    )

    assert _rendered_order(provider.prefetch(QUERY)) == ["charlie", "alpha", "bravo"]


@MODES
def test_replacing_the_stage_keeps_the_in_flight_slot(mode):
    provider = _provider(mode)
    release = threading.Event()
    calls = []

    def slow(query, candidates, remaining):
        calls.append("slow")
        release.wait(5)
        return [2, 1, 0]

    provider.set_prefetch_ordering_stage(slow, timeout_seconds=0.2)
    assert _rendered_order(provider.prefetch(QUERY)) == list(TOPICS)

    provider.set_prefetch_ordering_stage(lambda q, c, r: calls.append("fast") or [2, 1, 0],
                                         timeout_seconds=0.2)
    assert _rendered_order(provider.prefetch(QUERY)) == list(TOPICS)
    provider.set_prefetch_ordering_stage(None, timeout_seconds=0.2)
    provider.set_prefetch_ordering_stage(lambda q, c, r: calls.append("again") or [2, 1, 0],
                                         timeout_seconds=0.2)
    assert _rendered_order(provider.prefetch(QUERY)) == list(TOPICS)
    assert calls == ["slow"], "a replaced stage must not start while the old call runs"

    release.set()
    _wait_until_idle(provider)
    assert _rendered_order(provider.prefetch(QUERY)) == list(reversed(TOPICS))


@MODES
def test_lazy_result_is_consumed_inside_the_deadline(mode):
    provider = _provider(mode)

    def lazy(query, candidates, remaining):
        def gen():
            time.sleep(1.0)
            yield from (2, 1, 0)
        return gen()

    provider.set_prefetch_ordering_stage(lazy, timeout_seconds=0.2)
    started = time.monotonic()
    block = provider.prefetch(QUERY)

    assert time.monotonic() - started < 0.8
    assert _rendered_order(block) == list(TOPICS)


@MODES
def test_lazy_result_that_raises_renders_the_stock_order(mode):
    provider = _provider(mode)

    def broken_lazy(query, candidates, remaining):
        def gen():
            yield 2
            raise RuntimeError("iteration failed")
        return gen()

    provider.set_prefetch_ordering_stage(broken_lazy, timeout_seconds=2.0)

    assert _rendered_order(provider.prefetch(QUERY)) == list(TOPICS)


@MODES
def test_stage_sees_the_callers_context_variables(mode):
    import contextvars

    marker = contextvars.ContextVar("prefetch_stage_marker", default="unscoped")
    provider = _provider(mode)
    seen = []

    def read_marker(query, candidates, remaining):
        seen.append(marker.get())
        return [2, 1, 0]

    provider.set_prefetch_ordering_stage(read_marker, timeout_seconds=2.0)
    token = marker.set("profile-a")
    try:
        block = provider.prefetch(QUERY)
    finally:
        marker.reset(token)

    assert seen == ["profile-a"]
    assert _rendered_order(block) == list(reversed(TOPICS))


def test_result_finishing_after_the_deadline_is_discarded():
    from mnemosyne_hermes import _PrefetchOrderingStage

    started = threading.Event()
    release = threading.Event()

    def ordering(query, candidates, remaining):
        started.set()
        release.wait(5)
        return [1, 0]

    stage = _PrefetchOrderingStage(ordering, 5.0, threading.Lock())
    deadline = time.monotonic() + 0.3
    worker = threading.Thread(target=lambda: setattr(worker, "result", stage.run("q", (), deadline)))
    worker.start()
    assert started.wait(2)
    time.sleep(0.4)
    release.set()
    worker.join(5)

    assert worker.result is None


def test_worker_that_starts_after_the_deadline_skips_the_call(monkeypatch):
    import mnemosyne_hermes
    from mnemosyne_hermes import _PrefetchOrderingStage

    calls = []
    worker_done = threading.Event()
    real_thread = threading.Thread

    class LateThread(real_thread):
        def run(self):
            time.sleep(0.3)
            try:
                super().run()
            finally:
                worker_done.set()

    monkeypatch.setattr(mnemosyne_hermes.threading, "Thread", LateThread)
    stage = _PrefetchOrderingStage(lambda q, c, r: calls.append(r) or [0], 5.0, threading.Lock())

    assert stage.run("q", (), time.monotonic() + 0.1) is None
    assert worker_done.wait(5), "the late worker did not finish"

    assert calls == [], "the callable must not run once the deadline has passed"
    assert stage._in_flight.acquire(blocking=False), "the slot must be released"
    stage._in_flight.release()


def test_canonical_priority_is_preserved():
    from mnemosyne_hermes import _apply_prefetch_ordering

    rows = [
        {"content": "canonical", "_prefetch_canonical_priority": True},
        {"content": "first"},
        {"content": "second"},
    ]

    ordered = _apply_prefetch_ordering(rows, [2, 1, 0])

    assert [row["content"] for row in ordered] == ["canonical", "second", "first"]


def test_registration_validates_arguments():
    provider = MnemosyneMemoryProvider()
    with pytest.raises(TypeError):
        provider.set_prefetch_ordering_stage("not callable", timeout_seconds=1.0)
    for bad in (0, -1, float("nan"), float("inf"), "x"):
        with pytest.raises(ValueError):
            provider.set_prefetch_ordering_stage(lambda q, c, r: None, timeout_seconds=bad)
    provider.set_prefetch_ordering_stage(lambda q, c, r: None, timeout_seconds=1.0)
    provider.set_prefetch_ordering_stage(None, timeout_seconds=1.0)
    assert provider._prefetch_ordering_stage is None

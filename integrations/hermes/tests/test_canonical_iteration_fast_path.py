"""The iteration-mark predicate must not scan text that has no iteration mark."""

import itertools

import pytest

import mnemosyne_hermes as provider


def _full_scan_match(query, body):
    """Evaluate the predicate with the mark-free shortcut disabled."""

    class _AlwaysMarked(str):
        def __contains__(self, item):
            return True if item == "\u3005" else super().__contains__(item)

    # Only the shortcut sees the str subclass: _strip_prefetch_prefix returns
    # plain str, so the rest of the predicate reads the real text.
    return provider._canonical_iteration_recall_match(_AlwaysMarked(query), body)


def test_mark_free_text_is_not_scanned(monkeypatch):
    def fail(_content):
        raise AssertionError("scanned text without an iteration mark")

    monkeypatch.setattr(provider, "_canonical_iteration_runs", fail)
    assert provider._canonical_iteration_recall_match("deploy the gateway", "gateway notes")
    assert provider._canonical_iteration_recall_match("\u90e8\u7f72\u8ba1\u5212", "\u90e8\u7f72")


@pytest.mark.parametrize(
    "query, body",
    [("\u4f50\u3005\u91ce", "plain"), ("plain", "\u4f50\u3005\u6728")],
)
def test_a_mark_on_either_side_still_scans(monkeypatch, query, body):
    seen = []
    real = provider._canonical_iteration_runs
    monkeypatch.setattr(
        provider, "_canonical_iteration_runs", lambda c: seen.append(c) or real(c)
    )
    provider._canonical_iteration_recall_match(query, body)
    assert seen


def test_shortcut_agrees_with_the_full_scan():
    alphabet = ["\u4f50", "\u91ce", "\u6728", "\u30ab", "a", " "]
    texts = ["".join(t) for n in (1, 2, 3) for t in itertools.product(alphabet, repeat=n)]
    for query, body in itertools.product(texts[::3], texts[::5]):
        assert provider._canonical_iteration_recall_match(query, body) is True
        assert _full_scan_match(query, body) is True


@pytest.mark.parametrize("query, body", [(None, "x"), ("x", None), (None, None)])
def test_missing_text_still_matches(query, body):
    assert provider._canonical_iteration_recall_match(query, body) is True

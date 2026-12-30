"""Near-duplicates must not starve polyphonic recall of distinct matches (#1283).

A family of near-duplicates that outranks every other note fills the vector
voice's candidate window. Diversity selection keeps one of them, and the
distinct notes ranked behind the family have to fill the remaining slots.

The refill is append-only and bounded: results of the first pass stay, each
voice that filled its window is asked once more for a wider one, and a family
longer than that wider window still leaves recall short.
"""
import contextlib
import sqlite3
from unittest.mock import DEFAULT, patch

import numpy as np
import pytest

import mnemosyne.core.beam as bm

DUPLICATES = 60
DISTINCT = 20
TOP_K = 10
# Beam over-fetches 2 * top_k, which is also the first per-voice window here.
WINDOW = 20
REFILL_WINDOW = 8 * WINDOW
FAMILY = "The user prefers dark mode in the code editor at night"
# A second family, further from the query than every distinct note.
RECENT_FAMILY = "Yesterday our build server finished its nightly release job early"
# Nested word sets. A and C overlap by exactly 0.8, which the strict diversity
# rule keeps apart; B overlaps both by more and would suppress them if picked.
A = "a b c d e f g h i j"
B = "a b c d e f g h i"
C = "a b c d e f g h"
OTHER = "other-session"
# Two working notes just inside the first window, and their episodic summary
# just outside it.
SOURCES = ["source1 kilo1 lima1 mike1 november1", "source2 kilo2 lima2 mike2 november2"]
SUMMARY = "summary oscar papa quebec romeo"


def _distinct(i):
    # Distinct words per row so the diversity re-rank keeps every one.
    return f"record{i} alpha{i} bravo{i} charlie{i} delta{i}"


def _foreign(i):
    return f"foreign{i} echo{i} foxtrot{i} golf{i} hotel{i}"


def _vector_for(text):
    # The family sits on the query. Distinct note i is strictly further away
    # than note i - 1, so the expected order has no ties outside the family.
    # Foreign notes are closer than every distinct note.
    flips = {B: 28, C: 8}.get(text, 0)
    if text.startswith("record"):
        flips = 8 + int(text.split()[0].removeprefix("record"))
    elif text.startswith("foreign"):
        flips = 2
    elif text.startswith(RECENT_FAMILY):
        flips = 40
    elif text in SOURCES:
        flips = 2 + SOURCES.index(text)
    elif text == SUMMARY:
        flips = 4
    vector = np.ones(384, dtype=np.float32)
    if flips:
        vector[-flips:] = -1
    return vector / np.linalg.norm(vector)


@pytest.fixture
def beam(tmp_path, monkeypatch):
    monkeypatch.setattr(bm._embeddings, "available", lambda: True)
    monkeypatch.setattr(bm._embeddings, "embed_query", lambda text: _vector_for(FAMILY))
    monkeypatch.setattr(bm._embeddings, "embed",
                        lambda texts: np.stack([_vector_for(text) for text in texts]))
    monkeypatch.setenv("MNEMOSYNE_POLYPHONIC_RECALL", "1")
    monkeypatch.delenv("MNEMOSYNE_CROSS_SESSION", raising=False)
    # Only the vector voice: the others would add rows and hide a short vector voice.
    for voice in ("TEMPORAL", "GRAPH", "FACT"):
        monkeypatch.setenv(f"MNEMOSYNE_VOICE_{voice}", "0")
    monkeypatch.delenv("MNEMOSYNE_VOICE_VECTOR", raising=False)
    return bm.BeamMemory(session_id="refill-session", db_path=tmp_path / "memory.db")


@pytest.fixture(params=["working", "episodic"])
def tier(request):
    if request.param == "episodic":
        pytest.importorskip("sqlite_vec")
    return request.param


def _all_voices(monkeypatch):
    for voice in ("TEMPORAL", "GRAPH", "FACT"):
        monkeypatch.setenv(f"MNEMOSYNE_VOICE_{voice}", "1")


def _save(beam, tier, texts):
    for text in texts:
        if tier == "working":
            beam.remember(text, source="user", dedupe=False)
        else:
            beam.consolidate_to_episodic(text, [], source="user")


def _seed(beam, tier, duplicates, distinct=DISTINCT):
    texts = [f"{FAMILY} {i}" for i in range(duplicates)]
    texts += [_distinct(i) for i in range(distinct)]
    _save(beam, tier, texts)
    stored = beam.conn.execute(f"SELECT COUNT(*) FROM {tier}_memory").fetchone()[0]
    assert stored == len(texts)


@contextlib.contextmanager
def _voice_calls(beam):
    engine = beam._get_polyphonic_engine()
    with contextlib.ExitStack() as stack:
        yield {
            name: stack.enter_context(
                patch.object(engine, f"_{name}_voice", wraps=getattr(engine, f"_{name}_voice")))
            for name in ("vector", "temporal", "graph", "fact")
        }


def _limits(spy):
    return [call.kwargs["limit"] for call in spy.call_args_list]


def _score_weights(rows):
    # Beam scales every fused score by the same veracity weight in these
    # fixtures, so first-pass and refilled rows must share one ratio.
    return [row["score"] / sum(row["voice_scores"].values()) for row in rows]


def test_distinct_notes_fill_the_slots_behind_a_duplicate_family(beam, tier):
    _seed(beam, tier, DUPLICATES)

    results = beam.recall("dark mode editor", top_k=TOP_K)

    assert len(results) == TOP_K
    assert len({row["id"] for row in results}) == TOP_K
    assert {row["tier"] for row in results} == {tier}
    contents = [row["content"] for row in results]
    assert contents[0].startswith(FAMILY)
    assert contents[1:] == [_distinct(i) for i in range(TOP_K - 1)]
    scores = [row["score"] for row in results]
    assert scores == sorted(scores, reverse=True)


def test_distinct_notes_alone_already_fill_top_k(beam, tier):
    _seed(beam, tier, 0)

    with _voice_calls(beam) as calls:
        results = beam.recall("dark mode editor", top_k=TOP_K)

    assert {row["tier"] for row in results} == {tier}
    assert [row["content"] for row in results] == [_distinct(i) for i in range(TOP_K)]
    assert _limits(calls["vector"]) == [WINDOW]


def test_a_filled_request_is_not_widened(beam, tier):
    # 11 duplicates leave nine distinct notes in the first window: enough for
    # the caller, though short of the 2 * top_k the engine was asked for.
    _seed(beam, tier, 11)

    with _voice_calls(beam) as calls:
        results = beam.recall("dark mode editor", top_k=TOP_K)

    contents = [row["content"] for row in results]
    assert contents[0].startswith(FAMILY)
    assert contents[1:] == [_distinct(i) for i in range(TOP_K - 1)]
    assert _limits(calls["vector"]) == [WINDOW]


@pytest.mark.parametrize("top_k", [2, 10])
def test_refill_keeps_first_pass_results_from_mixed_voices(beam, monkeypatch, top_k):
    # B is the temporal voice's only hit and sits just outside the vector
    # window. Fusing it again from a wider window would rank it first and
    # suppress both A and C.
    _all_voices(monkeypatch)
    _save(beam, "working", [A] * 19 + [C, B])
    beam.conn.execute(
        "UPDATE working_memory SET timestamp = '2020-01-01T00:00:00' WHERE content <> ?", (B,))
    beam.conn.commit()

    with _voice_calls(beam) as calls:
        results = beam.recall("recent", top_k=top_k)

    assert [row["content"] for row in results] == [A, C]
    assert _limits(calls["vector"]) == ([WINDOW] if top_k == 2 else [WINDOW, REFILL_WINDOW])
    # The temporal voice did not fill its window, so its first answer is reused.
    assert [calls[name].call_count for name in ("temporal", "graph", "fact")] == [1, 1, 1]


def test_refill_asks_each_full_voice_once_more(beam, monkeypatch):
    # Newest rows are the family, so both limited voices fill their window with it.
    _all_voices(monkeypatch)
    _save(beam, "working", [_distinct(i) for i in range(DISTINCT)])
    _save(beam, "working", [f"{FAMILY} {i}" for i in range(DUPLICATES)])

    with _voice_calls(beam) as calls:
        results = beam.recall("recent dark mode editor", top_k=TOP_K)

    assert len(results) == TOP_K
    assert sum(row["content"].startswith(FAMILY) for row in results) == 1
    assert _limits(calls["vector"]) == [WINDOW, REFILL_WINDOW]
    assert _limits(calls["temporal"]) == [WINDOW, REFILL_WINDOW]
    assert [calls[name].call_count for name in ("graph", "fact")] == [1, 1]
    # Each voice contributes to a refilled note exactly once.
    for row in results[1:]:
        assert sorted(row["voice_scores"]) == ["temporal", "vector"]
    assert _score_weights(results) == pytest.approx([_score_weights(results)[0]] * TOP_K)


def test_failed_temporal_refill_keeps_first_pass(beam, monkeypatch):
    monkeypatch.setenv("MNEMOSYNE_VOICE_VECTOR", "0")
    monkeypatch.setenv("MNEMOSYNE_VOICE_TEMPORAL", "1")
    _save(beam, "working", [f"{FAMILY} {i}" for i in range(WINDOW - 1)] + [A])

    with _voice_calls(beam) as calls:
        calls["temporal"].side_effect = [DEFAULT, sqlite3.OperationalError("refill failed")]
        results = beam.recall("recent", top_k=TOP_K)

    assert _limits(calls["temporal"]) == [WINDOW, REFILL_WINDOW]
    assert len(results) == 2
    assert any(row["content"] == A for row in results)
    assert any(row["content"].startswith(FAMILY) for row in results)


def test_failed_refill_hydration_keeps_first_pass(beam, tier):
    _seed(beam, tier, DUPLICATES, distinct=3)
    engine = beam._get_polyphonic_engine()
    healthy = beam.recall("dark mode editor", top_k=3)
    assert [row["content"] for row in healthy[1:]] == [_distinct(0), _distinct(1)]

    reads = 0

    def fail_refill_read(sql, *args, **kwargs):
        nonlocal reads
        if sql.startswith(f"SELECT id, content FROM {tier}_memory WHERE id IN"):
            reads += 1
            if reads == 2:
                raise sqlite3.OperationalError("refill content read failed")
        return DEFAULT

    with patch.object(engine, "conn", wraps=beam.conn) as conn:
        conn.execute.side_effect = fail_refill_read
        results = beam.recall("dark mode editor", top_k=3)

    assert reads == 2
    assert [row["id"] for row in results] == [healthy[0]["id"]]


def test_refill_allows_an_absent_optional_tier(beam):
    _seed(beam, "working", DUPLICATES, distinct=3)
    engine = beam._get_polyphonic_engine()
    # Simulate a standalone store with only working memory in the temporary DB.
    beam.conn.execute("DROP TABLE episodic_memory")

    results = engine.recall("dark mode editor", _vector_for(FAMILY), top_k=3)

    assert [row.content for row in results[1:]] == [_distinct(0), _distinct(1)]


def test_refill_preserves_first_vector_fallback(beam):
    pytest.importorskip("sqlite_vec")
    _seed(beam, "working", DUPLICATES)
    _save(beam, "episodic", [SUMMARY])
    # Only the first ANN query fails. The wider query can use the fast path.
    with patch.object(bm, "_vec_search_with_blobs", wraps=bm._vec_search_with_blobs,
                      side_effect=[sqlite3.OperationalError("first query failed"), DEFAULT]) as search:
        results = beam.recall("dark mode editor", top_k=TOP_K)

    assert search.call_count == 2
    assert len(results) == TOP_K
    assert beam._last_polyphonic_fallback == {"em": True, "wm": False}
    beam.recall("dark mode editor", top_k=TOP_K)
    assert beam._last_polyphonic_fallback == {"em": False, "wm": False}


def test_refill_selection_stops_at_engine_top_k(beam):
    _seed(beam, "working", DUPLICATES)
    engine = beam._get_polyphonic_engine()
    results = engine.recall("dark mode editor", _vector_for(FAMILY), top_k=8, min_results=4)

    assert len(results) == 8
    assert results[0].content.startswith(FAMILY)
    assert [row.content for row in results[1:]] == [_distinct(i) for i in range(7)]


def test_refilled_note_keeps_its_true_rank_and_sorts_by_score(beam, monkeypatch):
    # One family fills the vector window and another the temporal window. The
    # only unseen note is ranked 21st by both voices, so its two 1/81 shares
    # outscore the 1/61 of each first-pass result, which must still be returned.
    _all_voices(monkeypatch)
    _save(beam, "working", [f"{FAMILY} {i}" for i in range(WINDOW)])
    _save(beam, "working", [_distinct(0)])
    _save(beam, "working", [f"{RECENT_FAMILY} {i}" for i in range(WINDOW)])
    beam.conn.execute(
        "UPDATE working_memory SET timestamp = '2020-01-01T00:00:00' WHERE content LIKE ?",
        (f"{FAMILY}%",))
    beam.conn.commit()

    results = beam.recall("recent dark mode editor", top_k=TOP_K)

    contents = [row["content"] for row in results]
    assert contents[0] == _distinct(0)
    assert contents[1].startswith(FAMILY) and contents[2].startswith(RECENT_FAMILY)
    assert len(results) == 3
    assert results[0]["voice_scores"] == {
        "vector": pytest.approx(1 / 81), "temporal": pytest.approx(1 / 81)}
    assert [sum(row["voice_scores"].values()) for row in results] == pytest.approx(
        [2 / 81, 1 / 61, 1 / 61])
    assert _score_weights(results) == pytest.approx([_score_weights(results)[0]] * 3)


def test_refilled_summary_that_replaces_its_sources_does_not_shrink_recall(beam):
    # The window holds the family and two working notes. The first unseen
    # candidate is the episodic summary of those two notes, and its stated
    # veracity outweighs them, so cross-tier dedup drops both sources. The
    # distinct notes behind the summary have to take their place.
    pytest.importorskip("sqlite_vec")
    _save(beam, "working", [f"{FAMILY} {i}" for i in range(WINDOW - 2)])
    sources = [beam.remember(text, source="user", dedupe=False) for text in SOURCES]
    beam.consolidate_to_episodic(SUMMARY, sources, source="user", veracity="stated", tier=1)
    _save(beam, "working", [_distinct(i) for i in range(6)])

    results = beam.recall("dark mode editor", top_k=4)

    contents = [row["content"] for row in results]
    assert contents[0].startswith(FAMILY)
    assert contents[1:] == [SUMMARY, _distinct(0), _distinct(1)]
    assert [row["tier"] for row in results] == ["working", "episodic", "working", "working"]


def test_refilled_summary_that_replaces_many_notes_is_backfilled_from_the_window(beam):
    # The summary also covers four refilled notes. Dedup removes all six, more
    # than the spare results a 2 * top_k cut would leave, so the unlinked notes
    # already retrieved in the wider window take their place.
    pytest.importorskip("sqlite_vec")
    _save(beam, "working", [f"{FAMILY} {i}" for i in range(WINDOW - 2)])
    linked = SOURCES + [_distinct(i) for i in range(4)]
    linked_ids = [beam.remember(text, source="user", dedupe=False) for text in linked]
    beam.consolidate_to_episodic(SUMMARY, linked_ids, source="user", veracity="stated", tier=1)
    _save(beam, "working", [_distinct(i) for i in range(4, 10)])

    with _voice_calls(beam) as calls:
        results = beam.recall("dark mode editor", top_k=4)

    contents = [row["content"] for row in results]
    assert contents[0].startswith(FAMILY)
    assert contents[1:] == [SUMMARY, _distinct(4), _distinct(5)]
    assert _limits(calls["vector"]) == [WINDOW, REFILL_WINDOW]


def test_late_stronger_source_keeps_earlier_sources_of_the_same_summary(beam):
    # The summary beats its first six sources, but the next source wins
    # after Beam applies veracity weights. All its sources remain eligible.
    pytest.importorskip("sqlite_vec")
    _save(beam, "working", [f"{FAMILY} {i}" for i in range(WINDOW - 2)])
    linked = SOURCES + [_distinct(i) for i in range(4)]
    ids = [beam.remember(text, source="user", veracity="tool", dedupe=False) for text in linked]
    ids.append(beam.remember(_distinct(4), source="user", veracity="stated", dedupe=False))
    beam.consolidate_to_episodic(SUMMARY, ids, source="user", veracity="unknown", tier=1)

    results = beam.recall("dark mode editor", top_k=4)

    assert results[0]["content"].startswith(FAMILY)
    assert [row["content"] for row in results[1:]] == [_distinct(4), *SOURCES]


def test_refill_stays_inside_the_callers_session(beam, tier):
    other = bm.BeamMemory(session_id=OTHER, db_path=beam.db_path)
    _save(other, tier, [_foreign(i) for i in range(DISTINCT)])
    _save(beam, tier, [f"{FAMILY} {i}" for i in range(DUPLICATES)])
    _save(beam, tier, [_distinct(i) for i in range(3)])

    results = beam.recall("dark mode editor", top_k=TOP_K)

    contents = [row["content"] for row in results]
    assert contents[0].startswith(FAMILY)
    assert contents[1:] == [_distinct(i) for i in range(3)]
    assert {row["session_id"] for row in results} == {beam.session_id}


def test_fewer_distinct_notes_than_top_k_are_not_padded(beam, tier):
    _seed(beam, tier, DUPLICATES, distinct=4)

    results = beam.recall("dark mode editor", top_k=TOP_K)

    contents = [row["content"] for row in results]
    assert contents[0].startswith(FAMILY)
    assert contents[1:] == [_distinct(i) for i in range(4)]


def test_a_family_longer_than_the_refill_window_leaves_recall_short(beam, tier):
    # The bound is on purpose: distinct notes behind REFILL_WINDOW duplicates
    # stay out of reach, and the wider window is requested only once.
    _seed(beam, tier, REFILL_WINDOW)

    with _voice_calls(beam) as calls:
        results = beam.recall("dark mode editor", top_k=TOP_K)

    assert len(results) == 1
    assert results[0]["content"].startswith(FAMILY)
    assert _limits(calls["vector"]) == [WINDOW, REFILL_WINDOW]


def test_direct_engine_call_refills_up_to_its_own_top_k(beam):
    _seed(beam, "working", DUPLICATES)
    engine = beam._get_polyphonic_engine()

    results = engine.recall("dark mode editor", _vector_for(FAMILY), top_k=TOP_K)

    assert len(results) == TOP_K
    assert results[0].content.startswith(FAMILY)
    assert [r.content for r in results[1:]] == [_distinct(i) for i in range(TOP_K - 1)]
    # One contribution per voice, at the note's rank in the wider window.
    for i, result in enumerate(results[1:]):
        assert result.voice_scores == {"vector": pytest.approx(1 / (60 + DUPLICATES + 1 + i))}
        assert result.combined_score == pytest.approx(1 / (60 + DUPLICATES + 1 + i))

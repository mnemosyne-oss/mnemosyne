"""Tests for fact_recall() ranking + content (raw `facts` source).

Covers the fix where fact hits were scored by a flat stored confidence (the FTS
rank was discarded) and surfaced with only the object as content. After the fix:

  * content is the full subject-predicate-object triple, and
  * the score reflects FTS relevance (rank position) combined with confidence,
    so two equal-confidence facts no longer collapse to the same score.
"""
from __future__ import annotations

import json
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path

import pytest

from mnemosyne.core.beam import BeamMemory


def _insert_fact(beam, fact_id, subject, predicate, obj, confidence, *, source_msg_id="msg1"):
    beam.conn.execute(
        "INSERT INTO facts (fact_id, session_id, subject, predicate, object, "
        "timestamp, source_msg_id, confidence) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (fact_id, "test", subject, predicate, obj,
         "2026-01-01T00:00:00", source_msg_id, confidence),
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


@pytest.fixture
def filtered_fact_memory(tmp_path, monkeypatch):
    monkeypatch.setenv("MNEMOSYNE_FACT_RECALL_ENABLED", "1")
    monkeypatch.setenv("MNEMOSYNE_POLYPHONIC_RECALL", "0")
    monkeypatch.setenv("MNEMOSYNE_NO_EMBEDDINGS", "1")
    return BeamMemory(session_id="test", db_path=tmp_path / "facts.db")


@pytest.mark.parametrize(
    ("filters", "expected"),
    [
        ({"from_date": "2026-09-11"}, {"working", "episodic", "later", "other-source"}),
        ({"to_date": "2026-09-11"}, {"working", "episodic", "earlier", "other-source"}),
        ({"source": " decision "}, {"working", "episodic", "earlier", "later"}),
        (
            {"from_date": "2026-09-11", "to_date": "2026-09-11", "source": " decision "},
            {"working", "episodic"},
        ),
    ],
    ids=["from-date", "to-date", "exact-source", "combined"],
)
def test_opt_in_fact_merge_filters_by_the_source_memory(filtered_fact_memory, filters, expected):
    beam = filtered_fact_memory
    memory_ids = {}
    fixtures = (
        ("working", "The guide stored the paper ledger in the north cabinet.",
         "2026-09-11T23:59:59.500000+00:00", " decision "),
        ("earlier", "The assistant placed the blue envelope on the reception desk.",
         "2026-09-10T12:00:00+00:00", " decision "),
        ("later", "The supervisor checked the backup copy before breakfast.",
         "2026-09-12T00:00:00+00:00", " decision "),
        ("other-source", "The secretary sealed the inventory folder in the office.",
         "2026-09-11T12:00:00+00:00", "decision"),
    )
    for fact_id, content, timestamp, source in fixtures:
        mid = beam.remember(content, source=source, scope="global")
        assert mid
        memory_ids[fact_id] = mid
    beam.conn.executemany(
        "UPDATE working_memory SET timestamp=? WHERE id=?",
        [(timestamp, memory_ids[fact_id]) for fact_id, _, timestamp, _ in fixtures],
    )
    memory_ids["episodic"] = beam.consolidate_to_episodic(
        "The researcher filed trip receipts in a brown folder.",
        [], source=" decision ", scope="global", event_timestamp="2026-09-09T12:00:00+00:00",
    )
    assert memory_ids["episodic"]
    beam.conn.execute(
        "UPDATE episodic_memory SET timestamp=? WHERE id=?",
        ("2026-09-11T12:00:00+00:00", memory_ids["episodic"]),
    )
    # A legacy message index is ambiguous even if an imported row has that ID.
    beam.conn.execute(
        "INSERT INTO working_memory(id,content,source,timestamp,session_id,scope) "
        "VALUES ('42','A small storage cabinet',?,'2026-09-11T12:00:00+00:00','test','global')",
        (" decision ",),
    )
    all_sources = {**memory_ids, "unlinked": None, "legacy": "42"}
    for fact_id, mid in all_sources.items():
        _insert_fact(beam, fact_id, "orchid", "catalogued", fact_id, 0.8, source_msg_id=mid)

    def merged_fact_ids(**kwargs):
        return {row["id"] for row in beam.recall("orchid", top_k=10, _track_recall=False, **kwargs)
                if row["tier"] == "fact"}

    assert merged_fact_ids() == {f"cf_{fact_id}" for fact_id in all_sources}
    assert merged_fact_ids(**filters) == {f"cf_{fact_id}" for fact_id in expected}


@pytest.mark.parametrize("use_fts", [True, False], ids=["fts", "like"])
def test_opt_in_fact_source_filter_runs_before_the_raw_fact_cap(filtered_fact_memory, use_fts):
    beam = filtered_fact_memory
    excluded = beam.remember("A copy of the receipt was filed in the cabinet.", source="archive")
    eligible = beam.remember("The final draft rests next to the window.", source="decision")
    assert excluded and eligible
    for i in range(35):
        _insert_fact(beam, f"archive-{i}", "orchid orchid orchid", "listed", str(i), 0.8,
                     source_msg_id=excluded)
    _insert_fact(beam, "wanted", "orchid", "catalogued", "with plant taxonomy notes", 0.8,
                 source_msg_id=eligible)
    if not use_fts:
        beam.conn.execute("DROP TABLE fts_facts")
    # A quoted FTS term cannot match the literal LIKE pattern.
    query = '"orchid"' if use_fts else "orchid"
    unfiltered = beam.recall(query, top_k=10)
    assert len(unfiltered) == 10 and all(row["id"].startswith("cf_archive-") for row in unfiltered)
    assert [row["id"] for row in beam.recall(query, top_k=10, source="decision")] == ["cf_wanted"]


def test_opt_in_fact_filters_require_full_consolidated_provenance(filtered_fact_memory):
    from mnemosyne.core.veracity_consolidation import VeracityConsolidator

    beam = filtered_fact_memory
    valid = beam.remember(
        "A copy of the receipt was filed in the cabinet.", source="decision", memory_id="42",
    )
    other_tag = beam.remember("The final draft rests next to the window.", source="archive")
    other_date = beam.remember("I returned the key to the cabinet yesterday.", source="decision")
    assert valid == "42" and other_tag and other_date
    beam.conn.executemany(
        "UPDATE working_memory SET timestamp=? WHERE id=?",
        [
            ("2026-09-11T12:00:00", valid),
            ("2026-09-11T12:00:00", other_tag),
            ("2026-09-10T12:00:00", other_date),
        ],
    )
    beam.conn.commit()
    consolidator = VeracityConsolidator(conn=beam.conn, db_path=beam.db_path, federation_probe=False)
    consolidator.consolidate_fact("Orchid", "was filed as", "eligible", "verified", valid)
    for label, second_source in (("mixed-tag", other_tag), ("mixed-date", other_date), ("partial", None)):
        consolidator.consolidate_fact("Orchid", "was filed as", label, "verified", valid)
        consolidator.consolidate_fact("Orchid", "was filed as", label, "verified", second_source)

    assert len(beam.recall("orchid", top_k=10)) == 4
    rows = beam.recall("orchid", top_k=10, from_date="2026-09-11", source="decision")
    assert [row["content"] for row in rows] == ["Orchid was filed as eligible"]


def test_filtered_facts_follow_recall_session_visibility(filtered_fact_memory):
    beam = filtered_fact_memory
    own = beam.remember("A copy of the receipt was filed in the cabinet.", source="decision", scope="session")
    shared = beam.remember("The final draft rests next to the window.", source="decision", scope="global")
    private = beam.remember("The key was returned to the cabinet yesterday.", source="decision", scope="session")
    assert own and shared and private
    beam.conn.execute("UPDATE working_memory SET session_id='other' WHERE id IN (?, ?)", (shared, private))
    for label, mid in (("own", own), ("shared", shared), ("private", private)):
        _insert_fact(beam, label, "orchid", "catalogued", label, 0.8, source_msg_id=mid)

    def recall_ids(cross_session):
        return {row["id"] for row in beam.recall("orchid", source="decision", _cross_session=cross_session)}

    assert recall_ids(False) == {"cf_own", "cf_shared"}
    assert recall_ids(True) == {"cf_own", "cf_shared", "cf_private"}


@pytest.mark.parametrize(
    ("write_filters", "excluded"),
    [
        pytest.param({}, set(), id="scope-only"),
        pytest.param({"source": "decision"}, {"other-author"}, id="scope-and-source"),
        pytest.param({"from_date": "2026-09-11"}, {"other-channel"}, id="scope-and-date"),
        pytest.param(
            {"source": "decision", "from_date": "2026-09-11"},
            {"other-author", "other-channel"},
            id="scope-source-and-date",
        ),
    ],
)
@pytest.mark.parametrize(
    ("scope_filters", "expected"),
    [
        ({"channel_id": "project"}, {"target", "other-author"}),
        ({"author_id": "alice"}, {"target", "other-channel"}),
        ({"author_type": "human"}, {"target", "other-channel"}),
        ({"channel_id": "project", "author_id": "alice", "author_type": "human"}, {"target"}),
    ],
)
def test_filtered_fact_merge_matches_channel_and_author_filters(
    filtered_fact_memory, scope_filters, expected, write_filters, excluded,
):
    beam = filtered_fact_memory
    sources = (
        ("target", "A copy of the receipt was filed in the cabinet.", "other", "project", "alice", "human"),
        ("other-author", "The final draft rests next to the window.", "test", "project", "bob", "agent"),
        ("other-channel", "The key was returned to the cabinet yesterday.", "test", "elsewhere", "alice", "human"),
    )
    source_updates = []
    for label, content, session, channel, author, author_type in sources:
        source = "archive" if label == "other-author" else "decision"
        timestamp = "2026-09-10T12:00:00" if label == "other-channel" else "2026-09-11T12:00:00"
        if label == "target":
            parent = beam.consolidate_to_episodic(content, [], source=source, scope="session")
            table = "episodic_memory"
        else:
            parent = beam.remember(content, source=source, scope="session")
            table = "working_memory"
        assert parent
        source_updates.append((table, (session, channel, author, author_type, timestamp, parent)))
        _insert_fact(beam, label, "orchid", "catalogued", label, 0.8, source_msg_id=parent)
        beam.veracity_consolidator.consolidate_fact("Orchid", "was filed as", label, "verified", parent)

    # Backdate only after the writes so a later remember() cannot trim an earlier fixture.
    for table, values in source_updates:
        beam.conn.execute(
            f"UPDATE {table} SET session_id=?, channel_id=?, author_id=?, author_type=?, timestamp=? WHERE id=?",
            values,
        )
    beam.conn.commit()

    recalled = beam.recall(
        "orchid", top_k=10, _cross_session=False, _track_recall=False, **scope_filters, **write_filters,
    )
    assert {row["content"] for row in recalled if row["tier"] == "fact"} == {
        f"{prefix} {label}" for prefix in ("orchid catalogued", "Orchid was filed as") for label in expected - excluded
    }


@pytest.mark.parametrize("tier", ["working", "episodic"])
def test_filtered_fact_recall_requires_active_source_memories(filtered_fact_memory, tier):
    from mnemosyne.core.veracity_consolidation import VeracityConsolidator

    beam = filtered_fact_memory
    active = beam.remember("A copy of the receipt was filed in the cabinet.", source="decision")
    assert active
    consolidator = VeracityConsolidator(conn=beam.conn, db_path=beam.db_path, federation_probe=False)
    _insert_fact(beam, "active", "orchid", "catalogued", "active", 0.8, source_msg_id=active)
    for reason in ("expired", "superseded"):
        content = f"The signed {reason} paperwork was filed in the drawer."
        parent = (
            beam.remember(content, source="decision") if tier == "working"
            else beam.consolidate_to_episodic(content, [], source="decision")
        )
        assert parent
        beam.conn.execute(
            f"UPDATE {tier}_memory SET valid_until=?, superseded_by=? WHERE id=?",
            ("2000-01-01T00:00:00Z" if reason == "expired" else None,
             active if reason == "superseded" else None, parent),
        )
        _insert_fact(beam, reason, "orchid", "catalogued", reason, 0.8, source_msg_id=parent)
        consolidator.consolidate_fact("Orchid", "was filed as", reason, "verified", parent)

    assert len(beam.fact_recall("orchid")) == 5
    assert [row["fact_id"] for row in beam.fact_recall("orchid", source="decision")] == ["active"]


def test_filtered_facts_keep_repeated_attributed_mentions(filtered_fact_memory):
    from mnemosyne.core.veracity_consolidation import VeracityConsolidator

    beam = filtered_fact_memory
    parent = beam.remember("The final draft rests next to the window.", source="decision")
    assert parent
    consolidator = VeracityConsolidator(conn=beam.conn, db_path=beam.db_path, federation_probe=False)
    for source in (parent, parent):
        consolidator.consolidate_fact("Orchid", "was filed as", "eligible", "verified", source)
    for source in (parent, parent, None):
        consolidator.consolidate_fact("Orchid", "was filed as", "partial", "verified", source)

    assert {row["content"] for row in beam.fact_recall("orchid")} == {
        "Orchid was filed as eligible", "Orchid was filed as partial",
    }
    assert [row["content"] for row in beam.fact_recall("orchid", source="decision")] == [
        "Orchid was filed as eligible",
    ]


def test_forget_removes_all_attributed_mentions_from_one_source(filtered_fact_memory):
    beam = filtered_fact_memory
    removed = beam.remember("A copy of the receipt was filed in the cabinet.", source="decision")
    remaining = beam.remember("The final draft rests next to the window.", source="decision")
    assert removed and remaining
    for source in (removed, removed, remaining):
        beam.veracity_consolidator.consolidate_fact("Orchid", "was filed as", "eligible", "verified", source)

    assert beam.forget_working(removed)
    [fact] = beam.veracity_consolidator.get_consolidated_facts("Orchid", min_confidence=0.3)
    assert fact.sources == [remaining]
    assert fact.mention_count == 1
    assert beam.fact_recall("orchid", source="decision")
    assert beam.forget_working(remaining)
    assert not beam.fact_recall("orchid")


@pytest.mark.parametrize(
    "bad_counts", ["malformed-json", "missing-key", "wrong-total", "boolean", "zero", "negative"],
)
def test_malformed_mention_counts_do_not_establish_provenance(filtered_fact_memory, bad_counts):
    beam = filtered_fact_memory
    parent = beam.remember("A copy of the receipt was filed in the cabinet.", source="decision")
    other = beam.remember("The final draft rests next to the window.", source="decision")
    assert parent and other
    for source in (parent, other):
        beam.veracity_consolidator.consolidate_fact("Orchid", "was filed as", "eligible", "verified", source)
    invalid = {
        "malformed-json": "{",
        "missing-key": json.dumps({parent: 2}),
        "wrong-total": json.dumps({parent: 2, other: 1}),
        "boolean": json.dumps({parent: True, other: 1}),
        "zero": json.dumps({parent: 0, other: 2}),
        "negative": json.dumps({parent: -1, other: 3}),
    }
    beam.conn.execute("UPDATE consolidated_facts SET source_mentions_json=?", (invalid[bad_counts],))
    beam.conn.commit()

    assert not beam.fact_recall("orchid", source="decision")
    assert beam.forget_working(parent)
    [fact] = beam.veracity_consolidator.get_consolidated_facts("Orchid", min_confidence=0.3)
    assert fact.sources == [other]
    assert fact.mention_count == 2
    assert not fact.all_mentions_attributed
    assert not beam.fact_recall("orchid", source="decision")


@pytest.mark.parametrize(
    "filters",
    [
        {"source": "decision"}, {"author_id": "alice"}, {"channel_id": "test"},
        {"veracity": "stated"}, {"memory_type": "instruction"},
    ],
    ids=["source", "author", "channel", "veracity", "memory-type"],
)
@pytest.mark.parametrize("yaml_override", [False, True], ids=["env-linear", "yaml-linear"])
def test_enhanced_filtered_facts_are_rechecked_after_source_expires(
    filtered_fact_memory, monkeypatch, filters, yaml_override,
):
    from datetime import datetime, timezone

    import mnemosyne.core.beam as beam_module
    from mnemosyne.core.config import get_config

    if yaml_override:
        monkeypatch.setenv("MNEMOSYNE_POLYPHONIC_RECALL", "1")
        get_config().set("polyphonic_recall", False)

    class RecallClock(datetime):
        now_at = datetime(2026, 9, 10, 12, tzinfo=timezone.utc)

        @classmethod
        def now(cls, tz=None):
            return cls.now_at.astimezone(tz) if tz else cls.now_at.replace(tzinfo=None)

    beam = filtered_fact_memory
    monkeypatch.setenv("MNEMOSYNE_ENHANCED_RECALL", "1")
    monkeypatch.setattr(beam_module, "datetime", RecallClock)
    parent = beam.remember(
        "The signed copy is in the cabinet.", source="decision", author_id="alice",
        veracity="stated", memory_type="instruction",
    )
    assert parent
    beam.conn.execute(
        "UPDATE working_memory SET valid_until='2026-09-10T12:01:00Z' WHERE id=?", (parent,),
    )
    _insert_fact(beam, "signed", "orchid", "catalogued", "signed outcome", 0.8, source_msg_id=parent)
    options = dict(use_weibull=False, use_mmr=False, use_intent=False, use_synonyms=False, **filters)
    assert [row["id"] for row in beam.recall_enhanced("orchid", **options)] == ["cf_signed"]
    RecallClock.now_at = datetime(2026, 9, 10, 12, 1, tzinfo=timezone.utc)
    assert not beam.recall_enhanced("orchid", **options)


@pytest.mark.parametrize("reason", ["source-tag", "expired"])
def test_filtered_fact_sources_must_match_in_both_tiers(filtered_fact_memory, reason):
    beam = filtered_fact_memory
    working = beam.remember("The signed copy is in the cabinet.", source="decision")
    episodic = beam.consolidate_to_episodic("The signed original is in the safe.", [], source="decision")
    assert working and episodic
    beam.conn.execute(
        "UPDATE episodic_memory SET id=?, source=?, valid_until=? WHERE id=?",
        (working, "archive" if reason == "source-tag" else "decision",
         "2000-01-01T00:00:00Z" if reason == "expired" else None, episodic),
    )
    _insert_fact(beam, "signed", "orchid", "catalogued", "signed outcome", 0.8, source_msg_id=working)
    beam.veracity_consolidator.consolidate_fact("Orchid", "was filed as", "eligible", "verified", working)

    assert not beam.fact_recall("orchid", source="decision")
    beam.conn.execute("UPDATE episodic_memory SET source='decision', valid_until=NULL WHERE id=?", (working,))
    beam.conn.commit()
    assert {row["content"] for row in beam.fact_recall("orchid", source="decision")} == {
        "orchid catalogued signed outcome", "Orchid was filed as eligible",
    }


def test_filtered_fact_snapshot_is_consistent_across_a_peer_write(filtered_fact_memory):
    from mnemosyne.core.veracity_consolidation import VeracityConsolidator

    beam = filtered_fact_memory
    assert beam.conn.execute("PRAGMA journal_mode=WAL").fetchone()[0] == "wal"
    parent = beam.remember("The signed copy is in the cabinet.", source="decision")
    assert parent
    _insert_fact(beam, "signed", "orchid", "catalogued", "signed outcome", 0.8, source_msg_id=parent)
    consolidator = VeracityConsolidator(conn=beam.conn, db_path=beam.db_path, federation_probe=False)
    consolidator.consolidate_fact("Orchid", "was filed as", "eligible", "verified", parent)
    peer_writes = []

    with closing(sqlite3.connect(beam.db_path, timeout=1)) as peer:
        def write_before_hydration(sql):
            if "WHERE rowid IN (" in sql and "FROM facts" in sql and not peer_writes:
                peer.execute("UPDATE working_memory SET source='archive' WHERE id=?", (parent,))
                peer.commit()
                peer_writes.append(True)

        beam.conn.set_trace_callback(write_before_hydration)
        try:
            snapshot = beam.fact_recall("orchid", source="decision")
        finally:
            beam.conn.set_trace_callback(None)

    assert peer_writes == [True]
    assert {row["content"] for row in snapshot} == {
        "orchid catalogued signed outcome", "Orchid was filed as eligible",
    }
    assert not beam.fact_recall("orchid", source="decision")
    assert not beam.conn.in_transaction


def test_failed_filtered_fact_read_closes_its_snapshot(filtered_fact_memory):
    beam = filtered_fact_memory
    parent = beam.remember("The signed copy is in the cabinet.", source="decision")
    assert parent
    _insert_fact(beam, "signed", "orchid", "catalogued", "signed outcome", 0.8, source_msg_id=parent)

    def deny_fact_reads(action, table, *_):
        if action == sqlite3.SQLITE_READ and table in {"facts", "fts_facts"}:
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    beam.conn.set_authorizer(deny_fact_reads)
    try:
        assert not beam.fact_recall("orchid", source="decision")
        assert not beam.conn.in_transaction
    finally:
        # Python 3.10 cannot clear an authorizer with None reliably.
        beam.conn.set_authorizer(lambda *_: sqlite3.SQLITE_OK)
    assert [row["fact_id"] for row in beam.fact_recall("orchid", source="decision")] == ["signed"]


@pytest.mark.parametrize("caller_transaction", [False, True])
def test_filtered_fact_reads_share_a_snapshot(filtered_fact_memory, caller_transaction):
    beam = filtered_fact_memory
    parent = beam.remember("The signed copy is in the cabinet.", source="decision")
    assert parent
    _insert_fact(beam, "signed", "orchid", "catalogued", "signed outcome", 0.8, source_msg_id=parent)
    if caller_transaction:
        beam.conn.execute("UPDATE working_memory SET source='pending' WHERE id=?", (parent,))

    reads = []

    def observe_read(sql):
        if sql.lstrip().startswith("SELECT") and any(table in sql for table in ("facts", "working_memory")):
            reads.append(beam.conn.in_transaction)

    beam.conn.set_trace_callback(observe_read)
    try:
        rows = beam.fact_recall("orchid", source="pending" if caller_transaction else "decision")
    finally:
        beam.conn.set_trace_callback(None)
    assert [row["fact_id"] for row in rows] == ["signed"]
    assert reads and all(reads)
    assert beam.conn.in_transaction == caller_transaction
    if caller_transaction:
        beam.conn.rollback()
        assert beam.conn.execute("SELECT source FROM working_memory WHERE id=?", (parent,)).fetchone()[0] == "decision"


def test_filtered_fact_recall_respects_veracity_and_memory_type(filtered_fact_memory, monkeypatch):
    from mnemosyne.core.veracity_consolidation import VeracityConsolidator

    beam = filtered_fact_memory
    kept = beam.remember(
        "The signed orchid instruction is stored in the vault.",
        source="decision",
        scope="global",
        veracity="stated",
        memory_type="instruction",
    )
    wrong_veracity = beam.remember(
        "The inferred orchid instruction is in the annex.",
        source="decision",
        scope="global",
        veracity="inferred",
        memory_type="instruction",
    )
    wrong_type = beam.remember(
        "The stated orchid artifact sits on the shelf.",
        source="decision",
        scope="global",
        veracity="stated",
        memory_type="artifact",
    )
    assert all((kept, wrong_veracity, wrong_type))

    _insert_fact(beam, "f-kept", "orchid", "lives_in", "vault", 0.9, source_msg_id=kept)
    _insert_fact(beam, "f-wrong-ver", "orchid", "lives_in", "annex", 0.9, source_msg_id=wrong_veracity)
    _insert_fact(beam, "f-wrong-type", "orchid", "lives_in", "shelf", 0.9, source_msg_id=wrong_type)

    consolidator = VeracityConsolidator(conn=beam.conn, db_path=beam.db_path)
    consolidator.consolidate_fact("Orchid", "has_vault", "north", "stated", kept)
    consolidator.consolidate_fact("Orchid", "has_annex", "south", "inferred", wrong_veracity)
    consolidator.consolidate_fact("Orchid", "has_shelf", "west", "stated", wrong_type)

    by_veracity = beam.fact_recall("orchid", veracity="stated")
    assert {row["content"] for row in by_veracity} == {
        "orchid lives_in vault",
        "orchid lives_in shelf",
        "Orchid has_vault north",
        "Orchid has_shelf west",
    }

    by_type = beam.fact_recall("orchid", memory_type="instruction")
    assert {row["content"] for row in by_type} == {
        "orchid lives_in vault",
        "orchid lives_in annex",
        "Orchid has_vault north",
        "Orchid has_annex south",
    }

    combined = beam.fact_recall("orchid", veracity="stated", memory_type="instruction")
    assert {row["content"] for row in combined} == {
        "orchid lives_in vault",
        "Orchid has_vault north",
    }

    monkeypatch.setenv("MNEMOSYNE_FACT_RECALL_ENABLED", "1")
    monkeypatch.setenv("MNEMOSYNE_POLYPHONIC_RECALL", "0")
    merged = beam.recall(
        "orchid", top_k=10, veracity="stated", memory_type="instruction", _track_recall=False,
    )
    fact_contents = {row["content"] for row in merged if row.get("tier") == "fact"}
    assert fact_contents == {"orchid lives_in vault", "Orchid has_vault north"}


if __name__ == "__main__":  # allow direct execution without pytest
    test_fact_recall_full_triple_content_and_relevance_scoring()
    print("ok")

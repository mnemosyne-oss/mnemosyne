"""Regression tests for [C12.a]: Mnemosyne.remember(extract=True) writes
fact triples but skips the `facts` table. The canonical helper
_extract_and_store_facts in beam.py writes BOTH tables; the wrapper's
inline extract block only wrote triples. As a result, wrapper-extracted
facts were visible through recall() (which scores fact triples) but
invisible through fact_recall() (which queries the facts table directly).

Bug: mnemosyne/core/memory.py — wrapper's `if extract:` block only called
triples.add_facts(), never _store_facts_in_table().

These tests assert wrapper / direct parity across all four observable
effects of extract=True:
  1. triples table populated
  2. facts table populated
  3. recall() can find the memory
  4. fact_recall() can find the fact

Plus a parity check for extract_entities=True.
"""

import json
import sqlite3
from contextlib import closing

import pytest

from mnemosyne.core.memory import Mnemosyne


@pytest.fixture
def fake_extract_facts(monkeypatch):
    """Patch extract_facts_safe to return deterministic facts.
    Both Mnemosyne.remember and BeamMemory's _extract_and_store_facts
    import via `from mnemosyne.core.extraction import extract_facts_safe`,
    so a module-level patch covers both paths.
    """
    facts = [
        "alice was born in boston",
        "alice studied mathematics at MIT",
    ]
    monkeypatch.setattr(
        "mnemosyne.core.extraction.extract_facts_safe",
        lambda content, **kwargs: list(facts),
    )
    return facts


def _facts_table_count(db_path) -> int:
    """Count rows in the facts table directly. Returns 0 if table missing
    (the bug surface — table never gets written when wrapper fails to
    populate it for the first time)."""
    import sqlite3
    conn = sqlite3.connect(str(db_path))
    try:
        cur = conn.execute("SELECT COUNT(*) FROM facts")
        return cur.fetchone()[0]
    except sqlite3.OperationalError:
        return 0
    finally:
        conn.close()


def _triples_table_count(db_path) -> int:
    import sqlite3
    conn = sqlite3.connect(str(db_path))
    try:
        cur = conn.execute("SELECT COUNT(*) FROM triples")
        return cur.fetchone()[0]
    except sqlite3.OperationalError:
        return 0
    finally:
        conn.close()


class TestWrapperExtractFactsTableParity:
    """C12.a: Mnemosyne.remember(extract=True) must populate the facts
    table the same way BeamMemory.remember(extract=True) does."""

    def test_wrapper_extract_writes_facts_table(self, tmp_path, fake_extract_facts):
        db_path = tmp_path / "c12a.db"
        mem = Mnemosyne(session_id="c12a", db_path=db_path)
        mem.remember(
            "Alice was born in Boston in 1990 and studied math at MIT.",
            source="user",
            extract=True,
        )
        assert _facts_table_count(db_path) >= 1, (
            "facts table empty after Mnemosyne.remember(extract=True); "
            "wrapper path should populate it like BeamMemory does"
        )

    def test_wrapper_extract_writes_annotations_table(self, tmp_path, fake_extract_facts):
        """Regression guard: the facts-table fix must produce a populated
        annotation store. Post-E6 (PR #70), extraction routes to the new
        AnnotationStore instead of the legacy `triples` table — the C12.a
        contract is preserved by verifying `kind='fact'` annotations exist.
        """
        from mnemosyne.core.annotations import AnnotationStore
        db_path = tmp_path / "c12a.db"
        mem = Mnemosyne(session_id="c12a", db_path=db_path)
        mem.remember(
            "Alice was born in Boston in 1990 and studied math at MIT.",
            source="user",
            extract=True,
        )
        ann_store = AnnotationStore(db_path=db_path)
        fact_rows = ann_store.query_by_kind("fact")
        assert len(fact_rows) >= 1, (
            "annotations table empty for kind='fact' after extract=True; "
            "the wrapper's extraction behavior must not regress"
        )

    def test_wrapper_extracted_fact_is_visible_via_fact_recall(self, tmp_path, fake_extract_facts):
        """The contract: extract=True through the wrapper must produce
        facts retrievable through the public fact_recall surface."""
        db_path = tmp_path / "c12a.db"
        mem = Mnemosyne(session_id="c12a", db_path=db_path)
        mem.remember(
            "Alice was born in Boston in 1990 and studied math at MIT.",
            source="user",
            extract=True,
        )
        results = mem.beam.fact_recall("alice")
        assert results, "fact_recall returned no results for wrapper-extracted facts"
        contents = " ".join(str(r.get("content", "")).lower() for r in results)
        assert "alice" in contents

    def test_extract_runs_on_dedup_for_backfill(self, tmp_path, fake_extract_facts):
        """Backfill contract: a user with pre-existing working_memory rows
        (written before extract=True was supported) calls
        `mem.remember(same_content, extract=True)` to populate the facts
        table after-the-fact. Even though the dedup path fires (content
        already exists), extraction must still run.

        Pre-fix this regression scenario was silently broken: my initial
        delegation moved extraction inside BeamMemory.remember, which has
        an early-return on dedup that skipped both extract blocks. Locks
        in the fix that makes the dedup branch also call
        _extract_and_store_facts / _extract_and_store_entities.
        """
        from mnemosyne.core.beam import BeamMemory
        db_path = tmp_path / "c12a.db"
        # Pre-existing row, no extraction (simulating an old DB)
        beam = BeamMemory(session_id="c12a", db_path=db_path)
        first_id = beam.remember(
            "Alice was born in Boston in 1990 and studied math at MIT.",
            source="user",
            extract=False,
        )
        # Backfill: same content, now with extract=True
        mem = Mnemosyne(session_id="c12a", db_path=db_path)
        second_id = mem.remember(
            "Alice was born in Boston in 1990 and studied math at MIT.",
            source="user",
            extract=True,
        )
        assert first_id == second_id, (
            "Dedup did not fire: backfill expectation requires the "
            "second call to recognize the existing row"
        )
        assert _facts_table_count(db_path) >= 1, (
            "Backfill failed: facts table empty after extract=True on "
            "duplicate content. Dedup branch in BeamMemory.remember must "
            "run extraction so the C12.a contract holds for backfill scenarios."
        )

    def test_wrapper_and_direct_paths_produce_same_table_state(self, tmp_path, fake_extract_facts):
        """Wrapper path and direct-Beam path must produce equivalent
        fact-table state for the same input. Eliminates the asymmetry
        that v2 plan §C12.a calls out."""
        wrapper_db = tmp_path / "wrapper.db"
        direct_db = tmp_path / "direct.db"
        content = "Alice was born in Boston in 1990 and studied math at MIT."

        wrapper_mem = Mnemosyne(session_id="parity", db_path=wrapper_db)
        wrapper_mem.remember(content, source="user", extract=True)

        # Direct path: BeamMemory.remember(extract=True) is the canonical
        # one that already populates both tables.
        from mnemosyne.core.beam import BeamMemory
        direct_beam = BeamMemory(session_id="parity", db_path=direct_db)
        direct_beam.remember(content, source="user", extract=True)

        wrapper_facts = _facts_table_count(wrapper_db)
        direct_facts = _facts_table_count(direct_db)
        assert wrapper_facts == direct_facts, (
            f"Wrapper wrote {wrapper_facts} facts rows; direct wrote {direct_facts}. "
            f"Paths should produce identical fact-table state for identical input."
        )


class TestWrapperExtractEntitiesParity:
    """Adjacent parity check: extract_entities=True path. Option A delegates
    this to BeamMemory's _extract_and_store_entities helper; this test
    locks in equivalent observable behavior."""

    def test_wrapper_extract_entities_writes_mention_annotations(self, tmp_path):
        """Post-E6: mentions land in the annotations table, not triples.
        Method renamed to match the new storage target."""
        from mnemosyne.core.annotations import AnnotationStore
        db_path = tmp_path / "c12a.db"
        mem = Mnemosyne(session_id="c12a", db_path=db_path)
        # A content string that the regex extractor will pick entities from.
        # extract_entities_regex matches things like CapitalizedWords and
        # @mentions depending on the regex. Use a simple sentence with
        # capitalized proper nouns.
        mem.remember(
            "Alice met Bob in Paris last Tuesday.",
            source="user",
            extract_entities=True,
        )
        # At least one annotation with kind='mentions' should exist.
        ann_store = AnnotationStore(db_path=db_path)
        rows = ann_store.query_by_kind("mentions")
        assert len(rows) >= 1, (
            "extract_entities=True did not produce 'mentions' annotations"
        )

    def test_dialogue_does_not_write_quoted_fragments(self, tmp_path):
        """Ingest-path regression: a quoted span never reaches the mentions
        vocabulary, and the names in the same turn still do."""
        from mnemosyne.core.annotations import AnnotationStore
        db_path = tmp_path / "c12b.db"
        mem = Mnemosyne(session_id="c12b", db_path=db_path)
        mem.remember(
            "'Okay,' Alice said. 'The room is quiet now.' Bob nodded.",
            source="user",
            extract_entities=True,
        )
        ann_store = AnnotationStore(db_path=db_path)
        # filter_noise=False: assert the fragments were never written, not
        # that a read-time filter hides them.
        values = {
            row["value"]
            for row in ann_store.query_by_kind("mentions", filter_noise=False)
        }
        assert "Alice" in values
        assert "Bob" in values
        assert not [v for v in values if any(c in v for c in ",.'\"")], (
            f"quoted dialogue reached the mentions vocabulary: {sorted(values)}"
        )

    def test_position_filter_off_keeps_sentence_initial_subjects(
        self, tmp_path, monkeypatch
    ):
        """Default: a fact that opens with its subject keeps the name in
        the mentions vocabulary."""
        from mnemosyne.core.annotations import AnnotationStore
        monkeypatch.delenv("MNEMOSYNE_ENTITY_POSITION_FILTER", raising=False)
        db_path = tmp_path / "c12c.db"
        mem = Mnemosyne(session_id="c12c", db_path=db_path)
        mem.remember(
            "Jane is an architect. Jane uses AutoCAD daily.",
            source="user",
            extract_entities=True,
        )
        values = {
            row["value"]
            for row in AnnotationStore(db_path=db_path).query_by_kind(
                "mentions", filter_noise=False
            )
        }
        assert values == {"Jane", "AutoCAD"}

    def test_position_filter_on_drops_sentence_case(self, tmp_path, monkeypatch):
        """Opt-in: sentence openers, contraction stems and quoted-phrase
        openers never reach the mentions vocabulary; a mid-sentence name
        still does."""
        from mnemosyne.core.annotations import AnnotationStore
        monkeypatch.setenv("MNEMOSYNE_ENTITY_POSITION_FILTER", "1")
        db_path = tmp_path / "c12d.db"
        mem = Mnemosyne(session_id="c12d", db_path=db_path)
        mem.remember(
            "[USER] Guess I told Maya. Don't worry, "
            'read the "Guarded canonical calls" note.',
            source="user",
            extract_entities=True,
        )
        values = {
            row["value"]
            for row in AnnotationStore(db_path=db_path).query_by_kind(
                "mentions", filter_noise=False
            )
        }
        assert values == {"Maya"}


class TestOverlappingCategoriesReachStorageOnce:
    """The cross-category dedupe must survive into both stores.

    The fixtures above patch `extract_facts_safe` with an already-distinct
    list, so they exercise the write path but never the parser that feeds it.
    This drives real `_parse_facts` output — from a payload that files two
    statements under more than one category, as the extraction prompt's own
    examples invite — through `remember(extract=True)`, which writes to the
    append-only AnnotationStore and the `facts` table alike. Without the
    dedupe each repeat becomes its own row in both.
    """

    RAW = json.dumps({
        "facts": [
            "Servers must clock out through the tablet",
            "The POS system goes live October 1st",
        ],
        "instructions": ["Servers must clock out through the tablet"],
        "preferences": [],
        "timelines": ["The POS system goes live October 1st"],
    })

    @pytest.fixture
    def parsed_extraction(self, monkeypatch):
        """Feed the real parser's output into the storage path."""
        from mnemosyne.core.extraction import _parse_facts
        parsed = _parse_facts(self.RAW)
        monkeypatch.setattr(
            "mnemosyne.core.extraction.extract_facts_safe",
            lambda content, **kwargs: list(parsed),
        )
        return parsed

    def test_parser_output_is_distinct_and_ordered(self, parsed_extraction):
        assert parsed_extraction == [
            "Servers must clock out through the tablet",
            "The POS system goes live October 1st",
        ], parsed_extraction

    def test_no_duplicate_rows_reach_either_store(self, tmp_path, parsed_extraction):
        from mnemosyne.core.annotations import AnnotationStore

        db_path = tmp_path / "overlap.db"
        mem = Mnemosyne(session_id="overlap", db_path=db_path)
        mem.remember(
            "The POS system goes live October 1st and servers must clock out "
            "through the tablet.",
            source="user",
            extract=True,
        )

        values = [
            str(r.get("value") or r.get("content") or "")
            for r in AnnotationStore(db_path=db_path).query_by_kind("fact")
        ]
        # Compare the whole persisted set, not just its uniqueness: an empty
        # store is duplicate-free too, so a write path that silently persisted
        # nothing would satisfy a uniqueness-only assertion.
        assert sorted(values) == sorted(parsed_extraction), values
        assert len(values) == len(set(values)), values

        assert _facts_table_count(db_path) == len(parsed_extraction), (
            "facts table row count must match the distinct parsed facts"
        )

        recalled = mem.beam.fact_recall("tablet")
        contents = [str(r.get("content", "")) for r in recalled]
        # Count the fact rather than only checking for repeats: an empty
        # result set is duplicate-free too, so a recall that returned nothing
        # would satisfy the weaker assertion without proving anything. Matched
        # by containment because fact_recall prefixes the stored subject
        # ("user stated ...") rather than echoing the fact verbatim.
        matched = [c for c in contents if "clock out through the tablet" in c]
        assert len(matched) == 1, contents

        # The second overlapping statement is checked too — it is the one filed
        # under both facts and timelines, so it exercises a different pair of
        # categories than the tablet fact and could regress independently.
        pos_recalled = mem.beam.fact_recall("POS")
        pos_contents = [str(r.get("content", "")) for r in pos_recalled]
        pos_matched = [c for c in pos_contents if "POS system goes live" in c]
        assert len(pos_matched) == 1, pos_contents


@pytest.mark.parametrize("text, name", [
    ("I met Dr. Smith yesterday.", "Smith"),
    ("I met Mr. Jones yesterday.", "Jones"),
    ("I met Mrs. Patel yesterday.", "Patel"),
    ("I visited St. Louis yesterday.", "Louis"),
    ("I met Prof. Weber yesterday.", "Weber"),
])
def test_position_filter_keeps_prefixed_name_in_mentions(tmp_path, monkeypatch, text, name):
    """A name after a title must reach persisted mentions, not just regex output."""
    from mnemosyne.core.annotations import AnnotationStore

    monkeypatch.setenv("MNEMOSYNE_ENTITY_POSITION_FILTER", "1")
    db_path = tmp_path / "prefixed-name.db"
    memory = Mnemosyne(session_id="prefixed-name", db_path=db_path)
    memory.remember(text, source="user", extract_entities=True)
    values = {
        row["value"]
        for row in AnnotationStore(db_path=db_path).query_by_kind("mentions", filter_noise=False)
    }
    assert name in values


@pytest.mark.parametrize("text, expected", [
    ('Read the "Guarded  canonical calls" section first.', set()),
    ('Read the "Guarded\tcanonical calls" section first.', set()),
    ('“Honestly, I told Maya.”', {"Maya"}),
    ('I met “Maya” yesterday.', {"Maya"}),
])
def test_position_filter_quote_boundaries_reach_mentions(tmp_path, monkeypatch, text, expected):
    """Quote punctuation and spacing must have the same effects in persisted mentions."""
    from mnemosyne.core.annotations import AnnotationStore

    monkeypatch.setenv("MNEMOSYNE_ENTITY_POSITION_FILTER", "1")
    db_path = tmp_path / "quote-boundary.db"
    memory = Mnemosyne(session_id="quote-boundary", db_path=db_path)
    memory.remember(text, source="user", extract_entities=True)
    values = {
        row["value"]
        for row in AnnotationStore(db_path=db_path).query_by_kind("mentions", filter_noise=False)
    }
    assert values == expected


@pytest.fixture
def extracted_kg(monkeypatch):
    from mnemosyne.core import extraction

    triples = [("Arden", "maintains", "copper greenhouse")]
    monkeypatch.setattr(
        extraction, "extract_facts_safe",
        lambda _content: ["Arden maintains the copper greenhouse."],
    )
    monkeypatch.setattr(extraction, "extract_triples_for_beam", lambda _content: triples)
    return triples


def _remember_with_extraction(memory, entry):
    content = "Arden maintains the copper greenhouse and documents its sensor readings."
    if entry == "mcp":
        from mnemosyne.mcp_tools import handle_tool_call

        result = handle_tool_call(
            "mnemosyne_remember", {"content": content, "bank": memory.bank, "extract": True}
        )
        assert result["status"] == "stored"
        return result["memory_id"]
    if entry == "beam-batch":
        from mnemosyne.core.beam import _deferred_commits

        with _deferred_commits(memory.conn, immediate=True):
            return memory.beam.remember_batch([{"content": content}], extract=True)[0]
    writer = memory.beam if entry == "beam" else memory
    return writer.remember(content, extract=True)


@pytest.mark.parametrize("entry", ["python", "mcp", "beam"])
def test_remember_persists_extracted_fact_and_kg_triple(entry, extracted_kg):
    from mnemosyne.core.triples import TripleStore

    memory = Mnemosyne(bank="default")
    memory_id = _remember_with_extraction(memory, entry)

    triples = TripleStore(db_path=memory.db_path).query(subject="Arden", predicate="maintains")
    assert [(t["object"], t["source"]) for t in triples] == [
        ("copper greenhouse", "llm_extraction"),
    ]
    assert memory.conn.execute(
        "SELECT object FROM facts WHERE source_msg_id = ?", (memory_id,)
    ).fetchone()[0] == "Arden maintains the copper greenhouse."


@pytest.mark.parametrize(
    ("entry", "caller_transaction"), [("python", False), ("python", True), ("mcp", False)]
)
def test_remember_legacy_failure_rolls_back_fact_and_kg_triple(
    entry, caller_transaction, extracted_kg
):
    memory = Mnemosyne(bank="default")
    memory.conn.execute("CREATE TABLE caller_marker (value TEXT)")
    memory.conn.execute("""
        CREATE TRIGGER fail_legacy_write BEFORE INSERT ON memories
        BEGIN
            SELECT CASE WHEN EXISTS (
                SELECT 1 FROM triples WHERE subject = 'Arden' AND predicate = 'maintains'
            ) THEN RAISE(ABORT, 'forced downstream failure after triple')
              ELSE RAISE(ABORT, 'triple was missing before the legacy write') END;
        END
    """)
    if caller_transaction:
        memory.conn.execute("INSERT INTO caller_marker VALUES ('pending')")

    with pytest.raises(sqlite3.IntegrityError, match="forced downstream failure after triple"):
        _remember_with_extraction(memory, entry)

    assert memory.conn.in_transaction is caller_transaction
    if caller_transaction:
        assert memory.conn.execute("SELECT value FROM caller_marker").fetchone()[0] == "pending"
        with closing(sqlite3.connect(memory.db_path)) as observer:
            assert observer.execute("SELECT value FROM caller_marker").fetchone() is None
    assert memory.conn.execute("SELECT COUNT(*) FROM working_memory").fetchone()[0] == 0
    assert memory.conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0] == 0
    assert memory.conn.execute("SELECT COUNT(*) FROM facts").fetchone()[0] == 0
    assert memory.conn.execute("SELECT COUNT(*) FROM annotations").fetchone()[0] == 0
    assert memory.conn.execute("SELECT COUNT(*) FROM triples").fetchone()[0] == 0
    if caller_transaction:
        memory.conn.rollback()


def test_failed_extracted_triple_keeps_prior_value_and_other_writes(extracted_kg):
    from mnemosyne.core.triples import TripleStore

    memory = Mnemosyne(bank="default")
    store = TripleStore(db_path=memory.db_path)
    store.add("Arden", "inspects", "brick greenhouse")
    extracted_kg.append(("Arden", "inspects", "blue greenhouse"))
    memory.conn.execute("""
        CREATE TRIGGER fail_triple_insert BEFORE INSERT ON triples
        WHEN NEW.object = 'blue greenhouse'
        BEGIN
            SELECT RAISE(ABORT, 'forced triple insert failure');
        END
    """)

    memory_id = _remember_with_extraction(memory, "python")

    triples = store.query(subject="Arden")
    assert {(t["predicate"], t["object"]) for t in triples} == {
        ("inspects", "brick greenhouse"),
        ("maintains", "copper greenhouse"),
    }
    assert memory.conn.execute(
        "SELECT content FROM working_memory WHERE id = ?", (memory_id,)
    ).fetchone() is not None
    assert memory.conn.execute(
        "SELECT object FROM facts WHERE source_msg_id = ?", (memory_id,)
    ).fetchone()[0] == "Arden maintains the copper greenhouse."


@pytest.mark.parametrize("entry", ["python", "mcp", "beam-batch"])
def test_triplet_failure_that_aborts_the_transaction_fails_remember(entry, extracted_kg):
    memory = Mnemosyne(bank="default")
    memory.conn.execute("""
        CREATE TRIGGER abort_triplet_transaction BEFORE INSERT ON triples
        WHEN NEW.object = 'copper greenhouse'
        BEGIN
            SELECT RAISE(ROLLBACK, 'forced transaction abort at triplet insert');
        END
    """)

    with pytest.raises(sqlite3.Error, match="rolled back the enclosing write"):
        _remember_with_extraction(memory, entry)

    assert not memory.conn.in_transaction
    assert memory.conn.execute("SELECT COUNT(*) FROM working_memory").fetchone()[0] == 0
    assert memory.conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0] == 0
    assert memory.conn.execute("SELECT COUNT(*) FROM facts").fetchone()[0] == 0
    assert memory.conn.execute("SELECT COUNT(*) FROM triples").fetchone()[0] == 0


def test_second_triplet_failure_rolls_back_both_batch_rows(monkeypatch):
    from mnemosyne.core import extraction
    from mnemosyne.core.beam import _deferred_commits

    first = "Arden maintains the copper greenhouse."
    second = "Maya maintains the brick greenhouse."
    triples = {
        first: ("Arden", "maintains", "copper greenhouse"),
        second: ("Maya", "maintains", "brick greenhouse"),
    }
    monkeypatch.setattr(extraction, "extract_facts_safe", lambda content: [content])
    monkeypatch.setattr(extraction, "extract_triples_for_beam", lambda content: [triples[content]])
    memory = Mnemosyne(bank="default")
    memory.conn.execute("""
        CREATE TRIGGER abort_second_triplet BEFORE INSERT ON triples
        WHEN NEW.subject = 'Maya'
        BEGIN
            SELECT CASE WHEN EXISTS (
                SELECT 1 FROM triples
                WHERE subject = 'Arden' AND predicate = 'maintains'
                    AND object = 'copper greenhouse'
            ) AND (SELECT COUNT(*) FROM facts) = 2
            THEN RAISE(ROLLBACK, 'second triplet aborted after both facts were stored')
            ELSE RAISE(ABORT, 'batch reached the trigger before extraction completed')
            END;
        END
    """)

    with (
        pytest.raises(sqlite3.Error, match="rolled back the enclosing write") as error,
        _deferred_commits(memory.conn, immediate=True),
    ):
        memory.beam.remember_batch([{"content": first}, {"content": second}], extract=True)

    assert str(error.value.__cause__) == "second triplet aborted after both facts were stored"
    assert not memory.conn.in_transaction
    assert memory.conn.execute("SELECT COUNT(*) FROM working_memory").fetchone()[0] == 0
    assert memory.conn.execute("SELECT COUNT(*) FROM facts").fetchone()[0] == 0
    assert memory.conn.execute("SELECT COUNT(*) FROM annotations").fetchone()[0] == 0
    assert memory.conn.execute("SELECT COUNT(*) FROM triples").fetchone()[0] == 0


def test_triplet_transaction_rollback_discards_after_commit_callback(extracted_kg):
    memory = Mnemosyne(bank="default")
    memory.conn.execute("""
        CREATE TRIGGER abort_triplet_transaction BEFORE INSERT ON triples
        WHEN NEW.object = 'copper greenhouse'
        BEGIN
            SELECT RAISE(ROLLBACK, 'forced transaction abort at triplet insert');
        END
    """)
    fired = []
    memory.conn.execute("BEGIN IMMEDIATE")
    memory.conn._after_commit_hooks.append(lambda: fired.append("rolled back"))

    with pytest.raises(sqlite3.Error, match="rolled back the enclosing write"):
        _remember_with_extraction(memory, "python")

    assert not memory.conn.in_transaction
    assert fired == []

    memory.conn.execute("BEGIN IMMEDIATE")
    memory.conn._after_commit_hooks.append(lambda: fired.append("committed"))
    unrelated_id = memory.remember("The library opens at nine on Thursday.")
    assert unrelated_id is not None
    assert fired == []

    memory.conn.commit()

    assert fired == ["committed"]


def test_successful_remember_stays_in_caller_transaction_until_commit(extracted_kg):
    memory = Mnemosyne(bank="default")
    memory.conn.execute("BEGIN IMMEDIATE")
    memory_id = _remember_with_extraction(memory, "python")

    def visible_rows(conn):
        return tuple(conn.execute("""
            SELECT
                (SELECT COUNT(*) FROM working_memory WHERE id = :id),
                (SELECT COUNT(*) FROM memories WHERE id = :id),
                (SELECT COUNT(*) FROM facts WHERE source_msg_id = :id),
                (SELECT COUNT(*) FROM annotations WHERE memory_id = :id AND kind = 'fact'),
                (SELECT COUNT(*) FROM triples
                 WHERE subject = 'Arden' AND predicate = 'maintains'
                    AND object = 'copper greenhouse' AND source = 'llm_extraction')
        """, {"id": memory_id}).fetchone())

    assert memory.conn.in_transaction
    assert visible_rows(memory.conn) == (1, 1, 1, 1, 1)
    with closing(sqlite3.connect(memory.db_path)) as observer:
        assert visible_rows(observer) == (0, 0, 0, 0, 0)
        memory.conn.commit()
        assert visible_rows(observer) == (1, 1, 1, 1, 1)

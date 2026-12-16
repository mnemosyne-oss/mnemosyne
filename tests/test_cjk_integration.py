"""
CJK bigram integration tests for integration/v3.15.1-cjk.

Strategy: ``init_beam`` owns its connection via ``_get_connection`` / thread-local,
so tests set ``MNEMOSYNE_DB_PATH`` to a temp file, call ``init_beam()``, then open
an independent ``_BeamConnection`` for assertions.  UDF is registered by
``_BeamConnection.__init__``, so every independently opened connection has it.
"""
from __future__ import annotations

import sqlite3
import sys
import threading
from contextlib import closing
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from mnemosyne.core.beam import (
    _cjk_bigram,
    _fts_query_terms,
    _BeamConnection,
    init_beam,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _open(path: str | Path) -> sqlite3.Connection:
    """Open a _BeamConnection (UDF registered via __init__)."""
    conn = sqlite3.connect(str(path), factory=_BeamConnection, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


@pytest.fixture()
def db(tmp_path, monkeypatch):
    """Fresh BEAM DB in a temp dir; returns path as Path."""
    p = tmp_path / "test.db"
    monkeypatch.setenv("MNEMOSYNE_DB_PATH", str(p))
    # Reset thread-local so _get_connection picks up the new path
    import mnemosyne.core.beam as _beam
    if hasattr(_beam._thread_local, "conn") and _beam._thread_local.conn is not None:
        try:
            _beam._thread_local.conn.close()
        except Exception:
            pass
        _beam._thread_local.conn = None
    init_beam(p)
    return p


def _wm_insert(conn, wid, content, session="s1"):
    conn.execute(
        "INSERT INTO working_memory(id, content, source, timestamp, session_id) "
        "VALUES(?,?,'test','2026-01-01T00:00:00',?)",
        (wid, content, session),
    )
    conn.commit()


def _ep_insert(conn, content, session="s1", eid=None):
    import hashlib
    eid = eid or hashlib.sha1(content.encode()).hexdigest()[:16]
    conn.execute(
        "INSERT INTO episodic_memory(id, content, source, timestamp, session_id) "
        "VALUES(?,?,'test','2026-01-01T00:00:00',?)",
        (eid, content, session),
    )
    conn.commit()


def _fts_hit_working(conn, query: str) -> list[str]:
    terms = _fts_query_terms(query)
    fts_q = " OR ".join(terms)
    rows = conn.execute(
        "SELECT content FROM fts_working WHERE fts_working MATCH ?", (fts_q,)
    ).fetchall()
    return [r["content"] for r in rows]


def _fts_hit_episodic(conn, query: str) -> list[str]:
    terms = _fts_query_terms(query)
    fts_q = " OR ".join(terms)
    rows = conn.execute(
        "SELECT content FROM fts_episodes WHERE fts_episodes MATCH ?", (fts_q,)
    ).fetchall()
    return [r["content"] for r in rows]


# ---------------------------------------------------------------------------
# 1. Tokenizer unit tests
# ---------------------------------------------------------------------------

class TestCjkBigram:
    def test_pure_chinese(self):
        out = _cjk_bigram("腾讯云")
        tokens = out.split()
        assert "腾" in tokens
        assert "腾讯" in tokens
        assert "讯" in tokens
        assert "讯云" in tokens
        assert "云" in tokens

    def test_two_chars(self):
        tokens = _cjk_bigram("然然").split()
        assert "然" in tokens
        assert "然然" in tokens

    def test_mixed_latin_cjk(self):
        tokens = _cjk_bigram("Docker容器").split()
        assert "Docker" in tokens
        assert "容" in tokens
        assert "容器" in tokens
        assert "器" in tokens

    def test_mixed_number_cjk(self):
        tokens = _cjk_bigram("5美元").split()
        assert "美" in tokens
        assert "美元" in tokens
        assert "元" in tokens

    def test_pure_latin_unchanged(self):
        assert _cjk_bigram("English") == "English"

    def test_pure_latin_sentence(self):
        tokens = _cjk_bigram("hello world").split()
        assert "hello" in tokens
        assert "world" in tokens

    def test_cyrillic_preserved(self):
        tokens = _cjk_bigram("Привет мир").split()
        assert "Привет" in tokens
        assert "мир" in tokens

    def test_empty(self):
        assert _cjk_bigram("") == ""

    def test_non_string_passthrough(self):
        assert _cjk_bigram(None) is None  # type: ignore[arg-type]

    def test_extension_a(self):
        char = "\u3400"  # CJK Extension A
        tokens = _cjk_bigram(char).split()
        assert char in tokens


# ---------------------------------------------------------------------------
# 2. Fresh DB: trigger writes & FTS MATCH
# ---------------------------------------------------------------------------

class TestFreshDbTriggers:
    def test_insert_working_stores_bigram(self, db):
        conn = _open(db)
        _wm_insert(conn, "w1", "腾讯云VPS")
        raw = conn.execute("SELECT content FROM fts_working WHERE id='w1'").fetchone()
        assert raw is not None
        assert "腾讯" in raw["content"]

    def test_fts_match_chinese_working(self, db):
        conn = _open(db)
        _wm_insert(conn, "w1", "腾讯云VPS")
        hits = _fts_hit_working(conn, "腾讯云")
        assert hits, f"No FTS hit; terms={_fts_query_terms('腾讯云')}"

    def test_fts_match_chinese_episodic(self, db):
        conn = _open(db)
        _ep_insert(conn, "然然是AI助手")
        hits = _fts_hit_episodic(conn, "然然")
        assert hits, f"No episodic FTS hit; terms={_fts_query_terms('然然')}"

    def test_content_update_working(self, db):
        conn = _open(db)
        _wm_insert(conn, "w1", "旧内容")
        conn.execute("UPDATE working_memory SET content='新内容腾讯云' WHERE id='w1'")
        conn.commit()
        hits = _fts_hit_working(conn, "腾讯云")
        assert hits, "Updated content should be findable"

    def test_metadata_only_update_no_fts_churn(self, db):
        conn = _open(db)
        _wm_insert(conn, "w1", "腾讯云")
        conn.execute("UPDATE working_memory SET importance=0.9 WHERE id='w1'")
        conn.commit()
        count = conn.execute(
            "SELECT COUNT(*) FROM fts_working WHERE id='w1'"
        ).fetchone()[0]
        assert count == 1, f"Expected 1 FTS row, got {count}"

    def test_delete_working(self, db):
        conn = _open(db)
        _wm_insert(conn, "w1", "腾讯云")
        conn.execute("DELETE FROM working_memory WHERE id='w1'")
        conn.commit()
        hits = _fts_hit_working(conn, "腾讯云")
        assert not hits, "Deleted row should not be findable"

    def test_latin_still_searchable(self, db):
        conn = _open(db)
        _wm_insert(conn, "w2", "Docker container setup")
        hits = _fts_hit_working(conn, "Docker")
        assert hits, "Latin terms should still be searchable"

    def test_cyrillic_still_searchable(self, db):
        conn = _open(db)
        _wm_insert(conn, "w3", "Привет мир Docker")
        # Direct FTS query for Cyrillic term
        rows = conn.execute(
            "SELECT content FROM fts_working WHERE fts_working MATCH ?",
            ('"Привет"',),
        ).fetchall()
        assert rows, "Cyrillic should be searchable"


# ---------------------------------------------------------------------------
# 3. Legacy DB: plain-text FTS — new rows use bigram after init
# ---------------------------------------------------------------------------

class TestLegacyDb:
    def _make_legacy(self, tmp_path: Path) -> Path:
        db = tmp_path / "legacy.db"
        conn = sqlite3.connect(str(db))
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS working_memory (
                id TEXT PRIMARY KEY,
                content TEXT NOT NULL,
                source TEXT,
                timestamp TEXT,
                session_id TEXT,
                importance REAL DEFAULT 0.5,
                metadata_json TEXT DEFAULT '{}',
                consolidated_at TEXT,
                scope TEXT DEFAULT 'session',
                valid_until TEXT,
                summary_of TEXT,
                veracity TEXT DEFAULT 'unknown',
                created_at TEXT DEFAULT (datetime('now'))
            );
            CREATE VIRTUAL TABLE IF NOT EXISTS fts_working USING fts5(
                id UNINDEXED, content
            );
            INSERT INTO working_memory(id, content, source, timestamp, session_id)
                VALUES('old1','腾讯云VPS旧数据','legacy','2026-01-01T00:00:00','s0');
            INSERT INTO fts_working(id, content)
                VALUES('old1','腾讯云VPS旧数据');
        """)
        conn.commit()
        conn.close()
        return db

    def test_init_on_legacy_db_does_not_crash(self, tmp_path, monkeypatch):
        db = self._make_legacy(tmp_path)
        monkeypatch.setenv("MNEMOSYNE_DB_PATH", str(db))
        import mnemosyne.core.beam as _beam
        if hasattr(_beam._thread_local, "conn") and _beam._thread_local.conn:
            try:
                _beam._thread_local.conn.close()
            except Exception:
                pass
            _beam._thread_local.conn = None
        init_beam(db)  # Must not raise

    def test_new_rows_after_init_use_bigram(self, tmp_path, monkeypatch):
        db = self._make_legacy(tmp_path)
        monkeypatch.setenv("MNEMOSYNE_DB_PATH", str(db))
        import mnemosyne.core.beam as _beam
        if hasattr(_beam._thread_local, "conn") and _beam._thread_local.conn:
            try:
                _beam._thread_local.conn.close()
            except Exception:
                pass
            _beam._thread_local.conn = None
        init_beam(db)
        conn = _open(db)
        _wm_insert(conn, "new1", "腾讯云新数据")
        hits = _fts_hit_working(conn, "腾讯云")
        assert any("腾讯" in h for h in hits), f"New row not found; hits={hits}"


# ---------------------------------------------------------------------------
# 4. Copy-DB: production-like schema (vec_working present, persona absent)
# ---------------------------------------------------------------------------

class TestCopyDb:
    def test_init_on_production_snapshot(self, db):
        conn = _open(db)
        # Add tables that exist in production but not in base schema
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS vec_working (
                rowid INTEGER PRIMARY KEY,
                embedding BLOB NOT NULL
            );
            CREATE TABLE IF NOT EXISTS memory_embeddings (
                memory_id TEXT PRIMARY KEY,
                embedding_json TEXT NOT NULL,
                model TEXT
            );
            CREATE TABLE IF NOT EXISTS memory_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                memory_id TEXT,
                event_type TEXT,
                created_at TEXT DEFAULT (datetime('now'))
            );
        """)
        conn.commit()
        conn.close()
        # Second init_beam on this snapshot must not raise
        import mnemosyne.core.beam as _beam
        if hasattr(_beam._thread_local, "conn") and _beam._thread_local.conn:
            try:
                _beam._thread_local.conn.close()
            except Exception:
                pass
            _beam._thread_local.conn = None
        init_beam(db)

    def test_missing_persona_sync_meta_ok(self, db):
        conn = _open(db)
        tables = {r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()}
        assert "working_memory" in tables
        assert "episodic_memory" in tables
        # Production may lack these; they should be created by init_beam
        # but their absence before init must not be an error (handled above).


# ---------------------------------------------------------------------------
# 5. Thread: worker-factory connection has UDF
# ---------------------------------------------------------------------------

class TestThreadConnection:
    def test_worker_thread_has_cjk_bigram_udf(self, db):
        result: list = []
        errors: list = []

        def worker():
            try:
                # Exercise the production factory without conftest's connect wrapper.
                c = sqlite3.dbapi2.connect(str(db), factory=_BeamConnection)
                row = c.execute("SELECT cjk_bigram('腾讯云')").fetchone()
                result.append(row[0])
                c.close()
            except Exception as exc:
                errors.append(str(exc))

        t = threading.Thread(target=worker)
        t.start()
        t.join(timeout=10)
        assert not errors, f"Worker thread error: {errors}"
        assert result and "腾讯" in result[0].split()


# ---------------------------------------------------------------------------
# 6. Idempotent init
# ---------------------------------------------------------------------------

class TestIdempotentInit:
    def test_double_init_does_not_raise(self, db):
        conn = _open(db)
        _wm_insert(conn, "w1", "腾讯云")
        conn.close()
        import mnemosyne.core.beam as _beam
        if hasattr(_beam._thread_local, "conn") and _beam._thread_local.conn:
            try:
                _beam._thread_local.conn.close()
            except Exception:
                pass
            _beam._thread_local.conn = None
        init_beam(db)  # Second call
        conn2 = _open(db)
        count = conn2.execute(
            "SELECT COUNT(*) FROM fts_working WHERE id='w1'"
        ).fetchone()[0]
        assert count == 1, f"Expected 1 FTS row after double init, got {count}"


class TestRegexExtractionToggle:
    """Verify the narrow and full MEMORIA regex opt-outs."""

    def test_disable_regex_extraction_toggle(self, tmp_path, monkeypatch):
        from mnemosyne.core.beam import BeamMemory

        db = tmp_path / "toggle.db"
        bm = BeamMemory(db_path=db)
        text = "I prefer you need a closer look at this configuration."

        monkeypatch.delenv("MNEMOSYNE_DISABLE_MEMORIA_EXTRACTION", raising=False)
        monkeypatch.setenv("MNEMOSYNE_DISABLE_REGEX_EXTRACTION", "1")
        bm.extract_and_store_facts(text, message_idx=1)
        count_disabled = bm.conn.execute("SELECT COUNT(*) FROM memoria_preferences").fetchone()[0]
        assert count_disabled == 0

        monkeypatch.setenv("MNEMOSYNE_DISABLE_REGEX_EXTRACTION", "0")
        bm.extract_and_store_facts(text, message_idx=2)
        count_enabled = bm.conn.execute("SELECT COUNT(*) FROM memoria_preferences").fetchone()[0]
        assert count_enabled > 0


    @pytest.mark.parametrize(("content", "language"), [
        ("First verify the inventory before delivery.", "en"),
        ("Ich möchte die Größe der Testbank prüfen.", "de"),
    ])
    def test_disabled_extractor_returns_zero_counts_and_language(
        self, tmp_path, monkeypatch, content, language,
    ):
        from mnemosyne.core.beam import BeamMemory

        monkeypatch.setenv("MNEMOSYNE_DISABLE_MEMORIA_EXTRACTION", "1")
        bank = BeamMemory(db_path=tmp_path / "toggle.db")
        try:
            assert bank.extract_and_store_facts(content) == {
                "metric": 0, "date": 0, "version": 0, "entity": 0,
                "sequence": 0, "timeline": 0, "negation": 0, "decision": 0,
                "_lang": language,
            }
        finally:
            bank.conn.close()

    @pytest.mark.parametrize("duplicate", [False, True])
    def test_disabled_memoria_releases_write_lock_before_llm(
        self, tmp_path, monkeypatch, duplicate,
    ):
        from mnemosyne.core import beam as beam_module

        monkeypatch.setenv("MNEMOSYNE_NO_EMBEDDINGS", "1")
        monkeypatch.setenv("MNEMOSYNE_DISABLE_MEMORIA_EXTRACTION", "1")
        db_path = tmp_path / "llm-lock.db"
        bank = beam_module.BeamMemory(session_id="test", db_path=db_path)
        content = "The Atlas inventory is ready for delivery."
        calls = []

        def extract(beam, memory_id, text, source, write_policy):
            with closing(sqlite3.connect(db_path, timeout=0)) as writer, writer:
                writer.execute("INSERT INTO extraction_probe VALUES (?)", (memory_id,))
            calls.append(memory_id)

        try:
            if duplicate:
                first_id = bank.remember(content, source="test")
                assert first_id

            # Optional enrichment may produce nothing. The LLM stage must
            # still start without a lock from the ordinary remember() write.
            monkeypatch.setattr(bank, "episodic_graph", None)
            monkeypatch.setattr(bank.annotations, "add", lambda **kwargs: None)
            monkeypatch.setattr(beam_module, "_extract_and_store_facts", extract)
            bank.conn.execute("CREATE TABLE extraction_probe (memory_id TEXT)")
            bank.conn.execute("BEGIN IMMEDIATE")

            memory_id = bank.remember(content, source="test", extract=True)
            assert memory_id
            if duplicate:
                assert memory_id == first_id
            assert calls == [memory_id]
            assert not bank.conn.in_transaction
        finally:
            bank.conn.close()

    @pytest.mark.parametrize("memoria_disabled", [False, True])
    @pytest.mark.parametrize("instructions_disabled", [False, True])
    @pytest.mark.parametrize("regex_kg", [False, True])
    @pytest.mark.parametrize("write_path", ["single", "repeat", "batch"])
    @pytest.mark.parametrize(("content", "expected", "kg_expected"), [
        pytest.param("The dashboard latency reached 250ms under load.",
                     {"fact:metric"}, set(), id="metric"),
        pytest.param("Registry reference for the Atlas team: 2026-05-21.",
                     {"fact:iso_date"}, set(), id="iso-date"),
        pytest.param("Atlas release is scheduled for 2026-05-21.",
                     {"fact:iso_date", "timeline"}, set(), id="timeline"),
        pytest.param("Atlas handover is scheduled for March 29, 2026.",
                     {"fact:named_date"}, set(), id="named-date"),
        pytest.param("Atlas depends on PostgreSQL v14.2 for storage.",
                     {"fact:version"}, set(), id="direct-version"),
        pytest.param("Atlas depends on Python version 3.11 for processing.",
                     {"fact:version"}, set(), id="explicit-version"),
        pytest.param("First synchronize the warehouse inventory.",
                     {"fact:sequence"}, set(), id="sequence"),
        pytest.param("I never return the full payload without validating it first.",
                     {"instruction"}, {"kg:negation"}, id="negation"),
        pytest.param("We selected nginx as the reverse proxy.",
                     set(), {"kg:decision"}, id="decision"),
        pytest.param("The atlas API requires mandatory review before deployment.",
                     set(), {"kg:requires"}, id="entity-action"),
        pytest.param("Always verify the inventory before delivery.",
                     {"instruction"}, set(), id="instruction"),
        pytest.param("I prefer a compact keyboard for writing.",
                     {"preference"}, set(), id="preference"),
    ])
    def test_regex_switches_preserve_input_and_control_memoria_writes(
        self, tmp_path, monkeypatch, memoria_disabled, instructions_disabled,
        regex_kg, write_path, content, expected, kg_expected,
    ):
        from mnemosyne.core.beam import BeamMemory

        monkeypatch.setenv("MNEMOSYNE_NO_EMBEDDINGS", "1")
        monkeypatch.setenv("MNEMOSYNE_DISABLE_MEMORIA_EXTRACTION", " YeS " if memoria_disabled else "0")
        monkeypatch.setenv("MNEMOSYNE_DISABLE_REGEX_EXTRACTION", "1" if instructions_disabled else "0")
        monkeypatch.setenv("MNEMOSYNE_REGEX_KG", "1" if regex_kg else "0")
        db_path = tmp_path / "toggle.db"
        bank = BeamMemory(session_id="memoria-toggle", db_path=db_path)
        try:
            if write_path == "batch":
                [memory_id] = bank.remember_batch([{"content": content, "source": "test"}])
            else:
                memory_id = bank.remember(content, source="test")
                if write_path == "repeat":
                    assert bank.remember(content, source="test") == memory_id
            assert memory_id

            with closing(sqlite3.connect(db_path.as_uri() + "?mode=ro", uri=True)) as reader:
                original = reader.execute(
                    "SELECT id, content FROM working_memory WHERE id = ?", (memory_id,),
                ).fetchall()
                assert original == [(memory_id, content)]
                rows = reader.execute("""
                    SELECT 'fact:' || CASE WHEN fact_type = 'date' THEN key ELSE fact_type END
                    FROM memoria_facts WHERE source_memory_id = :id
                    UNION ALL SELECT 'timeline' FROM memoria_timelines WHERE source_memory_id = :id
                    UNION ALL SELECT 'kg:' || predicate FROM memoria_kg WHERE source_memory_id = :id
                    UNION ALL SELECT 'instruction' FROM memoria_instructions WHERE source_memory_id = :id
                    UNION ALL SELECT 'preference' FROM memoria_preferences WHERE source_memory_id = :id
                """, {"id": memory_id}).fetchall()

            wanted = expected | kg_expected if regex_kg else expected
            if memoria_disabled:
                wanted = set()
            elif instructions_disabled:
                wanted = wanted - {"instruction", "preference"}
            assert {row[0] for row in rows} == wanted
        finally:
            bank.conn.close()

    def test_full_opt_out_keeps_existing_memoria_rows(self, tmp_path, monkeypatch):
        from mnemosyne.core.beam import BeamMemory

        monkeypatch.setenv("MNEMOSYNE_NO_EMBEDDINGS", "1")
        monkeypatch.delenv("MNEMOSYNE_DISABLE_MEMORIA_EXTRACTION", raising=False)
        bank = BeamMemory(db_path=tmp_path / "existing.db")
        try:
            content = "The dashboard latency reached 250ms under load."
            memory_id = bank.remember(content, source="test")
            query = "SELECT id, value FROM memoria_facts WHERE source_memory_id = ?"
            existing = bank.conn.execute(query, (memory_id,)).fetchall()
            assert [row["value"] for row in existing] == ["250ms"]

            monkeypatch.setenv("MNEMOSYNE_DISABLE_MEMORIA_EXTRACTION", "1")
            assert bank.remember(content, source="test") == memory_id
            assert bank.conn.execute(query, (memory_id,)).fetchall() == existing
        finally:
            bank.conn.close()

    def test_memoria_opt_out_leaves_separate_episodic_graph_writer_enabled(self, tmp_path, monkeypatch):
        from mnemosyne.core.beam import BeamMemory

        monkeypatch.setenv("MNEMOSYNE_NO_EMBEDDINGS", "1")
        monkeypatch.setenv("MNEMOSYNE_DISABLE_MEMORIA_EXTRACTION", "1")
        bank = BeamMemory(db_path=tmp_path / "graph.db")
        try:
            memory_id = bank.remember("Atlas uses Copper telemetry.", source="test")
            rows = bank.conn.execute(
                "SELECT subject, predicate, object FROM facts WHERE source_msg_id = ?",
                (memory_id,),
            ).fetchall()
            assert [tuple(row) for row in rows] == [("Atlas", "uses", "Copper")]
        finally:
            bank.conn.close()


class TestPublicRecallEdgeCases:
    """Verify public BeamMemory.recall() lexical admission for Extension A and mixed Han/Hangul."""

    @pytest.mark.parametrize("tier", ["working", "episodic"])
    @pytest.mark.parametrize(("query", "partial"), [("北京市", "北京 京市"), ("腾讯", "腾 讯")])
    def test_crowded_han_pool_retains_exact_public_recall_hit(
        self, tmp_path, monkeypatch, tier, query, partial,
    ):
        """Short partial matches must leave room for an exact Han phrase."""
        from mnemosyne.core.beam import BeamMemory

        monkeypatch.setenv("MNEMOSYNE_NO_EMBEDDINGS", "1")
        monkeypatch.setenv("MNEMOSYNE_POLYPHONIC_RECALL", "0")
        bank = BeamMemory(session_id="han", db_path=tmp_path / "crowded.db")
        try:
            rows = [("exact", query + " " + "長篇記錄的背景說明 " * 32)]
            rows.extend((f"partial-{i:03}", partial) for i in range(300))
            # Keep the partial terms rare enough that BM25 rewards short rows.
            rows.extend((f"unrelated-{i:04}", "background") for i in range(1000))
            with bank.conn:
                bank.conn.executemany(
                    f"INSERT INTO {tier}_memory (id, content, source, timestamp, session_id, importance) "
                    "VALUES (?, ?, 'user', '2026-11-22T00:00:00', 'han', 0.7)",
                    rows,
                )
            results = bank.recall(query, top_k=5, _track_recall=False)
            assert results[0]["id"] == "exact"
        finally:
            bank.conn.close()

    @pytest.mark.parametrize("tier", ["working", "episodic"])
    @pytest.mark.parametrize("query", ["㐀", "㐀㐁", "㐀 backup", "㐀㐁 backup"])
    def test_extension_a_public_recall(self, tmp_path, monkeypatch, tier, query):
        from mnemosyne.core.beam import BeamMemory

        monkeypatch.setenv("MNEMOSYNE_NO_EMBEDDINGS", "1")
        monkeypatch.setenv("MNEMOSYNE_POLYPHONIC_RECALL", "0")
        bm = BeamMemory(session_id="ext-a", db_path=tmp_path / "ext_a.db")
        with bm.conn:
            if tier == "working":
                bm.conn.execute(
                    "INSERT INTO working_memory (id, content, source, timestamp, scope) "
                    "VALUES (?, ?, 'user', '2026-11-22T00:00:00', 'global')",
                    ("exta-1", "前缀 㐀㐁 后缀"),
                )
            else:
                bm.conn.execute(
                    "INSERT INTO episodic_memory (id, content, source, timestamp, importance) "
                    "VALUES (?, ?, 'user', '2026-11-22T00:00:00', 0.8)",
                    ("exta-1", "前缀 㐀㐁 后缀"),
                )
        results = bm.recall(query, top_k=5, _track_recall=False)
        assert [r["id"] for r in results] == ["exta-1"]

    @pytest.mark.parametrize("tier", ["working", "episodic"])
    @pytest.mark.parametrize("query", ["中文 백업은", "中 백업은"])
    def test_mixed_han_hangul_public_recall(self, tmp_path, monkeypatch, tier, query):
        from mnemosyne.core.beam import BeamMemory

        monkeypatch.setenv("MNEMOSYNE_NO_EMBEDDINGS", "1")
        monkeypatch.setenv("MNEMOSYNE_POLYPHONIC_RECALL", "0")
        assert '"백업"*' in _fts_query_terms(query)
        bm = BeamMemory(session_id="han-ko", db_path=tmp_path / "han_ko.db")
        with bm.conn:
            if tier == "working":
                bm.conn.executemany(
                    "INSERT INTO working_memory (id, content, source, timestamp, scope) "
                    "VALUES (?, ?, 'user', '2026-11-22T00:00:00', 'global')",
                    [("ko-target", "백업을 설정했다"), ("han-target", "中文")],
                )
            else:
                bm.conn.executemany(
                    "INSERT INTO episodic_memory (id, content, source, timestamp, importance) "
                    "VALUES (?, ?, 'user', '2026-11-22T00:00:00', 0.8)",
                    [("ko-target", "백업을 설정했다"), ("han-target", "中文")],
                )
        results = bm.recall(query, top_k=5, _track_recall=False)
        assert {r["id"] for r in results} == {"ko-target", "han-target"}

    @pytest.mark.parametrize("tier", ["working", "episodic"])
    def test_stripped_hangul_particle_does_not_admit_unrelated_row(
        self, tmp_path, monkeypatch, tier,
    ):
        from mnemosyne.core.beam import BeamMemory

        monkeypatch.setenv("MNEMOSYNE_NO_EMBEDDINGS", "1")
        monkeypatch.setenv("MNEMOSYNE_POLYPHONIC_RECALL", "0")
        bank = BeamMemory(session_id="particle", db_path=tmp_path / "particle.db")
        try:
            with bank.conn:
                bank.conn.execute(
                    f"INSERT INTO {tier}_memory (id, content, source, timestamp, importance) "
                    "VALUES ('unrelated', 'air55 가 unrelated', 'test', '2026-11-22', 0.8)"
                )
            assert bank.recall("air55", top_k=5, _track_recall=False)
            assert bank.recall("AI가 target meaning", top_k=5, _track_recall=False) == []
        finally:
            bank.conn.close()

    @pytest.mark.parametrize("tier", ["working", "episodic"])
    def test_partial_han_pair_does_not_admit_unrelated_row(self, tmp_path, monkeypatch, tier):
        from mnemosyne.core.beam import BeamMemory

        monkeypatch.setenv("MNEMOSYNE_NO_EMBEDDINGS", "1")
        monkeypatch.setenv("MNEMOSYNE_POLYPHONIC_RECALL", "0")
        bank = BeamMemory(session_id="han-pair", db_path=tmp_path / "han_pair.db")
        try:
            with bank.conn:
                bank.conn.executemany(
                    f"INSERT INTO {tier}_memory (id, content, source, timestamp, importance) "
                    "VALUES (?, ?, 'test', '2026-11-22', 0.8)",
                    [("partial", "前缀㐀㐂后缀"), ("exact", "前缀㐀㐁后缀")],
                )
            results = bank.recall("㐀㐁 backup", top_k=5, _track_recall=False)
            assert [r["id"] for r in results] == ["exact"]
        finally:
            bank.conn.close()

    @pytest.mark.parametrize("tier", ["working", "episodic"])
    def test_short_han_query_keeps_cyrillic_fallback(self, tmp_path, monkeypatch, tier):
        from mnemosyne.core.beam import BeamMemory

        monkeypatch.setenv("MNEMOSYNE_NO_EMBEDDINGS", "1")
        monkeypatch.setenv("MNEMOSYNE_POLYPHONIC_RECALL", "0")
        bank = BeamMemory(session_id="han-ru", db_path=tmp_path / "han_ru.db")
        try:
            with bank.conn:
                bank.conn.execute(
                    f"INSERT INTO {tier}_memory (id, content, source, timestamp, importance) "
                    "VALUES ('target', ?, 'test', '2026-11-22', 0.8)",
                    ("Резервное копирование Яндекс Диска включено по расписанию",),
                )
            results = bank.recall("中 резервная копия", top_k=5, _track_recall=False)
            assert [r["id"] for r in results] == ["target"]
        finally:
            bank.conn.close()

    @pytest.mark.parametrize("tier", ["working", "episodic"])
    def test_short_han_combines_with_exact_lexical_evidence(self, tmp_path, monkeypatch, tier):
        from mnemosyne.core.beam import BeamMemory

        monkeypatch.setenv("MNEMOSYNE_NO_EMBEDDINGS", "1")
        monkeypatch.setenv("MNEMOSYNE_POLYPHONIC_RECALL", "0")
        bank = BeamMemory(session_id="han-evidence", db_path=tmp_path / "han_evidence.db")
        try:
            with bank.conn:
                bank.conn.executemany(
                    f"INSERT INTO {tier}_memory (id, content, source, timestamp, importance) "
                    "VALUES (?, ?, 'test', '2026-11-22', 0.8)",
                    [("han", "前缀㐀㐁后缀"), ("both", "前缀㐀㐁后缀 backup")],
                )
            results = bank.recall("㐀㐁 backup database snapshots", top_k=5, _track_recall=False)
            assert [r["id"] for r in results] == ["both"]
        finally:
            bank.conn.close()

"""Regression coverage for schema-free supplemental CJK working-memory recall."""

import sqlite3

import pytest

from mnemosyne.core import beam, recall_diagnostics


QUERY = "鹽田參觀名額，夜間導覽時間"
TARGET = "鹽田的參觀名額為每日三十人，夜間的導覽時間是晚上七點。"


def test_supplement_preserves_ranked_fts_pool_and_recovers_split_cjk():
    """Append split CJK matches without changing the ranked FTS prefix or schema."""
    with sqlite3.connect(":memory:") as conn:
        conn.row_factory = sqlite3.Row
        conn.executescript(
            "CREATE TABLE working_memory(id TEXT PRIMARY KEY, content TEXT);"
            "CREATE VIRTUAL TABLE fts_working USING fts5(id UNINDEXED, content);"
        )
        fts = [(f"layout-{i:03}", beam._cjk_bigram("鹽田參觀名額 。見出しの例。")) for i in range(64)]
        # Keep a duplicate FTS row outside the original ranked pool. It is
        # still an FTS hit and cannot enter the CJK-only lane.
        conn.executemany("INSERT INTO fts_working VALUES(?,?)", fts + [fts[-1], ("gold", TARGET)])
        conn.executemany("INSERT INTO working_memory VALUES(?,?)", fts + [("gold", TARGET)])
        schema = list(conn.execute("SELECT name, sql FROM sqlite_master ORDER BY name"))
        terms = beam._fts_query_terms(QUERY)
        original = beam._fts_staged_rows(conn, "fts_working", "id", QUERY, 50, terms)
        got = beam._fts_search_working(conn, QUERY, 50)
        assert got[:50] == original
        assert got[50:] == [{"id": "gold", "rank": None, "cjk_supplement": True}]
        assert len({row["id"] for row in got}) == len(got)
        assert list(conn.execute("SELECT name, sql FROM sqlite_master ORDER BY name")) == schema


def test_zero_match_uses_original_fallback():
    """Retain the original CJK fallback when FTS finds no rows."""
    with sqlite3.connect(":memory:") as conn:
        conn.row_factory = sqlite3.Row
        conn.executescript(
            "CREATE TABLE working_memory(id TEXT PRIMARY KEY, content TEXT);"
            "CREATE VIRTUAL TABLE fts_working USING fts5(id UNINDEXED, content);"
        )
        conn.execute("INSERT INTO working_memory VALUES('gold', ?)", (TARGET,))
        conn.execute("INSERT INTO fts_working VALUES('gold', ?)", (TARGET,))
        expected = beam._cjk_like_search(conn, QUERY, 50, working=True)
        assert expected and beam._fts_search_working(conn, QUERY, 50) == expected


def test_addition_needs_evidence_for_each_cjk_run():
    """Reject candidates lacking evidence for a separate query part."""
    with sqlite3.connect(":memory:") as conn:
        conn.row_factory = sqlite3.Row
        conn.executescript(
            "CREATE TABLE working_memory(id TEXT PRIMARY KEY, content TEXT);"
            "CREATE VIRTUAL TABLE fts_working USING fts5(id UNINDEXED, content);"
        )
        rows = [("layout", "鹽田參觀名額 。見出しの例。"), ("gold", TARGET)]
        conn.executemany("INSERT INTO fts_working VALUES(?,?)", rows)
        conn.executemany("INSERT INTO working_memory VALUES(?,?)", rows)
        query = "鹽田參觀名額，火山灰化驗結果"
        terms = beam._fts_query_terms(query)
        original = beam._fts_staged_rows(conn, "fts_working", "id", query, 50, terms)
        assert original and beam._fts_search_working(conn, query, 50) == original


def test_shared_pair_does_not_count_for_an_unanswered_query_part():
    """A shared topic pair cannot satisfy an unanswered query part."""
    query = "屋上花壇の散水、屋上改修の工費"
    rows = [
        ("literal", "屋上花壇の散水 。見出し例。"),
        ("gardening", "屋上の花壇に散水する順番は、入口の壁に掛けた当番表で確認します。"),
    ]
    with sqlite3.connect(":memory:") as conn:
        conn.row_factory = sqlite3.Row
        conn.executescript(
            "CREATE TABLE working_memory(id TEXT PRIMARY KEY, content TEXT);"
            "CREATE VIRTUAL TABLE fts_working USING fts5(id UNINDEXED, content);"
        )
        conn.executemany("INSERT INTO working_memory VALUES(?,?)", rows)
        conn.executemany("INSERT INTO fts_working VALUES(?,?)", rows)
        terms = beam._fts_query_terms(query)
        ranked = beam._fts_staged_rows(conn, "fts_working", "id", query, 50, terms)
        assert [row["id"] for row in ranked] == ["literal"]
        assert beam._fts_search_working(conn, query, 50) == ranked


@pytest.mark.parametrize(
    ("query", "literal", "target", "expected_relevance"),
    [
        (QUERY, "鹽田參觀名額", "鹽田的名額有限，夜間活動另行通知。", 0.5455),
        ("カメラ保管、レンズ清掃", "カメラ保管", "カメラの保管場所でレンズを清掃します。", 1.0),
        ("전시장안내, 주차장요금", "전시장안내", "전시장 안내는 입구에서 받고 주차장 요금은 출구에서 냅니다.", 1.0),
    ],
    ids=["han", "kana", "hangul"],
)
def test_recall_explain_counts_supplement_and_preserves_fts_score(
    tmp_path, monkeypatch, query, literal, target, expected_relevance,
):
    """Credit supplemental rows in explain while preserving existing FTS scores."""
    monkeypatch.setenv("MNEMOSYNE_NO_EMBEDDINGS", "1")
    monkeypatch.setenv("MNEMOSYNE_POLYPHONIC_RECALL", "0")
    memory = beam.BeamMemory(session_id="cjk", db_path=tmp_path / "cjk.db")
    with memory.conn:
        memory.conn.executemany(
            "INSERT INTO working_memory(id,content,source,timestamp,scope)"
            " VALUES(?,?,'preference','2026-09-15T10:00:00','global')",
            [("literal", literal + " 。"), ("gold", target)],
        )

    def recall():
        """Run the same public recall without updating usage counters."""
        return memory.recall(query, top_k=3, explain=True, _track_recall=False)

    with monkeypatch.context() as baseline:
        baseline.setattr(beam, "_supplement_cjk_working", lambda conn, query, rows, k, terms, **kwargs: rows)
        original = {row["id"]: row for row in recall()["results"]}

    payload = recall()
    recovered = {row["id"]: row for row in payload["results"]}
    if query == "전시장안내, 주차장요금":
        assert set(original) == {"literal"}
    else:
        # Han bigrams are now indexed directly in FTS5, so primary FTS already finds gold.
        assert set(original) == {"literal", "gold"}
    assert set(recovered) == {"literal", "gold"}
    # Each target matches both query parts lexically despite being outside MATCH.
    assert recovered["gold"]["keyword_score"] == recovered["gold"]["fts_score"] == expected_relevance
    for key in ("score", "keyword_score", "fts_score"):
        assert recovered["literal"][key] == original["literal"][key]
    stage = next(stage for stage in payload["explain"]["stages"] if stage["name"] == "wm_primary")
    assert stage["raw_count"] == stage["after_filter_count"] == stage["kept_count"] == 2


@pytest.fixture
def supplement_conn():
    """Provide a disposable SQLite store with real FTS5 for bounded-search controls."""
    with sqlite3.connect(":memory:") as conn:
        conn.row_factory = sqlite3.Row
        conn.executescript(
            "CREATE TABLE working_memory(id TEXT PRIMARY KEY, content TEXT);"
            "CREATE VIRTUAL TABLE fts_working USING fts5(id UNINDEXED, content);"
        )
        yield conn


@pytest.mark.parametrize(("raw_hits", "supplements"), [(256, ["gold"]), (257, [])])
def test_supplement_raw_match_boundary(supplement_conn, raw_hits, supplements):
    """Supplement at 256 raw matches and decline the saturated 257-match pool."""
    conn = supplement_conn
    conn.executemany(
        "INSERT INTO fts_working VALUES(?, ?)",
        [(f"literal-{i:03}", beam._cjk_bigram("鹽田參觀名額")) for i in range(raw_hits)],
    )
    conn.execute("INSERT INTO working_memory VALUES('gold', ?)", (TARGET,))
    terms = beam._fts_query_terms(QUERY)
    ranked = beam._fts_staged_rows(conn, "fts_working", "id", QUERY, 50, terms)
    assert len(ranked) == 50
    result = beam._fts_search_working(conn, QUERY, 50)
    assert result[:50] == ranked
    assert [row["id"] for row in result[50:]] == supplements


@pytest.mark.parametrize(("k", "expected"), [(3, 3), (50, 16)])
def test_supplement_candidate_cap(supplement_conn, k, expected):
    """Apply both the requested candidate limit and the sixteen-row supplement cap."""
    conn = supplement_conn
    conn.execute("INSERT INTO fts_working VALUES('literal', '鹽田參觀名額')")
    conn.executemany(
        "INSERT INTO working_memory VALUES(?, ?)",
        [(f"gold-{19 - i:02}", TARGET) for i in range(20)],
    )
    result = beam._fts_search_working(conn, QUERY, k)
    assert result[0]["id"] == "literal"
    assert [row["id"] for row in result[1:]] == [f"gold-{19 - i:02}" for i in range(expected)]


@pytest.fixture
def crowded_han_memory(tmp_path, monkeypatch):
    """Populate real working-memory FTS via the migrated database's write trigger."""
    monkeypatch.setenv("MNEMOSYNE_NO_EMBEDDINGS", "1")
    monkeypatch.setenv("MNEMOSYNE_POLYPHONIC_RECALL", "0")
    memory = beam.BeamMemory(session_id="han-pool", db_path=tmp_path / "han_pool.db")
    yield memory
    memory.conn.close()


def _seed_crowded_han(memory, query, exact_hits, remaining_rows):
    rows = [(f"literal-{i:03}", f"{query} marker{i:03}", 0.1) for i in range(exact_hits)]
    with memory.conn:
        memory.conn.executemany(
            "INSERT INTO working_memory (id,content,importance,source,timestamp,scope) "
            "VALUES (?,?,?,'insight','2026-11-22T00:00:00Z','global')",
            rows + remaining_rows,
        )


@pytest.mark.parametrize(
    ("exact_hits", "expected_supplement", "target_recalled"),
    [
        (49, [], True), (50, ["gold"], True), (255, ["gold"], True),
        (256, ["gold"], True), (257, [], False),
    ],
    ids=["in-50-slot-pool", "out-of-50-slot-pool", "255-regular-matches",
         "256-regular-matches", "257-regular-matches"],
)
def test_unpooled_han_expansion_hit_across_raw_limits(
    crowded_han_memory, exact_hits, expected_supplement, target_recalled,
):
    """Keep the Main recall boundary when Han expansion adds one raw match."""
    query = "甲乙丙 丁戊己"
    memory = crowded_han_memory
    _seed_crowded_han(memory, query, exact_hits, [("gold", "甲乙的丙 丁戊的己", 1.0)])

    terms = beam._fts_query_terms(query)
    raw = memory.conn.execute(
        "SELECT id FROM fts_working WHERE fts_working MATCH ? ORDER BY rank, id",
        (" OR ".join(terms),),
    ).fetchall()
    assert len(raw) == exact_hits + 1 and raw[-1]["id"] == "gold"
    ranked = beam._fts_staged_rows(memory.conn, "fts_working", "id", query, 50, terms)
    assert ("gold" in {row["id"] for row in ranked}) == (exact_hits == 49)

    candidates = beam._fts_search_working(memory.conn, query, 50)
    assert candidates[:50] == ranked
    assert [row["id"] for row in candidates[50:]] == expected_supplement
    ids = [row["id"] for row in memory.recall(query, top_k=3, _track_recall=False)]
    assert ("gold" in ids) == target_recalled
    if target_recalled:
        assert ids[0] == "gold"


def test_unpooled_literal_han_hits_do_not_fill_the_supplement_cap(crowded_han_memory):
    """Literal overflow cannot displace the 16 eligible Han expansion candidates."""
    query = "甲乙丙 丁戊己"
    memory = crowded_han_memory
    _seed_crowded_han(memory, query, 70, [
        (f"split-{i:02}", f"甲乙的丙 丁戊的己 fixture{i:02}", 0.8) for i in range(20)
    ])

    terms = beam._fts_query_terms(query)
    ranked = beam._fts_staged_rows(memory.conn, "fts_working", "id", query, 50, terms)
    assert len(ranked) == 50 and all(row["id"].startswith("literal-") for row in ranked)
    candidates = beam._fts_search_working(memory.conn, query, 50)
    assert candidates[:50] == ranked
    assert candidates[50:] == [
        {"id": f"split-{i:02}", "rank": None, "cjk_supplement": True} for i in range(16)
    ]
    assert len({row["id"] for row in candidates}) == len(candidates)


@pytest.mark.parametrize("expansion_fillers", [0, 260], ids=["small-pool", "saturated-expansion"])
def test_expansion_hits_keep_existing_supplements_and_non_han_match_policy(
    crowded_han_memory, expansion_fillers,
):
    """Keep Kana-only fallback slots and exclude overflow matched by a regular FTS term."""
    query = "甲乙丙カメラ 丁戊己マイク backup"
    memory = crowded_han_memory
    rows = [(f"filler-{i:03}", "甲 unrelated", 0.1) for i in range(expansion_fillers)]
    rows.extend((f"split-{i:02}", f"甲乙的丙 丁戊的己 fixture{i:02}", 0.8) for i in range(20))
    rows.extend([
        ("outside-match", "カメのラ マイのク", 0.8),
        ("ordinary-overflow", "甲乙的丙 丁戊的己 カメラ " + "background " * 40, 0.8),
    ])
    _seed_crowded_han(memory, query, 70, rows)

    terms = beam._fts_query_terms(query)
    raw = memory.conn.execute(
        "SELECT id FROM fts_working WHERE fts_working MATCH ?",
        (" OR ".join(terms),),
    )
    raw_ids = {row["id"] for row in raw}
    assert len(raw_ids) == 91 + expansion_fillers
    assert "ordinary-overflow" in raw_ids
    assert "outside-match" not in raw_ids
    ranked = beam._fts_staged_rows(memory.conn, "fts_working", "id", query, 50, terms)
    assert len(ranked) == 50 and all(row["id"].startswith("literal-") for row in ranked)

    candidates = beam._fts_search_working(memory.conn, query, 50)
    assert candidates[:50] == ranked
    assert [row["id"] for row in candidates[50:]] == [
        "outside-match", *(f"split-{i:02}" for i in range(15)),
    ]


def test_mixed_cjk_supplement_can_recover_split_two_character_han_runs(crowded_han_memory):
    """Use Kana evidence when adjacent two-character Han runs match only by unigram."""
    query = "甲乙カメラ 丁戊マイク"
    memory = crowded_han_memory
    _seed_crowded_han(memory, query, 50, [("gold", "甲の乙 カメのラ 丁の戊 マイのク", 1.0)])

    terms = beam._fts_query_terms(query)
    raw = memory.conn.execute(
        "SELECT id FROM fts_working WHERE fts_working MATCH ? ORDER BY rank, id",
        (" OR ".join(terms),),
    ).fetchall()
    assert len(raw) == 51 and raw[-1]["id"] == "gold"
    candidates = beam._fts_search_working(memory.conn, query, 50)
    assert candidates[50:] == [{"id": "gold", "rank": None, "cjk_supplement": True}]


@pytest.mark.parametrize("tier", ["working", "episodic"])
def test_kana_compound_survives_nonempty_fts(crowded_han_memory, tier):
    """Keep a Kana substring result when Han indexing creates other MATCH hits."""
    memory = crowded_han_memory
    query = "カメラ"
    with memory.conn:
        memory.conn.executemany(
            f"INSERT INTO {tier}_memory(id,content,source,timestamp,session_id) "
            "VALUES (?,?,'insight','2026-11-22T00:00:00Z','han-pool')",
            [
                ("gold", "カメラアプリ"),
                ("literal-short", "甲カメラ"),
                ("literal-long", "乙カメラ " + "background " * 20),
                ("partial", "カメをラ"),
            ],
        )
    table, key, search = (
        ("fts_episodes", "rowid", beam._fts_search) if tier == "episodic"
        else ("fts_working", "id", beam._fts_search_working)
    )
    ranked = beam._fts_staged_rows(memory.conn, table, key, query, 20, beam._fts_query_terms(query))
    assert len(ranked) == 2 and ranked[0]["rank"] < ranked[1]["rank"]
    candidates = search(memory.conn, query, 20)
    assert candidates[:2] == ranked

    results = {r["id"]: r for r in memory.recall(query, top_k=5, _track_recall=False)}
    assert {"gold", "literal-short", "literal-long"} <= results.keys()
    if tier == "episodic":
        assert len(candidates) == 3
        assert results["gold"]["fts_score"] == 0.0
        assert results["literal-short"]["fts_score"] == 1.0
        assert results["literal-long"]["fts_score"] == 0.0
        assert "partial" not in results


@pytest.mark.parametrize(
    ("pool_limit", "vector_hits", "expected"), [(1, 0, 0), (3, 0, 2), (25, 0, 16), (25, 16, 4)],
)
def test_episodic_kana_supplement_respects_capacity_and_visibility(
    crowded_han_memory, pool_limit, vector_hits, expected,
):
    """Filter before capping and retain the ranked prefix without duplicates."""
    memory = crowded_han_memory
    query = "カメラ"
    with memory.conn:
        memory.conn.executemany(
            "INSERT INTO episodic_memory(id,content,source,timestamp,session_id) "
            "VALUES (?,?,'insight','2026-11-22T00:00:00Z',?)",
            [("literal", "甲カメラ", "local")]
            + [(f"local-{i}", f"カメラアプリ {i}", "local") for i in range(20)]
            + [(f"foreign-{i}", f"カメラアプリ {i}", "foreign") for i in range(20)],
        )
    ranked = beam._fts_staged_rows(
        memory.conn, "fts_episodes", "rowid", query, pool_limit, beam._fts_query_terms(query),
    )
    vector_rowids = {
        row["rowid"] for row in memory.conn.execute(
            "SELECT rowid FROM episodic_memory WHERE id LIKE 'local-%' ORDER BY rowid DESC LIMIT ?",
            (vector_hits,),
        )
    }
    rows = beam._fts_search(
        memory.conn, query, k=pool_limit, where_sql="session_id = ?", where_params=("local",),
        vector_rowids=vector_rowids,
    )
    assert len(ranked) == 1 and rows[:1] == ranked
    assert len(rows[1:]) == expected
    assert len({row["rowid"] for row in rows}) == len(rows)
    local = {
        row["rowid"] for row in memory.conn.execute(
            "SELECT rowid FROM episodic_memory WHERE session_id = 'local'",
        )
    }
    assert all(row["rowid"] in local - vector_rowids for row in rows)


@pytest.mark.parametrize(
    ("foreign_hits", "visible_hits", "expect_supplement"),
    [(19, 0, True), (20, 0, True), (18, 2, True), (0, 20, False)],
    ids=["nineteen-foreign", "twenty-foreign", "mixed-pool", "full-visible-pool"],
)
def test_episodic_kana_capacity_counts_only_visible_ranked_hits(
    crowded_han_memory, foreign_hits, visible_hits, expect_supplement,
):
    """Invisible ranked rows cannot suppress local Kana recovery or alter BM25."""
    memory = crowded_han_memory
    query = "カメラ"
    with memory.conn:
        memory.conn.executemany(
            "INSERT INTO episodic_memory(id,content,source,timestamp,session_id,scope,importance) "
            "VALUES (?,?,'insight','2026-11-22T00:00:00Z',?,'session',0.8)",
            [("gold", "カメラアプリ", "han-pool"), ("other-kana", "カメラライト", "han-pool")]
            + [(f"foreign-{i}", "甲カメラ", "foreign") for i in range(foreign_hits)]
            + [(f"local-{i}", "乙カメラ " + "background " * (1 + i), "han-pool")
               for i in range(visible_hits)],
        )
    ranked = beam._fts_staged_rows(
        memory.conn, "fts_episodes", "rowid", query, 20, beam._fts_query_terms(query),
    )
    assert len(ranked) == foreign_hits + visible_hits
    payload = memory.recall(query, top_k=5, _cross_session=False, explain=True, _track_recall=False)
    results = {row["id"]: row for row in payload["results"]}
    assert not any(mid.startswith("foreign-") for mid in results)
    expected_ids = {"gold", "other-kana"} if expect_supplement else set()
    assert results.keys() & {"gold", "other-kana"} == expected_ids
    stages = {stage["name"]: stage for stage in payload["explain"]["stages"]}
    assert stages["em_primary"]["raw_count"] == len(ranked)
    assert stages["em_primary"]["after_filter_count"] == visible_hits
    assert ("em_kana_supplement" in stages) == expect_supplement
    if visible_hits == 2:
        rowids = {r["id"]: r["rowid"] for r in memory.conn.execute("SELECT id,rowid FROM episodic_memory")}
        ranks = {row["rowid"]: row["rank"] for row in ranked}
        best, worst = min(ranks.values()), max(ranks.values())
        for mid in ("local-0", "local-1"):
            assert results[mid]["fts_score"] == round(1 - (ranks[rowids[mid]] - best) / (worst - best), 4)


@pytest.mark.parametrize(
    ("tier", "raw_hits"),
    [("working", 75), ("episodic", 75), ("working", beam._CJK_SUPPLEMENT_RAW_LIMIT)],
)
def test_filtered_kana_supplement_depends_on_raw_pool_without_reusing_excluded_ranks(
    crowded_han_memory, tier, raw_hits,
):
    memory = crowded_han_memory
    with memory.conn:
        memory.conn.executemany(
            f"INSERT INTO {tier}_memory(id,content,source,timestamp,session_id,scope,importance) "
            "VALUES (?,?,?,'2026-11-22T00:00:00Z','han-pool','global',0.8)",
            [(f"archive-{i}", "甲カメラ", "archive") for i in range(raw_hits)]
            + [("target", "カメラアプリ", "decision")],
        )

    payload = memory.recall("カメラ", top_k=5, source="decision", _track_recall=False, explain=True)
    stages = {stage["name"]: stage for stage in payload["explain"]["stages"]}
    if raw_hits == beam._CJK_SUPPLEMENT_RAW_LIMIT:
        assert payload["results"] == []
        assert stages["wm_primary"]["raw_count"] == 0
        return
    assert [(row["id"], row["tier"], row["fts_score"]) for row in payload["results"]] == [
        ("target", tier, 0.0),
    ]
    if tier == "working":
        assert stages["wm_primary"]["raw_count"] == 1
    else:
        assert stages["em_primary"]["raw_count"] == 0
        assert stages["em_kana_supplement"]["kept_count"] == 1


def test_episodic_kana_supplement_explained_without_counting_empty_pool_fallback(
    crowded_han_memory, monkeypatch,
):
    """Explain the supplemental hit without changing the historical fallback metrics."""
    memory = crowded_han_memory
    diagnostics = recall_diagnostics.RecallDiagnostics()
    monkeypatch.setattr(recall_diagnostics, "get_diagnostics", lambda: diagnostics)
    with memory.conn:
        memory.conn.executemany(
            "INSERT INTO episodic_memory(id,content,source,timestamp,session_id) "
            "VALUES (?,?,'insight','2026-11-22T00:00:00Z','han-pool')",
            [("literal", "甲カメラ"), ("gold", "カメラアプリ")],
        )

    payload = memory.recall("カメラ", top_k=3, explain=True)
    assert {row["id"] for row in payload["results"]} == {"literal", "gold"}
    snapshot = diagnostics.snapshot()
    assert snapshot["totals"]["calls"] == 1
    assert snapshot["totals"]["calls_using_em_fallback"] == 0
    assert snapshot["by_tier"]["em_fallback"]["total_hits"] == 0
    assert snapshot["by_tier"]["em_fts"]["total_hits"] == 1
    stages = {stage["name"]: stage for stage in payload["explain"]["stages"]}
    assert stages["em_primary"]["raw_count"] == stages["em_primary"]["kept_count"] == 1
    assert stages["em_kana_supplement"]["raw_count"] == stages["em_kana_supplement"]["kept_count"] == 1


def test_episodic_kana_date_filter_work_does_not_scale_with_bank():
    """Apply a broad indexed date filter only to the bounded windows."""
    with sqlite3.connect(":memory:") as conn:
        conn.row_factory = sqlite3.Row
        conn.executescript(
            "CREATE TABLE episodic_memory(id TEXT PRIMARY KEY, content TEXT, timestamp TEXT);"
            "CREATE INDEX idx_em_timestamp ON episodic_memory(timestamp);"
        )
        counts = []
        for start, size in [(0, 1_000), (1_000, 8_000)]:
            with conn:
                conn.executemany(
                    "INSERT INTO episodic_memory VALUES (?,?,?)",
                    [(str(i), "カメラアプリ", f"2026-11-{1 + i % 28:02d}") for i in range(start, size)],
                )
                conn.execute("ANALYZE")
            steps = 0

            def count_steps():
                nonlocal steps
                steps += 1
                return 0

            conn.set_progress_handler(count_steps, 100)
            try:
                rows = beam._cjk_supplement_candidates(
                    conn, [("カメラ",)], "timestamp >= ? AND timestamp < ?",
                    ("2026-11-01", "2026-12-01"), working=False,
                )
            finally:
                conn.set_progress_handler(None, 0)
            assert {row["rowid"] for row in rows} == (
                set(range(1, 385)) | set(range(size - 127, size + 1))
            )
            counts.append(steps)
    assert counts[1] < counts[0] * 2


def test_supplement_bounded_rowid_windows(supplement_conn):
    """Include boundary rows from the head and tail while excluding the middle."""
    conn = supplement_conn
    conn.execute("INSERT INTO fts_working VALUES('literal', '鹽田參觀名額')")
    edge_rows = {1, 384, 385, 387, 388, 515}
    conn.executemany(
        "INSERT INTO working_memory(rowid,id,content) VALUES(?,?,?)",
        [(i, str(i), TARGET if i in edge_rows else "background") for i in range(1, 516)],
    )
    result = beam._fts_search_working(conn, QUERY, 50)
    assert [row["id"] for row in result] == ["literal", "1", "384", "388", "515"]


@pytest.mark.parametrize(
    ("query", "allowed"),
    [
        ("天地，玄黃，宇宙，洪荒", True),
        ("天地，玄黃，宇宙，洪荒，日月", False),
        ("天地玄黃宇宙洪荒日月盈昃辰宿列張寒來暑往秋收冬藏閏餘成歲律呂調陽雲", True),
        ("天地玄黃宇宙洪荒日月盈昃辰宿列張寒來暑往秋收冬藏閏餘成歲律呂調陽雲騰", False),
    ],
)
def test_supplement_query_limits(supplement_conn, query, allowed):
    """Bound query work by the permitted number of CJK runs and pairs."""
    conn = supplement_conn
    conn.execute("INSERT INTO working_memory VALUES('gold', ?)", (query,))
    # Supply a ranked hit directly to isolate the supplement's query guards.
    ranked = [{"id": "literal", "rank": -1.0}]
    terms = beam._fts_query_terms(query)
    result = beam._supplement_cjk_working(conn, query, ranked, 50, terms)
    assert result[:1] == ranked
    assert [row["id"] for row in result[1:]] == (["gold"] if allowed else [])


def test_supplement_sqlite_error_preserves_ranked_pool(supplement_conn):
    """Keep the original ranked candidates when supplemental SQL fails."""
    conn = supplement_conn
    conn.execute("INSERT INTO fts_working VALUES('literal', '鹽田參觀名額')")
    terms = beam._fts_query_terms(QUERY)
    ranked = beam._fts_staged_rows(conn, "fts_working", "id", QUERY, 50, terms)
    assert ranked
    conn.execute("DROP TABLE working_memory")
    assert beam._fts_search_working(conn, QUERY, 50) == ranked


@pytest.mark.parametrize(
    ("field", "blocked", "kwargs"),
    [
        ("session_id", "foreign", {}),
        ("valid_until", "2000-01-01T00:00:00Z", {}),
        ("superseded_by", "replacement", {}),
        ("source", "other", {"source": "preference"}),
        ("timestamp", "2000-01-01T00:00:00Z", {"from_date": "2026-01-01"}),
        ("author_id", "other", {"author_id": "requested"}),
        ("channel_id", "other", {"channel_id": "requested"}),
        ("veracity", "false", {"veracity": "confirmed"}),
        ("memory_type", "other", {"memory_type": "fact"}),
    ],
)
def test_filtered_supplements_do_not_consume_visible_slots(
    tmp_path, monkeypatch, field, blocked, kwargs,
):
    """Apply recall visibility filters before filling supplemental slots."""
    monkeypatch.setenv("MNEMOSYNE_NO_EMBEDDINGS", "1")
    monkeypatch.setenv("MNEMOSYNE_POLYPHONIC_RECALL", "0")
    memory = beam.BeamMemory(session_id="local", db_path=tmp_path / "visible.db")
    with memory.conn:
        memory.conn.executemany(
            "INSERT INTO working_memory(id,content,source,timestamp,scope,session_id)"
            " VALUES(?,?,'preference','2026-09-15T10:00:00',?,?)",
            [("literal", "鹽田參觀名額", "session", "local")]
            + [(f"foreign-{i}", TARGET, "session", "local") for i in range(20)]
            + [("gold", "鹽田的名額有限，夜間活動另行通知。", "session", "local")],
        )
        for column, value in (
            ("author_id", "requested"), ("channel_id", "requested"),
            ("veracity", "confirmed"), ("memory_type", "fact"),
        ):
            memory.conn.execute(f"UPDATE working_memory SET {column} = ?", (value,))
        memory.conn.execute(
            f"UPDATE working_memory SET {field} = ? WHERE id LIKE 'foreign-%'", (blocked,),
        )
    result = memory.recall(QUERY, top_k=3, _cross_session=False, _track_recall=False, **kwargs)
    assert {row["id"] for row in result} == {"literal", "gold"}


def test_supplement_rejects_insufficient_pair_evidence(supplement_conn):
    """Reject a candidate outside MATCH with too few independent character pairs."""
    conn = supplement_conn
    conn.execute("INSERT INTO working_memory VALUES('literal', '天地玄黃')")
    conn.execute("INSERT INTO working_memory VALUES('weak', '天地')")
    conn.execute("INSERT INTO fts_working VALUES('literal', '天地玄黃')")
    assert [row["id"] for row in beam._fts_search_working(conn, "天地玄黃", 50)] == ["literal"]


def test_bigram_fts_admits_weak_pair_ranked_after_literal(supplement_conn):
    """With CJK bigram FTS5, a weak-pair candidate in FTS ranks after literal by BM25."""
    conn = supplement_conn
    rows = [("literal", "天地玄黃"), ("weak", "天地")]
    conn.executemany("INSERT INTO working_memory VALUES(?,?)", rows)
    conn.executemany(
        "INSERT INTO fts_working VALUES(?,?)",
        [(rid, beam._cjk_bigram(text)) for rid, text in rows],
    )
    results = beam._fts_search_working(conn, "天地玄黃", 50)
    assert [row["id"] for row in results] == ["literal", "weak"]
    assert results[0]["rank"] < results[1]["rank"]


def test_supplement_rejects_positive_score_below_floor(supplement_conn, monkeypatch):
    """Enforce the relevance floor even when lexical similarity is positive."""
    monkeypatch.setenv("MNEMOSYNE_LEXICAL_GATE_MIN", "0.9")
    conn = supplement_conn
    conn.execute("INSERT INTO fts_working VALUES('literal', '鹽田參觀名額')")
    conn.execute("INSERT INTO working_memory VALUES('weak', '鹽田的名額有限，夜間活動另行通知。')")
    assert [row["id"] for row in beam._fts_search_working(conn, QUERY, 50)] == ["literal"]


def test_staged_short_pool_excludes_raw_hits(supplement_conn):
    """Exclude raw MATCH hits omitted from a shorter staged FTS pool."""
    conn = supplement_conn
    query = "전시장안내에서, 주차장요금은"
    target = "전시장 안내는 입구에서 받고 주차장 요금은 출구에서 냅니다."
    conn.execute("INSERT INTO fts_working VALUES('literal', '전시장안내')")
    conn.execute("INSERT INTO fts_working VALUES('outside', '전시장안내가 주차장요금은')")
    conn.execute("INSERT INTO working_memory VALUES('outside', '전시장안내가 주차장요금은')")
    conn.execute("INSERT INTO working_memory VALUES('gold', ?)", (target,))
    terms = beam._fts_query_terms(query)
    assert beam._fts_precise_terms(query) != terms
    ranked = [{"id": "literal", "rank": -1.0}]
    result = beam._supplement_cjk_working(conn, query, ranked, 50, terms)
    assert result == ranked + [{"id": "gold", "rank": None, "cjk_supplement": True}]


@pytest.mark.parametrize(
    ("query", "allowed"),
    [("天地玄，宇宙洪，日月盈，寒來暑", True), ("天地玄，宇宙洪，日月盈，寒來暑，秋收冬", False)],
)
def test_query_run_limit_through_fts(supplement_conn, query, allowed):
    """Exercise the run-count guard through the actual FTS entry point."""
    conn = supplement_conn
    literal = query.split("，")[0]
    target = query.replace("，", "的")
    conn.execute("INSERT INTO fts_working VALUES('literal', ?)", (literal,))
    conn.execute("INSERT INTO working_memory VALUES('gold', ?)", (target,))
    result = beam._fts_search_working(conn, query, 50)
    assert result[0]["id"] == "literal"
    assert [row["id"] for row in result[1:]] == (["gold"] if allowed else [])


def test_supplement_preserves_multiple_bm25_scores(tmp_path, monkeypatch):
    """Leave distinct existing BM25 scores unchanged when appending a candidate."""
    monkeypatch.setenv("MNEMOSYNE_NO_EMBEDDINGS", "1")
    monkeypatch.setenv("MNEMOSYNE_POLYPHONIC_RECALL", "0")
    memory = beam.BeamMemory(session_id="cjk", db_path=tmp_path / "ranks.db")
    with memory.conn:
        memory.conn.executemany(
            "INSERT INTO working_memory(id,content,source,timestamp,scope)"
            " VALUES(?,?,'preference','2026-09-15T10:00:00','global')",
            [
                ("short", "鹽田參觀名額"),
                ("long", "鹽田參觀名額 " + "background " * 30),
                ("gold", "鹽田的名額有限，夜間活動另行通知。"),
            ],
        )
    ranked = beam._fts_staged_rows(
        memory.conn, "fts_working", "id", QUERY, 50, beam._fts_query_terms(QUERY),
    )
    # CJK bigram FTS5 indexes all three rows, giving 3 distinct BM25 scores.
    assert len({row["rank"] for row in ranked}) == 3
    with monkeypatch.context() as baseline:
        baseline.setattr(beam, "_supplement_cjk_working", lambda conn, query, rows, k, terms, **kw: rows)
        original = {row["id"]: row for row in memory.recall(QUERY, top_k=5, _track_recall=False)}
    result = {row["id"]: row for row in memory.recall(QUERY, top_k=5, _track_recall=False)}
    assert set(result) == set(original) | {"gold"}
    assert result["gold"]["keyword_score"] == result["gold"]["fts_score"] >= 0.5455
    for mid in original:
        assert result[mid]["fts_score"] == original[mid]["fts_score"]


def test_supplement_preserves_multiple_bm25_scores_for_appended_candidate(tmp_path, monkeypatch):
    """Leave distinct existing BM25 scores unchanged when appending an outside-MATCH candidate."""
    monkeypatch.setenv("MNEMOSYNE_NO_EMBEDDINGS", "1")
    monkeypatch.setenv("MNEMOSYNE_POLYPHONIC_RECALL", "0")
    query = "전시장안내, 주차장요금"
    memory = beam.BeamMemory(session_id="cjk", db_path=tmp_path / "ranks_appended.db")
    with memory.conn:
        memory.conn.executemany(
            "INSERT INTO working_memory(id,content,source,timestamp,scope)"
            " VALUES(?,?,'preference','2026-09-15T10:00:00','global')",
            [
                ("short", "전시장안내"),
                ("long", "전시장안내 " + "background " * 30),
                ("gold", "전시장 안내는 입구에서 받고 주차장 요금은 출구에서 냅니다."),
            ],
        )
    ranked = beam._fts_staged_rows(
        memory.conn, "fts_working", "id", query, 50, beam._fts_query_terms(query),
    )
    assert len({row["rank"] for row in ranked}) == 2
    with monkeypatch.context() as baseline:
        baseline.setattr(beam, "_supplement_cjk_working", lambda conn, q, rows, k, terms, **kw: rows)
        original = {row["id"]: row for row in memory.recall(query, top_k=5, _track_recall=False)}
    assert set(original) == {"short", "long"}
    result = {row["id"]: row for row in memory.recall(query, top_k=5, _track_recall=False)}
    assert set(result) == {"short", "long", "gold"}
    assert result["gold"]["keyword_score"] == result["gold"]["fts_score"] == 1.0
    for mid in original:
        assert result[mid]["fts_score"] == original[mid]["fts_score"]


@pytest.mark.parametrize(
    ("query", "literal", "target"),
    [
        (QUERY, "鹽田參觀名額", TARGET),
        (
            "天地玄黃宇宙洪荒日月盈昃辰宿列張寒來暑往秋收冬藏閏餘成歲律呂調陽雲",
            "天地玄黃宇宙洪荒日月盈昃辰宿列張寒來暑往秋收冬藏閏餘成歲律呂調陽雲",
            "天地玄黃宇宙洪荒日月盈昃辰宿列張的寒來暑往秋收冬藏閏餘成歲律呂調陽雲",
        ),
    ],
    ids=["short-query", "32-distinct-pairs"],
)
@pytest.mark.parametrize("target_position", [1, 599], ids=["head", "tail"])
def test_filtered_cjk_recall_at_31_variable_limit(
    tmp_path, monkeypatch, target_position, query, literal, target,
):
    """Preserve filtered recall in both row windows under a low SQLite bind limit."""
    monkeypatch.setenv("MNEMOSYNE_NO_EMBEDDINGS", "1")
    monkeypatch.setenv("MNEMOSYNE_POLYPHONIC_RECALL", "0")
    memory = beam.BeamMemory(session_id="local", db_path=tmp_path / "limits.db")
    if not hasattr(memory.conn, "setlimit"):
        pytest.skip("runtime SQLite limits require Python 3.11+")
    rows = [("literal", literal)]
    rows.extend((f"background-{i}", "background") for i in range(598))
    rows.insert(target_position, ("gold", target))
    with memory.conn:
        memory.conn.executemany(
            "INSERT INTO working_memory"
            "(id,content,source,timestamp,scope,session_id,author_id,author_type,"
            "channel_id,veracity,memory_type)"
            " VALUES(?,?,'preference','2026-09-15T10:00:00','session','local',"
            "'alice','human','channel','confirmed','fact')",
            rows,
        )
    kwargs = dict(
        top_k=3, _cross_session=False, _track_recall=False, source="preference",
        author_id="alice", author_type="human", channel_id="channel",
        veracity="confirmed", memory_type="fact", from_date="2026-01-01", to_date="2026-12-31",
    )
    expected = memory.recall(query, **kwargs)
    assert {row["id"] for row in expected} == {"literal", "gold"}
    memory.conn.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 31)
    # Flush prepared statements so the lowered limit applies to every query.
    for i in range(160):
        memory.conn.execute(f"SELECT {i}").fetchall()
    assert memory.recall(query, **kwargs) == expected


@pytest.mark.parametrize("k", [1, 50])
def test_supplement_orders_by_score_before_rowid_and_cap(supplement_conn, k):
    """Prefer stronger evidence before rowid tie-breaking and candidate truncation."""
    conn = supplement_conn
    conn.execute("INSERT INTO fts_working VALUES('literal', '鹽田參觀名額')")
    conn.executemany(
        "INSERT INTO working_memory VALUES(?, ?)",
        [(f"weak-{i:02}", "鹽田的名額有限，夜間活動另行通知。") for i in range(20)]
        + [("gold", TARGET)],
    )
    result = beam._fts_search_working(conn, QUERY, k)
    assert result[0]["id"] == "literal"
    assert result[1]["id"] == "gold"
    assert len(result[1:]) == min(k, 16)
    assert [row["id"] for row in result[2:]] == [f"weak-{i:02}" for i in range(min(k, 16) - 1)]


def test_bind_fallback_preserves_groups_filters_and_row_windows(supplement_conn):
    """Low bind budgets preserve each run, visibility, NULL rejection and bounds."""
    conn = supplement_conn
    conn.execute("ALTER TABLE working_memory ADD COLUMN visible INTEGER")
    runs = ("天地玄黃宇宙洪荒日月盈昃辰宿列張寒", "來暑往秋收冬藏閏餘成歲律呂調陽雲騰")
    groups = [tuple(run[i:i + 2] for i in range(len(run) - 1)) for run in runs]
    both = "天地、來暑"
    special = {1: (both, 1), 2: (both, 0), 3: ("天地玄黃", 1),
               4: (None, 1), 385: (both, 1), 600: (both, 1)}
    conn.executemany(
        "INSERT INTO working_memory(rowid,id,content,visible) VALUES(?,?,?,?)",
        [(i, str(i), *special.get(i, ("background", 1))) for i in range(1, 601)],
    )
    expected = beam._cjk_supplement_candidates(conn, groups, "visible = ?", (1,))
    assert {row["id"] for row in expected} == {"1", "600"}
    if not hasattr(conn, "setlimit"):
        pytest.skip("runtime SQLite limits require Python 3.11+")
    conn.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 31)
    for i in range(160):
        conn.execute(f"SELECT {i}").fetchall()
    actual = beam._cjk_supplement_candidates(conn, groups, "visible = ?", (1,))
    assert {row["id"] for row in actual} == {"1", "600"}

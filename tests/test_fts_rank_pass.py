"""The staged FTS rank pass must cost one MATCH, not one per candidate (#1518)."""

from mnemosyne.core.beam import BeamMemory, _fts_query_terms, _fts_staged_rows


def test_episode_rank_pass_does_not_push_rowids_into_the_match(tmp_path):
    """A rowid constraint makes FTS5 repeat the whole MATCH once per id."""
    beam = BeamMemory(session_id="rank-pass", db_path=tmp_path / "rank.db")
    beam.conn.executemany(
        "INSERT INTO episodic_memory (id, content, session_id, scope)"
        " VALUES (?, ?, 'rank-pass', 'global')",
        [(f"e{i}", "orchid " * (i + 1) + "re-index") for i in range(12)],
    )
    beam.conn.commit()
    query = "orchid re-index"
    terms = _fts_query_terms(query)
    statements = []
    beam.conn.set_trace_callback(statements.append)
    try:
        rows = _fts_staged_rows(beam.conn, "fts_episodes", "rowid", query, 8, terms)
    finally:
        beam.conn.set_trace_callback(None)

    assert len(rows) == 8
    assert not [s for s in statements if "rowid IN (" in s and "MATCH" in s]
    expected = dict(beam.conn.execute(
        "SELECT rowid, rank FROM fts_episodes WHERE fts_episodes MATCH ?",
        (" OR ".join(terms),),
    ).fetchall())
    assert [(r["rowid"], r["rank"]) for r in rows] == [
        (r["rowid"], expected[r["rowid"]]) for r in rows
    ]

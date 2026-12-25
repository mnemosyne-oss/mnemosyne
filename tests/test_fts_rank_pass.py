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

    # Candidate selection orders and limits its statements; the rank pass does neither.
    rank_passes = [
        s for s in statements
        if s.startswith("SELECT rowid, rank FROM fts_episodes") and "ORDER BY" not in s
    ]
    assert len(rank_passes) == 1
    assert "rowid IN (" not in rank_passes[0]
    expected = beam.conn.execute(
        "SELECT rowid, rank FROM fts_episodes WHERE fts_episodes MATCH ?"
        " ORDER BY rank, rowid LIMIT 8",
        (" OR ".join(terms),),
    ).fetchall()
    assert [(r["rowid"], r["rank"]) for r in rows] == [tuple(r) for r in expected]

"""Public regression coverage for #726 batch transaction ownership."""

import contextlib
import sqlite3
from pathlib import Path

import pytest

import mnemosyne.core.beam as beam_module
from mnemosyne.batch_tool import apply_beam_batch, validate_batch_operations
from mnemosyne.core.beam import BeamMemory, _deferred_commits, _guarded_transaction


def _beam(tmp_path):
    return BeamMemory(
        session_id="batch-owner-726", db_path=Path(tmp_path) / "batch-owner.db"
    )


def _count_content(conn, content):
    return conn.execute(
        "SELECT COUNT(*) FROM working_memory WHERE content = ?", (content,)
    ).fetchone()[0]


def _connection_context(conn):
    with conn:
        pass


@pytest.mark.parametrize(
    "attempt_commit",
    [
        pytest.param(lambda c: c.executescript("SELECT 1;"), id="connection-script"),
        pytest.param(lambda c: c.cursor().executescript("SELECT 1;"), id="cursor-script"),
        pytest.param(_connection_context, id="connection-context"),
        pytest.param(lambda c: c.execute("COMMIT"), id="connection-sql"),
        pytest.param(lambda c: c.cursor().execute("; /* note */ END"), id="cursor-sql"),
        pytest.param(lambda c: c.executemany("COMMIT", [()]), id="connection-many"),
        pytest.param(lambda c: c.cursor().executemany("COMMIT", [()]), id="cursor-many"),
        pytest.param(lambda c: c.execute("SELECT 1").execute("COMMIT"), id="shortcut-cursor"),
        pytest.param(
            lambda c: c.executemany(
                "INSERT INTO markers VALUES (?)", [("extra",)]
            ).execute("COMMIT"),
            id="executemany-cursor",
        ),
    ],
)
@pytest.mark.parametrize("caller_owned", [False, True])
def test_deferred_batch_rejects_early_commit(tmp_path, attempt_commit, caller_owned):
    beam = _beam(tmp_path)
    target_id = beam.remember("greenhouse thermostat")
    conn = beam.conn
    conn.execute("CREATE TABLE markers (value TEXT)")
    conn.commit()
    if caller_owned:
        conn.execute("INSERT INTO markers VALUES ('caller')")

    with pytest.raises(sqlite3.ProgrammingError, match="deferred batch"):
        with _deferred_commits(conn, immediate=True):
            conn.execute("INSERT INTO markers VALUES ('batch')")
            assert beam.forget_working(target_id)
            assert list(conn._pending_fts_optimize) == ["fts_working"]
            conn.commit()  # Ordinary helper commits are still deferred.
            attempt_commit(conn)

    assert conn.in_transaction is caller_owned
    assert not conn._defer_commit
    assert not conn._pending_fts_optimize
    assert beam.get(target_id) is not None
    assert conn.execute(
        "SELECT COUNT(*) FROM fts_working WHERE fts_working MATCH 'greenhouse'"
    ).fetchone()[0] == 1
    if caller_owned:
        assert [row[0] for row in conn.execute("SELECT value FROM markers")] == ["caller"]
        conn.rollback()
    assert conn.execute("SELECT COUNT(*) FROM markers").fetchone()[0] == 0
    with _deferred_commits(conn):
        conn.execute("INSERT INTO markers VALUES ('later')")
    assert not conn.in_transaction
    assert conn.execute("SELECT value FROM markers").fetchone()[0] == "later"


@pytest.mark.parametrize(
    ("name", "inner_name", "release"),
    [
        ("caller", "inner", "RELEASE SAVEPOINT caller"),
        ("caller", "inner", "RELEASE caller/* end */"),
        ("caller", "inner", "RELEASE /* note */ SAVEPOINT caller"),
        ("caller", "inner", "RELEASE -- note\ncaller"),
        ('"straße"', "strasse", 'RELEASE "straße"'),
        ('"double""quote"', '"double"', 'RELEASE "double""quote"'),
    ],
)
def test_deferred_batch_cannot_release_an_outer_savepoint(
    tmp_path, name, inner_name, release
):
    conn = _beam(tmp_path).conn
    conn.execute("CREATE TABLE markers (value TEXT)")
    conn.execute(f"SAVEPOINT {name}")
    conn.execute("INSERT INTO markers VALUES ('caller')")

    with pytest.raises(sqlite3.ProgrammingError, match="deferred batch"):
        with _deferred_commits(conn):
            conn.execute("INSERT INTO markers VALUES ('batch')")
            conn.execute(f"SAVEPOINT {inner_name}")
            conn.cursor().execute(release)

    assert conn.in_transaction
    assert [row[0] for row in conn.execute("SELECT value FROM markers")] == ["caller"]
    conn.execute(f"RELEASE SAVEPOINT {name}")
    assert not conn.in_transaction


@pytest.mark.parametrize(
    "attempt_rollback",
    [
        pytest.param(lambda c: c.rollback(), id="connection-rollback"),
        pytest.param(lambda c: c.execute("ROLLBACK"), id="connection-sql"),
        pytest.param(lambda c: c.cursor().execute("ROLLBACK TRANSACTION"), id="cursor-sql"),
        pytest.param(
            lambda c: c.cursor().execute("ROLLBACK TO SAVEPOINT caller"),
            id="outer-savepoint",
        ),
    ],
)
def test_deferred_batch_cannot_rollback_caller_writes(tmp_path, attempt_rollback):
    conn = _beam(tmp_path).conn
    conn.execute("CREATE TABLE markers (value TEXT)")
    conn.execute("SAVEPOINT caller")
    conn.execute("INSERT INTO markers VALUES ('caller')")

    with pytest.raises(sqlite3.ProgrammingError, match="deferred batch"):
        with _deferred_commits(conn):
            conn.execute("INSERT INTO markers VALUES ('batch')")
            attempt_rollback(conn)

    assert conn.in_transaction
    assert not conn._defer_commit
    assert [row[0] for row in conn.execute("SELECT value FROM markers")] == ["caller"]
    conn.execute("RELEASE SAVEPOINT caller")
    assert not conn.in_transaction


def test_deferred_batch_can_roll_back_an_inner_savepoint(tmp_path):
    conn = _beam(tmp_path).conn
    conn.execute("CREATE TABLE markers (value TEXT)")
    conn.execute("SAVEPOINT caller")
    conn.execute("INSERT INTO markers VALUES ('caller')")

    with _deferred_commits(conn):
        conn.execute("INSERT INTO markers VALUES ('batch')")
        conn.execute('SAVEPOINT "inner"')
        conn.execute("INSERT INTO markers VALUES ('discard')")
        conn.cursor().execute('ROLLBACK /* nested */ TO SAVEPOINT "INNER"')
        conn.execute('RELEASE SAVEPOINT "inner"')

    assert conn.in_transaction
    assert [row[0] for row in conn.execute("SELECT value FROM markers")] == ["caller", "batch"]
    conn.rollback()
    assert conn.execute("SELECT COUNT(*) FROM markers").fetchone()[0] == 0


def test_deferred_batch_can_release_inner_savepoints_and_restore_nested_scope(tmp_path):
    conn = _beam(tmp_path).conn
    with _deferred_commits(conn):
        conn.execute('SAVEPOINT "inner""note"')
        with _deferred_commits(conn):
            conn.execute("SAVEPOINT [child]")
            conn.execute("rElEaSe /* note */ SaVePoInT [CHILD]")
        assert conn.in_transaction
        conn.cursor().execute('RELEASE SAVEPOINT "INNER""NOTE"')
    assert not conn.in_transaction


def test_caller_owned_batch_releases_savepoint_and_outer_rollback_removes_batch_writes(
    tmp_path,
):
    beam = _beam(tmp_path)
    existing_id = beam.remember("#726 before update")

    beam.conn.execute("CREATE TABLE caller_marker (value TEXT NOT NULL)")
    beam.conn.commit()
    beam.conn.execute("INSERT INTO caller_marker VALUES ('outer marker')")

    result = apply_beam_batch(
        beam,
        validate_batch_operations(
            [
                {"action": "remember", "content": "#726 remembered in batch"},
                {
                    "action": "update",
                    "memory_id": existing_id,
                    "content": "#726 updated in batch",
                },
            ]
        ),
    )

    assert result["status"] == "ok"
    assert beam.conn.in_transaction is True
    assert (
        beam.conn.execute("SELECT value FROM caller_marker").fetchone()[0]
        == "outer marker"
    )

    beam.conn.rollback()
    assert _count_content(beam.conn, "#726 remembered in batch") == 0
    assert beam.get(existing_id)["content"] == "#726 before update"
    assert beam.conn.execute("SELECT COUNT(*) FROM caller_marker").fetchone()[0] == 0


def test_failed_batch_rolls_back_its_savepoint_without_events_or_caller_data_loss(
    tmp_path,
):
    beam = _beam(tmp_path)
    events = []

    beam.conn.execute("CREATE TABLE caller_marker (value TEXT NOT NULL)")
    beam.conn.commit()
    beam.conn.execute("INSERT INTO caller_marker VALUES ('survives')")

    result = apply_beam_batch(
        beam,
        validate_batch_operations(
            [
                {"action": "remember", "content": "#726 must roll back"},
                {
                    "action": "update",
                    "memory_id": "missing",
                    "content": "never written",
                },
            ]
        ),
        audit_event=lambda name, **kwargs: events.append((name, kwargs)),
    )

    assert result["status"] == "error"
    assert result["failed_index"] == 1
    assert events == []
    assert beam.conn.in_transaction is True
    assert (
        beam.conn.execute("SELECT value FROM caller_marker").fetchone()[0] == "survives"
    )
    assert _count_content(beam.conn, "#726 must roll back") == 0

    beam.conn.rollback()
    assert beam.conn.execute("SELECT COUNT(*) FROM caller_marker").fetchone()[0] == 0


def test_forget_cascade_failure_after_guard_preserves_caller_transaction(
    tmp_path, monkeypatch
):
    beam = _beam(tmp_path)
    target_id = beam.remember("#726 cascade target")
    beam.annotations.add(target_id, "test", "annotation")
    annotation_count = beam.conn.execute(
        "SELECT COUNT(*) FROM annotations WHERE memory_id = ?", (target_id,)
    ).fetchone()[0]
    beam.conn.execute(
        f"""
        CREATE TRIGGER forced_annotation_failure
        BEFORE DELETE ON annotations
        WHEN OLD.memory_id = '{target_id}'
        BEGIN
            SELECT RAISE(ABORT, 'forced cascade failure');
        END
        """
    )
    beam.conn.execute("CREATE TABLE caller_marker (value TEXT NOT NULL)")
    beam.conn.commit()
    beam.conn.execute("INSERT INTO caller_marker VALUES ('survives guarded rollback')")

    entered_guard = []
    original_guard = beam_module._guarded_transaction

    @contextlib.contextmanager
    def observing_guard(conn):
        entered_guard.append(True)
        with original_guard(conn):
            yield

    monkeypatch.setattr(beam_module, "_guarded_transaction", observing_guard)
    events = []
    result = apply_beam_batch(
        beam,
        validate_batch_operations(
            [
                {"action": "remember", "content": "#726 must roll back after guard"},
                {"action": "forget", "memory_id": target_id},
            ]
        ),
        audit_event=lambda name, **kwargs: events.append((name, kwargs)),
    )

    assert entered_guard == [True]  # Failure is downstream of forget_working's guard.
    assert result == {
        "status": "error",
        "error": "batch_failed",
        "failed_index": 1,
        "action": "forget",
    }
    assert "forced cascade failure" not in str(result)
    assert events == []
    assert beam.conn.in_transaction is True
    assert beam.conn.execute("SELECT value FROM caller_marker").fetchone()[0] == (
        "survives guarded rollback"
    )
    assert _count_content(beam.conn, "#726 must roll back after guard") == 0
    assert beam.get(target_id)["content"] == "#726 cascade target"
    assert (
        beam.conn.execute(
            "SELECT COUNT(*) FROM annotations WHERE memory_id = ?", (target_id,)
        ).fetchone()[0]
        == annotation_count
    )


def test_nested_deferred_commits_use_distinct_savepoints_and_restore_deferral(tmp_path):
    beam = _beam(tmp_path)
    conn = beam.conn
    conn.execute("CREATE TABLE deferred_probe (value TEXT NOT NULL)")
    conn.commit()
    conn.execute("INSERT INTO deferred_probe VALUES ('caller')")
    statements = []
    conn.set_trace_callback(statements.append)
    try:
        with _deferred_commits(conn):
            assert conn._defer_commit is True
            conn.execute("INSERT INTO deferred_probe VALUES ('outer')")
            with _deferred_commits(conn):
                assert conn._defer_commit is True
                conn.execute("INSERT INTO deferred_probe VALUES ('inner')")
            assert conn._defer_commit is True
    finally:
        conn.set_trace_callback(None)

    savepoints = [
        statement
        for statement in statements
        if statement.startswith("SAVEPOINT mnemosyne_deferred_commits_")
    ]
    assert len(savepoints) == 2
    assert len(set(savepoints)) == 2
    assert conn._defer_commit is False
    assert [
        row[0]
        for row in conn.execute("SELECT value FROM deferred_probe ORDER BY rowid")
    ] == [
        "caller",
        "outer",
        "inner",
    ]
    conn.rollback()


def test_nested_deferred_failure_restores_outer_deferral_and_rolls_back_only_inner(
    tmp_path,
):
    beam = _beam(tmp_path)
    conn = beam.conn
    conn.execute("CREATE TABLE deferred_probe (value TEXT NOT NULL)")
    conn.commit()
    conn.execute("INSERT INTO deferred_probe VALUES ('caller')")

    with _deferred_commits(conn):
        conn.execute("INSERT INTO deferred_probe VALUES ('outer')")
        try:
            with _deferred_commits(conn):
                conn.execute("INSERT INTO deferred_probe VALUES ('inner')")
                raise RuntimeError("nested failure")
        except RuntimeError:
            pass
        assert conn._defer_commit is True
        assert [
            row[0]
            for row in conn.execute("SELECT value FROM deferred_probe ORDER BY rowid")
        ] == [
            "caller",
            "outer",
        ]

    assert conn._defer_commit is False
    assert [
        row[0]
        for row in conn.execute("SELECT value FROM deferred_probe ORDER BY rowid")
    ] == [
        "caller",
        "outer",
    ]
    conn.rollback()


def test_guarded_transaction_success_preserves_non_deferred_caller_transaction(
    tmp_path,
):
    beam = _beam(tmp_path)
    conn = beam.conn
    conn.execute("CREATE TABLE caller_marker (value TEXT NOT NULL)")
    conn.execute("CREATE TABLE guarded_probe (value TEXT NOT NULL)")
    conn.commit()
    conn.execute("INSERT INTO caller_marker VALUES ('caller')")

    with _guarded_transaction(conn):
        conn.execute("INSERT INTO guarded_probe VALUES ('guarded')")

    assert conn.in_transaction is True
    assert conn.execute("SELECT value FROM caller_marker").fetchone()[0] == "caller"
    with sqlite3.connect(beam.db_path) as outside:
        assert outside.execute("SELECT COUNT(*) FROM guarded_probe").fetchone()[0] == 0

    conn.rollback()
    assert conn.execute("SELECT COUNT(*) FROM caller_marker").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM guarded_probe").fetchone()[0] == 0


def test_guarded_transaction_failure_preserves_non_deferred_caller_transaction(
    tmp_path,
):
    beam = _beam(tmp_path)
    conn = beam.conn
    conn.execute("CREATE TABLE caller_marker (value TEXT NOT NULL)")
    conn.execute("CREATE TABLE guarded_probe (value TEXT NOT NULL)")
    conn.commit()
    conn.execute("INSERT INTO caller_marker VALUES ('caller')")

    try:
        with _guarded_transaction(conn):
            conn.execute("INSERT INTO guarded_probe VALUES ('discarded')")
            raise RuntimeError("forced guarded failure")
    except RuntimeError as exc:
        assert str(exc) == "forced guarded failure"

    assert conn.in_transaction is True
    assert conn.execute("SELECT value FROM caller_marker").fetchone()[0] == "caller"
    assert conn.execute("SELECT COUNT(*) FROM guarded_probe").fetchone()[0] == 0

    conn.rollback()
    assert conn.execute("SELECT COUNT(*) FROM caller_marker").fetchone()[0] == 0


def test_get_context_preserves_caller_owned_transaction_without_nested_begin(tmp_path):
    beam = _beam(tmp_path)
    beam.remember("#726 context item")
    conn = beam.conn
    conn.execute("CREATE TABLE caller_marker (value TEXT NOT NULL)")
    conn.commit()
    conn.execute("INSERT INTO caller_marker VALUES ('before context')")
    statements = []
    conn.set_trace_callback(statements.append)
    try:
        rows = beam.get_context()
    finally:
        conn.set_trace_callback(None)

    assert [row["content"] for row in rows] == ["#726 context item"]
    assert "BEGIN TRANSACTION" not in statements
    assert conn.in_transaction is True
    assert (
        conn.execute("SELECT value FROM caller_marker").fetchone()[0]
        == "before context"
    )
    conn.execute("INSERT INTO caller_marker VALUES ('after context')")

    conn.rollback()
    assert conn.execute("SELECT COUNT(*) FROM caller_marker").fetchone()[0] == 0


def test_active_sqlite_vec_path_defers_commit_inside_caller_owned_batch(
    tmp_path, monkeypatch
):
    np = pytest.importorskip("numpy")
    pytest.importorskip("sqlite_vec")
    beam = _beam(tmp_path)
    if not beam_module._wm_vec_available(beam.conn):
        pytest.skip("sqlite-vec vec_working table unavailable")

    beam.conn.execute("CREATE TABLE caller_marker (value TEXT NOT NULL)")
    beam.conn.commit()

    real_commits = []
    original_real_commit = beam_module._BeamConnection._real_commit

    def observing_real_commit(self):
        real_commits.append(True)
        return original_real_commit(self)

    # Keep the embedding backend deterministic while exercising production's
    # real float conversion, sqlite-vec SQL, and vec_working virtual table.
    embedding = np.array(
        [1.0] + [0.0] * (beam_module.EMBEDDING_DIM - 1), dtype=np.float32
    )

    monkeypatch.setattr(beam_module._embeddings, "available", lambda: True)
    monkeypatch.setattr(
        beam_module._embeddings,
        "embed",
        lambda contents: [embedding.copy() for _ in contents],
    )
    monkeypatch.setattr(
        beam_module._BeamConnection, "_real_commit", observing_real_commit
    )

    beam.conn.execute("INSERT INTO caller_marker VALUES ('outer vector marker')")
    result = apply_beam_batch(
        beam,
        validate_batch_operations(
            [{"action": "remember", "content": "#726 forced active vec batch"}]
        ),
    )

    assert result["status"] == "ok"
    assert real_commits == []
    assert beam.conn.in_transaction is True
    memory_id = result["results"][0]["memory_id"]
    rowid = beam.conn.execute(
        "SELECT rowid FROM working_memory WHERE id = ?", (memory_id,)
    ).fetchone()[0]
    assert (
        beam.conn.execute(
            "SELECT COUNT(*) FROM memory_embeddings WHERE memory_id = ?", (memory_id,)
        ).fetchone()[0]
        == 1
    )
    assert (
        beam.conn.execute(
            "SELECT COUNT(*) FROM vec_working WHERE rowid = ?", (rowid,)
        ).fetchone()[0]
        == 1
    )

    with sqlite3.connect(beam.db_path) as outside:
        assert outside.execute("SELECT COUNT(*) FROM caller_marker").fetchone()[0] == 0
        assert (
            outside.execute(
                "SELECT COUNT(*) FROM working_memory WHERE id = ?", (memory_id,)
            ).fetchone()[0]
            == 0
        )
        assert (
            outside.execute(
                "SELECT COUNT(*) FROM memory_embeddings WHERE memory_id = ?",
                (memory_id,),
            ).fetchone()[0]
            == 0
        )

    beam.conn.rollback()
    assert (
        beam.conn.execute(
            "SELECT COUNT(*) FROM working_memory WHERE id = ?", (memory_id,)
        ).fetchone()[0]
        == 0
    )
    assert (
        beam.conn.execute(
            "SELECT COUNT(*) FROM memory_embeddings WHERE memory_id = ?", (memory_id,)
        ).fetchone()[0]
        == 0
    )
    assert (
        beam.conn.execute(
            "SELECT COUNT(*) FROM vec_working WHERE rowid = ?", (rowid,)
        ).fetchone()[0]
        == 0
    )


# --- SQLite-level boundary: plain cursors and committing setters -------------


def _held_shortcut_cursor(conn):
    # Taken before the batch: CPython's execute() shortcut builds a plain
    # sqlite3.Cursor in C, so it never passes through _BeamCursor.
    return conn.execute("SELECT 1")


def _plain_factory_cursor(conn):
    return conn.cursor(factory=sqlite3.Cursor)


def _plain_executescript(cursor):
    # Python 3.11+ commits in C before the script (the authorizer refuses it).
    # Python 3.10 dispatches to the Python-level commit(), which the batch
    # defers, so the batch is still open; fail it to exercise the rollback.
    cursor.executescript("SELECT 1;")
    assert cursor.connection.in_transaction
    raise sqlite3.DatabaseError("batch still open after executescript")


_PLAIN_CURSOR_ATTEMPTS = [
    pytest.param(_held_shortcut_cursor, lambda cur: cur.execute("COMMIT"), id="held-commit"),
    pytest.param(_held_shortcut_cursor, lambda cur: cur.execute("END"), id="held-end"),
    pytest.param(_held_shortcut_cursor, lambda cur: cur.execute("ROLLBACK"), id="held-rollback"),
    pytest.param(
        _held_shortcut_cursor,
        lambda cur: cur.executemany("COMMIT", [()]),
        id="held-executemany",
    ),
    pytest.param(
        _held_shortcut_cursor,
        _plain_executescript,
        id="held-executescript",
    ),
    pytest.param(_plain_factory_cursor, lambda cur: cur.execute("COMMIT"), id="factory-commit"),
    pytest.param(
        _plain_factory_cursor,
        lambda cur: cur.execute("/* x */ COMMIT TRANSACTION"),
        id="factory-commit-comment",
    ),
    pytest.param(
        _plain_factory_cursor, lambda cur: cur.execute("ROLLBACK"), id="factory-rollback"
    ),
    pytest.param(
        _plain_factory_cursor,
        _plain_executescript,
        id="factory-executescript",
    ),
    pytest.param(
        lambda conn: conn,
        lambda conn: sqlite3.Connection.commit(conn),
        id="c-level-commit",
    ),
]


@pytest.mark.parametrize(("make_cursor", "attempt"), _PLAIN_CURSOR_ATTEMPTS)
@pytest.mark.parametrize("caller_owned", [False, True])
def test_plain_cursor_cannot_commit_or_roll_back_a_deferred_batch(
    tmp_path, make_cursor, attempt, caller_owned
):
    beam = _beam(tmp_path)
    target_id = beam.remember("greenhouse thermostat")
    conn = beam.conn
    conn.execute("CREATE TABLE markers (value TEXT)")
    conn.commit()
    if caller_owned:
        conn.execute("INSERT INTO markers VALUES ('caller')")
    cursor = make_cursor(conn)

    with pytest.raises(sqlite3.DatabaseError):
        with _deferred_commits(conn, immediate=True):
            conn.execute("INSERT INTO markers VALUES ('batch')")
            assert beam.forget_working(target_id)
            attempt(cursor)

    assert conn.in_transaction is caller_owned
    assert conn._deferred_savepoint_depth is None
    assert not conn._pending_fts_optimize
    assert beam.get(target_id) is not None
    assert conn.execute(
        "SELECT COUNT(*) FROM fts_working WHERE fts_working MATCH 'greenhouse'"
    ).fetchone()[0] == 1
    expected = ["caller"] if caller_owned else []
    assert [row[0] for row in conn.execute("SELECT value FROM markers")] == expected
    if caller_owned:
        conn.rollback()
    # The authorizer is gone once the batch ends: the same plain cursor
    # commits normally again.
    conn.execute("INSERT INTO markers VALUES ('after')")
    (cursor if make_cursor is _held_shortcut_cursor else make_cursor(conn)).execute("COMMIT")
    assert not conn.in_transaction
    assert [row[0] for row in conn.execute("SELECT value FROM markers")] == ["after"]


@pytest.mark.parametrize(
    "release",
    [
        "RELEASE SAVEPOINT caller",
        "RELEASE caller/* end */",
        "RELEASE /* note */ SAVEPOINT caller",
        "RELEASE -- note\ncaller",
        'RELEASE "CALLER"',
        "ROLLBACK TO SAVEPOINT caller",
    ],
)
@pytest.mark.parametrize("make_cursor", [_held_shortcut_cursor, _plain_factory_cursor])
def test_plain_cursor_cannot_end_the_caller_savepoint(tmp_path, release, make_cursor):
    conn = _beam(tmp_path).conn
    conn.execute("CREATE TABLE markers (value TEXT)")
    conn.execute("SAVEPOINT caller")
    conn.execute("INSERT INTO markers VALUES ('caller')")
    cursor = make_cursor(conn)

    with pytest.raises(sqlite3.DatabaseError):
        with _deferred_commits(conn):
            conn.execute("INSERT INTO markers VALUES ('batch')")
            cursor.execute(release)

    assert conn.in_transaction
    assert [row[0] for row in conn.execute("SELECT value FROM markers")] == ["caller"]
    conn.execute("RELEASE SAVEPOINT caller")
    assert not conn.in_transaction


@pytest.mark.parametrize(
    "statement",
    ["SAVEPOINT child", "RELEASE inner", "ROLLBACK TO inner", 'RELEASE "INNER"'],
)
def test_plain_cursor_cannot_control_savepoints_inside_a_batch(tmp_path, statement):
    # Savepoints made by a plain cursor are invisible to the tracked marks,
    # so a batch refuses savepoint control from plain cursors altogether
    # instead of letting an untracked name pass for a batch-owned one.
    conn = _beam(tmp_path).conn
    conn.execute("CREATE TABLE markers (value TEXT)")
    conn.commit()
    plain = conn.cursor(factory=sqlite3.Cursor)

    with _deferred_commits(conn):
        conn.execute("INSERT INTO markers VALUES ('batch')")
        conn.execute("SAVEPOINT inner")
        conn.execute("INSERT INTO markers VALUES ('inner')")
        with pytest.raises(sqlite3.DatabaseError):
            plain.execute(statement)
        # The tracked path still controls batch-owned savepoints.
        conn.execute("ROLLBACK TO inner")
        conn.execute("RELEASE inner")
        conn.cursor().execute("SAVEPOINT kept")
        conn.cursor().execute("INSERT INTO markers VALUES ('kept')")
        conn.cursor().execute('RELEASE "KEPT"')

    assert not conn.in_transaction
    assert [row[0] for row in conn.execute("SELECT value FROM markers ORDER BY rowid")] == [
        "batch",
        "kept",
    ]
    # Outside a batch plain cursors control savepoints as usual.
    plain.execute("SAVEPOINT after")
    plain.execute("INSERT INTO markers VALUES ('after')")
    plain.execute("RELEASE after")
    assert not conn.in_transaction


_CONFIG_CHANGES = [
    pytest.param(lambda c: setattr(c, "isolation_level", None), id="isolation-none"),
    pytest.param(lambda c: setattr(c, "isolation_level", "IMMEDIATE"), id="isolation-immediate"),
    pytest.param(
        lambda c: sqlite3.Connection.isolation_level.__set__(c, None),
        id="isolation-c-setter",
    ),
]
if hasattr(sqlite3.Connection, "autocommit"):
    _CONFIG_CHANGES += [
        pytest.param(lambda c: setattr(c, "autocommit", True), id="autocommit-true"),
        pytest.param(
            lambda c: sqlite3.Connection.autocommit.__set__(c, True),
            id="autocommit-c-setter",
        ),
    ]


@pytest.mark.parametrize("change", _CONFIG_CHANGES)
@pytest.mark.parametrize("caller_owned", [False, True])
def test_committing_config_change_cannot_escape_a_deferred_batch(
    tmp_path, change, caller_owned
):
    beam = _beam(tmp_path)
    target_id = beam.remember("greenhouse thermostat")
    conn = beam.conn
    isolation_before = conn.isolation_level
    autocommit_before = getattr(conn, "autocommit", None)
    conn.execute("CREATE TABLE markers (value TEXT)")
    conn.commit()
    if caller_owned:
        conn.execute("INSERT INTO markers VALUES ('caller')")

    # Python 3.10's raw C setter reports the refused COMMIT as SystemError
    # (chained from "not authorized"); newer versions raise it directly.
    with pytest.raises((sqlite3.DatabaseError, SystemError)):
        with _deferred_commits(conn, immediate=True):
            assert beam.forget_working(target_id)
            change(conn)

    # The Python setter refuses up front. CPython's raw C setter switches the
    # mode before its COMMIT is refused, and the batch restores it on exit.
    assert conn.isolation_level == isolation_before
    if hasattr(sqlite3.Connection, "autocommit"):
        assert conn.autocommit == autocommit_before
    assert conn.in_transaction is caller_owned
    assert beam.get(target_id) is not None
    assert conn.execute(
        "SELECT COUNT(*) FROM fts_working WHERE fts_working MATCH 'greenhouse'"
    ).fetchone()[0] == 1
    expected = ["caller"] if caller_owned else []
    assert [row[0] for row in conn.execute("SELECT value FROM markers")] == expected
    if caller_owned:
        conn.rollback()


def test_config_changes_still_work_outside_a_deferred_batch(tmp_path):
    conn = _beam(tmp_path).conn
    before = conn.isolation_level
    conn.execute("CREATE TABLE markers (value TEXT)")
    conn.execute("INSERT INTO markers VALUES ('committed by setter')")
    assert conn.in_transaction

    conn.isolation_level = None  # Commits the open transaction, as in sqlite3.
    assert not conn.in_transaction
    assert conn.isolation_level is None
    conn.isolation_level = before
    assert conn.isolation_level == before

    with _deferred_commits(conn):
        conn.execute("INSERT INTO markers VALUES ('batch')")
    conn.isolation_level = "IMMEDIATE"
    assert conn.isolation_level == "IMMEDIATE"
    conn.isolation_level = before
    assert [row[0] for row in conn.execute("SELECT value FROM markers ORDER BY rowid")] == [
        "committed by setter",
        "batch",
    ]


# --- Regular batch commits and rollbacks with the authorizer active ----------


@pytest.mark.parametrize("caller_owned", [False, True])
def test_regular_batch_commit_flushes_fts_and_removes_the_authorizer(
    tmp_path, caller_owned
):
    beam = _beam(tmp_path)
    keep_id = beam.remember("orchard irrigation")
    drop_ids = [beam.remember(f"greenhouse sensor {i}") for i in range(3)]
    conn = beam.conn
    conn.execute("CREATE TABLE markers (value TEXT)")
    conn.commit()
    if caller_owned:
        conn.execute("SAVEPOINT caller")
        conn.execute("INSERT INTO markers VALUES ('caller')")
    optimized = []
    original = BeamMemory._run_fts_optimize
    try:
        BeamMemory._run_fts_optimize = staticmethod(
            lambda c, table: (optimized.append(table), original(c, table))[1]
        )
        with _deferred_commits(conn, immediate=not caller_owned):
            for memory_id in drop_ids:
                assert beam.forget_working(memory_id)
            conn.commit()  # Deferred helper commit: still a no-op.
            assert optimized == []
    finally:
        BeamMemory._run_fts_optimize = original

    assert optimized == ["fts_working"]
    assert conn._deferred_savepoint_depth is None
    assert not conn._defer_commit
    assert all(beam.get(memory_id) is None for memory_id in drop_ids)
    assert beam.get(keep_id) is not None
    assert conn.execute(
        "SELECT COUNT(*) FROM fts_working WHERE fts_working MATCH 'greenhouse'"
    ).fetchone()[0] == 0
    if caller_owned:
        assert conn.in_transaction
        conn.execute("RELEASE SAVEPOINT caller")
    assert not conn.in_transaction
    with sqlite3.connect(beam.db_path) as outside:
        assert outside.execute(
            "SELECT COUNT(*) FROM working_memory WHERE id IN (?, ?, ?)", drop_ids
        ).fetchone()[0] == 0
    # No authorizer survives the batch: plain cursors control transactions again.
    plain = conn.cursor(factory=sqlite3.Cursor)
    plain.execute("BEGIN")
    plain.execute("INSERT INTO markers VALUES ('plain')")
    plain.execute("COMMIT")
    assert not conn.in_transaction


@pytest.mark.parametrize("caller_owned", [False, True])
def test_regular_batch_rollback_restores_rows_and_removes_the_authorizer(
    tmp_path, caller_owned
):
    beam = _beam(tmp_path)
    target_id = beam.remember("greenhouse thermostat")
    conn = beam.conn
    conn.execute("CREATE TABLE markers (value TEXT)")
    conn.commit()
    if caller_owned:
        conn.execute("INSERT INTO markers VALUES ('caller')")

    statements = []
    conn.set_trace_callback(statements.append)
    try:
        with pytest.raises(RuntimeError, match="forced"):
            with _deferred_commits(conn):
                conn.execute("INSERT INTO markers VALUES ('batch')")
                assert beam.forget_working(target_id)
                with _deferred_commits(conn):
                    conn.execute("INSERT INTO markers VALUES ('nested')")
                raise RuntimeError("forced")
    finally:
        conn.set_trace_callback(None)
    batch_savepoints = [
        statement.split()[-1]
        for statement in statements
        if statement.startswith("SAVEPOINT mnemosyne_deferred_commits_")
    ]

    assert conn._deferred_savepoint_depth is None
    assert not conn._defer_commit
    assert not conn._pending_fts_optimize
    assert conn.in_transaction is caller_owned
    assert beam.get(target_id) is not None
    assert conn.execute(
        "SELECT COUNT(*) FROM fts_working WHERE fts_working MATCH 'greenhouse'"
    ).fetchone()[0] == 1
    expected = ["caller"] if caller_owned else []
    assert [row[0] for row in conn.execute("SELECT value FROM markers")] == expected
    # Every savepoint this batch opened is gone, so cleanup did not fail
    # silently after a successful ROLLBACK TO.
    assert len(batch_savepoints) == (2 if caller_owned else 1)
    if caller_owned:
        for savepoint in batch_savepoints:
            with pytest.raises(sqlite3.OperationalError, match="no such savepoint"):
                conn.execute(f"RELEASE SAVEPOINT {savepoint}")
        conn.rollback()
    plain = conn.cursor(factory=sqlite3.Cursor)
    plain.execute("BEGIN")
    plain.execute("ROLLBACK")
    assert not conn.in_transaction


def test_batch_guard_chains_to_and_restores_the_caller_authorizer(tmp_path):
    conn = _beam(tmp_path).conn
    conn.execute("CREATE TABLE markers (value TEXT)")
    conn.execute("CREATE TABLE secrets (value TEXT)")
    conn.commit()
    seen = []

    def deny_secrets(action, arg1, *_):
        seen.append(action)
        if action == sqlite3.SQLITE_READ and arg1 == "secrets":
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    conn.set_authorizer(deny_secrets)
    try:
        with _deferred_commits(conn):
            conn.execute("INSERT INTO markers VALUES ('batch')")
            with pytest.raises(sqlite3.DatabaseError):
                conn.execute("SELECT value FROM secrets /* in batch */").fetchall()
            with pytest.raises(sqlite3.DatabaseError):
                conn.cursor(factory=sqlite3.Cursor).execute("COMMIT")
        assert not conn.in_transaction
        assert seen
        # The caller's authorizer is back in place once the batch ends.
        with pytest.raises(sqlite3.DatabaseError):
            conn.execute("SELECT value FROM secrets /* after batch */").fetchall()
    finally:
        conn.set_authorizer(None)
    assert conn.execute("SELECT COUNT(*) FROM secrets").fetchone()[0] == 0
    assert conn.execute("SELECT value FROM markers").fetchone()[0] == "batch"


# --- Authorizer decisions and CPython's prepared-statement cache -------------


def test_plain_cursor_cannot_reuse_a_statement_the_tracked_path_prepared(tmp_path):
    conn = _beam(tmp_path).conn
    conn.execute("CREATE TABLE markers (value TEXT)")
    conn.commit()
    plain = conn.cursor(factory=sqlite3.Cursor)

    with _deferred_commits(conn):
        conn.execute("INSERT INTO markers VALUES ('outer')")
        conn.execute("SAVEPOINT sp")
        conn.execute("RELEASE sp")  # Tracked and allowed; SQLite caches it.
        conn.execute("SAVEPOINT sp")
        with pytest.raises(RuntimeError, match="nested"):
            with _deferred_commits(conn):
                conn.execute("INSERT INTO markers VALUES ('nested')")
                # `sp` is below the nested batch. Neither the cached tracked
                # decision nor the plain cursor may release it.
                with pytest.raises(sqlite3.DatabaseError):
                    plain.execute("RELEASE sp")
                with pytest.raises(sqlite3.ProgrammingError, match="deferred batch"):
                    conn.execute("RELEASE sp")
                raise RuntimeError("nested failure")
        # The nested rollback found its savepoint, so `sp` survived it.
        conn.execute("RELEASE sp")

    assert not conn.in_transaction
    assert [row[0] for row in conn.execute("SELECT value FROM markers")] == ["outer"]


@pytest.mark.parametrize("caller_cursor", ["tracked", "plain"])
def test_released_inner_name_cannot_fall_through_to_the_caller_savepoint(
    tmp_path, caller_cursor
):
    conn = _beam(tmp_path).conn
    conn.execute("CREATE TABLE markers (value TEXT)")
    conn.commit()
    plain = conn.cursor(factory=sqlite3.Cursor)
    # A caller savepoint made through a plain cursor is not tracked at all.
    (plain if caller_cursor == "plain" else conn).execute("SAVEPOINT x")
    conn.execute("INSERT INTO markers VALUES ('caller')")

    with pytest.raises(sqlite3.DatabaseError):
        with _deferred_commits(conn):
            conn.execute("INSERT INTO markers VALUES ('batch')")
            conn.execute("SAVEPOINT x")
            conn.execute("RELEASE x")  # Releases the batch's own `x`.
            # Run again, through either path, the same text would now
            # release the caller's `x` and commit the transaction.
            with pytest.raises(sqlite3.DatabaseError):
                plain.execute("RELEASE x")
            conn.execute("RELEASE x")

    assert conn.in_transaction
    assert [row[0] for row in conn.execute("SELECT value FROM markers")] == ["caller"]
    conn.execute("RELEASE x")
    assert not conn.in_transaction


def test_authorizer_swapped_inside_a_batch_rechecks_cached_statements(tmp_path):
    conn = _beam(tmp_path).conn
    conn.execute("CREATE TABLE secrets (value TEXT)")
    conn.commit()
    query = "SELECT COUNT(*) FROM secrets"

    def deny_secrets(action, arg1, *_):
        if action == sqlite3.SQLITE_READ and arg1 == "secrets":
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    try:
        with _deferred_commits(conn):
            assert conn.execute(query).fetchone()[0] == 0  # Cached, allowed.
            conn.set_authorizer(deny_secrets)
            with pytest.raises(sqlite3.DatabaseError):
                conn.execute(query)
            conn.set_authorizer(None)
            assert conn.execute(query).fetchone()[0] == 0
        assert not conn.in_transaction
    finally:
        conn.set_authorizer(None)


@pytest.mark.parametrize("caller_owned", [False, True])
def test_raw_non_committing_setter_is_restored_after_a_successful_batch(
    tmp_path, caller_owned
):
    conn = _beam(tmp_path).conn
    before = conn.isolation_level
    conn.execute("CREATE TABLE markers (value TEXT)")
    conn.commit()
    if caller_owned:
        conn.execute("INSERT INTO markers VALUES ('caller')")

    with _deferred_commits(conn):
        conn.execute("INSERT INTO markers VALUES ('batch')")
        sqlite3.Connection.isolation_level.__set__(conn, "EXCLUSIVE")

    assert conn.isolation_level == before
    assert conn.in_transaction is caller_owned
    expected = ["caller", "batch"] if caller_owned else ["batch"]
    assert [row[0] for row in conn.execute("SELECT value FROM markers ORDER BY rowid")] == expected
    if caller_owned:
        conn.commit()


@pytest.mark.parametrize("finish", ["commit", "rollback", "sql-commit", "sql-rollback"])
def test_skipped_mode_restore_applies_once_the_caller_transaction_ends(tmp_path, finish):
    conn = _beam(tmp_path).conn
    conn.execute("CREATE TABLE markers (value TEXT)")
    conn.commit()
    sqlite3.Connection.isolation_level.__set__(conn, None)
    conn.execute("BEGIN")
    conn.execute("INSERT INTO markers VALUES ('caller')")

    with _deferred_commits(conn):
        conn.execute("INSERT INTO markers VALUES ('batch')")
        sqlite3.Connection.isolation_level.__set__(conn, "EXCLUSIVE")

    # Restoring None now would commit the caller's work, so it waits.
    assert conn.in_transaction
    assert conn.isolation_level == "EXCLUSIVE"
    # A later batch inside the same caller transaction keeps the real baseline.
    with _deferred_commits(conn):
        conn.execute("INSERT INTO markers VALUES ('second batch')")
    assert conn.in_transaction

    if finish == "commit":
        conn.commit()
    elif finish == "rollback":
        conn.rollback()
    elif finish == "sql-commit":
        conn.execute("COMMIT")
    else:
        conn.execute("ROLLBACK")

    assert not conn.in_transaction
    assert conn.isolation_level is None
    assert not conn._pending_transaction_control
    conn.execute("INSERT INTO markers VALUES ('autocommitted')")
    assert not conn.in_transaction
    expected = ["autocommitted"]
    if finish.endswith("commit") and not finish.endswith("rollback"):
        expected = ["caller", "batch", "second batch", "autocommitted"]
    with sqlite3.connect(_db_path(conn)) as outside:
        assert [
            row[0] for row in outside.execute("SELECT value FROM markers ORDER BY rowid")
        ] == expected
    sqlite3.Connection.isolation_level.__set__(conn, "")


def _db_path(conn):
    return conn.execute("PRAGMA database_list").fetchone()[2]


@pytest.mark.parametrize("caller_cursor", ["tracked", "plain"])
def test_trace_callback_cannot_use_a_tracked_savepoint_grant(tmp_path, caller_cursor):
    conn = _beam(tmp_path).conn
    conn.execute("CREATE TABLE markers (value TEXT)")
    conn.commit()
    plain = conn.cursor(factory=sqlite3.Cursor)
    (plain if caller_cursor == "plain" else conn).execute("SAVEPOINT caller")
    conn.execute("INSERT INTO markers VALUES ('caller')")
    attempts = []

    def release_caller(statement):
        if statement == "SAVEPOINT child":
            try:
                plain.execute("RELEASE caller")
            except sqlite3.DatabaseError as exc:
                attempts.append(type(exc))
            else:
                attempts.append(None)

    with pytest.raises(RuntimeError, match="forced"):
        with _deferred_commits(conn):
            conn.execute("INSERT INTO markers VALUES ('batch')")
            conn.set_trace_callback(release_caller)
            try:
                conn.execute("SAVEPOINT child")  # Validated and granted.
            finally:
                conn.set_trace_callback(None)
            conn.execute("RELEASE child")
            raise RuntimeError("forced")

    assert attempts and None not in attempts
    assert conn.in_transaction
    assert [row[0] for row in conn.execute("SELECT value FROM markers")] == ["caller"]
    conn.execute("RELEASE caller")
    assert not conn.in_transaction


def test_explicit_setting_after_a_batch_replaces_its_pending_restore(tmp_path):
    conn = _beam(tmp_path).conn
    conn.execute("CREATE TABLE markers (value TEXT)")
    conn.commit()
    sqlite3.Connection.isolation_level.__set__(conn, None)
    conn.execute("BEGIN")
    conn.execute("INSERT INTO markers VALUES ('caller')")

    with _deferred_commits(conn):
        sqlite3.Connection.isolation_level.__set__(conn, "EXCLUSIVE")
    assert conn._pending_transaction_control == {"isolation_level": None}

    conn.isolation_level = "IMMEDIATE"  # The caller's newer, explicit choice.
    assert not conn._pending_transaction_control
    conn.commit()

    assert conn.isolation_level == "IMMEDIATE"
    conn.execute("INSERT INTO markers VALUES ('implicit transaction')")
    assert conn.in_transaction
    conn.commit()
    conn.isolation_level = ""


def test_trace_callback_cannot_run_reentrant_tracked_transaction_control(tmp_path):
    beam = _beam(tmp_path)
    target_id = beam.remember("greenhouse thermostat")
    conn = beam.conn
    conn.execute("CREATE TABLE markers (value TEXT)")
    conn.commit()
    conn.execute("SAVEPOINT x")  # Caller savepoint sharing the batch's name.
    conn.execute("INSERT INTO markers VALUES ('caller')")
    attempts = []

    def reenter(statement):
        if statement == "RELEASE x":
            try:
                conn.execute("RELEASE x")
            except sqlite3.ProgrammingError as exc:
                attempts.append(str(exc))
            else:
                attempts.append(None)

    with pytest.raises(RuntimeError, match="forced"):
        with _deferred_commits(conn):
            assert beam.forget_working(target_id)
            conn.execute("SAVEPOINT x")
            conn.set_trace_callback(reenter)
            try:
                conn.execute("RELEASE x")  # Releases only the batch's `x`.
            finally:
                conn.set_trace_callback(None)
            # Sequential savepoint control is still allowed afterwards.
            conn.execute("SAVEPOINT child")
            conn.execute("RELEASE child")
            raise RuntimeError("forced")

    assert attempts and all("reentrant" in (a or "") for a in attempts)
    assert conn.in_transaction
    assert beam.get(target_id) is not None
    assert conn.execute(
        "SELECT COUNT(*) FROM fts_working WHERE fts_working MATCH 'greenhouse'"
    ).fetchone()[0] == 1
    assert [row[0] for row in conn.execute("SELECT value FROM markers")] == ["caller"]
    conn.execute("RELEASE x")
    assert not conn.in_transaction
    assert beam.get(target_id) is not None

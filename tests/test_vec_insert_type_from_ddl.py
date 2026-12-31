"""The vec insert reads its quantization type from the table DDL.

2026-12-30 production case: during startup consolidation the vec_episodes
availability probe failed transiently; `_effective_vec_type` degraded to
"float32" and the raw JSON insert hit the int8 `vec_working` table with
OperationalError: Inserted vector for the "embedding" column is expected to be
of type int8, but a float32 vector was provided.

`_vec_table_insert` must read the type from the table DDL (the same contract
the episodic KNN path already uses via `_vec_table_type_strict`) so a transient
probe failure can never select the wrong storage type.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pytest

import mnemosyne.core.beam as beam


def test_insert_still_quantizes_when_availability_probe_fails(tmp_path, monkeypatch):
    """A forced `_vec_available` failure must not degrade the insert to float32.

    `_vec_available` probing `vec_episodes` is exactly the transient failure
    that shipped a raw float32 row into the int8 `vec_working` table.
    """
    if not beam._SQLITE_VEC_AVAILABLE:
        pytest.skip("sqlite-vec unavailable")

    conn = beam._get_connection(Path(tmp_path) / "store.db")
    conn.execute("CREATE VIRTUAL TABLE vec_working USING vec0(embedding int8[8])")
    conn.commit()

    emb = [0.5, -0.5, 0.25, 0.25, 0.125, -0.125, 0.0625, -0.0625]
    monkeypatch.setattr(beam, "_vec_available", lambda conn: False)

    beam._vec_table_insert(conn, "vec_working", 1, emb, commit=True)

    row = conn.execute("SELECT embedding FROM vec_working WHERE rowid = 1").fetchone()
    blob = bytes(row[0])
    assert len(blob) == 8, "expected an int8 blob, got a float32 JSON insert"
    arr = np.frombuffer(blob, dtype=np.int8)
    assert -127 <= arr.min() <= arr.max() <= 127


@pytest.mark.parametrize("table", ["vec_episodes", "vec_working", "vec_facts"])
@pytest.mark.parametrize(
    "declared, blob_len",
    [("int8", 8), ("bit", 1), ("float", 32)],
)
def test_insert_follows_declared_type(tmp_path, monkeypatch, table, declared, blob_len):
    """Every supported table stores the type its own DDL declares."""
    if not beam._SQLITE_VEC_AVAILABLE:
        pytest.skip("sqlite-vec unavailable")

    conn = beam._get_connection(Path(tmp_path) / "store.db")
    # beam's connection may already carry these tables from earlier setup.
    conn.execute(f"DROP TABLE IF EXISTS {table}")
    conn.execute(f"CREATE VIRTUAL TABLE {table} USING vec0(embedding {declared}[8])")
    conn.commit()
    monkeypatch.setattr(beam, "_vec_available", lambda conn: False)

    emb = [0.5, -0.5, 0.25, 0.25, 0.125, -0.125, 0.0625, -0.0625]
    beam._vec_table_insert(conn, table, 1, emb, commit=True)

    row = conn.execute(f"SELECT embedding FROM {table} WHERE rowid = 1").fetchone()
    assert len(bytes(row[0])) == blob_len


class _SchemaReadFails:
    """Connection stand-in whose schema read raises; records every call."""

    def __init__(self, error):
        self.error = error
        self.statements = []
        self.commits = 0

    def execute(self, sql, params=()):
        self.statements.append(sql)
        if "sqlite_master" in sql:
            raise self.error

    def commit(self):
        self.commits += 1


@pytest.mark.parametrize(
    "error",
    [
        sqlite3.OperationalError("database schema is locked: main"),
        sqlite3.OperationalError("disk I/O error"),
        sqlite3.DatabaseError("database disk image is malformed"),
    ],
    ids=["lock", "io", "corruption"],
)
def test_schema_read_error_propagates_before_any_write(error):
    """A failed DDL read surfaces unchanged: no DELETE, INSERT or commit."""
    conn = _SchemaReadFails(error)

    with pytest.raises(type(error)) as excinfo:
        beam._vec_table_insert(conn, "vec_working", 1, [1.0] * 8, commit=True)

    assert excinfo.value is error
    assert len(conn.statements) == 1
    assert "sqlite_master" in conn.statements[0]
    assert conn.commits == 0


def test_missing_table_still_raises_no_such_table(tmp_path):
    conn = sqlite3.connect(Path(tmp_path) / "empty.db")
    try:
        with pytest.raises(sqlite3.OperationalError, match="no such table: vec_working"):
            beam._vec_table_insert(conn, "vec_working", 1, [1.0] * 8)
    finally:
        conn.close()

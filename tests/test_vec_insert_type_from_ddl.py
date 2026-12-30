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

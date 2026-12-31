"""End-to-end latency budget for polyphonic recall (#900).

Two warm workloads run through the public ``BeamMemory.recall``: one that fills
``top_k`` from the first candidate window, and one whose near-duplicates force
the bounded refill from #1601. The linear gate from #899 is separate.

Each workload runs in a fresh interpreter with every inherited ``MNEMOSYNE_*``
setting removed, because many are read once, when the package is imported.
The budgets are provisional: they are not calibrated on GitHub runners yet.
Method, limits and recalibration: docs/benchmarking.md.
"""
import contextlib
import json
import os
import platform
import site
import sqlite3
import statistics
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path[0] = str(ROOT)  # the worker imports this checkout, not tests/

# Imported at collection, as in the other tests: the checkout directory may
# itself be called "mnemosyne" and would otherwise claim the package name.
import mnemosyne.core.beam as bm

LOG_PREFIX = "polyphonic-recall-latency"

BUDGET_MS = {"ordinary": 50.0, "duplicate-heavy": 100.0}
# Per-voice candidate limits one recall must request.
WINDOWS = {"ordinary": [20], "duplicate-heavy": [20, 160]}

QUERY = "recent memory"  # "recent" is what activates the temporal voice
TOP_K = 5
ROWS = 64
DUPLICATES = 40
DIMENSIONS = 384
# Ten distinct words. Two members differ only in their number, so their Jaccard
# similarity is 10/12, above the 0.8 that diversity selection tolerates.
FAMILY = "The user prefers dark mode in the code editor at night"

WARMUP_CALLS = 10
PAIRS = 11
BATCH_CALLS = 5

# The paired control differs from the primary only in the temporal voice.
PRIMARY = {"VECTOR": "1", "TEMPORAL": "1", "GRAPH": "0", "FACT": "0"}
CONTROL = {**PRIMARY, "TEMPORAL": "0"}


@pytest.mark.parametrize("workload", list(BUDGET_MS))
def test_polyphonic_recall_stays_within_its_latency_budget(workload, tmp_path, capsys):
    pytest.importorskip("numpy")
    report = _run_worker(workload, tmp_path)
    # Written past pytest's capture so passing CI runs keep their timings.
    with capsys.disabled():
        print(f"\n{LOG_PREFIX} {json.dumps(report)}")

    assert report["primary_median_ms"] < BUDGET_MS[workload], (
        f"{workload} polyphonic recall exceeded its {BUDGET_MS[workload]} ms budget: {report}")


def _run_worker(workload, tmp_path):
    env = {key: value for key, value in os.environ.items()
           if not key.upper().startswith("MNEMOSYNE_")}
    # Resolve the user package directory before changing HOME and the working directory.
    if site.ENABLE_USER_SITE:
        env["PYTHONUSERBASE"] = os.path.abspath(site.getuserbase())
    env.update(
        HOME=str(tmp_path), USERPROFILE=str(tmp_path), HERMES_HOME=str(tmp_path / "hermes"),
        MNEMOSYNE_DATA_DIR=str(tmp_path / "data"), MNEMOSYNE_NO_EMBEDDINGS="1",
        MNEMOSYNE_LLM_ENABLED="0", MNEMOSYNE_POLYPHONIC_RECALL="1", PYTHONHASHSEED="0")
    output = tmp_path / "report.json"
    result = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), workload, str(tmp_path), str(output)],
        env=env, cwd=tmp_path, capture_output=True, text=True, encoding="utf-8", timeout=240)
    assert result.returncode == 0, f"{workload} worker failed:\n{result.stderr}"
    return json.loads(output.read_text(encoding="utf-8"))


# --- Worker: everything below runs in the isolated interpreter ---------------

def _require(condition, message):
    # Not ``assert``: an inherited PYTHONOPTIMIZE would remove it here.
    if not condition:
        raise RuntimeError(message)


def _texts(workload):
    duplicates = DUPLICATES if workload == "duplicate-heavy" else 0
    return ([f"{FAMILY} {i}" for i in range(duplicates)]
            + [f"record{i} alpha{i} bravo{i} charlie{i} delta{i}" for i in range(ROWS - duplicates)])


def _vectors(texts):
    """Return a query vector and one document vector per text, i + 1 degrees away."""
    import numpy as np

    rng = np.random.default_rng(900)
    query = rng.standard_normal(DIMENSIONS)
    query /= np.linalg.norm(query)
    documents = {}
    for i, text in enumerate(texts):
        side = rng.standard_normal(DIMENSIONS)
        side -= side.dot(query) * query
        side /= np.linalg.norm(side)
        angle = np.deg2rad(i + 1)
        documents[text] = (np.cos(angle) * query + np.sin(angle) * side).astype(np.float32)
    return query.astype(np.float32), documents


def _seed(beam, texts):
    """Store the texts so that text i ranks i-th by similarity and by recency."""
    ids = [beam.remember(text, source="user", dedupe=False) for text in texts]
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    beam.conn.executemany(
        "UPDATE working_memory SET timestamp = ? WHERE id = ?",
        [((now - timedelta(minutes=i + 1)).isoformat(), memory_id)
         for i, memory_id in enumerate(ids)])
    beam.conn.commit()
    for table, column in (("working_memory", "id"), ("memory_embeddings", "memory_id")):
        stored = sorted(row[0] for row in beam.conn.execute(f"SELECT {column} FROM {table}"))
        _require(len(set(ids)) == ROWS and stored == sorted(ids),
                 f"{table} holds {len(stored)} rows, not the {ROWS} that were saved")
    return ids


def _select_voices(settings):
    for voice, value in settings.items():
        os.environ[f"MNEMOSYNE_VOICE_{voice}"] = value


def _outcome(rows):
    return [(row["id"], row["voice_scores"]) for row in rows]


def _prove_path(beam, settings, expected_ids, windows):
    """Check one untimed recall and return the outcome every timed call must repeat."""
    engine = beam._get_polyphonic_engine()
    _select_voices(settings)
    with contextlib.ExitStack() as stack:
        calls = {
            name: stack.enter_context(
                patch.object(engine, f"_{name}_voice", wraps=getattr(engine, f"_{name}_voice")))
            for name in ("vector", "temporal")
        }
        response = beam.recall(QUERY, top_k=TOP_K, explain=True)
    _require(not {"_vector_voice", "_temporal_voice"} & set(vars(engine)),
             "voice tracking is still installed")

    rows = response["results"]
    _require(response["engine"] == "polyphonic", f"unexpected engine: {response['engine']}")
    _require([row["id"] for row in rows] == expected_ids, f"unexpected rows: {_outcome(rows)}")
    voices = {"vector", "temporal"} if settings is PRIMARY else {"vector"}
    _require(all(set(row["voice_scores"]) == voices for row in rows),
             f"expected contributions from {sorted(voices)}: {_outcome(rows)}")
    limits = {name: [call.kwargs["limit"] for call in spy.call_args_list]
              for name, spy in calls.items()}
    # A disabled voice is asked once, returns nothing and is never widened.
    expected = {"vector": windows, "temporal": windows if settings is PRIMARY else windows[:1]}
    _require(limits == expected, f"voice limits {limits}, expected {expected}")
    return _outcome(rows)


def _measure_batch(beam, settings, expected):
    """Return milliseconds per call, after checking every call that was timed."""
    _select_voices(settings)
    start = time.perf_counter()
    batch = [beam.recall(QUERY, top_k=TOP_K) for _ in range(BATCH_CALLS)]
    elapsed = time.perf_counter() - start
    for position, rows in enumerate(batch):
        _require(_outcome(rows) == expected,
                 f"timed call {position + 1} of {BATCH_CALLS} returned {_outcome(rows)}, "
                 f"expected {expected}")
    return elapsed * 1000 / BATCH_CALLS


def _measure(beam, ids, workload):
    first_distinct = DUPLICATES if workload == "duplicate-heavy" else 1
    expected_ids = [ids[0], *ids[first_distinct:first_distinct + TOP_K - 1]]
    primary = (PRIMARY, _prove_path(beam, PRIMARY, expected_ids, WINDOWS[workload]))
    control = (CONTROL, _prove_path(beam, CONTROL, expected_ids, WINDOWS[workload]))

    for settings, _ in (control, primary):
        _select_voices(settings)
        for _ in range(WARMUP_CALLS):
            beam.recall(QUERY, top_k=TOP_K)

    primary_ms, control_ms = [], []
    for pair in range(PAIRS):
        # Alternate the order so drift affects both configurations equally.
        if pair % 2:
            primary_ms.append(_measure_batch(beam, *primary))
            control_ms.append(_measure_batch(beam, *control))
        else:
            control_ms.append(_measure_batch(beam, *control))
            primary_ms.append(_measure_batch(beam, *primary))

    recalls = 2 * (1 + WARMUP_CALLS + PAIRS * BATCH_CALLS)
    credits = dict(beam.conn.execute(
        "SELECT id, recall_count FROM working_memory WHERE recall_count > 0").fetchall())
    _require(credits == dict.fromkeys(expected_ids, recalls),
             f"recall tracking recorded {credits}, expected {recalls} per returned row")
    return primary_ms, control_ms


def _worker(workload, directory, output):
    import numpy as np

    _require(ROOT in Path(bm.__file__).resolve().parents, f"imported {bm.__file__}")
    texts = _texts(workload)
    query, documents = _vectors(texts)
    # Only the embedding model is replaced. Storage and retrieval stay real.
    with patch.multiple(
            bm._embeddings, available=lambda: True, embed_query=lambda text: query,
            embed=lambda batch: np.stack([documents[text] for text in batch])):
        beam = bm.BeamMemory(session_id="latency", db_path=Path(directory) / "memory.db")
        try:
            primary_ms, control_ms = _measure(beam, _seed(beam, texts), workload)
            sqlite_vec = bm._vec_available(beam.conn)
        finally:
            beam.conn.close()

    deltas = [with_voice - without for with_voice, without in zip(primary_ms, control_ms)]
    report = {
        "workload": workload,
        "budget_ms": BUDGET_MS[workload],
        "primary_median_ms": statistics.median(primary_ms),
        "temporal_delta_median_ms": round(statistics.median(deltas), 3),
        "primary_ms": [round(value, 3) for value in primary_ms],
        "control_ms": [round(value, 3) for value in control_ms],
        "python": platform.python_version(),
        "sqlite": sqlite3.sqlite_version,
        "sqlite_vec": sqlite_vec,
        "numpy": np.__version__,
        "platform": platform.platform(),
    }
    Path(output).write_text(json.dumps(report), encoding="utf-8")


if __name__ == "__main__":
    _worker(*sys.argv[1:])

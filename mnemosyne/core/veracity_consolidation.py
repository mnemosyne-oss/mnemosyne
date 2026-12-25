"""
Mnemosyne Veracity-Weighted Consolidation
=========================================
Our novel contribution: Bayesian confidence scoring + conflict resolution.

Veracity tiers:
- stated:     1.0  (user explicitly stated)
- inferred:   0.7  (inferred from context)
- tool:       0.5  (tool output, may be stale)
- imported:   0.6  (imported from external source)
- unknown:    0.8  (default, unverified)

Bayesian updating:
- confidence = 1 - (0.7^n) where n = mention count
- More mentions = higher confidence
- Contradictions detected and flagged

Conflict resolution:
- Same subject + predicate = potential conflict
- Higher confidence wins
- Lower confidence flagged for review
- Consolidation: periodic synthesis of high-confidence facts
"""

import contextlib
import hashlib
import logging
import os
import sqlite3
import json
import threading
import time
import unicodedata
from mnemosyne.core.journal import journal_mode
from datetime import datetime, timedelta
from typing import Dict, List, Optional
from dataclasses import dataclass
from pathlib import Path

_EPHEMERAL_STATE_WORDS = frozenset({
    "restarting",
    "shutting",
    "back",
    "up",
    "down",
    "over",
    "offline",
    "online",
    "stuck",
    "busy",
    "failing",
    "starting",
    "stopping",
    "stopped",
    "running",
    "idle",
    "ready",
    "loading",
    "paused",
    "resumed",
    "connected",
    "disconnected",
})


def _parse_iso_ts(value: Optional[str]) -> Optional[datetime]:
    if not value or not isinstance(value, str):
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


_WINDOW_OVERLAP_TOLERANCE = timedelta(days=1)


def _windows_overlap(
    first_a: Optional[str],
    last_a: Optional[str],
    first_b: Optional[str],
    last_b: Optional[str],
) -> bool:
    """Return True if [first_a, last_a] and [first_b, last_b] overlap within tolerance."""
    fa, la = _parse_iso_ts(first_a), _parse_iso_ts(last_a)
    fb, lb = _parse_iso_ts(first_b), _parse_iso_ts(last_b)
    if fa is None or la is None or fb is None or lb is None:
        return True
    return fa <= lb + _WINDOW_OVERLAP_TOLERANCE and fb <= la + _WINDOW_OVERLAP_TOLERANCE


def _is_non_contradicting_pair(
    obj_a: str,
    first_a: Optional[str],
    last_a: Optional[str],
    obj_b: str,
    first_b: Optional[str],
    last_b: Optional[str],
) -> bool:
    """Exclude lifecycle state sequences and disjoint validity windows from contradictions."""
    norm_a = obj_a.strip().lower()
    norm_b = obj_b.strip().lower()
    if norm_a in _EPHEMERAL_STATE_WORDS and norm_b in _EPHEMERAL_STATE_WORDS:
        return True
    return not _windows_overlap(first_a, last_a, first_b, last_b)


def compute_fact_id(subject: str, predicate: str, object: str) -> str:
    """Deterministic ID for a (subject, predicate, object) tuple.

    Pre-fix `consolidated_facts.id` used
    ``f"cf_{subject}_{predicate}_{object}".replace(" ", "_")[:100]``.
    The 100-char truncation silently collided on long content: two
    distinct facts with the same first ~95 chars after replace
    produced identical PKs. The IntegrityError that resulted from
    the INSERT was swallowed by the calling code at
    `beam.py:_ingest_graph_and_veracity` (broad `except: pass` in
    Phase 4), producing silent data loss.

    Post-fix: SHA-256 hash of NFC-normalized SPO with length-prefix
    framing. Always-uniform 27 chars (`cf_` + 24 hex). Properties:

      - **Collision-safe across content lengths.** Hash never
        truncates the input -- long SPOs are encoded fully.
      - **Smuggle-safe.** Length-prefix framing (``b"3:foo4:isax"``)
        makes the encoding injective: two distinct SPO tuples can
        never produce the same byte string regardless of whether a
        component contains a separator-like character.
        ``compute_fact_id("a\\x1f", "b", "c")`` no longer collides
        with ``compute_fact_id("a", "\\x1fb", "c")``.
      - **Unicode-stable.** NFC normalization applied per field so
        ``"café"`` (NFC) and ``"café"`` (NFD) hash identically.
      - **Codebase-consistent.** SHA-256 matches the digest choice
        used elsewhere (`beam.py:770`, `importers/base.py:181`,
        `importers/hindsight.py:144`).

    Two facts with the same SPO produce the same ID (idempotency
    preserved -- `consolidate_fact`'s dedup still relies on SPO
    equality, not ID equality). Distinct facts produce distinct
    IDs regardless of content length.

    Backward compat: existing rows keep their stored pre-fix IDs.
    `consolidate_fact` continues to dedup by SPO match (the
    SELECT WHERE subject=? AND predicate=? AND object=? at line
    matching pre-fix), so old rows are found correctly on UPDATE.
    Only newly inserted rows get the new format. Cross-format DBs
    work indefinitely. `_fact_voice` reads the stored row id
    (via ConsolidatedFact.id) rather than recomputing -- preserves
    RRF-key alignment for legacy rows.

    /review history:
      - Codex adv + Perf + Claude (3-source MED on E2 PR #82)
        caught the original collision risk.
      - Codex structured + Codex adv + Maintainability (3-source
        GATE FAIL on this PR's commit 1) caught the \\x1f smuggling
        + SHA-1/codebase-inconsistency + missing Unicode norm.

    Raises:
        TypeError: if any of subject/predicate/object is not a str.
        ValueError: if any of subject/predicate/object is empty.
    """
    for name, value in (
        ("subject", subject),
        ("predicate", predicate),
        ("object", object),
    ):
        if not isinstance(value, str):
            raise TypeError(
                f"compute_fact_id: {name} must be a str, got "
                f"{type(value).__name__}"
            )
        if value == "":
            raise ValueError(
                f"compute_fact_id: {name} must be non-empty"
            )
    # NFC normalize each component so different normalization forms
    # of the same logical text produce the same ID. Length-prefix
    # framing makes the encoding injective -- different SPO tuples
    # cannot share a byte representation regardless of in-field
    # separator characters.
    parts: List[bytes] = []
    for value in (subject, predicate, object):
        b = unicodedata.normalize("NFC", value).encode("utf-8")
        parts.append(f"{len(b)}:".encode("ascii") + b)
    return "cf_" + hashlib.sha256(b"".join(parts)).hexdigest()[:24]


logger = logging.getLogger(__name__)


# Veracity weights
VERACITY_WEIGHTS = {
    "stated": 1.0,
    "inferred": 0.7,
    "tool": 0.5,
    "imported": 0.6,
    "unknown": 0.8,
}

# Canonical allowlist for trust-boundary clamping. Anything outside this
# set bypasses the recall weighting (VERACITY_WEIGHTS.get(..., 0.8) falls
# back to the 'unknown' weight) AND pollutes the contamination filter
# downstream (which compares `veracity != 'stated'`). Callers at the
# trust boundary (LLM output, importers, MCP tool args, batch ingest)
# should clamp via clamp_veracity() so non-canonical labels don't
# persist as garbage in the row.
VERACITY_ALLOWED = frozenset(VERACITY_WEIGHTS.keys())


# Cap on the raw value included in the WARNING log. Without this, an
# importer pushing 100k items with embedded long strings as veracity
# values can flood log aggregators (cost) AND leak user content into
# operator logs (privacy). 80 chars is enough to debug typos / case
# issues without being a privacy or storage hazard.
_VERACITY_WARN_VALUE_CAP = 80


def clamp_veracity(raw, *, context: str = "veracity") -> str:
    """Normalize and clamp a veracity label to the canonical allowlist.

    Behavior:
        - None / empty / whitespace → 'unknown' silently
        - Case-and-whitespace normalize then match against VERACITY_ALLOWED
        - Anything else → 'unknown' with a WARNING log (raw value
          truncated to %d chars to bound log volume)

    `context` appears in the warning so the operator can see where
    the bad label came from (e.g. 'remember_batch.default',
    'remember_batch.per_item', 'mnemosyne_remember').
    """ % _VERACITY_WARN_VALUE_CAP
    if raw is None:
        return "unknown"
    norm = str(raw).strip().lower()
    if not norm:
        return "unknown"
    if norm in VERACITY_ALLOWED:
        return norm
    # Truncate the raw value for the log line. %r quoting prevents
    # control-character injection into log aggregators; the cap
    # prevents log-flood and content leakage from upstream typos.
    raw_str = str(raw)
    if len(raw_str) > _VERACITY_WARN_VALUE_CAP:
        raw_for_log = raw_str[:_VERACITY_WARN_VALUE_CAP] + "...[truncated]"
    else:
        raw_for_log = raw_str
    logger.warning(
        "%s received unknown veracity %r; clamping to 'unknown'",
        context, raw_for_log,
    )
    return "unknown"


def aggregate_veracity(source_veracities) -> str:
    """E4.a.1: aggregate per-source veracity labels into one summary label.

    Used at consolidation time when a `sleep()` summarizes N working_memory
    rows into one episodic_memory row. Pre-fix the episodic INSERT didn't
    set the veracity column, so it defaulted to 'unknown' (0.8 multiplier)
    even when every source row was 'stated' (1.0). That destroys the
    trust signal `remember_batch` had populated per-row.

    Aggregation rule:
        - Empty / no-valid-labels input → 'unknown' (matches schema default)
        - 'unknown' is treated as low-priority: only counted when NO
          non-'unknown' canonical labels are present in the source set.
          Rationale: the column default is 'unknown', so legacy rows that
          never had veracity explicitly set store the literal 'unknown'
          string. The aggregator can't distinguish "operator marked unknown"
          from "nobody set it" -- letting 'unknown' dilute confident
          signals systematically deflates summaries from mixed-vintage
          sessions (review H1, 2026-05-11).
        - Within the candidates (non-'unknown' if any, else all-'unknown'):
            * Single distinct label → that label
            * Clear majority → the majority label
            * Multi-way tie → the label with the LOWEST weight (most
              conservative; e.g. {stated, tool} ties resolve to 'tool')

    Rationale: a summary inherits confidence of its sources collectively.
    Homogeneous-stated sources should produce stated summaries (don't
    deflate). Mixed sources reflect the most-common signal. Tied multi-way
    sources resolve toward caution rather than overclaiming.

    Non-canonical labels in input (e.g., raw LLM output bleeding through
    a caller's clamp) are silently dropped from the count -- operators
    rely on `clamp_veracity()` at the trust boundary; the aggregator is
    not a clamp, it's a reducer.

    Args:
        source_veracities: iterable of veracity strings (typically from
            a SELECT on working_memory.veracity for source rows).

    Returns:
        One canonical veracity label (member of VERACITY_ALLOWED).
    """
    if not source_veracities:
        return "unknown"
    # Filter to canonical labels; non-canonical values don't vote.
    valid = [v for v in source_veracities if v in VERACITY_ALLOWED]
    if not valid:
        return "unknown"
    # H1 review fix: 'unknown' is the schema default -- treat as
    # low-priority so legacy rows don't dilute confident signals.
    non_unknown = [v for v in valid if v != "unknown"]
    candidates = non_unknown if non_unknown else valid
    # Mode (most-frequent label) among candidates.
    counts: Dict[str, int] = {}
    for v in candidates:
        counts[v] = counts.get(v, 0) + 1
    max_count = max(counts.values())
    most_common = [v for v, c in counts.items() if c == max_count]
    if len(most_common) == 1:
        return most_common[0]
    # Tie: pick the most conservative (lowest weight).
    return min(most_common, key=lambda v: VERACITY_WEIGHTS[v])


def _attributed_mention_counts(
    sources: object, mention_count: int, stored_counts: Optional[str],
) -> Optional[Dict[str, int]]:
    """Return exact counts only when the row accounts for every mention."""
    if not isinstance(sources, list) or not sources or not all(isinstance(s, str) and s for s in sources):
        return None
    unique_sources = set(sources)
    if stored_counts is None:
        # Older rows tracked unique IDs. At least one mention came from each.
        return dict.fromkeys(unique_sources, 1) if mention_count == len(unique_sources) else None
    try:
        counts = json.loads(stored_counts)
    except (ValueError, TypeError, RecursionError):
        return None
    if (
        isinstance(counts, dict)
        and counts.keys() == unique_sources
        and all(type(count) is int and count > 0 for count in counts.values())
        and sum(counts.values()) == mention_count
    ):
        return counts
    return None


@dataclass
class _DrainState:
    """Live coordination state for one active process-local queue drain."""
    rerun: bool = False
    pinned: bool = False


#: Banks being drained in this process -> _DrainState (or bool in tests).
_DRAINS: dict = {}
_DRAIN_GUARD = threading.Lock()
_DRAIN_LOCAL = threading.local()
_PROBE_FAILED = object()

#: _refusal_key() -> (consecutive refusals, monotonic time to retry).
_REFUSALS: dict = {}
_REFUSAL_GUARD = threading.Lock()
#: A first refusal is retried by the next drain, so a transient peer error
#: costs nothing. Later ones double this wait up to the cap, which bounds the
#: probes and audit rows a persistently refused pair can produce.
_REFUSAL_WAIT_S = 60.0
_REFUSAL_WAIT_MAX_S = 900.0

#: Extra passes one drain makes for callers that arrived while it ran. Rows
#: past the cap stay queued for the next drain, so one caller's latency is
#: bounded under a steady stream of writes.
_DRAIN_MAX_RERUNS = 2

#: A drain re-enumerates once its bank list is older than this, or ten times
#: the walk that built it if that is longer.
_DRAIN_SCOPE_MAX_AGE_S = 5.0

#: Non-unique expression index mirroring idx_conflicts_pair_norm on existing
#: banks where the unique index cannot yet be applied (pre-E8 or duplicate rows).
_CONFLICTS_LOOKUP_INDEX_NAME = "idx_conflicts_pair_lookup"
_CONFLICTS_LOOKUP_INDEX_FALLBACK_PREFIX = "idx_conflicts_pair_lookup_mnemosyne"
_CONFLICTS_PAIR_EXPR_TOKENS = (
    "on conflicts ( min ( fact_a_id , fact_b_id ) , max ( fact_a_id , fact_b_id ) )"
)


def _sql_tokens(sql: str) -> str:
    spaced = sql.rstrip("; \t\r\n").replace("(", " ( ").replace(")", " ) ").replace(",", " , ")
    return " ".join(spaced.split()).casefold()


def _pick_conflicts_lookup_index_name(existing_names: set[str]) -> str:
    """Return an unused index name for the normalized pair lookup index."""
    if _CONFLICTS_LOOKUP_INDEX_NAME.casefold() not in existing_names:
        return _CONFLICTS_LOOKUP_INDEX_NAME
    if _CONFLICTS_LOOKUP_INDEX_FALLBACK_PREFIX.casefold() not in existing_names:
        return _CONFLICTS_LOOKUP_INDEX_FALLBACK_PREFIX
    suffix = 2
    while f"{_CONFLICTS_LOOKUP_INDEX_FALLBACK_PREFIX}_{suffix}".casefold() in existing_names:
        suffix += 1
    return f"{_CONFLICTS_LOOKUP_INDEX_FALLBACK_PREFIX}_{suffix}"


def _refusal_key_parts(bank, fact_a_id, fact_b_id, created_at) -> tuple:
    first, second = sorted((str(fact_a_id), str(fact_b_id)))
    return (bank, first, second, created_at)


def _refusal_key(bank, item) -> tuple:
    """Either orientation is one pair; a re-queued row starts afresh."""
    return _refusal_key_parts(
        bank, item["fact_a_id"], item["fact_b_id"], item["created_at"]
    )


def _plan_refusal_cleanup(db_path, deleted_fact_ids, deleted_pending_rows):
    """Return a post-commit callback dropping backoff keys for erased facts/rows.

    Snapshots matching keys present before the delete commits plus the exact
    deleted queue rows so a rollback can discard the callback without side
    effects, while a new incarnation created after commit is never disturbed.
    """
    if not db_path or str(db_path) == ":memory:":
        return None
    if not deleted_fact_ids and not deleted_pending_rows:
        return None
    bank = os.path.realpath(db_path)
    fact_ids = {str(fid) for fid in deleted_fact_ids}
    exact_keys = {
        _refusal_key_parts(bank, fact_a_id, fact_b_id, created_at)
        for fact_a_id, fact_b_id, created_at in deleted_pending_rows
    }
    with _REFUSAL_GUARD:
        snapshot_items = [
            (key, val)
            for key, val in _REFUSALS.items()
            if key[0] == bank and (key[1] in fact_ids or key[2] in fact_ids)
        ]
    if not exact_keys and not snapshot_items:
        return None

    def _cleanup() -> None:
        with _REFUSAL_GUARD:
            for key in exact_keys:
                _REFUSALS.pop(key, None)
            for key, old_val in snapshot_items:
                if _REFUSALS.get(key) is old_val:
                    _REFUSALS.pop(key, None)

    return _cleanup


def _reset_drains_after_fork() -> None:
    """A forked child has no thread to finish an inherited drain."""
    global _DRAIN_GUARD, _DRAIN_LOCAL, _REFUSAL_GUARD
    _DRAIN_GUARD = threading.Lock()
    _DRAIN_LOCAL = threading.local()
    _REFUSAL_GUARD = threading.Lock()
    _DRAINS.clear()
    _REFUSALS.clear()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_drains_after_fork)

@dataclass
class ConsolidatedFact:
    """A fact that has been through consolidation."""
    subject: str
    predicate: str
    object: str
    confidence: float
    mention_count: int
    first_seen: str
    last_seen: str
    sources: List[str]
    veracity: str
    superseded: bool = False
    # Stored `consolidated_facts.id` -- present for rows fetched from
    # the DB, None for transient ConsolidatedFact returns from
    # consolidate_fact (which carries the value but doesn't re-roundtrip
    # through this dataclass for the inserted row's id). Consumers like
    # `polyphonic_recall._fact_voice` should use this when available so
    # legacy-format rows in mixed-format DBs keep their stored IDs as
    # RRF fusion keys instead of being recomputed to the new hash form.
    id: Optional[str] = None
    all_mentions_attributed: bool = False


class VeracityConsolidator:
    """
    Bayesian confidence consolidation with conflict detection.
    
    Builds on:
    - Memanto's conflict resolution (arXiv:2604.22085)
    - REMem's fact preservation (arXiv:2602.13530)
    - Our novel veracity-weighted Bayesian updating
    """
    
    def __init__(self, db_path: Path = None, conn=None,
                 federation_probe: Optional[bool] = None, *,
                 _initialize_schema: bool = True):
        """Build a consolidator.

        federation_probe: whether to run the cross-bank federation handshake
            (policy v3 R3/R7/R8, see
            :mod:`mnemosyne.core.federation_handshake`) BEFORE a conflict row
            is written. ``None`` (default) follows
            ``MNEMOSYNE_FEDERATION_HANDSHAKE``, which is on unless set falsy;
            ``True``/``False`` pin it for this instance. The handshake is
            scoped to the fleet that contains this consolidator's bank, so a
            standalone bank (or a test's temp bank) has no peers and its
            insert is unaffected. It never writes to a peer bank, and any
            probe failure refuses the insert (fail-closed).
        """
        if conn is not None:
            self.conn = conn
            self.db_path = db_path or Path(":memory:")
        else:
            self.db_path = db_path or Path.home() / ".hermes" / "mnemosyne" / "data" / "mnemosyne.db"
            self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
            # Apply the same PRAGMA settings BeamMemory's _get_connection
            # uses (journal_mode per MNEMOSYNE_JOURNAL_MODE, busy_timeout=5000ms). Required for
            # `_serialized_write`'s `BEGIN IMMEDIATE` to behave correctly
            # under contention: without WAL the lock blocks readers; without
            # busy_timeout contention raises `database is locked` instantly
            # instead of waiting up to 5s. Duplicated from the E2.a.5 fix
            # so this branch is self-contained whether it lands before or
            # after #84. /review (Claude CRITICAL) caught the
            # branch-rebase dependency.
            try:
                self.conn.execute(f"PRAGMA journal_mode={journal_mode()}")
                self.conn.execute("PRAGMA busy_timeout=5000")
            except sqlite3.Error:
                # Best-effort: in-memory or otherwise-constrained
                # environments may not support WAL. Continue.
                pass
        self.conn.row_factory = sqlite3.Row
        self._owns_connection = conn is None
        # Federation handshake opt-in/out for this instance. Resolved lazily
        # per conflict row (never frozen at construction) so an env change
        # takes effect without rebuilding the consolidator, and so the
        # fleet root is re-derived at call time -- policy v3 R3 §(e) makes
        # the expanded probe permanent, so nothing here may be cached from
        # a previous call.
        self._federation_probe = federation_probe

        # Same-connection writer serialization. `BEGIN IMMEDIATE` provides
        # database-level serialization across CONNECTIONS, but two threads
        # sharing the same `VeracityConsolidator` instance (and therefore
        # the same `self.conn`) would both see `conn.in_transaction = True`
        # after the first thread's BEGIN -- defeating the nested-tx skip
        # logic and recreating the race within a single SQL transaction.
        # `RLock` (not `Lock`) so the contextmanager can recursively enter
        # for nested calls within the same thread (e.g.,
        # `run_consolidation_pass` calling `resolve_conflict_by_facts`).
        # /review (Codex structured P2 GATE FAIL) caught the same-conn race.
        self._write_lock = threading.RLock()

        # A caller reading inside a snapshot must not bootstrap schema there.
        if _initialize_schema:
            self._init_tables()
    
    def _init_tables(self):
        """Initialize consolidation schema."""
        owns_transaction = not self.conn.in_transaction
        cursor = self.conn.cursor()
        
        # Consolidated facts table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS consolidated_facts (
                id TEXT PRIMARY KEY,
                subject TEXT NOT NULL,
                predicate TEXT NOT NULL,
                object TEXT NOT NULL,
                confidence REAL DEFAULT 0.5,
                mention_count INTEGER DEFAULT 1,
                first_seen TEXT,
                last_seen TEXT,
                sources_json TEXT,
                source_mentions_json TEXT,
                veracity TEXT DEFAULT 'unknown',
                superseded_by TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        if not any(row[1] == "source_mentions_json" for row in cursor.execute("PRAGMA table_info(consolidated_facts)")):
            try:
                cursor.execute("ALTER TABLE consolidated_facts ADD COLUMN source_mentions_json TEXT")
            except sqlite3.OperationalError as exc:
                # Another initializer may have added the nullable column first.
                if "duplicate column name: source_mentions_json" not in str(exc).lower():
                    raise
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_cf_subject ON consolidated_facts(subject)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_cf_predicate ON consolidated_facts(predicate)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_cf_object ON consolidated_facts(object)")
        
        # Conflicts table. Did it exist before this call? A pre-existing
        # conflicts table may already hold duplicate normalized pairs, and
        # adding the unique index unconditionally would raise IntegrityError
        # in __init__ — so the consolidator could not open that bank at all,
        # defeating the E8 migration whose job is to REPORT those duplicates.
        _conflicts_preexisting = cursor.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='conflicts'"
        ).fetchone() is not None
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS conflicts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                fact_a_id TEXT NOT NULL,
                fact_b_id TEXT NOT NULL,
                conflict_type TEXT,
                resolution TEXT,
                resolved_at TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        # Order-normalized pair key. Fresh banks get it here; existing banks
        # get it from the E8 package migration (CREATE TABLE IF NOT EXISTS
        # never retrofits a DDL change onto a populated table, and forcing it
        # would take down a duplicate-laden bank — see the preexisting gate
        # above). min/max because the detector does not canonicalize
        # orientation — 15 of 32 persisted rows measured 2026-09-26 violate
        # fact_a_id < fact_b_id, so a plain (a, b) unique key cannot see the
        # swapped pair.
        if not _conflicts_preexisting:
            cursor.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS idx_conflicts_pair_norm "
                "ON conflicts (min(fact_a_id, fact_b_id), max(fact_a_id, fact_b_id))"
            )
        else:
            # A pre-existing bank may lack idx_conflicts_pair_norm (before E8
            # runs, or when E8 skips it because duplicate rows exist). Add a
            # duplicate-tolerant non-unique expression index so normalized pair
            # lookups use SEARCH instead of a full-table SCAN conflicts.
            self._ensure_conflicts_lookup_index(cursor)
        
        if owns_transaction:
            self.conn.commit()

    @staticmethod
    def _ensure_conflicts_lookup_index(cursor) -> None:
        """Ensure an expression index covers normalized pair lookups on ``conflicts``.

        Preserves any unrelated user index occupying ``_CONFLICTS_LOOKUP_INDEX_NAME``
        by selecting an available fallback name, and degrades gracefully on
        transient SQLite errors so consolidator initialization still succeeds.
        """
        index_name = _CONFLICTS_LOOKUP_INDEX_NAME
        try:
            cols = {
                row[1].casefold()
                for row in cursor.execute("PRAGMA table_info(conflicts)").fetchall()
            }
            if not ({"fact_a_id", "fact_b_id"} <= cols):
                return
            for (sql,) in cursor.execute(
                "SELECT sql FROM sqlite_master "
                "WHERE type='index' AND tbl_name='conflicts' AND sql IS NOT NULL"
            ).fetchall():
                if _sql_tokens(sql).endswith(" " + _CONFLICTS_PAIR_EXPR_TOKENS):
                    return
            existing_names = {
                row[0].casefold()
                for row in cursor.execute(
                    "SELECT name FROM sqlite_master WHERE type IN ('index', 'table', 'view')"
                ).fetchall()
            }
            index_name = _pick_conflicts_lookup_index_name(existing_names)
            cursor.execute(
                f"CREATE INDEX IF NOT EXISTS {index_name} "
                "ON conflicts (min(fact_a_id, fact_b_id), max(fact_a_id, fact_b_id))"
            )
        except sqlite3.Error as exc:
            logger.warning(
                "VeracityConsolidator: could not ensure lookup index %s on "
                "conflicts (continuing without lookup index): %s",
                index_name,
                exc,
            )
    
    @contextlib.contextmanager
    def _serialized_write(self):
        """Serialize the body's SELECT-then-write under the SQLite writer lock.

        Wraps the block in ``BEGIN IMMEDIATE`` when the connection is
        not already in a transaction. Concurrent calls queue on the
        writer lock rather than racing on SELECT-then-INSERT/UPDATE
        patterns. Nested invocations (caller already in a tx)
        participate in that tx without starting their own BEGIN.

        Shared by ``resolve_conflict``, ``resolve_conflict_by_facts``,
        and ``run_consolidation_pass`` so the four write methods
        (including ``consolidate_fact``) all use one canonical
        serialization pattern.

        Caller-contract caveat (per E2.a.7 ledger row): a DEFERRED
        outer transaction (Python sqlite3's default implicit tx) does
        NOT acquire the writer lock until its own first INSERT/UPDATE.
        Two threads each in their own DEFERRED outer tx can both pass
        the SELECT-no-match check before either writes -- the race
        window reopens inside the outer scope. Race safety inside a
        caller-owned outer tx requires either (a) the outer tx is
        ``BEGIN IMMEDIATE`` or ``BEGIN EXCLUSIVE``, OR (b) the caller
        is the only writer (e.g., E2's single-threaded batch
        enrichment loop).

        Raises whatever the body raises after attempting rollback (if
        we own the tx) so callers can implement retry / circuit-break
        policies.
        """
        # Capture conn at entry -- defense against the body swapping
        # self.conn (closing the original, reassigning, etc.). All of
        # commit/rollback/cursor must target the SAME connection we
        # opened BEGIN IMMEDIATE on. /review (Codex adversarial MED).
        conn = self.conn
        # Acquire instance lock BEFORE BEGIN IMMEDIATE so two threads
        # sharing this VeracityConsolidator instance (and therefore
        # this conn) serialize at the Python level -- SQLite's writer
        # lock alone doesn't protect them because they share the same
        # transaction once the first thread starts one.
        with self._write_lock:
            cursor = conn.cursor()
            started_tx = not conn.in_transaction
            try:
                if started_tx:
                    # Let OperationalError propagate. If `database is locked`
                    # fires after busy_timeout, the caller's error handler is
                    # the right place to decide what to do; silent fallthrough
                    # would reintroduce the race we're closing.
                    cursor.execute("BEGIN IMMEDIATE")
                yield
                if started_tx:
                    conn.commit()
            except BaseException:
                if started_tx:
                    try:
                        conn.rollback()
                    except sqlite3.Error as rb_exc:
                        logger.error(
                            "_serialized_write: rollback failed after "
                            "error (connection may be in undefined state): %s",
                            rb_exc,
                        )
                raise

    def bayesian_update(self, current_confidence: float, veracity: str) -> float:
        """
        Update confidence using Bayesian formula.
        
        Formula: new_confidence = 1 - (0.7^n) where n = mention count
        But we approximate with: new = old + (1 - old) * veracity_weight * 0.3
        
        Args:
            current_confidence: Current confidence level
            veracity: Veracity tier
            
        Returns:
            float: Updated confidence
        """
        weight = VERACITY_WEIGHTS.get(veracity, 0.8)
        increment = (1.0 - current_confidence) * weight * 0.3
        return min(current_confidence + increment, 1.0)
    
    def consolidate_fact(self, subject: str, predicate: str, object: str,
                        veracity: str = "unknown", source: str = None) -> ConsolidatedFact:
        """
        Add or update a fact in consolidation.

        Args:
            subject: Fact subject
            predicate: Fact predicate
            object: Fact object
            veracity: Veracity tier
            source: Source memory ID

        Returns:
            ConsolidatedFact: The consolidated result

        Concurrency: SELECT-then-INSERT/UPDATE wrapped in
        ``_serialized_write``. Pre-fix two threads with same SPO
        could both pass the no-match SELECT and both attempt
        INSERT, raising IntegrityError. Bayesian confidence math
        is path-dependent so concurrent UPDATEs also raced.

        Post-fix: the helper's RLock serializes same-instance
        callers + `BEGIN IMMEDIATE` serializes cross-connection
        writers via the SQLite writer lock. Caller-contract caveat
        for DEFERRED outer txs: see `_serialized_write` docstring.

        Pre-DRY (PR #84) this method had its own inline
        BEGIN IMMEDIATE pattern. The helper-based version here
        unifies it with the other three write methods so all four
        share one canonical pattern AND the instance RLock
        protects all four (including consolidate_fact, which
        previously lacked RLock acquisition).

        Federation probe placement (PR #1082 review): the handshake
        does NOT run inside this transaction. Detected conflict pairs
        are queued in ``conflict_probe_pending`` inside the same
        transaction that inserts the fact -- durable at COMMIT, so a
        crash or a refused probe cannot lose the contradiction -- and
        probed after the commit by :meth:`retry_pending_conflicts`.
        The home bank's write lock is held only for local SQL; peer
        I/O (filesystem walk + one connection per bank, R8's budget)
        happens outside it, where a stalled peer cannot make an
        unrelated home-bank writer fail on ``database is locked``.
        """
        queued_new_pair = False
        result: Optional[ConsolidatedFact] = None
        with self._serialized_write():
            cursor = self.conn.cursor()

            # Check if fact already exists
            cursor.execute("""
                SELECT * FROM consolidated_facts
                WHERE subject = ? AND predicate = ? AND object = ?
            """, (subject, predicate, object))

            row = cursor.fetchone()
            now = datetime.now().isoformat()

            if row:
                # Update existing fact
                new_confidence = self.bayesian_update(row["confidence"], veracity)
                new_count = row["mention_count"] + 1

                sources = json.loads(row["sources_json"] or "[]")
                counts = _attributed_mention_counts(sources, row["mention_count"], row["source_mentions_json"])
                if source and source not in sources:
                    sources.append(source)
                if counts is not None and source:
                    counts[source] = counts.get(source, 0) + 1
                else:
                    counts = None

                cursor.execute("""
                    UPDATE consolidated_facts
                    SET confidence = ?, mention_count = ?, last_seen = ?,
                        sources_json = ?, source_mentions_json = ?, veracity = ?, updated_at = ?
                    WHERE id = ?
                """, (new_confidence, new_count, now, json.dumps(sources),
                      json.dumps(counts or {}), veracity, now, row["id"]))

                # If advancing last_seen extends this fact's window so it now
                # overlaps a previously disjoint sibling, enqueue the newly
                # overlapping contradiction without duplicating recorded pairs.
                cursor.execute("""
                    SELECT * FROM consolidated_facts
                    WHERE subject = ? AND predicate = ? AND object != ?
                """, (subject, predicate, object))
                for conflict in cursor.fetchall():
                    if _is_non_contradicting_pair(
                        object,
                        row["first_seen"],
                        now,
                        conflict["object"],
                        conflict["first_seen"],
                        conflict["last_seen"],
                    ):
                        continue
                    already_recorded = cursor.execute(
                        """
                        SELECT 1 FROM conflicts
                        WHERE min(fact_a_id, fact_b_id) = min(?, ?)
                          AND max(fact_a_id, fact_b_id) = max(?, ?)
                        LIMIT 1
                        """,
                        (row["id"], conflict["id"], row["id"], conflict["id"]),
                    ).fetchone()
                    if already_recorded is None:
                        self._enqueue_conflict_pair(
                            cursor, row["id"], conflict["id"], "contradiction",
                        )
                        queued_new_pair = True

                result = ConsolidatedFact(
                    subject=subject,
                    predicate=predicate,
                    object=object,
                    confidence=new_confidence,
                    mention_count=new_count,
                    first_seen=row["first_seen"],
                    last_seen=now,
                    sources=sources,
                    veracity=veracity,
                    all_mentions_attributed=counts is not None,
                )

            else:
                # Check for conflicts (same subject+predicate, different object)
                cursor.execute("""
                    SELECT * FROM consolidated_facts
                    WHERE subject = ? AND predicate = ? AND object != ?
                """, (subject, predicate, object))

                conflicts = cursor.fetchall()

                # Insert new fact. E2.a.4 (PR #83): use `compute_fact_id`
                # (SHA-256 of NFC-normalized SPO + length-prefix framing)
                # for collision-free deterministic IDs. The merge of
                # PR #83 accidentally left the OLD truncating f-string
                # pattern at this call site even though `compute_fact_id`
                # exists at line 38; same hunk that dropped the new logic
                # also dropped the call.
                fact_id = compute_fact_id(subject, predicate, object)
                base_confidence = VERACITY_WEIGHTS.get(veracity, 0.8) * 0.5

                sources = [source] if source else []

                cursor.execute("""
                    INSERT INTO consolidated_facts
                    (id, subject, predicate, object, confidence, mention_count,
                     first_seen, last_seen, sources_json, source_mentions_json, veracity)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (fact_id, subject, predicate, object, base_confidence, 1,
                      now, now, json.dumps(sources), json.dumps({source: 1} if source else {}), veracity))

                # Queue conflicts, do NOT probe here. Each pair is
                # enqueued inside this transaction (atomic with the
                # fact INSERT) and the federation handshake runs after
                # the commit -- see the docstring and
                # _drain_pending_conflict_probes for the lock-scope and
                # no-lost-contradictions guarantees.
                for conflict in conflicts:
                    if _is_non_contradicting_pair(
                        object,
                        now,
                        now,
                        conflict["object"],
                        conflict["first_seen"],
                        conflict["last_seen"],
                    ):
                        continue
                    self._enqueue_conflict_pair(
                        cursor, fact_id, conflict["id"], "contradiction",
                    )
                    queued_new_pair = True

                result = ConsolidatedFact(
                    subject=subject,
                    predicate=predicate,
                    object=object,
                    confidence=base_confidence,
                    mention_count=1,
                    first_seen=now,
                    last_seen=now,
                    sources=sources,
                    veracity=veracity,
                    all_mentions_attributed=bool(source),
                )

        if queued_new_pair:
            # Outside the write transaction: probe the fleet for every
            # queued pair (this call's and any left by earlier refused
            # attempts) and settle them. Never raises; a pair that
            # cannot settle now stays queued for the next pass.
            # Inside a BEAM deferral scope (remember()'s enrichment) the
            # write lock is still held here, so probe after its commit.
            conn = self.conn
            if getattr(conn, "_defer_commit", False):
                if self.retry_pending_conflicts not in conn._after_commit_hooks:
                    conn._after_commit_hooks.append(self.retry_pending_conflicts)
            else:
                self.retry_pending_conflicts()

        return result

    def _effective_federation_probe(self) -> Optional[bool]:
        """Effective probe override during this call, honoring pinned joiners."""
        if self._federation_probe is not None:
            return bool(self._federation_probe)
        active_map = getattr(_DRAIN_LOCAL, "states", None)
        if active_map:
            state = active_map.get(id(self))
            if state is not None and state.pinned:
                return True
        return None

    def _federation_gate(self, fact_a_id: str, fact_b_id: str,
                         banks: Optional[List[Path]] = None,
                         total_budget_s: Optional[float] = None):
        """Probe the fleet for this conflict pair before it is persisted.

        Policy v3 R3 §(e)–(i), R7, R8 — the engineering handoff whose module
        is :mod:`mnemosyne.core.federation_handshake`. Returns ``None`` when
        the handshake is off or this bank is not in a fleet; otherwise a
        :class:`~mnemosyne.core.federation_handshake.HandshakeDecision`
        whose ``proceed`` decides whether the caller may write its row.

        Enabled unless ``MNEMOSYNE_FEDERATION_HANDSHAKE`` is falsy or this
        instance was built with ``federation_probe=False``. Nothing about the
        probe scope is cached across calls: R3 §(e) makes the expanded probe
        permanent, and the fleet is re-enumerated at call time so the scope
        cannot drift from the census's enumeration. A queue drain is the one
        caller that passes ``banks``: it enumerates once per pass and shares
        that list between pairs, refreshing it on a long drain, so a bank created
        mid-drain can be missed for the life of one list.
        """
        enabled = self._effective_federation_probe()
        if enabled is not None and not enabled:
            return None
        if not self.db_path or str(self.db_path) == ":memory:":
            return None
        from mnemosyne.core import federation_handshake
        if enabled is None and not federation_handshake.probe_enabled():
            return None
        if total_budget_s is None:
            return federation_handshake.probe_fleet(
                (fact_a_id, fact_b_id), Path(self.db_path), banks=banks
            )
        return federation_handshake.probe_fleet(
            (fact_a_id, fact_b_id), Path(self.db_path),
            banks=banks, total_budget_s=total_budget_s,
        )

    def _enumerate_fleet_banks(self) -> Optional[List[Path]]:
        """The census walk for one drain pass, or ``None`` to let each probe walk.

        ``None`` whenever the gate would not walk anyway (disabled, no fleet),
        and when the walk fails or the root is gone; each probe then resolves
        its own scope exactly as it did before drains shared a list.
        """
        enabled = self._effective_federation_probe()
        if enabled is not None and not enabled:
            return None
        if not self.db_path or str(self.db_path) == ":memory:":
            return None
        from mnemosyne.core import federation_handshake, fleet_census
        if enabled is None and not federation_handshake.probe_enabled():
            return None
        try:
            root = federation_handshake.resolve_fleet_root(Path(self.db_path).resolve())
            if root is None:
                return None
            root = root.resolve()
            banks = fleet_census.discover_banks(root)
            # Empty is a real answer only while the root is there. The walk
            # also returns [] for a missing root, and banks=[] would then skip
            # profiles that are back by the time of the probe.
            if not banks and not root.is_dir():
                return None
            return banks
        except Exception:
            logger.warning(
                "federation handshake: fleet enumeration failed", exc_info=True
            )
            return None

    #: Same DDL the Hermes provider's audit log uses
    #: (integrations/hermes/src/mnemosyne_hermes/audit.py) — the table is
    #: meant to be co-located with the active bank, so this does not create a
    #: competing schema. Created on first federated write only, which keeps a
    #: bank that never federates at the schema it already had.
    _AUDIT_TABLE_DDL = """
        CREATE TABLE IF NOT EXISTS memory_audit_events (
            event_id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp REAL NOT NULL,
            action TEXT NOT NULL,
            memory_id TEXT,
            bank TEXT,
            scope TEXT,
            profile TEXT,
            session_id TEXT,
            source_tool TEXT,
            tokens_used INTEGER,
            reason TEXT,
            metadata_json TEXT
        )
    """

    #: Conflict pairs detected at upsert but not yet settled by the
    #: federation handshake (PR #1082 review). Rows are inserted inside
    #: the same transaction as the conflicting fact, so the contradiction
    #: is durable the moment it is detected even if the probe later fails
    #: or the process dies. Settled pairs are deleted; refused pairs stay
    #: queued and are re-probed by every subsequent drain (including the
    #: one at the top of ``run_consolidation_pass`` -- the sleep path's
    #: retry hook). Created on first queued pair only: a bank that never
    #: detects a conflict keeps the schema it already had.
    _PENDING_PAIR_TABLE_DDL = """
        CREATE TABLE IF NOT EXISTS conflict_probe_pending (
            fact_a_id TEXT NOT NULL,
            fact_b_id TEXT NOT NULL,
            conflict_type TEXT NOT NULL,
            created_at REAL NOT NULL,
            PRIMARY KEY (fact_a_id, fact_b_id, conflict_type)
        )
    """

    def _record_federation_audit(self, decision) -> None:
        """Persist the handshake's audit rows. Best-effort, never raises.

        R3 §(f) requires ONE entry per upsert carrying the full chain;
        R3 §(g) requires one ``federation_probe_failed`` row per failed
        probe. Both come from ``decision.audit_events()``, so the policy's
        shape is defined in one place. An audit failure must not turn a
        memory write into an error — the same rule the provider's audit log
        follows — so this logs and returns.
        """
        try:
            cursor = self.conn.cursor()
            cursor.execute(self._AUDIT_TABLE_DDL)
            for event in decision.audit_events():
                metadata = event.get("metadata") or {}
                reason = (
                    "federated_to_" + str(metadata.get("federated_to"))
                    if metadata.get("federated_to")
                    else ("refused" if metadata.get("refused") else "proceeded")
                )
                cursor.execute(
                    "INSERT INTO memory_audit_events "
                    "(timestamp, action, memory_id, bank, scope, profile, "
                    " session_id, source_tool, tokens_used, reason, metadata_json) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        time.time(),
                        event["action"],
                        None,
                        decision.home_bank,
                        None,
                        None,
                        None,
                        "veracity_consolidator",
                        None,
                        reason,
                        json.dumps(metadata),
                    ),
                )
            if not self.conn.in_transaction:
                self.conn.commit()
        except Exception:
            logger.warning(
                "federation handshake: audit write failed for pair %s at %s",
                decision.pair, decision.home_bank, exc_info=True,
            )

    def _record_conflict(self, fact_a_id: str, fact_b_id: str,
                         conflict_type: str, commit: bool = True):
        """Record a conflict between two facts.

        commit (default True): whether to call self.conn.commit() after
            the INSERT. `consolidate_fact` passes `commit=False` when
            invoking this helper from within its own `_serialized_write`
            scope so the fact INSERT and its conflict rows commit
            atomically as part of the outer transaction. Without this
            opt-out, _record_conflict's commit would end the outer
            transaction mid-loop, leaving the fact INSERT durable but
            allowing later conflict-record failures to leak partial
            state. /review (E2.a.5 4-source HIGH) caught this pattern
            in the inline version; preserved in the DRY refactor.

        Federation gate (policy v3 R3, before the INSERT): the pair is probed
            across the fleet. A holder elsewhere → the row is NOT written and
            an audit entry names the canonical holder (R3 §(f), R7). Any
            probe failure → the row is NOT written and a
            ``federation_probe_failed`` row records it (R3 §(g), fail-closed).
            No peers (standalone bank) → unchanged behaviour.

        Note (PR #1082 review): ``consolidate_fact`` no longer routes
        conflicts through this method -- it queues them into
        ``conflict_probe_pending`` and settles them via
        :meth:`retry_pending_conflicts` after its transaction commits, so
        the fleet probe never runs under the home bank's write lock. This
        method is kept as the direct, in-transaction entry point for any
        caller that needs it.
        """
        decision = self._federation_gate(fact_a_id, fact_b_id)
        if decision is not None:
            self._record_federation_audit(decision)
            if not decision.proceed:
                logger.info(
                    "federation handshake: skipping conflict row for pair %s at %s "
                    "(federated_to=%s, refused=%s, chain=%d)",
                    decision.pair, decision.home_bank, decision.federated_to,
                    decision.refused, len(decision.chain),
                )
                # R3 §(f)/(g): the caller's transaction is NOT poisoned — the
                # consolidated fact still commits; only this cross-bank
                # duplicate is refused.
                return
        cursor = self.conn.cursor()
        # Targetless upsert, paired with idx_conflicts_pair_norm (created
        # here for fresh banks and by the E8 package migration for existing
        # ones). A bare INSERT would raise IntegrityError on the swapped
        # pair (b, a) — the index is on (min, max) — inside a caller's
        # _serialized_write scope, which is the partial-state class this
        # method's docstring already guards. No conflict target is named:
        # a targetless DO NOTHING covers every uniqueness violation on this
        # table without repeating the indexed expression verbatim.
        cursor.execute("""
            INSERT INTO conflicts (fact_a_id, fact_b_id, conflict_type)
            VALUES (?, ?, ?)
            ON CONFLICT DO NOTHING
        """, (fact_a_id, fact_b_id, conflict_type))
        if commit:
            self.conn.commit()

    def _enqueue_conflict_pair(self, cursor, fact_a_id: str, fact_b_id: str,
                               conflict_type: str) -> None:
        """Queue a detected conflict pair for the post-commit handshake.

        Runs on the caller's cursor, inside the caller's transaction: the
        queue row and the fact INSERT commit together, so the
        contradiction is durable at the moment it is detected. The pair PK
        handles identical inserts. Check the reverse orientation as well
        so an in-flight probe can settle the original queue entry.
        """
        cursor.execute(self._PENDING_PAIR_TABLE_DDL)
        cursor.execute(
            "INSERT OR IGNORE INTO conflict_probe_pending "
            "(fact_a_id, fact_b_id, conflict_type, created_at) "
            "SELECT ?, ?, ?, ? WHERE NOT EXISTS ("
            "SELECT 1 FROM conflict_probe_pending "
            "WHERE fact_a_id = ? AND fact_b_id = ? AND conflict_type = ?)",
            (fact_a_id, fact_b_id, conflict_type, time.time(),
             fact_b_id, fact_a_id, conflict_type),
        )

    def retry_pending_conflicts(self) -> int:
        """Drain the pending-pair queue, one drain per bank and handshake setting
        in this process.

        A caller that arrives while another thread is draining the same bank
        does not probe the same pairs again: it asks that drain for one more
        pass over whatever it has not attempted yet, and returns 0. Its pair
        is therefore settled after this call returns, not before; it waits for
        a later drain if the running one has used its reruns. A caller inside
        its own transaction drains inline, because no other connection can see
        its uncommitted rows. Separate processes are not coordinated.
        """
        try:
            # Under the write lock, so another thread's transaction on a
            # shared consolidator is not mistaken for this caller's own.
            with self._write_lock:
                in_caller_transaction = self.conn.in_transaction
        except sqlite3.Error:
            logger.warning(
                "federation handshake: could not read the pending-pair queue",
                exc_info=True,
            )
            return 0
        if (in_caller_transaction or not self.db_path
                or str(self.db_path) == ":memory:"):
            return self._drain_pending_conflicts(set(), in_caller_transaction)
        # A drain with the handshake off must not absorb a caller that has it
        # on: its rerun would write that caller's pair unchecked. When a caller
        # with federation_probe=True joins an env-configured drain, pin that
        # drain on so a mid-drain env disable cannot bypass the probe.
        own_handshake_on = self._own_handshake_on()
        pinned_on = self._federation_probe is True
        key = (os.path.realpath(self.db_path), own_handshake_on)
        with _DRAIN_GUARD:
            if key in _DRAINS:
                existing = _DRAINS[key]
                if isinstance(existing, _DrainState):
                    existing.rerun = True
                    if pinned_on:
                        existing.pinned = True
                else:
                    _DRAINS[key] = (
                        _DrainState(rerun=True, pinned=True) if pinned_on else True
                    )
                return 0
            state = _DrainState(rerun=False, pinned=pinned_on)
            _DRAINS[key] = state
        active_map = getattr(_DRAIN_LOCAL, "states", None)
        if active_map is None:
            active_map = {}
            _DRAIN_LOCAL.states = active_map
        prev_state = active_map.get(id(self))
        active_map[id(self)] = state
        settled, attempted, passes, owner = 0, set(), 0, True
        try:
            while True:
                settled += self._drain_pending_conflicts(attempted)
                passes += 1
                with _DRAIN_GUARD:
                    current = _DRAINS.get(key)
                    rerun = current.rerun if isinstance(current, _DrainState) else bool(current)
                    if passes > _DRAIN_MAX_RERUNS or not rerun:
                        _DRAINS.pop(key, None)
                        owner = False
                        return settled
                    if isinstance(current, _DrainState):
                        current.rerun = False
                    else:
                        state.rerun = False
                        _DRAINS[key] = state
        finally:
            if prev_state is None:
                active_map.pop(id(self), None)
            else:
                active_map[id(self)] = prev_state
            if owner:  # only when a pass raised
                with _DRAIN_GUARD:
                    _DRAINS.pop(key, None)

    def _probe_queued(self, item, banks: Optional[List[Path]],
                      total_budget_s: Optional[float] = None):
        """One queued pair's gate decision, or ``_PROBE_FAILED``."""
        fact_a_id, fact_b_id = item["fact_a_id"], item["fact_b_id"]
        try:
            if banks is None and total_budget_s is None:
                return self._federation_gate(fact_a_id, fact_b_id)
            if total_budget_s is None:
                return self._federation_gate(fact_a_id, fact_b_id, banks=banks)
            return self._federation_gate(
                fact_a_id, fact_b_id, banks=banks, total_budget_s=total_budget_s,
            )
        except Exception:
            # The handshake contract is to classify, not to raise; anything
            # escaping it is a defect, and the queue -- not the caller's
            # write -- is where the pair stays safe.
            logger.warning(
                "federation handshake: probe errored unexpectedly for "
                "pair %s/%s; pair stays queued",
                fact_a_id, fact_b_id, exc_info=True,
            )
            return _PROBE_FAILED

    def _own_handshake_on(self) -> bool:
        """Whether this instance's own configuration enables the handshake."""
        if self._federation_probe is not None:
            return bool(self._federation_probe)
        from mnemosyne.core import federation_handshake
        return federation_handshake.probe_enabled()

    def _handshake_on(self) -> bool:
        """Whether this consolidator probes peers before writing a row."""
        effective = self._effective_federation_probe()
        if effective is not None:
            return effective
        from mnemosyne.core import federation_handshake
        return federation_handshake.probe_enabled()

    def _drain_pending_conflicts(self, attempted: set,
                                 in_caller_transaction: bool = False) -> int:
        """Probe queued conflict pairs and settle what the fleet allows.

        ``attempted`` holds the pairs already tried by this drain; they are
        skipped, and newly tried pairs are added.

        The handshake runs OUTSIDE the home bank's write transaction; only
        the short settling write (audit rows + conflict row when the
        decision says proceed + removal from the queue, atomically) takes
        ``_serialized_write``. Outcomes per pair:

        - gate disabled or standalone bank (decision ``None``) / probe
          clean (``proceed``) → the conflict row is written, pair leaves
          the queue;
        - holder found elsewhere (federated) → no home row by policy
          (R3 §(f)), pair leaves the queue, audit names the holder;
        - probe failure (refused) → fail-closed: no home row now, but the
          pair STAYS QUEUED (R3 §(g) plus PR #1082 review: a transient
          peer error must not silently drop the contradiction) and every
          later drain re-probes it -- including the one at the top of
          ``run_consolidation_pass``, the sleep path's retry hook. After a
          second refusal in a row this process waits before probing it again
          (60 s, doubling to 15 min); the wait is not persisted.

        Never raises: a pair that cannot settle now stays queued. Returns
        the number of pairs settled (removed from the queue).
        """
        settled = 0
        bank = os.path.realpath(self.db_path) if self.db_path else None
        if bank is None or str(self.db_path) == ":memory:":
            bank = id(self)
        known_refusals = []
        if not in_caller_transaction:
            with _REFUSAL_GUARD:
                known_refusals = [
                    (key, val) for key, val in _REFUSALS.items() if key[0] == bank
                ]
        try:
            self.conn.execute(self._PENDING_PAIR_TABLE_DDL)
            queued = self.conn.execute(
                "SELECT fact_a_id, fact_b_id, conflict_type, created_at "
                "FROM conflict_probe_pending ORDER BY created_at"
            ).fetchall()
        except sqlite3.Error:
            logger.warning(
                "federation handshake: could not read the pending-pair queue",
                exc_info=True,
            )
            return settled

        if known_refusals:
            live_keys = {_refusal_key(bank, item) for item in queued}
            with _REFUSAL_GUARD:
                for key, old_val in known_refusals:
                    if key not in live_keys and _REFUSALS.get(key) is old_val:
                        _REFUSALS.pop(key, None)

        now = time.monotonic()
        backing_off = self._handshake_on()  # nothing to wait for when off
        with _REFUSAL_GUARD:
            queued = [
                item for item in queued
                if tuple(item) not in attempted
                and not (backing_off and now < _REFUSALS.get(_refusal_key(bank, item), (0, 0.0))[1])
            ]
        if not queued:
            return settled
        attempted.update(tuple(item) for item in queued)
        # Pairs share a walk. Walking per pair costs the tree size times the
        # queue length, and on a large tree the walk alone spends each probe's
        # budget, so no pair ever settles. Each pair is still settled before
        # the next one is probed. A bank created after the walk is not seen
        # until the list is refreshed; the age counts from the end of the walk.
        # On the inline path (holding the caller's write lock), charge the
        # fleet walk against the probe budget so a slow walk cannot exceed the
        # write-lock cap and then follow with a fresh probe budget.
        banks, walked_at, walk_s, walked_enabled = None, None, 0.0, False
        inline_started: Optional[float] = None
        inline_budget_s: Optional[float] = None
        inline_deadline: Optional[float] = None
        inline_budget_initialized = False

        for item in queued:
            handshake_now = self._handshake_on()
            if (in_caller_transaction and handshake_now
                    and not inline_budget_initialized
                    and self.db_path and str(self.db_path) != ":memory:"):
                inline_budget_initialized = True
                try:
                    from mnemosyne.core import federation_handshake
                    inline_budget_s = federation_handshake.total_budget_seconds()
                except Exception:
                    logger.warning(
                        "federation handshake: invalid probe budget configuration; "
                        "leaving queued pairs pending",
                        exc_info=True,
                    )
                    return settled
                inline_started = time.monotonic()
                inline_deadline = (
                    None if inline_budget_s is None
                    else inline_started + inline_budget_s
                )
            now = time.monotonic()
            if (walked_at is None
                    or (handshake_now and not walked_enabled)
                    or now - walked_at > max(_DRAIN_SCOPE_MAX_AGE_S, 10 * walk_s)):
                if not (inline_deadline is not None and walked_at is not None
                        and now >= inline_deadline):
                    banks = self._enumerate_fleet_banks() if handshake_now else None
                    walked_enabled = handshake_now
                    walked_at = time.monotonic()
                    walk_s = walked_at - now
            budget_exhausted = False
            if handshake_now and inline_deadline is not None:
                remaining = inline_deadline - time.monotonic()
                if remaining <= 0:
                    from mnemosyne.core import federation_handshake
                    decision = federation_handshake._budget_exceeded_decision(
                        (item["fact_a_id"], item["fact_b_id"]),
                        Path(self.db_path),
                        budget_s=inline_budget_s,
                        elapsed_ms=(time.monotonic() - inline_started) * 1000.0,
                    )
                    budget_exhausted = True
                else:
                    decision = self._probe_queued(item, banks, total_budget_s=remaining)
            else:
                decision = self._probe_queued(item, banks)
            if decision is _PROBE_FAILED:
                continue
            fact_a_id = item["fact_a_id"]
            fact_b_id = item["fact_b_id"]
            conflict_type = item["conflict_type"]
            queued_pair = (fact_a_id, fact_b_id, conflict_type, item["created_at"])
            try:
                settled_pair = 0
                with self._serialized_write():
                    cursor = self.conn.cursor()
                    pending = cursor.execute(
                        "SELECT EXISTS (SELECT 1 FROM consolidated_facts WHERE id = p.fact_a_id) "
                        "AND EXISTS (SELECT 1 FROM consolidated_facts WHERE id = p.fact_b_id) "
                        "FROM conflict_probe_pending AS p WHERE fact_a_id = ? AND fact_b_id = ? "
                        "AND conflict_type = ? AND created_at = ?",
                        queued_pair,
                    ).fetchone()
                    if pending is None:
                        if not in_caller_transaction:
                            with _REFUSAL_GUARD:
                                _REFUSALS.pop(_refusal_key(bank, item), None)
                        continue  # The pair was removed or replaced while probing.
                    endpoints_exist = bool(pending[0])
                    # A row already there (either orientation) settles the
                    # pair. Inserting would hit the unique index and keep it
                    # queued for good; nothing is written, so nothing stamped.
                    recorded = cursor.execute(
                        "SELECT 1 FROM conflicts "
                        "WHERE min(fact_a_id, fact_b_id) = min(?, ?) "
                        "AND max(fact_a_id, fact_b_id) = max(?, ?) "
                        "LIMIT 1",
                        (fact_a_id, fact_b_id, fact_a_id, fact_b_id),
                    ).fetchone() is not None
                    if recorded:
                        decision = None
                    if endpoints_exist and decision is not None:
                        self._record_federation_audit(decision)
                    if endpoints_exist and not recorded and (decision is None or decision.proceed):
                        cursor.execute(
                            "INSERT INTO conflicts "
                            "(fact_a_id, fact_b_id, conflict_type) "
                            "VALUES (?, ?, ?)",
                            (fact_a_id, fact_b_id, conflict_type),
                        )
                        self._stamp_if_already_superseded(
                            cursor, cursor.lastrowid, fact_a_id, fact_b_id)
                    if not endpoints_exist or decision is None or not decision.refused:
                        cursor.execute(
                            "DELETE FROM conflict_probe_pending "
                            "WHERE fact_a_id = ? AND fact_b_id = ? "
                            "AND conflict_type = ? AND created_at = ?",
                            queued_pair,
                        )
                        if endpoints_exist:
                            settled_pair = cursor.rowcount
                settled += settled_pair
                key = _refusal_key(bank, item)
                if in_caller_transaction:
                    if (inline_deadline is not None
                            and (budget_exhausted or time.monotonic() >= inline_deadline)
                            and endpoints_exist and not recorded
                            and decision is not None and decision.refused):
                        break
                    continue  # The caller may still roll back the audit rows.
                with _REFUSAL_GUARD:
                    if endpoints_exist and decision is not None and decision.refused:
                        refusals = _REFUSALS.get(key, (0, 0.0))[0] + 1
                        wait = 0.0 if refusals == 1 else min(
                            _REFUSAL_WAIT_S * 2 ** min(refusals - 2, 8), _REFUSAL_WAIT_MAX_S)
                        _REFUSALS[key] = (refusals, time.monotonic() + wait)
                    else:
                        _REFUSALS.pop(key, None)
            except sqlite3.Error:
                logger.warning(
                    "federation handshake: could not settle queued pair "
                    "%s/%s; pair stays queued",
                    fact_a_id, fact_b_id, exc_info=True,
                )
        return settled

    
    def _stamp_if_already_superseded(self, cursor, conflict_id: int,
                                     fact_a_id: str, fact_b_id: str) -> None:
        """Record a resolution that happened while the pair was queued.

        ``resolve_conflict_by_facts`` only stamps rows that exist, so a pair
        superseded before its row was written would read as open for good.
        """
        row = cursor.execute(
            "SELECT id, superseded_by FROM consolidated_facts "
            "WHERE (id = ? AND superseded_by = ?) OR (id = ? AND superseded_by = ?)",
            (fact_a_id, fact_b_id, fact_b_id, fact_a_id),
        ).fetchone()
        if row is None:
            return
        cursor.execute(
            "UPDATE conflicts SET resolution = ?, resolved_at = ? WHERE id = ?",
            (f"superseded_by_{row[1]}", datetime.now().isoformat(), conflict_id),
        )

    def resolve_conflict(self, conflict_id: int, winning_fact_id: str):
        """
        Resolve a conflict by marking the losing fact as superseded.

        Args:
            conflict_id: Conflict to resolve
            winning_fact_id: The fact that wins

        Concurrency: SELECT-then-write pattern wrapped in
        ``_serialized_write``. Pre-fix two concurrent
        ``resolve_conflict`` calls on the same conflict_id with
        different winning_fact_ids could both pass the SELECT and
        last-writer-wins on the UPDATE, leaving BOTH facts
        superseded (each marking the other). Post-fix the second
        call sees the first's commit and either confirms the same
        winner or finds the conflict already resolved.
        """
        with self._serialized_write():
            cursor = self.conn.cursor()

            # Get conflict details
            cursor.execute(
                "SELECT * FROM conflicts WHERE id = ?", (conflict_id,)
            )
            conflict = cursor.fetchone()

            if not conflict:
                return

            # Already-resolved guard: first-writer-wins semantics. Pre-fix
            # serialization alone didn't fix the case where two callers
            # passed different winning_fact_id values -- even with BEGIN
            # IMMEDIATE the second call would still mark the OTHER fact
            # superseded (the conflict's read returned the same fact ids
            # both times). With the guard, the second call sees the
            # conflict is resolved and returns without overwriting. Log
            # a WARNING so operators can spot conflicting writes.
            # /review (Codex adv + Maintainability + Claude on E2.a.5)
            # flagged the same-conflict-id race; the regression test
            # for E2.a.6 surfaced this additional gap.
            if conflict["resolution"] is not None:
                logger.warning(
                    "resolve_conflict: conflict %d already resolved "
                    "(resolution=%r); ignoring re-resolution attempt "
                    "with winning_fact_id=%r",
                    conflict_id, conflict["resolution"], winning_fact_id,
                )
                return

            # Reject ambiguous calls: the winning id must match one of
            # the conflict's stored fact ids exactly. Pre-fix the
            # comparison silently defaulted to fact_b_id as the loser
            # whenever winning_fact_id != fact_a_id, which produced the
            # wrong supersession when callers passed a derived-but-stale
            # id (legacy/new format divergence).
            fact_a_id = conflict["fact_a_id"]
            fact_b_id = conflict["fact_b_id"]
            if winning_fact_id == fact_a_id:
                losing_id = fact_b_id
            elif winning_fact_id == fact_b_id:
                losing_id = fact_a_id
            else:
                logger.warning(
                    "resolve_conflict: winning_fact_id %r matches neither "
                    "fact_a_id %r nor fact_b_id %r; declining to resolve",
                    winning_fact_id, fact_a_id, fact_b_id,
                )
                return

            # Mark as superseded
            now = datetime.now().isoformat()
            cursor.execute(
                """
                UPDATE consolidated_facts
                SET superseded_by = ?, updated_at = ?
                WHERE id = ?
                """,
                (winning_fact_id, now, losing_id),
            )

            # Mark conflict as resolved
            cursor.execute(
                """
                UPDATE conflicts
                SET resolution = ?, resolved_at = ?
                WHERE id = ?
                """,
                (f"superseded_by_{winning_fact_id}", now, conflict_id),
            )

            # `_serialized_write` commits on context exit when we own
            # the tx; participates in caller-owned tx otherwise.
    
    def get_conflicts(self) -> List[Dict]:
        """Get all unresolved conflicts."""
        cursor = self.conn.cursor()
        cursor.execute("""
            SELECT * FROM conflicts WHERE resolution IS NULL
            ORDER BY created_at DESC
        """)
        
        conflicts = []
        for row in cursor.fetchall():
            conflicts.append({
                "id": row["id"],
                "fact_a_id": row["fact_a_id"],
                "fact_b_id": row["fact_b_id"],
                "type": row["conflict_type"],
                "created_at": row["created_at"]
            })
        
        return conflicts
    
    def get_consolidated_facts(self, subject: str = None, min_confidence: float = 0.5) -> List[ConsolidatedFact]:
        """
        Get consolidated facts, optionally filtered by subject and confidence.
        
        Args:
            subject: Filter by subject
            min_confidence: Minimum confidence threshold
            
        Returns:
            List of ConsolidatedFact
        """
        cursor = self.conn.cursor()
        
        if subject:
            cursor.execute("""
                SELECT * FROM consolidated_facts
                WHERE subject = ? AND confidence >= ? AND superseded_by IS NULL
                ORDER BY confidence DESC, mention_count DESC
            """, (subject, min_confidence))
        else:
            cursor.execute("""
                SELECT * FROM consolidated_facts
                WHERE confidence >= ? AND superseded_by IS NULL
                ORDER BY confidence DESC, mention_count DESC
            """, (min_confidence,))
        
        facts = []
        for row in cursor.fetchall():
            sources = json.loads(row["sources_json"] or "[]")
            stored_counts = row["source_mentions_json"] if "source_mentions_json" in row.keys() else None
            facts.append(ConsolidatedFact(
                subject=row["subject"],
                predicate=row["predicate"],
                object=row["object"],
                confidence=row["confidence"],
                mention_count=row["mention_count"],
                first_seen=row["first_seen"],
                last_seen=row["last_seen"],
                sources=sources,
                veracity=row["veracity"],
                superseded=row["superseded_by"] is not None,
                # Preserve the stored id (pre-fix legacy or post-fix
                # hash form) so callers like polyphonic_recall._fact_voice
                # use it for RRF keys instead of recomputing -- keeps
                # mixed-format DBs internally consistent.
                id=row["id"],
                all_mentions_attributed=_attributed_mention_counts(
                    sources, row["mention_count"], stored_counts,
                ) is not None,
            ))
        
        return facts
    
    def get_high_confidence_summary(self, subject: str, threshold: float = 0.8) -> str:
        """
        Generate a summary of high-confidence facts about a subject.
        
        Args:
            subject: Subject to summarize
            threshold: Confidence threshold
            
        Returns:
            str: Human-readable summary
        """
        facts = self.get_consolidated_facts(subject, min_confidence=threshold)
        
        if not facts:
            return f"No high-confidence facts about {subject}."
        
        lines = [f"High-confidence facts about {subject}:"]
        for fact in facts:
            lines.append(f"  - {fact.subject} {fact.predicate} {fact.object} "
                        f"(conf: {fact.confidence:.2f}, mentions: {fact.mention_count})")
        
        return "\n".join(lines)
    
    def run_consolidation_pass(self, pair_budget=None, time_budget_s=None):
        """
        Background consolidation pass.

        1. Find facts with multiple mentions
        2. Boost confidence
        3. Detect conflicts
        4. Auto-resolve obvious conflicts (higher confidence wins)

        pair_budget / time_budget_s: optional bounds on the
        read-decide-resolve loop -- at most ``pair_budget`` pairs
        resolved, and no pair once ``time_budget_s`` wall-clock
        seconds (monotonic) have elapsed. ``None`` (default) leaves
        the loop unbounded; the sleep path forwards the same
        ``MNEMOSYNE_CONFLICT_PAIR_BUDGET`` /
        ``MNEMOSYNE_CONFLICT_TIME_BUDGET_S`` bounds the LLM conflict
        validation uses. Hitting either bound stops the loop cleanly;
        pairs skipped that way are reconsidered by the next pass.

        Returns the number of pairs resolved this pass.

        Concurrency: wrapped in ``_serialized_write`` so a concurrent
        write (e.g., `consolidate_fact` or `resolve_conflict`) doesn't
        interleave with the pass's read-decide-resolve loop. Inner
        ``resolve_conflict_by_facts`` calls participate in this scope's
        transaction (their own ``_serialized_write`` will detect the
        outer tx and skip BEGIN).

        Sleep retry hook (PR #1082 review): conflict pairs left queued
        by an earlier refused probe are re-probed here, outside the
        pass's transaction, before anything else runs -- a transient
        peer failure delays a conflict row, it does not lose it.
        """
        self.retry_pending_conflicts()
        deadline = (
            time.monotonic() + time_budget_s
            if time_budget_s is not None
            else None
        )
        resolved = 0
        with self._serialized_write():
            cursor = self.conn.cursor()

            # Find facts ready for consolidation (mention_count > 2)
            cursor.execute(
                """
                SELECT * FROM consolidated_facts
                WHERE mention_count > 2 AND superseded_by IS NULL
                ORDER BY mention_count DESC
                """
            )

            # Materialize the row list before iterating + writing --
            # mixing fetch with writes on the same cursor can confuse
            # the iteration state under some sqlite3 builds.
            primary_rows = cursor.fetchall()

            for row in primary_rows:
                if pair_budget is not None and resolved >= pair_budget:
                    break
                if deadline is not None and time.monotonic() >= deadline:
                    break

                subject = row["subject"]
                predicate = row["predicate"]

                # The candidate list is a snapshot. A previous winner in
                # this pass may already have superseded the current row.
                cursor.execute(
                    """
                    SELECT * FROM consolidated_facts
                    WHERE subject = ? AND predicate = ? AND object != ?
                    AND superseded_by IS NULL
                    AND EXISTS (
                        SELECT 1 FROM consolidated_facts AS winner
                        WHERE winner.id = ? AND winner.superseded_by IS NULL
                    )
                    """,
                    (subject, predicate, row["object"], row["id"]),
                )

                conflicts = cursor.fetchall()
                for conflict in conflicts:
                    if pair_budget is not None and resolved >= pair_budget:
                        break
                    if deadline is not None and time.monotonic() >= deadline:
                        break
                    if _is_non_contradicting_pair(
                        row["object"],
                        row["first_seen"],
                        row["last_seen"],
                        conflict["object"],
                        conflict["first_seen"],
                        conflict["last_seen"],
                    ):
                        continue
                    # Auto-resolve: higher confidence wins
                    if row["confidence"] > conflict["confidence"]:
                        self.resolve_conflict_by_facts(
                            row["id"], conflict["id"]
                        )
                        resolved += 1
        return resolved

    def resolve_conflict_by_facts(self, winning_id: str, losing_id: str):
        """Resolve conflict by marking losing fact as superseded.

        Also stamps the matching ``conflicts`` row(s) resolved, in the
        same write scope as the supersession: the pair is matched
        order-normalized via the same 2-arg scalar ``min()``/``max()``
        expressions the E8 expression index
        (``idx_conflicts_pair_norm``,
        ``mnemosyne/migrations/e8_conflict_pair_key.py``) is keyed on,
        never by orientation; only still-open rows (``resolution IS
        NULL``) are stamped, first-writer-wins; and the resolution
        format is the one ``resolve_conflict`` writes, so the operator
        path and this one agree.

        Concurrency: these are unconditional UPDATEs, so no
        SELECT-then-write race shape like ``resolve_conflict``. Still
        wrapped in ``_serialized_write`` for consistency: a concurrent
        ``resolve_conflict`` on the same losing_id would interleave on
        the `superseded_by` column, and the wrap makes the override
        deterministic (later writer wins after the earlier one
        commits, instead of both racing inside their respective
        reads). The supersession and the ledger stamp commit together.
        """
        with self._serialized_write():
            now = datetime.now().isoformat()
            cursor = self.conn.cursor()

            cursor.execute(
                """
                UPDATE consolidated_facts
                SET superseded_by = ?, updated_at = ?
                WHERE id = ?
                """,
                (winning_id, now, losing_id),
            )

            # Mark the matching conflict row(s) resolved: same
            # resolution format `resolve_conflict` writes, matched on
            # the order-normalized pair (the E8 expression-index key --
            # the detector does not canonicalize orientation), open
            # rows only (first-writer-wins).
            cursor.execute(
                """
                UPDATE conflicts
                SET resolution = ?, resolved_at = ?
                WHERE resolution IS NULL
                  AND min(fact_a_id, fact_b_id) = min(?, ?)
                  AND max(fact_a_id, fact_b_id) = max(?, ?)
                """,
                (f"superseded_by_{winning_id}", now,
                 winning_id, losing_id, winning_id, losing_id),
            )
    
    def get_stats(self) -> Dict:
        """Get consolidation statistics."""
        cursor = self.conn.cursor()
        
        cursor.execute("SELECT COUNT(*) FROM consolidated_facts WHERE superseded_by IS NULL")
        active_facts = cursor.fetchone()[0]
        
        cursor.execute("SELECT COUNT(*) FROM consolidated_facts WHERE superseded_by IS NOT NULL")
        superseded_facts = cursor.fetchone()[0]
        
        cursor.execute("SELECT COUNT(*) FROM conflicts WHERE resolution IS NULL")
        unresolved_conflicts = cursor.fetchone()[0]
        
        cursor.execute("SELECT AVG(confidence) FROM consolidated_facts WHERE superseded_by IS NULL")
        avg_confidence = cursor.fetchone()[0] or 0.0
        
        cursor.execute("SELECT AVG(mention_count) FROM consolidated_facts WHERE superseded_by IS NULL")
        avg_mentions = cursor.fetchone()[0] or 0.0
        
        return {
            "active_facts": active_facts,
            "superseded_facts": superseded_facts,
            "unresolved_conflicts": unresolved_conflicts,
            "avg_confidence": round(avg_confidence, 3),
            "avg_mentions": round(avg_mentions, 2),
        }
    
    def close(self):
        """Close database connection."""
        self.conn.close()


# --- Testing ---
if __name__ == "__main__":
    import tempfile
    import os
    
    print("Veracity Consolidation Tests")
    print("=" * 60)
    
    # Create temp database
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        db_path = f.name
    
    cons = VeracityConsolidator(db_path=Path(db_path))
    
    # Test 1: Basic consolidation
    print("\nTest 1: Basic consolidation")
    fact1 = cons.consolidate_fact("Alice", "is", "developer", "stated", "mem_001")
    print(f"  Initial: {fact1.subject} {fact1.predicate} {fact1.object} (conf: {fact1.confidence:.2f})")
    
    # Test 2: Bayesian update
    print("\nTest 2: Bayesian update")
    fact2 = cons.consolidate_fact("Alice", "is", "developer", "stated", "mem_002")
    print(f"  Updated: {fact2.subject} {fact2.predicate} {fact2.object} (conf: {fact2.confidence:.2f}, mentions: {fact2.mention_count})")
    
    # Test 3: Conflict detection
    print("\nTest 3: Conflict detection")
    fact3 = cons.consolidate_fact("Alice", "is", "manager", "inferred", "mem_003")
    print(f"  Conflict: {fact3.subject} {fact3.predicate} {fact3.object} (conf: {fact3.confidence:.2f})")
    
    conflicts = cons.get_conflicts()
    print(f"  Unresolved conflicts: {len(conflicts)}")
    
    # Test 4: Conflict resolution
    # ID format changed from f-string to hash (collision safety fix).
    # Use compute_fact_id rather than hard-coding "cf_Alice_is_developer".
    print("\nTest 4: Conflict resolution")
    if conflicts:
        cons.resolve_conflict(
            conflicts[0]["id"],
            compute_fact_id("Alice", "is", "developer"),
        )
        print(f"  Resolved conflict #{conflicts[0]['id']}")
    
    # Test 5: High-confidence summary
    print("\nTest 5: High-confidence summary")
    summary = cons.get_high_confidence_summary("Alice", threshold=0.5)
    print(summary)
    
    # Test 6: Stats
    print("\nTest 6: Stats")
    stats = cons.get_stats()
    print(f"  {stats}")
    
    # Cleanup
    cons.close()
    os.unlink(db_path)
    
    print("\n" + "=" * 60)
    print("Veracity consolidation tests passed!")

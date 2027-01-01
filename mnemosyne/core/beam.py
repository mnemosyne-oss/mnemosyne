"""
Mnemosyne BEAM Architecture
============================
Bilevel Episodic-Associative Memory

Three SQLite tables:
- working_memory: hot, recent context (auto-injected into prompts)
- episodic_memory: long-term storage with native vector + FTS5 search
- scratchpad: temporary agent reasoning workspace

Native sqlite-vec for vector search.
FTS5 for full-text retrieval.
Hybrid ranking: 50% vector + 30% FTS rank + 20% importance.
"""

from __future__ import annotations

import contextlib
import itertools
import logging
import sqlite3
import sys
import bisect
import json
import hashlib
import threading
import time
import math
import operator
from dataclasses import dataclass, field
from functools import wraps

from mnemosyne.core._connection_gc import collect_connection_cycles
from mnemosyne.core.config import get_config, resolve_beam_runtime, peek, confirms_opt_in
from mnemosyne.core.connection_release import claim_connection, instance_connection
from mnemosyne.core.filters import _SYSTEM_DERIVED_WRITE_CAPABILITY
from mnemosyne.core.journal import journal_mode
from mnemosyne.core.llm_backends import beam_host_llm_config, read_host_llm_settings
from mnemosyne.core.recall_provenance import append_recall_provenance
from mnemosyne.core.sqlite_config import configure_busy_timeout

logger = logging.getLogger(__name__)

_EPISODIC_EMBEDDING_UNSET = object()
from datetime import date, datetime, timedelta, timezone
from typing import List, Dict, Optional, Any, Set, Union, Tuple, Callable, Sequence, FrozenSet, Collection
from pathlib import Path


def _snapshot_beam_host_llm(operation):
    @wraps(operation)
    def run(beam, *args, **kwargs):
        # A provider may bind the bank to a different home than the process.
        with beam_host_llm_config(getattr(beam, "_host_llm_hermes_home", None)):
            return operation(beam, *args, **kwargs)

    return run


def _recall_id_batches(conn, ids, reserved=0):
    """Yield distinct IDs within the live bind limit, reserving fixed parameters.

    Python 3.10 lacks Connection.getlimit; 999 is its conservative fallback.
    Keep updates disjoint so a repeated candidate earns recall credit once.
    """
    distinct = list(dict.fromkeys(ids))
    if not distinct:
        return
    getlimit = getattr(conn, "getlimit", None)
    limit = getlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER) if callable(getlimit) else 999
    size = min(900, limit - reserved)
    if size < 1:
        raise sqlite3.OperationalError("recall filters exhaust SQLite's variable limit")
    for start in range(0, len(distinct), size):
        yield distinct[start:start + size]


class _SleepClaimLost(Exception):
    """sleep() no longer owns the claim on rows it was about to summarize."""


# A claim older than this is a candidate for recovery. The age is only a
# trigger: the recovery itself hands the claim over with a compare-and-swap on
# the exact stamp it observed, and every claim holder re-checks that stamp at
# its summary-write and claim-clear boundaries, so a slow-but-alive holder
# loses ownership cleanly instead of racing the new one.
_ORPHAN_STALE_AFTER_S = 3600


def _orphan_cutoff() -> str:
    """Naive-UTC ISO cutoff: claims older than this may be recovered."""
    return (
        datetime.now(timezone.utc).replace(tzinfo=None)
        - timedelta(seconds=_ORPHAN_STALE_AFTER_S)
    ).isoformat()


_SUMMARY_SOURCE_IDS_KEY = "_mnemosyne_summary_source_ids_v1"


def _structured_summary_ids(metadata_json: Optional[str]) -> Tuple[str, ...]:
    """Read the explicit source list from a summary's metadata."""
    if not isinstance(metadata_json, str) or _SUMMARY_SOURCE_IDS_KEY not in metadata_json:
        return ()
    try:
        metadata = json.loads(metadata_json)
    except (ValueError, RecursionError):
        return ()
    ids = metadata.get(_SUMMARY_SOURCE_IDS_KEY) if isinstance(metadata, dict) else None
    if not isinstance(ids, list) or not all(isinstance(item, str) and item for item in ids):
        return ()
    return tuple(ids)


def _summary_source_ids(summary_of: Optional[str], metadata_json: Optional[str]) -> Tuple[str, ...]:
    """Read exact source IDs, falling back to historical CSV for recall."""
    return _structured_summary_ids(metadata_json) or tuple(
        token.strip() for token in (summary_of or "").split(",") if token.strip()
    )


def _structured_summary_has_source(
    metadata_json: Optional[str], source: str, sole: int,
) -> Optional[bool]:
    """Match a source for SQL, returning NULL when structured links are absent."""
    ids = _structured_summary_ids(metadata_json)
    if not ids:
        return None
    return all(item == source for item in ids) if sole else source in ids


def _claim_completed_sql(alias: str) -> str:
    """SQL predicate: a summary completed THIS claim of working row ``alias``.

    A summary that merely references the row id is not enough: a row can be
    summarized, refreshed by remember() (which clears both markers) and claimed
    again, leaving an older summary that names the same id. Completion evidence
    is a summary written at or after the current claim stamp. The contract is
    deliberately conservative and second-granular:

    - ``created_at`` is compared at second resolution, so a summary written in
      the same second as the claim counts as complete (the safe direction --
      never a second summary).
    - A summary with ``created_at`` NULL also counts as complete.

    Consequence: a row summarized and refreshed within the same second and then
    re-claimed, whose new claim is later interrupted, is not auto-recovered --
    the earlier same-second summary still names it, and a second summary is
    never written. Making completion evidence identify the claim (a claim id on
    the summary row) is the only fix and is out of scope here.
    """
    return (
        "EXISTS (SELECT 1 FROM episodic_memory em "
        f"WHERE COALESCE(CASE WHEN instr(em.metadata_json, '{_SUMMARY_SOURCE_IDS_KEY}') > 0 "
        f"THEN mnemosyne_summary_has_source(em.metadata_json, {alias}.id, 0) END, "
        f"instr(',' || COALESCE(em.summary_of, '') || ',', ',' || {alias}.id || ',') > 0) "
        "AND (em.created_at IS NULL "
        f"OR datetime(em.created_at) >= datetime({alias}.consolidation_claimed_at)))"
    )


# Exclude superseded rows and known expirations before batching. Legacy
# non-text or unparseable expiry values keep the existing consolidation path.
# Require a calendar date so bare Julian numbers and time-only strings do not
# count as expirations. Bind the selection time first and the orphan cutoff second.
_SLEEP_SOURCE_ACTIVE_SQL = (
    "superseded_by IS NULL "
    "AND (typeof(valid_until) <> 'text' "
    "OR date(substr(valid_until, 1, 10)) IS NOT substr(valid_until, 1, 10) "
    "OR COALESCE(julianday(valid_until) > julianday(?), 1))"
)
_SLEEP_ELIGIBLE_SQL = (
    f"{_SLEEP_SOURCE_ACTIVE_SQL} "
    "AND (consolidated_at IS NULL OR ("
    "consolidation_claimed_at IS NOT NULL AND consolidation_claimed_at < ? "
    f"AND NOT {_claim_completed_sql('working_memory')}))"
)


def _select_recall_rows_by_ids(conn, sql, ids, params=(), *, key="id"):
    """Load an IN lookup without dropping filters or truncating its candidates.

    SQL is internal and contains one {placeholders} slot. IDs precede the fixed
    filter parameters. Merge chunked results by the indexed identity so chunk
    boundaries do not introduce an arbitrary ordering for equal-score rows.
    Apply this order to single batches too: filter indexes may otherwise return
    insertion order, changing tie membership when the bind budget changes.
    """
    rows = []
    for chunk in _recall_id_batches(conn, ids, len(params)):
        placeholders = ",".join("?" * len(chunk))
        rows.extend(conn.execute(sql.format(placeholders=placeholders), (*chunk, *params)).fetchall())
    rows.sort(key=lambda row: row[key])
    return rows


class MemoryTransactionStateError(RuntimeError):
    """An event-emitting write cannot be ordered after its caller's commit."""


class MemoryIdConflictError(sqlite3.IntegrityError):
    """A new working-memory row cannot reuse an occupied ID."""


def _event_date_valid(value: str) -> bool:
    """True when value is a real calendar date in strict ASCII YYYY-MM-DD.

    Shape alone accepts 2026-02-31, and permissive parsers accept
    non-padded or non-ASCII forms that sort wrong under the lexicographic
    date filters — so validity is shape AND calendar. Single definition
    shared by the sanitizer (import), the public validator
    (consolidate_to_episodic) and the degrade path (sleep aggregation).
    """
    import re as _re
    import datetime as _dt
    if not _re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value):
        return False
    try:
        _dt.date.fromisoformat(value)
    except ValueError:
        return False
    return True


def _sanitize_import_event_date(value, precision):
    """Sanitize an imported event_date/precision pair. Invalid dates are
    sanitized to (None, 'unknown') + warning — the row survives, only the
    derived field is reset (consistent with the consolidation-side policy:
    the row's chronology is preserved even when the derived date is
    garbage)."""
    # JSON payloads can carry any type in this field (number, list, dict):
    # a non-string must degrade, not raise mid-import (post-commit).
    if isinstance(value, str):
        value = value.strip()
    else:
        if value is not None:
            logger.warning(
                "import_from_dict: event_date %r is not a string; "
                "sanitized to undated", value,
            )
        return None, "unknown"
    if not _event_date_valid(value):
        logger.warning(
            "import_from_dict: event_date %r is not a real calendar date "
            "(strict YYYY-MM-DD); sanitized to undated", value,
        )
        return None, "unknown"
    # Single source of truth: _EVENT_DATE_PRECISIONS is defined later in
    # the module; read at call time.
    if not isinstance(precision, str) or precision not in _EVENT_DATE_PRECISIONS:
        logger.warning(
            "import_from_dict: event_date_precision %r invalid; "
            "sanitized to 'unknown'", precision,
        )
        precision = "unknown"
    return value, precision or "unknown"


def _import_timestamp_ok(value) -> bool:
    """An imported row timestamp must place the row in time. None/blank/
    unparseable values would otherwise epoch-degrade into immediate trim
    candidates (round-4 probe: 1 valid + 1 None row -> 1 row after trim)."""
    if value is None:
        return False
    if not isinstance(value, str) or not value.strip():
        return False
    try:
        # _parse_iso_datetime_utc accepts the Z suffix on every supported
        # Python (bare fromisoformat rejects it before 3.11, quarantining
        # valid UTC stamps on 3.10). Defined later in the module; call-time
        # resolution.
        _parse_iso_datetime_utc(value.strip())
        return True
    except (ValueError, TypeError, OverflowError):
        # OverflowError: edge offsets (9999-12-31T00:01:00-23:59,
        # 0001-01-01T00:00:00+14:00) parse but overflow in astimezone —
        # quarantine them like any other unplaceable value.
        return False


# Typed memory classification (Phase 1 -- zero overhead, pattern-based)
try:
    from mnemosyne.core.typed_memory import classify_memory, MemoryType
except ImportError:
    classify_memory = None
    MemoryType = None

# Binary vector compression (Phase 2 -- Moorcheh ITS)
try:
    from mnemosyne.core.binary_vectors import (
        maximally_informative_binarization as _mib,
        hamming_distance as _hamming,
        EMBEDDING_DIM,
    )
except ImportError:
    _mib = None
    _hamming = None

# Episodic graph + veracity consolidation (Phases 3-4)
try:
    from mnemosyne.core.episodic_graph import EpisodicGraph, GraphEdge
except ImportError:
    EpisodicGraph = None
    GraphEdge = None

import re as _re

# ---------------------------------------------------------------------------
# CJK bigram tokenizer
# ---------------------------------------------------------------------------
# The default unicode61 FTS5 tokenizer keeps contiguous CJK text as a token,
# preventing substring word matches inside that run.  We register a
# pure-Python UDF so that Chinese text is indexed as unigrams AND bigrams,
# enabling both single-character and two-character (word-level) FTS5 MATCH.
#
# Rules:
#   • CJK Unified Ideographs (U+4E00-U+9FFF) and Extension A (U+3400-U+4DBF)
#     are emitted as unigram then, if the next character is also CJK, as a
#     bigram pair.  This covers the vast majority of Simplified/Traditional
#     Chinese without requiring any external dependency.
#   • Non-CJK runs are kept as-is using word-boundary splitting so that Latin,
#     digits, and other scripts are not altered (Cyrillic, accented Latin, etc.
#     are preserved by the catch-all buf flush).
#   • If the text contains no CJK characters the original text is returned
#     unchanged, making the function a no-op for pure-ASCII/Latin content.
# ---------------------------------------------------------------------------

def _cjk_bigram(text: str) -> str:
    """CJK-aware bigram tokenizer for FTS5.

    Returns a space-separated token string for use as FTS5 index content.
    Non-CJK runs are split on whitespace/punctuation boundaries; CJK
    characters emit unigrams and consecutive-CJK bigrams.
    """
    if not isinstance(text, str):
        return text
    result: list[str] = []
    buf = ''
    for i, c in enumerate(text):
        if '\u4e00' <= c <= '\u9fff' or '\u3400' <= c <= '\u4dbf':
            if buf:
                # Flush non-CJK buffer preserving all non-whitespace runs
                for tok in _re.split(r'\s+', buf):
                    if tok:
                        result.append(tok)
                buf = ''
            result.append(c)                          # unigram
            nxt = text[i + 1] if i + 1 < len(text) else ''
            if '\u4e00' <= nxt <= '\u9fff' or '\u3400' <= nxt <= '\u4dbf':
                result.append(c + nxt)                # bigram
        else:
            buf += c
    if buf:
        for tok in _re.split(r'\s+', buf):
            if tok:
                result.append(tok)
    return ' '.join(result) if result else text


def _register_cjk_bigram(conn: sqlite3.Connection) -> None:
    """Register cjk_bigram UDF on *conn* (idempotent — SQLite replaces on re-register)."""
    conn.create_function('cjk_bigram', 1, _cjk_bigram, deterministic=True)


def _migrate_cjk_fts(conn: sqlite3.Connection) -> None:
    """Atomically upgrade both FTS indexes and their writers, once per version.

    External-content FTS must be rebuilt explicitly with tokenized source text;
    FTS5's native rebuild would index raw content. A savepoint preserves an
    enclosing transaction and rolls back DDL, postings and marker on failure.
    All writers must be stopped before upgrading a database from an old runtime.
    """
    conn.execute("SAVEPOINT cjk_fts_upgrade")
    try:
        conn.execute("CREATE TABLE IF NOT EXISTS cjk_fts_schema (version INTEGER PRIMARY KEY)")
        version = conn.execute("SELECT MAX(version) FROM cjk_fts_schema").fetchone()[0]
        if version is not None and version != 1:
            raise RuntimeError(f"Unsupported CJK FTS schema version: {version}")
        if version is None:
            for name in ("em_ai", "em_ad", "em_au", "wm_ai", "wm_ad", "wm_au"):
                conn.execute(f"DROP TRIGGER IF EXISTS {name}")
            for sql in (
                """CREATE TRIGGER em_ai AFTER INSERT ON episodic_memory BEGIN
                    INSERT INTO fts_episodes(rowid, content) VALUES (new.rowid, cjk_bigram(new.content));
                END""",
                """CREATE TRIGGER em_ad AFTER DELETE ON episodic_memory BEGIN
                    INSERT INTO fts_episodes(fts_episodes, rowid, content)
                    VALUES ('delete', old.rowid, cjk_bigram(old.content));
                END""",
                """CREATE TRIGGER em_au AFTER UPDATE OF content ON episodic_memory
                WHEN old.content IS NOT new.content BEGIN
                    INSERT INTO fts_episodes(fts_episodes, rowid, content)
                    VALUES ('delete', old.rowid, cjk_bigram(old.content));
                    INSERT INTO fts_episodes(rowid, content) VALUES (new.rowid, cjk_bigram(new.content));
                END""",
                """CREATE TRIGGER wm_ai AFTER INSERT ON working_memory BEGIN
                    INSERT INTO fts_working(id, content) VALUES (new.id, cjk_bigram(new.content));
                END""",
                """CREATE TRIGGER wm_ad AFTER DELETE ON working_memory BEGIN
                    DELETE FROM fts_working WHERE id = old.id;
                END""",
                """CREATE TRIGGER wm_au AFTER UPDATE OF content ON working_memory
                WHEN old.content IS NOT new.content BEGIN
                    DELETE FROM fts_working WHERE id = old.id;
                    INSERT INTO fts_working(id, content) VALUES (new.id, cjk_bigram(new.content));
                END""",
            ):
                conn.execute(sql)
            conn.execute("INSERT INTO fts_episodes(fts_episodes) VALUES ('delete-all')")
            conn.execute("INSERT INTO fts_episodes(rowid, content) SELECT rowid, cjk_bigram(content) FROM episodic_memory")
            conn.execute("DELETE FROM fts_working")
            conn.execute("INSERT INTO fts_working(id, content) SELECT id, cjk_bigram(content) FROM working_memory")
            conn.execute("INSERT INTO cjk_fts_schema(version) VALUES (1)")
        conn.execute("RELEASE SAVEPOINT cjk_fts_upgrade")
    except BaseException:
        conn.execute("ROLLBACK TO SAVEPOINT cjk_fts_upgrade")
        conn.execute("RELEASE SAVEPOINT cjk_fts_upgrade")
        raise
try:
    from mnemosyne.core.veracity_consolidation import (
        ConflictRetrySweep,
        VeracityConsolidator,
        VERACITY_WEIGHTS,
        clamp_veracity,
        aggregate_veracity,
    )
    # Alias used below to construct STATED_WEIGHT et al. -- same dict as
    # the canonical VERACITY_WEIGHTS so changes propagate.
    _VW_DEFAULTS = VERACITY_WEIGHTS
except ImportError:
    ConflictRetrySweep = None
    VeracityConsolidator = None
    VERACITY_WEIGHTS = {}
    # Hardcoded backstop so degraded-import mode doesn't crash module
    # load when constructing STATED_WEIGHT et al. (C1 review fix).
    _VW_DEFAULTS = {
        "stated": 1.0,
        "inferred": 0.7,
        "tool": 0.5,
        "imported": 0.6,
        "unknown": 0.8,
    }

    # Surface degraded mode at import time so operators see ONE signal
    # in startup logs that the canonical helper isn't available. Without
    # this, the fallback silently clamps every bad label with no audit
    # trail across the run.
    logger.warning(
        "mnemosyne.core.veracity_consolidation unavailable; using fallback "
        "clamp_veracity. Non-canonical veracity labels will be clamped "
        "silently (no per-call WARNING). Operators should resolve the "
        "import to restore full audit logging."
    )

    def aggregate_veracity(source_veracities) -> str:
        """Fallback aggregator when veracity_consolidation is unavailable.
        Returns 'unknown' unconditionally so consolidation doesn't crash."""
        return "unknown"

    def clamp_veracity(raw, *, context: str = "veracity") -> str:
        """Fallback when veracity_consolidation is unavailable.
        Mirrors the canonical helper's API and clamps non-canonical
        labels to 'unknown'. Does NOT log per-call warnings -- the
        import-time warning above is the audit signal. Operators
        should fix the import to restore full observability.
        """
        if raw is None:
            return "unknown"
        norm = str(raw).strip().lower()
        if not norm:
            return "unknown"
        # Without the canonical allowlist available, fall back to the
        # known-safe set inline. Drift between this literal and the
        # canonical set is bounded by the fact that this branch
        # only fires when the import is broken.
        if norm in {"stated", "inferred", "tool", "imported", "unknown"}:
            return norm
        return "unknown"

# Enhanced recall modules (gated by MNEMOSYNE_ENHANCED_RECALL=1)
try:
    from mnemosyne.core.weibull import weibull_boost
except ImportError:
    weibull_boost = None
try:
    from mnemosyne.core.query_intent import classify_intent, adjust_weights
except ImportError:
    classify_intent = None
    adjust_weights = None
try:
    from mnemosyne.core.mmr import mmr_rerank
except ImportError:
    mmr_rerank = None
try:
    from mnemosyne.core.synonyms import expand_query, normalize_query
except ImportError:
    expand_query = None
    normalize_query = None
try:
    from mnemosyne.core.query_cache import QueryCache
except ImportError:
    QueryCache = None
try:
    from mnemosyne.core.temporal_parser import extract_temporal, parse_nl_date
except ImportError:
    extract_temporal = None
    parse_nl_date = None

# ------------------------------------------------------------------
# Trust tier derivation from ingestion source (plugin-first architecture)
# ------------------------------------------------------------------
TRUST_TIER_MAP = {
    "conversation": "STATED",       # Direct user input via agent
    "user":          "STATED",       # Explicit user action
    "cli":           "STATED",       # CLI direct user input
    "mcp":           "EXTERNAL_WRITE",  # External MCP tool calls
    "import":        "IMPORTED",     # Bulk import from file
    "mem0":          "IMPORTED",     # External service import
    "honcho_import": "IMPORTED",     # Honcho data migration
    "honcho_summary":"IMPORTED",     # Honcho auto-summary
    "consolidation": "DERIVED",      # System sleep/summarize output
    "sleep_consolidation": "DERIVED", # Sleep cycle output
    "regex":         "DERIVED",      # Automated regex extraction
    "extraction":    "DERIVED",      # LLM fact extraction
    "unknown":       "STATED",       # Unknown source, conservative default
}

def _source_to_trust_tier(source: str) -> str:
    """Map ingestion source to trust_tier for prompt-injection defense.

    Plugin-first design: callers describe WHAT they are (via `source`),
    Mnemosyne decides HOW to trust it (via trust_tier mapping). New
    ingestion paths only need to set `source` honestly — the mapping
    centralizes the trust policy.
    """
    if not source:
        return "STATED"
    # Direct match first
    if source in TRUST_TIER_MAP:
        return TRUST_TIER_MAP[source]
    # Heuristic fallback: any source containing 'import' → IMPORTED
    if "import" in source.lower():
        return "IMPORTED"
    # Any source containing 'mcp' → EXTERNAL_WRITE
    if "mcp" in source.lower():
        return "EXTERNAL_WRITE"
    # Conservative default: treat as direct user input
    return "STATED"


def _clamp_memory_type(value: Optional[str]) -> Optional[str]:
    """Validate an explicit memory_type label, or return None.

    None passes through, which is the signal to fall back to the content
    classifier. An unrecognized label also returns None, with a WARNING: a
    typo should degrade to classification, not strip the type off the row.

    Mirrors the posture of clamp_veracity -- validate at the lowest public
    ingest path rather than trusting callers, since the value reaches a
    column that recall filters on.
    """
    if value is None:
        return None
    if MemoryType is None:  # typed_memory unavailable; nothing to validate against
        return None
    candidate = str(value).strip().lower()
    if candidate in {m.value for m in MemoryType}:
        return candidate
    logger.warning(
        "remember: unknown memory_type %r; falling back to the classifier", value
    )
    return None


try:
    import numpy as np
except ImportError:
    np = None

from mnemosyne.core import embeddings as _embeddings
from mnemosyne.core import plugins as _plugins

# sqlite-vec optional dependency
try:
    import sqlite_vec
    _SQLITE_VEC_AVAILABLE = True
except Exception:
    _SQLITE_VEC_AVAILABLE = False
    sqlite_vec = None

import os
import re

_VERSION_STRING_RE = re.compile(
    r'([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)*)\s+v?(\d+\.\d+(?:\.\d+)?)'
)

_EN_REQUIREMENT_START = r"(?:needs? to|required to)\b"
# Negation can wrap once within a paragraph, including CRLF and indentation.
_EN_REQUIREMENT_SPACE = r"(?:[^\S\r\n]*(?:\r\n?|\n)[^\S\r\n]*|[^\S\r\n]+)"
_EN_NEVER = rf"never(?:{_EN_REQUIREMENT_SPACE}ever)*"
_EN_NON_REQUIREMENT_PREFIX_RE = re.compile(
    rf"\b(?:no|not|(?:do|does|did|are|is|was|were)n['’]t"
    rf"|(?:won['’]t|no{_EN_REQUIREMENT_SPACE}longer|{_EN_NEVER})"
    rf"(?:{_EN_REQUIREMENT_SPACE}be(?={_EN_REQUIREMENT_SPACE}required to\b))?)"
    rf"{_EN_REQUIREMENT_SPACE}(?={_EN_REQUIREMENT_START})",
    re.IGNORECASE,
)
_EN_NEVER_REQUIRED_RE = re.compile(
    rf"{_EN_NEVER}{_EN_REQUIREMENT_SPACE}(?:have|need|be{_EN_REQUIREMENT_SPACE}required){_EN_REQUIREMENT_SPACE}to\b",
    re.IGNORECASE,
)
_EN_REQUIREMENT_SUBJECT = (
    r"(?:(?:i|you|we|they|he|she|it|one)\s+)?"
    r"(?:(?:am|are|is|was|were)\s+(?=required to\b))?"
)
_EN_COORDINATED_REQUIREMENT_RE = re.compile(
    # "And always" can still be part of the negated obligation.
    rf"\b(?:and|but|yet)\s+{_EN_REQUIREMENT_SUBJECT}(?=must\b|{_EN_REQUIREMENT_START})"
    r"|\b(?:but|yet)\s+(?=always\b|never\b)"
    r"|\b(?:but|yet)\s+(?:(?:i|you|we|they|he|she|it|one)\s+)?(?=should\s+(?:always|never)\b)"
    # After "and" only an explicit subject starts a new clause.
    r"|\band\s+(?:i|you|we|they|he|she|it|one)\s+(?=should\s+(?:always|never)\b)"
    rf"|\b(?:but|yet)\s+(?:the|a|an|our|your|their)\s+(?:(?!(?:never|not)\b)[\w-]+\s+){{1,3}}?"
    rf"(?=must\b|{_EN_REQUIREMENT_START})"
    # A capitalized name, but not one that negates the obligation itself.
    r"|\b(?:but|yet)\s+(?!(?:no|nobody|none|neither|nothing|not|never)\b)"
    r"(?-i:[A-Z][\w'’-]*(?:\s+(?!(?i:never|not)\b)[A-Z][\w'’-]*){0,2})\s+"
    r"(?:(?:am|are|is|was|were)\s+(?=required to\b))?"
    rf"(?=must\b|{_EN_REQUIREMENT_START})",
    re.IGNORECASE,
)
_EN_QUOTE_ENDS = {'"': '"', "'": "'", "“": "”", "‘": "’"}
_EN_QUOTE_RE = re.compile(r"""["'“”‘’]""")
_EN_DECADE_RE = re.compile(r"[0-9]{2}s\b", re.IGNORECASE)
_EN_EM_ELISION_RE = re.compile(r"em\b", re.IGNORECASE)
# These attributions can introduce a capitalized hesitation. A lowercase
# pronoun can also be the object of the verb, as in "we whispered 'em quietly".
_EN_EM_SPEECH_TAG_RE = re.compile(
    r"\b(?:whispered|murmured|muttered|mumbled|sighed|remarked|answered|responded)"
    r"(?:[^\S\r\n]+[a-z]+ly)?[,:]?\s*\Z",
    re.IGNORECASE,
)
_EN_QUOTE_INTRO_RE = re.compile(
    r"(?:^|[,:;(\]]|(?P<speech>\b(?:said|wrote|asked|replied|added|quoted|read|shouted)[,:]?))\s*\Z",
    re.IGNORECASE,
)
_EN_AFTER_QUOTE_CLAUSE_RE = re.compile(
    r"[^\S\r\n]+(?:and|but|or|yet|then)\s+(?:i|you|we|they|he|she|it)\b",
    re.IGNORECASE,
)
_EN_AFTER_QUOTE_ATTRIBUTION_RE = re.compile(
    r"[^\S\r\n]+(?:before|after|while)\s+[a-z]+ing\b",
    re.IGNORECASE,
)
_EN_MEASUREMENT_MARK_RE = re.compile(
    r"""(?:['’][^\S\r\n]*[0-9]|["'”’][^\S\r\n]*"""
    r"(?:long(?![^\S\r\n]+ago\b)|wide|tall|high|deep|across|away)\b)",
    re.IGNORECASE,
)
_EN_QUOTED_NUMBER_RE = re.compile(r"[^\S\r\n]*[+-]?\d+(?:[.,]\d+)*[^\S\r\n]*")
_EN_NAME_POSSESSIVE_RE = re.compile(
    r"(?i:\b(?:is|was|are|were|be))\s+[A-Z][\w-]*[sS]\Z",
)


def _english_instruction_matches(pattern: re.Pattern[str], content: str):
    """Skip non-obligations and resume at a coordinated requirement."""
    negated_starts = {m.end() for m in _EN_NON_REQUIREMENT_PREFIX_RE.finditer(content)}
    pos = 0
    while match := pattern.search(content, pos):
        pos = match.end()
        # The match stops at a line break, but "to" may follow on the next line.
        if match.start() not in negated_starts and not _EN_NEVER_REQUIRED_RE.match(
            content, match.start()
        ):
            yield match
            continue
        # A greedy match may include a new obligation in the same sentence.
        following = _EN_COORDINATED_REQUIREMENT_RE.search(content, match.start(), pos)
        if following:
            pos = following.end()


def _english_quote_spans(content: str):
    """Pair quote delimiters in one forward scan, keeping outer spans."""
    pending: dict[str, list[int]] = {end: [] for end in _EN_QUOTE_ENDS.values()}
    decade_openings: dict[str, int] = {}
    # Decade openers set aside for a newer quote, in case they close after all.
    displaced_decades: dict[str, int] = {}
    ends_by_start: dict[int, int | None] = {}
    possible_closes: dict[str, tuple[int, int]] = {}
    previous_opening: tuple[str, int] | None = None

    def introduction_at(start: int) -> re.Match[str] | None:
        return _EN_QUOTE_INTRO_RE.search(content, max(0, start - 64), start)

    def may_be_closer(opening: int) -> bool:
        """A straight mark after a sentence end that no word follows."""
        after = content[opening + 1:opening + 2]
        return (
            content[opening] == "'" and content[opening - 1] in ".!?…"
            and (not after or after.isspace() or after in ")]},;:—–-…\"”")
        )

    def close(delimiter: str, end: int) -> None:
        decade = decade_openings.pop(delimiter, None)
        if decade is not None:
            ends_by_start[decade] = end
        for opening in pending[delimiter]:
            ends_by_start[opening] = end
        pending[delimiter].clear()
        possible_closes.pop(delimiter, None)

    for token in _EN_QUOTE_RE.finditer(content):
        delimiter = token.group()
        start, end = token.span()
        preceding_opening = previous_opening
        previous_opening = None
        after = content[end:end + 1]
        before = content[max(0, start - 1):start]
        after_word = after.isalnum() or after == "_"
        closing = _EN_QUOTE_ENDS.get(delimiter)
        if delimiter in "\"'" and (before.isalnum() or before == "_"):
            closing = None
        if before.isdecimal() and _EN_MEASUREMENT_MARK_RE.match(content, start):
            # Keep feet and inch marks inside the surrounding quote. An
            # adjacent opener around just the number establishes its own quote.
            if not (
                preceding_opening is not None
                and preceding_opening[0] == delimiter
                and _EN_QUOTED_NUMBER_RE.fullmatch(content, preceding_opening[1], start)
            ):
                # An inch-like mark can also end a quoted phrase. Keep it as
                # a fallback for an opener with text or an introduction.
                if delimiter in '"”' and pending[delimiter]:
                    opening = pending[delimiter][0]
                    if not content[opening + 1].isspace() or introduction_at(opening):
                        possible_closes.setdefault(delimiter, (0, end))
                continue
        # An introduced decade abbreviation is only a tentative quote opener.
        starts_decade = delimiter in "'‘" and _EN_DECADE_RE.match(content, end) is not None
        if starts_decade and not introduction_at(start):
            continue
        if delimiter in "'‘" and _EN_EM_ELISION_RE.match(content, end):
            # An unintroduced 'em is an elision, not the start of quoted speech.
            intro = introduction_at(start)
            introduces_speech = intro is not None and intro["speech"] is not None
            if not introduces_speech and not (
                content.startswith("Em", end)
                and (
                    (intro is not None and intro[0].startswith(":"))
                    or _EN_EM_SPEECH_TAG_RE.search(content, max(0, start - 64), start)
                )
            ):
                continue
        starts_clause = (
            delimiter in "'’" and after.isspace()
            and _EN_AFTER_QUOTE_CLAUSE_RE.match(content, end) is not None
        )
        # A new opening ends the search for a clearer close of the old quote.
        if (closing in possible_closes or closing in decade_openings) and (
            delimiter in "‘“"
            or after_word
            or (
                (delimiter == '"' or closing in decade_openings) and after and not after.isspace()
                and (intro := introduction_at(start)) is not None and intro["speech"]
            )
        ):
            if closing in possible_closes:
                close(closing, possible_closes[closing][1])
            else:
                # The earlier decade mark belongs to the surrounding prose,
                # unless a closing mark is later left over for it.
                displaced_decades[closing] = decade_openings.pop(closing)
        if (
            delimiter in displaced_decades and delimiter not in decade_openings
            # A straight closer is also held as a tentative opener; only a
            # real opener may claim this mark first.
            and all(may_be_closer(opening) for opening in pending.get(delimiter, ()))
            and before and before in ".!?…" and not after_word
        ):
            ends_by_start[displaced_decades.pop(delimiter)] = end
            continue
        if pending.get(delimiter) or delimiter in decade_openings:
            if delimiter not in "'’":
                close(delimiter, end)
            elif not after_word:
                # The apostrophe after a word ending in s can mark possession.
                if before.lower() == "s":
                    ends_at_boundary = (
                        not after.isspace()
                        or _EN_AFTER_QUOTE_ATTRIBUTION_RE.match(content, end) is not None
                    )
                    if _EN_NAME_POSSESSIVE_RE.search(
                        content, max(0, start - 64), start
                    ):
                        # A name at a boundary outranks a possible plural
                        # possessive before a noun. Prefer a clearer close.
                        priority = 2 if starts_clause or ends_at_boundary else 0
                    elif starts_clause:
                        priority = 4
                    else:
                        priority = 3 if ends_at_boundary else 1
                    previous = possible_closes.get(delimiter)
                    if previous is None or priority > previous[0]:
                        possible_closes[delimiter] = (priority, end)
                else:
                    close(delimiter, end)
        if closing is not None:
            if starts_decade:
                decade_openings[closing] = start
            else:
                pending[closing].append(start)
            ends_by_start[start] = None
            previous_opening = closing, end

    for delimiter, (_, end) in list(possible_closes.items()):
        close(delimiter, end)

    last_end = 0
    for start, end in ends_by_start.items():
        if end is not None and start >= last_end:
            yield start, end
            last_end = end


_EN_HEDGE = r"(?:do\s+not|don['’]t)\s+think(?:\s+that)?"
_EN_PREFERENCE_QUALIFIER = re.compile(
    rf"\b(?:(?P<condition>if|unless|whether)(?:\s+I(?:\s+[a-z]+ly,?)*\s+{_EN_HEDGE})?"
    rf"|{_EN_HEDGE})\s+\Z", re.I
)
_EN_PREFERENCE_CONTRAST = re.compile(r"\bbut\s+(?=I\b)", re.I)


def _english_preference_matches(pattern: re.Pattern[str], content: str):
    """Skip matches that start inside quotes, preserving quoted objects."""
    quotes = _english_quote_spans(content)
    span = next(quotes, None)
    pos = 0
    while match := pattern.search(content, pos):
        while span is not None and span[1] <= match.start():
            span = next(quotes, None)
        if span is not None and span[0] <= match.start():
            pos = span[1]
            continue
        pos = match.end()
        qualifier = _EN_PREFERENCE_QUALIFIER.search(content, max(0, match.start() - 64), match.start())
        if not qualifier:
            yield match
        elif not qualifier['condition']:
            # Resume the same quote-aware scan at the first direct contrast.
            for contrast in _EN_PREFERENCE_CONTRAST.finditer(content, match.start(1), match.end()):
                if pattern.match(content, contrast.end()):
                    pos = contrast.end()
                    break


# A question states no instruction and no preference (#1527). English and
# German only: the openers are an inverted verb or a question word.
# A line that goes on in lower case is a wrapped sentence, not a new one. The
# lookbehind keeps a long run of punctuation from being rescanned at each mark.
# The period of these does not end a sentence.
_ABBREVIATIONS = ("Dr", "Mr", "Mrs", "Ms", "Prof", "vs", "e\\.g", "i\\.e", "z\\.B", "bzw")
_NOT_ABBREVIATION = (
    "(?!" + "|".join(rf"(?<=\b{word})\.[^\S\n]" for word in _ABBREVIATIONS) + ")"
)
# A lowercase line goes on with the one before, unless it starts a question.
_NEW_LINE_END = (
    r"\n(?:(?![^\S\n]*[a-zäöüß])"
    r"|(?=[^\S\n]*(?:(?:do|does|did|can|could|should|would|will|am|is|are)"
    r"\s+(?:[iI]|you|we|they|he|she|it)|(?:muss|soll|kann|darf)\s+(?:ich|man|wir))\b))"
)
_SENTENCE_END_RE = re.compile(
    rf"(?<![.!?]){_NOT_ABBREVIATION}"
    r"""[.!?]+(?=["'”’“»)\]]*(?:\s|$))|"""
    + _NEW_LINE_END
)
# A line that stops on one of these words goes on, unless a new item follows.
_NEW_ITEM_RE = re.compile(r"[^\S\n]*(?:\n|[-*•]\s|\d+[.)]\s)")
_DANGLING_WORD_RE = re.compile(
    r"\b(?:the|a|an|to|of|and|or|my|our|your|their|his|its|for|with"
    r"|der|die|den|dem|ein|eine|einen|einem|mein|meine|und|oder|zu|mit|für|von)"
    r"[^\S\n]*\Z",
    re.IGNORECASE,
)
_OPENER_PREFIX = (
    r"\W*(?:\d+\)\s+)?(?:(?:and|but|so|or|also|hey|ok|okay|und|aber|oder)\b\W+)*"
)
_EN_AUXILIARY = (
    r"(?:do|does|did|should|would|could|can|must|might|will|may|shall"
    r"|am|is|are|have|has)"
)
_EN_NEGATED = (
    r"(?:(?:do|does|did|should|would|could|must|is|are|was|were|have|has)n['’]t"
    r"|can['’]t|won['’]t)"
)
# An auxiliary only counts when it cannot open a command or a statement:
# "Don't forget", "Have fun" and "Will said" are no questions without a subject.
# A capitalized word counts as a name.
_EN_SUBJECT = (
    r"(?:i|you|we|they|he|she|it|the|a|an|this|that|these|those|my|our|your"
    r"|his|her|their|there|any\w+|some\w+|every\w+|(?-i:[A-Z]\w*))"
)
# "Do remember ..." and "Do not ..." are commands, not "Do people ...?". A verb
# that can also be a noun only commands when an object follows it, so that
# "Do test results ..." stays a question.
_EN_DO_COMMAND = (
    r"(?:(?:not|remember|forget|let|be|please|always|never)\b"
    r"|(?:make|note|keep|check|tell|take|remind|use|avoid|ensure|verify|run|test"
    r"|add|send|read|write|update|confirm|mention|explain|include|review)\s+(?:that|the|a|an|this|these|those|it|them"
    r"|me|us|my|our|your|to|in|sure|not"
    r"|i|you|we|they|he|she|if|whether|how|what|when|why|where)\b)"
)
# "Must" heads bare directives ("Must archive ..."), so it needs a subject too,
# and so do "was" and "were" ("Were told ..." is a statement).
_EN_OPENER = (
    rf"(?:(?:was|were|will|may|have|must|{_EN_NEGATED})\s+{_EN_SUBJECT}"
    rf"|do\s+(?!{_EN_DO_COMMAND})\w+"
    rf"|(?!(?:will|may|have|must|do)\b){_EN_AUXILIARY}\s+(?!not\b)\w+)"
)
_DE_VERB = (
    r"(?:muss|musst|müssen|soll|sollst|sollen|sollte|sollten|darf|darfst|dürfen"
    r"|kann|kannst|können|brauchen|möchte|möchten|würde|würden"
    r"|haben|wollen|bin|ist|sind)"
)
_DE_PRONOUN = r"(?:ich|du|er|sie|es|wir|ihr|man)"
# These also open an imperative ("Habe immer ... dabei") or a statement without
# its subject ("War immer der Meinung ..."), so they need one.
_DE_SUBJECT_FORM = r"(?:habe|brauche|war|warst|waren|wart)"
# An auxiliary before an English pronoun is English whatever was detected.
_EN_PRONOUN_QUESTION = (
    rf"(?:{_EN_AUXILIARY}|{_EN_NEGATED}|was|were)\s+(?:i|you|we|they|he|she|it)"
)
_EN_QUESTION_WORD = r"(?:why|when|how|what|where|which|who)"
_DE_QUESTION_WORD = r"(?:warum|wieso|weshalb|wann|wie|was|wo|wer|welche[rsnm]?)"
# Openers are chosen by the language whose patterns extract: the English
# statement "was told ..." must not count as the German "was ...?".
_QUESTION_OPENER_RES = {
    lang: re.compile(rf"{_OPENER_PREFIX}(?:{openers})\b", re.IGNORECASE)
    for lang, openers in (
        ("en", rf"{_EN_QUESTION_WORD}|{_EN_OPENER}"),
        (
            "de",
            rf"{_DE_QUESTION_WORD}|{_DE_VERB}|{_DE_SUBJECT_FORM}"
            rf"(?:\s+(?:auch|denn|nicht|eigentlich|jetzt))*\s+{_DE_PRONOUN}"
            # Language detection reads "will" and "die" as German.
            rf"|{_EN_QUESTION_WORD}|{_EN_PRONOUN_QUESTION}",
        ),
    )
}
# An opener with nothing but its subject, as in "Should I, after lunch, ...".
# It still governs the clause after the parenthesis.
_BARE_QUESTION_HEAD_RES = {
    lang: re.compile(rf"{_OPENER_PREFIX}(?:{word}\s+)?(?:{head})\s*", re.IGNORECASE)
    for lang, word, head in (
        (
            "en",
            _EN_QUESTION_WORD,
            _EN_PRONOUN_QUESTION,
        ),
        (
            "de",
            rf"(?:{_DE_QUESTION_WORD}|{_EN_QUESTION_WORD})",
            rf"(?:{_DE_VERB}|{_DE_SUBJECT_FORM})\s+{_DE_PRONOUN}"
            rf"|{_EN_PRONOUN_QUESTION}",
        ),
    )
}


def _sentence_ends(
    content: str,
) -> Tuple[List[int], List[Tuple[int, bool]], List[int], List[int], Dict]:
    """Sentence starts, (end, is question) pairs, separators, hard breaks and
    a cache of the heads already classified."""
    starts, ends = [], []
    for match in _SENTENCE_END_RE.finditer(content):
        at = match.start()
        if (
            match.group() == "\n"
            and _DANGLING_WORD_RE.search(content, max(0, at - 16), at)
            and not _NEW_ITEM_RE.match(content, at + 1)
        ):
            continue
        starts.append(at)
        ends.append((match.end(), "?" in match.group()))
    separators = [m.start() for m in re.finditer(r"[,;:]", content)]
    hard = [at for at in separators if content[at] != ","]
    return starts, ends, separators, hard, {}


def _is_in_question(
    content: str,
    start: int,
    sentences: Tuple[List[int], List[Tuple[int, bool]], List[int], List[int], Dict],
    lang: str = "en",
) -> bool:
    """Whether the match at ``start`` belongs to a question.

    The sentence has to end with a question mark, and the clause the match is
    in has to open like a question. "I need to file this, can you help?" keeps
    its statement. Looked up by position: this runs once per match.
    """
    starts, ends, separators, breaks, heads = sentences
    index = bisect.bisect_left(starts, start)
    if index == len(ends) or not ends[index][1]:
        return False
    begin = ends[index - 1][0] if index else 0
    first = bisect.bisect_left(separators, begin)
    before = bisect.bisect_left(separators, start)
    clause = begin
    if before > first:
        clause = separators[before - 1] + 1
        hard = bisect.bisect_left(breaks, separators[first])
        if hard == len(breaks) or breaks[hard] >= start:
            key = ("bare", begin)
            if key not in heads:
                heads[key] = bool(
                    _BARE_QUESTION_HEAD_RES[lang].fullmatch(content, begin, separators[first])
                )
            if heads[key]:
                return True
    key = ("opener", clause)
    if key not in heads:
        # A match can open the clause itself, as in "Muss ich ...?". The opener
        # never reaches past the next separator.
        after = bisect.bisect_left(separators, clause)
        limit = separators[after] if after < len(separators) else ends[index][0]
        heads[key] = bool(_QUESTION_OPENER_RES[lang].match(content, clause, limit))
    return heads[key]


# On Fly.io and other ephemeral VMs, only ~/.hermes is persisted.
# Default to the legacy Hermes path so memories survive restarts.
_DEFAULT_ROOT = Path(
    os.environ.get("HERMES_HOME")
    or (Path(os.environ["HOME"]) / ".hermes" if os.environ.get("HOME") else Path.home() / ".hermes")
)
DEFAULT_DATA_DIR = _DEFAULT_ROOT / "mnemosyne" / "data"
DEFAULT_DB_PATH = DEFAULT_DATA_DIR / "mnemosyne.db"

_thread_local = threading.local()

def _env_truthy(name: str) -> bool:
    """Parse an env var as truthy. Accepts `1`/`true`/`yes`/`on`
    (case-insensitive, whitespace-stripped). Everything else
    (including unset, empty, garbage) is False.

    Complement of `_env_disabled` (defined below) -- they exist for
    different default-state use cases. Use `_env_truthy` when the
    feature is default-OFF and an env var opts it on; use
    `_env_disabled` when the feature is default-ON and an env var
    opts it off.

    Mirrors the helper of the same name in `_benchmarks/evaluate_beam_end_to_end.py`
    for env-parsing consistency across the codebase.
    """
    val = os.environ.get(name, "").strip().lower()
    return val in ("1", "true", "yes", "on")


# BEAM benchmark optimizations (opt-in via env var, zero impact on production)
# When enabled: broader FTS5 OR semantics, larger vector scan limits, always-include vectors.
# Set MNEMOSYNE_BEAM_OPTIMIZATIONS=1 to activate for BEAM benchmarking only.
_BEAM_MODE = _env_truthy("MNEMOSYNE_BEAM_OPTIMIZATIONS")

if os.environ.get("MNEMOSYNE_DATA_DIR"):
    DEFAULT_DATA_DIR = Path(os.environ.get("MNEMOSYNE_DATA_DIR"))
    DEFAULT_DB_PATH = DEFAULT_DATA_DIR / "mnemosyne.db"


def _default_data_dir() -> Path:
    """Return the current default data directory, honoring runtime env changes."""
    if os.environ.get("MNEMOSYNE_DATA_DIR"):
        return Path(os.environ["MNEMOSYNE_DATA_DIR"])
    return DEFAULT_DATA_DIR


def _default_db_path() -> Path:
    """Return the current default DB path, honoring runtime env changes."""
    return _default_data_dir() / "mnemosyne.db"

# Re-export the constant resolved at embeddings module load. The unknown-model
# ValueError already fires there (binary_vectors imports EMBEDDING_DIM from
# embeddings, at the import above), not at this line; this just re-exposes the
# value so Beam cannot drift from embeddings.
EMBEDDING_DIM = _embeddings.EMBEDDING_DIM
WORKING_MEMORY_MAX_ITEMS = int(os.environ.get("MNEMOSYNE_WM_MAX_ITEMS", "10000"))
WORKING_MEMORY_TTL_HOURS = int(os.environ.get("MNEMOSYNE_WM_TTL_HOURS", "168"))
WM_BUMP_CAP_HOURS = int(os.environ.get("MNEMOSYNE_WM_BUMP_CAP_HOURS", "24"))
WM_PINNED_IDS = set(
    pid.strip() for pid in os.environ.get("MNEMOSYNE_WM_PINNED_IDS", "").split(",")
    if pid.strip()
)
EPISODIC_RECALL_LIMIT = int(os.environ.get("MNEMOSYNE_EP_LIMIT", "50000"))

def _env_int(name: str, default: int) -> int:
    """Parse a positive integer knob, falling back on empty/invalid values."""
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
        if value > 0:
            return value
    except ValueError:
        pass
    logger.warning("%s is not a positive integer; using default %s", name, default)
    return default


# Recall content cap: bounded by default at 500 chars per result to keep
# the public recall contract stable (see #685). MNEMOSYNE_RECALL_CONTENT_CAP
# opts into a higher limit; resolved once at IMPORT time (restart to
# change). Empty/unset falls back silently, invalid or non-positive
# values warn and fall back to 500. The cap is enforced at the shared
# public-result boundary of recall() (see _cap_recall_results), covering
# the linear producers, the polyphonic engine path, the MEMORIA
# supplements and the fact-voice merge alike.
RECALL_CONTENT_CAP = _env_int("MNEMOSYNE_RECALL_CONTENT_CAP", 500)


def _cap_recall_content(content: Any) -> Any:
    """Apply the public recall content cap to one result's content field."""
    if isinstance(content, str) and len(content) > RECALL_CONTENT_CAP:
        return content[:RECALL_CONTENT_CAP]
    return content


def _cap_recall_results(results: Any) -> Any:
    """Shared public-result boundary for the recall content cap.

    Enforces RECALL_CONTENT_CAP on every result leaving recall() or
    recall_enhanced(), including associative additions and cache hits, whatever
    producer built it: the six linear slices, the polyphonic engine mapper,
    the MEMORIA structured-fact supplements (linear + polyphonic) and the
    fact-voice merge. Feature-gated paths are exactly the ones that tend to
    re-grow raw-content leaks, so capping at the boundary (not per producer)
    keeps the #685 bounded-payload contract true by construction.
    """
    if not isinstance(results, list):
        return results
    for r in results:
        if isinstance(r, dict) and "content" in r:
            r["content"] = _cap_recall_content(r["content"])
    return results

SLEEP_BATCH_SIZE = int(os.environ.get("MNEMOSYNE_SLEEP_BATCH", "5000"))
SCRATCHPAD_MAX_ITEMS = int(os.environ.get("MNEMOSYNE_SP_MAX", "1000"))
RECENCY_HALFLIFE_HOURS = float(os.environ.get("MNEMOSYNE_RECENCY_HALFLIFE", "168"))  # 1 week default

# Tiered episodic degradation
TIER2_DAYS = int(os.environ.get("MNEMOSYNE_TIER2_DAYS", "30"))
TIER3_DAYS = int(os.environ.get("MNEMOSYNE_TIER3_DAYS", "180"))
TIER1_WEIGHT = float(os.environ.get("MNEMOSYNE_TIER1_WEIGHT", "1.0"))
TIER2_WEIGHT = float(os.environ.get("MNEMOSYNE_TIER2_WEIGHT", "0.5"))
TIER3_WEIGHT = float(os.environ.get("MNEMOSYNE_TIER3_WEIGHT", "0.25"))
# Kept as the established default for callers that do not configure a value.
# The actual degradation consumer resolves its value through MnemosyneConfig
# at the start of each complete operation (see degrade_episodic()).
DEGRADE_BATCH_SIZE = 100
SMART_COMPRESS = os.environ.get("MNEMOSYNE_SMART_COMPRESS", "1") not in ("0", "false", "no")
TIER3_MAX_CHARS = int(os.environ.get("MNEMOSYNE_TIER3_MAX_CHARS", "300"))


def _env_disabled(name: str) -> bool:
    """A/B toggle helper: return True iff the env var is explicitly
    set to a falsy value (`0`/`false`/`no`/`off`, case-insensitive,
    whitespace-stripped).

    Used by experiment ablation toggles where the feature is ON by
    default (production behavior) and operators can disable it
    explicitly via env var. Distinct from `_env_truthy` from the
    benchmark harness -- that one defaults to OFF, this one defaults
    to ON. See `docs/benchmarking.md` for the full toggle reference.

    Unset / empty / non-falsy → False (feature enabled).
    """
    val = os.environ.get(name, "").strip().lower()
    return val in ("0", "false", "no", "off")


# Derived-memory ranking defaults (#506). Both read the environment at call
# time rather than at import so config changes take effect without a restart
# (see #482 for the module-level-constant bug class this avoids).

DEFAULT_CONSOLIDATION_TIER = 3
DEFAULT_PROPOSAL_IMPORTANCE_CAP = 0.5


def resolve_consolidation_tier(tier: Optional[int] = None) -> int:
    """Resolve the initial degradation tier for a consolidation summary.

    Explicit `tier` wins; `None` reads MNEMOSYNE_CONSOLIDATION_TIER. Derived
    summaries default to tier 3 (0.25x recall weight) so they don't enter
    ranking at the same weight as the sources they paraphrase. Unparseable
    values fall back to the default. Result is clamped to {1, 2, 3}, the tiers
    `degrade_episodic()` and the recall weight map understand.
    """
    raw = tier if tier is not None else os.environ.get(
        "MNEMOSYNE_CONSOLIDATION_TIER", str(DEFAULT_CONSOLIDATION_TIER))
    try:
        resolved = int(raw)
    except (TypeError, ValueError, OverflowError):
        # OverflowError: int(float("inf")) raises rather than returning
        # a large int, unlike int() on huge-but-finite floats.
        resolved = DEFAULT_CONSOLIDATION_TIER
    return min(3, max(1, resolved))


def cap_proposal_importance(confidence, cap: Optional[float] = None) -> float:
    """Cap a model-refresh proposal's ranking importance.

    `confidence` is the generating LLM's self-reported belief in the proposal,
    which is NOT a retrieval priority -- using it directly let review artifacts
    (routinely 0.85-0.95) outrank curated content and made them un-droppable by
    the Hermes prefetch gate, which requires importance < 0.65. The raw value
    stays in the proposal metadata that the review/auto-apply flow reads.

    `cap=None` reads MNEMOSYNE_PROPOSAL_IMPORTANCE_CAP. Missing/None confidence
    falls back to 0.5, matching the pre-cap default. Unparseable and non-finite
    caps fall back to the default cap -- `float()` accepts "nan"/"inf", and
    left alone a NaN cap collapses the min/max clamp to 0.0 (every NaN
    comparison is False) while +inf disables the cap entirely, the opposite of
    the documented invalid-value fallback. Both the cap and the result are
    clamped to [0, 1] -- recall scoring and the injection gate assume
    importance sits in that range.
    """
    raw_cap = cap if cap is not None else os.environ.get(
        "MNEMOSYNE_PROPOSAL_IMPORTANCE_CAP",
        str(DEFAULT_PROPOSAL_IMPORTANCE_CAP))
    try:
        cap = float(raw_cap)
    except (TypeError, ValueError, OverflowError):
        cap = DEFAULT_PROPOSAL_IMPORTANCE_CAP
    if not math.isfinite(cap):
        cap = DEFAULT_PROPOSAL_IMPORTANCE_CAP
    cap = min(1.0, max(0.0, cap))
    try:
        raw = float(confidence) if confidence is not None else 0.5
    except (TypeError, ValueError, OverflowError):
        # OverflowError: float() on an int too large for a double raises
        # rather than returning inf.
        raw = 0.5
    if not math.isfinite(raw):
        # Same failure mode as the cap: NaN survives min/max clamping
        # (every comparison is False), inf pins to the cap silently.
        # The sleep path pre-coerces via coerce_confidence(), but this
        # function is also a public API -- fail to the documented default.
        raw = 0.5
    return min(1.0, max(0.0, min(raw, cap)))


# Veracity weighting (memory confidence). C29: defaults come from
# `_VW_DEFAULTS` which mirrors `veracity_consolidation.VERACITY_WEIGHTS`
# in normal mode and falls back to a hardcoded literal in degraded-import
# mode (the import block above sets it). Single source of truth for the
# consolidator's Bayesian compounding and recall's veracity multiplier.
# Env-var overrides remain so operators can tune ranking; documented
# drift risk: if `MNEMOSYNE_*_WEIGHT` is set, recall scoring diverges
# from consolidation confidence math (consolidator doesn't honor env).
def _env_float(name: str, default: float) -> float:
    """Parse an env var as float; fall back to `default` on empty or
    invalid values rather than crashing at module load.

    Pre-fix `float(os.environ.get("MNEMOSYNE_STATED_WEIGHT", "1.0"))`
    raised ValueError when the env var was set to empty (`export
    MNEMOSYNE_STATED_WEIGHT=`) because `os.environ.get` returns `""`
    (the value), not the default -- `float("")` then crashed import
    BEFORE the C32 override-WARN could fire. Restored from PR #91
    after the merge stripped it.
    """
    raw = os.environ.get(name, "")
    raw = raw.strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        logger.warning(
            "%s=%r is not a valid float; falling back to default %s",
            name, raw[:80], default,
        )
        return default


# Conflict validation limits apply to one complete sleep(), not each source.
# Invalid/nonpositive values use defaults; zero is not an unlimited budget.
_CONFLICT_PAIR_BUDGET = _env_int("MNEMOSYNE_CONFLICT_PAIR_BUDGET", 20)
_CONFLICT_TIME_BUDGET_S = _env_float("MNEMOSYNE_CONFLICT_TIME_BUDGET_S", 300.0)
if not math.isfinite(_CONFLICT_TIME_BUDGET_S) or _CONFLICT_TIME_BUDGET_S <= 0:
    logger.warning("MNEMOSYNE_CONFLICT_TIME_BUDGET_S must be finite and positive; using 300s")
    _CONFLICT_TIME_BUDGET_S = 300.0


# Veracity weighting (memory confidence)
STATED_WEIGHT = _env_float("MNEMOSYNE_STATED_WEIGHT", _VW_DEFAULTS["stated"])
INFERRED_WEIGHT = _env_float("MNEMOSYNE_INFERRED_WEIGHT", _VW_DEFAULTS["inferred"])
TOOL_WEIGHT = _env_float("MNEMOSYNE_TOOL_WEIGHT", _VW_DEFAULTS["tool"])
IMPORTED_WEIGHT = _env_float("MNEMOSYNE_IMPORTED_WEIGHT", _VW_DEFAULTS["imported"])
UNKNOWN_WEIGHT = _env_float("MNEMOSYNE_UNKNOWN_WEIGHT", _VW_DEFAULTS["unknown"])


# Saturation threshold for legacy int8 rows: per-dimension RMS of the
# stored quantized bytes. Unit-normalized rows quantize to RMS ~3.6-3.7
# per dim at typical embedding dims; rows written before normalization
# was enforced saturate the int8 byte range (values pinned at +126/-128),
# reaching RMS ~120+. Rows above the threshold have lost magnitude to
# clipping, so the quantized L2 geometry no longer recains their cosine
# (collinear saturated pairs recover only ~0.74); their surviving
# directional signal is the sign pattern, scored by the sign-bit arm.
_INT8_SATURATION_RMS = 50.0
# Normalized-format marker for the episodic vec table (routing boundary,
# see _classify_vec_store_regime). 0x10000000 remains reserved as the
# historical legacy flag: read for continuity, never written.
_VEC_NORM_BIT = 0x20000000
# Max boost the sign arm may apply above the byte-dot cosine:
# sign agreement alone cannot reconstruct a lost magnitude distribution.
_SIGN_BOOST_CAP = 0.15


def _vec_float32_blob_cosine(query_vec, row_blob) -> float:
    """Exact cosine between the query vector and a float32 row's stored blob.

    The float32 arm's blob IS the stored float data — no quantization loss —
    so scoring from the blob recovers the exact angle even for legacy rows
    written before normalization was enforced (the distance-only conversion
    assumes unit norms and clamps those rows to 0).
    """
    import numpy as _np
    if row_blob is None:
        return 0.0
    try:
        r = _np.frombuffer(row_blob, dtype=_np.float32).astype(_np.float64)
    except ValueError:
        return 0.0
    n_r = float(_np.linalg.norm(r))
    if not math.isfinite(n_r) or n_r <= 0.0:
        return 0.0
    q = _np.asarray(query_vec, dtype=_np.float64)
    if q.shape != r.shape:
        return 0.0
    n_q = float(_np.linalg.norm(q))
    if not math.isfinite(n_q) or n_q <= 0.0:
        return 0.0
    cos = float(_np.dot(q, r)) / (n_q * n_r)
    if not math.isfinite(cos):
        return 0.0
    return max(0.0, min(1.0, cos))


def _vec_int8_blob_cosine(query_blob: bytes, row_blob: bytes) -> float:
    """Absolute cosine between the int8-quantized query and a stored row.

    Both vectors are taken from their quantized bytes (the stored blob and
    the SQL quantizer output for the query), so the score depends only on
    the two vectors — never on the KNN batch size or composition, and never
    on an assumed quantization scale (truncation makes the effective norm
    dimension- and distribution-dependent, so no single constant is safe).
    Saturated legacy rows (byte clipping from pre-normalization writes)
    fall back to sign-bit cosine: scaling does not change signs, so
    collinear saturated rows still score ~1.0. Zero-norm, missing or
    mismatched-length blobs and non-finite inputs score 0.0 (abstain).
    """
    import numpy as _np
    if not query_blob or not row_blob or len(query_blob) != len(row_blob):
        logger.debug(
            "vec candidate abstained: blob length mismatch "
            "(query=%d row=%d) — row not scoreable, dropped from recall",
            len(query_blob or b""), len(row_blob or b""),
        )
        return 0.0
    try:
        q = _np.frombuffer(query_blob, dtype=_np.int8).astype(_np.float64)
        r = _np.frombuffer(row_blob, dtype=_np.int8).astype(_np.float64)
    except ValueError:
        return 0.0
    n_r = float(_np.linalg.norm(r))
    if not math.isfinite(n_r) or n_r <= 0.0:
        return 0.0
    n_q = float(_np.linalg.norm(q))
    if not math.isfinite(n_q) or n_q <= 0.0:
        return 0.0
    dim = float(len(r))
    cos = float(_np.dot(q, r)) / (n_q * n_r)
    if not math.isfinite(cos):
        return 0.0
    cos = max(0.0, min(1.0, cos))
    # Saturated legacy rows: magnitude is lost to byte clipping, so the dot
    # cosine under-reads direction there. The sign-bit arm is only trusted
    # when the ROW itself shows clipping (clip fraction, not a fixed RMS
    # threshold — e5-shaped rows clip at different scales than gaussian).
    # An all-126 row vs a zero-heavy synthetic query looks identical to a
    # legitimate legacy row; the discriminator is the
    # QUERY's zero fraction, so the sign weight ramps off as the query's
    # zero fraction grows (98%-zero query -> w=0 -> byte-dot 0.125 stands).
    q_zero_frac = float(_np.count_nonzero(q == 0)) / dim
    row_clip_frac = float(_np.count_nonzero(_np.abs(_np.frombuffer(row_blob, dtype=_np.int8)) >= 126)) / dim
    row_zero_frac = float(_np.count_nonzero(_np.frombuffer(row_blob, dtype=_np.int8) == 0)) / dim
    # Row-side validity: the row must show real clipping (the arm exists
    # for it) and be essentially zero-free (stray quantization zeros don't
    # invalidate the sign pattern, but pervasive zeros do).
    if row_clip_frac >= 0.10 and row_zero_frac <= 0.01:
        # Zero-aware sign Hamming: signbit(0) is False, so query-zero dims
        # would count as agreeing with a positive byte half the time; the
        # denominator keeps only dims where the query has an opinion.
        q_sign = _np.signbit(q)
        r_sign = _np.signbit(r)
        q_zero = q == 0
        # Exclude query-zero dims from numerator AND denominator: signbit(0)
        # counts as False, so including them in the numerator paired ~half of
        # them against a positive saturated byte — a systematic down-bias
        # that under-credited honest 0.74-0.80 matches by up to 0.03.
        differing = float(_np.count_nonzero((q_sign != r_sign) & ~q_zero))
        decided = dim - float(_np.count_nonzero(q_zero))
        if decided > 0:
            sign_cos = max(0.0, math.cos(math.pi * differing / decided))
        else:
            sign_cos = 0.0
        # Query-zero-fraction step weight: full trust below 35% zeros, none
        # above 90%, linear ramp between.
        if q_zero_frac <= 0.35:
            w = 1.0
        elif q_zero_frac >= 0.90:
            w = 0.0
        else:
            w = (0.90 - q_zero_frac) / 0.55
        # Conservative estimator: the sign arm can boost the byte-dot by
        # at most _SIGN_BOOST_CAP — it is a lower bound, not a reconstruction
        # of the true cosine. A uniform saturated row's sign pattern matches
        # every query equally, so an unbounded sign arm manufactures perfect
        # scores (dplush: [50,1,…,1] vs [126]*384 → true 0.41, sign 1.0).
        return max(cos, min(w * sign_cos, cos + _SIGN_BOOST_CAP))
    return cos



def _binary_bonus(query_bv, bv) -> float:
    """Hamming-based binary-vector bonus in [0, 0.08].

    Sigmoid: max bonus at distance 0, ~0 at distance = live bit width.
    The distance is divided by the LIVE bit width (len(xor_arr) * 8 —
    xor_arr holds PACKED BYTES while h_dist counts BITS). Dividing by the
    byte count inflates the distance 8x and zeroes the bonus; the
    configured EMBEDDING_DIM only matches when it equals the table dim.
    """
    try:
        import numpy as _np
        q_arr = _np.frombuffer(query_bv, dtype=_np.uint8)
        m_arr = _np.frombuffer(bv, dtype=_np.uint8)
        xor_arr = _np.bitwise_xor(q_arr, m_arr)
        popcount_table = _np.array(_popcount_table_256(), dtype=_np.uint32)
        h_dist = int(_np.sum(popcount_table[xor_arr]))
        normalized_dist = h_dist / max(1, len(xor_arr) * 8)
        return 0.08 * (1.0 - _np.tanh(normalized_dist * 3.0))
    except Exception:
        return 0.0


_POPCOUNT_TABLE_256 = None


def _popcount_table_256():
    """256-entry popcount lookup, built once per process. The streaming
    legacy scan calls the bit scorer once per row: rebuilding the table
    per call was 256 bin() operations per candidate."""
    global _POPCOUNT_TABLE_256
    if _POPCOUNT_TABLE_256 is None:
        _POPCOUNT_TABLE_256 = [bin(i).count("1") for i in range(256)]
    return _POPCOUNT_TABLE_256


def _vec_bit_blob_cosine(query_blob: bytes, row_blob: bytes,
                         width: "Optional[int]" = None) -> float:
    """Absolute cosine between binary-quantized query and stored row.

    Bit blobs are packed bits; the Hamming distance (popcount of the XOR)
    over the live width approximates the angle: cos = cos(pi * d / D).
    This mirrors the _vec_distance_sim bit arm but computes d from the
    actual packed blobs — required on the legacy-scan path, whose
    distance placeholders (0.0) would otherwise score every row as
    cos(0) = 1.0.
    """
    import numpy as _np
    if not query_blob or not row_blob or len(query_blob) != len(row_blob):
        return 0.0
    try:
        q = _np.frombuffer(query_blob, dtype=_np.uint8)
        r = _np.frombuffer(row_blob, dtype=_np.uint8)
        popcount_table = _np.array(_popcount_table_256(), dtype=_np.uint32)
        d = int(_np.sum(popcount_table[_np.bitwise_xor(q, r)]))
    except Exception:
        return 0.0
    if width is None:
        width = len(query_blob) * 8
    if width <= 0:
        return 0.0
    if d > width:  # defensive: XOR of equal-length blobs caps at len*8
        d = width
    return max(0.0, min(1.0, math.cos(math.pi * float(d) / float(width))))

def _vec_distance_sim(distance: float, vec_type: "Optional[str]" = None,
                      bit_width: "Optional[int]" = None) -> float:
    """Convert a vector-arm distance into an ABSOLUTE cosine-like [0, 1] score.

    The distance semantics differ per arm:

    * ``int8``    -- abstain (0.0): the quantization scale is dimension-
                     and distribution-dependent, so an int8 distance alone
                     cannot yield an absolute cosine. Callers with blob
                     access score via _vec_int8_blob_cosine instead.
    * ``float32`` -- sqlite-vec float32: raw L2 over unit vectors, d in [0, 2].
                     cos = 1 - d^2 / 2 (d > 2 clamps to 0).
    * ``bit``     -- sqlite-vec bit: sign-bit Hamming approximates the angle
                     (P(flip) ~ theta/pi): cos = cos(pi * d / D). Matches
                     float cosine for isotropic vectors; real e5 embeddings
                     are anisotropic, biasing scores upward ~+0.1 (ranking
                     preserved, Pearson ~-0.98) — treat bit scores as a
                     monotone proxy, not exact cosine.
    * ``None`` (in-memory fallback): distance = 1 - cosine in [0, 2].
                     cos = 1 - d, clamped to >= 0.

    Unknown arms and non-finite/negative distances degrade to 0.0 (abstain)
    rather than collapsing toward 1.0.
    """
    try:
        d = float(distance)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(d) or d < 0.0:
        return 0.0
    if vec_type == "float32":
        d = min(2.0, d)
        return max(0.0, 1.0 - (d * d) / 2.0)
    if vec_type == "bit":
        # Sign-bit disagreement d over D bits approximates the angle:
        # P(flip) ~= theta/pi, so cos = cos(pi * d / D). The linear chord
        # 1 - 2d/D underestimates similarity in the useful range (true cos
        # 0.90 scored ~0.71-0.79 and was wrongly rejected). The arc relation
        # is exact for isotropic vectors; anisotropic embeddings (e5) bias
        # it upward ~+0.1 — a monotone proxy, see the docstring.
        # Live bit width, not the configured EMBEDDING_DIM: the table's
        # width is pinned at DDL and init refuses mismatches, but a direct
        # call with a drifted config must still normalize by the actual
        # bit width (a 384-bit table with config 1024 gave
        # 0.896 for a true 0.337). Callers with the bit blob pass
        # bit_width = len(blob) * 8; None falls back to the config.
        width = max(1.0, float(bit_width)) if bit_width \
            else max(1.0, float(EMBEDDING_DIM))
        frac = min(1.0, d / width)
        return max(0.0, math.cos(math.pi * frac))
    if vec_type == "int8":
        # An int8 distance alone cannot yield an absolute cosine: the
        # quantization scale is dimension- and distribution-dependent.
        # Callers with blob access score via _vec_int8_blob_cosine; this
        # arm (no blobs available) abstains rather than guessing a scale.
        return 0.0
    if vec_type in (None, "in_memory", ""):
        # in-memory fallback: distance = 1 - cosine
        return max(0.0, 1.0 - min(2.0, d))
    # unknown arm: abstain rather than collapsing to ~1.0
    return 0.0


def _wm_vec_row_sim(distance: float, vec_type: "Optional[str]",
                    query_ref: "Optional[Any]" = None,
                    row_blob: "Optional[bytes]" = None) -> "Optional[float]":
    """Similarity for a single working-memory vector candidate.

    int8 candidates are scored from their stored bytes with the exact blob
    cosine (``_vec_int8_blob_cosine``), the contract the episodic paths adopted
    in #911. ``None`` means "not scorable": an int8 distance alone cannot yield
    an absolute cosine (see ``_vec_distance_sim``), so this arm abstains rather
    than falling back to the ``1 - distance / (2 * EMBEDDING_DIM)`` guess, which
    compressed every candidate into a 0.92-0.95 band and left the
    working-memory dense blend with ordering but no amplitude. The caller then
    routes the candidate set through the exact compatibility scan.

    float32 candidates are scored the same way (``_vec_float32_blob_cosine``): the
    stored blob is the raw float data, so the exact angle is recoverable without
    assuming unit norms, and a missing blob abstains like int8.

    The ``bit`` arm keeps its existing mapping.
    """
    if vec_type == "int8":
        if query_ref and row_blob and len(bytes(query_ref)) == len(bytes(row_blob)):
            # Exact: a genuine 0.0 cosine is a valid answer, so this never
            # falls back to the distance mapping.
            return _vec_int8_blob_cosine(bytes(query_ref), bytes(row_blob))
        return None
    if vec_type == "float32":
        # Same contract as the int8 arm: score the candidate from its stored
        # bytes (the stored blob IS the float data, so there is no
        # quantization loss) instead of guessing a scale from the L2
        # distance. The mapping below assumes unit-norm rows and divides by
        # the dimension instead of 2, so for float32[1024] it collapses every
        # candidate into a ~0.9993-0.9996 band: the ordering survives, the
        # amplitude does not, and the dense blend gets a near-constant term.
        # Scoring from the blob also stays exact for legacy rows written
        # before normalization was enforced, where the distance-only
        # conversion clamps them to 0.
        #
        # No blob (or an unreadable one) -> abstain, exactly like int8: the
        # caller drops the candidate and lets the exact compatibility scan
        # serve the set rather than reporting a guessed number. A blob whose
        # length cannot be a vector of the query's shape counts as unreadable:
        # _vec_float32_blob_cosine() reports 0.0 for it, which is
        # indistinguishable from a genuine orthogonal row, so check the length
        # here (the int8 arm length-checks for the same reason).
        if row_blob is None or query_ref is None:
            return None
        row_bytes = bytes(row_blob)
        import numpy as _np
        query_arr = _np.asarray(query_ref, dtype=_np.float32)
        if len(row_bytes) != query_arr.nbytes:
            return None
        return _vec_float32_blob_cosine(query_arr, row_bytes)
    return max(0.0, min(1.0, 1.0 - (max(float(distance), 0.0) / (2.0 * EMBEDDING_DIM))))


def _classify_vec_store_regime(conn, table: str = "vec_episodes") -> str:
    """Route the episodic vec table by FORMAT BOUNDARY, not sampling.

    Maintainer P1: a probabilistic verdict is not a retrieval guarantee.
    The reliable boundary is the normalized-format marker
    (PRAGMA user_version bit 0x20000000, ``_VEC_NORM_BIT``), set when a
    vec table is CREATED by the current code and after every successful
    reindex_vectors(). Rows written by the current code are always
    normalized before quantization, so a marked store is safe for
    raw-L2 KNN. Any store WITHOUT the marker may contain pre-format
    un-normalized rows, whose norms inflate L2 distances regardless of
    direction — it routes conservatively through the exact-cosine
    full scan (the legacy path). No sampling, no per-recall writes, no
    probabilistic verdicts.

    The legacy bit (0x10000000) from earlier revisions is still READ:
    stores flagged by older code keep routing conservatively until a
    reindex (which clears it). New code never writes it.
    """
    try:
        uv = conn.execute("PRAGMA user_version").fetchone()[0]
    except Exception:
        return "unknown"
    if uv & 0x10000000:
        return "legacy"
    if uv & _VEC_NORM_BIT:
        return "pure"
    # Unmarked: pre-format store (created before normalized writes were
    # guaranteed, or raw-SQL-created) — conservative by default.
    return "legacy"


def _mark_vec_store_norm_bit(conn) -> None:
    """Mark a vec store as normalized-format (safe for raw-L2 KNN).

    Called at vec table creation and after reindex_vectors(). The marker
    is the routing boundary; failing to write it only keeps the store on
    the conservative path — never a retrieval hazard.
    """
    try:
        uv = conn.execute("PRAGMA user_version").fetchone()[0]
    except Exception:
        return
    if uv & _VEC_NORM_BIT:
        # Already marked: skip the PRAGMA write entirely (a no-op write
        # still acquires the write lock and bumps other connections'
        # data_version, invalidating their caches).
        return
    try:
        conn.execute(f"PRAGMA user_version = {(uv & ~0x10000000) | _VEC_NORM_BIT}")
    except Exception:
        pass



_legacy_warning_emitted = False
_unknown_marker_warning_emitted = False
_unknown_marker_warning_lock = threading.Lock()


def _warn_vec_store_legacy_once() -> None:
    """One warning per process: the store predates the normalized-format
    marker and routes through the conservative exact-cosine full scan.
    Remediation: run reindex_vectors() once to normalize all rows and
    set the marker, after which recall uses the fast KNN path."""
    global _legacy_warning_emitted
    if _legacy_warning_emitted:
        return
    _legacy_warning_emitted = True
    logger.warning(
        "vec store predates the normalized-format marker: using the "
        "conservative full-scan exact-cosine route for episodic vector "
        "candidates. Run reindex_vectors() once to normalize stored "
        "rows and switch to the fast KNN path."
    )


def _warn_vec_store_unknown_once() -> None:
    """Warn once per process when the normalized-format marker is unreadable."""
    global _unknown_marker_warning_emitted
    if _unknown_marker_warning_emitted:
        return
    with _unknown_marker_warning_lock:
        if _unknown_marker_warning_emitted:
            return
        _unknown_marker_warning_emitted = True
        logger.warning(
            "vec store format marker unreadable: conservative exact-cosine "
            "scan selected"
        )


def _env_vec_admit() -> float:
    """Resolve MNEMOSYNE_EM_VEC_ADMIT once at import: finite and within
    (0, 1]; NaN, Inf or out-of-range values fall back to 0.62 with a warning.
    NaN would otherwise make `sim < threshold` always False and admit every
    vector candidate."""
    v = _env_float("MNEMOSYNE_EM_VEC_ADMIT", 0.62)
    if not math.isfinite(v) or not (0.0 < v <= 1.0):
        logger.warning("MNEMOSYNE_EM_VEC_ADMIT=%r out of range; using 0.62", v)
        return 0.62
    return v


# Episodic vector admission threshold on the absolute cosine scale.
# The int8 arm scores cosine from the stored quantized bytes vs the
# query's quantized bytes (exact for non-saturated rows); float32 is
# exact; the bit arm is a monotone proxy (~+0.1 upward bias on
# anisotropic embeddings). The gate is a coarse sanity floor — it rejects
# random vectors and degenerate distances — not a relevance filter:
# relevance discrimination comes from lexical corroboration, ranking and
# top_k. Real-text pairs from the same domain can score high cosine
# (embedding models compress same-register text), so topical relevance is
# never decided by this threshold alone.
# Resolved once at import: changing MNEMOSYNE_EM_VEC_ADMIT in a deployment
# env (.env / gateway config) requires restarting the gateway process to
# take effect. Calibration note: the default follows the shipped embedding
# model, BAAI/bge-small-en-v1.5 (384d), measured on real memory text --
# genuine matches land at 0.62-0.71 (best observed 0.7090) while unrelated
# queries top out at 0.5960, so the two bands separate. The previous 0.80
# default sat above the entire genuine band, which made vector-only
# episodic admission unreachable on the default model: session-scope dense
# recall returned nothing at all. 0.62 admits that band and still excluded
# every unrelated row measured (0 of 390 candidates). Deployments on
# e5-style stores, whose paraphrase band sits at 0.74-0.80, can raise the
# threshold via the env var.
EM_VEC_ADMIT = _env_vec_admit()


def _detect_veracity_weight_overrides() -> List[str]:
    """C32: return a list of `MNEMOSYNE_*_WEIGHT` env vars set to a
    non-empty value. Filters out empty-string values (`export
    MNEMOSYNE_STATED_WEIGHT=`) since `_env_float` falls back to default
    on empties -- counting them would confuse the WARN message.
    """
    return [
        name for name in (
            "MNEMOSYNE_STATED_WEIGHT",
            "MNEMOSYNE_INFERRED_WEIGHT",
            "MNEMOSYNE_TOOL_WEIGHT",
            "MNEMOSYNE_IMPORTED_WEIGHT",
            "MNEMOSYNE_UNKNOWN_WEIGHT",
        )
        if os.environ.get(name, "").strip()
    ]


_VERACITY_WARN_EMITTED = False


def _warn_about_veracity_weight_overrides(force: bool = False) -> bool:
    """Log a WARNING if any `MNEMOSYNE_*_WEIGHT` env var is overridden.

    Idempotent per-process: subsequent calls return False without
    re-emitting unless `force=True` (tests use this to verify the WARN
    fires per call). Multi-worker setups (uvicorn `--workers`,
    pytest-xdist) get one WARN per process instead of N per startup.
    """
    global _VERACITY_WARN_EMITTED
    if _VERACITY_WARN_EMITTED and not force:
        return False
    overrides = _detect_veracity_weight_overrides()
    if not overrides:
        return False
    logger.warning(
        "Veracity weight env overrides detected: %s. Recall scoring will "
        "honor the override, but consolidation Bayesian compounding "
        "(veracity_consolidation.VERACITY_WEIGHTS) does NOT -- the two "
        "will drift. Set matching values in veracity_consolidation.py "
        "OR accept that 'consolidated-as-N also ranks at N' invariant "
        "is broken until the consolidator is taught the same overrides.",
        ", ".join(overrides),
    )
    _VERACITY_WARN_EMITTED = True
    return True


_warn_about_veracity_weight_overrides()


# Cross-session recall toggle. The typed config resolver keeps the documented
# config.yaml > env > default precedence and observes hot reloads.
def _cross_session_enabled() -> bool:
    """Return whether session scoping should be disabled for recall."""
    return resolve_beam_runtime().cross_session


def _session_scope_filter(extra_col: str = "", *, cross_session: Optional[bool] = None) -> str:
    """Return a WHERE clause for session scoping from one runtime snapshot."""
    if cross_session is None:
        cross_session = _cross_session_enabled()
    if cross_session:
        return "(1=1)"
    if extra_col:
        return f"(session_id = ? OR scope = 'global' OR {extra_col} = ?)"
    return "(session_id = ? OR scope = 'global')"


def _session_scope_params(session_id: str, extra_value=None, *, cross_session: Optional[bool] = None) -> list:
    """Return bind params matching a scope filter from one runtime snapshot."""
    if cross_session is None:
        cross_session = _cross_session_enabled()
    if cross_session:
        return []
    if extra_value is not None:
        return [session_id, extra_value]
    return [session_id]


def _recall_scope_where(
    *,
    session_id: str,
    cross_session: bool,
    author_id: Optional[str] = None,
    author_type: Optional[str] = None,
    channel_id: Optional[str] = None,
) -> Tuple[str, List[Any]]:
    """Session/channel scope shared by the recall eligibility predicates.

    Author-only searches have no session or channel restriction.
    """
    if channel_id:
        return (
            _session_scope_filter("channel_id", cross_session=cross_session),
            _session_scope_params(session_id, channel_id, cross_session=cross_session),
        )
    if author_id or author_type:
        return "(1=1)", []
    return (
        _session_scope_filter(cross_session=cross_session),
        _session_scope_params(session_id, cross_session=cross_session),
    )


def _recall_to_date_exclusive(to_date: str) -> str:
    """Return a lexical bound covering every timestamp on the last day."""
    day_text = str(to_date)
    try:
        day = date.fromisoformat(day_text)
    except ValueError:
        day = None
    if day is None or day.isoformat() != day_text:
        # Preserve the old inclusive cutoff for non-ISO inputs.
        return f"{day_text}T23:59:59\0"
    # Sort after every timestamp starting with this calendar date without
    # admitting alternate date formats between it and the following date.
    return f"{day_text}\uffff"


def _polyphonic_scope_where(
    *,
    session_id: str,
    cross_session: bool,
    author_id: Optional[str] = None,
    author_type: Optional[str] = None,
    channel_id: Optional[str] = None,
    veracity: Optional[str] = None,
    memory_type: Optional[str] = None,
    from_date: Optional[str] = None,
    to_date: Optional[str] = None,
    source: Optional[str] = None,
    topic: Optional[str] = None,
) -> Tuple[str, List[Any]]:
    """Scope predicate the polyphonic voices apply before their own limits.

    It must never be stricter than _polyphonic_row_passes_filters, which
    keeps rows whose session_id is NULL (import writes NULL when an export
    carries one), so those rows are let through here too. The exact author,
    channel, veracity and memory_type filters match the post-filter's
    equality checks. Date comparisons use the post-filter's string bounds,
    including date-only timestamps and its empty-string treatment of NULL.
    Source and topic are separate exact matches, just like the post-filter.
    """
    clause, params = _recall_scope_where(
        session_id=session_id, cross_session=cross_session,
        author_id=author_id, author_type=author_type, channel_id=channel_id,
    )
    if clause != "(1=1)":
        clause = f"({clause} OR session_id IS NULL)"
    clauses = [clause]
    for column, value in (("author_id", author_id), ("author_type", author_type),
                          ("channel_id", channel_id), ("veracity", veracity),
                          ("memory_type", memory_type), ("source", source),
                          ("source", topic)):
        if value:
            clauses.append(f"{column} = ?")
            params.append(value)
    if from_date:
        clauses.append("COALESCE(timestamp, '') >= ?")
        params.append(from_date)
    if to_date:
        clauses.append("COALESCE(timestamp, '') < ?")
        params.append(_recall_to_date_exclusive(to_date))
    return " AND ".join(clauses), params


def _recall_write_date_and_source(
    from_date: Optional[str], to_date: Optional[str], source: Optional[str],
) -> Tuple[List[str], List[Any]]:
    """Build the write-time and exact-source predicates for linear recall."""
    clauses = []
    params = []
    if from_date:
        clauses.append("timestamp >= ?")
        params.append(f"{from_date}T00:00:00")
    if to_date:
        clauses.append("timestamp < ?")
        params.append(_recall_to_date_exclusive(to_date))
    if source:
        clauses.append("source = ?")
        params.append(source)
    return clauses, params


def _episodic_recall_where(
    *,
    session_id: str,
    now_iso: str,
    cross_session: bool,
    from_date: Optional[str] = None,
    to_date: Optional[str] = None,
    source: Optional[str] = None,
    topic: Optional[str] = None,
    author_id: Optional[str] = None,
    author_type: Optional[str] = None,
    channel_id: Optional[str] = None,
    veracity: Optional[str] = None,
    memory_type: Optional[str] = None,
) -> Tuple[str, List[Any]]:
    """Build the shared episodic eligibility predicate used before limits."""
    clauses = [
        "(valid_until IS NULL OR julianday(valid_until) > julianday(?))",
        "superseded_by IS NULL",
    ]
    params: List[Any] = [now_iso]
    scope_clause, scope_params = _recall_scope_where(
        session_id=session_id, cross_session=cross_session,
        author_id=author_id, author_type=author_type, channel_id=channel_id,
    )
    clauses.append(scope_clause)
    params.extend(scope_params)
    date_source_clauses, date_source_params = _recall_write_date_and_source(
        from_date, to_date, source,
    )
    clauses.extend(date_source_clauses)
    params.extend(date_source_params)
    if topic:
        clauses.append("source = ?")
        params.append(topic)
    if veracity:
        clauses.append("veracity = ?")
        params.append(veracity)
    if memory_type:
        clauses.append("memory_type = ?")
        params.append(memory_type)
    if author_id:
        clauses.append("author_id = ?")
        params.append(author_id)
    if author_type:
        clauses.append("author_type = ?")
        params.append(author_type)
    if channel_id:
        clauses.append("channel_id = ?")
        params.append(channel_id)
    return " AND ".join(clauses), params


# Vector compression: float32 | int8 | bit. Resolved through the config
# layer (config.yaml > env > default) rather than the env var alone, and
# peek() so the import-time read never seeds config.yaml (#1378).
VEC_TYPE = str(peek("vec_type", "int8")).lower()
if VEC_TYPE not in ("float32", "int8", "bit"):
    VEC_TYPE = "float32"


def _get_connection(db_path: Path = None) -> sqlite3.Connection:
    """Get thread-local database connection with extensions loaded.

    Returns a `_BeamConnection` (sqlite3.Connection subclass) so
    `remember_batch`'s enrichment loop can defer commits via
    `_deferred_commits`. Connection is otherwise identical to a
    plain sqlite3.Connection.
    """
    path = (Path(db_path) if db_path else _default_db_path()).expanduser().resolve()
    needs_reconnect = (
        not hasattr(_thread_local, 'conn')
        or _thread_local.conn is None
        or getattr(_thread_local, 'db_path', None) != str(path)
    )
    if not needs_reconnect:
        # Verify the cached connection is still alive
        try:
            _thread_local.conn.execute("SELECT 1")
        except Exception:
            needs_reconnect = True

    if needs_reconnect:
        path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(
            str(path),
            check_same_thread=False,
            factory=_BeamConnection,
        )
        conn.row_factory = sqlite3.Row
        conn.execute(f"PRAGMA journal_mode={journal_mode()}")
        # Configurable so deployments with long consolidation write windows
        # can let tool calls ride them out instead of failing with
        # "database is locked" after a hardcoded 5s.
        configure_busy_timeout(conn)
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("PRAGMA secure_delete=ON")
        if _SQLITE_VEC_AVAILABLE:
            try:
                conn.enable_load_extension(True)
                sqlite_vec.load(conn)
                conn._mnemosyne_vec_loaded = True
            except Exception:
                conn._mnemosyne_vec_loaded = False
                logger.warning(
                    "sqlite-vec package is installed but load_extension() failed. "
                    "Vector search will be unavailable. This usually means the "
                    "Python build does not support extension loading."
                )
        else:
            conn._mnemosyne_vec_loaded = False
        _register_cjk_bigram(conn)
        _thread_local.conn = conn
        _thread_local.db_path = str(path)
        collect_connection_cycles()
    return _thread_local.conn


def close_thread_connection(db_path=None, *, allow_main_thread: bool = False) -> bool:
    """Close this thread's cached connection (see ``mnemosyne.core.connection_release``).

    The core connection cache publishes its handle into this module's
    thread-local on every lookup, so both caches must be released together;
    that module owns the logic and is the one place allowed to decide which
    caches to look at.

    It is imported lazily so a cold release never imports
    ``mnemosyne.core.memory`` or initializes the default database: a release
    must not create or overwrite a cache entry before it can select the handle
    the caller asked for.
    """
    from mnemosyne.core.connection_release import close_thread_connection as _close

    return _close(db_path, allow_main_thread=allow_main_thread)


def _detect_vec_type(conn: sqlite3.Connection) -> str:
    """
    Detect whether sqlite-vec supports int8/bit.
    Falls back to float32 if the requested type is unavailable.

    Keep the probe rollback scoped to the temporary vec test table. This
    function runs during schema initialization, before init_beam() commits its
    CREATE TABLE statements; a connection-wide rollback here can otherwise
    undo unrelated schema DDL such as scratchpad.
    """
    if not _SQLITE_VEC_AVAILABLE:
        return "float32"
    if VEC_TYPE == "float32":
        return "float32"

    cursor = conn.cursor()

    def _probe(candidate: str) -> bool:
        cursor.execute("SAVEPOINT vec_type_probe")
        try:
            cursor.execute(
                f"CREATE VIRTUAL TABLE _vec_test USING vec0(embedding {candidate}[{EMBEDDING_DIM}])"
            )
            cursor.execute("DROP TABLE IF EXISTS _vec_test")
            cursor.execute("RELEASE SAVEPOINT vec_type_probe")
            return True
        except Exception:
            if not conn.in_transaction:
                # SQLite rolled back the whole transaction (I/O error, disk
                # full), so the savepoint is gone. Report that error.
                raise
            cursor.execute("ROLLBACK TO SAVEPOINT vec_type_probe")
            cursor.execute("RELEASE SAVEPOINT vec_type_probe")
            return False

    test_type = VEC_TYPE  # int8 or bit
    if _probe(test_type):
        return test_type
    if test_type == "bit" and _probe("int8"):
        return "int8"
    return "float32"


_VEC_TABLE_NAMES = ("vec_episodes", "vec_working", "vec_facts")


def _existing_vec_dims_strict(conn: sqlite3.Connection) -> Tuple[Tuple[str, int], ...]:
    """Per-table stored dimensions, propagating SQLite errors.

    Same read as ``_existing_vec_dims``, for callers on an error path where a
    failed catalog read must surface instead of degrading to empty guidance.
    """
    rows = conn.execute(
        "SELECT name, sql FROM sqlite_master WHERE type = 'table' "
        "AND name IN ('vec_episodes', 'vec_working', 'vec_facts')"
    ).fetchall()

    declared_dims = {}
    for name, sql in rows:
        if not sql:
            continue
        dim = _dim_from_ddl(sql)
        if dim is not None:
            declared_dims[name] = dim
    return tuple((name, declared_dims[name]) for name in _VEC_TABLE_NAMES if name in declared_dims)


def _existing_vec_dims(conn: sqlite3.Connection) -> Tuple[Tuple[str, int], ...]:
    """Return immutable stored dimensions for each recognized vector table.

    A ``vec0`` virtual table fixes its dimension at creation time, encoded in its
    DDL as ``embedding <type>[<dim>]``. Read every known table in a fixed order:
    legacy databases can contain a mixed index, and returning the first
    ``sqlite_master`` row would make its status depend on catalog row order.
    Reads only ``sqlite_master`` (no extension required), so it is safe before
    sqlite-vec tables are (re)created. A failed read degrades to ``()``.
    """
    try:
        return _existing_vec_dims_strict(conn)
    except sqlite3.Error:
        return ()


def _existing_vec_dim(conn: sqlite3.Connection) -> Optional[int]:
    """Return a dimension only when all stored vector tables agree.

    Kept as a narrow compatibility helper for callers that only need a uniform
    stored dimension. Mixed indexes have no honest scalar representation.
    """
    stored_dims = _existing_vec_dims(conn)
    dimensions = {dim for _, dim in stored_dims}
    return dimensions.pop() if len(dimensions) == 1 else None


def _orphaned_vec_shadow_tiers(conn: sqlite3.Connection) -> Tuple[str, ...]:
    """Return vector tiers whose virtual table is gone but whose shadows remain.

    sqlite-vec creates a ``vec0`` virtual table plus shadow tables named after
    it (``vec_episodes_info``, ``vec_episodes_chunks``, ...). A ``.recover``
    pass or a partial restore can leave the shadows without the virtual table,
    and ``CREATE VIRTUAL TABLE ... USING vec0`` then fails with "Could not
    create '_info' shadow table: table ... already exists". Detecting that state
    before any DDL lets initialization skip the tier instead of aborting or
    deleting index data it cannot prove is reconstructible (issue #1120).
    """
    names = {
        row[0]
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'"
        ).fetchall()
    }
    orphans = []
    for table in _VEC_TABLE_NAMES:
        if table in names:
            continue
        prefix = table + "_"
        if any(name.startswith(prefix) for name in names):
            orphans.append(table)
    return tuple(orphans)


def _orphaned_vec_shadow_message(tiers: Tuple[str, ...]) -> str:
    """Build one actionable message for a degraded vector tier."""
    affected = ", ".join(tiers)
    return (
        f"Orphaned sqlite-vec shadow tables found for {affected}: the vector "
        f"table is missing but its shadow tables remain, so it cannot be "
        f"recreated in place. Your memories are intact; dense recall for the "
        f"affected tier is unavailable and falls back to keyword search. No "
        f"rows or shadow tables were changed. Restore the missing vector table "
        f"from a backup taken before the store was recovered, or rebuild it "
        f"with an explicit repair step; automatic cleanup is not performed "
        f"(issue #1120)."
    )


def _dim_mismatch_message(
    stored_dims: Tuple[Tuple[str, int], ...], configured_dim: int
) -> str:
    """Build an actionable message for uniform or mixed vector-index dimensions."""
    stored_description = ", ".join(f"{table}={dim}" for table, dim in stored_dims)
    dimensions = {dim for _, dim in stored_dims}
    if len(dimensions) == 1:
        existing_dim = next(iter(dimensions))
        recovery_hint = (
            f"  * Keep the existing {existing_dim}-dim vectors: relaunch with "
            f"MNEMOSYNE_EMBEDDING_DIM={existing_dim} (and the matching model).\n"
        )
        index_description = f"This database stores {existing_dim}-dim vectors"
    else:
        recovery_hint = ""
        index_description = f"This database has mixed vector-index dimensions ({stored_description})"

    return (
        f"Embedding dimension mismatch — NOT database corruption: your memories "
        f"are intact, only the vector index is affected (recall falls back to "
        f"keyword search until this is fixed). {index_description} but this "
        f"process is configured for {configured_dim}-dim (MNEMOSYNE_EMBEDDING_DIM / "
        f"MNEMOSYNE_EMBEDDING_MODEL); sqlite-vec tables were left untouched. To "
        f"self-heal, choose ONE:\n"
        f"{recovery_hint}"
        f"  * Re-embed all memories at {configured_dim}-dim: run "
        f"`MNEMOSYNE_EMBEDDING_DIM={configured_dim} mnemosyne reindex` (it backs "
        f"up first).\n"
        f"Run `mnemosyne doctor` to re-check."
    )


@dataclass(frozen=True)
class BeamInitResult:
    """Outcome of BEAM schema initialization.

    This is additive status only: callers that ignore ``init_beam()``'s return
    value retain the historical initialization behavior. ``stored_dims`` is a
    fixed-order immutable ``(table, dimension)`` tuple; ``existing_dim`` is set
    only when those stored tables have one uniform dimension. A mismatch remains
    recoverable and does not prevent the non-vector schema from being initialized.
    ``orphaned_vec_tiers`` names tiers left without a virtual table because only
    their shadow tables survived; those tiers stay untouched and degraded.
    """

    vec_dim_mismatch: bool
    existing_dim: Optional[int]
    configured_dim: int
    stored_dims: Tuple[Tuple[str, int], ...] = ()
    orphaned_vec_tiers: Tuple[str, ...] = ()


_schema_locks = {}
_schema_locks_guard = threading.Lock()


@contextlib.contextmanager
def _schema_init_lock(path):
    """Serialize schema initialization across threads and local processes."""
    path = Path(path).expanduser().resolve()
    with _schema_locks_guard:
        lock = _schema_locks.setdefault(str(path), threading.RLock())
    with lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        # Keep the sidecar inode: unlinking it would split concurrent lockers.
        with open(str(path) + '.init.lock', 'a+b') as handle:
            if os.name == 'nt':
                import msvcrt
                handle.seek(0, 2)
                if handle.tell() == 0:
                    handle.write(b'\0')
                    handle.flush()
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                yield path
            finally:
                if os.name == 'nt':
                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def init_beam(db_path: Path = None) -> BeamInitResult:
    """Initialize BEAM under one canonical-path thread/process boundary."""
    with _schema_init_lock(db_path if db_path is not None else _default_db_path()) as path:
        return _init_beam_locked(path)


def _init_beam_locked(db_path: Path) -> BeamInitResult:
    conn = _get_connection(db_path)
    cursor = conn.cursor()

    # --- WORKING MEMORY ---
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS working_memory (
            id TEXT PRIMARY KEY,
            content TEXT NOT NULL,
            source TEXT,
            timestamp TEXT,
            session_id TEXT DEFAULT 'default',
            importance REAL DEFAULT 0.5,
            metadata_json TEXT,
            veracity TEXT DEFAULT 'unknown',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_wm_session ON working_memory(session_id)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_wm_timestamp ON working_memory(timestamp)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_wm_source ON working_memory(source)")

    # --- EPISODIC MEMORY ---
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS episodic_memory (
            rowid INTEGER PRIMARY KEY AUTOINCREMENT,
            id TEXT UNIQUE NOT NULL,
            content TEXT NOT NULL,
            source TEXT,
            timestamp TEXT,
            session_id TEXT DEFAULT 'default',
            importance REAL DEFAULT 0.5,
            metadata_json TEXT,
            summary_of TEXT DEFAULT '',
            veracity TEXT DEFAULT 'unknown',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_em_session ON episodic_memory(session_id)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_em_timestamp ON episodic_memory(timestamp)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_em_source ON episodic_memory(source)")

    # --- Tiered degradation migration (v2.3) ---
    _add_column_if_missing(conn, "episodic_memory", "tier", "INTEGER DEFAULT 1")
    _add_column_if_missing(conn, "episodic_memory", "degraded_at", "TEXT")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_em_tier ON episodic_memory(tier)")

    # --- Veracity migration (v2.4) ---
    _add_column_if_missing(conn, "working_memory", "veracity", "TEXT DEFAULT 'unknown'")
    _add_column_if_missing(conn, "episodic_memory", "veracity", "TEXT DEFAULT 'unknown'")

    # --- Typed memory migration (Phase 1) ---
    _add_column_if_missing(conn, "working_memory", "memory_type", "TEXT DEFAULT 'unknown'")
    _add_column_if_missing(conn, "episodic_memory", "memory_type", "TEXT DEFAULT 'unknown'")

    # --- Binary vector migration (Phase 2) ---
    _add_column_if_missing(conn, "episodic_memory", "binary_vector", "BLOB")

    # --- E3 additive sleep migration ---
    # Working memories that sleep() has consolidated into an episodic
    # summary get this timestamp set. Pre-E3 sleep() DELETEd those rows;
    # post-E3 the originals remain so they're still recallable, and
    # consolidated_at IS NULL is the predicate sleep uses to find
    # not-yet-consolidated rows.
    #
    # Naming note: episodic_memory.metadata_json["consolidated_at"]
    # (introduced in 2.5 by the heal-quality pipeline) records when a
    # summary row was finalized; this column records when a SOURCE row
    # was marked done by sleep. Same concept, different angle.
    _e3_column_added = _add_column_if_missing(
        conn, "working_memory", "consolidated_at", "TEXT"
    )

    if _e3_column_added:
        # Pre-E3 backfill: existing rows are treated as already-consolidated.
        # Without this, the first post-upgrade sleep would treat the entire
        # pre-existing backlog as "not yet consolidated" and try to summarize
        # everything at once -- including rows pre-E3 sleep would have already
        # DELETEd. The backfill preserves the pre-E3 expectation that "old
        # rows are gone." Cost: a single UPDATE on existing rows at upgrade
        # time. Idempotent: this branch only fires when the column was just
        # added, so re-running init_beam is a no-op.
        cursor.execute(
            "UPDATE working_memory SET consolidated_at = ? "
            "WHERE consolidated_at IS NULL",
            (datetime.now(timezone.utc).replace(tzinfo=None).isoformat(),),
        )

    _add_column_if_missing(
        conn, "working_memory", "consolidation_claimed_at", "TEXT"
    )

    # Partial index for the sleep eligibility predicate. Sleep scans
    # WHERE session_id = ? AND timestamp < ? AND consolidated_at IS NULL
    # on every cycle; once consolidated rows accumulate the predicate
    # becomes the dominant filter. The partial index lets the planner
    # skip already-consolidated rows in O(eligible) instead of O(session).
    cursor.execute(
        "CREATE INDEX IF NOT EXISTS idx_wm_unconsolidated "
        "ON working_memory(session_id, timestamp) "
        "WHERE consolidated_at IS NULL"
    )
    cursor.execute(
        "CREATE INDEX IF NOT EXISTS idx_wm_consolidation_claims "
        "ON working_memory(consolidation_claimed_at) "
        "WHERE consolidation_claimed_at IS NOT NULL"
    )

    # --- SCRATCHPAD ---
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS scratchpad (
            id TEXT PRIMARY KEY,
            content TEXT NOT NULL,
            session_id TEXT DEFAULT 'default',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_sp_session ON scratchpad(session_id)")

    # --- MEMORY EVENTS (sync table) ---
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS memory_events (
            event_id TEXT PRIMARY KEY,
            memory_id TEXT NOT NULL,
            operation TEXT NOT NULL CHECK(operation IN ('CREATE','UPDATE','DELETE','CONSOLIDATE')),
            timestamp TEXT NOT NULL,
            device_id TEXT NOT NULL,
            payload TEXT,
            parent_event_ids TEXT DEFAULT '[]',
            importance REAL DEFAULT 0.5,
            expiry TEXT,
            event_hash TEXT,
            synced_at TEXT
        )
    """)
    # Memory events ALTER TABLE migrations (safe add columns for existing DBs)
    for col, ddl in {
        "device_id": "device_id TEXT NOT NULL DEFAULT ''",
        "event_hash": "event_hash TEXT",
        "synced_at": "synced_at TEXT",
        "parent_event_ids": "parent_event_ids TEXT DEFAULT '[]'",
        "expiry": "expiry TEXT",
    }.items():
        _add_column_if_missing(conn, "memory_events", col, ddl.split(" ", 1)[1])

    cursor.execute("CREATE INDEX IF NOT EXISTS idx_me_timestamp ON memory_events(timestamp)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_me_memory_id ON memory_events(memory_id)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_me_device_id ON memory_events(device_id)")

    # Detect supported vector type
    effective_vec_type = _detect_vec_type(conn)

    # --- sqlite-vec VIRTUAL TABLES ---
    # Guard against a dimension mismatch: the dimension of a vec0 table is fixed
    # at creation time, so if this database already stores vectors at one
    # dimension and the process is configured (EMBEDDING_DIM, from
    # MNEMOSYNE_EMBEDDING_DIM or the embedding model) for a different one, creating
    # a new vec0 table at the configured dimension is silently wrong: every insert
    # of a real (existing-dimension) vector then fails, and recall reads an
    # empty/incompatible index. This bites most often when a store written by one
    # model/dimension is later opened by a process that resolved a different
    # EMBEDDING_DIM -- e.g. an invocation that did not inherit the same
    # environment as the writer. Refuse to create mismatched tables, leave any
    # existing ones untouched, and surface one actionable error instead of
    # per-row insert noise; recall falls back to the float-JSON voice meanwhile.
    stored_dims = _existing_vec_dims(conn)
    dimensions = {dim for _, dim in stored_dims}
    existing_dim = dimensions.pop() if len(dimensions) == 1 else None
    vec_dim_mismatch = any(dim != EMBEDDING_DIM for _, dim in stored_dims)
    if vec_dim_mismatch:
        logger.error(_dim_mismatch_message(stored_dims, EMBEDDING_DIM))
    orphaned_vec_tiers = _orphaned_vec_shadow_tiers(conn)
    if orphaned_vec_tiers:
        logger.error(_orphaned_vec_shadow_message(orphaned_vec_tiers))
    if _SQLITE_VEC_AVAILABLE:
        if not vec_dim_mismatch:
            try:
                _ep_exists_before = conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' "
                    "AND name='vec_episodes'"
                ).fetchone() is not None
                if "vec_episodes" not in orphaned_vec_tiers:
                    cursor.execute(f"""
                        CREATE VIRTUAL TABLE IF NOT EXISTS vec_episodes USING vec0(
                            embedding {effective_vec_type}[{EMBEDDING_DIM}]
                        )
                    """)
                if "vec_working" not in orphaned_vec_tiers:
                    cursor.execute(f"""
                        CREATE VIRTUAL TABLE IF NOT EXISTS vec_working USING vec0(
                            embedding {effective_vec_type}[{EMBEDDING_DIM}]
                        )
                    """)
                if not _ep_exists_before and "vec_episodes" not in orphaned_vec_tiers:
                    # Brand-new table: every row written into it will be
                    # normalized, so it is safe for raw-L2 KNN from row 1.
                    # Pre-existing (upgraded) stores stay unmarked and
                    # route conservatively until reindex_vectors().
                    _mark_vec_store_norm_bit(conn)
            except sqlite3.OperationalError as exc:
                # Only the explicit missing-module capability error may degrade;
                # disk I/O, readonly, lock, and other DDL failures propagate.
                if "no such module: vec0" not in str(exc).lower():
                    raise
                logger.warning("sqlite-vec tables unavailable: vec0 module is not loaded")

    # --- FTS5 VIRTUAL TABLE for episodic ---
    cursor.execute("""
        CREATE VIRTUAL TABLE IF NOT EXISTS fts_episodes USING fts5(
            content,
            content='episodic_memory',
            content_rowid='rowid'
        )
    """)

    # --- FTS5 VIRTUAL TABLE for working memory (autonomous) ---
    cursor.execute("""
        CREATE VIRTUAL TABLE IF NOT EXISTS fts_working USING fts5(
            id UNINDEXED,
            content
        )
    """)

    # Upgrade trigger definitions and historical postings as one atomic unit.
    _migrate_cjk_fts(conn)

    # --- MEMORIA: Structured Fact Tables (Phase 1) ---
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS memoria_facts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT DEFAULT 'default',
            message_idx INTEGER,
            fact_type TEXT,
            key TEXT,
            value TEXT,
            context_snippet TEXT,
            importance REAL DEFAULT 0.5,
            timestamp TEXT,
            version_id INTEGER DEFAULT 0,
            previous_value TEXT,
            updated_msg_idx INTEGER,
            valid_from_msg_idx INTEGER,
            valid_to_msg_idx INTEGER,
            source_memory_id TEXT
        )
    """)
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_facts_key ON memoria_facts(key)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_facts_type ON memoria_facts(fact_type)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_facts_session ON memoria_facts(session_id)")
    # Migration: add versioning columns to existing tables (safe re-run)
    for col in ['version_id', 'previous_value', 'updated_msg_idx', 'valid_from_msg_idx', 'valid_to_msg_idx', 'source_memory_id']:
        _add_column_if_missing(conn, "memoria_facts", col, {
            'version_id': 'INTEGER DEFAULT 0',
            'previous_value': 'TEXT',
            'updated_msg_idx': 'INTEGER',
            'valid_from_msg_idx': 'INTEGER',
            'valid_to_msg_idx': 'INTEGER',
            'source_memory_id': 'TEXT',
        }.get(col, 'TEXT'))

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS memoria_timelines (
            event_id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT DEFAULT 'default',
            date TEXT,
            message_idx INTEGER,
            description TEXT,
            source TEXT,
            source_memory_id TEXT
        )
    """)
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_timelines_date ON memoria_timelines(date)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_timelines_session ON memoria_timelines(session_id)")

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS memoria_instructions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT DEFAULT 'default',
            message_idx INTEGER,
            instruction TEXT,
            active INTEGER DEFAULT 1,
            topic TEXT,
            context_snippet TEXT,
            source_memory_id TEXT
        )
    """)
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_instr_session ON memoria_instructions(session_id)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_instr_active ON memoria_instructions(active)")

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS memoria_preferences (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT DEFAULT 'default',
            message_idx INTEGER,
            preference TEXT,
            topic TEXT,
            evolution TEXT,
            context_snippet TEXT,
            source_memory_id TEXT
        )
    """)
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_pref_session ON memoria_preferences(session_id)")
    cursor.execute(f"CREATE INDEX IF NOT EXISTS idx_pref_session_topic_key ON memoria_preferences(session_id, {_PREF_TOPIC_KEY})")

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS memoria_kg (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT DEFAULT 'default',
            subject TEXT,
            predicate TEXT,
            object TEXT,
            message_idx INTEGER,
            confidence REAL DEFAULT 0.7,
            source_memory_id TEXT
        )
    """)
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_kg_subject ON memoria_kg(subject)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_kg_predicate ON memoria_kg(predicate)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_kg_session ON memoria_kg(session_id)")
    for table in ('memoria_timelines', 'memoria_instructions', 'memoria_preferences', 'memoria_kg'):
        _add_column_if_missing(conn, table, 'source_memory_id', 'TEXT')

    # --- L3 Persona (v3.10.0) ---
    # Explicit persona store with tier classification.
    # Tier values: 'permanent', 'long_term' (default), 'working'.
    # Tier orders persona_list output and affects nothing else; the system
    # prompt path reads the opt-in persona.md file, not this table. No
    # eviction or decay is implemented for this table: the only writes are
    # insert on promote, delete on demote, and the reinforcement counter bump.
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS memoria_persona (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT DEFAULT 'default',
            tier TEXT NOT NULL CHECK(tier IN ('permanent','long_term','working')),
            topic TEXT NOT NULL,
            content TEXT NOT NULL,
            confidence REAL DEFAULT 0.7,
            source_memory_id TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            last_reinforced_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            reinforcement_count INTEGER DEFAULT 0,
            promotion_reason TEXT
        )
    """)
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_persona_session_tier ON memoria_persona(session_id, tier)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_persona_tier_topic ON memoria_persona(tier, topic)")

    # --- Consolidation Log ---
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS consolidation_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT,
            items_consolidated INTEGER,
            summary_preview TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    # --- memory_embeddings: fallback for environments without sqlite-vec ---
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS memory_embeddings (
            memory_id TEXT PRIMARY KEY,
            embedding_json TEXT NOT NULL,
            model TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    # --- Migration: drop legacy FK on memory_embeddings (#451) ---
    # Databases created by the old memory.py DDL carry a
    # FOREIGN KEY (memory_id) REFERENCES memories(id) constraint.
    # The memories table is unused (0 rows); working_memory ids are
    # stored here instead. With PRAGMA foreign_keys=ON (#408), every
    # embedding insert silently fails. This migration rebuilds the
    # table without the FK, preserving all existing data. Lost embeddings
    # from the enforcement window are tracked as follow-up work.
    _me_schema = cursor.execute(
        "SELECT sql FROM sqlite_master WHERE name = 'memory_embeddings'"
    ).fetchone()
    if _me_schema and "REFERENCES memories" in _me_schema[0]:
        # Atomic rebuild: Python's sqlite3 only auto-opens a transaction
        # before DML, not DDL, so CREATE TABLE below would otherwise
        # autocommit on its own before the INSERT/DROP/RENAME transaction
        # starts. Issue an explicit BEGIN so all four statements share one
        # transaction and a crash/error rolls back to the original table.
        try:
            if conn.in_transaction:
                conn.commit()
            cursor.execute("BEGIN")
            cursor.execute("""
                CREATE TABLE _me_rebuilt (
                    memory_id TEXT PRIMARY KEY,
                    embedding_json TEXT NOT NULL,
                    model TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            # Explicit column list — don't rely on SELECT * column order
            # matching between legacy and rebuilt table.
            cursor.execute("""
                INSERT INTO _me_rebuilt (memory_id, embedding_json, model, created_at)
                SELECT memory_id, embedding_json, model, created_at FROM memory_embeddings
            """)
            cursor.execute("DROP TABLE memory_embeddings")
            cursor.execute("ALTER TABLE _me_rebuilt RENAME TO memory_embeddings")
            conn.commit()
        except Exception:
            conn.rollback()
            # Clean up temp table if it was created before the failure
            try:
                cursor.execute("DROP TABLE IF EXISTS _me_rebuilt")
                conn.commit()
            except Exception:
                pass
            raise

    conn.commit()

    # --- Migration: recall tracking columns (v2.1) ---
    _add_column_if_missing(conn, "working_memory", "recall_count", "INTEGER DEFAULT 0")
    _add_column_if_missing(conn, "working_memory", "last_recalled", "TIMESTAMP DEFAULT NULL")
    _add_column_if_missing(conn, "episodic_memory", "recall_count", "INTEGER DEFAULT 0")
    _add_column_if_missing(conn, "episodic_memory", "last_recalled", "TIMESTAMP DEFAULT NULL")

    # --- Migration: pinned flag for usage-driven decay (v3.0) ---
    _add_column_if_missing(conn, "working_memory", "pinned", "INTEGER DEFAULT 0")

    # --- Migration: temporal validity + scope (v2.2) ---
    _add_column_if_missing(conn, "working_memory", "valid_until", "TIMESTAMP DEFAULT NULL")
    _add_column_if_missing(conn, "working_memory", "superseded_by", "TEXT DEFAULT NULL")
    _add_column_if_missing(conn, "working_memory", "scope", "TEXT DEFAULT 'global'")
    _add_column_if_missing(conn, "episodic_memory", "valid_until", "TIMESTAMP DEFAULT NULL")
    _add_column_if_missing(conn, "episodic_memory", "superseded_by", "TEXT DEFAULT NULL")
    _add_column_if_missing(conn, "episodic_memory", "scope", "TEXT DEFAULT 'global'")

    # --- NAI-0 Covering Indexes (v2.5) ---
    cursor.execute("""CREATE INDEX IF NOT EXISTS idx_em_scope_imp
        ON episodic_memory(scope, importance) WHERE superseded_by IS NULL""")
    cursor.execute("""CREATE INDEX IF NOT EXISTS idx_wm_session_recall
        ON working_memory(session_id, last_recalled) WHERE valid_until IS NULL""")
    cursor.execute("""CREATE INDEX IF NOT EXISTS idx_wm_context_session
        ON working_memory(session_id, importance DESC, timestamp DESC)
        WHERE superseded_by IS NULL""")
    cursor.execute("""CREATE INDEX IF NOT EXISTS idx_wm_context_global
        ON working_memory(scope, importance DESC, timestamp DESC)
        WHERE superseded_by IS NULL""")
    cursor.execute("""CREATE INDEX IF NOT EXISTS idx_mem_emb_type
        ON memory_embeddings(memory_id, model)""")
    if _SQLITE_VEC_AVAILABLE and not vec_dim_mismatch:
        try:
            _backfill_vec_working_from_memory_embeddings(conn)
        except NameError:
            # During unusual import/bootstrap paths the helper may not be bound yet;
            # normal BeamMemory construction can backfill on the next init call.
            pass
        except Exception:
            logger.info("vec_working backfill skipped during init", exc_info=True)

    # --- Migration: multi-agent identity layer (v2.1) ---
    _add_column_if_missing(conn, "working_memory", "author_id", "TEXT DEFAULT NULL")
    _add_column_if_missing(conn, "working_memory", "author_type", "TEXT DEFAULT NULL")
    _add_column_if_missing(conn, "working_memory", "channel_id", "TEXT DEFAULT NULL")
    _add_column_if_missing(conn, "episodic_memory", "author_id", "TEXT DEFAULT NULL")
    _add_column_if_missing(conn, "episodic_memory", "author_type", "TEXT DEFAULT NULL")
    _add_column_if_missing(conn, "episodic_memory", "channel_id", "TEXT DEFAULT NULL")
    # --- Migration: trust tier for prompt-injection defense (v2.6) ---
    _add_column_if_missing(conn, "working_memory", "trust_tier", "TEXT DEFAULT 'STATED'")
    _add_column_if_missing(conn, "episodic_memory", "trust_tier", "TEXT DEFAULT 'STATED'")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_wm_author ON working_memory(author_id)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_wm_channel ON working_memory(channel_id)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_em_author ON episodic_memory(author_id)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_em_channel ON episodic_memory(channel_id)")

    # --- Migration: collaborative attestation (v2.7) ---
    # author_id captures the original writer; validator/validated_at capture
    # the most recent agent that attested or updated the memory. Together they
    # let multiple agents collaborate on shared facts without losing origin.
    _add_column_if_missing(conn, "working_memory", "validator", "TEXT DEFAULT NULL")
    _add_column_if_missing(conn, "working_memory", "validated_at", "TIMESTAMP DEFAULT NULL")
    _add_column_if_missing(conn, "working_memory", "validation_count", "INTEGER DEFAULT 0")
    _add_column_if_missing(conn, "episodic_memory", "validator", "TEXT DEFAULT NULL")
    _add_column_if_missing(conn, "episodic_memory", "validated_at", "TIMESTAMP DEFAULT NULL")
    _add_column_if_missing(conn, "episodic_memory", "validation_count", "INTEGER DEFAULT 0")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_wm_validator ON working_memory(validator)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_wm_validated_at ON working_memory(validated_at)")

    # Ring-buffer log capped at 3 entries per memory (lightweight history).
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS memory_validations (
            validation_id INTEGER PRIMARY KEY AUTOINCREMENT,
            memory_id TEXT NOT NULL,
            validator TEXT NOT NULL,
            validated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            action TEXT NOT NULL,
            new_content TEXT,
            note TEXT
        )
    """)
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_validations_memory ON memory_validations(memory_id)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_validations_validator ON memory_validations(validator)")
    # Trim each memory's validation history to the most recent 3 entries.
    cursor.execute("""
        CREATE TRIGGER IF NOT EXISTS trim_validations_to_3
        AFTER INSERT ON memory_validations
        BEGIN
            DELETE FROM memory_validations
            WHERE memory_id = NEW.memory_id
              AND validation_id NOT IN (
                  SELECT validation_id FROM memory_validations
                  WHERE memory_id = NEW.memory_id
                  ORDER BY validation_id DESC
                  LIMIT 3
              );
        END
    """)

    # --- FACTS (LLM-extracted structured knowledge) ---
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS facts (
            fact_id TEXT PRIMARY KEY,
            session_id TEXT NOT NULL,
            subject TEXT NOT NULL,
            predicate TEXT NOT NULL,
            object TEXT NOT NULL,
            timestamp TEXT,
            source_msg_id TEXT,
            confidence REAL DEFAULT 1.0,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_facts_session ON facts(session_id)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_facts_subject ON facts(subject)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_facts_source ON facts(source_msg_id)")

    # FTS5 for full-text search on facts
    cursor.execute("""
        CREATE VIRTUAL TABLE IF NOT EXISTS fts_facts USING fts5(
            subject, predicate, object, content='facts'
        )
    """)
    # Triggers to keep FTS5 in sync
    cursor.execute("""
        CREATE TRIGGER IF NOT EXISTS facts_ai AFTER INSERT ON facts BEGIN
            INSERT INTO fts_facts(rowid, subject, predicate, object)
            VALUES (new.rowid, new.subject, new.predicate, new.object);
        END
    """)
    cursor.execute("""
        CREATE TRIGGER IF NOT EXISTS facts_ad AFTER DELETE ON facts BEGIN
            INSERT INTO fts_facts(fts_facts, rowid, subject, predicate, object)
            VALUES ('delete', old.rowid, old.subject, old.predicate, old.object);
        END
    """)

    # Vector table for facts (sqlite-vec). Skipped on a dimension mismatch or a
    # surviving orphaned shadow for the same reason as vec_episodes /
    # vec_working above (see the guard in the sqlite-vec VIRTUAL TABLES block).
    if (
        _SQLITE_VEC_AVAILABLE
        and not vec_dim_mismatch
        and "vec_facts" not in orphaned_vec_tiers
    ):
        try:
            cursor.execute(f"""
                CREATE VIRTUAL TABLE IF NOT EXISTS vec_facts USING vec0(
                    embedding {effective_vec_type}[{EMBEDDING_DIM}]
                )
            """)
        except (sqlite3.OperationalError, RuntimeError) as exc:
            # Only an explicitly unavailable vec0 module may degrade here.
            if "no such module: vec0" not in str(exc).lower():
                raise
            logger.warning("sqlite-vec facts table unavailable: vec0 module is not loaded")

    # --- Temporal architecture migration ---
    _add_column_if_missing(conn, "working_memory", "event_date", "TEXT DEFAULT NULL")
    _add_column_if_missing(conn, "working_memory", "event_date_precision", "TEXT DEFAULT 'unknown'")
    _add_column_if_missing(conn, "working_memory", "temporal_tags", "TEXT DEFAULT '[]'")
    _add_column_if_missing(conn, "working_memory", "corrected_by", "INTEGER DEFAULT NULL")
    _add_column_if_missing(conn, "episodic_memory", "event_date", "TEXT DEFAULT NULL")
    _add_column_if_missing(conn, "episodic_memory", "event_date_precision", "TEXT DEFAULT 'unknown'")
    _add_column_if_missing(conn, "episodic_memory", "temporal_tags", "TEXT DEFAULT '[]'")
    _add_column_if_missing(conn, "episodic_memory", "corrected_by", "INTEGER DEFAULT NULL")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_wm_event_date ON working_memory(event_date)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_em_event_date ON episodic_memory(event_date)")

    return BeamInitResult(
        vec_dim_mismatch=vec_dim_mismatch,
        existing_dim=existing_dim,
        configured_dim=EMBEDDING_DIM,
        stored_dims=stored_dims,
        orphaned_vec_tiers=orphaned_vec_tiers,
    )


_SQL_TRIVIA = r"(?:[ \t\r\n\v\f\ufeff]|--[^\n]*|/\*(?s:.*?)(?:\*/|\Z))"
_SQL_STATEMENT_START = re.compile(rf"(?:{_SQL_TRIVIA}|;)*")
_SQL_TOKEN_START = re.compile(rf"{_SQL_TRIVIA}*")
_SQL_IDENTIFIER_CHARS = r"A-Za-z0-9_$\x80-\U0010ffff"
_SQL_TRANSACTION_VERB = re.compile(
    rf"(BEGIN|COMMIT|END|SAVEPOINT|RELEASE|ROLLBACK)(?![{_SQL_IDENTIFIER_CHARS}])",
    re.IGNORECASE | re.ASCII,
)
_SQL_SAVEPOINT_TOKEN = re.compile(
    rf"""(?:"(?:[^"]|"")*"|'(?:[^']|'')*'|`(?:[^`]|``)*`|\[[^\]]*\]|[{_SQL_IDENTIFIER_CHARS}]+)"""
)
_SQLITE_ASCII_LOWER = str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz")
# Authorizer action codes (sqlite3.h). SQLITE_SAVEPOINT is not exported by
# every supported Python version, so fall back to the stable C value.
_SQLITE_AUTH_TRANSACTION = getattr(sqlite3, "SQLITE_TRANSACTION", 22)
_SQLITE_AUTH_SAVEPOINT = getattr(sqlite3, "SQLITE_SAVEPOINT", 32)
# The operation name SQLite passes to the authorizer for each savepoint verb.
_SQLITE_SAVEPOINT_OPERATION = {"SAVEPOINT": "BEGIN", "RELEASE": "RELEASE", "ROLLBACK": "ROLLBACK"}


def _transaction_statement(sql: str) -> Tuple[str, Optional[str]]:
    """Read the verb and SQLite savepoint name from a transaction statement."""
    if not isinstance(sql, str):
        return "", None
    start = _SQL_STATEMENT_START.match(sql).end()
    command = _SQL_TRANSACTION_VERB.match(sql, start)
    if command is None:
        return "", None
    verb = command[0].upper()
    if verb in {"BEGIN", "COMMIT", "END"}:
        return verb, None

    tokens = []
    end = command.end()
    while True:
        start = _SQL_TOKEN_START.match(sql, end).end()
        token = _SQL_SAVEPOINT_TOKEN.match(sql, start)
        if token is None:
            break
        tokens.append(token[0])
        end = token.end()
    if not tokens or (verb == "ROLLBACK" and all(t.upper() != "TO" for t in tokens[:-1])):
        return verb, None

    name = tokens[-1]
    quote = name[0]
    if quote in {"'", '"', "`"}:
        name = name[1:-1].replace(quote * 2, quote)
    elif quote == "[":
        name = name[1:-1]
    # SQLite's case-insensitive comparison only folds ASCII characters.
    return verb, name.translate(_SQLITE_ASCII_LOWER)


class _BeamCursor(sqlite3.Cursor):
    """Cursor that mirrors savepoint scope for after-commit hooks.

    Same tracker as _BeamConnection.execute(): without it a savepoint
    rolled back through a cursor would undo a hook's data while the
    hook stays queued and fires a phantom event on the next commit
    (see #963). Bookkeeping runs only after the statement succeeds.
    """

    def execute(self, sql, *args, **kwargs):
        conn = self.connection
        check_boundary = getattr(conn, "_check_deferred_transaction_statement", None)
        if check_boundary is not None:
            check_boundary(sql)
        track = getattr(conn, "_track_savepoint_statement", None)
        release_check = getattr(conn, "_release_may_commit", None)
        # Pre-state must be read before execution: after a RELEASE that
        # implicitly commits, in_transaction is already False.
        watching_commit = bool(
            track is not None
            and release_check is not None
            and release_check(sql)
        )
        begin_tracked = getattr(conn, "_begin_tracked_transaction_statement", None)
        tracked = begin_tracked is not None and begin_tracked(sql)
        try:
            cursor = super().execute(sql, *args, **kwargs)
            # Track before the statement leaves flight: until the marks match
            # SQLite again, a reentrant check would validate against stale marks.
            if track is not None:
                track(sql)
        finally:
            if tracked:
                conn._end_tracked_transaction_statement()
        if watching_commit and not conn.in_transaction:
            conn._savepoint_hook_marks.clear()
            conn._drain_after_commit_hooks()
        return cursor

    def executescript(self, sql_script):
        """Drain hooks at SQLite's implicit pre-script commit (see #963)."""
        conn = self.connection
        if conn.in_transaction:
            conn._real_commit()
        return super().executescript(sql_script)

    def executemany(self, sql, *args, **kwargs):
        check_boundary = getattr(self.connection, "_check_deferred_transaction_statement", None)
        if check_boundary is not None:
            check_boundary(sql, many=True)
        return super().executemany(sql, *args, **kwargs)


class _BeamConnection(sqlite3.Connection):
    """sqlite3.Connection subclass that supports deferring commits.

    Used by BeamMemory so `remember_batch`'s enrichment loop can wrap
    many sub-helper commits in a single transaction. The substores
    (AnnotationStore, EpisodicGraph, VeracityConsolidator) each call
    `self.conn.commit()` after their per-row writes; pre-E2-hardening
    that produced 10-15 commits per batch row × 250K rows = millions
    of fsync round-trips. /review army (4-source CRITICAL on commit 1)
    estimated 3-10 hours wall clock for the BEAM-recovery benchmark.

    When `_defer_commit` is True, `commit()` becomes a no-op. The
    `_deferred_commits` context manager flips the flag, runs the
    block, then calls `_real_commit()` once at the end (or rolls back
    on exception).

    Subclassing is required because `sqlite3.Connection.commit` is a
    read-only C-level method -- monkey-patching it raises
    `AttributeError`. The factory= parameter on `sqlite3.connect` is
    the supported integration point.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Register CJK bigram UDF on every connection created via factory=
        # (covers worker-thread connections that bypass _get_connection).
        _register_cjk_bigram(self)
        self.create_function(
            "mnemosyne_summary_has_source", 3, _structured_summary_has_source, deterministic=True,
        )
        self._defer_commit = False
        self._deferred_savepoint_depth: Optional[int] = None
        # Authorizer chaining for the deferred-batch boundary guard.
        self._caller_authorizer: Optional[Callable[..., int]] = None
        self._batch_authorizer_installed = False
        # The one savepoint operation, as (SQLite op, folded name), that a
        # hook-tracked path validated and may prepare next inside a batch.
        # Consumed by the first matching authorization (see
        # _deferred_batch_authorizer).
        self._authorized_savepoint: Optional[Tuple[str, str]] = None
        # A tracked transaction statement is executing inside a batch; SQL
        # that a callback runs meanwhile must not start another one.
        self._transaction_statement_in_flight = False
        # Commit-control modes a batch could not restore without committing
        # the caller's open transaction; applied once it ends.
        self._pending_transaction_control: Dict[str, Any] = {}
        self._savepoint_counter = 0
        self._vec_working_count_cache: Optional[Tuple[int, int, int]] = None
        # After-commit hooks (see #963): callables fired once, after the
        # next real commit, then discarded. A rollback discards them
        # unseen. Lets callers defer side effects (e.g. event emission)
        # until data is actually durable instead of firing on savepoint
        # release inside a caller-owned transaction.
        self._after_commit_hooks: List[Callable[[], None]] = []
        # Savepoint scope marks for the hook queue (see #963): each entry
        # is (savepoint name, queue length when taken), maintained by the
        # execute() override below. A ROLLBACK TO discards hooks queued
        # inside the rolled-back savepoint; RELEASE keeps them (merged
        # into the outer scope); full commit()/rollback() resets the
        # stack. Names are matched case-insensitively, innermost first.
        self._savepoint_hook_marks: List[Tuple[str, int]] = []
        # FTS5 tables queued for a single merged `optimize` at the end of a
        # `_deferred_commits` batch (see #1461). Preserves insertion order while
        # deduplicating repeated deletes in the same batch.
        self._pending_fts_optimize: Dict[str, None] = {}

    def _next_savepoint_name(self, purpose: str) -> str:
        """Return a connection-local, SQLite-safe savepoint identifier."""
        self._savepoint_counter += 1
        return f"mnemosyne_{purpose}_{self._savepoint_counter}"

    def commit(self) -> None:
        if self._defer_commit:
            return
        # Drain only when a transaction actually committed: a no-op
        # commit with nothing open must not fire hooks queued for a
        # transaction that never materialized.
        had_transaction = self.in_transaction
        super().commit()
        if had_transaction:
            self._savepoint_hook_marks.clear()
            self._drain_after_commit_hooks()

    def rollback(self) -> None:
        # A live batch owns its cleanup. After SQLite has already aborted a
        # transaction, allow callers to clear stale bookkeeping as before.
        if self.in_transaction and self._deferred_savepoint_depth is not None:
            raise sqlite3.ProgrammingError("Cannot roll back the transaction inside a deferred batch")
        # Pending hooks describe uncommitted state: a rollback must never
        # let them fire later, so discard before delegating. Clearing first
        # is deliberate — if the rollback itself fails the connection is
        # untrustworthy and queued side effects must not survive it.
        self._after_commit_hooks.clear()
        self._savepoint_hook_marks.clear()
        self._pending_fts_optimize.clear()
        super().rollback()
        self._apply_pending_transaction_control()

    def __enter__(self):
        # sqlite3's connection context owns a commit or rollback in C.
        self._reject_commit_in_deferred_batch()
        return super().__enter__()

    def __exit__(self, exc_type, exc_value, traceback):
        # sqlite3 finishes the transaction in C when leaving `with conn:`.
        # That path does not dispatch to our commit()/rollback() overrides.
        had_transaction = self.in_transaction
        try:
            result = super().__exit__(exc_type, exc_value, traceback)
        except BaseException:
            if had_transaction:
                self._after_commit_hooks.clear()
                self._savepoint_hook_marks.clear()
                self._pending_fts_optimize.clear()
            raise
        if had_transaction and not self.in_transaction:
            self._savepoint_hook_marks.clear()
            if exc_type is None:
                self._drain_after_commit_hooks()
            else:
                self._after_commit_hooks.clear()
                self._pending_fts_optimize.clear()
                self._apply_pending_transaction_control()
        return result

    def cursor(self, factory=None):
        """Return a hook-aware cursor (see _BeamCursor).

        An explicit factory is honored; the default cursor mirrors
        savepoint scope for after-commit hooks exactly like
        connection-level execute().
        """
        return super().cursor(factory or _BeamCursor)

    def execute(self, sql, *args, **kwargs):
        """Execute SQL, mirroring savepoint scope for after-commit hooks.

        Raw SAVEPOINT/RELEASE/ROLLBACK statements bypass commit()/
        rollback(), so without interception a ROLLBACK TO would undo a
        hook's data while the hook itself stays queued and fires a
        phantom event on the next commit (see #963). Bookkeeping runs
        only after the statement succeeds: a failed statement changes
        neither SQLite state nor our mirror of it.

        Releasing the outermost savepoint implicitly commits (SQLite
        starts a transaction for a bare SAVEPOINT), so when a RELEASE
        flips the connection from in-transaction to autocommit the
        queued hooks describe durable data and are drained — unless
        commit deferral is active, in which case the deferred
        finalization drains them.
        """
        if self._deferred_savepoint_depth is not None:
            # The shortcut normally returns a plain sqlite3 cursor. Keep
            # subsequent calls on that cursor inside the same batch boundary.
            return self.cursor().execute(sql, *args, **kwargs)
        release_may_commit = self._release_may_commit(sql)
        cursor = super().execute(sql, *args, **kwargs)
        self._track_savepoint_statement(sql)
        if release_may_commit and not self.in_transaction:
            self._savepoint_hook_marks.clear()
            self._drain_after_commit_hooks()
        return cursor

    def executemany(self, sql, *args, **kwargs):
        if self._deferred_savepoint_depth is not None:
            return self.cursor().executemany(sql, *args, **kwargs)
        return super().executemany(sql, *args, **kwargs)

    def executescript(self, sql_script):
        """Drain hooks at SQLite's implicit pre-script commit (see #963)."""
        if self.in_transaction:
            self._real_commit()
        return super().executescript(sql_script)

    # Assigning isolation_level (and, on 3.12+, autocommit) can commit an
    # open transaction inside CPython's C setter, bypassing commit() and the
    # statement guards. Reject the change while a batch owns the boundary.
    @property
    def isolation_level(self):
        return sqlite3.Connection.isolation_level.__get__(self)

    @isolation_level.setter
    def isolation_level(self, value):
        self._reject_config_change_in_deferred_batch("isolation_level")
        sqlite3.Connection.isolation_level.__set__(self, value)
        # An explicit choice made after a batch supersedes its pending restore.
        self._pending_transaction_control.pop("isolation_level", None)

    if hasattr(sqlite3.Connection, "autocommit"):

        @property
        def autocommit(self):
            return sqlite3.Connection.autocommit.__get__(self)

        @autocommit.setter
        def autocommit(self, value):
            self._reject_config_change_in_deferred_batch("autocommit")
            sqlite3.Connection.autocommit.__set__(self, value)
            self._pending_transaction_control.pop("autocommit", None)

    def _reject_config_change_in_deferred_batch(self, attribute: str) -> None:
        if self._deferred_savepoint_depth is not None:
            raise sqlite3.ProgrammingError(f"Cannot change {attribute} inside a deferred batch")

    def set_authorizer(self, authorizer_callback):
        """Record the caller's authorizer so a batch can chain to it.

        SQLite holds one authorizer per connection. While a deferred batch
        has its boundary guard installed, the caller's callback is consulted
        from inside that guard and is reinstalled when the batch ends.
        Reinstalling the guard expires every cached statement, so statements
        prepared before the swap are authorized again by the new callback.
        """
        self._caller_authorizer = authorizer_callback
        if self._batch_authorizer_installed:
            self._install_batch_authorizer()
        else:
            self._install_sqlite_authorizer(authorizer_callback)

    def _install_sqlite_authorizer(self, authorizer_callback) -> None:
        # Python 3.10 cannot clear an authorizer with None.
        if authorizer_callback is None and sys.version_info < (3, 11):
            authorizer_callback = _allow_all_authorizer
        super().set_authorizer(authorizer_callback)

    def _install_batch_authorizer(self) -> None:
        # sqlite3_set_authorizer() expires all prepared statements, so a
        # statement cached under an earlier decision is checked again.
        self._install_sqlite_authorizer(self._deferred_batch_authorizer)
        self._batch_authorizer_installed = True

    def _remove_batch_authorizer(self) -> None:
        self._batch_authorizer_installed = False
        self._install_sqlite_authorizer(self._caller_authorizer)

    def _deferred_batch_authorizer(self, action, arg1, arg2, database, trigger) -> int:
        """SQLite-level backstop for the batch boundary.

        The Python guards only see statements routed through this class or
        _BeamCursor. A plain cursor (the C shortcut behind an execute() taken
        before the batch, or ``cursor(factory=sqlite3.Cursor)``) and C-level
        commits reach SQLite directly. The authorizer runs at prepare time for
        every statement on the connection, whatever its origin, and SQLite
        hands it the already parsed and dequoted savepoint name.

        A savepoint statement is allowed only as the single operation a
        hook-tracked path (connection execute() or _BeamCursor) has just
        validated with _check_deferred_transaction_statement against the
        tracked savepoint marks; the grant names the operation and savepoint
        and is consumed by the first authorization. Savepoints a plain cursor creates are
        invisible to those marks, so plain cursors cannot SAVEPOINT, RELEASE
        or ROLLBACK TO at all while a batch is active. SQLite asks only when
        a statement is prepared and CPython reuses prepared statements by SQL
        text, so the guard is reinstalled (expiring every cached statement)
        after each tracked statement and whenever the protected depth changes.
        """
        depth = self._deferred_savepoint_depth
        if depth is not None:
            if action == _SQLITE_AUTH_TRANSACTION and arg1 != "BEGIN":
                # A nested BEGIN fails on its own; COMMIT/END/ROLLBACK would
                # end the transaction the batch protects.
                return sqlite3.SQLITE_DENY
            if action == _SQLITE_AUTH_SAVEPOINT:
                # Grant exactly the validated operation, once. Anything else,
                # e.g. SQL a trace callback runs during that execute(), is
                # refused.
                granted = self._authorized_savepoint
                self._authorized_savepoint = None
                if granted != (arg1, (arg2 or "").translate(_SQLITE_ASCII_LOWER)):
                    return sqlite3.SQLITE_DENY
        if self._caller_authorizer is not None:
            return self._caller_authorizer(action, arg1, arg2, database, trigger)
        return sqlite3.SQLITE_OK

    def _begin_tracked_transaction_statement(self, sql) -> bool:
        """Grant the batch authorizer one validated savepoint operation."""
        if not self._batch_authorizer_installed or self._deferred_savepoint_depth is None:
            return False
        verb, name = _transaction_statement(sql)
        if not verb:
            return False
        if self._transaction_statement_in_flight:
            # E.g. a trace callback during another tracked statement: its
            # marks check ran against state the outer statement is changing.
            raise sqlite3.ProgrammingError(
                "Cannot run transaction control reentrantly inside a deferred batch"
            )
        self._transaction_statement_in_flight = True
        operation = _SQLITE_SAVEPOINT_OPERATION.get(verb)
        if operation is not None and name is not None:
            self._authorized_savepoint = (operation, name)
        return True

    def _end_tracked_transaction_statement(self) -> None:
        self._authorized_savepoint = None
        self._transaction_statement_in_flight = False
        # The statement just authorized is now cached by its SQL text; expire
        # it so a plain cursor cannot reuse the decision.
        self._install_batch_authorizer()

    def _reject_commit_in_deferred_batch(self) -> None:
        if self._deferred_savepoint_depth is not None:
            raise sqlite3.ProgrammingError("Cannot commit inside a deferred batch")

    def _check_deferred_transaction_statement(self, sql, *, many: bool = False) -> None:
        """Protect the batch boundary while allowing inner savepoints to finish."""
        depth = self._deferred_savepoint_depth
        if depth is None:
            return
        verb, name = _transaction_statement(sql)
        if verb and many:
            raise sqlite3.ProgrammingError("Cannot execute transaction control in a deferred batch")
        if verb in {"COMMIT", "END"}:
            self._reject_commit_in_deferred_batch()
        if (
            verb in {"RELEASE", "ROLLBACK"}
            and not any(mark == name for mark, _ in self._savepoint_hook_marks[depth:])
        ):
            raise sqlite3.ProgrammingError("Cannot end an outer transaction or savepoint inside a deferred batch")

    def _release_may_commit(self, sql) -> bool:
        """True when this RELEASE could implicitly commit (see #963)."""
        if self._defer_commit or not self.in_transaction:
            return False
        verb, _ = _transaction_statement(sql)
        return verb in {"COMMIT", "END", "RELEASE"}

    def _track_savepoint_statement(self, sql) -> None:
        """Mirror one savepoint statement onto the hook-queue marks.

        Reached from both connection-level execute() and _BeamCursor.
        Anything bypassing both (e.g. a foreign cursor factory) is
        invisible here: an untracked name is left alone rather than
        guessed at (dropping outer hooks would silently lose real
        events). Duplicate names resolve innermost-first.
        """
        verb, name = _transaction_statement(sql)
        if verb not in {"SAVEPOINT", "RELEASE", "ROLLBACK"}:
            return
        if name is None:
            if verb == "ROLLBACK":
                # Bare ROLLBACK via raw SQL ends the whole transaction:
                # same treatment as rollback().
                self._after_commit_hooks.clear()
                self._savepoint_hook_marks.clear()
                self._pending_fts_optimize.clear()
                self._apply_pending_transaction_control()
            return
        marks = self._savepoint_hook_marks
        if verb == "SAVEPOINT":
            marks.append((name, len(self._after_commit_hooks)))
        elif verb == "RELEASE":
            # Merges the savepoint (and anything nested in it) into the
            # outer scope: queued hooks survive, marks do not.
            for i in range(len(marks) - 1, -1, -1):
                mark_name, _ = marks[i]
                del marks[i]
                if mark_name == name:
                    break
        else:  # ROLLBACK TO — the savepoint itself stays active.
            for i in range(len(marks) - 1, -1, -1):
                mark_name, mark_len = marks[i]
                if mark_name == name:
                    del self._after_commit_hooks[mark_len:]
                    del marks[i + 1 :]
                    break

    def _drain_after_commit_hooks(self) -> None:
        """Fire queued after-commit hooks once each; never raises.

        A failing hook is logged and skipped so one bad side effect
        cannot break the commit path or starve later hooks. The queue is
        drained before running so a hook registering another hook defers
        it to the *next* commit instead of recursing.
        """
        hooks, self._after_commit_hooks = self._after_commit_hooks, []
        self._apply_pending_transaction_control()
        for hook in hooks:
            try:
                hook()
            except Exception:
                logger.exception("after-commit hook failed; skipping")

    def _apply_pending_transaction_control(self) -> None:
        """Apply mode restores a batch deferred until the caller's transaction ended."""
        if (
            not self._pending_transaction_control
            or self.in_transaction
            or self._deferred_savepoint_depth is not None
        ):
            return
        pending, self._pending_transaction_control = self._pending_transaction_control, {}
        for attribute, value in pending.items():
            try:
                getattr(sqlite3.Connection, attribute).__set__(self, value)
            except (sqlite3.Error, SystemError) as exc:
                logger.error("could not restore %s after a deferred batch: %s", attribute, exc)

    def _flush_pending_fts_optimize(self) -> None:
        """Run one FTS5 optimize per affected table queued during a batch."""
        if not self._pending_fts_optimize:
            return
        tables = list(self._pending_fts_optimize)
        self._pending_fts_optimize.clear()
        for table_name in tables:
            BeamMemory._run_fts_optimize(self, table_name)

    def _real_commit(self) -> None:
        """Force a real commit regardless of the defer flag.
        Used by `_deferred_commits` on successful exit."""
        self._reject_commit_in_deferred_batch()
        had_transaction = self.in_transaction
        super().commit()
        if had_transaction:
            self._savepoint_hook_marks.clear()
            self._drain_after_commit_hooks()


@contextlib.contextmanager
def _guarded_transaction(conn: sqlite3.Connection):
    """Run the enclosed statements as one transaction, rolling back on ANY
    failure before re-raising.

    Centralizes the guarded commit/rollback pattern shared by
    ``get_context()``'s recall touch and ``forget_working()``'s cascade
    delete. Left unguarded, a failure mid-transaction (for example
    "database is locked" while a consolidation pass is writing) abandons
    the long-lived thread-local connection inside an open, stale
    transaction, and every later write on that thread fails
    "database is locked" instantly (stale-snapshot upgrade; the busy
    handler is not consulted) until something resets it. The rollback is
    itself guarded so a dead connection cannot mask the original
    exception.

    For an already-open ``_BeamConnection`` transaction, guarded operations
    take a local savepoint instead: a connection-wide commit or rollback would
    otherwise steal or erase caller-owned writes.
    """
    # An active _BeamConnection transaction can be caller-owned even when
    # commit deferral is inactive. Never commit or roll back that outer
    # transaction; isolate this guarded operation in its own savepoint.
    savepoint = None
    if isinstance(conn, _BeamConnection) and conn.in_transaction:
        savepoint = conn._next_savepoint_name("guarded_transaction")
        conn.execute(f"SAVEPOINT {savepoint}")
    try:
        yield
        if savepoint is None:
            conn.commit()
        else:
            conn.execute(f"RELEASE SAVEPOINT {savepoint}")
    except BaseException:
        try:
            if savepoint is None:
                conn.rollback()
            else:
                conn.execute(f"ROLLBACK TO SAVEPOINT {savepoint}")
                conn.execute(f"RELEASE SAVEPOINT {savepoint}")
        except sqlite3.Error:
            pass  # rollback of a dead connection must not mask the cause
        raise


_SQLITE_BUSY = 5


def _is_busy_error(exc: sqlite3.OperationalError) -> bool:
    """True when SQLite raised SQLITE_BUSY (database is locked)."""
    if getattr(exc, "sqlite_errorname", None) == "SQLITE_BUSY":
        return True
    code = getattr(exc, "sqlite_errorcode", None)
    if code is None:
        # Python 3.10 has no error codes on sqlite3 exceptions.
        return "database is locked" in str(exc)
    # The low byte is the primary code; extended ones such as BUSY_RECOVERY add to it.
    # A literal, because the sqlite3 module only names it from Python 3.11.
    return (code & 0xFF) == _SQLITE_BUSY


_plain_savepoint_counter = itertools.count(1)


@contextlib.contextmanager
def _recall_credit_transaction(conn: sqlite3.Connection):
    """Apply recall credits atomically, leaving caller-owned writes pending."""
    owns_transaction = not conn.in_transaction
    savepoint = (conn._next_savepoint_name("recall_credit")
                 if isinstance(conn, _BeamConnection)
                 else f"mnemosyne_recall_credit_{next(_plain_savepoint_counter)}")
    try:
        # An explicit BEGIN prevents RELEASE from bypassing commit deferral.
        if owns_transaction:
            conn.execute("BEGIN")
        conn.execute(f"SAVEPOINT {savepoint}")
        yield
        conn.execute(f"RELEASE SAVEPOINT {savepoint}")
        if owns_transaction:
            conn.commit()
    except BaseException:
        try:
            conn.execute(f"ROLLBACK TO SAVEPOINT {savepoint}")
            conn.execute(f"RELEASE SAVEPOINT {savepoint}")
        except sqlite3.Error:
            pass  # The connection or savepoint may already be gone.
        try:
            if owns_transaction or not conn.in_transaction:
                conn.rollback()
        except sqlite3.Error:
            pass  # Preserve the original failure, including interrupts.
        raise


@contextlib.contextmanager
def _write_locked_transaction(
    conn: sqlite3.Connection, *, max_attempts: int = 3
):
    """Run a block inside a transaction that holds the SQLite writer lock.

    When *conn* is not already in a transaction, open it with
    ``BEGIN IMMEDIATE`` so SQLite's busy handler is consulted while acquiring
    the writer lock. This closes the WAL stale-snapshot upgrade window where
    a deferred transaction's SELECT-then-INSERT returns ``SQLITE_BUSY``
    immediately (see mnemosyne-oss/mnemosyne#1147).

    When the caller already owns a transaction, the block is isolated in a
    savepoint owned by this helper; the helper itself neither commits nor
    rolls back that enclosing caller transaction. (Callers further down the
    stack -- notably ``BeamMemory.remember`` -- may still commit it.)

    The serialization guarantee above comes from acquiring ``BEGIN IMMEDIATE``.
    A savepoint inside a caller-owned *deferred* transaction takes no writer
    lock, so a write made there can still fail with ``SQLITE_BUSY_SNAPSHOT``
    when the caller's read snapshot is stale. Serializing those writes, and
    rolling the caller transaction back after that error, stays the caller's
    responsibility.

    ``BEGIN IMMEDIATE`` is retried up to ``max_attempts`` times for locks
    held longer than the configured ``busy_timeout`` (e.g. a long
    consolidation pass). Every attempt consults the busy handler, so a lock
    held throughout costs up to ``max_attempts * busy_timeout`` plus the
    backoff -- about 15 s with the defaults (3 x 5000 ms + 150 ms), not
    5 s + 150 ms. A permanently stuck lock still fails closed rather than
    blocking forever: the caller sees the final ``SQLITE_BUSY``.
    """
    savepoint: Optional[str] = None
    started_tx = False
    owns_savepoint = False

    if conn.in_transaction:
        if isinstance(conn, _BeamConnection):
            savepoint = conn._next_savepoint_name("write_locked")
        else:
            # Plain sqlite3 connection: module-level counter. next() yields a
            # fresh name for every call, so nested invocations stay distinct.
            savepoint = f"mnemosyne_write_lock_{next(_plain_savepoint_counter)}"
        conn.execute(f"SAVEPOINT {savepoint}")
        owns_savepoint = True
    else:
        for attempt in range(max_attempts):
            try:
                conn.execute("BEGIN IMMEDIATE")
                started_tx = True
                break
            except sqlite3.OperationalError as exc:
                if _is_busy_error(exc) and attempt + 1 < max_attempts:
                    time.sleep(0.05 * (2 ** attempt))
                    continue
                raise
            except BaseException:
                # BEGIN may have succeeded before execute returned to us.
                try:
                    if conn.in_transaction:
                        conn.rollback()
                except sqlite3.Error:
                    pass  # a closed connection must not mask the interruption
                raise

    try:
        yield
    except BaseException:
        try:
            if owns_savepoint:
                conn.execute(f"ROLLBACK TO SAVEPOINT {savepoint}")
                conn.execute(f"RELEASE SAVEPOINT {savepoint}")
            elif started_tx:
                conn.rollback()
        except sqlite3.Error:
            pass  # rollback of a dead connection must not mask the cause
        raise
    else:
        try:
            if owns_savepoint:
                conn.execute(f"RELEASE SAVEPOINT {savepoint}")
            elif started_tx:
                conn.commit()
        except BaseException:
            # Clean up only the transaction or savepoint owned by this helper.
            try:
                if owns_savepoint:
                    conn.execute(f"ROLLBACK TO SAVEPOINT {savepoint}")
                    conn.execute(f"RELEASE SAVEPOINT {savepoint}")
                elif started_tx:
                    conn.rollback()
            except sqlite3.Error:
                pass
            raise


def _allow_all_authorizer(*_args) -> int:
    return sqlite3.SQLITE_OK


def _rollback_owned_batch(conn: "_BeamConnection", autocommit_mode) -> None:
    """Roll back a batch-owned transaction even if commit control was changed.

    ``Connection.rollback()`` is a no-op in autocommit mode (Python 3.12+),
    which CPython's raw C setter can switch on even after the batch guard
    refused its COMMIT. Restore the mode the batch started with first.
    """
    if autocommit_mode is not None and conn.autocommit != autocommit_mode:
        sqlite3.Connection.autocommit.__set__(conn, autocommit_mode)
    conn.rollback()


def _restore_transaction_control(
    conn: "_BeamConnection", isolation_level, autocommit_mode
) -> None:
    """Undo commit-control changes made through CPython's raw C setters.

    The Python setters refuse changes inside a batch, but the raw descriptors
    switch the mode before SQLite refuses their COMMIT. Left in place, later
    work on this long-lived connection would autocommit statement by
    statement. A restore that would itself commit (isolation_level None or
    autocommit True) is kept pending on the connection and applied when the
    caller's transaction ends, so it never ends that transaction itself.
    """
    restores = []
    if autocommit_mode is not None and conn.autocommit != autocommit_mode:
        restores.append(("autocommit", autocommit_mode, autocommit_mode is True))
    if conn.isolation_level != isolation_level:
        restores.append(("isolation_level", isolation_level, isolation_level is None))
    for attribute, value, commits in restores:
        if commits and conn.in_transaction:
            # Restoring now would commit the caller's work; apply it once
            # the caller's transaction ends (commit or rollback).
            conn._pending_transaction_control[attribute] = value
            continue
        try:
            getattr(sqlite3.Connection, attribute).__set__(conn, value)
        except (sqlite3.Error, SystemError) as exc:
            logger.error("_deferred_commits: could not restore %s: %s", attribute, exc)


@contextlib.contextmanager
def _deferred_commits(conn: sqlite3.Connection, *, immediate: bool = False):
    """Defer nested commits without stealing a caller-owned transaction.

    A BEAM-owned batch starts and commits its own transaction.  When a caller
    already has a transaction open, the batch is isolated in a savepoint: it
    releases on success and rolls back only its own writes on failure.  In
    particular, neither path may commit or roll back the caller's marker rows.
    """
    if not isinstance(conn, _BeamConnection):
        # Raw sqlite connections cannot suppress C-level commit calls. Retain
        # the established compatibility behavior for legacy/manual callers.
        yield
        return

    owns_transaction = not conn.in_transaction
    savepoint = conn._next_savepoint_name("deferred_commits")
    previously_deferred = conn._defer_commit
    previous_savepoint_depth = conn._deferred_savepoint_depth
    prior_pending_fts = dict(conn._pending_fts_optimize)
    if owns_transaction:
        conn.execute("BEGIN IMMEDIATE" if immediate else "BEGIN")
    else:
        conn.execute(f"SAVEPOINT {savepoint}")
    # The outermost batch installs the SQLite authorizer and removes it on
    # exit. Every depth change reinstalls it, which expires statements whose
    # authorization was decided under another depth.
    installs_authorizer = previous_savepoint_depth is None
    # A restore still pending from an earlier batch is the real baseline.
    pending_modes = conn._pending_transaction_control
    autocommit_mode = pending_modes.get("autocommit", getattr(conn, "autocommit", None))
    isolation_level = pending_modes.get("isolation_level", conn.isolation_level)
    conn._defer_commit = True
    conn._deferred_savepoint_depth = len(conn._savepoint_hook_marks)
    try:
        conn._install_batch_authorizer()
        yield
    except BaseException:
        # BaseException: an interrupt must not leave the write lock held or
        # a queued after-commit hook behind for the next unrelated commit.
        conn._defer_commit = previously_deferred
        conn._deferred_savepoint_depth = previous_savepoint_depth
        conn._pending_fts_optimize = prior_pending_fts
        try:
            if owns_transaction:
                _rollback_owned_batch(conn, autocommit_mode)
            else:
                conn.execute(f"ROLLBACK TO SAVEPOINT {savepoint}")
                conn.execute(f"RELEASE SAVEPOINT {savepoint}")
        except sqlite3.Error:
            pass
        raise
    else:
        conn._defer_commit = previously_deferred
        conn._deferred_savepoint_depth = previous_savepoint_depth
        try:
            if not previously_deferred:
                conn._flush_pending_fts_optimize()
            if owns_transaction:
                conn._real_commit()
            else:
                conn.execute(f"RELEASE SAVEPOINT {savepoint}")
        except BaseException as exc:
            # Finalization can be interrupted while a deferred optimize runs.
            if isinstance(exc, sqlite3.Error):
                logger.error("_deferred_commits: finalization failed: %s", exc)
            conn._pending_fts_optimize = prior_pending_fts
            try:
                if owns_transaction:
                    _rollback_owned_batch(conn, autocommit_mode)
                else:
                    conn.execute(f"ROLLBACK TO SAVEPOINT {savepoint}")
                    conn.execute(f"RELEASE SAVEPOINT {savepoint}")
            except sqlite3.Error:
                pass
            raise
    finally:
        # Preserve an enclosing deferral scope if this context was nested.
        conn._defer_commit = previously_deferred
        conn._deferred_savepoint_depth = previous_savepoint_depth
        _restore_transaction_control(conn, isolation_level, autocommit_mode)
        if installs_authorizer:
            conn._remove_batch_authorizer()
        elif conn._batch_authorizer_installed:
            conn._install_batch_authorizer()


class _EnrichmentLockBusy(sqlite3.OperationalError):
    """The enrichment transaction could not take the write lock."""


@contextlib.contextmanager
def _enrichment_transaction(conn: sqlite3.Connection, *, max_attempts: int = 3):
    """One BEAM-owned transaction for remember()'s local enrichment writes.

    IMMEDIATE takes the write lock up front, so trim's read-then-delete stays
    safe under contention. A caller-owned transaction keeps its old behavior:
    the helpers' own commits close it, so the LLM fact step after the block
    still runs outside any write transaction.

    Taking the lock retries like _write_locked_transaction. Only a failure to
    enter raises _EnrichmentLockBusy; errors from the block are never retried.
    """
    if conn.in_transaction:
        yield
        return
    for attempt in range(max_attempts):
        entered = False
        try:
            with _deferred_commits(conn, immediate=True):
                entered = True
                yield
            return
        except sqlite3.OperationalError as exc:
            if entered or not _is_busy_error(exc):
                raise
            if attempt + 1 == max_attempts:
                raise _EnrichmentLockBusy(str(exc)) from exc
            time.sleep(0.05 * (2 ** attempt))


def _generate_id(content: str) -> str:
    return hashlib.sha256(f"{content}{datetime.now().isoformat()}".encode()).hexdigest()[:16]


# Generated memory ids are 16 lowercase hex characters. Derived rows can also
# carry a legacy message index in ``source_msg_id``; only the generated shape
# is safe to treat as a memory reference when filtering orphans.
_MEMORY_ID_RE = re.compile(r"^[0-9a-f]{16}$")


def _sanitize_utf8(text: str) -> str:
    """Ensure text is valid UTF-8, stripping or replacing invalid bytes.

    SQLite TEXT columns enforce UTF-8 encoding. Corrupt bytes (e.g. 0xFE,
    0xFF, or truncated multi-byte sequences from LLM output / AAAK
    compression / buffer errors) cause OperationalError on subsequent reads.
    This function sanitizes content at the write boundary so a single bad
    write doesn't poison episodic_memory and crash future maintenance passes
    (sleep_all_sessions, degrade_episodic).
    """
    if not isinstance(text, str):
        return ""
    try:
        text.encode('utf-8')
        return text
    except UnicodeEncodeError:
        # Replace invalid bytes with the Unicode replacement character.
        # This preserves as much content as possible while guaranteeing
        # the DB column stays valid UTF-8.
        return text.encode('utf-8', errors='replace').decode('utf-8')


def _add_column_if_missing(conn: sqlite3.Connection, table: str, column: str, col_type: str):
    """Add a column, then verify type/default when it already exists.

    Tolerates a concurrent winner: if ALTER raises 'duplicate column name'
    for the exact requested column because another initializer created it
    between our read and write, reread the schema and verify it matches the
    expected declaration exactly before suppressing.
    """
    cursor = conn.cursor()

    def _expected_pieces():
        expected_type, _, expected_default = col_type.partition(" DEFAULT ")
        expected_notnull = " NOT NULL" in expected_type.upper()
        expected_type = expected_type.replace(" NOT NULL", "").strip()
        return expected_type, expected_notnull, expected_default.strip()

    def _column_matches(rows, strict_default=False):
        matches = [r for r in rows if len(r) >= 5 and r[1] == column]
        if len(matches) != 1:
            return False
        row = matches[0]
        expected_type, expected_notnull, expected_default = _expected_pieces()
        actual_type = row[2].strip().upper()
        expected_type = expected_type.strip().upper()
        # SQLite stores legacy timestamp columns as TEXT in some databases.
        if actual_type != expected_type and {actual_type, expected_type} != {"TEXT", "TIMESTAMP"}:
            return False
        if bool(row[3]) != expected_notnull:
            return False
        actual_default = row[4].strip() if row[4] is not None else None
        if expected_default:
            # Existing columns may retain a historical default. A concurrent
            # winner must match the requested declaration exactly.
            return not strict_default or actual_default == expected_default
        return actual_default is None

    cursor.execute(f"PRAGMA table_info({table})")
    rows = cursor.fetchall()
    cols = {r[1] for r in rows}
    if column not in cols:
        try:
            cursor.execute(f"ALTER TABLE {table} ADD COLUMN {column} {col_type}")
            conn.commit()
            return True
        except sqlite3.OperationalError as e:
            msg = str(e)
            # Suppress ONLY the duplicate-column result for this exact column,
            # and only after post-error re-verification confirms the column now
            # exists with the expected schema.
            if (
                column not in msg
                or "duplicate column" not in msg.lower()
            ):
                raise
            cursor.execute(f"PRAGMA table_info({table})")
            if not _column_matches(cursor.fetchall(), strict_default=True):
                raise
            return False
    cursor.execute(f"PRAGMA table_info({table})")
    rows = cursor.fetchall()
    if not _column_matches(rows):
        actual = next((r for r in rows if len(r) >= 2 and r[1] == column), None)
        raise sqlite3.OperationalError(
            f"schema mismatch for {table}.{column}: expected {col_type}, "
            f"got {actual[2] if actual and len(actual) >= 3 else '?'} "
            f"DEFAULT {actual[4] if actual and len(actual) >= 5 else '?'}"
        )
    return False


@dataclass(frozen=True)
class _RecallWeightSnapshot:
    """The normalized scoring weights fixed for one recall request."""

    vec: float
    fts: float
    importance: float

    def as_tuple(self) -> tuple[float, float, float]:
        return (self.vec, self.fts, self.importance)


_DEFAULT_RECALL_WEIGHTS = (0.5, 0.3, 0.2)


def _normalize_recall_weight_values(
    vec_weight: Any,
    fts_weight: Any,
    importance_weight: Any,
) -> _RecallWeightSnapshot:
    """Normalize one finite request snapshot, or return the safe defaults.

    Compatibility policy: ordinary negative values remain clamped and an
    all-zero triplet still falls back to the historical defaults.  If any
    resolved component is NaN or infinite (or normalization overflows), use
    ``(0.5, 0.3, 0.2)`` for the whole request rather than letting a partial
    value poison scoring or enhanced-cache material.
    """
    try:
        values = (float(vec_weight), float(fts_weight), float(importance_weight))
    except (TypeError, ValueError, OverflowError):
        return _RecallWeightSnapshot(*_DEFAULT_RECALL_WEIGHTS)
    if not all(math.isfinite(value) for value in values):
        return _RecallWeightSnapshot(*_DEFAULT_RECALL_WEIGHTS)

    clamped = tuple(max(0.0, value) for value in values)
    total = sum(clamped)
    if total == 0.0 or not math.isfinite(total):
        return _RecallWeightSnapshot(*_DEFAULT_RECALL_WEIGHTS)

    normalized = tuple(value / total for value in clamped)
    if not all(math.isfinite(value) for value in normalized):
        return _RecallWeightSnapshot(*_DEFAULT_RECALL_WEIGHTS)
    return _RecallWeightSnapshot(*normalized)


def _resolve_recall_weights(
    vec_weight: Optional[float],
    fts_weight: Optional[float],
    importance_weight: Optional[float],
) -> _RecallWeightSnapshot:
    """Resolve one finite atomic snapshot with config.yaml > env > defaults."""
    from mnemosyne.core.config import get_config

    config = get_config()
    configured = config.get_many({
        "vec_weight": _DEFAULT_RECALL_WEIGHTS[0],
        "fts_weight": _DEFAULT_RECALL_WEIGHTS[1],
        "importance_weight": _DEFAULT_RECALL_WEIGHTS[2],
    })

    return _normalize_recall_weight_values(
        vec_weight if vec_weight is not None else configured["vec_weight"],
        fts_weight if fts_weight is not None else configured["fts_weight"],
        importance_weight if importance_weight is not None else configured["importance_weight"],
    )


def _normalize_weights(vec_weight: Optional[float], fts_weight: Optional[float],
                       importance_weight: Optional[float]) -> tuple[float, float, float]:
    """
    Normalize hybrid scoring weights to sum to 1.0.

    Falls back to env vars, then defaults:
        vec_weight      -> MNEMOSYNE_VEC_WEIGHT      -> 0.5
        fts_weight      -> MNEMOSYNE_FTS_WEIGHT      -> 0.3
        importance_weight -> MNEMOSYNE_IMPORTANCE_WEIGHT -> 0.2

    After normalization: vw + fw + iw == 1.0
    """
    vw = vec_weight if vec_weight is not None else os.environ.get("MNEMOSYNE_VEC_WEIGHT", "0.5")
    fw = fts_weight if fts_weight is not None else os.environ.get("MNEMOSYNE_FTS_WEIGHT", "0.3")
    iw = importance_weight if importance_weight is not None else os.environ.get("MNEMOSYNE_IMPORTANCE_WEIGHT", "0.2")
    return _normalize_recall_weight_values(vw, fw, iw).as_tuple()


def _normalize_datetime_utc(dt: datetime) -> datetime:
    """Return dt as a timezone-aware UTC datetime.

    Naive datetimes are treated as UTC to preserve existing naive timestamp
    behavior while avoiding naive/aware comparison crashes.
    """
    if dt.tzinfo is None or dt.utcoffset() is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _parse_iso_datetime_utc(value: str) -> datetime:
    """Parse an ISO datetime string and normalize it to UTC."""
    return _normalize_datetime_utc(datetime.fromisoformat(value.replace("Z", "+00:00")))



# Accepted event_date_precision values (content-derived date precision).
_EVENT_DATE_PRECISIONS = {"day", "month", "week", "year", "unknown"}


def _utc_cutoff_sql(cutoff: str) -> str:
    """Normalize a cutoff timestamp for the chronological SQL predicates.

    The SQL side compares ``COALESCE(datetime(timestamp), epoch)`` against
    this value as a plain string, so it must arrive in exactly the shape
    ``datetime()`` emits: naive UTC ``YYYY-MM-DD HH:MM:SS``. Normalizing in
    Python (never via SQL ``datetime(?)``) also sidesteps a SQLite version
    dependence: boundary values like ``9999-12-31T23:59:59.999999`` (the
    force-consolidation sentinel) overflow the julian-day range under
    SQL-side parsing on some SQLite builds and come back NULL, which would
    silently make every row ineligible. Unparseable cutoffs fall back to the
    raw string (lexicographic, the pre-chronology behavior).
    """
    try:
        dt = _parse_iso_datetime_utc(cutoff)
        return dt.replace(tzinfo=None).strftime("%Y-%m-%d %H:%M:%S")
    except (ValueError, TypeError, OverflowError):
        return cutoff


# Shared timestamp SQL fragments. sleep()'s claim, its blocked counter,
# _count_unconsolidated_before(), sleep_all_sessions() eligibility and
# trim() must judge timestamp placeability and chronology IDENTICALLY;
# these predicates drifted apart three times and each drift produced a
# starvation or miscount bug, so they now have one definition each.
_SQL_PLACEABLE_TS = (
    "(lower(trim(timestamp)) IN ('now', 'subsec') "
    "OR (datetime(trim(timestamp)) IS NOT NULL "
    "AND date(substr(trim(timestamp), 1, 10)) = substr(trim(timestamp), 1, 10)))"
)
_SQL_CHRONO_TS = (
    "CASE WHEN lower(trim(timestamp)) IN ('now', 'subsec') "
    "OR datetime(trim(timestamp)) IS NULL "
    "THEN '1970-01-01 00:00:00' ELSE datetime(trim(timestamp)) END"
)

def _latest_iso_string(values, *, normalized: bool = False) -> "Optional[str]":
    """Return the chronologically latest ISO timestamp string from an iterable.

    Each value is parsed with _parse_iso_datetime_utc (naive values treated
    as UTC; mixed offsets normalized), so selection is by instant, not by
    lexicographic order of the serialized forms. Invalid/empty values are
    skipped with a warning (they cannot influence selection, but silently
    dropping a newer row would stamp the summary with an older instant).

    With ``normalized=False`` the ORIGINAL string of the winner is returned.
    With ``normalized=True`` the winner is returned as a NAIVE UTC ISO string
    (offset stripped after conversion) — REQUIRED for storage in
    ``episodic_memory.timestamp``, because recall's date filters compare
    that column lexicographically: an offset-bearing string sorts wrong on
    both boundaries of its day, and even a "+00:00" suffix breaks parity
    with the naive forms every other producer writes.

    Producer contract (post round-4): in-repo producers stamp
    datetime.now(timezone.utc).replace(tzinfo=None) — naive-UTC — so new
    rows compare exactly against these cutoffs on any host. Rows written
    by pre-fix producers are naive-LOCAL wall time: they skew by the
    writing host's offset (up to ±14h, DST makes it offset±1), bounded
    but not corrected — no data migration. Operators running non-UTC
    hosts should expect trim/consolidation windows on legacy rows to be
    off by the host offset in the direction of the offset's sign.
    """
    latest_dt = None
    latest_raw = None
    for raw in values:
        if not raw:
            continue
        try:
            dt = _parse_iso_datetime_utc(str(raw))
        except (OverflowError, TypeError, ValueError):
            logger.warning(
                "sleep: skipping unparseable source timestamp %r during "
                "latest-instant selection",
                raw,
            )
            continue
        if latest_dt is None or dt > latest_dt:
            latest_dt = dt
            latest_raw = dt.replace(tzinfo=None).isoformat() if normalized else raw
    return latest_raw


_DATE_ONLY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _normalize_valid_until(value: Optional[str]) -> Optional[str]:
    """Canonicalize a caller-supplied ``valid_until`` to aware UTC ISO.

    Offset-bearing ISO timestamps are converted to UTC so comparisons
    against aware-UTC now stay chronologically correct (e.g.
    ``2026-08-15T11:00:00-02:00`` is 13:00Z but sorts before
    ``12:30:00+00:00`` lexically). Only an exact date-only value
    (``YYYY-MM-DD``) keeps its documented pass-through API semantics;
    everything else is parsed chronologically, so a lowercase ``t``
    separator or ``Z`` suffix is normalized too. Unparseable values pass
    through unchanged.
    """
    if value is None:
        return value
    if not isinstance(value, str):
        # Stored/foreign rows can carry non-text valid_until (BLOB or
        # numeric via legacy writers) — including FALSY non-strings
        # (b'', 0, [], {}). _DATE_ONLY_RE.match() raises TypeError on
        # those — AFTER the claim commit in the sleep loop, stranding
        # the whole group; [] and {} also break the import bindings. A
        # non-text value is unparseable by definition: map it to
        # no-expiry instead of raising or passing through.
        return None
    if not value:
        return value
    if _DATE_ONLY_RE.match(value):
        return value
    try:
        return _parse_iso_datetime_utc(value).isoformat()
    except (OverflowError, ValueError, TypeError):
        # year-9999 offset values overflow the datetime arithmetic; treat
        # as unparseable like every other bad value (never raise post-claim)
        return value


def _valid_until_active(valid_until: str, now_iso: str) -> bool:
    """True when ``valid_until`` is strictly in the future of ``now_iso``.

    Both operands are parsed chronologically so offset-bearing stored
    values (e.g. ``2026-08-15T11:00:00-02:00`` = 13:00Z) are not
    misjudged by lexical ordering against aware-UTC now. Naive values
    are treated as UTC, matching ``_normalize_datetime_utc``. An
    unparseable value is treated as expired (False), matching the
    julianday-based SQL predicate where it evaluates to NULL and is
    excluded.
    """
    try:
        return _parse_iso_datetime_utc(valid_until) > _parse_iso_datetime_utc(now_iso)
    except (OverflowError, ValueError, TypeError):
        return False


def _recency_decay(timestamp_str: str, halflife_hours: float = RECENCY_HALFLIFE_HOURS) -> float:
    """Calculate recency decay factor. 1.0 = brand new, ~0.5 = one halflife old.
    
    Exponential decay based on age. Returns 0.5 for unknown/invalid timestamps.
    """
    if not timestamp_str:
        return 0.5  # Unknown age = neutral
    try:
        ts = _parse_iso_datetime_utc(timestamp_str)
        age_hours = (datetime.now(timezone.utc) - ts).total_seconds() / 3600.0
        # A stored timestamp can never be in the future, so the age cannot be negative and the
        # factor cannot exceed 1.0. It can nonetheless *compute* above 1.0: pre-round-4 producers
        # stamped naive LOCAL wall time (see the producer-contract note above
        # ``_parse_iso_datetime_utc``), and those rows are read as UTC, which shifts them by the
        # host offset — on a host with a POSITIVE offset that places them `utcoffset` hours in the
        # future (measured 1.055 at UTC+9). A negative offset does not produce a bonus; it makes
        # the row read older and is penalised twice. decay feeds the score as a multiplier, so
        # >1.0 silently *rewards* a row for being misdated.
        #
        # Clamp the AGE, not the result: `math.exp` overflows to OverflowError once the exponent
        # passes ~709, and a far-future timestamp would then fall into the handler below and
        # report the neutral 0.5 instead of 1.0. max(age, 0) saturates exactly at 1.0 and cannot
        # overflow, for any halflife.
        return math.exp(-max(age_hours, 0.0) / halflife_hours)
    except Exception:
        return 0.5


def _parse_query_time(query_time: Optional[Union[str, datetime]]) -> datetime:
    """Parse query_time parameter into a timezone-aware UTC datetime object.

    - None (or a blank/whitespace-only string) -> current UTC time
    - str  -> parsed from ISO format and normalized to UTC
    - datetime -> normalized to UTC
    Naive values are treated as UTC for backward compatibility.

    A blank string is treated as "unset" for compatibility with callers that
    send ``""`` to mean "omitted" — notably MCP harnesses built against the
    older ``mnemosyne_recall`` schema, which declared ``query_time`` with
    ``"default": ""`` (see #555). Non-string falsey values are still rejected.
    """
    if query_time is None:
        return datetime.now(timezone.utc)
    if isinstance(query_time, str) and not query_time.strip():
        return datetime.now(timezone.utc)
    if isinstance(query_time, datetime):
        return _normalize_datetime_utc(query_time)
    if isinstance(query_time, str):
        # Try ISO format with various precisions
        try:
            return _parse_iso_datetime_utc(query_time)
        except ValueError:
            # Try appending time if only date provided
            try:
                return _parse_iso_datetime_utc(f"{query_time}T00:00:00")
            except ValueError:
                raise ValueError(f"Invalid query_time format: {query_time!r}. Expected ISO datetime string.")
    raise TypeError(f"query_time must be str, datetime, or None; got {type(query_time).__name__}")


# Fast-path timestamp parsing cache
_TS_CACHE: Dict[str, datetime] = {}
_TS_CACHE_MAX = 2000


def _parse_ts_fast(ts: str) -> Optional[datetime]:
    """Parse ISO timestamp with LRU-style cache for performance."""
    if not ts:
        return None
    cached = _TS_CACHE.get(ts)
    if cached is not None:
        return cached
    try:
        dt = _parse_iso_datetime_utc(ts)
    except (OverflowError, ValueError, TypeError):
        return None
    if len(_TS_CACHE) >= _TS_CACHE_MAX:
        _TS_CACHE.clear()
    _TS_CACHE[ts] = dt
    return dt


def _temporal_boost(memory_timestamp_str: str, query_time: datetime,
                    halflife_hours: float = 24.0) -> float:
    """Temporal boost factor based on proximity to query_time.

    Formula: exp(-hours_delta / halflife)
    - memory at query_time -> boost = 1.0
    - memory 1 halflife away -> boost = exp(-1) ≈ 0.368
    - memory 3 halflives away -> boost = exp(-3) ≈ 0.050

    Returns 0.0 for invalid timestamps or future timestamps (clamped to now).
    """
    ts = _parse_ts_fast(memory_timestamp_str)
    if ts is None:
        return 0.0
    query_time = _normalize_datetime_utc(query_time)

    # Clamp future timestamps to query_time (no negative deltas)
    if ts > query_time:
        ts = query_time

    hours_delta = (query_time - ts).total_seconds() / 3600.0
    return math.exp(-hours_delta / halflife_hours)


def _resolve_temporal_halflife(value: Any) -> float:
    """Return the finite, positive temporal half-life used by recall."""
    raw_value = (
        os.environ.get("MNEMOSYNE_TEMPORAL_HALFLIFE_HOURS", "24")
        if value is None
        else value
    )
    try:
        resolved = float(raw_value)
    except (TypeError, ValueError, OverflowError):
        return 24.0
    return resolved if math.isfinite(resolved) and resolved > 0 else 24.0


def _vec_available(conn: sqlite3.Connection) -> bool:
    return _vec_table_available(conn, "vec_episodes")


def _vec_table_available(conn: sqlite3.Connection, table: str) -> bool:
    """Return whether a sqlite-vec virtual table is usable."""
    if not _SQLITE_VEC_AVAILABLE:
        return False
    if table not in {"vec_episodes", "vec_working", "vec_facts"}:
        return False
    try:
        conn.execute(f"SELECT 1 FROM {table} LIMIT 0")
        return True
    except Exception:
        return False


def _vec_table_exists(conn: sqlite3.Connection, table: str) -> bool:
    """Return whether a persistent sqlite-vec table is present in the schema."""
    if table not in {"vec_episodes", "vec_working", "vec_facts"}:
        return False
    return conn.execute(
        "SELECT 1 FROM sqlite_schema WHERE type = 'table' AND name = ?",
        (table,),
    ).fetchone() is not None


def _wm_vec_available(conn: sqlite3.Connection) -> bool:
    return _vec_table_available(conn, "vec_working")


def _extract_and_store_entities(beam: "BeamMemory", memory_id: str, content: str):
    """
    Extract entities from content and store as annotations (post-E6).
    Called internally by remember() when extract_entities=True.

    Pre-E6 wrote to TripleStore with predicate="mentions", which silently
    invalidated prior mentions on the same memory via auto-invalidation
    on (subject, predicate). Post-E6, writes go to AnnotationStore where
    multiple mentions per memory coexist.
    """
    try:
        if not beam._memory_parent_exists(beam.conn, memory_id):
            return
        from mnemosyne.core.entities import extract_entities_regex

        entities = extract_entities_regex(content)
        if not entities:
            return

        # Reuse BeamMemory's shared AnnotationStore (cached on the beam
        # instance, shares the thread-local connection). UNIQUE constraint
        # on (memory_id, kind, value) plus INSERT OR IGNORE makes this
        # idempotent -- re-extraction on duplicate-content writes is a no-op.
        beam.annotations._add_many(
            memory_id=memory_id,
            kind="mentions",
            values=entities,
            source="regex",
            confidence=0.8,
            _write_kind=_SYSTEM_DERIVED_WRITE_CAPABILITY,
        )
    except Exception:
        # Entity extraction is best-effort; never fail remember() because of it
        pass


class _TriplesTransactionLost(sqlite3.OperationalError):
    """The KG insert aborted the transaction for the enclosing memory write."""


@_snapshot_beam_host_llm
def _extract_and_store_facts(
    beam: "BeamMemory", memory_id: str, content: str, source: str = "",
    write_policy=None,
):
    """
    Extract structured facts from content using LLM and store as annotations
    + facts table. Called internally by remember() when extract=True.

    Stores in TWO places:
    1. AnnotationStore with kind="fact" (post-E6; was TripleStore pre-E6)
    2. facts table (structured SPO facts for fact_recall())

    Post-E6 note: writes formerly used TripleStore.add_facts() which
    silently invalidated each prior fact via (subject, predicate) auto-
    invalidation. AnnotationStore.add_many is append-only so all facts
    coexist.
    """
    try:
        if not beam._memory_parent_exists(beam.conn, memory_id):
            return
        from mnemosyne.core.annotations import filter_facts
        from mnemosyne.core.extraction import (
            extract_facts_safe,
            extract_triples_for_beam,
        )
        from mnemosyne.core.filters import current_write_policy

        if write_policy is None:
            write_policy = current_write_policy()
        facts = extract_facts_safe(content)
        kg_triples = extract_triples_for_beam(content)
        if not facts and not kg_triples:
            return

        if facts:
            # Filter to match the legacy filtering applied by TripleStore.add_facts.
            kept = filter_facts(facts)
            if kept:
                beam.annotations.add_many(
                    memory_id=memory_id,
                    kind="fact",
                    values=kept,
                    source=source,
                    confidence=0.7,
                    _write_policy=write_policy,
                )

            # ALSO store every policy-admitted fact in the facts table (new cloud
            # extraction path), preserving the pre-E6 two-store behavior.
            _store_facts_in_table(
                beam, memory_id, content, source, facts, write_policy=write_policy
            )

        # KG triples: the extraction prompt already asks for SPO "kg" items
        # alongside the flat fact categories; extraction.py parses and
        # validates them (non-empty fields, filler rejection, word-safe
        # object truncation). They are written here into the bank's temporal
        # TripleStore (`triples` table) with valid_from=now. Read path:
        # mnemosyne_triple_query.
        if kg_triples:
            # Provenance is pinned: every row here is LLM-derived during
            # consolidation, independent of the memory's own source label.
            _store_kg_triples(beam, kg_triples, "llm_extraction")

    except _TriplesTransactionLost:
        raise
    except Exception as exc:
        # Fact/KG extraction is best-effort; never fail remember() because of it
        logger.debug("_extract_and_store_facts: non-fatal failure: %s", exc)


def _store_kg_triples(beam: "BeamMemory", triples, source: str = "") -> int:
    """
    Write validated LLM-extracted KG triples into the beam's temporal
    TripleStore (the `triples` table in the bank DB).

    - valid_from = now (ISO date precision; TripleStore.query() compares
      ISO date strings, so full timestamps would hide same-day rows).
    - source records provenance ("llm_extraction" when unset).
    - supersede/confidence keep TripleStore defaults (single-current-truth
      per (subject, predicate), confidence 1.0), matching mnemosyne_triple_add.

    Returns the number of triples written. Triples are best-effort unless
    SQLite has already rolled back the enclosing memory write.
    """
    written = 0
    active_conn = None
    try:
        from mnemosyne.core.triples import TripleStore

        # The facade can already hold this bank's write lock. A second
        # connection would wait on the same remember() call to finish.
        conn = beam.conn
        active_conn = conn if isinstance(conn, _BeamConnection) and conn.in_transaction else None
        kg = TripleStore(db_path=beam.db_path, conn=active_conn)
        valid_from = datetime.now().isoformat()[:10]
        for subject, predicate, obj in triples:
            # On the shared connection, keep expiry and replacement together
            # without committing the enclosing write. Standalone stores
            # keep their existing per-triple transaction.
            with _deferred_commits(kg.conn):
                kg.add(
                    subject,
                    predicate,
                    obj,
                    valid_from=valid_from,
                    source=source or "llm_extraction",
                )
            written += 1
    except Exception as exc:
        if active_conn is not None and not active_conn.in_transaction:
            # SQLite can roll back the whole transaction despite the savepoint.
            # Discard its queued commit callbacks and prevent a partial retry.
            active_conn.rollback()
            raise _TriplesTransactionLost(
                "SQLite rolled back the enclosing write during KG extraction"
            ) from exc
        logger.debug("_store_kg_triples: non-fatal failure (%s written): %s",
                     written, exc)
    return written


def _store_facts_in_table(beam: "BeamMemory", memory_id: str,
                          content: str, source: str, facts: list,
                          write_policy=None):
    """Store extracted free-text facts as simple SPO entries in the facts table."""
    import hashlib
    cursor = beam.conn.cursor()
    timestamp = __import__('datetime').datetime.now().isoformat()
    
    from mnemosyne.core.filters import admit_memory_write

    for i, fact_text in enumerate(facts):
        if not admit_memory_write(fact_text, policy=write_policy)[0]:
            continue
        # Derive subject from source, predicate = "stated", object = fact text
        subject = source or "user"
        fact_id = hashlib.sha256(
            f"{memory_id}:fact:{i}:{fact_text[:50]}".encode()
        ).hexdigest()[:24]

        try:
            cursor.execute("""
                INSERT OR IGNORE INTO facts
                (fact_id, session_id, subject, predicate, object,
                 timestamp, source_msg_id, confidence)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                fact_id,
                beam.session_id,
                subject,
                "stated",
                fact_text,
                timestamp,
                memory_id,
                0.7,
            ))
        except Exception:
            continue  # Best-effort per fact
    
    beam.conn.commit()


def _find_memories_by_entity(beam: "BeamMemory", entity_name: str, threshold: float = 0.8) -> List[str]:
    """
    Find memory IDs that mention an entity (or similar entity via fuzzy match).
    Returns list of memory_id strings.

    Post-E6: reads from AnnotationStore. Memories with multiple mentions
    now all surface (silent-destruction bug fixed) -- the pre-E6 path
    against TripleStore returned only the last-written mention per memory
    because of auto-invalidation on (subject, predicate).
    """
    try:
        from mnemosyne.core.entities import find_similar_entities

        # Get all known entities (uses BeamMemory's cached AnnotationStore)
        known_entities = beam.annotations.get_distinct_values("mentions")
        if not known_entities:
            return []

        # Find similar entities
        matches = find_similar_entities(entity_name, known_entities, threshold=threshold)

        # Collect memory IDs for all matched entities
        memory_ids: Set[str] = set()
        for matched_entity, _ in matches:
            results = beam.annotations.query_by_kind("mentions", value=matched_entity)
            for row in results:
                memory_ids.add(row["memory_id"])

        return list(memory_ids)
    except Exception:
        return []


_FACT_MATCH_STOPWORDS: Set[str] = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "could",
    "did", "do", "does", "for", "from", "had", "has", "have", "how", "i",
    "in", "is", "it", "its", "me", "my", "of", "on", "or", "our", "related",
    "should", "that", "the", "their", "there", "this", "to", "totally", "unrelated",
    "use", "uses", "was", "we", "what", "when", "where", "which", "who", "why",
    "with", "you", "your",
    # Conversational glue/pronouns. These caused broad requests like "do not reply
    # to them" to fact-match unrelated policies via overlaps such as "not/they".
    "again", "into", "not", "please", "somewhere", "supposed", "them", "then",
    "they", "whatever",
    # Query/meta words describe the retrieval act, not the user's target.
    # Deployments can extend these with MNEMOSYNE_RECALL_EXTRA_STOPWORDS
    # instead of patching source for local corpora.
    "ask", "asking", "query", "question", "questions", "search", "retrieve", "recall",
}

_extra_recall_stopwords = {
    token.strip().lower()
    for token in re.split(r"[,\s]+", os.environ.get("MNEMOSYNE_RECALL_EXTRA_STOPWORDS", ""))
    if len(token.strip()) >= 3
}
_FACT_MATCH_STOPWORDS.update(_extra_recall_stopwords)

# Unicode-aware recall tokenization.
#
# The previous ASCII-only pattern split words with diacritics, e.g.
# "Stoßlüften" became "sto" + "ften" and "Bürgeramt" became
# "b" + "rgeramt".  That weakened lexical gates and fallback scoring for
# German and other Latin-script languages while dense multilingual embeddings
# still saw the original text.  Keep path/version separators inside tokens
# only when followed by another Unicode alphanumeric char so trailing
# punctuation such as "Bürgeramt:" is not absorbed.
_RECALL_TOKEN_RE = re.compile(r"(?u)[^\W_][\w]*(?:[_.:/+-]+[^\W_][\w]*)*")

_RECALL_SYNONYMS: Dict[str, tuple[str, ...]] = {
    # Small, conservative query expansion for common user-facing wording.
    # These terms fix multi-fact questions whose stored facts use the
    # natural wording of a preference/policy rather than the abstract word
    # in the question (e.g. "branding preference" -> "positioning/wants").
    "branding": ("brand", "positioning", "identity", "wording"),
    "preference": ("prefer", "prefers", "want", "wants", "reject", "rejects", "avoid", "grounded"),
    "professional": ("software", "builder"),
    "url": ("link", "profile"),
    "current": ("now", "live", "latest"),
    "feeling": ("feel", "feels"),
    "imposter": ("self-doubt", "doubt", "insecure"),
}


def _is_meaningful_recall_token(token: str) -> bool:
    """Return whether a token is eligible for lexical recall matching.

    Non-Hangul tokens need >= 3 characters: a shorter English token is almost
    always a function word. Hangul is the opposite — a two-syllable 어절 is a
    complete, high-information noun (백업, 캐시, 포트), so the English rule
    discards exactly the terms a Korean user searches by.
    """
    minimum = 2 if _has_hangul(token) else 3
    return (
        len(token) >= minimum
        and token not in _FACT_MATCH_STOPWORDS
        and not token.isdigit()
    )


from mnemosyne.core.verbatim_ledger import (
    ExclusionSnapshot,
    exclusion_sql,
    resolve_exclusions,
)


def _recall_tokens(text: str) -> List[str]:
    """Meaningful lexical tokens for precision gates and fallback scoring.

    Hangul tokens are particle-stripped here, not at the call sites, so that
    candidate generation and final admission share one normalization contract.
    unicode61 indexes Hangul at whitespace granularity, so a particle stays
    glued to its stem; normalizing only the query side lets ``_fts_search()``
    return a row that ``recall()`` then scores at zero.
    """
    tokens: List[str] = []
    for token in _RECALL_TOKEN_RE.findall(text.lower()):
        if not _is_meaningful_recall_token(token):
            continue
        tokens.append(_strip_ko_josa(token) if _has_hangul(token) else token)
    return tokens


def _hyphen_components(token: str) -> List[str]:
    """Return unique hyphen components eligible for lexical recall matching."""
    if "-" not in token:
        return []
    return list(dict.fromkeys(
        part for part in token.split("-") if _is_meaningful_recall_token(part)
    ))


# Tokens may not start with '-', so _recall_tokens() never captures
# leading-hyphen fragments (e.g. the '-rf' in 'rm -rf'). FTS5 treats a
# leading '-' in a term as the NOT / column-exclusion operator, so those
# fragments must also never reach MATCH verbatim. Components may be shorter
# than the 3-char meaningful gate (e.g. 'rf', or the 'v' in '-v'); they only
# widen FTS candidate generation and lexical units, while precision is still
# enforced downstream by the lexical abstention gates. The lookbehind rejects
# both word characters and '-' so embedded sequences like 'git--rebase' cannot
# start a fragment at the second hyphen. Internal single hyphens remain part of
# a CLI flag (``--dry-run``); the final lookahead rejects malformed doubled
# separators instead of silently truncating them to a different literal.
_HYPHEN_FRAGMENT_RE = re.compile(
    r"(?u)(?<![-\w])-+[^\W_][\w]*(?:-[^\W_][\w]*)*(?![-\w])"
)


def _hyphen_fragment_tokens(text: str) -> List[str]:
    """Return unique components of leading-hyphen fragments in ``text``.

    ``rm -rf`` yields ``['rf']``, ``--force`` yields ``['force']`` and
    ``python -v`` yields ``['v']``. One-character components are kept when
    they are not stopwords or digits so single-letter flags stay recallable.
    Fragments embedded in a word (``git-rebase``) are already covered by
    ``_recall_tokens()`` and are intentionally not matched here.
    """
    tokens: List[str] = []
    for fragment in _HYPHEN_FRAGMENT_RE.findall(text.lower()):
        for part in fragment.split("-"):
            if (
                len(part) >= 1
                and part not in _FACT_MATCH_STOPWORDS
                and not part.isdigit()
            ):
                tokens.append(part)
    return list(dict.fromkeys(tokens))


def _leading_hyphen_fragments(text: str) -> List[str]:
    """Return unique literal leading-hyphen fragment forms in ``text``.

    ``rm -rf`` yields ``['-rf']``, ``--force`` yields ``['--force']`` and
    ``python -v`` yields ``['-v']``. Unlike ``_hyphen_fragment_tokens()``
    which strips the hyphens into bare components, the literal form is kept
    intact so a query for the CLI flag ``--force`` can be distinguished from
    an ordinary occurrence of the word ``force``. Fragments embedded in a
    word (``git-rebase``, ``git--rebase``) are intentionally not matched.
    """
    return list(dict.fromkeys(_HYPHEN_FRAGMENT_RE.findall(text.lower())))


def _literal_flag_bonus(query_lower: str, content: str) -> float:
    """Precision premium for a literal leading-hyphen flag inside ``content``.

    ``_lexical_relevance()`` already scores an exact ``--force`` match above a
    bare ``force`` occurrence, but both live in ``[0, 1]`` and the final rank
    blends keyword relevance with ``importance``. Without a dedicated signal a
    high-importance row that merely uses the word "force" can otherwise rank
    too closely to a low-importance row that literally contains the flag. This
    additive premium is applied where the other recall bonuses live
    (recency/current-state, graph/fact/binary); the final linear-recall
    selection separately rejects bare-component collisions so the precision
    contract does not depend on this fixed amount. The premium requires an
    exact extracted token match on the content side too: ``--force`` never
    matches ``--forceful`` or ``foo--force``. Fragments embedded in a word
    (``git-rebase``) never match, exactly like ``_leading_hyphen_fragments()``.
    """
    if not query_lower or not content:
        return 0.0
    literals = _leading_hyphen_fragments(query_lower)
    if not literals:
        return 0.0
    content_literals = set(_leading_hyphen_fragments(content.lower()))
    return 0.3 if set(literals) & content_literals else 0.0


# Symbolic code names (C++, C#, F#, g++) contain + or #. They must not go
# through the FTS5 MATCH builder: unicode61 tokenizes C++ down to the single
# character "c", so a quoted "c++" term matches every row containing a bare
# "c" token, drowning real matches in noise. They are admitted only in the
# lexical layer, which compares the literal symbolic form (c++ == c++) on
# both sides. Pure symbolic queries therefore produce zero FTS terms and
# fall back to the bounded recent-row scoring path, matching exact-only, as
# agreed for the #744 contract.
_SYMBOLIC_CODE_RE = re.compile(r"(?u)(?<![A-Za-z0-9_])[A-Za-z]+(?:\+\+|#+)[0-9]*(?![A-Za-z0-9_])")


def _symbolic_code_tokens(text: str) -> List[str]:
    """Return unique symbolic code tokens in ``text``.

    ``C++`` yields ``['c++']``, ``c#`` yields ``['c#']`` and ``g++`` yields
    ``['g++']``. ``a+b`` (arithmetic) is rejected because a single ``+`` is
    not a symbolic code name; ``git-rebase`` and ``node_modules`` contain
    neither ``++`` nor ``#`` and are intentionally not matched here.
    """
    return list(dict.fromkeys(_SYMBOLIC_CODE_RE.findall(text.lower())))


def _component_unit_weight(components: Sequence[str]) -> int:
    """Return the lexical-unit weight for a token's hyphen components."""
    return len(components) if len(components) >= 2 else 1


def _expand_hyphenated_tokens(tokens: List[str]) -> List[str]:
    """Keep hyphenated tokens and add their meaningful components.

    The full compound remains available for precise matches. Components make
    differently-hyphenated forms such as ``orion-telemetrie`` and
    ``orion-gateway ... telemetrie`` comparable at the lexical gate.
    Other structured separators (paths, versions, identifiers) stay intact.
    """
    expanded: List[str] = []
    seen: Set[str] = set()
    for token in tokens:
        # Preserve existing token semantics. Only newly exposed hyphen
        # components need the same filtering as _recall_tokens.
        if token not in seen:
            seen.add(token)
            expanded.append(token)
        for candidate in _hyphen_components(token):
            if candidate not in seen:
                seen.add(candidate)
                expanded.append(candidate)
    return expanded


def _is_bare_literal_flag_collision(query: str, content: str) -> bool:
    """Return whether ``content`` only has a bare component of a query flag.

    A literal query such as ``--force`` must not degrade into an ordinary
    search for the word ``force`` when configurable weights favor importance.
    Exact literal matches remain eligible. Prefixes and embedded forms such as
    ``--forceful`` and ``foo--force`` are not exact literals; only the latter
    is a bare-component collision because it still exposes the word ``force``.
    """
    if not query or not content:
        return False
    query_literals = set(_leading_hyphen_fragments(query.lower()))
    if not query_literals:
        return False
    content_lower = content.lower()
    missing_literals = query_literals - set(_leading_hyphen_fragments(content_lower))
    if not missing_literals:
        return False
    bare_components = {
        component
        for literal in missing_literals
        for component in _hyphen_fragment_tokens(literal)
    }
    content_components = set(re.findall(r"(?u)[^\W_]+", content_lower))
    return bool(bare_components & content_components)


def _expanded_query_tokens(tokens: List[str]) -> List[str]:
    """Return query tokens plus a bounded synonym expansion.

    Expansion is query-side only and de-duplicated in order. It broadens FTS
    candidate generation without lowering the lexical abstention gate.
    """
    expanded: List[str] = []
    seen: Set[str] = set()
    for token in _expand_hyphenated_tokens(tokens):
        for candidate in (token, *_RECALL_SYNONYMS.get(token, ())):
            if candidate not in seen:
                seen.add(candidate)
                expanded.append(candidate)
    return expanded


def _minimum_recall_relevance(query_tokens: List[str]) -> float:
    """Raise the lexical gate for broad natural-language queries.

    One matching real word is enough for short lookup-style queries, but not
    for broad nonsense strings like "purple bicycle quantum oatmeal".

    ``MNEMOSYNE_LEXICAL_GATE_MIN`` (float 0.0–1.0) overrides the gate entirely,
    defaulting to the historical thresholds when unset. Setting it to 0.0 admits
    purely-vector candidates (recall-first); the default keeps today's behaviour
    so existing users are unaffected unless they opt in. The env is read on every
    call so operators can tune it without restarting.
    """
    env = os.environ.get("MNEMOSYNE_LEXICAL_GATE_MIN")
    if env is not None:
        try:
            value = float(env)
        except ValueError:
            pass  # fall through to the default thresholds
        else:
            if math.isfinite(value):
                return min(max(value, 0.0), 1.0)
            # NaN / +/-inf fall through to the default thresholds
    if len(query_tokens) >= 4:
        return 0.3
    if len(query_tokens) == 3:
        return 0.5
    return 0.15


_CURRENT_STATE_QUERY_TOKENS = {"current", "currently", "latest", "now", "newer"}
_CURRENT_STATE_CONTENT_TOKENS = {"current", "currently", "latest", "newer", "updated"}


def _current_state_recency_bonus(query_tokens: List[str], content: str) -> float:
    """Small tie-breaker for "what is true now/currently" queries.

    Hybrid lexical scoring can leave stale and corrected facts nearly tied when
    both share the same subject/action terms. Only add a bounded bonus when the
    query asks for current state and the row itself carries an explicit
    current-state marker; this keeps ordinary recall ranking unchanged.
    """
    if not (_CURRENT_STATE_QUERY_TOKENS & set(query_tokens)):
        return 0.0
    content_tokens = set(_recall_tokens(content))
    if _CURRENT_STATE_CONTENT_TOKENS & content_tokens:
        return 0.04
    return 0.0


def _fact_match_tokens(text: str) -> Set[str]:
    """Return meaningful tokens for strict fact matching."""
    return set(_recall_tokens(text))


_HAN_RUN_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]+")
_KATAKANA_TERM_RE = re.compile(r"[ァ-ヺー]{2,}")


def _is_han_char(ch: str) -> bool:
    """Return whether *ch* is a CJK Unified Ideograph or Extension A character."""
    return "\u4e00" <= ch <= "\u9fff" or "\u3400" <= ch <= "\u4dbf"


def _is_cjk_char(ch: str) -> bool:
    """Return whether *ch* is a CJK Unified/Ext-A, Kana, or Hangul character."""
    return (
        _is_han_char(ch)
        or "\u3040" <= ch <= "\u30ff"
        or "\uac00" <= ch <= "\ud7af"
    )


def _contains_spaceless_cjk(text: str) -> bool:
    return any(_is_cjk_char(ch) for ch in text)


def _env_bounded_float(name: str, default: float) -> float:
    """Parse a bounded float env var in [0.0, 1.0], returning *default* on unset/invalid."""
    env = os.environ.get(name)
    if env is None:
        return default
    try:
        value = float(env)
    except ValueError:
        return default
    if not math.isfinite(value):
        return default
    return min(max(value, 0.0), 1.0)


def _wm_vec_weight() -> float:
    """Working-memory vector blend weight (``MNEMOSYNE_WM_VEC_WEIGHT``, default 0.20)."""
    return _env_bounded_float("MNEMOSYNE_WM_VEC_WEIGHT", 0.20)


def _wm_sem_gate() -> float:
    """Working-memory semantic gate threshold (``MNEMOSYNE_WM_SEM_GATE``, default 0.0 = off)."""
    return _env_bounded_float("MNEMOSYNE_WM_SEM_GATE", 0.0)


def _wm_cjk_bigram_enabled() -> bool:
    """Whether the working-memory lexical fallback uses CJK bigrams."""
    return _env_truthy("MNEMOSYNE_WM_CJK_BIGRAM")


def _cjk_lexical_terms(text: str) -> set[str]:
    """Extract adjacent Han bigrams and complete Katakana terms."""
    han_bigrams = {a + b for run in _HAN_RUN_RE.findall(text) for a, b in zip(run, run[1:])}
    return han_bigrams.union(_KATAKANA_TERM_RE.findall(text))


def _cjk_bigram_score(
    q_chars: FrozenSet[str],
    q_bigrams: FrozenSet[str],
    content_lower: str,
    q_lexical_terms: FrozenSet[str],
) -> float:
    """Score CJK overlap with a query coverage floor for corroborated lexical matches."""
    if not q_chars:
        return 0.0
    c_chars = [ch for ch in content_lower if _is_cjk_char(ch)]
    if not c_chars:
        return 0.0
    if not q_bigrams or len(c_chars) < 2:
        c_set = set(c_chars)
        return len(q_chars & c_set) / len(q_chars | c_set)
    c_bg = {c_chars[i] + c_chars[i + 1] for i in range(len(c_chars) - 1)}
    jaccard = len(q_bigrams & c_bg) / len(q_bigrams | c_bg)
    if len(c_bg) <= len(q_bigrams) or len(q_lexical_terms) < 2:
        return jaccard
    matches = len(q_lexical_terms & _cjk_lexical_terms(content_lower))
    # A note with more distinct bigrams than the query can dilute a relevant
    # passage. Require two complete lexical matches before crediting query coverage.
    return max(jaccard, matches / len(q_lexical_terms)) if matches >= 2 else jaccard


def _cjk_bigram_relevance(query_lower: str, content_lower: str) -> float:
    """Character-bigram similarity over CJK characters in [0.0, 1.0].

    Replaces the unigram character-set overlap fallback when
    ``MNEMOSYNE_WM_CJK_BIGRAM`` is enabled, preventing common kana/particles
    from saturating lexical relevance on unrelated Japanese/CJK text.
    """
    q_chars = [ch for ch in query_lower if _is_cjk_char(ch)]
    if not q_chars:
        return 0.0
    q_bg = (
        frozenset(q_chars[i] + q_chars[i + 1] for i in range(len(q_chars) - 1))
        if len(q_chars) >= 2
        else frozenset()
    )
    return _cjk_bigram_score(
        frozenset(q_chars), q_bg, content_lower, frozenset(_cjk_lexical_terms(query_lower)),
    )


def _cjk_fts_terms(text: str) -> List[str]:
    """Generate FTS-safe terms for CJK text.

    The default unicode61 tokenizer indexes each CJK character as an
    individual token. Unquoted character terms match directly. Bigrams
    are quoted as phrases for multi-character matching.
    """
    cjk_chars = [ch for ch in text if _is_cjk_char(ch)]
    if not cjk_chars:
        return []
    terms: List[str] = []
    seen: Set[str] = set()
    for ch in cjk_chars:
        if ch not in seen:
            seen.add(ch)
            terms.append(ch)  # bare unigram matches individual token
    for i in range(len(cjk_chars) - 1):
        bigram = cjk_chars[i] + cjk_chars[i + 1]
        if bigram not in seen:
            seen.add(bigram)
            terms.append(f'"{bigram}"')  # quoted bigram phrase match
    return terms


@dataclass(frozen=True)
class _LexicalQuery:
    """Query side of ``_lexical_relevance()``, prepared once per recall.

    None of these fields depend on the candidate row. Deriving them inside
    the per-row scorer re-scanned the whole query string for every row, and
    the Hangul check on ``query_lower`` ran once per unmatched token per row,
    so a multi-KB query stalled recall for seconds (#1124).
    """

    query_lower: str
    tokens: Tuple[str, ...]
    token_set: FrozenSet[str]
    component_groups: Tuple[Tuple[str, ...], ...]
    token_has_hangul: Tuple[bool, ...]
    lexical_unit_count: int
    query_cjk: FrozenSet[str]
    cjk_bigram_chars: Optional[FrozenSet[str]]
    cjk_bigrams: FrozenSet[str]
    cjk_lexical_terms: FrozenSet[str]
    short_han_terms: FrozenSet[str]
    short_stems: FrozenSet[str]
    has_hangul: bool
    has_cyrillic: bool
    # 4-character grams per query token, filled on first use by
    # ``_substring_overlap()``. Total size is bounded by the query length.
    grams: Dict[str, FrozenSet[str]] = field(default_factory=dict, compare=False)

    @property
    def matchable(self) -> bool:
        """False when no row can score above 0.0 for this query."""
        return bool(self.tokens or self.query_cjk)


@dataclass(frozen=True)
class _LexicalContent:
    """Content side of ``_lexical_relevance()``; independent of the query.

    ``base_tokens`` is ``set(_recall_tokens(content_lower))``, the set the
    working-memory multi-hit pre-pass needs, so one preparation serves both
    that pass and the score of the same row.
    """

    content_lower: str
    base_tokens: FrozenSet[str]
    tokens: FrozenSet[str]
    # Tokens of 4+ characters: NUL-joined, and indexed by their first four
    # characters. No recall token contains NUL, so ``token in long_joined``
    # holds exactly when the token sits inside one of them.
    long_tokens: FrozenSet[str]
    long_joined: str
    long_by_prefix: Dict[str, Tuple[str, ...]]
    long_prefixes: FrozenSet[str]


def _substring_overlap(query: "_LexicalQuery", token: str, content: "_LexicalContent") -> bool:
    """``any(token in c or c in token for c in content tokens if len(c) >= 4)``.

    ``c in token`` needs ``c[:4]`` among the 4-character grams of ``token``,
    so only content tokens under a shared gram are compared.
    """
    if "\0" in token:
        return any(
            token in ctoken or ctoken in token for ctoken in content.long_tokens
        )
    if token in content.long_joined:
        return True
    grams = query.grams.get(token)
    if grams is None:
        grams = query.grams[token] = frozenset(
            token[start:start + 4] for start in range(len(token) - 3)
        )
    if grams.isdisjoint(content.long_prefixes):
        return False
    return any(
        ctoken in token
        for gram in grams.intersection(content.long_prefixes)
        for ctoken in content.long_by_prefix[gram]
    )


def _prepare_lexical_query(
    query_tokens: Sequence[str],
    query_lower: str = "",
    *,
    cjk_bigram: bool = False,
) -> _LexicalQuery:
    """Build the row-independent inputs of ``_lexical_relevance()``."""
    query_cjk = {ch for ch in query_lower if _is_cjk_char(ch)}
    query_tokens = list(query_tokens)
    if query_lower:
        query_tokens = [*query_tokens, *_hyphen_fragment_tokens(query_lower)]
        query_tokens = [*query_tokens, *_symbolic_code_tokens(query_lower)]
        # The literal leading-hyphen form (e.g. "--force") is a distinct
        # token from its bare component ("force"): a row that literally
        # contains the flag must score higher than one with only the bare
        # word. Deduplicate so a fragment whose component is also a plain
        # word (query_lower="_force" -> "force") is not double-counted.
        query_tokens = [*query_tokens, *_leading_hyphen_fragments(query_lower)]
        query_tokens = list(dict.fromkeys(query_tokens))
    short_han_terms: FrozenSet[str] = frozenset()
    if query_tokens and query_cjk:
        token_chars = {ch for token in query_tokens for ch in token}
        # Keep discarded Han terms as literal runs. Adding their characters
        # to query_cjk would admit partial pairs, dilute other CJK scores,
        # and mask the Cyrillic fallback. Stripped Hangul stays excluded.
        discarded_cjk = query_cjk - token_chars
        if discarded_cjk:
            short_han_terms = frozenset(
                run for run in _HAN_RUN_RE.findall(query_lower)
                if len(run) <= 2 and not discarded_cjk.isdisjoint(run)
            )
        query_cjk &= token_chars
    # Callers pass raw _recall_tokens() output. Count each compound's
    # meaningful components as separate lexical units so they can match a
    # differently-hyphenated fact without outweighing the rest of the query.
    component_groups = tuple(
        tuple(_hyphen_components(token)) for token in query_tokens
    )
    lexical_unit_count = sum(
        _component_unit_weight(components) for components in component_groups
    )
    # `_recall_tokens()` reads its length floor off the surface form and then
    # strips the particle that earned it: `AI가` clears the two-character
    # Hangul floor and leaves `ai`, while a standalone `AI` in the content is
    # measured against the three-character Latin floor and dropped. The two
    # sides disagree about the same word. `_fts_query_terms()` emits `"ai"*`
    # either way, so admission has to be able to credit a stem the query
    # actually asked for -- otherwise `_fts_search()` returns the row as its
    # top candidate and `recall()` scores it below the gate. Only stems the
    # query names are admitted, so the global precision gates that share
    # `_recall_tokens()` keep their current floor.
    short_stems = frozenset(
        token for token in query_tokens
        if len(token) < 3 and not _has_hangul(token)
    )
    has_hangul = _has_hangul(query_lower)
    cjk_bigram_chars: Optional[FrozenSet[str]] = None
    cjk_bigrams: FrozenSet[str] = frozenset()
    cjk_lexical_terms: FrozenSet[str] = frozenset()
    if query_cjk and cjk_bigram:
        cjk_bigram_query = query_lower
        if has_hangul:
            # Use the same token boundaries and particle stripping as lexical recall.
            # Keep raw Han and Kana, including short terms absent from recall tokens.
            cjk_bigram_query = _RECALL_TOKEN_RE.sub(
                lambda match: _strip_ko_josa(match[0]) if _has_hangul(match[0]) else match[0],
                query_lower,
            )
        q_chars = [ch for ch in cjk_bigram_query if _is_cjk_char(ch)]
        cjk_bigram_chars = frozenset(q_chars)
        if len(q_chars) >= 2:
            cjk_bigrams = frozenset(
                q_chars[i] + q_chars[i + 1] for i in range(len(q_chars) - 1)
            )
            cjk_lexical_terms = frozenset(_cjk_lexical_terms(cjk_bigram_query))
    return _LexicalQuery(
        query_lower=query_lower,
        tokens=tuple(query_tokens),
        token_set=frozenset(query_tokens),
        component_groups=component_groups,
        token_has_hangul=tuple(_has_hangul(token) for token in query_tokens),
        lexical_unit_count=lexical_unit_count,
        query_cjk=frozenset(query_cjk),
        cjk_bigram_chars=cjk_bigram_chars,
        cjk_bigrams=cjk_bigrams,
        cjk_lexical_terms=cjk_lexical_terms,
        short_han_terms=short_han_terms,
        short_stems=short_stems,
        has_hangul=has_hangul,
        has_cyrillic=_has_cyrillic(query_lower),
    )


def _prepare_lexical_content(content: str) -> _LexicalContent:
    """Build the query-independent token sets of one candidate's content."""
    content_lower = content.lower()
    base_tokens = frozenset(_recall_tokens(content_lower))
    content_tokens = set(base_tokens)
    # Leading-hyphen fragments are invisible to _recall_tokens() (a token
    # must start with a word character); admit their components on both
    # sides so shell-style queries like "rm -rf" are not silently missed.
    content_tokens.update(_hyphen_fragment_tokens(content_lower))
    # Symbolic code names (C++, C#, g++) are invisible to _recall_tokens()
    # (a token must start with a word character); admit the literal symbolic
    # form on both sides so exact-only symbolic queries still match.
    content_tokens.update(_symbolic_code_tokens(content_lower))
    # Admit the literal leading-hyphen form on the content side too, so an
    # exact "--force" match is a distinct lexical unit from a bare "force".
    content_tokens.update(_leading_hyphen_fragments(content_lower))
    # Structured MEMORIA contexts often encode keys as snake_case
    # (telemetry_api_latency_ms). Split separators so natural-language
    # queries get full lexical credit for the same fact.
    expanded_content_tokens = set(content_tokens)
    for token in list(content_tokens):
        expanded_content_tokens.update(
            part for part in re.split(r"[_:/.-]+", token)
            if _is_meaningful_recall_token(part)
        )
    long_tokens = frozenset(t for t in expanded_content_tokens if len(t) >= 4)
    long_by_prefix: Dict[str, List[str]] = {}
    for long_token in long_tokens:
        long_by_prefix.setdefault(long_token[:4], []).append(long_token)
    return _LexicalContent(
        content_lower=content_lower,
        base_tokens=base_tokens,
        tokens=frozenset(expanded_content_tokens),
        long_tokens=long_tokens,
        long_joined="\0".join(long_tokens),
        long_by_prefix={
            prefix: tuple(group) for prefix, group in long_by_prefix.items()
        },
        long_prefixes=frozenset(long_by_prefix),
    )


def _lexical_relevance(query_tokens: List[str], content: str, query_lower: str = "") -> float:
    """Conservative lexical score in [0, 1]. Returns 0 for no real token overlap.

    This replaces the old character-overlap fallback for normal spaced text.
    Character overlap is only useful for CJK/spaceless text; in English it made
    nonsense queries retrieve unrelated high-importance memories.

    One-shot form. ``recall()`` prepares the query once and each candidate's
    content once, then calls ``_prepared_lexical_relevance()``; both forms
    return the same float.
    """
    return _lexical_relevance_for_query(
        _prepare_lexical_query(
            query_tokens, query_lower, cjk_bigram=_wm_cjk_bigram_enabled()
        ),
        content,
    )


def _lexical_relevance_for_query(query: _LexicalQuery, content: str) -> float:
    """Score raw ``content`` against a prepared query.

    Content is tokenized only when the query can match at all, so an
    unmatchable query costs nothing per row.
    """
    if not query.matchable:
        return 0.0
    return _prepared_lexical_relevance(query, _prepare_lexical_content(content))


def _prepared_lexical_relevance(query: _LexicalQuery, content: _LexicalContent) -> float:
    """``_lexical_relevance()`` over a prepared query and prepared content."""
    query_tokens = query.tokens
    query_lower = query.query_lower
    query_cjk = query.query_cjk
    content_lower = content.content_lower
    if not query.matchable:
        return 0.0
    content_tokens = content.tokens
    if query.short_stems:
        stem_hits = query.short_stems.intersection(
            _RECALL_TOKEN_RE.findall(content_lower)
        )
        if stem_hits:
            content_tokens = content_tokens | stem_hits
    if not (content_tokens or query_cjk or query.short_han_terms):
        return 0.0
    lexical_unit_count = query.lexical_unit_count
    exact = 0.0
    partial = 0.0
    for token, components, token_has_hangul in zip(
        query_tokens, query.component_groups, query.token_has_hangul, strict=True
    ):
        if token in content_tokens:
            exact += _component_unit_weight(components)
            continue
        if token_has_hangul and any(
            ctoken.startswith(token) for ctoken in content_tokens
        ):
            # Korean inflects by suffixing, and `_strip_ko_josa()` trims only
            # particles -- verb and adjective endings stay attached, so a
            # document says `보관한다` where the query says `보관`. FTS already
            # matches those via the `"stem"*` prefix term; admission has to use
            # the same rule, or `_fts_search()` returns the row as its top
            # candidate and `recall()` then scores it below the gate.
            #
            # A prefix hit must NOT earn the same credit as a normalized exact
            # hit. `_strip_ko_josa()` is fixed-point, so the uninflected query
            # `바나나` normalizes to `바나`: the intended row (`바나나` ->
            # `바나`) lands on the exact branch above, while `바나나우유` and
            # `바나나맛` only prefix-match here. Paying both in full tied the
            # distractors with the target at relevance 1.0 and ranked them
            # ahead of it (upstream review of #896). Discounting this branch
            # restores the ordering without dropping the row: the discounted
            # score still clears every `_minimum_recall_relevance()` floor
            # (0.15 / 0.3 / 0.5), so `보관` still admits `보관한다`.
            exact += _component_unit_weight(components) * _HANGUL_PREFIX_MATCH_WEIGHT
            continue

        component_hits = sum(part in content_tokens for part in components)
        if len(components) >= 2 and component_hits >= 2:
            # A differently-hyphenated fact must share at least two meaningful
            # components. One generic component (e.g. "gateway") is not enough.
            exact += component_hits
            continue
        if components:
            # Reached when there are fewer than two meaningful components, or
            # when fewer than two components match. Keep only an exact full
            # token match; insufficient overlap must not gain synonym or
            # substring fallback credit.
            continue

        synonyms = _RECALL_SYNONYMS.get(token, ())
        if synonyms and any(syn in content_tokens for syn in synonyms):
            partial += 0.75
            continue
        if (
            len(token) >= 4
            # A Hangul-bearing query widens every term to a `"stem"*` prefix
            # in `_fts_query_terms()`, because unicode61 glues the particle
            # onto a Latin word too (`ModelForge가` is one index token). That
            # is candidate generation only. Admission must not follow it: the
            # recall tokenizer splits on the script boundary, so a document
            # saying `ModelForge가` already yields the token `modelforge` and
            # lands on the exact branch above. The only thing this substring
            # test adds for a pure Latin stem is normally an unrelated
            # longer word -- `ModelForgeXYZ` scored 0.2 against the 0.15
            # floor and surfaced as a false hit for `ModelForge가`
            # (upstream review of #896). Closing it is safe rather than
            # free: `_RECALL_TOKEN_RE` joins on `[_.:/+-]`, so a stem like
            # `lifecycle` reaches `lifecycle.log` only here. FTS5 does cut
            # on those characters, so candidate generation still returns
            # the row and its remaining tokens carry it over the gate.
            and not (query.has_hangul and not token_has_hangul)
            and _substring_overlap(query, token, content)
        ):
            partial += 0.4

    if query.has_hangul:
        # A raw substring test has no token boundary, so `바나나` "fully
        # matches" `바나나우유` and the bonus alone saturates `score` at the
        # 1.0 cap -- hiding the prefix discount above and tying the compound
        # with the word the query named (upstream review of #896).
        #
        # For Hangul this term is either redundant or wrong. `_strip_ko_josa()`
        # is fixed-point, so when the query string really does appear as a word
        # the content token normalizes to the same stem, the exact branch
        # already fires, and `exact / lexical_unit_count` is 1.0 on its own.
        # The only case the substring test adds is a match landing mid-token.
        # Requiring the normalized tokens instead keeps the bonus where it was
        # earned and drops it where it was an artifact.
        full_match = (
            1.0 if query_tokens and query.token_set <= content_tokens else 0.0
        )
    else:
        full_match = 1.0 if query_lower and query_lower in content_lower else 0.0
    token_hits = exact + partial + full_match
    score = token_hits / max(lexical_unit_count, 1)

    if score == 0.0:
        if query_cjk:
            if query.cjk_bigram_chars is not None:
                score = _cjk_bigram_score(
                    query.cjk_bigram_chars, query.cjk_bigrams, content_lower, query.cjk_lexical_terms,
                )
            else:
                content_cjk = {ch for ch in content_lower if _is_cjk_char(ch)}
                score = len(query_cjk & content_cjk) / len(query_cjk)
        elif query.has_cyrillic:
            # Cyrillic inflected forms (тёмная/тёмную, резервная/резервное)
            # defeat exact token matching. _cyrillic_score uses trigram
            # Jaccard, which handles inflection correctly. The scoring
            # pipeline already uses _cyrillic_like_search for candidate
            # generation; this keeps the relevance gate consistent.
            score = _cyrillic_score(query_lower, content_lower)

    if query.short_han_terms and score < 1.0:
        exact_han_matches = sum(term in content_lower for term in query.short_han_terms)
        # Combine complete Han terms with token evidence while preserving
        # any stronger score from an existing path.
        mixed_units = lexical_unit_count + len(query.short_han_terms)
        score = max(score, (token_hits + exact_han_matches) / mixed_units)

    return min(score, 1.0)


def _strict_fact_matches(query: str, fact_text: str) -> bool:
    """Conservative fact matching for natural-language recall queries.

    The legacy fact matcher accepts any query token as a substring of the
    fact. That makes stopwords like "where"/"the"/"use" retrieve unrelated
    facts. The strict matcher keeps exact phrase/path/domain matches, then
    requires multiple meaningful token overlaps (or one very distinctive
    path/domain-like token) before admitting a fact candidate.
    """
    query_lower = query.lower().strip()
    fact_lower = fact_text.lower().strip()
    if not query_lower or not fact_lower:
        return False

    if query_lower in fact_lower:
        return True

    query_tokens = _fact_match_tokens(query_lower)
    fact_tokens = _fact_match_tokens(fact_lower)
    if not query_tokens or not fact_tokens:
        return False

    overlap = query_tokens & fact_tokens
    if len(overlap) >= 2:
        return True

    # Allow a single highly distinctive exact token, but not arbitrary words.
    if len(overlap) == 1:
        token = next(iter(overlap))
        # Long structured tokens (paths/domains/identifiers) are very distinctive
        # even inside a longer query.
        if len(token) >= 8 and any(c in token for c in (".", "/", ":", "-", "_")):
            return True
        # Medium tokens (5+ chars) are useful for direct lookup-style fact queries
        # like "hermes" or "python". They are NOT enough for broad natural-language
        # queries: one shared word such as "public", "context", or "reply" should
        # not cause an unrelated high-importance fact to enter recall.
        if len(query_tokens) <= 2:
            return len(token) >= 5
        return False

    return False


def _raw_fact_matches_short_subject_lookup(
    query_terms: Set[str], subject: str, predicate: str,
) -> bool:
    """Recognize a short subject plus its verb in the raw-fact LIKE fallback."""
    subject_term = subject.strip().lower()
    if len(query_terms) != 2 or not (3 <= len(subject_term) <= 4 and subject_term in query_terms):
        return False

    verb = next(iter(query_terms - {subject_term}))
    if not (verb.isascii() and verb.isalpha()):
        return False
    predicate_head = _RECALL_TOKEN_RE.search(predicate.lower().replace("_", " "))
    if predicate_head is None:
        return False

    # Match the leading predicate word, including forms such as works_at.
    if re.search(r"[^aeiou]y$", verb):
        inflected = f"{verb[:-1]}ies"
    elif verb.endswith(("ch", "sh", "ss", "x", "z", "o")):
        inflected = f"{verb}es"
    else:
        inflected = f"{verb}s"
    return predicate_head[0] in (verb, inflected)


def _find_memories_by_fact(beam: "BeamMemory", query: str) -> List[str]:
    """
    Find memory IDs that have extracted facts matching the query.
    Does simple keyword matching against stored fact annotations.
    Returns list of memory_id strings.

    Post-E6: reads from AnnotationStore. Memories with multiple extracted
    facts now all surface (silent-destruction bug fixed).
    """
    try:
        # Get all fact annotations (uses BeamMemory's cached AnnotationStore)
        all_facts = beam.annotations.query_by_kind("fact")
        if not all_facts:
            return []

        query_lower = query.lower()
        query_words = set(query_lower.split())
        strict_fact_match = not _env_truthy("MNEMOSYNE_LENIENT_FACT_MATCH")

        # Simple keyword matching against fact text
        memory_ids: Set[str] = set()
        for fact_row in all_facts:
            fact_text = fact_row.get("value", "").lower()
            if strict_fact_match:
                if _strict_fact_matches(query_lower, fact_text):
                    memory_ids.add(fact_row["memory_id"])
            # Check if any query word appears in the fact
            elif any(word in fact_text for word in query_words):
                memory_ids.add(fact_row["memory_id"])
            # Also check if the full query is a substring of the fact
            elif query_lower in fact_text:
                memory_ids.add(fact_row["memory_id"])

        return list(memory_ids)
    except Exception:
        return []


def _in_memory_vec_search(conn: sqlite3.Connection, query_embedding: np.ndarray, k: int = 20) -> List[Dict]:
    """Fallback vector search using memory_embeddings table + numpy cosine similarity."""
    if np is None:
        return []
    cursor = conn.cursor()
    # Join with episodic_memory (not memories) since that's where BEAM stores consolidated data
    cursor.execute("""
        SELECT em.rowid AS rowid, me.memory_id, me.embedding_json
        FROM memory_embeddings me
        JOIN episodic_memory em ON me.memory_id = em.id
        LIMIT 10000
    """)
    rows = cursor.fetchall()
    if not rows:
        return []

    query_norm = np.linalg.norm(query_embedding)
    if query_norm == 0:
        return []
    query_unit = query_embedding / query_norm

    results = []
    for row in rows:
        try:
            vec = np.array(json.loads(row["embedding_json"]), dtype=np.float32)
            vec_norm = np.linalg.norm(vec)
            if vec_norm == 0:
                continue
            sim = float(np.dot(query_unit, vec / vec_norm))
            # Convert similarity to distance-like metric (1 - sim) for
            # consistent ranking. Clamp at 0: float error on near-identical
            # vectors can push sim a hair above 1.0, and a negative distance
            # would be rejected as non-finite/negative by _vec_distance_sim
            # (abstain 0.0) — silently zeroing the best match.
            results.append({"rowid": row["rowid"], "distance": max(0.0, 1.0 - sim)})
        except Exception:
            continue

    results.sort(key=lambda x: x["distance"])
    return results[:k]


def _effective_vec_type(conn: sqlite3.Connection, table: str = "vec_episodes") -> str:
    """Re-detect the actual vector type used by a vec0 table.

    Each vec0 virtual table (vec_episodes, vec_working, vec_facts) can
    have a different quantization type if the database was created under
    different MNEMOSYNE_VEC_TYPE settings over time. Reading only
    vec_episodes leads to type mismatches that silently break inserts
    and searches on other tables.
    """
    if not _vec_available(conn):
        return "float32"
    try:
        row = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name=?",
            (table,)
        ).fetchone()
        return _vec_type_from_ddl(row)
    except Exception:
        logger.info("Regex extraction failed, skipping", exc_info=True)
    return "float32"


def _vec_type_from_ddl(row) -> str:
    """Classify a vec0 table's quantization type from its sqlite_master row."""
    if row and "int8" in row[0]:
        return "int8"
    if row and "bit" in row[0]:
        return "bit"
    return "float32"


def _vec_table_type_strict(conn: sqlite3.Connection, table: str = "vec_episodes") -> str:
    """Read a vec0 table's declared quantization type, propagating errors.

    Unlike ``_effective_vec_type`` (which swallows every lookup failure and
    falls back to float32), this is for the episodic KNN path where only a
    confirmed query-vector dimension mismatch may degrade: a lock, I/O, or
    corruption failure while reading the schema must surface unchanged, not
    resurface later as a misleading vector-type/dimension error.
    """
    row = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type='table' AND name=?",
        (table,),
    ).fetchone()
    return _vec_type_from_ddl(row)


def _dim_from_ddl(sql: str) -> Optional[int]:
    """Parse a vec0 table's declared embedding dimension from its DDL."""
    match = re.search(r"\[(\d+)\]", sql)
    return int(match.group(1)) if match else None


def _vec_table_dim_strict(conn: sqlite3.Connection, table: str = "vec_episodes") -> Optional[int]:
    """Read a vec0 table's declared embedding dimension, propagating errors.

    Unlike ``_existing_vec_dim`` (which swallows sqlite3.Error and returns
    None), a failed schema read here surfaces: the episodic KNN's mismatch
    classification must not silently discard a real storage failure behind
    the KNN exception. Returns None when a successful read finds no table
    or no declared dimension; only the read failure itself propagates.
    """
    row = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type='table' AND name=?",
        (table,),
    ).fetchone()
    if not row or not row[0]:
        return None
    return _dim_from_ddl(row[0])


def _vec_insert(
    conn: sqlite3.Connection, rowid: int, embedding: List[float], *, commit: bool = True
):
    """Insert embedding into the episodic sqlite-vec table."""
    _vec_table_insert(conn, "vec_episodes", rowid, embedding, commit=commit)


def _vec_table_insert(conn: sqlite3.Connection, table: str, rowid: int, embedding: List[float], *, commit: bool = True):
    """Insert embedding into a sqlite-vec table with quantization via SQL functions.

    Manually normalizes the embedding to unit length before quantization.
    ``vec_quantize_int8(x, 'unit')`` in sqlite-vec 0.1.9 fails to normalize
    1024-dim vectors (works for 3-dim, silently passes through unnormalized
    vectors at high dimensions). Pre-normalizing works around the bug until
    upstream sqlite-vec ships a fix.
    """
    if table not in {"vec_episodes", "vec_working", "vec_facts"}:
        raise ValueError(f"unsupported sqlite-vec table: {table}")
    # Insert type comes from the table DDL (strict): a transient failure of the
    # vec_episodes availability probe must not degrade the insert to float32 —
    # that ships a raw float32 row into an int8 vec0 table (OperationalError:
    # "expected to be of type int8, but a float32 vector was provided").
    # Same contract the episodic KNN path already uses (see _vec_table_type_strict).
    vec_type = _vec_table_type_strict(conn, table)
    # Normalize to unit length before quantization
    # (sqlite-vec 0.1.9 'unit' param fails at 1024-dim)
    import numpy as _np
    emb_arr = _np.array(embedding, dtype=_np.float32)
    norm = _np.linalg.norm(emb_arr)
    if norm > 0:
        emb_arr = emb_arr / norm
    emb_json = json.dumps(emb_arr.tolist())
    # vec0 has no stable UPSERT path; delete first to make refresh idempotent.
    conn.execute(f"DELETE FROM {table} WHERE rowid = ?", (rowid,))
    if vec_type == "bit":
        conn.execute(
            f"INSERT INTO {table}(rowid, embedding) VALUES (?, vec_quantize_binary(?))",
            (rowid, emb_json)
        )
    elif vec_type == "int8":
        conn.execute(
            f"INSERT INTO {table}(rowid, embedding) VALUES (?, vec_quantize_int8(?, 'unit'))",
            (rowid, emb_json)
        )
    else:
        conn.execute(
            f"INSERT INTO {table}(rowid, embedding) VALUES (?, ?)",
            (rowid, emb_json)
        )
    # Respect the caller's transaction boundary.  `_BeamConnection.commit()`
    # intentionally becomes a no-op while `_deferred_commits()` is active, so
    # vector rows remain atomic with their working-memory row instead of
    # prematurely committing an enclosing batch/caller transaction.
    if commit:
        conn.commit()


def _wm_rowid(conn: sqlite3.Connection, memory_id: str) -> Optional[int]:
    row = conn.execute("SELECT rowid FROM working_memory WHERE id = ?", (memory_id,)).fetchone()
    return int(row["rowid"]) if row else None


def _wm_vec_upsert(conn: sqlite3.Connection, memory_id: str, embedding: List[float], *, commit: bool = True) -> None:
    """Best-effort refresh of vec_working for a working-memory row."""
    if not _wm_vec_available(conn):
        return
    rowid = _wm_rowid(conn, memory_id)
    if rowid is None:
        return
    _vec_table_insert(conn, "vec_working", rowid, embedding, commit=commit)


def _wm_vec_delete(conn: sqlite3.Connection, memory_id: str) -> None:
    """Best-effort delete of vec_working row for a working-memory id."""
    if not _wm_vec_available(conn):
        return
    rowid = _wm_rowid(conn, memory_id)
    if rowid is None:
        return
    conn.execute("DELETE FROM vec_working WHERE rowid = ?", (rowid,))


def _invalidate_working_embedding(conn: sqlite3.Connection, memory_id: str) -> None:
    """Best-effort delete of a working row's derived vectors from both stores.

    Used when the content changed but no fresh vector could be produced
    (embedding provider unavailable, returned no vectors, or raised). The
    stored embedding describes the OLD content, so leaving it in place lets
    dense recall score the new content with a stale derived vector. Removing
    it degrades the row to keyword-only retrieval instead of returning wrong
    dense results.
    """
    conn.execute("DELETE FROM memory_embeddings WHERE memory_id = ?", (memory_id,))
    _wm_vec_delete(conn, memory_id)


def _store_working_embedding(conn: sqlite3.Connection, memory_id: str, embedding: List[float], *,
                             commit_vec: bool = True, strict_vec: bool = False) -> None:
    """Store working-memory embedding in fallback and sqlite-vec stores.

    ``memory_embeddings`` remains the compatibility/fallback store. When the
    dedicated sqlite-vec table is available, ``vec_working`` mirrors the same
    vector keyed by ``working_memory.rowid``.
    """
    emb_for_json = np.array(embedding, dtype=np.float32) if np is not None else embedding
    emb_json = _embeddings.serialize(emb_for_json)
    inserted = conn.execute(
        """
        INSERT OR REPLACE INTO memory_embeddings (memory_id, embedding_json, model)
        SELECT ?, ?, ?
        WHERE EXISTS (SELECT 1 FROM working_memory WHERE id = ?)
        """,
        (memory_id, emb_json, _embeddings._DEFAULT_MODEL, memory_id),
    )
    if inserted.rowcount == 0:
        return
    try:
        _wm_vec_upsert(conn, memory_id, embedding, commit=commit_vec)
    except Exception as exc:
        if strict_vec:
            raise
        logger.warning(
            "vec_working upsert failed for '%s' (%s): %s",
            memory_id, type(exc).__name__, exc,
        )


def _backfill_vec_working_from_memory_embeddings(conn: sqlite3.Connection) -> int:
    """Idempotently mirror fallback working embeddings into vec_working."""
    if not _wm_vec_available(conn) or np is None:
        return 0
    # Materialize vec_working's rowid list instead of joining the vec0 table:
    # a join cannot probe a virtual table by rowid, so `LEFT JOIN vec_working
    # ... WHERE vw.rowid IS NULL` scans the whole table for every outer row
    # group (~7 s on a 7k-row bank that needs no backfill at all). A correlated
    # `NOT EXISTS` is planned the same way (~6.4 s). The `NOT IN` subquery below
    # builds the rowid list once and probes it per row (~0.01 s). vec0 rowids
    # are never NULL, so NOT IN's NULL-comparison pitfall cannot apply here.
    rows = conn.execute("""
        SELECT wm.id, wm.rowid, me.embedding_json
        FROM working_memory wm
        JOIN memory_embeddings me ON me.memory_id = wm.id
        WHERE wm.rowid NOT IN (SELECT rowid FROM vec_working)
    """).fetchall()
    inserted = 0
    for _wm_id, wm_rowid, embedding_json in rows:
        embedding = json.loads(embedding_json)
        _vec_table_insert(conn, "vec_working", int(wm_rowid), embedding)
        inserted += 1
    return inserted


def vec_working_coverage(conn: sqlite3.Connection) -> Dict[str, Any]:
    """Return PII-safe coverage counters for the working-memory vector table.

    This is intentionally count-only: no memory IDs, content, embeddings, or
    queries are exposed. It helps operators verify old DBs after upgrading to
    the dedicated ``vec_working`` sqlite-vec table without requiring a manual
    DB conversion.
    """
    coverage: Dict[str, Any] = {
        "sqlite_vec_package_available": bool(_SQLITE_VEC_AVAILABLE),
        "vec_working_available": False,
        "vec_type": "none",
        "working_memory_rows": 0,
        "working_embedding_rows": 0,
        "working_memory_without_embedding": None,
        "vec_working_rows": 0,
        "missing_vec_working_rows": 0,
        "orphan_vec_working_rows": 0,
        "status": "unavailable",
    }
    try:
        # A single statement reads both counters from the same SQLite snapshot.
        working_rows, embedded_rows = conn.execute("""
            SELECT COUNT(*), COUNT(me.memory_id)
            FROM working_memory wm
            LEFT JOIN memory_embeddings me ON me.memory_id = wm.id
        """).fetchone()
        coverage["working_memory_rows"] = int(working_rows)
        coverage["working_embedding_rows"] = int(embedded_rows)
        coverage["working_memory_without_embedding"] = int(working_rows - embedded_rows)
    except Exception as exc:
        # If embeddings are unavailable, the independent working total is
        # still useful; keep the missing count unknown rather than guessing.
        try:
            coverage["working_memory_rows"] = int(
                conn.execute("SELECT COUNT(*) FROM working_memory").fetchone()[0]
            )
        except Exception as count_exc:
            coverage["status"] = "error"
            coverage["error"] = (
                f"working_memory count failed: {type(count_exc).__name__}: {count_exc}"
            )
            return coverage
        coverage["memory_embeddings_error"] = f"{type(exc).__name__}: {exc}"

    try:
        coverage["vec_working_available"] = bool(_wm_vec_available(conn))
    except Exception as exc:
        coverage["vec_working_error"] = f"{type(exc).__name__}: {exc}"
        coverage["vec_working_available"] = False

    if not coverage["vec_working_available"]:
        if coverage["working_memory_rows"] == 0:
            coverage["status"] = "empty"
        elif coverage["working_embedding_rows"] > 0:
            coverage["status"] = "fallback_only"
        else:
            coverage["status"] = "no_vectors"
        return coverage

    try:
        coverage["vec_type"] = _effective_vec_type(conn)
    except Exception:
        coverage["vec_type"] = "unknown"

    try:
        coverage["vec_working_rows"] = int(
            conn.execute("SELECT COUNT(*) FROM vec_working").fetchone()[0]
        )
    except Exception as exc:
        coverage["vec_working_rows_error"] = f"{type(exc).__name__}: {exc}"

    try:
        # Same materialized-subquery shape as the backfill above: joining the
        # vec0 table by rowid is planned as a full virtual-table scan (~7 s on a
        # 7k-row bank), while the NOT IN list is built once (~0.01 s). vec0
        # rowids are never NULL, so the NOT IN NULL pitfall cannot apply.
        coverage["missing_vec_working_rows"] = int(conn.execute("""
            SELECT COUNT(*)
            FROM working_memory wm
            JOIN memory_embeddings me ON me.memory_id = wm.id
            WHERE wm.rowid NOT IN (SELECT rowid FROM vec_working)
        """).fetchone()[0])
    except Exception as exc:
        coverage["missing_vec_working_rows_error"] = f"{type(exc).__name__}: {exc}"

    try:
        coverage["orphan_vec_working_rows"] = int(conn.execute("""
            SELECT COUNT(*)
            FROM vec_working vw
            LEFT JOIN working_memory wm ON wm.rowid = vw.rowid
            WHERE wm.rowid IS NULL
        """).fetchone()[0])
    except Exception as exc:
        coverage["orphan_vec_working_rows_error"] = f"{type(exc).__name__}: {exc}"

    if coverage["working_embedding_rows"] == 0:
        coverage["status"] = "no_vectors" if coverage["working_memory_rows"] else "empty"
    elif coverage["missing_vec_working_rows"] == 0:
        coverage["status"] = "complete"
    else:
        coverage["status"] = "partial"
    return coverage


def repair_vec_working(conn: sqlite3.Connection, *, dry_run: bool = False) -> Dict[str, Any]:
    """Backfill missing vec_working rows from memory_embeddings.

    The operation is idempotent and preserves ``memory_embeddings`` as the
    compatibility store. ``dry_run`` reports the current gap without writing.
    """
    before = vec_working_coverage(conn)
    result: Dict[str, Any] = {"before": before, "dry_run": dry_run, "inserted": 0}
    if dry_run:
        result["status"] = "dry_run"
        result["after"] = before
        return result
    if not before.get("vec_working_available"):
        result["status"] = "skipped"
        result["reason"] = "vec_working unavailable"
        result["after"] = before
        return result
    try:
        result["inserted"] = _backfill_vec_working_from_memory_embeddings(conn)
        conn.commit()
    except Exception as exc:
        result["status"] = "error"
        result["error"] = f"{type(exc).__name__}: {exc}"
    result["after"] = vec_working_coverage(conn)
    if result.get("status") != "error":
        after = result["after"]
        coverage_errors = {
            key: value
            for key, value in after.items()
            if key == "error" or key.endswith("_error")
        }
        unresolved = after.get("missing_vec_working_rows")
        if (
            after.get("status") not in {"complete", "no_vectors", "empty"}
            or after.get("vec_working_available") is not True
            or coverage_errors
            or unresolved != 0
        ):
            result["status"] = "error"
            if coverage_errors:
                details = "; ".join(
                    f"{key}: {value}" for key, value in coverage_errors.items()
                )
                result["error"] = f"vec_working repair coverage unavailable: {details}"
            elif unresolved is None:
                result["error"] = "vec_working repair coverage unavailable"
            else:
                result["error"] = f"vec_working repair incomplete: {unresolved} rows unresolved"
        else:
            result["status"] = "repaired"
    return result


def _invalidate_query_cache_for_conn(conn, operation: str, *, raise_on_error: bool = False) -> None:
    """Best-effort enhanced-recall query-cache invalidation for a raw
    connection (no BeamMemory instance available). Resolves the main DB
    path from the connection and clears the sibling query_cache.db."""
    try:
        db_rows = conn.execute("PRAGMA database_list").fetchall()
        main_path = next((r[2] for r in db_rows if r[1] == "main"), None)
        if not main_path:
            return
        if QueryCache is None:
            return
        cache_db = Path(main_path).parent / "query_cache.db"
        if not cache_db.exists():
            return
        cache = QueryCache(db_path=cache_db)
        try:
            cache.invalidate()
        finally:
            cache.close()
    except Exception as exc:
        if raise_on_error:
            raise
        logger.warning(
            "%s: query-cache invalidation failed (%s): %s",
            operation, type(exc).__name__, exc,
        )


def reindex_vectors(conn: sqlite3.Connection, *, batch_size: int = 64,
                    dry_run: bool = False, progress=None,
                    target_vec_type: Optional[str] = None,
                    _before_conversion=None) -> Dict[str, Any]:
    """Rebuild every vector representation from source text with the ACTIVE
    embedding model, recreating the sqlite-vec tables at the active dimension.

    Use after changing the embedding model (e.g. via ``MNEMOSYNE_EMBEDDING_MODEL``):
    the stored vectors are otherwise frozen at the previous model/dimension, so a
    differently-sized query vector makes sqlite-vec recall raise a dimension error,
    while the float-JSON and binary voices score against the wrong dimension and
    silently degrade. It re-embeds ``working_memory`` and ``episodic_memory`` and
    refreshes every store, reusing the same write helpers the normal store path
    uses so encodings stay consistent.

    Covered stores: ``memory_embeddings`` (working float JSON) + ``vec_working``,
    ``episodic_memory.binary_vector`` + ``vec_episodes``, and ``vec_facts`` (no
    writer yet — recreated empty so its declared dimension can't mismatch a query).

    Synchronous and blocking — re-embedding a large DB can take minutes; run it
    offline (with any provider/gateway stopped). Idempotent.

    Atomic: the whole rebuild runs in a single transaction that holds the
    database write lock until it commits, and the normalized-format marker is
    set in that same commit. A failed or killed run (SIGKILL included) leaves
    the store exactly as it was before the call, so the run is safe to repeat;
    it can never leave emptied vec tables behind a marker that claims health
    (#1075). The transaction's journal/WAL grows with the rewrite, so leave
    disk headroom on a large store.

    ``target_vec_type`` explicitly selects int8 or float32 for every native table.
    ``dry_run`` returns the plan (model, dim, per-store counts) without writing.
    ``batch_size`` must support the integer index protocol (not a bool) and be
    positive, including for dry-run.
    Lower it for embedding endpoints with a per-request input cap; default 64.
    ``progress`` is an optional ``callable(store, done, total)`` for reporting.
    It fires after each embedded batch, before the commit, so a count it
    reports is not durable until the function returns.
    """
    if isinstance(batch_size, bool):
        raise ValueError("batch_size must be a positive integer")
    try:
        batch_size = operator.index(batch_size)
    except TypeError as exc:
        raise ValueError("batch_size must be a positive integer") from exc
    if batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")


    if target_vec_type is not None and target_vec_type not in ("int8", "float32"):
        raise ValueError("target_vec_type must be int8 or float32")
    if target_vec_type is not None and not dry_run and conn.in_transaction:
        raise ValueError("Vector conversion requires a connection with no pending transaction.")

    # Standalone callers may pass a bare sqlite3.connect() connection whose
    # default row_factory yields plain tuples; the row reads below index by
    # column name, so the rebuild runs on a sqlite3.Row connection and the
    # caller's own factory is restored for progress callbacks and on every
    # exit path afterwards. Callbacks may query this same connection.
    _caller_row_factory = getattr(conn, "row_factory", None)
    _caller_progress = progress
    if _caller_progress is not None:
        def progress(*args):
            conn.row_factory = _caller_row_factory
            try:
                return _caller_progress(*args)
            finally:
                conn.row_factory = sqlite3.Row

    conn.row_factory = sqlite3.Row
    try:
        return _reindex_vectors_impl(conn, batch_size=batch_size, dry_run=dry_run, progress=progress,
                                     target_vec_type=target_vec_type,
                                     before_conversion=_before_conversion)
    finally:
        try:
            conn.row_factory = _caller_row_factory
        except (AttributeError, sqlite3.ProgrammingError):
            pass


_REINDEX_VEC_TABLES = ("vec_episodes", "vec_working", "vec_facts")


def _reindex_vectors_impl(conn, *, batch_size, dry_run, progress,
                          target_vec_type, before_conversion):
    target_dim = int(_embeddings.EMBEDDING_DIM)
    vec_type = target_vec_type or _effective_vec_type(conn)
    vec_ok = _vec_available(conn)
    if target_vec_type is not None:
        try:
            conn.execute("SELECT vec_version()").fetchone()
        except sqlite3.Error as exc:
            raise RuntimeError("Vector conversion requires a usable sqlite-vec extension.") from exc
        vec_ok = True

    def _count(tier: str) -> int:
        if dry_run and conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (tier,)
        ).fetchone() is None:
            # The CLI preview plans from disk without creating missing tiers.
            return 0
        return int(conn.execute(
            f"SELECT COUNT(*) FROM {tier} WHERE content IS NOT NULL AND length(content) > 0"
        ).fetchone()[0])

    def _commit_reindex_writes() -> None:
        """Really commit, even when BEAM normally defers commits."""
        if isinstance(conn, _BeamConnection):
            conn._real_commit()
        else:
            conn.commit()

    def _embed_chunk(store: str, chunk) -> Any:
        try:
            vectors = _embeddings.embed([row["content"] for row in chunk])
        except Exception as exc:
            raise RuntimeError(
                f"{store} embedding batch failed: {type(exc).__name__}: {exc}"
            ) from exc
        if vectors is None:
            raise RuntimeError(f"{store} embedding batch returned no embeddings")
        try:
            vector_count = len(vectors)
        except TypeError as exc:
            raise RuntimeError(f"{store} embedding batch returned an invalid result") from exc
        if vector_count != len(chunk):
            raise RuntimeError(
                f"{store} embedding batch returned {vector_count} embeddings "
                f"for {len(chunk)} source rows"
            )
        for index, vector in enumerate(vectors):
            if isinstance(vector, (str, bytes)) or getattr(vector, "ndim", 1) != 1:
                raise RuntimeError(
                    f"{store} embedding vector {index} must be one-dimensional"
                )
            try:
                values = list(vector)
            except TypeError as exc:
                raise RuntimeError(
                    f"{store} embedding vector {index} is not a convertible numeric vector"
                ) from exc
            if len(values) != target_dim:
                raise RuntimeError(
                    f"{store} embedding vector {index} has dimension {len(values)}; "
                    f"expected {target_dim}"
                )
            for value in values:
                if isinstance(value, (str, bytes)):
                    raise RuntimeError(
                        f"{store} embedding vector {index} is not a convertible numeric vector"
                    )
                if isinstance(value, (list, tuple)) or getattr(value, "ndim", 0) != 0:
                    raise RuntimeError(
                        f"{store} embedding vector {index} must be one-dimensional"
                    )
                try:
                    numeric_value = float(value)
                except (TypeError, ValueError, OverflowError) as exc:
                    raise RuntimeError(
                        f"{store} embedding vector {index} is not a convertible numeric vector"
                    ) from exc
                if not math.isfinite(numeric_value):
                    raise RuntimeError(
                        f"{store} embedding vector {index} must contain only finite values"
                    )
        return vectors

    wm_total = _count("working_memory")
    ep_total = _count("episodic_memory")

    plan: Dict[str, Any] = {
        "model": _embeddings._DEFAULT_MODEL,
        "dim": target_dim,
        "vec_type": vec_type,
        "sqlite_vec": vec_ok,
        "working_memory": wm_total,
        "episodic_memory": ep_total,
    }
    if target_vec_type is not None:
        plan["vector_tables"] = {}
        for table in _REINDEX_VEC_TABLES:
            row = conn.execute("SELECT sql FROM sqlite_schema WHERE name = ?", (table,)).fetchone()
            plan["vector_tables"][table] = {
                "current_type": _vec_type_from_ddl(row) if row else None,
                "current_dim": _dim_from_ddl(row[0]) if row else None,
                "current_rows": conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0] if row else 0,
                "target_type": target_vec_type,
                "target_dim": target_dim,
            }
    if dry_run:
        plan["dry_run"] = True
        return plan

    if not _embeddings.available():
        raise RuntimeError("Embedding model unavailable; cannot reindex vectors.")
    if ep_total and not vec_ok and _mib is None:
        raise RuntimeError(
            "episodic_memory vector backend unavailable; cannot reindex episodic vectors."
        )

    # The whole rebuild is ONE transaction (#1075). It drops and recreates the
    # vec tables, clears the normalized-format marker, and overwrites
    # memory_embeddings and episodic_memory.binary_vector in place; committing
    # any of that before the last batch leaves a store that is internally
    # inconsistent yet passes quick_check (empty vec tables, marker cleared).
    # Nothing is visible to other connections, and nothing survives a crash
    # (SIGKILL included), until the single commit at the end: a failed or
    # killed run leaves the pre-reindex store byte-for-byte intact.
    # Python's sqlite3 only auto-opens a transaction before DML, so the vec
    # DDL below needs the explicit BEGIN to share the transaction.
    if conn.in_transaction:
        # Flush anything the caller left pending, as the old first commit did.
        _commit_reindex_writes()
    try:
        conn.execute("BEGIN IMMEDIATE")
    except sqlite3.OperationalError as exc:
        raise RuntimeError(
            "Could not take the database write lock for the vector rebuild "
            f"({exc}); stop every other process that writes to this database "
            "and retry. Nothing was changed."
        ) from exc
    try:
        if target_vec_type is not None:
            if _vec_table_exists(conn, "vec_facts") and conn.execute(
                "SELECT 1 FROM vec_facts LIMIT 1"
            ).fetchone():
                raise RuntimeError("Cannot convert a populated vec_facts table without a source rebuild.")
            if before_conversion is not None:
                before_conversion()
        # 1) Recreate the sqlite-vec tables at the active dimension. vec_facts
        #    has no writer yet but is recreated so its declared dim can't
        #    mismatch a query. The marker is cleared first and re-set on
        #    success below; inside the transaction nobody else sees the cleared
        #    state, but this also proves the header is writable before any
        #    table is dropped and before minutes of embedding are spent.
        if vec_ok:
            try:
                _uv = conn.execute("PRAGMA user_version").fetchone()[0]
                if _uv & _VEC_NORM_BIT:
                    conn.execute(f"PRAGMA user_version = {_uv & ~_VEC_NORM_BIT}")
                    _cleared_uv = conn.execute("PRAGMA user_version").fetchone()[0]
                    if _cleared_uv & _VEC_NORM_BIT:
                        raise RuntimeError("normalized-format marker remained set")
            except Exception as exc:
                raise RuntimeError(
                    "Could not clear the normalized-format marker before rebuild; "
                    "aborting before vec tables are changed."
                ) from exc
            for table in _REINDEX_VEC_TABLES:
                conn.execute(f"DROP TABLE IF EXISTS {table}")
                conn.execute(
                    f"CREATE VIRTUAL TABLE {table} USING vec0(embedding {vec_type}[{target_dim}])"
                )

        # 2) Working memory -> memory_embeddings (+ vec_working), via the shared
        #    write helper so the float-JSON and sqlite-vec stores stay consistent.
        wm_done = 0
        wm_rows = conn.execute(
            "SELECT id, content FROM working_memory "
            "WHERE content IS NOT NULL AND length(content) > 0"
        ).fetchall()
        for start in range(0, len(wm_rows), batch_size):
            chunk = wm_rows[start:start + batch_size]
            vecs = _embed_chunk("working_memory", chunk)
            for r, vec in zip(chunk, vecs):
                _store_working_embedding(
                    conn, r["id"], np.asarray(vec).tolist(), commit_vec=False, strict_vec=True
                )
                wm_done += 1
            if progress:
                progress("working_memory", wm_done, wm_total)

        # 3) Episodic memory -> vec_episodes + binary_vector (mirrors the episodic
        #    store path).
        ep_done = 0
        ep_rows = conn.execute(
            "SELECT rowid, content FROM episodic_memory "
            "WHERE content IS NOT NULL AND length(content) > 0"
        ).fetchall()
        for start in range(0, len(ep_rows), batch_size):
            chunk = ep_rows[start:start + batch_size]
            vecs = _embed_chunk("episodic_memory", chunk)
            for r, vec in zip(chunk, vecs):
                arr = np.asarray(vec)
                rowid = int(r["rowid"])
                if vec_ok:
                    _vec_table_insert(conn, "vec_episodes", rowid, arr.tolist(), commit=False)
                if _mib is not None:
                    conn.execute(
                        "UPDATE episodic_memory SET binary_vector = ? WHERE rowid = ?",
                        (_mib(arr), rowid),
                    )
                ep_done += 1
            if progress:
                progress("episodic_memory", ep_done, ep_total)

        if wm_done != wm_total or ep_done != ep_total:
            raise RuntimeError(
                "Reindex incomplete: processed "
                f"{wm_done}/{wm_total} working and {ep_done}/{ep_total} episodic rows"
            )

        # Only a completed sqlite-vec rebuild certifies normalized vec blobs.
        # JSON/binary-only reindexing leaves the persisted vec table untouched and
        # must preserve whichever format marker it already had. The marker is
        # written inside the transaction so it lands atomically with the tables
        # it certifies.
        if vec_ok:
            try:
                uv = conn.execute("PRAGMA user_version").fetchone()[0]
                conn.execute(
                    f"PRAGMA user_version = {(uv & ~0x10000000) | _VEC_NORM_BIT}"
                )
            except Exception:
                logger.warning(
                    "reindex_vectors: store rebuilt but the normalized-format "
                    "marker could not be written; episodic vector recall keeps "
                    "using the conservative full-scan route. Re-run "
                    "reindex_vectors() when the database is writable.",
                    exc_info=True,
                )
        _commit_reindex_writes()
    except BaseException:
        # Includes KeyboardInterrupt: undo the whole rebuild, then re-raise.
        try:
            conn.rollback()
        except sqlite3.Error:
            logger.warning(
                "reindex_vectors: rollback after a failed rebuild also failed; "
                "SQLite will discard the uncommitted rebuild when the "
                "connection closes.",
                exc_info=True,
            )
        raise

    plan["status"] = "reindexed"
    plan["working_memory_reindexed"] = wm_done
    plan["episodic_memory_reindexed"] = ep_done
    # The rebuild can change the live vec type/dimension and re-quantizes
    # every row: warmed enhanced-recall entries must not survive it
    # (the cache key hashes the process-level VEC_TYPE, which can stay
    # unchanged while the live table type changes). Invalidated only after
    # the commit, so a concurrent reader cannot re-warm from pre-rebuild data.
    _invalidate_query_cache_for_conn(conn, "reindex_vectors")
    return plan


def _has_dim_mismatch_signal(exc: BaseException) -> bool:
    """True when the error's own text is sqlite-vec's dimension-mismatch
    signal. Shared by the early gate in ``_vec_search`` and the classifier so
    the two can never drift apart: a mismatch the classifier would confirm
    must always clear the gate, or confirmed mismatches would re-raise out of
    recall() instead of degrading."""
    return "dimension mismatch" in str(exc).lower()


def _is_query_dim_mismatch(exc: BaseException, query_dim: int, existing_dim: Optional[int]) -> bool:
    """True only when sqlite-vec actually rejected the query vector for its
    dimension.

    An unrelated ``OperationalError`` (locked database, missing table) must not
    be dressed up as a dimension mismatch with self-heal guidance, even when
    the submitted and stored dimensions happen to disagree: classify on the
    error's own signal, not on the dimension coincidence alone.
    """
    return (
        existing_dim is not None
        and query_dim != existing_dim
        and _has_dim_mismatch_signal(exc)
    )


def _query_dim_guidance(
    query_dim: int,
    existing_dim: int,
    stored_dims: Tuple[Tuple[str, int], ...],
) -> str:
    """Self-heal guidance for a confirmed query-side dimension mismatch.

    The reindex steps from ``_dim_mismatch_message`` are only correct when
    the CONFIGURED dimension disagrees with the store. When config and store
    agree, the embedding endpoint served a wrong-dim query vector and the
    store needs nothing: reindex advice there would be false and destructive.
    The full ``stored_dims`` tuple is passed through so a mixed store's
    message names every table, not just the one under query; a mixed store
    gets the reindex guidance even when vec_episodes happens to agree with
    the configuration, because the stored vectors are not uniformly fine.
    """
    if not stored_dims:
        # Defensive only: the strict catalog read raises on failure, so an
        # empty tuple here means the read succeeded but yielded no declared
        # dimension (a DDL rewrite racing the probes). Describe the one
        # dimension that was confirmed rather than rendering an empty
        # mixed-store description.
        stored_dims = (("vec_episodes", existing_dim),)
    if existing_dim != EMBEDDING_DIM or len({dim for _, dim in stored_dims}) != 1:
        return _dim_mismatch_message(stored_dims, EMBEDDING_DIM)
    return (
        f"The store and the process configuration agree at "
        f"{existing_dim}-dim; the embedding endpoint/model served "
        f"a {query_dim}-dim query vector. Point "
        f"MNEMOSYNE_EMBEDDING_API_URL / MNEMOSYNE_EMBEDDING_MODEL "
        f"at a {existing_dim}-dim model. The stored vectors are "
        f"fine; no reindex is needed."
    )


# sqlite-vec rejects a KNN query whose k is above this.
_VEC_KNN_MAX_K = 4096


def _vec_supports_rowid_in() -> bool:
    """Return whether SQLite supports virtual-table ``IN (SELECT ...)`` (3.38+)."""
    return sqlite3.sqlite_version_info >= (3, 38, 0)


def _vec_eligibility_clause(
    eligibility_sql: Optional[str],
    eligibility_params: Sequence[Any],
) -> Tuple[str, Tuple[Any, ...]]:
    """Validate and build the sqlite-vec ``rowid IN`` pre-filter clause."""
    sql = (eligibility_sql or "").strip()
    params = tuple(eligibility_params)
    if params and not sql:
        raise ValueError("eligibility_params requires non-empty eligibility_sql")
    if not sql:
        return "", ()
    if not _vec_supports_rowid_in():
        raise sqlite3.OperationalError(
            f"SQLite {sqlite3.sqlite_version} lacks virtual-table IN support "
            "(requires >= 3.38.0)"
        )
    return (
        f" AND rowid IN (SELECT rowid FROM episodic_memory WHERE {sql})",
        params,
    )


def _vec_search(
    conn: sqlite3.Connection,
    embedding: List[float],
    k: int = 20,
    *,
    eligibility_sql: Optional[str] = None,
    eligibility_params: Sequence[Any] = (),
) -> List[Dict]:
    """Search sqlite-vec and return rowids with distances.

    Normalizes the query embedding to unit length before quantization so
    distances are commensurate with the stored int8 vectors (which are also
    unit-normalized at insert time — see _vec_insert). When
    ``eligibility_sql`` is given, it restricts candidates via a
    ``rowid IN (SELECT rowid FROM episodic_memory WHERE ...)`` pre-filter
    before sqlite-vec applies its KNN ``k`` limit.
    """
    vec_type = _vec_table_type_strict(conn)
    # Normalize to unit length before quantization
    # (sqlite-vec 0.1.9 'unit' param fails at 1024-dim)
    import numpy as _np
    emb_arr = _np.array(embedding, dtype=_np.float32)
    norm = _np.linalg.norm(emb_arr)
    if norm > 0:
        emb_arr = emb_arr / norm
    emb_json = json.dumps(emb_arr.tolist())
    # NOTE: sqlite-vec requires the KNN limit to be known at query planning time.
    # Parameter binding (LIMIT ?) fails on some versions because xBestIndex
    # can't resolve the parameter value. We inline k safely since it's
    # always an integer computed internally.
    k = min(int(k), _VEC_KNN_MAX_K)
    filter_sql, filter_params = _vec_eligibility_clause(
        eligibility_sql, eligibility_params
    )
    params = (emb_json, *filter_params)
    try:
        if vec_type == "bit":
            rows = conn.execute(
                f"SELECT rowid, distance FROM vec_episodes WHERE embedding MATCH vec_quantize_binary(?){filter_sql} AND k={k} ORDER BY distance",
                params,
            ).fetchall()
        elif vec_type == "int8":
            rows = conn.execute(
                f'SELECT rowid, distance FROM vec_episodes WHERE embedding MATCH vec_quantize_int8(?, "unit"){filter_sql} AND k={k} ORDER BY distance',
                params,
            ).fetchall()
        else:
            rows = conn.execute(
                f"SELECT rowid, distance FROM vec_episodes WHERE embedding MATCH ?{filter_sql} AND k={k} ORDER BY distance",
                params,
            ).fetchall()
    except sqlite3.Error as exc:
        # Degrade only on a confirmed sqlite-vec query dimension mismatch
        # (see _is_query_dim_mismatch); every other sqlite3.Error (locked
        # database, corruption, disk I/O) propagates unchanged, so a real
        # storage failure is never silently converted into a loss of the
        # vector voice. Classify the original KNN error first, by its own
        # text, BEFORE any further schema probe: when an unrelated failure
        # (a lock) is followed by a failing probe, the original must be
        # the one that propagates, never the probe's error. Only an actual
        # sqlite-vec dimension-mismatch signal earns the strict dimension
        # probe, which classifies against the query vector actually
        # submitted and against vec_episodes' own DDL: mixed or partially
        # migrated stores can carry vec tables at different dimensions.
        if not _has_dim_mismatch_signal(exc):
            raise
        query_dim = len(embedding)
        # Strict: a failed dimension probe propagates (it names the real
        # storage problem); a successful read with no declared dimension
        # leaves the mismatch unconfirmed, so the KNN error re-raises below.
        existing_dim = _vec_table_dim_strict(conn)
        if not _is_query_dim_mismatch(exc, query_dim, existing_dim):
            raise
        # The guidance's all-tables catalog read is strict too: after a
        # confirmed mismatch, a diagnostic lock/I/O/corruption failure must
        # surface, not be swallowed into degraded guidance plus [].
        logger.error(
            "Dimension mismatch querying vec_episodes (query vector is "
            "%s-dim, table is %s-dim, process configured %s-dim); vector "
            "recall disabled for this call, falling back to other recall "
            "voices. %s",
            query_dim, existing_dim, EMBEDDING_DIM,
            _query_dim_guidance(query_dim, existing_dim, _existing_vec_dims_strict(conn)),
        )
        return []
    return [{"rowid": r["rowid"], "distance": r["distance"]} for r in rows]


def _vec_legacy_scan_with_blobs(
    conn: sqlite3.Connection,
    embedding: List[float],
    k: int = 20,
    *,
    eligibility_sql: Optional[str] = None,
    eligibility_params: Sequence[Any] = (),
):
    """Candidate strategy for legacy (pre-normalization) vec stores.

    Raw-L2 KNN buries un-normalized rows: their norms inflate L2
    distances regardless of direction, so a collinear legacy target can
    fall outside any k-cutoff and never reach the per-row blob scorer.
    For a legacy store the candidate set is therefore a FULL scan of the
    eligible vec rows (no MATCH), scored inline by the exact per-type blob
    cosine while streaming; only the top-k candidates are retained (bounded
    heap), so large stores neither materialize every blob nor drop
    high-scoring rows past an arbitrary prefix. ``eligibility_sql`` is built
    by the public recall path from its complete episodic predicates and is
    applied through ``episodic_memory`` before the heap boundary. Returns
    (rows, q_blob) with the same shapes as _vec_search_with_blobs; row
    distances are 0.0 placeholders because scoring is blob-based in every arm.
    """
    vec_type = _vec_table_type_strict(conn)  # may raise; caller handles
    import numpy as _np
    emb_arr = _np.array(embedding, dtype=_np.float32)
    norm = _np.linalg.norm(emb_arr)
    if norm > 0:
        emb_arr = emb_arr / norm
    emb_json = json.dumps(emb_arr.tolist())
    k = max(1, int(k))
    try:
        if vec_type == "int8":
            q_blob = bytes(conn.execute(
                'SELECT vec_quantize_int8(?, "unit")', (emb_json,)
            ).fetchone()[0])
        elif vec_type == "bit":
            q_blob = bytes(conn.execute(
                "SELECT vec_quantize_binary(?)", (emb_json,)
            ).fetchone()[0])
        else:
            q_blob = None

        # Stream the FULL table (no LIMIT): an unordered LIMIT prefix would
        # both exclude valid high-scoring rows beyond the cut (they never
        # reach the blob scorer) and materialize megabytes of blobs per
        # recall on large legacy stores. Score every row with the exact
        # blob scorer while streaming and retain only a bounded top-k heap
        # — same winners as score-all-then-truncate, bounded memory.
        import heapq as _heapq
        heap = []  # min-heap of (sim, -rowid, rowdict): -rowid breaks ties

        def _consider(sim, rowid, rowdict):
            if len(heap) < k:
                _heapq.heappush(heap, (sim, -rowid, rowdict))
            elif sim > heap[0][0]:
                _heapq.heapreplace(heap, (sim, -rowid, rowdict))

        if eligibility_sql:
            cursor = conn.execute(
                "SELECT v.rowid, v.embedding FROM vec_episodes v "
                "JOIN episodic_memory em ON em.rowid = v.rowid "
                f"WHERE {eligibility_sql}",
                tuple(eligibility_params),
            )
        else:
            cursor = conn.execute(
                "SELECT rowid, embedding FROM vec_episodes"
            )
        if vec_type == "int8":
            while True:
                r = cursor.fetchone()
                if r is None:
                    break
                row_blob = bytes(r[1]) if r[1] is not None else b""
                _consider(_vec_int8_blob_cosine(q_blob, row_blob), r[0],
                          {"rowid": r[0], "distance": 0.0, "blob": r[1]})
        elif vec_type == "bit":
            _bit_width = len(q_blob) * 8 if q_blob else None
            while True:
                r = cursor.fetchone()
                if r is None:
                    break
                row_blob = bytes(r[1]) if r[1] is not None else b""
                _consider(_vec_bit_blob_cosine(q_blob, row_blob,
                                               width=_bit_width), r[0],
                          {"rowid": r[0], "distance": 0.0, "blob": r[1]})
        else:  # float32: score from the stored floats vs the query vector
            while True:
                r = cursor.fetchone()
                if r is None:
                    break
                row_blob = r[1]
                _consider(_vec_float32_blob_cosine(emb_arr, row_blob), r[0],
                          {"rowid": r[0], "distance": 0.0, "blob": r[1]})
        rows = [h[2] for h in sorted(heap, reverse=True)]
        return rows, q_blob
    except sqlite3.Error:
        logger.warning(
            "legacy vec scan failed; no vector candidates this call",
            exc_info=True,
        )
        return [], None


def _vec_search_with_blobs(
    conn: sqlite3.Connection,
    embedding: List[float],
    k: int = 20,
    *,
    eligibility_sql: Optional[str] = None,
    eligibility_params: Sequence[Any] = (),
):
    """KNN search returning rowid, distance AND the stored blob per row,
    plus the quantized query blob, in one round trip per arm.

    The single-query form returns rows in KNN order with the embedding
    blob inline, eliminating the ordering hazard of a separate
    WHERE rowid IN (...) fetch (IN() returns rowid order, not KNN order).
    When ``eligibility_sql`` is given, it pre-filters candidates inside the
    KNN query via ``rowid IN (SELECT rowid FROM episodic_memory WHERE ...)``
    so excluded nearer neighbors cannot crowd out eligible matches.
    The query blob comes from the same SQL quantizer the MATCH clause
    uses, so per-row scoring sees exactly the vectors the search compared.
    Falls back to (plain _vec_search results without blobs, None) on any
    sqlite error — callers treat a missing query blob as "score by
    distance arm" and missing row blobs as per-row abstain. A vec-table
    type detection failure propagates to the caller, which handles it as
    the unknown-arm case (abstain).
    """
    vec_type = _vec_table_type_strict(conn)  # may raise; caller handles
    import numpy as _np
    emb_arr = _np.array(embedding, dtype=_np.float32)
    norm = _np.linalg.norm(emb_arr)
    if norm > 0:
        emb_arr = emb_arr / norm
    emb_json = json.dumps(emb_arr.tolist())
    k = min(int(k), _VEC_KNN_MAX_K)
    filter_sql, filter_params = _vec_eligibility_clause(
        eligibility_sql, eligibility_params
    )
    params = (emb_json, *filter_params)
    try:
        if vec_type == "int8":
            q_blob = conn.execute(
                'SELECT vec_quantize_int8(?, "unit")', (emb_json,)
            ).fetchone()[0]
            rows = conn.execute(
                f'SELECT rowid, distance, embedding FROM vec_episodes '
                f'WHERE embedding MATCH vec_quantize_int8(?, "unit"){filter_sql} AND k={k} '
                f'ORDER BY distance',
                params,
            ).fetchall()
            return (
                [{"rowid": r[0], "distance": r[1], "blob": r[2]} for r in rows],
                bytes(q_blob),
            )
        if vec_type == "bit":
            q_blob = conn.execute(
                "SELECT vec_quantize_binary(?)", (emb_json,)
            ).fetchone()[0]
            rows = conn.execute(
                f"SELECT rowid, distance, embedding FROM vec_episodes "
                f"WHERE embedding MATCH vec_quantize_binary(?){filter_sql} AND k={k} "
                f"ORDER BY distance",
                params,
            ).fetchall()
            return (
                [{"rowid": r[0], "distance": r[1], "blob": r[2]} for r in rows],
                bytes(q_blob),
            )
        # float32 arm: query passes through unquantized
        rows = conn.execute(
            f"SELECT rowid, distance, embedding FROM vec_episodes "
            f"WHERE embedding MATCH ?{filter_sql} AND k={k} ORDER BY distance",
            params,
        ).fetchall()
        return (
            [{"rowid": r[0], "distance": r[1], "blob": r[2]} for r in rows],
            None,
        )
    except sqlite3.Error:
        logger.warning(
            "blob-bearing vec search failed (%s arm); falling back to the "
            "distance-only search (int8 rows will abstain: no query blob)",
            vec_type,
            exc_info=True,
        )
        try:
            return _vec_search(
                conn,
                embedding,
                k=k,
                eligibility_sql=eligibility_sql,
                eligibility_params=eligibility_params,
            ), None
        except sqlite3.Error:
            logger.warning(
                "vec fallback search also failed; no vector candidates",
                exc_info=True,
            )
            return [], None


# --- Korean (Hangul) query handling ----------------------------------------
#
# Two query-side filters independently drop Korean terms before they reach
# FTS5, and fixing either one alone leaves the other hole open.
#
# 1. `_is_meaningful_recall_token` requires len(token) >= 3. A two-syllable
#    Korean 어절 is a whole word -- "여권" (passport), "백업" (backup),
#    "캐시" (cache), "포트" (port) -- so the most informative query terms are
#    discarded before matching.
#
# 2. FTS5's unicode61 tokenizer indexes Hangul at whitespace-token
#    granularity, not per syllable. Particles (조사) stay glued to the stem,
#    so "여권은 언제 갱신하나" is indexed as "여권은" / "언제" / "갱신하나".
#    Quoting a query term as an exact phrase can never match a
#    differently-inflected stored form.
#
# Both fixes are query-side only. The stored index is untouched, so no
# migration is required, and non-Hangul queries take a byte-identical path to
# before. See tests/test_korean_fts.py for the ablation that motivates
# shipping them together.

_KO_JOSA = (
    "으로부터", "에게서", "에서부터", "이라고", "라고", "에서", "에게", "한테",
    "부터", "까지", "으로", "이나", "라도", "처럼", "보다", "마다", "조차",
    "이란", "이든", "은", "는", "이", "가", "을", "를", "에", "의", "도",
    "로", "만", "랑", "야", "여", "나", "와", "과",
)


_HANGUL_SYLLABLE_RE = re.compile("[\uac00-\ud7a3]")


def _has_hangul(text: str) -> bool:
    """True if text contains at least one precomposed Hangul syllable."""
    return _HANGUL_SYLLABLE_RE.search(text) is not None


_KO_JOSA_LONGEST_FIRST = tuple(sorted(_KO_JOSA, key=len, reverse=True))

# Credit for a Hangul prefix-only admission hit, relative to a normalized exact
# hit. Ordering the two branches only needs a value below 1.0, so this is set
# for headroom on both sides rather than at either limit: the worst case for
# admission is a 3-token query whose tokens are all prefix-only, which scores
# exactly this weight against a 0.5 gate (`_minimum_recall_relevance()`), and
# the worst case for ranking is the 0.3 gap left to the exact branch. 0.5 sits
# on the admission cliff -- it left two gold pairs in the 49-query Korean
# benchmark at exactly 0.000 margin, and moving to 0.7 clears all of them
# without changing which rows pass the gate (14/49 below it either way).
_HANGUL_PREFIX_MATCH_WEIGHT = 0.7


def _strip_ko_josa(token: str) -> str:
    """Strip trailing Korean particles (조사) from a whitespace token.

    Suffix trimming, not morphological analysis. Trimming repeats to a fixed
    point so the function is idempotent, which the recall path requires: a
    query token and the same word inflected inside a document must normalize
    to the same string or they can never match. A single pass does not
    guarantee that — ``바나나`` trims to ``바나`` because the final ``나`` is
    itself a particle, while ``바나나를`` trims only to ``바나나``.

    At least two syllables are always left behind, and a token carrying no
    particle is returned unchanged.

        갱신은 -> 갱신    회사에서 -> 회사    바나나를 -> 바나    백업 -> 백업

    Single-syllable particles are also verb endings, so ``갱신하나`` trims to
    ``갱신하``.
    """
    while True:
        for josa in _KO_JOSA_LONGEST_FIRST:
            if len(token) > len(josa) + 1 and token.endswith(josa):
                token = token[: -len(josa)]
                break
        else:
            return token


def _han_fts_terms(query: str) -> tuple[List[str], Set[str], str]:
    """Extract quoted unigram/bigram FTS terms for Han runs and return the non-Han remainder."""
    if not any(_is_han_char(ch) for ch in query):
        return [], set(), query
    terms: List[str] = []
    seen: Set[str] = set()
    non_han_chars: List[str] = []
    for i, ch in enumerate(query):
        if _is_han_char(ch):
            non_han_chars.append(" ")
            for tok in (ch, ch + query[i + 1] if i + 1 < len(query) and _is_han_char(query[i + 1]) else ""):
                if tok and tok not in seen:
                    seen.add(tok)
                    escaped = tok.replace('"', '""')
                    terms.append(f'"{escaped}"')
        else:
            non_han_chars.append(ch)
    return terms, seen, "".join(non_han_chars)


def _fts_precise_terms(query: str, *, widen: bool = True) -> List[str]:
    """FTS terms built from the raw query tokens, before particle stripping.

    ``_fts_query_terms()`` runs every term through ``_strip_ko_josa()`` first,
    and the trim is fixed-point, so the *surface form the user typed* is not
    reachable from its output: ``바나나`` leaves as ``"바나"*`` because the
    final ``나`` is itself a particle, and ``AI가`` leaves as ``"ai"*``. Both
    stems match a large family of unrelated rows -- ``바나00는``, ``air07`` --
    and with a bounded candidate pool that flood is admitted first, so the
    target is truncated before ranking ever sees it.

    Neither form alone is sufficient, which is why the caller asks for both.

    ``widen=True`` keeps the raw token as a prefix term. It narrows the stem
    flood -- ``"바나나"*`` no longer reaches ``바나00는``, ``"ai가"*`` no longer
    reaches ``air07`` -- and it is the only form that reaches the inflected
    ``바나나는`` a Korean document actually stores, because Korean inflects by
    suffixing. But it is still a prefix, so a token that shares the *whole*
    raw query surface stays reachable: ``바나나01`` matches ``"바나나"*``, and
    61 such rows exhaust a bounded pool exactly as the stem flood did. A
    widened term therefore cannot be the reservation for a literal token.

    ``widen=False`` emits the exact phrase. ``"바나나"`` matches only a
    document that carries ``바나나`` as its own index token, which no
    ``바나나NN`` row does -- unicode61 tokenizes those as single glued tokens.
    That makes it the one form a longer same-prefix token cannot displace,
    and it is why the caller spends its first slice of budget here.

    Tokens outside the widening rule keep the exact-phrase form either way,
    which makes both lists identical to ``_fts_query_terms()`` for any query
    without Hangul. The caller uses that equality to skip the extra stages
    entirely, so non-Korean recall pays nothing for this.

    Han words also get a phrase in index token order, so a whole word can
    reserve a slot before unigram and bigram expansion.

    Synonym expansion is deliberately absent: widening recall is the last
    stage's job.
    """
    terms: List[str] = []
    seen: Set[str] = set()
    symbolic = set(_symbolic_code_tokens(query))
    query_has_hangul = _has_hangul(query)
    for token in _RECALL_TOKEN_RE.findall(query.lower()):
        han_word = len(token) >= 2 and all(_is_han_char(ch) for ch in token)
        if not han_word and not _is_meaningful_recall_token(token):
            continue
        if token in symbolic:
            # Same reason as in _fts_query_terms(): unicode61 shreds these
            # into bare characters, so an FTS term would only add noise.
            continue
        token = token.replace('"', '""').strip()
        if not token or token in seen:
            continue
        seen.add(token)
        if han_word:
            terms.append(f'"{_cjk_bigram(token)}"')
        if widen and (_has_hangul(token) or query_has_hangul):
            terms.append(f'"{token}"*')
        else:
            terms.append(f'"{token}"')
    return terms


def _fts_query_terms(query: str) -> List[str]:
    """FTS-safe meaningful terms for natural-language recall queries.

    Hangul terms are emitted as ``stem*`` prefix terms rather than quoted
    phrases, because unicode61 keeps the particle glued to the stem and an
    exact phrase can therefore never match a differently-inflected stored
    form. Every other language keeps the quoted-phrase behaviour below.

    Terms are quoted so FTS5 treats them as literal phrases. A term must
    never start with ``-``: FTS5 parses a leading hyphen as the NOT /
    column-exclusion operator, so e.g. ``'"rm" OR "-rf"'`` raises
    ``no such column: rf`` and recall fails silently. Leading-hyphen
    fragments are therefore split into their components (``rm -rf`` ->
    ``"rf"``) and any hyphen-leading token is dropped. Symbolic code
    names (``C++``, ``C++20``) are also excluded: unicode61 tokenizes
    them down to bare characters, so an FTS term would only flood
    candidates with noise; they are matched exact-only by the lexical
    layer via ``_symbolic_code_tokens()``.
    """
    terms, seen, non_han_query = _han_fts_terms(query)
    symbolic = set(_symbolic_code_tokens(non_han_query))
    # unicode61 glues a Korean particle onto whatever precedes it, including
    # a Latin word: `ModelForge가` is one index token, and so is `honcho는`.
    # An exact phrase term can never match either, so every term in a
    # Hangul-bearing query must take the prefix form -- even the ones that
    # `_recall_tokens()` has already stripped down to pure Latin.
    query_has_hangul = _has_hangul(query)
    for term in _expanded_query_tokens(_recall_tokens(non_han_query)):
        if term.startswith("-"):
            # FTS5-only terms never reach MATCH verbatim. The fragment's
            # components are added below via _hyphen_fragment_tokens().
            continue
        if term in symbolic:
            # Symbolic code names are handled by exact lexical matching
            # only; never emit an FTS5 term for them.
            continue
        term = term.replace('"', '""').strip()
        if not term:
            continue
        if _has_hangul(term) or query_has_hangul:
            stem = _strip_ko_josa(term)
            if len(stem) >= 2:
                if stem not in seen:
                    seen.add(stem)
                    # Quote before the wildcard. A bare `stem*` is parsed as
                    # FTS5 syntax, so a stem carrying `/`, `:` or `-` raises
                    # (`syntax error near "/"`, `no such column: ...`) and
                    # kills the whole MATCH before any fallback can run.
                    terms.append(f'"{stem}"*')
                continue
        if term not in seen:
            seen.add(term)
            terms.append(f'"{term}"')
    for component in _hyphen_fragment_tokens(non_han_query):
        component = component.replace('"', '""').strip()
        if component and component not in seen:
            seen.add(component)
            terms.append(f'"{component}"')
    return terms


def _has_cjk(text: str) -> bool:
    """Check if text contains any CJK characters."""
    return any(_is_cjk_char(ch) for ch in text)


def _cjk_like_search(
    conn: sqlite3.Connection,
    query: str,
    k: int = 20,
    working: bool = False,
    *,
    where_sql: Optional[str] = None,
    where_params: Tuple[Any, ...] = (),
) -> List[Dict]:
    """Fallback LIKE search for CJK text.

    The default unicode61 FTS5 tokenizer does not index CJK characters
    on this SQLite build. When a CJK query produces zero FTS results,
    fall back to scanning content via LIKE for each unique CJK character
    in the query. Rows matching more query characters rank higher.

    This is slower than FTS but correctness matters more than speed for
    underserved CJK users. Once FTS5 gets tokenchars or ICU support,
    this function can be removed.
    """
    cjk_chars = sorted(set(ch for ch in query if _is_cjk_char(ch)))
    if not cjk_chars or k <= 0:
        return []

    if working:
        table = "working_memory"
        id_col = "id"
    else:
        table = "episodic_memory"
        id_col = "rowid"

    # Build parameterized LIKE clauses for each CJK character
    conditions = " OR ".join("content LIKE ? ESCAPE '\\'" for _ in cjk_chars)
    params = [f"%{ch}%" for ch in cjk_chars]
    eligibility = f" AND ({where_sql})" if where_sql else ""
    elig_params = tuple(where_params) if where_sql else ()
    # Also search for mixed CJK+ASCII: any of the CJK chars must be present
    try:
        all_rows = conn.execute(
            f"SELECT {id_col}, content FROM {table} WHERE ({conditions}){eligibility} LIMIT ?",
            (*params, *elig_params, k * 5),
        ).fetchall()
    except Exception:
        return []

    if not all_rows:
        return []

    # Score: count how many unique CJK chars from the query appear in each row
    scored = []
    for row in all_rows:
        rid = row[id_col]
        content = row["content"]
        score = sum(1 for ch in cjk_chars if ch in content) / max(len(cjk_chars), 1)
        if score > 0:
            scored.append((rid, score))

    scored.sort(key=lambda x: x[1], reverse=True)
    result_key = "id" if working else "rowid"
    return [{result_key: rid, "rank": -score} for rid, score in scored[:k]]


# ---------------------------------------------------------------------------
# Cyrillic FTS5 fallback (Russian)
#
# Russian is morphologically rich: a single lemma produces many inflected
# surface forms (тёмная / тёмную / тёмной, встреча / встречи / встречу).
# The default unicode61 FTS5 tokenizer has no built-in stemmer for Russian,
# so direct FTS5 queries match only the exact surface form.
#
# When a Russian query produces zero FTS5 results, we fall back to a
# LIKE-based scan and rank candidates by trigram Jaccard similarity
# between query and content words. This mirrors _cjk_like_search
# (issue #168) but with n-gram scoring, which is significantly more
# discriminative for inflected languages than the single-character
# coverage used for CJK.
#
# NOTE: the regex [а-яёА-ЯЁ] covers Russian and some Cyrillic neighbours
# (Ukrainian, Bulgarian, etc.) but does NOT include Serbian/Mongolian
# Cyrillic characters (ђ ћ џ њ љ ө ү). These can be added later if needed.
#
# No new dependencies, no schema migration, no FTS5 changes. The fallback
# activates only when FTS5 returns zero rows AND the query contains
# Cyrillic characters.
#
# Priority: if a query contains both CJK and Cyrillic, the CJK fallback
# takes precedence (checked first). This is unlikely in practice but
# documented here for clarity.
# ---------------------------------------------------------------------------

_CYRILLIC_CHAR_RE = re.compile(r"[а-яёА-ЯЁ]")


def _has_cyrillic(text: str) -> bool:
    """True if text contains at least one Russian/Cyrillic character.

    Matches [а-яёА-ЯЁ] which covers Russian and some neighbours but
    not Serbian/Mongolian Cyrillic — see module-level note.
    """
    return bool(_CYRILLIC_CHAR_RE.search(text))


def _ngrams(s: str, n: int = 3) -> set:
    """Return the set of length-n sliding n-grams of s.

    For strings shorter than n, returns the whole string as a single
    n-gram to keep the Jaccard math well-defined.
    """
    if len(s) < n:
        return {s}
    return {s[i:i + n] for i in range(len(s) - n + 1)}


def _normalize_cyrillic_text(text: str) -> str:
    """Fold case and optional Russian ё spelling for fallback matching only."""
    return text.lower().replace("ё", "е")


def _cyrillic_score(query: str, content: str, n: int = 3) -> float:
    """Trigram Jaccard score in [0, 1] for Russian/Cyrillic recall.

    For each query word, find the best-matching content word by Jaccard
    similarity of their character n-gram sets. Return the mean across
    query words. Words shorter than 3 characters are ignored to avoid
    noisy matches on stop words and punctuation. Case and ё/е spelling
    are folded before extracting n-grams; stored content is unchanged.

    N-gram sets are computed once per unique word and cached in a dict
    to avoid redundant recomputation when the same content word is
    compared against multiple query words.
    """
    q_words = [
        w for w in re.findall(r"[а-яёa-z0-9]+", _normalize_cyrillic_text(query)) if len(w) >= 3
    ]
    c_words = [
        w for w in re.findall(r"[а-яёa-z0-9]+", _normalize_cyrillic_text(content)) if len(w) >= 3
    ]
    if not q_words or not c_words:
        return 0.0
    # Cache n-gram sets to avoid recomputing the same word multiple times.
    ng_cache: dict = {}
    total = 0.0
    for qw in q_words:
        if qw not in ng_cache:
            ng_cache[qw] = _ngrams(qw, n)
        q_ng = ng_cache[qw]
        best = 0.0
        for cw in c_words:
            if cw not in ng_cache:
                ng_cache[cw] = _ngrams(cw, n)
            c_ng = ng_cache[cw]
            union = q_ng | c_ng
            if not union:
                continue
            jacc = len(q_ng & c_ng) / len(union)
            if jacc > best:
                best = jacc
        total += best
    return total / len(q_words)


def _cyrillic_like_search(
    conn: sqlite3.Connection,
    query: str,
    k: int = 20,
    working: bool = False,
    *,
    where_sql: Optional[str] = None,
    where_params: Tuple[Any, ...] = (),
) -> List[Dict]:
    """LIKE-based FTS5 fallback for Russian/Cyrillic text.

    Candidate generation: scan ``working_memory``/``episodic_memory`` for
    rows whose content contains any 4+ character word from the query as
    a substring. Re-rank the candidate set by trigram Jaccard similarity
    so that inflected forms of the same lemma (тёмная/тёмную/тёмной)
    receive comparable scores regardless of which surface form appears
    in the stored text.

    Python scoring is bounded to ``k * 5`` candidates. Original-prefix
    matches get half the pool first, and folded-only matches get the
    remaining slots. Extra original-prefix matches fill any space left.
    Both groups use a stable identifier order.
    """
    if not _has_cyrillic(query):
        return []
    if working:
        table, id_col = "working_memory", "id"
    else:
        table, id_col = "episodic_memory", "rowid"

    # SQLite's default LOWER() and LIKE are ASCII-only, so they cannot
    # case-fold Cyrillic letters (Т ≠ т, Ё ≠ ё). Register a Python
    # UDF for Unicode case-folding and ё/е normalization, matching the
    # scorer. Without the spelling fold here, candidates are lost before
    # re-ranking. Re-registering the same name and arity is safe.
    conn.create_function(
        "_py_cyrillic_normalize", 1,
        lambda s: _normalize_cyrillic_text(s) if isinstance(s, str) else s,
    )
    conn.create_function(
        "_py_cyrillic_lower", 1,
        lambda s: s.lower() if isinstance(s, str) else s,
    )

    # Use a 4-character prefix for LIKE matching. Query words and
    # stored content are inflected forms of the same lemma (тёмная
    # vs тёмную), so the 4-char prefix is the most reliable cheap
    # over-selector that still prunes the candidate set down to a
    # trigram-scoring-sized slice.
    q_words = [
        w for w in re.findall(r"[а-яёa-z0-9]+", _normalize_cyrillic_text(query)) if len(w) >= 4
    ]
    if not q_words:
        return []

    original_words = [
        w for w in re.findall(r"[а-яёa-z0-9]+", query.lower()) if len(w) >= 4
    ]
    budget = k * 5
    if budget <= 0:
        return []
    original_conditions = " OR ".join(
        ["_py_cyrillic_lower(content) LIKE ? ESCAPE '\\'"] * len(original_words)
    )
    folded_conditions = " OR ".join(
        ["_py_cyrillic_normalize(content) LIKE ? ESCAPE '\\'"] * len(q_words)
    )
    original_params = [f"%{w[:4]}%" for w in original_words]
    folded_params = [f"%{w[:4]}%" for w in q_words]
    eligibility = f" AND ({where_sql})" if where_sql else ""
    elig_params = tuple(where_params) if where_sql else ()
    try:
        original_rows = conn.execute(
            f"SELECT {id_col}, content FROM {table} WHERE ({original_conditions}){eligibility}"
            f" ORDER BY {id_col} LIMIT ?",
            (*original_params, *elig_params, budget),
        ).fetchall()
        original_count = min(len(original_rows), budget // 2)
        variant_rows = conn.execute(
            f"SELECT {id_col}, content FROM {table} WHERE ({folded_conditions})"
            f" AND NOT ({original_conditions}){eligibility} ORDER BY {id_col} LIMIT ?",
            (*folded_params, *original_params, *elig_params, budget - original_count),
        ).fetchall()
    except Exception:
        return []

    remaining = budget - len(variant_rows)
    all_rows = original_rows[:original_count] + variant_rows + original_rows[original_count:remaining]
    if not all_rows:
        return []

    scored = []
    for row in all_rows:
        rid = row[id_col]
        content = row["content"]
        score = _cyrillic_score(query, content)
        if score > 0:
            scored.append((rid, score))

    scored.sort(key=lambda x: x[1], reverse=True)
    result_key = "id" if working else "rowid"
    return [{result_key: rid, "rank": -score} for rid, score in scored[:k]]


def _fts_row_filter(table: str, id_col: str, where_sql: Optional[str]) -> str:
    if not where_sql:
        return ""
    memory_table = "working_memory" if table == "fts_working" else "episodic_memory"
    return (
        f" AND EXISTS (SELECT 1 FROM {memory_table}"
        f" WHERE {memory_table}.{id_col} = {table}.{id_col} AND ({where_sql}))"
    )


def _fts_staged_rows(
    conn: sqlite3.Connection,
    table: str,
    id_col: str,
    query: str,
    k: int,
    expansion_terms: List[str],
    *,
    where_sql: Optional[str] = None,
    where_params: Tuple[Any, ...] = (),
) -> List[Dict]:
    """Fill the bounded candidate budget with exact hits before expansions.

    The pool handed to Python is capped (``LIMIT k``), so a single MATCH over
    ``exact OR prefix`` lets the prefix branch spend the whole budget on rows
    that share nothing but an opening substring. Reserving part of the budget
    rather than raising it keeps recall cost independent of how many
    near-prefix rows the corpus happens to hold.

    The second stage is skipped when it would repeat the first: a query with
    no Hangul produces identical term lists, and running the same MATCH twice
    would be a pure cost regression for every non-Korean caller.

    Ranks come from one final pass over the expansion terms, never from the
    precise stage. bm25 scores two different MATCH expressions on two
    different scales, and the callers min/max-normalize ``rank`` across the
    whole candidate set -- mixing scales silently reweights every row.

    Staging decides *membership* only. The returned rows are re-sorted onto
    the single expansion-term scale, exactly the order a plain
    ``ORDER BY rank, {id_col}`` produced before, so reserving budget cannot
    quietly promote an exact hit over a better-ranked row.

    Every stage needs a cap of its own, including the first, because a term
    can flood at any width. A raw prefix term floods two ways: downward, as
    ``시스템의`` matches the family ``시스템`` does, and sideways, as
    ``"바나나"*`` matches 61 rows of ``바나나NN``. Even the exact phrase can
    flood, on a corpus where many documents legitimately carry the literal
    token -- letting it take every slot would starve the inflected forms that
    only the widened term reaches. Capping each stage below the total means
    no single failure mode can consume the pool.

    The budgets are cumulative, not per-stage, so a stage that returns fewer
    rows than its share gives the remainder to the next one. Exact and
    widened together still stop at half the pool, unchanged from when they
    were one stage, because exact matches are a strict subset of what the
    widened term reaches -- reserving for them shifts *membership* toward
    literal hits without enlarging the pool. Thirds and halves need no
    per-corpus constant.
    """
    match_sql = f"SELECT {id_col}, rank FROM {table} WHERE {table} MATCH ?"
    # Apply row eligibility before capping each stage, on the same BM25 corpus.
    match_sql += _fts_row_filter(table, id_col, where_sql)
    match_sql += f" ORDER BY rank, {id_col} LIMIT"
    precise_terms = _fts_precise_terms(query)
    if not precise_terms or precise_terms == expansion_terms:
        rows = conn.execute(
            f"{match_sql} {int(k)}", (" OR ".join(expansion_terms), *where_params)
        ).fetchall()
        return [{id_col: r[id_col], "rank": r["rank"]} for r in rows]
    exact_terms = _fts_precise_terms(query, widen=False)

    ordered_ids: List[Any] = []
    seen_ids: Set[Any] = set()
    for terms, budget in (
        (exact_terms, max(1, k // 3)),
        (precise_terms, max(1, k // 2)),
        (expansion_terms, k),
    ):
        if len(ordered_ids) >= budget:
            continue
        for r in conn.execute(f"{match_sql} {int(budget)}", (" OR ".join(terms), *where_params)):
            rid = r[id_col]
            if rid in seen_ids:
                continue
            seen_ids.add(rid)
            ordered_ids.append(rid)
            if len(ordered_ids) >= budget:
                break
    if not ordered_ids:
        return []

    match = " OR ".join(expansion_terms)
    # FTS5 takes a rowid constraint into the virtual table and repeats the whole
    # MATCH once per id (#1518), so rowid pools are always streamed.
    if id_col != "rowid" and len(
        next(_recall_id_batches(conn, ordered_ids, reserved=1))
    ) == len(ordered_ids):
        # Small pools keep the filtered, single-statement lookup.
        rank_rows = _select_recall_rows_by_ids(
            conn,
            f"SELECT {id_col}, rank FROM {table}"
            f" WHERE {id_col} IN ({{placeholders}}) AND {table} MATCH ?",
            ordered_ids, (match,), key=id_col,
        )
    else:
        # Stream the scan once, retaining at most the selected pool in ranks.
        # FTS working IDs are UNINDEXED, so batching them would repeat it.
        rank_rows = (
            r for r in conn.execute(
                f"SELECT {id_col}, rank FROM {table} WHERE {table} MATCH ?", (match,)
            ) if r[id_col] in seen_ids
        )
    ranks = {r[id_col]: r["rank"] for r in rank_rows}
    # An exact hit the expansion terms cannot reach keeps the pool slot but
    # scores last, so it never displaces a row the ranking actually measured.
    worst = max(ranks.values()) if ranks else 0.0
    rows = [{id_col: rid, "rank": ranks.get(rid, worst)} for rid in ordered_ids]
    rows.sort(key=lambda r: (r["rank"], r[id_col]))
    return rows


class _FTSRowsWithExcludedMatches(list[Dict]):
    """Eligible supplemental rows when the primary MATCH found only excluded rows."""


def _fts_primary_rows(
    conn: sqlite3.Connection, table: str, id_col: str, query: str, k: int, terms: List[str],
    *, filter_before_limit: bool, where_sql: Optional[str], where_params: Tuple[Any, ...],
    scope_sql: Optional[str], scope_params: Tuple[Any, ...],
) -> Tuple[List[Dict], bool]:
    """Return ranked rows and whether only out-of-filter matches were visible."""
    if not filter_before_limit:
        return _fts_staged_rows(conn, table, id_col, query, k, terms), False

    # Keep ranking and the presence probe in one read snapshot. An existing
    # caller transaction already provides that snapshot and stays untouched.
    own_snapshot = not conn.in_transaction
    if own_snapshot:
        conn.execute("BEGIN")
    try:
        rows = _fts_staged_rows(
            conn, table, id_col, query, k, terms, where_sql=where_sql, where_params=where_params,
        )
        if rows:
            return rows, False
        # The widened precise terms cover the exact stage too. MATCH here
        # ignores the date/source filters, but honors caller visibility.
        presence = f"SELECT 1 FROM {table} WHERE {table} MATCH ?"
        presence += _fts_row_filter(table, id_col, scope_sql) + " LIMIT 1"
        precise = _fts_precise_terms(query)
        for probe_terms in (terms, precise if precise != terms else ()):
            if probe_terms and conn.execute(
                presence, (" OR ".join(probe_terms), *scope_params),
            ).fetchone() is not None:
                return rows, True
        return rows, False
    finally:
        if own_snapshot:
            conn.rollback()


def _fts_search(
    conn: sqlite3.Connection, query: str, k: int = 20,
    *, where_sql: Optional[str] = None, where_params: Tuple[Any, ...] = (),
    vector_rowids: Collection[int] = (),
    filter_before_limit: bool = False,
    scope_sql: Optional[str] = None, scope_params: Tuple[Any, ...] = (),
) -> List[Dict]:
    """Search FTS5 episodes and fill spare slots for eligible Kana substrings.

    Natural assistant queries contain stopwords that make phrase-style FTS
    miss exact memories. Use stopword-filtered OR terms by default; precision
    is restored later by lexical reranking and abstention thresholds.
    """
    terms = _fts_query_terms(query)
    if not terms:
        # CJK text produces zero FTS terms on builds without tokenchars.
        # Fall back to LIKE-based CJK search.
        if _has_cjk(query):
            return _cjk_like_search(
                conn, query, k=k, working=False,
                where_sql=where_sql, where_params=where_params,
            )
        # Cyrillic text (Russian) also produces zero FTS terms because
        # the default unicode61 tokenizer has no built-in stemmer for
        # inflected Cyrillic surface forms.
        # NOTE: CJK is checked first — if a query contains both CJK and
        # Cyrillic (unlikely), the CJK fallback takes precedence.
        if _has_cyrillic(query):
            return _cyrillic_like_search(
                conn, query, k=k, working=False,
                where_sql=where_sql, where_params=where_params,
            )
        return []
    rows, only_excluded = _fts_primary_rows(
        conn, "fts_episodes", "rowid", query, k, terms,
        filter_before_limit=filter_before_limit, where_sql=where_sql, where_params=where_params,
        scope_sql=scope_sql, scope_params=scope_params,
    )
    if not rows and not only_excluded:
        if _has_cjk(query):
            return _cjk_like_search(
                conn, query, k=k, working=False,
                where_sql=where_sql, where_params=where_params,
            )
        if _has_cyrillic(query):
            return _cyrillic_like_search(
                conn, query, k=k, working=False,
                where_sql=where_sql, where_params=where_params,
            )
    rows = _supplement_kana_episodic(
        conn, query, rows, k, where_sql, where_params, vector_rowids, only_excluded=only_excluded,
    )
    return _FTSRowsWithExcludedMatches(rows) if only_excluded else rows


_CJK_SUPPLEMENT_CAP = 16
_CJK_SUPPLEMENT_RAW_LIMIT = 257
_CJK_SUPPLEMENT_HEAD_ROWS = 384
_CJK_SUPPLEMENT_TAIL_ROWS = 128
_CJK_SUPPLEMENT_MAX_PAIRS = 32
_CJK_SUPPLEMENT_MAX_RUNS = 4


def _cjk_supplement_fts_exclusions(
    conn, query, rows, k, terms, *, only_excluded=False, scope_sql=None, scope_params=(),
):
    """Return exclusions and Han overflow evidence, or decline a saturated regular pool."""
    ranked_ids = {row["id"] for row in rows}
    # An empty eligible pool can still hide a saturated raw MATCH.
    precise_terms = _fts_precise_terms(query) if len(rows) < k and not only_excluded else None
    if precise_terms is not None and (not precise_terms or precise_terms == terms):
        return ranked_ids, set(), ()

    match_sql = "SELECT id FROM fts_working WHERE fts_working MATCH ?"
    match_sql += _fts_row_filter("fts_working", "id", scope_sql) + " LIMIT ?"
    raw = conn.execute(match_sql, (" OR ".join(terms), *scope_params, _CJK_SUPPLEMENT_RAW_LIMIT)).fetchall()
    raw_saturated = len(raw) == _CJK_SUPPLEMENT_RAW_LIMIT
    raw_ids = {row["id"] for row in raw}
    overflow = raw_ids - ranked_ids
    han_runs = _HAN_RUN_RE.findall(query)
    if not any(len(run) > 1 for run in han_runs):
        if raw_saturated:
            return None
        return ranked_ids | raw_ids, set(), ()
    if not raw_saturated and not overflow:
        return ranked_ids | raw_ids, set(), ()

    # Whole Han phrases and other MATCH terms count toward saturation.
    # Expansion-only matches must not close the supplement on their own.
    han_terms, _, _ = _han_fts_terms(query)
    han_expansion = set(han_terms)
    regular_terms = [term for term in terms if term not in han_expansion]
    regular_terms.extend(f'"{_cjk_bigram(run)}"' for run in dict.fromkeys(han_runs))
    regular = conn.execute(
        match_sql, (" OR ".join(regular_terms), *scope_params, _CJK_SUPPLEMENT_RAW_LIMIT),
    ).fetchall()
    if len(regular) == _CJK_SUPPLEMENT_RAW_LIMIT:
        return None
    regular_ids = {row["id"] for row in regular}
    if raw_saturated:
        # The truncated raw list cannot classify overflow. Every expanded
        # Han term also has a unigram in MATCH, so test those characters
        # directly in the supplement's bounded working-memory windows.
        han_chars = tuple(dict.fromkeys(char for run in han_runs for char in run))
        return ranked_ids | regular_ids, set(), han_chars
    return ranked_ids | regular_ids, overflow - regular_ids, ()


def _cjk_supplement_candidates(conn, groups, where_sql=None, where_params=(), *, working=True):
    """Fetch substring matches from bounded rowid windows after visibility filters."""
    sql_groups = sorted(groups, key=len)
    predicate = " AND ".join(
        "(" + " OR ".join("instr(content, ?)" for _ in group) + ")"
        for group in sql_groups
    )
    patterns = tuple(pair for group in sql_groups for pair in group)
    visibility = f" AND ({where_sql})" if where_sql else ""
    params = (*patterns, *where_params) if where_sql else patterns
    getlimit = getattr(conn, "getlimit", None)
    limit = getlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER) if callable(getlimit) else 999
    filter_pairs_in_python = len(params) > limit
    if filter_pairs_in_python:
        # Keep visibility in SQL and evaluate only the pair predicate locally.
        # The rowid windows still bound this fallback to at most 512 rows.
        predicate = "1"
        params = params[len(patterns):]
    if working:
        selection = (
            "WITH bounds AS (SELECT coalesce((SELECT rowid FROM working_memory"
            f" ORDER BY rowid LIMIT 1 OFFSET {_CJK_SUPPLEMENT_HEAD_ROWS - 1}),"
            "9223372036854775807) AS head,"
            " (SELECT rowid FROM working_memory ORDER BY rowid DESC LIMIT 1"
            f" OFFSET {_CJK_SUPPLEMENT_TAIL_ROWS - 1}) AS tail)"
            " SELECT rowid,id,content FROM working_memory"
            " WHERE (rowid <= (SELECT head FROM bounds) OR rowid >= (SELECT tail FROM bounds))"
            " AND "
        )
    else:
        # Limit the rowids before applying visibility. Starting the outer
        # lookup from windows keeps date indexes from driving a wide scan.
        selection = (
            "WITH head AS (SELECT rowid AS rid FROM episodic_memory"
            f" ORDER BY rowid LIMIT {_CJK_SUPPLEMENT_HEAD_ROWS}),"
            " tail AS (SELECT rowid AS rid FROM episodic_memory"
            f" ORDER BY rowid DESC LIMIT {_CJK_SUPPLEMENT_TAIL_ROWS}),"
            " windows AS (SELECT rid FROM head UNION SELECT rid FROM tail)"
            " SELECT episodic_memory.rowid,id,content FROM windows"
            " CROSS JOIN episodic_memory ON episodic_memory.rowid = windows.rid WHERE "
        )
    rows = conn.execute(f"{selection}{predicate}{visibility}", params).fetchall()
    if filter_pairs_in_python:
        return [
            row for row in rows
            if row["content"] is not None
            and all(any(pair in row["content"] for pair in group) for group in sql_groups)
        ]
    return rows


_KANA_PHRASE_RE = re.compile(r"[\u3041-\u3096\u30a1-\u30fa\u30fc]+")


def _supplement_kana_episodic(conn, query, rows, k, where_sql, where_params, vector_rowids, *, only_excluded=False):
    """Keep exact Kana substrings reachable when partial FTS results exist."""
    phrase = query.strip()
    if ((not rows and not only_excluded) or k <= 0 or not 2 <= len(phrase) <= _CJK_SUPPLEMENT_MAX_PAIRS + 1
            or not _KANA_PHRASE_RE.fullmatch(phrase)):
        return rows

    seen = {row["rowid"] for row in rows}
    try:
        slots = k - len(rows)
        if where_sql and slots < _CJK_SUPPLEMENT_CAP:
            # Keep raw ranks intact for BM25 normalization. Visibility only
            # decides how many of the bounded supplement's slots are free.
            visible_ranked = _select_recall_rows_by_ids(
                conn, "SELECT rowid FROM episodic_memory NOT INDEXED "
                f"WHERE rowid IN ({{placeholders}}) AND ({where_sql})",
                seen, where_params, key="rowid",
            )
            slots = k - len(visible_ranked)
        cap = min(slots, _CJK_SUPPLEMENT_CAP)
        if cap <= 0:
            return rows
        candidates = _cjk_supplement_candidates(
            conn, [(phrase,)], where_sql, where_params, working=False,
        )
    except sqlite3.OperationalError:
        return rows
    seen.update(vector_rowids)
    # Newest eligible substrings fill the spare slots. Their score comes from
    # lexical relevance in recall, so they never enter BM25 normalization.
    supplement = [row["rowid"] for row in candidates if row["rowid"] not in seen]
    return rows + [
        {"rowid": rid, "rank": None, "cjk_supplement": True}
        for rid in sorted(supplement, reverse=True)[:cap]
    ]


def _supplement_cjk_working(
    conn, query, rows, k, terms, *, where_sql=None, where_params=(), only_excluded=False,
    scope_sql=None, scope_params=(),
):
    """Recover strong CJK rows outside a nonempty FTS pool, with bounded work."""
    cap = min(k, _CJK_SUPPLEMENT_CAP)
    if cap <= 0 or (not rows and not only_excluded) or not _has_cjk(query):
        return rows
    groups = [
        tuple(dict.fromkeys(run[i:i + 2] for i in range(len(run) - 1)))
        for run in re.findall(r"[\u4e00-\u9fff\u3400-\u4dbf\u3040-\u30ff\uac00-\ud7af]+", query)
        if len(run) >= 2
    ]
    anchors = tuple(dict.fromkeys(anchor for group in groups for anchor in group))
    if (not anchors or len(anchors) > _CJK_SUPPLEMENT_MAX_PAIRS
            or len(groups) > _CJK_SUPPLEMENT_MAX_RUNS):
        return rows

    # A shared pair can identify the topic without supporting a second
    # requested fact. Require an independent pair where that run has one.
    groups = [
        tuple(pair for pair in group if sum(pair in other for other in groups) == 1) or group
        for group in groups
    ]
    try:
        exclusions = _cjk_supplement_fts_exclusions(
            conn, query, rows, k, terms, only_excluded=only_excluded,
            scope_sql=scope_sql, scope_params=scope_params,
        )
        if exclusions is None:
            return rows
        seen, han_overflow, han_chars = exclusions
        candidates = _cjk_supplement_candidates(conn, groups, where_sql, where_params)
    except sqlite3.OperationalError:
        return rows

    tokens = _recall_tokens(query)
    prepared = _prepare_lexical_query(tokens, query.lower())
    floor = _minimum_recall_relevance(tokens)
    evidence = 1 if len(anchors) <= 2 else 2
    scored = []
    for row in candidates:
        content = row["content"]
        mid = row["id"]
        if mid in seen:
            continue
        seen.add(mid)
        if sum(anchor in content for anchor in anchors) < evidence:
            continue
        score = _lexical_relevance_for_query(prepared, content)
        if score > 0 and score >= floor:
            # Keep the original supplement's candidates ahead of recovered
            # Han overflow when both qualify for the same bounded budget.
            expansion_hit = mid in han_overflow or any(char in content for char in han_chars)
            scored.append((expansion_hit, -score, row["rowid"], mid))
    scored.sort()
    return rows + [
        {"id": mid, "rank": None, "cjk_supplement": True}
        for _, _, _, mid in scored[:cap]
    ]


def _fts_search_working(
    conn: sqlite3.Connection, query: str, k: int = 20,
    *, where_sql: Optional[str] = None, where_params: Tuple[Any, ...] = (),
    filter_before_limit: bool = False,
    scope_sql: Optional[str] = None, scope_params: Tuple[Any, ...] = (),
) -> List[Dict]:
    """Search FTS5 working memory and return ids with ranks."""
    terms = _fts_query_terms(query)
    if not terms:
        if _has_cjk(query):
            return _cjk_like_search(
                conn, query, k=k, working=True,
                where_sql=where_sql, where_params=where_params,
            )
        if _has_cyrillic(query):
            return _cyrillic_like_search(
                conn, query, k=k, working=True,
                where_sql=where_sql, where_params=where_params,
            )
        return []
    rows, only_excluded = _fts_primary_rows(
        conn, "fts_working", "id", query, k, terms,
        filter_before_limit=filter_before_limit, where_sql=where_sql, where_params=where_params,
        scope_sql=scope_sql, scope_params=scope_params,
    )
    if not rows and not only_excluded:
        if _has_cjk(query):
            return _cjk_like_search(
                conn, query, k=k, working=True,
                where_sql=where_sql, where_params=where_params,
            )
        if _has_cyrillic(query):
            return _cyrillic_like_search(
                conn, query, k=k, working=True,
                where_sql=where_sql, where_params=where_params,
            )
    rows = _supplement_cjk_working(
        conn, query, rows, k, terms, where_sql=where_sql, where_params=where_params, only_excluded=only_excluded,
        scope_sql=scope_sql, scope_params=scope_params,
    )
    return _FTSRowsWithExcludedMatches(rows) if only_excluded else rows


def _wm_vec_search(conn: sqlite3.Connection, query_embedding, k: int = 20,
                   *, where_sql: Optional[str] = None,
                   where_params: Tuple[Any, ...] = (),
                   report_incomplete: bool = False,
                   verify_gate_cosine: bool = False) -> Optional[List[Dict]]:
    """Vector search against working_memory.

    Prefer the dedicated sqlite-vec ``vec_working`` table when available.
    Fall back to the compatibility ``memory_embeddings`` JSON scan for older
    databases, unavailable sqlite-vec builds, or rows not yet backfilled.
    Returns dicts with 'id' and 'sim'. With report_incomplete, None signals
    that neither backend produced a completed search.
    """
    if np is None:
        return None if report_incomplete else []
    if where_sql is None:
        where_sql = "wm.superseded_by IS NULL AND (wm.valid_until IS NULL OR julianday(wm.valid_until) > julianday(?))"
        where_params = (datetime.now(timezone.utc).isoformat(),)

    sqlite_results = _wm_vec_search_sqlite(conn, query_embedding, k=k,
                                           where_sql=where_sql,
                                           where_params=where_params,
                                           verify_gate_cosine=verify_gate_cosine)
    if sqlite_results:
        return sqlite_results
    fallback = _wm_vec_search_fallback(conn, query_embedding, k=k,
                                       where_sql=where_sql,
                                       where_params=where_params)
    if fallback is None and not report_incomplete:
        return []
    return fallback


def _wm_vec_search_sqlite(conn: sqlite3.Connection, query_embedding, k: int = 20,
                          *, where_sql: str,
                          where_params: Tuple[Any, ...] = (),
                          verify_gate_cosine: bool = False) -> List[Dict]:
    """Search working-memory vectors via the dedicated sqlite-vec table."""
    if not _wm_vec_available(conn):
        return []
    query_norm = np.linalg.norm(query_embedding)
    if query_norm == 0:
        return []
    vec_type = _effective_vec_type(conn, "vec_working")
    emb_arr = np.array(query_embedding, dtype=np.float32)
    if query_norm > 0:
        emb_arr = emb_arr / query_norm
    emb_json = json.dumps(emb_arr.tolist())
    k = int(k)
    # sqlite-vec applies its KNN `k` limit before the relational working-memory
    # filters below. With many thread-scoped rows, asking for only the caller's
    # final `k` can select rows from other sessions, filter them all out, and
    # incorrectly trigger the expensive JSON-vector compatibility scan. Widen
    # the candidate neighborhood until enough filtered rows are found or the
    # vector table is exhausted, then return only the requested result count.
    try:
        # COUNT(*) on a vec0 virtual table is a full scan. Cache it across
        # read-only searches, invalidating on both external commits
        # (data_version) and writes through this connection (total_changes).
        count_stamp = (
            int(conn.execute("PRAGMA data_version").fetchone()[0]),
            int(conn.total_changes),
        )
        cached_count = getattr(conn, "_vec_working_count_cache", None)
        if cached_count is not None and cached_count[:2] == count_stamp:
            total_vectors = cached_count[2]
        else:
            total_vectors = int(conn.execute("SELECT COUNT(*) FROM vec_working").fetchone()[0])
            if isinstance(conn, _BeamConnection):
                conn._vec_working_count_cache = (*count_stamp, total_vectors)
    except Exception:
        return []
    if total_vectors == 0:
        return []
    scan_k = min(total_vectors, max(k * 25, 500))
    match_expr = {
        "bit": "vec_quantize_binary(?)",
        "int8": "vec_quantize_int8(?, 'unit')",
    }.get(vec_type, "?")
    # int8 and float32 rows are scored from their stored bytes (exact cosine),
    # so the query-side reference and the vector column are fetched up front.
    # Without them there is no cosine to report: abstain and let the caller's
    # exact compatibility scan score the candidate set instead of guessing
    # from the distance.
    query_ref: "Optional[Any]" = None
    use_blobs = vec_type in ("int8", "float32")
    if vec_type == "int8":
        try:
            query_ref = bytes(conn.execute(
                "SELECT vec_quantize_int8(?, 'unit')", (emb_json,)
            ).fetchone()[0])
        except Exception:
            query_ref = None
        if not query_ref:
            return []
    elif vec_type == "float32":
        # _vec_float32_blob_cosine() takes the query as a vector, not as a
        # quantized blob: the stored row blob is the raw float data, so there
        # is nothing to quantize on the query side.
        query_ref = emb_arr
    blob_col = ", vw.embedding" if use_blobs else ""
    rows = []
    while True:
        try:
            rows = conn.execute(f"""
                SELECT wm.id, vw.distance{blob_col}
                FROM vec_working vw
                JOIN working_memory wm ON wm.rowid = vw.rowid
                WHERE vw.embedding MATCH {match_expr}
                  AND k = ?
                  AND {where_sql}
                ORDER BY vw.distance
            """, (emb_json, scan_k, *where_params)).fetchall()
        except Exception:
            # An unusable vec table (or a store that cannot return the vector
            # column) has no blob to score: abstain rather than guess.
            return []
        if len(rows) >= k or scan_k >= total_vectors:
            break
        scan_k = min(total_vectors, scan_k * 2)
    # Membership has to follow the cosine this function reports, not the L2
    # order the window arrives in. The two only agree while every row is
    # unit-normalized: a vec0 KNN ranks by L2 distance, so on a store that may
    # still hold pre-normalization rows a bounded window can omit the best
    # cosine match entirely. _classify_vec_store_regime() is the format boundary
    # for exactly that property (a "pure" store is safe for raw-L2 KNN), so on
    # a store that is not pure and whose rows did not all fit the window,
    # abstain and let the caller's exact compatibility scan rank the candidate
    # set - the same conservative routing the episodic path uses - instead of
    # returning a wrong top-k.
    #
    # Below, a window that holds every candidate ranks exactly for every
    # blob-scored arm. For float32, a store in the normalized format also keeps
    # the bounded window exact, because the marker means its rows are stored
    # unit-length, so distance order is score order. For int8 it does not: the
    # marker records only that the write path normalized before quantizing, which
    # does not make the stored byte norms equal, so a bounded int8 window can
    # still omit a row with a higher blob cosine. That gap predates this change
    # and is not addressed here.
    if use_blobs and scan_k < total_vectors and (
        _classify_vec_store_regime(conn, "vec_working") != "pure"
    ):
        return []
    results = []
    keys = rows[0].keys() if rows else []
    for row in rows:
        distance = float(row["distance"])
        # Keep the existing caller contract: larger sim is better and roughly
        # cosine-like. int8 candidates come from their stored bytes; the other
        # arms keep their mapping, which stays comparable to the
        # memory_embeddings cosine fallback instead of collapsing to ~0 on high
        # dimensions.
        row_blob = row["embedding"] if "embedding" in keys else None
        sim = _wm_vec_row_sim(distance, vec_type, query_ref, row_blob)
        if sim is None:
            # int8/float32 candidate without a usable blob (see _wm_vec_row_sim).
            return []
        results.append({"id": row["id"], "sim": sim})
    # Re-rank before truncating. The distance-mapped arms are monotone in the
    # distance, so this is a no-op for them, but the blob-scored arms report an
    # exact cosine whose order can differ from the window's (legacy non-unit
    # rows), and the compatibility scan truncates by cosine too.
    results.sort(key=lambda item: item["sim"], reverse=True)
    results = results[:k]
    if vec_type in ("bit", "int8") and verify_gate_cosine and results:
        # Bit distances and the saturated int8 sign-based boost are ranking
        # signals. Use full vectors to enforce the cosine threshold.
        try:
            full_rows = _select_recall_rows_by_ids(
                conn,
                "SELECT memory_id AS id, embedding_json FROM memory_embeddings "
                "WHERE memory_id IN ({placeholders})",
                [result["id"] for result in results],
            )
        except sqlite3.Error:
            full_rows = []
        gate_sims = {
            row["id"]: _wm_full_embedding_cosine(row["embedding_json"], emb_arr)
            for row in full_rows
        }
        for result in results:
            result["gate_sim"] = gate_sims.get(result["id"])
    return results


def _wm_full_embedding_cosine(embedding_json: str, query_unit) -> Optional[float]:
    """Score a stored full embedding against a normalized query."""
    try:
        vec = np.array(json.loads(embedding_json), dtype=np.float32)
        if vec.shape != query_unit.shape:
            return None
        vec_norm = np.linalg.norm(vec)
        if not np.isfinite(vec_norm) or vec_norm == 0:
            return None
        sim = float(np.dot(query_unit, vec / vec_norm))
        return sim if np.isfinite(sim) else None
    except (TypeError, ValueError, OverflowError):
        return None


def _wm_vec_search_fallback(conn: sqlite3.Connection, query_embedding, k: int = 20,
                            *, where_sql: str,
                            where_params: Tuple[Any, ...] = ()) -> Optional[List[Dict]]:
    """Search JSON vectors, returning None if the compatibility scan cannot run."""
    cursor = conn.cursor()
    try:
        # BEAM mode: scan up to 500K rows for broad vector recall on large benchmark datasets
        _vec_limit = 500000 if _BEAM_MODE else 50000
        cursor.execute(f"""
            SELECT wm.id, me.embedding_json
            FROM memory_embeddings me
            JOIN working_memory wm ON me.memory_id = wm.id
            WHERE {where_sql}
            LIMIT ?
        """, (*where_params, _vec_limit))
    except Exception:
        return None
    rows = cursor.fetchall()
    if not rows:
        return []

    query_norm = np.linalg.norm(query_embedding)
    if query_norm == 0:
        return []
    query_unit = query_embedding / query_norm

    results = []
    for row in rows:
        try:
            vec = np.array(json.loads(row["embedding_json"]), dtype=np.float32)
            vec_norm = np.linalg.norm(vec)
            if vec_norm == 0:
                continue
            sim = float(np.dot(query_unit, vec / vec_norm))
            results.append({"id": row["id"], "sim": sim})
        except Exception:
            continue

    results.sort(key=lambda x: x["sim"], reverse=True)
    return results[:k]


def _cross_session_conflict_resolution_enabled() -> bool:
    """Master switch for the cross-session global contradiction pass (default off)."""
    return os.environ.get(
        "MNEMOSYNE_CROSS_SESSION_CONFLICT_RESOLUTION", "0"
    ).lower() in ("1", "true", "yes")


def _cross_session_min_gap_hours() -> float:
    """Min hour-gap for cross-session pairs. Defaults to 0: statements in
    independent threads are not subject to the intra-conversation back-to-back
    heuristic, so no minimum time gap is required between them."""
    try:
        return float(os.environ.get("MNEMOSYNE_CROSS_SESSION_MIN_GAP_HOURS", "0") or 0)
    except ValueError:
        return 0.0


_CROSS_SESSION_MAX_CANDIDATES_DEFAULT = 10000


def _cross_session_max_candidates() -> int:
    """Candidate-row cap for the cross-session SELECT, applied per bank.

    Bounds both the O(n^2) pairwise scan in `_detect_conflicts` (most global
    rows share ``source='conversation'``, so one large group is the common
    case) and the memory footprint of loading global rows plus their
    embeddings. Default 10000; override with
    ``MNEMOSYNE_CROSS_SESSION_MAX_CANDIDATES``.
    """
    raw = os.environ.get("MNEMOSYNE_CROSS_SESSION_MAX_CANDIDATES", "").strip()
    try:
        return max(1, int(raw)) if raw else _CROSS_SESSION_MAX_CANDIDATES_DEFAULT
    except ValueError:
        return _CROSS_SESSION_MAX_CANDIDATES_DEFAULT


def _decode_sqlite_vec_binary(blob: bytes, vec_type: str) -> np.ndarray:
    """Decode a raw sqlite-vec embedding BLOB into a float32 ndarray for cosine
    comparison (storage types from ``_effective_vec_type``).

    float32 BLOBs are stored byte-for-byte. int8 and bit are quantized forms of
    a unit-normalized vector; their global scale/sign factors cancel in cosine
    similarity, so returning a vector proportional to the stored one is
    sufficient for `_detect_conflicts`. Falls back to float32 for unknown types.
    """
    if vec_type == "int8":
        return np.frombuffer(blob, dtype=np.int8).astype(np.float32)
    if vec_type == "bit":
        bits = np.unpackbits(np.frombuffer(blob, dtype=np.uint8))
        return (bits.astype(np.float32) * 2.0) - 1.0
    return np.frombuffer(blob, dtype=np.float32).copy()


_CROSS_SESSION_MAX_LLM_VALIDATIONS = 20


def _cross_session_max_llm_validations() -> int:
    """Per-run cap on LLM confirmation calls during a cross-session apply.

    With `MNEMOSYNE_LLM_CONFLICT_DETECTION` on, an apply issues one
    `validate_conflict_pair` LLM call per confirmed candidate pair. Each call is
    a network round-trip that, for a provider tool, runs while the shared Beam
    access lock is held (it serializes auto-sleep and every other tool call), so
    unbounded LLM work would stall the whole provider. The cap bounds that to a
    fixed per-invocation budget; any candidate pairs beyond the cap are left
    pending for a later explicit run. Independent of `max_candidates`; override
    with ``MNEMOSYNE_CROSS_SESSION_MAX_LLM_VALIDATIONS`` (default 20).
    """
    raw = os.environ.get("MNEMOSYNE_CROSS_SESSION_MAX_LLM_VALIDATIONS", "").strip()
    try:
        return max(1, int(raw)) if raw else _CROSS_SESSION_MAX_LLM_VALIDATIONS
    except ValueError:
        return _CROSS_SESSION_MAX_LLM_VALIDATIONS

_CROSS_SESSION_VERDICT_TTL_DAYS_DEFAULT = 30


def _csverdict_content_sig(older_content: str, newer_content: str) -> str:
    """Stable signature of a pair's content snapshots.

    A cached verdict is only trustworthy for the exact contents it was
    recorded against: any content change of either memory (e.g.
    ``update_working`` keeps the id) makes the verdict stale. The pair is
    JSON-encoded as a two-element array so the encoding is length-
    delimited: no delimiter byte sequence can collide across the two
    contents (a "\n---\n" embedded in one memory cannot make a
    different pair hash to the same signature).
    """
    return hashlib.sha256(
        json.dumps([older_content, newer_content], separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _cross_session_verdict_ttl_days() -> int:
    """TTL (days) for cached cross-session LLM reject verdicts.

    Override with ``MNEMOSYNE_CROSS_SESSION_VERDICT_TTL_DAYS`` (default 30).
    A cached reject is re-adjudicated once its TTL elapses, so context
    drift is eventually revisited.
    """
    raw = os.environ.get("MNEMOSYNE_CROSS_SESSION_VERDICT_TTL_DAYS", "").strip()
    try:
        return max(1, int(raw)) if raw else _CROSS_SESSION_VERDICT_TTL_DAYS_DEFAULT
    except ValueError:
        return _CROSS_SESSION_VERDICT_TTL_DAYS_DEFAULT


# SQLite lower() only folds ASCII. Group other topics for full Python casefold comparison.
_PREF_TOPIC_KEY = "CASE WHEN topic GLOB '*[^ -~]*' THEN '' ELSE lower(topic) END"


class BeamMemory:
    """
    BEAM memory interface.
    """

    @property
    def _host_llm_hermes_home(self) -> Optional[str]:
        """The Hermes home whose profile decides this Beam's host LLM opt-in."""
        return self.__dict__.get("_host_llm_home")

    @_host_llm_hermes_home.setter
    def _host_llm_hermes_home(self, home: Optional[str]) -> None:
        self.__dict__["_host_llm_home"] = home
        if home:
            read_host_llm_settings(home)

    def __init__(self, session_id: str = "default", db_path: Path = None,
                 author_id: str = None, author_type: str = None,
                 channel_id: str = None, use_cloud: bool = False,
                 event_emitter: "Optional[Callable[[Any], None]]" = None):
        # Auto-seed config.yaml on first BeamMemory init (Hermes provider path)
        from mnemosyne.core.config import get_config
        get_config()  # idempotent — no-op if config.yaml already exists

        self.session_id = session_id
        self.author_id = author_id
        self.author_type = author_type
        self.channel_id = channel_id or session_id  # default channel = session
        # Canonical model-refresh writes are owner-scoped. Core BeamMemory has
        # no knowledge of Hermes profiles, so standalone use keeps the legacy
        # single-owner default. Integrations that know the active profile should
        # set this attribute after construction.
        self.canonical_owner_id = "default"
        self.agent_context = "primary"
        # Coerce path-like inputs (e.g. tempfile-produced strings) to a
        # Path so downstream consumers like _get_connection that do
        # `path.parent.mkdir(...)` don't blow up with
        # ``AttributeError: 'str' object has no attribute 'parent'``.
        # The previous contract was implicit (Path-only); making it
        # explicit here is backward-compatible -- a real Path stays a
        # Path -- and unbreaks every caller that passes a string,
        # including the test_identity_memory.py fixtures added by
        # PR #106 which now run on every PR's CI matrix.
        if db_path is not None and not isinstance(db_path, Path):
            db_path = Path(db_path)
        self.db_path = db_path or _default_db_path()
        self.use_cloud = use_cloud  # Enable LLM fact extraction during remember()
        self._extraction_client = None  # Lazy-loaded ExtractionClient
        self._extraction_buffer = []  # Buffer for batch extraction
        self._event_emitter = event_emitter  # Streaming event callback
        self.db_path = self.db_path.expanduser().resolve()
        with instance_connection(self.db_path):
            self._open_storage()

    def _open_storage(self) -> None:
        """Set up the schema, this instance's connection and its stores."""
        self.init_result = init_beam(self.db_path)
        self.conn = _get_connection(self.db_path)
        claim_connection(self.conn, self)

        # E6: ensure schema split + auto-migrate legacy TripleStore rows
        # to AnnotationStore. Honors MNEMOSYNE_AUTO_MIGRATE=0 for operators
        # who want explicit control. See:
        # - mnemosyne/migrations/e6_triplestore_split.py
        # - .hermes/ledger/memory-contract.md (E6)
        # Also ensure the legacy `triples` table exists -- the post-E6
        # production path no longer writes to it, but external scripts
        # (scripts/backfill_temporal_triples.py) and deprecation-period
        # callers of TripleStore still expect the table to be present.
        try:
            from mnemosyne.core.triples import init_triples
            init_triples(db_path=self.db_path)
        except Exception:
            logger.info("Regex extraction failed, skipping", exc_info=True)
        self._ensure_e6_schema_with_migration()

        # E6: shared AnnotationStore handle reusing this BeamMemory's
        # thread-local connection. Production call sites use `self.annotations`
        # instead of constructing fresh AnnotationStore(...) per call --
        # eliminates the per-call file-descriptor cost the post-E6 review
        # surfaced (every extraction/recall opened 2 connections + ran DDL).
        from mnemosyne.core.annotations import AnnotationStore
        self.annotations = AnnotationStore(db_path=self.db_path, conn=self.conn)

        # Owner-scoped canonical (single-source-of-truth) facts (issue #256).
        # Shares this BeamMemory's thread-local connection like AnnotationStore.
        # Lazily wired and additive — opening an existing DB just creates the
        # canonical_facts table on first init; nothing else changes.
        from mnemosyne.core.canonical import CanonicalStore
        self.canonical = CanonicalStore(db_path=self.db_path, conn=self.conn)

        # Media assets + moment index (RFC 0003 phase 0). Wired exactly like
        # CanonicalStore above: the store owns its own idempotent DDL, so
        # existing banks acquire the tables on next open with no migration
        # module. Zero lines in init_beam, which holds only first-party DDL.
        from mnemosyne.core.media import MediaStore
        self.media = MediaStore(db_path=self.db_path, conn=self.conn)

        # Phase 3: Episodic graph (shared connection)
        self.episodic_graph = None
        if EpisodicGraph is not None:
            try:
                self.episodic_graph = EpisodicGraph(conn=self.conn, db_path=self.db_path)
            except Exception:
                logger.info("Regex extraction failed, skipping", exc_info=True)

        # Phase 4: Veracity consolidator (shared connection)
        self.veracity_consolidator = None
        if VeracityConsolidator is not None:
            try:
                self.veracity_consolidator = VeracityConsolidator(conn=self.conn, db_path=self.db_path)
            except Exception:
                logger.info("Regex extraction failed, skipping", exc_info=True)

    # ------------------------------------------------------------------
    # E6 schema split + auto-migration
    # ------------------------------------------------------------------
    def _ensure_e6_schema_with_migration(self) -> None:
        """Ensure the AnnotationStore schema exists; auto-migrate legacy
        TripleStore rows on first run with a pre-E6 database.

        Idempotent. Safe to call on fresh installs (no triples table to
        migrate) and on databases that have already been migrated.

        Respects ``MNEMOSYNE_AUTO_MIGRATE=0`` for operators who want
        explicit control over schema migrations. When auto-migration is
        disabled and a migration would have been required, log a clear
        warning pointing at the manual migration script -- the AnnotationStore
        schema is still created so downstream code can run, but legacy rows
        remain in the triples table until the operator runs the script.

        Failures are caught and logged; init does not raise. The provider
        layer's silent-fail pattern (C27) would mask any exception we
        raised here, so logging is the visible channel for now. The user-
        facing pattern is "migration ran (or didn't), continue with
        whatever schema state we have."
        """
        import os
        from mnemosyne.core.annotations import ANNOTATION_KINDS, init_annotations

        logger = logging.getLogger(__name__)

        # Always ensure the annotations table exists (cheap, idempotent).
        try:
            init_annotations(self.db_path)
        except Exception as e:
            logger.error("E6: failed to initialize annotations schema: %s", e)
            return

        # Honor opt-out for operators who want explicit migrations only.
        if os.environ.get("MNEMOSYNE_AUTO_MIGRATE", "1") == "0":
            # If a migration would be needed, leave a warning so operators
            # see something concrete in their logs.
            try:
                cursor = self.conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='triples'"
                )
                if cursor.fetchone() is not None:
                    placeholders = ",".join("?" * len(ANNOTATION_KINDS))
                    cursor = self.conn.execute(
                        f"SELECT COUNT(*) FROM triples WHERE predicate IN ({placeholders})",
                        tuple(ANNOTATION_KINDS),
                    )
                    pending = cursor.fetchone()[0]
                    if pending > 0:
                        logger.warning(
                            "E6: MNEMOSYNE_AUTO_MIGRATE=0 and %d annotation "
                            "rows remain in the legacy triples table. Run "
                            "`python scripts/migrate_triplestore_split.py "
                            "--db %s` to migrate manually.",
                            pending,
                            self.db_path,
                        )
            except Exception as e:
                logger.debug("E6: opt-out probe failed: %s", e)
            return

        # Auto-migrate path. The migration logic lives inside the package
        # (mnemosyne.migrations.e6_triplestore_split) so pip-installed
        # deployments get the same auto-migrate behavior as source checkouts.
        # No filesystem-relative path resolution; just import.
        try:
            from mnemosyne.migrations.e6_triplestore_split import (
                migrate as _e6_migrate,
                has_pending_migration as _e6_has_pending,
            )

            # Fast-path: cheap index-driven existence check before any
            # heavyweight classify scan / Python-side set diff. Most BeamMemory
            # inits on a post-migration DB end here in microseconds.
            if not _e6_has_pending(self.conn):
                return

            # Flush any pending writes on our connection (init_beam commits
            # internally, but be defensive). The migration opens its own
            # connection; under WAL mode multiple connections to the same
            # SQLite file coexist without us closing ours.
            try:
                self.conn.commit()
            except Exception:
                logger.info("Regex extraction failed, skipping", exc_info=True)

            written = _e6_migrate(
                db_path=self.db_path,
                dry_run=False,
                backup=True,
                log_fn=lambda line: logger.info("E6 migrate: %s", line),
            )
            if written > 0:
                logger.warning(
                    "E6: auto-migrated %d annotation rows from triples → "
                    "annotations. Backup is at %s.pre_e6_backup "
                    "(from this run if newly created, or an earlier run if "
                    "the file already existed). "
                    "Set MNEMOSYNE_AUTO_MIGRATE=0 to disable auto-migration.",
                    written,
                    self.db_path,
                )
        except Exception as e:
            logger.error(
                "E6: auto-migration failed (continuing init with current schema "
                "state). Run `python scripts/migrate_triplestore_split.py "
                "--db %s` manually. Error: %s",
                self.db_path,
                e,
            )

    # ------------------------------------------------------------------
    # Working Memory
    # ------------------------------------------------------------------
    def _find_duplicate(self, content: str) -> Optional[str]:
        """Check for active exact content in working_memory for this session.
        Returns the existing memory_id if found, else None."""
        cursor = self.conn.cursor()
        now = datetime.now(timezone.utc).isoformat()
        cursor.execute("""
            SELECT id FROM working_memory
            WHERE session_id = ? AND content = ?
              AND superseded_by IS NULL
              AND (valid_until IS NULL OR julianday(valid_until) > julianday(?))
            LIMIT 1
        """, (self.session_id, content, now))
        row = cursor.fetchone()
        return row["id"] if row else None

    def _emit_event(self, event_type, memory_id: str, content: str = None,
                    source: str = None, importance: float = None,
                    metadata: Dict = None, delta: Dict = None) -> None:
        """Fire a streaming event if an emitter is registered."""
        if self._event_emitter is None:
            return
        try:
            from mnemosyne.core.streaming import MemoryEvent, EventType
            evt_type = EventType[event_type] if isinstance(event_type, str) else event_type
            event = MemoryEvent(
                event_type=evt_type,
                memory_id=memory_id,
                session_id=self.session_id,
                content=content,
                source=source,
                importance=importance,
                metadata=metadata,
                delta=delta,
            )
            self._event_emitter(event)
        except Exception:
            pass  # Streaming failures must never block memory operations

    def remember(self, content: str, source: str = "conversation",
                 importance: float = 0.5, metadata: Dict = None,
                 valid_until: str = None, scope: str = "session",
                 memory_id: str = None,
                 extract_entities: bool = False,
                 extract: bool = False,
                 veracity: str = "unknown",
                 trust_tier: str = None,
                 memory_type: str = None,
                 dedupe: bool = True,
                 author_id: str = None,
                 author_type: str = None,
                 _write_kind: object = "public",
                 _write_policy=None,
                 _write_policy_content: Optional[str] = None) -> Optional[str]:
        """Store into working_memory. Deduplicates exact content matches.

        When called from the legacy-compatible Mnemosyne.remember() path,
        memory_id is passed through so the legacy memories row and BEAM
        working_memory row stay addressable by the same ID. Direct BEAM calls
        still generate their own deterministic ID.

        Args:
            content: The text to remember
            source: Origin of the memory (e.g., "conversation", "document")
            importance: 0.0-1.0 relevance score
            metadata: Optional dict of additional fields
            valid_until: ISO timestamp when this memory expires
            scope: "session" or "global"
            memory_id: Optional ID for a new row. An occupied ID raises
                MemoryIdConflictError when a new row is required.
            extract_entities: If True, extract and store entity mentions as triples
            extract: If True, extract structured facts from content using LLM
                and store as triples. Default False.
            veracity: Confidence level -- 'stated', 'inferred', 'tool', 'imported', 'unknown'.
                Non-canonical labels are clamped to 'unknown' with a WARNING
            author_id: Per-write author identity. When either author_id or
                author_type is provided, the complete pair overrides self's
                identity for THIS write only (issue #914), and a missing half is
                stored as NULL rather than borrowed from the instance. The
                instance read identity (self.author_id, used by recall
                author-scoping) is never mutated.
            author_type: Per-write author type, same pair-override semantics.
                (mirrors the C12.b clamp at the hermes_memory_provider boundary).
            memory_type: Optional explicit MemoryType value (e.g. 'artifact').
                Overrides the content classifier entirely -- the classifier is
                not consulted when this is supplied. Unrecognized labels log a
                WARNING and fall back to classification, so a typo degrades to
                default behaviour rather than stripping the type. Callers that
                *know* what they are writing (a media caption is an artifact,
                whatever its words look like) should set this.
            dedupe: When False, skip the exact-content duplicate check and
                always write a new row.

                Callers writing programmatically-generated text need this. The
                dedup key is (session_id, content), and generated text collides
                far more readily than prose -- "a black frame", "a screenshot
                of a terminal window", a repeated slide. Two such rows
                describing *different* sources would otherwise collapse into
                one, and any sidecar table binding to the returned id would
                bind the second source's row to the first source's memory.
                Nothing raises and the counts all look right, which is what
                makes it worth an explicit opt-out.

                Leaving dedupe on has a second effect worth knowing: the
                dedup-update path applies memory_type via COALESCE, so an
                explicit type on a colliding write retypes the existing row.
        """
        # This is the common policy boundary for every public content gateway.
        # It runs before sanitization, deduplication, blob writes, or SQL.
        from mnemosyne.core.filters import (
            admit_memory_metadata,
            admit_memory_write,
            current_write_policy,
            is_write_policy_exempt,
        )

        write_policy = (
            _write_policy
            if _write_policy is not None or is_write_policy_exempt(_write_kind)
            else current_write_policy()
        )
        should_write, _decision = admit_memory_write(
            content if _write_policy_content is None else _write_policy_content,
            write_kind=_write_kind,
            policy=write_policy,
        )
        if not should_write or not admit_memory_metadata(
            metadata, write_kind=_write_kind, policy=write_policy
        ):
            return None

        # Clamp veracity at the BeamMemory.remember entry too -- the
        # method is the lowest-level public ingest path under BeamMemory,
        # so consistency with remember_batch and the provider
        # boundary requires clamping here. Pre-E4 the column was raw;
        # the new recall multiplier means non-canonical labels would
        # silently fall through to UNKNOWN_WEIGHT at scoring time.
        veracity = clamp_veracity(veracity, context="remember")
        valid_until = _normalize_valid_until(valid_until)

    # --- Content sanitization: extract binary payloads to blob storage ---
        from mnemosyne.core.content_sanitizer import sanitize_content as _sanitize
        sanitized_content, blob_meta = _sanitize(content)
        if blob_meta:
            metadata = (metadata or {}).copy()
            metadata["_blob"] = blob_meta
            content = sanitized_content

        # --- Auto-derive trust_tier from source if not explicitly set ---
        if trust_tier is None:
            trust_tier = _source_to_trust_tier(source)
        # Clamp to known tiers
        if trust_tier not in ("STATED", "DERIVED", "EXTERNAL_WRITE", "IMPORTED"):
            trust_tier = "STATED"

        # --- Typed memory classification (Phase 1 -- zero overhead) ---
        # An explicit memory_type wins outright and short-circuits the
        # classifier: a caller that declares the type knows something the
        # content does not say. An unrecognized label degrades to
        # classification rather than to NULL.
        memory_type = _clamp_memory_type(memory_type)
        # --- Per-write author identity (issue #914) ---
        # Resolve once: per-write args override the instance identity for
        # THIS write only. self.author_id (read identity, consulted by
        # recall author-scoping) is never mutated. The pair is atomic: once
        # either half is supplied explicitly, the other half is stored as
        # supplied (including NULL) instead of borrowing the instance's
        # field, so halves of two identities cannot mix.
        _explicit_author = author_id is not None or author_type is not None
        if _explicit_author:
            _write_author_id = author_id
            _write_author_type = author_type
        else:
            _write_author_id = self.author_id
            _write_author_type = self.author_type
        if memory_type is None and classify_memory is not None:
            try:
                result = classify_memory(content)
                memory_type = result.memory_type.value
            except Exception:
                pass  # Classifier failures are non-blocking

        # --- Deduplication: exact match ---
        # Dedup-update clears consolidated_at so a re-remembered row
        # becomes eligible for sleep again. Without this, an already-
        # consolidated row that the user reasserts is permanently
        # skipped -- its fresher timestamp/source/scope never produces
        # a fresh summary. Pre-E3 this scenario didn't exist because
        # consolidated rows were deleted; the additive design has to
        # opt back in.
        # E4.a.1 review fix (P1): refresh veracity on dedup-update too.
        # Without this, a row first stored as 'unknown' and later
        # re-remembered as 'stated' kept the stale 'unknown' label,
        # which E4.a.1's sleep-time aggregator then propagates into
        # the episodic summary -- defeating the trust-signal refresh.
        # Conservative policy: only upgrade if the new call passes a
        # non-'unknown' veracity (preserves per-row trust on
        # backfills that don't carry a meaningful veracity arg).
        #
        # Run the duplicate check and the working_memory write inside a
        # write-lock-holding transaction. In WAL mode a deferred transaction
        # that SELECTs then INSERTs can hit SQLITE_BUSY during snapshot
        # upgrade while the busy handler is not consulted, dropping the write
        # under contention (#1147). An owned BEGIN IMMEDIATE serializes the
        # read/write pair; a savepoint inside a caller-owned deferred snapshot
        # does not take the writer lock, so that snapshot stays caller-managed
        # and can still raise SQLITE_BUSY_SNAPSHOT.
        with _write_locked_transaction(self.conn):
            existing_id = self._find_duplicate(content) if dedupe else None
            if existing_id:
                cursor = self.conn.cursor()
                cursor.execute("""
                    UPDATE working_memory
                    SET importance = MAX(importance, ?), timestamp = ?, source = ?,
                        valid_until = COALESCE(?, valid_until),
                        scope = COALESCE(?, scope),
                        author_id = CASE WHEN ? THEN ? ELSE author_id END,
                        author_type = CASE WHEN ? THEN ? ELSE author_type END,
                        channel_id = COALESCE(?, channel_id),
                        memory_type = COALESCE(?, memory_type),
                        veracity = CASE WHEN ? != 'unknown' THEN ? ELSE veracity END,
                        trust_tier = COALESCE(?, trust_tier),
                        consolidated_at = NULL,
                        consolidation_claimed_at = NULL
                    WHERE id = ? AND session_id = ?
                """, (importance, datetime.now(timezone.utc).replace(tzinfo=None).isoformat(), source,
                      valid_until, scope,
                      _explicit_author, author_id if _explicit_author else None,
                      _explicit_author, author_type if _explicit_author else None,
                      self.channel_id,
                      memory_type,
                      veracity, veracity,
                      trust_tier,
                      existing_id, self.session_id))
                # Mirror scope into metadata_json on the dedup-update path too --
                # same two-table trap as the INSERT path: the scope column updates
                # but JSON-based readers would still see a stale $.scope in
                # metadata. Assignment mirrors the column's COALESCE semantics:
                # a None scope leaves the mirror untouched.
                try:
                    _mrow = cursor.execute(
                        "SELECT metadata_json FROM working_memory WHERE id = ? AND session_id = ?",
                        (existing_id, self.session_id)).fetchone()
                    if _mrow is not None and scope is not None:
                        try:
                            _mmeta = json.loads(_mrow[0]) if _mrow[0] else {}
                        except Exception:
                            _mmeta = {}
                        _mmeta["scope"] = scope
                        cursor.execute(
                            "UPDATE working_memory SET metadata_json = ? WHERE id = ? AND session_id = ?",
                            (json.dumps(_mmeta), existing_id, self.session_id))
                except Exception:
                    pass
            else:
                memory_id = memory_id or _generate_id(content)
                timestamp = datetime.now(timezone.utc).replace(tzinfo=None).isoformat()
                # The scope lives in BOTH the dedicated column and metadata_json.
                # JSON-based readers (curator checks, lr_dump, json_extract(...)) read
                # scope from metadata_json; without this mirror every scoped write
                # landed with scope in the column but '{}' in metadata_json -- the
                # two-table trap. Assignment (not setdefault) keeps the mirror
                # authoritative even when caller metadata already carries a scope key.
                _meta = dict(metadata or {})
                _meta["scope"] = scope
                cursor = self.conn.cursor()
                cursor.execute("""
                    INSERT INTO working_memory
                    (id, content, source, timestamp, session_id, importance, metadata_json, valid_until, scope,
                     author_id, author_type, channel_id, veracity, memory_type, trust_tier)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(id) DO NOTHING
                """, (memory_id, content, source, timestamp, self.session_id, importance,
                      json.dumps(_meta), valid_until, scope,
                      _write_author_id, _write_author_type, self.channel_id, veracity, memory_type, trust_tier))
                if cursor.rowcount == 0:
                    raise MemoryIdConflictError("Working-memory ID is already in use")

        if existing_id:

            # Cache failures must not turn a committed dedup update into a retry.
            self._invalidate_query_cache_after_remember_commit()
            try:
                # Run the same entity/fact extraction the new-row path runs, so
                # backfill calls -- `mem.remember(same_content, extract=True)` on
                # an already-existing row -- actually populate the triples and
                # facts tables. Without this the dedup early-return silently
                # skips everything `extract=True` advertises, breaking the
                # contract on duplicate-content writes (see C12.a /review note).
                # The local enrichment writes share one transaction: each helper
                # commits on its own, and every commit is an fsync.
                enrichment_skipped = False
                try:
                    with _enrichment_transaction(self.conn):
                        if extract_entities:
                            _extract_and_store_entities(self, existing_id, content)
                        # Phase 2: MEMORIA regex-based extraction (default-on, zero-LLM-cost).
                        # Populates memoria_facts, memoria_timelines, memoria_kg for the
                        # structured retrieval router. Runs silently on every remember()
                        # so the MEMORIA tables stay current regardless of extract=True.
                        try:
                            self.extract_and_store_facts(content, message_idx=0, source_memory_id=existing_id)
                        except Exception:
                            pass  # regex extraction failures must not block memory storage
                        # Phase 3-4: Extract graph and consolidate veracity for dedup update
                        self._ingest_graph_and_veracity(existing_id, content, source, veracity)
                except _EnrichmentLockBusy as exc:
                    # The row update already committed, and the duplicate's
                    # enrichment can be redone by the next write of this content.
                    logger.warning(
                        "remember: enrichment skipped for duplicate '%s', write lock busy: %s",
                        existing_id, exc,
                    )
                    enrichment_skipped = True
                # Outside the transaction: the LLM call must not hold the write lock.
                if extract and not enrichment_skipped:
                    _extract_and_store_facts(
                        self, existing_id, content, source, write_policy
                    )
                self._emit_event("MEMORY_UPDATED", existing_id, content=content,
                                 source=source, importance=importance, metadata=metadata)

                return existing_id
            finally:
                # Enrichment can refill enhanced recall after the early post-commit eviction.
                self._invalidate_query_cache_after_remember_commit()

        # Cache failures must not turn a committed new-memory write into a retry.
        self._invalidate_query_cache_after_remember_commit()

        try:
            # --- Embedding storage for vector recall ---
            # remember_batch() already does this; remember() was missing it,
            # which meant the Hermes provider (which always calls remember())
            # never populated memory_embeddings. This left _detect_conflicts
            # with zero embeddings to compare, making Phase 1 conflict
            # detection a no-op despite 3762+ working memories.
            # Computed before the enrichment transaction so the model call
            # does not hold the write lock.
            vec = None
            if _embeddings.available():
                try:
                    vec = _embeddings.embed([content])
                    # Match remember_batch()'s two non-fatal failure modes:
                    # None return and length mismatch. Pre-fix both were
                    # silent no-ops here, so vector recall silently lost rows
                    # while remember_batch() logged the same conditions.
                    if vec is None:
                        logger.warning(
                            "remember: _embeddings.embed returned None -- "
                            "no vector stored, vector voice will miss this row"
                        )
                    elif len(vec) != 1:
                        logger.warning(
                            "remember: embedding count mismatch (%d vectors "
                            "for 1 input) -- skipping vector storage to avoid "
                            "partial-alignment errors",
                            len(vec),
                        )
                        vec = None
                except Exception as exc:
                    vec = None
                    logger.warning(
                        "remember: embedding storage failed for '%s' (%s): %s",
                        memory_id, type(exc).__name__, exc,
                    )

            # The local enrichment writes share one transaction: each helper
            # commits on its own, and every commit is an fsync.
            with _enrichment_transaction(self.conn):
                self._trim_working_memory()

                if vec is not None:
                    try:
                        _store_working_embedding(self.conn, memory_id, vec[0])
                    except Exception as exc:
                        logger.warning(
                            "remember: embedding storage failed for '%s' (%s): %s",
                            memory_id, type(exc).__name__, exc,
                        )

                # Auto-generate temporal triple
                self._add_temporal_triple(
                    memory_id, timestamp, source, content,
                    _write_kind=_write_kind, _write_policy=write_policy,
                )

                # --- Temporal extraction ---
                if extract_temporal is not None:
                    try:
                        temporal_info = extract_temporal(content)
                        if temporal_info and temporal_info.get("event_date"):
                            import json as _json_tmp
                            cursor.execute(
                                "UPDATE working_memory SET event_date=?, event_date_precision=?, temporal_tags=? WHERE id=?",
                                (temporal_info["event_date"],
                                 temporal_info["event_date_precision"],
                                 _json_tmp.dumps(temporal_info["temporal_tags"]),
                                 memory_id)
                            )
                            self.conn.commit()
                    except Exception:
                        pass  # Temporal extraction is best-effort

                # --- Entity extraction ---
                if extract_entities:
                    _extract_and_store_entities(self, memory_id, content)

                # Phase 2: MEMORIA regex-based extraction (default-on, zero-LLM-cost).
                # Populates memoria_facts, memoria_timelines, memoria_kg for the
                # structured retrieval router. Runs on every remember() call.
                try:
                    self.extract_and_store_facts(content, message_idx=0, source_memory_id=memory_id)
                except Exception:
                    pass  # regex extraction failures must not block memory storage

                # Phase 3-4: Extract graph and consolidate veracity for new memory
                self._ingest_graph_and_veracity(memory_id, content, source, veracity)

            # --- Structured fact extraction ---
            # Outside the transaction: the LLM call must not hold the write lock.
            if extract:
                _extract_and_store_facts(
                    self, memory_id, content, source, write_policy
                )

            self._emit_event("MEMORY_ADDED", memory_id, content=content,
                             source=source, importance=importance, metadata=metadata)

            return memory_id
        finally:
            # Enrichment can refill enhanced recall after the early post-commit eviction.
            self._invalidate_query_cache_after_remember_commit()

    def remember_media(self, ref: str, **kwargs):
        """Register a piece of media and, if configured, describe it.

        Delegates to :func:`mnemosyne.core.media.remember_media`, which owns the
        flow. Keeping the body here to one line is deliberate: `beam.py` is
        already ~8,000 lines, and the ingest path is far easier to test as a
        free function against a stub than as a method on this class.

        Returns a ``MediaIngestResult``, not a bare id -- the degradation ladder
        produces a status (``ok``/``partial``/``unavailable``/``refused``) that a
        string return would discard, and ``unavailable`` is a success.
        """
        from mnemosyne.core.media import remember_media as _remember_media
        return _remember_media(self, ref=ref, **kwargs)

    def remember_batch(self, items: List[Dict],
                       *,
                       veracity: Optional[str] = None,
                       force_veracity: bool = False,
                       trust_tier: str = "IMPORTED",
                       extract_entities: bool = False,
                       extract: bool = False) -> List[Optional[str]]:
        """
        Batch insert into working_memory for high-throughput ingestion.
        Each item dict should have keys: content, source, importance,
        metadata (optional), veracity (optional).

        Legal veracity values: 'stated', 'inferred', 'tool', 'imported',
        'unknown'. None / empty / whitespace silently → 'unknown'.
        Non-canonical non-empty labels emit a WARNING and clamp to
        'unknown'.

        veracity (method-level kwarg): default applied to items that
            don't supply their own `veracity` key.

        force_veracity (default False): security knob. When True, the
            method-level `veracity` is applied to EVERY row uniformly
            and per-item `item["veracity"]` is IGNORED (warning logged
            per item if present so the operator sees the override).
            Use this when the caller is the authority on trust --
            e.g., an importer ingesting LLM-generated content that
            shouldn't be able to self-elevate its label. Pre-E4 the
            per-item override was harmless because veracity didn't
            affect ranking; post-E4 it gates a real ranking signal
            so callers consuming untrusted content need this knob.
            When False (default), per-item `veracity` keys override
            the method default -- preserves the legitimate use case
            of mixed-trust batches (e.g., user messages='stated',
            tool observations='tool').

        All values are clamped to the canonical allowlist via
        `clamp_veracity` (mirrors C12.b at the hermes_memory_provider
        trust boundary). remember_batch is the high-throughput path
        used by importers, the BEAM benchmark adapter, and batch
        ingest CLIs where label quality varies.

        Pre-E4 the column defaulted to 'unknown' for every batch row;
        recall's veracity multiplier collapsed to a constant 0.8
        (global scale factor instead of rank signal). The recall
        scorer at beam.py::recall now applies the multiplier to
        working_memory hits too, so per-row veracity differentiates
        scores at the experiment level.

        E2 -- Enrichment parity with `remember()`:
            Post-E2 this method runs the same post-insert enrichment
            pipeline `remember()` runs unconditionally:
              - `_add_temporal_triple` writes the row's date as an
                `occurred_on` annotation + the source kind as a
                `has_source` annotation (zero-LLM, just date string
                slicing).
              - `_ingest_graph_and_veracity` runs pattern-based gist +
                fact extraction via `EpisodicGraph` and consolidates
                the extracted facts into `consolidated_facts` weighted
                by per-row veracity (`VeracityConsolidator`). Zero LLM
                -- rule-based / regex pattern matching only.

            Without this fix any high-throughput ingest path bypassed
            the enrichment layer entirely, leaving the polyphonic
            engine's `graph` and `fact` voices with no data to fuse --
            E5's RRF over 4 voices collapsed to 2 voices in practice.

        extract_entities (default False): opt-in regex entity scan
            via `_extract_and_store_entities`. Cheap but generates
            additional annotation rows; off by default to keep batch
            ingest stable for non-experiment callers.

        extract (default False): opt-in LLM-based structured fact
            extraction via `_extract_and_store_facts`. Real cloud-API
            cost per row; off by default. The BEAM-recovery experiment
            arm that tests LLM enrichment sets this True.

        New behavior change for existing batch callers: the always-on
        pattern-based enrichment now adds ~ms-per-row CPU cost (regex
        + a few SQLite inserts). For typical importers (10k-100k
        rows) this is a few seconds of additional latency; for the
        BEAM benchmark's 250k-message ingest, ~minutes. Documented in
        CHANGELOG.
        """
        from mnemosyne.core.filters import (
            admit_memory_metadata, admit_memory_write, current_write_policy,
        )
        policy = current_write_policy()
        result_ids: List[Optional[str]] = [None] * len(items)
        admitted_items = []
        admitted_positions = []
        for position, item in enumerate(items):
            should_write, _decision = admit_memory_write(
                item["content"], policy=policy
            )
            if should_write and admit_memory_metadata(item.get("metadata"), policy=policy):
                admitted_items.append(item)
                admitted_positions.append(position)
        items = admitted_items
        if not items:
            return result_ids

        cursor = self.conn.cursor()
        ids = []
        # Carry per-row source + veracity through to enrichment so we
        # don't re-derive them post-insert. Keyed by memory_id rather
        # than indexed-by-position (post-/review M4 -- dict eliminates
        # the parallel-list class of refactor bug, and works under
        # python -O where the prior `assert mid_check == memory_id`
        # would have stripped).
        meta_by_id: Dict[str, Tuple[str, str]] = {}  # mid → (source, veracity)
        timestamp = datetime.now(timezone.utc).replace(tzinfo=None).isoformat()
        # Clamp the method-level default once, not per row -- operators
        # who pass a bad default should see one warning, not N.
        default_veracity = clamp_veracity(
            veracity, context="remember_batch.default"
        )
        for item in items:
            # --- Content sanitization: extract binary payloads to blob storage ---
            from mnemosyne.core.content_sanitizer import sanitize_content as _sanitize
            raw_content = item["content"]
            sanitized_content, blob_meta = _sanitize(raw_content)
            if blob_meta:
                item["content"] = sanitized_content
                item_meta = item.get("metadata") or {}
                item["metadata"] = {**item_meta, "_blob": blob_meta}

            memory_id = _generate_id(item["content"])
            ids.append(memory_id)
            result_ids[admitted_positions[len(ids) - 1]] = memory_id
            # Typed memory classification
            # Per-item explicit type wins and short-circuits the classifier,
            # matching remember(). There is no method-level default: a batch
            # is heterogeneous by nature.
            item_type = _clamp_memory_type(item.get("memory_type"))
            if item_type is None and classify_memory is not None:
                try:
                    result = classify_memory(item["content"])
                    item_type = result.memory_type.value
                except Exception:
                    logger.info("Regex extraction failed, skipping", exc_info=True)
            # Per-item override semantics gated by force_veracity. In
            # strict mode (force_veracity=True) per-item keys are
            # ignored -- the caller is the trust authority. Otherwise
            # per-item overrides the method-level default. Either way
            # the final value passes through clamp_veracity at the
            # trust boundary.
            if force_veracity:
                if "veracity" in item:
                    logger.warning(
                        "remember_batch.force_veracity=True; "
                        "ignoring per-item veracity %r in favor of "
                        "method-level default %r",
                        item["veracity"], default_veracity,
                    )
                item_veracity = default_veracity
            elif "veracity" in item:
                item_veracity = clamp_veracity(
                    item["veracity"], context="remember_batch.per_item"
                )
            else:
                item_veracity = default_veracity
            item_source = item.get("source", "conversation")
            meta_by_id[memory_id] = (item_source, item_veracity)
            cursor.execute("""
                INSERT INTO working_memory (id, content, source, timestamp, session_id, importance, metadata_json,
                author_id, author_type, channel_id, memory_type, veracity, trust_tier)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                memory_id,
                item["content"],
                item_source,
                timestamp,
                self.session_id,
                item.get("importance", 0.5),
                json.dumps(item.get("metadata") or {}),
                item.get("author_id", self.author_id),
                item.get("author_type", self.author_type),
                item.get("channel_id", self.channel_id),
                item_type,
                item_veracity,
                trust_tier,
            ))
        self.conn.commit()
        
        # Generate vector embeddings for working memory hybrid search.
        # E2.a.10: pre-fix this block had two silent-failure modes:
        # (a) if `embed()` returns a shorter array than inputs (partial
        # fastembed failure), `vectors[i]` raises IndexError mid-loop →
        # caught by bare except → the entire batch's embeddings are
        # lost since cursor execution stops at the IndexError row;
        # (b) any embed failure during ingest was silent. At 250K-row
        # scale the vector voice (35% RRF weight) would silently bias
        # toward earlier-ingested rows without any operator signal.
        # Fix: length-mismatch check + WARNING log on the swallow.
        if _embeddings.available():
            try:
                contents = [item["content"] for item in items]
                vectors = _embeddings.embed(contents)
                if vectors is None:
                    logger.warning(
                        "remember_batch: _embeddings.embed returned None for "
                        "batch of %d items -- no vectors stored, vector voice "
                        "will miss these rows",
                        len(contents),
                    )
                elif len(vectors) != len(contents):
                    logger.warning(
                        "remember_batch: embedding count mismatch (%d vectors "
                        "for %d inputs) -- skipping vector storage for this "
                        "batch to avoid partial-alignment errors",
                        len(vectors), len(contents),
                    )
                else:
                    for i, memory_id in enumerate(ids):
                        _store_working_embedding(self.conn, memory_id, vectors[i], commit_vec=False)
            except Exception as exc:
                # M3 review fix: include exception type name so operators
                # can distinguish sqlite3.OperationalError from RuntimeError
                # etc. without parsing the message string.
                logger.warning(
                    "remember_batch: embedding storage failed for batch of "
                    "%d items (vector voice will miss these rows) (%s): %s",
                    len(items), type(exc).__name__, exc,
                )

        # E2 -- enrichment parity with `remember()`. The merge of PR #82
        # accidentally stripped these calls during conflict resolution;
        # `_add_temporal_triple` and `_ingest_graph_and_veracity` exist
        # but were not being called per row. Without them the polyphonic
        # engine's graph + fact voices have no data to fuse and recall's
        # multi-voice RRF collapses. Each call is non-blocking
        # (try/except around per-row metadata access prevents one bad
        # row from killing the rest of the batch). Runs after the bulk
        # working_memory + embedding writes so a failure here doesn't
        # poison the per-row source / veracity bookkeeping.
        for memory_id in ids:
            item_source, item_veracity = meta_by_id.get(
                memory_id, ("conversation", "unknown")
            )
            try:
                # Look up the just-written row to find its content +
                # timestamp; cheap (PK lookup).
                row = cursor.execute(
                    "SELECT content, timestamp FROM working_memory WHERE id = ?",
                    (memory_id,),
                ).fetchone()
                if row is None:
                    continue
                row_content = row["content"] if hasattr(row, "keys") else row[0]
                row_timestamp = row["timestamp"] if hasattr(row, "keys") else row[1]
                self._add_temporal_triple(
                    memory_id, row_timestamp, item_source, row_content,
                    _write_policy=policy,
                )
                self._ingest_graph_and_veracity(
                    memory_id, row_content, item_source, item_veracity
                )
                if extract_entities:
                    _extract_and_store_entities(self, memory_id, row_content)
                if extract:
                    _extract_and_store_facts(
                        self, memory_id, row_content, item_source,
                        write_policy=policy,
                    )
                # Phase 2: MEMORIA regex-based extraction for every batch row.
                try:
                    self.extract_and_store_facts(row_content, message_idx=0, source_memory_id=memory_id)
                except Exception:
                    pass  # regex extraction failures must not block memory storage
                # MEMORY_ADDED parity with remember() -- streaming
                # observers + DeltaSync see batch rows the same way
                # they see single-row writes.
                self._emit_event(
                    "MEMORY_ADDED", memory_id,
                    content=row_content,
                    source=item_source,
                    importance=0.5,
                    metadata=None,
                )
            except _TriplesTransactionLost:
                raise
            except Exception as exc:
                # Defensive: a single row's enrichment failure must not
                # poison the rest of the batch. Log + continue.
                logger.warning(
                    "remember_batch: per-row enrichment failed for %s (%s): %s",
                    memory_id, type(exc).__name__, exc,
                )

        self._trim_working_memory()
        return result_ids

    def _ingest_graph_and_veracity(self, memory_id: str, content: str,
                                    source: str, veracity: str = "unknown"):
        """Phase 3-4: Extract gists + facts, store in graph, consolidate veracity.
        Non-blocking -- failures in graph/veracity don't affect memory storage."""

        if not self._memory_parent_exists(self.conn, memory_id):
            # A paused remember() can resume after forget(); do not recreate
            # annotations, gists or facts for a row that no longer exists.
            return

        gist = None
        facts = []

        # Phase 3: Episodic graph extraction
        if self.episodic_graph is not None:
            try:
                gist = self.episodic_graph.extract_gist(content, memory_id)
                self.episodic_graph.store_gist(gist, memory_id)

                facts = self.episodic_graph.extract_facts(content, memory_id)
                for fact in facts:
                    self.episodic_graph.store_fact(fact, memory_id)

                # Link graph edges between gist and facts
                for fact in facts:
                    self.episodic_graph.add_edge(GraphEdge(
                        source=gist.id,
                        target=fact.id,
                        edge_type="ctx",
                        weight=fact.confidence,
                        timestamp=datetime.now().isoformat()
                    ))
            except Exception:
                pass  # Graph failures are non-blocking

        # Phase 4: Veracity-weighted consolidation (reuses facts from above)
        if self.veracity_consolidator is not None and facts:
            try:
                for fact in facts:
                    self.veracity_consolidator.consolidate_fact(
                        subject=fact.subject,
                        predicate=fact.predicate,
                        object=fact.object,
                        veracity=veracity,
                        source=memory_id
                    )
            except Exception:
                pass  # Veracity failures are non-blocking

        # Phase 5: Proactive linking — auto-create graph edges to related memories
        self._proactively_link(memory_id, content)

    def _proactively_link(self, memory_id: str, content: str):
        """Phase 5: Auto-create graph edges between new memory and related existing memories.

        Two zero-LLM strategies:
        1. Content similarity via recall() — top-K via FTS5 + vector
        2. Entity overlap via shared facts in the graph

        Gated behind MNEMOSYNE_PROACTIVE_LINKING=1 env var.
        Non-blocking — failures never affect memory storage.
        """
        import os
        if os.environ.get("MNEMOSYNE_PROACTIVE_LINKING", "0") != "1":
            return
        if self.episodic_graph is None:
            return

        try:
            now = datetime.now().isoformat()

            # --- Strategy 1: Content similarity via direct FTS5 ---
            try:
                # Build a broad FTS5 query from content keywords (skip very short content)
                stop_words = frozenset({
                    "the", "a", "an", "is", "was", "are", "were", "be", "been",
                    "being", "have", "has", "had", "do", "does", "did", "will",
                    "would", "could", "should", "may", "might", "can", "shall",
                    "to", "of", "in", "for", "on", "with", "at", "by", "from",
                    "as", "into", "through", "during", "before", "after", "above",
                    "below", "between", "out", "off", "over", "under", "again",
                    "further", "then", "once", "here", "there", "when", "where",
                    "why", "how", "all", "each", "every", "both", "few", "more",
                    "most", "other", "some", "such", "no", "nor", "not", "only",
                    "own", "same", "so", "than", "too", "very", "just", "because",
                    "about", "which", "who", "what", "this", "that", "these",
                    "those", "it", "its", "i", "me", "my", "we", "our", "you",
                    "your", "he", "him", "his", "she", "her", "they", "them",
                    "their", "and", "but", "or", "if", "while",
                })
                words = [w.lower().strip(".,!?;:'\"()[]{}") for w in content.split()]
                keywords = [w for w in words if len(w) > 2 and w not in stop_words]
                keywords = [kw for kw in keywords if kw.isalpha()]  # FTS5-safe only
                if len(keywords) >= 3:
                    # Match each whole keyword in the same token order as the index.
                    fts_query = " OR ".join(f'"{_cjk_bigram(keyword)}"' for keyword in keywords)
                    cursor = self.conn.execute(
                        "SELECT DISTINCT id FROM fts_working WHERE fts_working MATCH ? ORDER BY rank LIMIT 5",
                        (fts_query,)
                    )
                    similar_ids = [r["id"] for r in cursor.fetchall() if r["id"] != memory_id]

                    similarity_count = 0
                    for i, rid in enumerate(similar_ids[:5]):
                        existing = self.episodic_graph.conn.execute(
                            "SELECT 1 FROM graph_edges WHERE (source = ? AND target = ?) OR (source = ? AND target = ?)",
                            (memory_id, rid, rid, memory_id)
                        ).fetchone()
                        if existing:
                            continue
                        weight = max(0.1, 1.0 - i * 0.2)
                        self.episodic_graph.add_edge(GraphEdge(
                            source=memory_id, target=rid,
                            edge_type="related_to", weight=weight, timestamp=now,
                        ))
                        similarity_count += 1

                    if similarity_count:
                        logger.debug(
                            "Proactive linking (similarity): %d edges for %s", similarity_count, memory_id
                        )
            except Exception:
                logger.debug("Proactive linking similarity strategy failed for %s", memory_id, exc_info=True)

            # --- Strategy 2: Entity overlap via shared entity mentions ---
            try:
                mention_rows = self.conn.execute(
                    "SELECT value FROM annotations WHERE memory_id = ? AND kind = 'mentions'",
                    (memory_id,)
                ).fetchall()

                entity_count = 0
                for row in mention_rows:
                    entity_val = row["value"]
                    related = self.conn.execute(
                        """SELECT DISTINCT memory_id FROM annotations
                           WHERE kind = 'mentions' AND value = ?
                             AND memory_id != ?
                           LIMIT 5""",
                        (entity_val, memory_id)
                    ).fetchall()
                    for match in related:
                        rid = match["memory_id"]
                        # Unary + leaves only idx_edges_source for the planner. The type can
                        # dominate the table and the target can be a hub, but the source is
                        # the memory being linked, which has far fewer edges than a busy target.
                        existing = self.episodic_graph.conn.execute(
                            "SELECT 1 FROM graph_edges WHERE source = ? AND +target = ? AND +edge_type = 'references'",
                            (memory_id, rid)
                        ).fetchone()
                        if existing:
                            continue
                        self.episodic_graph.add_edge(GraphEdge(
                            source=memory_id, target=rid,
                            edge_type="references", weight=0.8, timestamp=now,
                        ))
                        entity_count += 1

                if entity_count:
                    logger.debug(
                        "Proactive linking (entity): %d edges for %s", entity_count, memory_id
                    )
            except Exception:
                logger.debug("Proactive linking entity strategy failed for %s", memory_id, exc_info=True)

        except Exception:
            logger.debug("Proactive linking outer wrapper failed for %s", memory_id, exc_info=True)
            # Non-blocking — never surface to caller

    def _add_temporal_triple(
        self, memory_id: str, timestamp: str, source: str, content: str, *,
        _write_kind: object = "public", _write_policy=None,
    ):
        """Auto-generate temporal annotations for a memory.

        Post-E6: writes occurred_on / has_source as annotations rather
        than triples. These are inherently single-valued per memory
        today, but `annotations` is the correct home -- they describe a
        memory rather than expressing a current-truth fact like
        "user prefers X". Method name kept for backward compat.
        """
        try:
            date_str = timestamp[:10]  # YYYY-MM-DD
            # Reuse the cached AnnotationStore handle on self.
            self.annotations.add(
                memory_id=memory_id,
                kind="occurred_on",
                value=date_str,
                _write_kind=_write_kind,
                _write_policy=_write_policy,
            )
            # Also tag source type
            if source and source not in ("conversation", "user", "assistant"):
                self.annotations.add(
                    memory_id=memory_id,
                    kind="has_source",
                    value=source,
                    _write_kind=_write_kind,
                    _write_policy=_write_policy,
                )
        except Exception:
            # Annotation writes are optional; don't fail memory write if they fail
            pass

    def _trim_working_memory(self):
        """Keep working_memory within its size limit.

        Age alone does not delete a row: the TTL only makes it eligible
        for sleep(), and a row nobody summarised stays (#1406). The
        opt-in ``wm_hard_expiry`` setting also deletes unconsolidated,
        unpinned rows past the TTL, although nothing summarised them.
        Consolidated and pinned rows are never trimmed.

        Post-E3: consolidated rows (consolidated_at IS NOT NULL) are
        exempt from trim. The "originals stay" contract means they
        remain queryable until explicit forget(); the TTL window only
        bounds NOT-YET-consolidated content. Without this exemption,
        the additive promise expires at WORKING_MEMORY_TTL_HOURS and
        the experiment Arm B's "ADD-only" guarantee collapses at 24h.
        """
        # dplush P1: build the cutoff at the UTC instant. datetime() has
        # already normalized offset-bearing ROWS to UTC in this predicate;
        # pairing them with a local-wall-as-UTC cutoff deleted aware rows
        # up to one host-offset early. Current producers stamp naive-UTC
        # (round-4 conversion); legacy naive-local rows keep wall-as-UTC
        # semantics and skew by the writing host's offset (see the
        # producer-contract note in _latest_iso_string).
        cutoff = _utc_cutoff_sql(
            (
                datetime.now(timezone.utc)
                - timedelta(hours=WORKING_MEMORY_TTL_HOURS)
            ).isoformat()
        )
        # Chronological boundaries (see sleep()): datetime() normalizes
        # offset-bearing timestamps to UTC before comparison, so mixed-
        # offset rows are trimmed on their true schedule and the
        # keep-newest-N survivor set is the true newest by instant.
        # Pinned rows are exempt from trim (matching sleep()'s exemption):
        # they are neither TTL-deleted nor displaced from the survivor set.
        # Deleting needs the grant to still be there: the shared reader keeps
        # its cache when config.yaml is removed, so confirm a True on disk.
        hard_expiry = get_config().get_bool(
            "wm_hard_expiry", False
        ) and confirms_opt_in("wm_hard_expiry")
        expired = f"{_SQL_CHRONO_TS} < ? OR" if hard_expiry else ""
        trim_where = f"""
            WHERE session_id = ?
              AND consolidated_at IS NULL
              AND (pinned IS NULL OR pinned = 0)
              AND (
                {expired}
                id NOT IN (
                    SELECT id FROM working_memory
                    WHERE session_id = ? AND consolidated_at IS NULL
                      AND (pinned IS NULL OR pinned = 0)
                    ORDER BY {_SQL_CHRONO_TS} DESC
                    LIMIT ?
                )
              )
        """
        params = (
            self.session_id,
            *((cutoff,) if hard_expiry else ()),
            self.session_id,
            WORKING_MEMORY_MAX_ITEMS,
        )
        # #1164: the wm_ad trigger clears only fts_working. vec_working
        # (keyed by rowid) and the memory_embeddings fallback (keyed by id)
        # are cleared here for the same rows: the trim set is read once
        # and every delete uses it.
        # memory_embeddings carries only memory_id: keep the row while an
        # episodic parent owns the same id (#1002). The legacy ``memories``
        # mirror is not a parent tier (#1126).
        other_owner = (
            " AND NOT EXISTS (SELECT 1 FROM episodic_memory "
            "WHERE episodic_memory.id = memory_embeddings.memory_id)"
        )
        owns_transaction = not self.conn.in_transaction
        savepoint = None
        if owns_transaction:
            # Take the write lock before reading the trim set: no other
            # writer can consolidate or pin a selected row before the delete.
            self.conn.execute("BEGIN IMMEDIATE")
        else:
            # Caller-owned transaction: isolate the trim in its own
            # savepoint, so it neither commits the caller's writes nor
            # leaves partial deletes behind when it fails.
            if isinstance(self.conn, _BeamConnection):
                savepoint = self.conn._next_savepoint_name("trim_working")
            else:
                savepoint = "mnemosyne_trim_working"
            self.conn.execute(f"SAVEPOINT {savepoint}")
        try:
            trimmed = self.conn.execute(
                f"SELECT rowid, id FROM working_memory {trim_where}", params
            ).fetchall()
            vec_on = _wm_vec_available(self.conn)
            if trimmed and not vec_on and _vec_table_exists(self.conn, "vec_working"):
                # A persisted vec_working this connection cannot read (e.g.
                # sqlite-vec not loadable): deleting the working rows would
                # orphan their vectors for good. Keep them; the next trim on
                # a connection with sqlite-vec removes both. Raising instead
                # would fail remember() after its row is already committed.
                if not getattr(self, "_trim_vec_unavailable_warned", False):
                    logger.warning(
                        "Working-memory trim skipped: vec_working exists but "
                        "sqlite-vec is unavailable on this connection"
                    )
                    self._trim_vec_unavailable_warned = True
                trimmed = []
            if trimmed:
                rowids = [(row[0],) for row in trimmed]
                if vec_on:
                    self.conn.executemany("DELETE FROM vec_working WHERE rowid = ?", rowids)
                self.conn.executemany("DELETE FROM working_memory WHERE rowid = ?", rowids)
                self.conn.executemany(
                    "DELETE FROM memory_embeddings WHERE memory_id = ?" + other_owner,
                    [(row[1],) for row in trimmed],
                )
                # A trimmed id can still be owned by an episodic parent, in
                # which case its derived rows stay with that tier. Otherwise
                # the derived voices and the legacy mirror go with the row,
                # matching the explicit-forget contract (#1131, #1035, #1126).
                facts_deleted = False
                forgotten_ids = []
                for _, mid in trimmed:
                    if self.conn.execute(
                        "SELECT 1 FROM episodic_memory WHERE id = ? LIMIT 1", (mid,)
                    ).fetchone() is None:
                        if BeamMemory._delete_derived_memory_rows(self.conn, mid):
                            facts_deleted = True
                        BeamMemory._delete_orphaned_legacy_mirror(self.conn, mid)
                        forgotten_ids.append(mid)
                if forgotten_ids:
                    BeamMemory._delete_memory_validation_history(self.conn, forgotten_ids)
                if facts_deleted:
                    BeamMemory._optimize_fts_table(self.conn, "fts_facts")
            # Inside the try: a failed commit (e.g. a deferred foreign key)
            # rolls all three deletes back instead of leaving them staged.
            if savepoint is None:
                self.conn.commit()
            else:
                self.conn.execute(f"RELEASE SAVEPOINT {savepoint}")
        except Exception:
            try:
                if savepoint is None:
                    self.conn.rollback()
                else:
                    self.conn.execute(f"ROLLBACK TO SAVEPOINT {savepoint}")
                    self.conn.execute(f"RELEASE SAVEPOINT {savepoint}")
            except sqlite3.Error:
                pass  # a failed rollback must not mask the original error
            raise

    def get_context(self, limit: int = 10) -> List[Dict]:
        """Get working_memory for prompt injection.
        Global memories first, then sorted by importance (high first),
        then by recency. High-importance rules/bans surface reliably.

        Bumps recall_count and last_recalled on returned items, capped
        so a single read cannot extend the effective clock by more than
        WM_BUMP_CAP_HOURS. Prevents infinite extension of stale items
        while keeping hot items visible."""

        cursor = self.conn.cursor()
        now = datetime.now(timezone.utc).isoformat()
        # Keep the original ordering contract (global memories first, then
        # session-local memories; each group by importance and recency) while
        # avoiding the previous ``session_id = ? OR scope = 'global'`` query.
        # Splitting this hot path lets SQLite use simple partial indexes for
        # each branch instead of scanning working_memory and building a temp
        # B-tree for the CASE-based ORDER BY.
        select_cols = "id, content, source, timestamp, importance, scope, last_recalled"
        include_consolidated = _env_truthy("MNEMOSYNE_CONTEXT_INCLUDE_CONSOLIDATED")
        predicates = [
            "(valid_until IS NULL OR julianday(valid_until) > julianday(?))",
            "superseded_by IS NULL",
        ]
        if not include_consolidated:
            predicates.append("consolidated_at IS NULL")
        common_predicate = " AND ".join(predicates)

        cursor.execute(f"""
            SELECT {select_cols}
            FROM working_memory
            WHERE scope = 'global'
              AND {common_predicate}
            ORDER BY importance DESC, timestamp DESC
            LIMIT ?
        """, (now, limit))
        global_rows = [dict(row) for row in cursor.fetchall()]

        session_rows = []
        if limit < 0 or len(global_rows) < limit:
            session_limit = limit if limit < 0 else limit - len(global_rows)
            cursor.execute(f"""
                SELECT {select_cols}
                FROM working_memory
                WHERE session_id = ?
                  AND (scope IS NULL OR scope != 'global')
                  AND {common_predicate}
                ORDER BY importance DESC, timestamp DESC
                LIMIT ?
            """, (self.session_id, now, session_limit))
            session_rows = [dict(row) for row in cursor.fetchall()]

        rows = global_rows + session_rows
        if not rows:
            return rows

        # Batch bump recall_count + last_recalled in a single UPDATE
        # with bulk WHERE IN (...) to reduce write amplification on the
        # get_context() hot path (called on nearly every turn in Hermes
        # provider mode).
        # Per-row bump logic preserved: each row gets min(now, parsed +
        # bump_delta) so stale items aren't fully reset by a single call.
        now_dt = datetime.now(timezone.utc).replace(tzinfo=None)
        bump_delta = timedelta(hours=WM_BUMP_CAP_HOURS)
        updates = {}  # iso_timestamp -> [ids]
        for row in rows:
            old_ts = row.pop("last_recalled", None)
            if old_ts is None:
                new_last = now_dt
            else:
                try:
                    # Normalize to naive UTC before comparing: the
                    # polyphonic recall arm stamps '+00:00'-aware values,
                    # and comparing an aware parsed value against the naive
                    # now_dt raises TypeError on the hot prompt path.
                    # The +bump_delta arithmetic sits INSIDE the guard:
                    # values near datetime.max (year-9999 imports are stored
                    # raw, unvalidated) overflow on the addition and must
                    # self-heal, not crash the hot path. AttributeError:
                    # SQLite NUMERIC affinity converts numeric-looking
                    # last_recalled values to int/float on storage, and
                    # _parse_iso_datetime_utc's .replace() then fails.
                    parsed = _parse_iso_datetime_utc(old_ts).replace(tzinfo=None)
                    bumped = parsed + bump_delta
                except (AttributeError, ValueError, TypeError, OverflowError):
                    new_last = now_dt
                else:
                    new_last = min(now_dt, bumped)
            ts = new_last.isoformat()
            updates.setdefault(ts, []).append(row["id"])

        # Guarded: a failure here (e.g. "database is locked" while a
        # consolidation pass is writing) must roll back rather than abandon
        # the thread-local connection inside an open, stale transaction --
        # see _guarded_transaction.
        owns_transaction = not self.conn.in_transaction
        with _guarded_transaction(self.conn):
            if owns_transaction:
                cursor.execute("BEGIN TRANSACTION")
            for ts, ids in updates.items():
                placeholders = ",".join("?" for _ in ids)
                cursor.execute(
                    f"UPDATE working_memory SET recall_count = recall_count + 1, last_recalled = ? WHERE id IN ({placeholders})",
                    (ts, *ids)
                )
        return rows

    def _invalidate_query_cache(self, *, raise_on_error: bool = False) -> None:
        """Clear the existing enhanced-recall cache without creating an empty one."""
        cache = getattr(self, "_query_cache", None)
        if cache is not None:
            cache.invalidate()
            return
        _invalidate_query_cache_for_conn(self.conn, "beam", raise_on_error=raise_on_error)

    def _invalidate_query_cache_after_remember_commit(self) -> None:
        """Best-effort cache invalidation after ``remember()`` has committed."""
        try:
            self._invalidate_query_cache()
        except Exception as exc:
            logger.warning(
                "remember: query-cache invalidation failed after commit (%s): %s",
                type(exc).__name__,
                exc,
            )

    def _invalidate_query_cache_after_commit(self, operation: str) -> None:
        """Best-effort query-cache invalidation after a mutating commit.

        Consolidation / reclaim / sleep change dense-pool eligibility
        (``consolidated_at`` transitions, new episodic summaries, episodic
        degradation), so warmed enhanced-recall v3 entries must not be served
        stale after those mutations.
        """
        try:
            self._invalidate_query_cache()
        except Exception as exc:
            logger.warning(
                "%s: query-cache invalidation failed after commit (%s): %s",
                operation, type(exc).__name__, exc,
            )

    def _checkpoint_query_cache_after_forget(self) -> None:
        """Best-effort TRUNCATE checkpoint for any sibling query_cache.db."""
        try:
            cache = getattr(self, "_query_cache", None)
            if cache is not None:
                checkpoint = getattr(cache, "checkpoint_wal", None)
                if checkpoint is not None:
                    checkpoint()
                return
            if QueryCache is None:
                return
            db_rows = self.conn.execute("PRAGMA database_list").fetchall()
            main_path = next((r[2] for r in db_rows if r[1] == "main"), None)
            if not main_path:
                return
            cache_db = Path(main_path).parent / "query_cache.db"
            if not cache_db.exists():
                return
            sibling_cache = QueryCache(db_path=cache_db)
            try:
                sibling_cache.checkpoint_wal()
            finally:
                sibling_cache.close()
        except Exception as exc:
            logger.debug(
                "forget: query-cache WAL checkpoint skipped (%s): %s",
                type(exc).__name__,
                exc,
            )

    def _checkpoint_after_forget(self, operation: str) -> None:
        """Best-effort TRUNCATE checkpoint so deleted text leaves the WAL."""
        if self.conn.in_transaction:
            return
        prev_timeout = None
        try:
            row = self.conn.execute("PRAGMA busy_timeout").fetchone()
            prev_timeout = int(row[0]) if row is not None else None
            if prev_timeout is not None and prev_timeout > 25:
                self.conn.execute("PRAGMA busy_timeout=25")
            self.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
        except Exception as exc:
            logger.debug(
                "%s: post-forget WAL checkpoint skipped (%s): %s",
                operation,
                type(exc).__name__,
                exc,
            )
        finally:
            if prev_timeout is not None and prev_timeout > 25:
                try:
                    self.conn.execute(f"PRAGMA busy_timeout={prev_timeout}")
                except sqlite3.Error:
                    pass

    def _post_forget_commit_hook(self) -> None:
        self._finalize_forget_after_commit("forget")

    def _finalize_forget_after_commit(self, operation: str) -> None:
        """Purge cached query rows and checkpoint WAL once the delete commits."""
        if not self.conn.in_transaction:
            try:
                self._invalidate_query_cache(raise_on_error=True)
            except Exception as exc:
                logger.warning(
                    "%s: memory deletion committed but query-cache erasure failed (%s). "
                    "Stop all clients using this cache and follow the query-cache recovery "
                    "procedure in the security guide.",
                    operation,
                    type(exc).__name__,
                )
            else:
                self._checkpoint_query_cache_after_forget()
            self._checkpoint_after_forget(operation)
            return
        # Schedule cleanup before the fallible early cache clear. The caller
        # can still commit the deletion after handling a cache error. Rollback
        # discards the hook with the deletion.
        if isinstance(self.conn, _BeamConnection):
            hook = self._post_forget_commit_hook
            if hook not in self.conn._after_commit_hooks:
                self.conn._after_commit_hooks.append(hook)
        self._invalidate_query_cache()

    def invalidate(
        self, memory_id: str, replacement_id: str = None, *,
        bank: Optional[str] = None,
        replacement_bank: Optional[str] = None,
        defer_cache_invalidation: bool = False,
    ) -> bool:
        """
        Mark a memory as invalid/superseded.
        If replacement_id is provided, sets superseded_by.
        Otherwise sets valid_until to now (immediate expiry). Active episodic
        summaries whose sole source is the invalidated working row expire in
        the same transaction.

        `bank` binds the supersession to a single table (`working_memory` or
        `episodic_memory`) when id values are shared across banks: without it,
        the target is resolved working-first, which can supersede the wrong
        bank's row when a duplicate id exists in both. `None` preserves the
        existing working-first behavior. `replacement_bank` binds the replacement
        lookup the same way.
        With defer_cache_invalidation=True, the caller must invalidate the
        query cache after committing its complete logical operation.
        """
        for name in (bank, replacement_bank):
            if name is not None and name not in ("working_memory", "episodic_memory"):
                raise ValueError(f"invalid bank: {name!r}")
        if replacement_id and replacement_id == memory_id:
            return False

        cursor = self.conn.cursor()
        owns_transaction = not self.conn.in_transaction
        targets = (bank,) if bank is not None else ("working_memory", "episodic_memory")
        # Legacy CSV containing a comma may encode a single literal ID or
        # several references. Only retire a row if its sole source is certain.
        structured_match = (
            f"(CASE WHEN instr(metadata_json, '{_SUMMARY_SOURCE_IDS_KEY}') > 0 "
            "THEN mnemosyne_summary_has_source(metadata_json, :source, 1) END)"
        )
        sole_source = (
            f"COALESCE({structured_match}, "
            "summary_of = :source AND instr(summary_of, ',') = 0 AND summary_of <> '')"
        )
        # A replacement should also be rejected if an ambiguous legacy row
        # could have been derived solely from the source being invalidated.
        possible_legacy_source = (
            f"({structured_match} IS NULL AND instr(summary_of, ',') > 0 "
            "AND replace(',' || summary_of, ',' || :source, '') = '')"
        )
        with _guarded_transaction(self.conn):
            # Lock before checking a replacement so its validity cannot change
            # between the lookup and the write. A caller-owned transaction
            # keeps control of the commit via the guarded savepoint.
            if replacement_id and owns_transaction:
                cursor.execute("BEGIN IMMEDIATE")

            now = datetime.now(timezone.utc).isoformat()
            # Compare timestamps chronologically, including offsets.
            active = (
                "AND superseded_by IS NULL "
                "AND (valid_until IS NULL OR julianday(valid_until) > julianday(?))"
            )
            target_where = "id = ? AND (session_id = ? OR scope = 'global')"
            target_params = (now, replacement_id, memory_id, self.session_id)
            if replacement_id:
                replacement_banks = (
                    (replacement_bank,) if replacement_bank is not None
                    else ("working_memory", "episodic_memory")
                )
                for table in replacement_banks:
                    cursor.execute(
                        f"""SELECT 1 FROM {table}
                            WHERE id = ? AND (session_id = ? OR scope = 'global') {active}
                            LIMIT 1""",
                        (replacement_id, self.session_id, now),
                    )
                    if cursor.fetchone() is not None:
                        break
                else:
                    return False
                target_where = f"{target_where} {active}"
                target_params += (now,)
                if table == "episodic_memory" and "working_memory" in targets:
                    dependent = cursor.execute(
                        f"""SELECT 1 FROM episodic_memory
                            WHERE id = :replacement AND ({sole_source} OR {possible_legacy_source})""",
                        {"replacement": replacement_id, "source": memory_id},
                    ).fetchone()
                    if dependent and cursor.execute(
                        f"SELECT 1 FROM working_memory WHERE {target_where}", target_params[2:],
                    ).fetchone():
                        return False

            for table in targets:
                cursor.execute(
                    f"UPDATE {table} SET valid_until = ?, superseded_by = ? WHERE {target_where}",
                    target_params,
                )
                if cursor.rowcount > 0:
                    if table == "working_memory":
                        cursor.execute(
                            f"""UPDATE episodic_memory SET valid_until = :now
                                WHERE {sole_source} AND superseded_by IS NULL
                                  AND (valid_until IS NULL OR julianday(valid_until) > julianday(:now))""",
                            {"source": memory_id, "now": now},
                        )
                    break
            else:
                return False

        if not defer_cache_invalidation:
            if owns_transaction:
                self._invalidate_query_cache_after_commit("invalidate")
            else:
                self._invalidate_query_cache()
                # A reader can refill the cache before the outer commit.
                self.conn._after_commit_hooks.append(
                    lambda: self._invalidate_query_cache_after_commit("invalidate")
                )
        return True

    def _reviewed_text_unchanged(self, reviewed: Tuple[Tuple[str, str, str], ...]) -> bool:
        """True if every (table, id, content) still holds the text a verdict was
        given for. Call inside the write transaction that acts on the verdict.
        """
        for table, memory_id, content in reviewed:
            row = self.conn.execute(
                f"SELECT content FROM {table} WHERE id = ?", (memory_id,)
            ).fetchone()
            if row is None or row[0] != content:
                logger.info("Conflict pair changed during validation; left unresolved")
                return False
        return True

    def _embedding_map(self, memory_ids: List[str]) -> Dict[str, np.ndarray]:
        """Load float32 embeddings for memory ids.

        Covers working-memory rows (and episodic rows that fell back to
        `memory_embeddings`) from `memory_embeddings`; fills any remaining gaps
        from `vec_episodes` (rowid-keyed, used when sqlite-vec is present) so
        conflict detection works uniformly over both working and episodic rows.
        Returns {memory_id: np.ndarray} for ids with a usable embedding.
        All three ID/rowid lookups respect the live SQLite parameter limit,
        with the existing conservative fallback when limit APIs are absent.
        """
        emb_map: Dict[str, np.ndarray] = {}
        if not memory_ids:
            return emb_map

        try:
            rows = _select_recall_rows_by_ids(
                self.conn,
                "SELECT memory_id, embedding_json FROM memory_embeddings "
                "WHERE memory_id IN ({placeholders})",
                memory_ids,
                key="memory_id",
            )
            for row in rows:
                try:
                    emb_map[row["memory_id"]] = np.array(
                        json.loads(row["embedding_json"]), dtype=np.float32
                    )
                except Exception:
                    continue
        except Exception:
            pass

        missing = [i for i in memory_ids if i not in emb_map]
        if missing and _vec_available(self.conn):
            # Episodic rows are stored rowid-keyed in vec_episodes, possibly
            # quantized (float32/int8/bit) — decode per the stored vector type.
            vec_type = _effective_vec_type(self.conn, "vec_episodes")
            try:
                rows = _select_recall_rows_by_ids(
                    self.conn,
                    "SELECT id, rowid FROM episodic_memory WHERE id IN ({placeholders})",
                    missing,
                )
                rowid_by_id = {r["id"]: r["rowid"] for r in rows}
                if rowid_by_id:
                    rows = _select_recall_rows_by_ids(
                        self.conn,
                        "SELECT rowid, embedding FROM vec_episodes WHERE rowid IN ({placeholders})",
                        list(rowid_by_id.values()),
                        key="rowid",
                    )
                    id_by_rid = {rid: mid for mid, rid in rowid_by_id.items()}
                    for r in rows:
                        try:
                            vec = _decode_sqlite_vec_binary(r["embedding"], vec_type)
                            emb_map[id_by_rid[r["rowid"]]] = vec
                        except Exception:
                            continue
            except Exception:
                pass
        return emb_map

    def _detect_conflicts(self, rows: List[Dict], similarity_threshold: float = 0.88,
                          min_gap_hours: float = 1.0) -> List[tuple]:
        """
        Heuristic-only conflict detection for consolidation time.

        For each pair of memories in rows (already sorted by timestamp ASC):
        1. Get their embeddings (memory_embeddings, plus vec_episodes for
           episodic rows)
        2. Compute cosine similarity
        3. If similarity > threshold AND timestamps differ >min_gap_hours AND
           they share overlapping tokens AND they're not duplicates...
           flag the older as potentially superseded

        Returns list of (older_id, newer_id) tuples.
        No LLM calls. Pure vector math.
        """
        if len(rows) < 2:
            return []

        # Collect embeddings for all memory IDs in one pass (working via
        # memory_embeddings, episodic via vec_episodes when sqlite-vec present).
        memory_ids = [r["id"] for r in rows]
        emb_map = self._embedding_map(memory_ids)
        if not emb_map:
            return []

        # Skip rows that are already superseded
        superseded_ids = {r["id"] for r in rows if r.get("superseded_by")}

        # Stop words for content overlap heuristics
        _stop_words = frozenset({
            "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for",
            "of", "with", "by", "from", "as", "is", "was", "are", "were", "be",
            "been", "being", "have", "has", "had", "do", "does", "did", "will",
            "would", "could", "should", "may", "might", "shall", "can", "need",
            "this", "that", "these", "those", "it", "its", "they", "them", "their",
            "we", "us", "our", "you", "your", "he", "she", "him", "her", "his",
            "not", "no", "nor", "so", "if", "then", "than", "too", "very", "just",
            "about", "also", "more", "some", "any", "each", "every", "all", "both",
            "what", "when", "where", "why", "how", "which", "who", "whom",
            "get", "got", "make", "made", "take", "took", "use", "used", "like",
            "said", "says", "know", "knew", "think", "thinks", "thought",
            "see", "saw", "seen", "come", "came", "give", "gave", "tell", "told",
        })

        def _significant_tokens(text: str) -> Set[str]:
            words = re.findall(r"[A-Za-z]{3,}", text.lower())
            return {w for w in words if w not in _stop_words and not w.isdigit()}

        def _edit_dist_ratio(s1: str, s2: str) -> float:
            """Normalized distance (0=identical, 1=completely different)."""
            import difflib
            if not s1 and not s2:
                return 0.0
            if not s1 or not s2:
                return 1.0
            return 1.0 - difflib.SequenceMatcher(None, s1, s2).ratio()

        conflicts = []
        n = len(rows)
        for i in range(n):
            a = rows[i]
            a_id = a["id"]
            if a_id in superseded_ids or a_id not in emb_map:
                continue
            for j in range(i + 1, n):
                b = rows[j]
                b_id = b["id"]
                if b_id in superseded_ids or b_id not in emb_map:
                    continue

                # --- Heuristic 1: timestamps > 1 hour apart ---
                try:
                    ts_a = datetime.fromisoformat(a["timestamp"])
                    ts_b = datetime.fromisoformat(b["timestamp"])
                    hours_diff = abs((ts_b - ts_a).total_seconds()) / 3600.0
                    if hours_diff < min_gap_hours:
                        continue
                except (OverflowError, ValueError, TypeError):
                    continue

                # --- Heuristic 2: cosine similarity > threshold ---
                vec_a = emb_map[a_id]
                vec_b = emb_map[b_id]
                norm_a = np.linalg.norm(vec_a)
                norm_b = np.linalg.norm(vec_b)
                if norm_a == 0 or norm_b == 0:
                    continue
                cos_sim = float(np.dot(vec_a / norm_a, vec_b / norm_b))
                if cos_sim <= similarity_threshold:
                    continue

                # --- Heuristic 3: at least 2 overlapping significant tokens ---
                tokens_a = _significant_tokens(a["content"])
                tokens_b = _significant_tokens(b["content"])
                overlapping = tokens_a & tokens_b
                if len(overlapping) < 2:
                    continue

                # --- Heuristic 4: not near-duplicates (edit distance > 0.3) ---
                if _edit_dist_ratio(a["content"], b["content"]) <= 0.3:
                    continue

                # Rows are sorted ASC, so a is older. Flag older as superseded.
                conflicts.append((a_id, b_id))

        return conflicts

    def get_working_stats(self, author_id: str = None, author_type: str = None,
                          channel_id: str = None,
                          session_id: str = None) -> Dict:
        """Read filtered working totals and stored embedding/ANN presence.

        Presence is not model validity, recall eligibility, or embedder health.
        Only existing working parents count, independently in each store.
        Pass ``session_id`` to restrict totals to one session.
        """
        cursor = self.conn.cursor()
        where_clauses = []
        params = []
        if author_id:
            where_clauses.append("author_id = ?")
            params.append(author_id)
        if author_type:
            where_clauses.append("author_type = ?")
            params.append(author_type)
        if channel_id:
            where_clauses.append("channel_id = ?")
            params.append(channel_id)
        if session_id is not None:
            where_clauses.append("session_id = ?")
            params.append(session_id)
        where_str = f" WHERE {' AND '.join(where_clauses)}" if where_clauses else ""

        cursor.execute(f"SELECT COUNT(*) FROM working_memory{where_str}", params)
        total = cursor.fetchone()[0]

        consolidated_where = (f"{where_str} AND consolidated_at IS NOT NULL" if where_str
                              else " WHERE consolidated_at IS NOT NULL")
        cursor.execute(f"SELECT COUNT(*) FROM working_memory{consolidated_where}", params)
        consolidated = cursor.fetchone()[0]

        unconsolidated = total - consolidated

        pinned_where = (f"{where_str} AND pinned = 1 AND consolidated_at IS NULL" if where_str
                        else " WHERE pinned = 1 AND consolidated_at IS NULL")
        cursor.execute(f"SELECT COUNT(*) FROM working_memory{pinned_where}", params)
        pinned_unconsolidated = cursor.fetchone()[0]

        cursor.execute(f"SELECT timestamp FROM working_memory{where_str} ORDER BY timestamp DESC LIMIT 1", params)
        last = cursor.fetchone()

        presence_where = f"{where_str} AND" if where_str else " WHERE"
        cursor.execute(
            f"SELECT COUNT(*) FROM working_memory{presence_where} EXISTS ("
            "SELECT 1 FROM memory_embeddings WHERE memory_id = working_memory.id)",
            params,
        )
        embedding_rows = cursor.fetchone()[0]

        # Probe this connection, not package/model availability. The general
        # vector helper intentionally swallows errors; stats must not turn a
        # lock, I/O failure, or corruption into an unavailable/empty index.
        ann_index_available = True
        try:
            cursor.execute("SELECT 1 FROM vec_working LIMIT 0")
        except sqlite3.OperationalError as exc:
            if str(exc) not in {"no such table: vec_working", "no such module: vec0"}:
                raise
            ann_index_available = False

        ann_indexed_rows = 0
        if ann_index_available:
            cursor.execute(
                f"SELECT COUNT(*) FROM working_memory{presence_where} EXISTS ("
                "SELECT 1 FROM vec_working WHERE rowid = working_memory.rowid)",
                params,
            )
            ann_indexed_rows = cursor.fetchone()[0]

        return {
            "total": total,
            "consolidated": consolidated,
            "unconsolidated": unconsolidated,
            "pinned_unconsolidated": pinned_unconsolidated,
            "last": last[0] if last else None,
            "embedding_rows": embedding_rows,
            "ann_indexed_rows": ann_indexed_rows,
            "ann_index_available": ann_index_available,
        }

    def _count_unconsolidated_before(self, cutoff: str) -> int:
        """Count working memories eligible for consolidation before cutoff.
        Used by _maybe_auto_sleep() to skip full sleep passes when nothing
        is eligible — avoids unnecessary database work on always-on agents
        with longer TTLs after a prior auto-sleep already consolidated everything.

        Mirrors sleep()'s selection exactly: the same _SLEEP_ELIGIBLE_SQL
        predicate (so a stale claim that sleep() would recover still counts,
        and the gate never hides an orphan backlog) and the same session scope
        (``COALESCE(session_id, 'default') = self.session_id``), so a sibling
        session's orphan does not trigger this session's auto-sleep (#687).
        This method is private and is only ever called from the auto-sleep
        snapshot on a session-bound BeamMemory, so the session scope is
        consistent with its only consumers.
        """
        cursor = self.conn.cursor()
        cursor.execute(
            f"SELECT COUNT(*) FROM working_memory "
            f"WHERE {_SQL_CHRONO_TS} < ? "
            f"AND {_SQL_PLACEABLE_TS} "
            f"AND {_SLEEP_ELIGIBLE_SQL} "
            f"AND (pinned IS NULL OR pinned = 0) "
            f"AND COALESCE(session_id, 'default') = ?",
            (cutoff, datetime.now(timezone.utc).isoformat(), _orphan_cutoff(), self.session_id),
        )
        return cursor.fetchone()[0]

    # DEPRECATED -- kept for backward compatibility with hermes_memory_provider/cli.py
    def get_global_working_stats(self) -> Dict:
        """DEPRECATED: Use get_working_stats() instead. Kept for backward compatibility."""
        return self.get_working_stats()

    def update_working(self, memory_id: str, content: str = None,
                       importance: float = None, pinned: int = None,
                       timestamp: str = None, _write_policy=None) -> Optional[bool]:
        """Update a working_memory entry.

        After updating content, reindexes FTS5 (via wm_au trigger) and
        recomputes the vector embedding in memory_embeddings so recall()
        returns the corrected content instead of stale derived state.

        pinned/timestamp are the quarantine remediation path (round-7
        R7-A2): quarantined import rows are stored epoch-dated and
        pinned=1; the operator re-dates or unpins them explicitly
        through this API — no raw SQL required.
        """
        if content is not None:
            from mnemosyne.core.filters import admit_memory_write

            should_write, _decision = admit_memory_write(
                content, policy=_write_policy
            )
            if not should_write:
                return None

        cursor = self.conn.cursor()
        updates = []
        params = []
        content_changed = False
        if content is not None:
            updates.append("content = ?")
            params.append(content)
            content_changed = True
        if importance is not None:
            updates.append("importance = ?")
            params.append(importance)
        if pinned is not None:
            updates.append("pinned = ?")
            params.append(1 if pinned else 0)
        if timestamp is not None:
            if not _import_timestamp_ok(timestamp):
                raise ValueError(
                    f"update_working: timestamp {timestamp!r} is not a "
                    "parseable ISO-8601 value"
                )
            updates.append("timestamp = ?")
            # Store naive UTC: the column is compared lexicographically by
            # recall's date filters and get_context's ORDER BY.
            params.append(
                _parse_iso_datetime_utc(timestamp.strip()).replace(tzinfo=None).isoformat()
            )
        if not updates:
            return False
        # Match consolidate_to_episodic(): an active emitter cannot publish a
        # durable update before a caller-owned transaction eventually commits.
        # An active _deferred_commits scope is method-owned (including batch and
        # wrapper coordination), so it retains the existing commit path.
        if (
            self.conn.in_transaction
            and not getattr(self.conn, "_defer_commit", False)
            and self._event_emitter is not None
        ):
            raise MemoryTransactionStateError(
                "update_working(): an event emitter is active while a"
                " caller-owned transaction is open; commit before updating."
            )
        # Match the visibility contract used by get(), forget_working(), and
        # invalidate(): global memories are addressable across sessions, while
        # session-scoped memories remain private to their creating session.
        params.extend([memory_id, self.session_id])
        cursor.execute(
            f"UPDATE working_memory SET {', '.join(updates)} "
            "WHERE id = ? AND (session_id = ? OR scope = 'global')",
            params
        )
        affected = cursor.rowcount

        # Refresh derived state when content changed.
        # FTS5 is handled by the wm_au trigger (AFTER UPDATE OF content),
        # but memory_embeddings must be recomputed explicitly.
        if content_changed and affected > 0:
            refreshed = False
            if _embeddings.available():
                try:
                    vec = _embeddings.embed([content])
                    if vec is not None and len(vec) > 0:
                        _store_working_embedding(self.conn, memory_id, vec[0])
                        refreshed = True
                except Exception as exc:
                    logger.warning(
                        "update_working: embedding refresh failed for %s"
                        " (%s): %s",
                        memory_id, type(exc).__name__, exc,
                    )
            if not refreshed:
                # The content changed but no fresh derived vector was produced
                # (provider unavailable, no vectors returned, or embed raised):
                # drop the old vector so dense recall never pairs the new
                # content with the embedding of its previous content.
                _invalidate_working_embedding(self.conn, memory_id)

        self.conn.commit()
        if affected > 0:
            # timestamp/pinned mutations change the row's position under
            # recall()'s date filters and trim/sleep eligibility; warmed
            # enhanced-recall entries must not serve the pre-remediation
            # result set.
            self._invalidate_query_cache_after_commit("update_working")
        return affected > 0

    def get(self, memory_id: str) -> Optional[Dict]:
        """
        Retrieve a single memory by its primary key (id).
        Pure read -- no side effects, no recall_count bump, no FTS trigger.

        Checks working_memory first (faster, higher hit rate),
        then episodic_memory (fallback).

        Returns None if not found in either table.
        """
        cursor = self.conn.cursor()

        # Working memory first (fast path)
        cursor.execute("""
            SELECT id, content, source, timestamp, session_id,
                   importance, metadata_json, veracity, created_at,
                   author_id, author_type, scope,
                   channel_id, trust_tier
            FROM working_memory
            WHERE id = ? AND (session_id = ? OR scope = 'global')
        """, (memory_id, self.session_id))
        row = cursor.fetchone()
        if row:
            return {
                "id": row[0],
                "content": row[1],
                "source": row[2],
                "timestamp": row[3],
                "session_id": row[4],
                "importance": row[5],
                "metadata": row[6],
                "veracity": row[7],
                "created_at": row[8],
                "author_id": row[9],
                "author_type": row[10],
                "scope": row[11],
                "channel_id": row[12],
                "trust_tier": row[13],
                "memory_store": "working",
            }

        # Episodic memory (fallback)
        cursor.execute("""
            SELECT id, content, source, timestamp, session_id,
                   importance, metadata_json, veracity, created_at,
                   author_id, author_type, scope,
                   event_date, event_date_precision,
                   channel_id, trust_tier
            FROM episodic_memory
            WHERE id = ? AND (session_id = ? OR scope = 'global')
        """, (memory_id, self.session_id))
        row = cursor.fetchone()
        if row:
            return {
                "id": row[0],
                "content": row[1],
                "source": row[2],
                "timestamp": row[3],
                "session_id": row[4],
                "importance": row[5],
                "metadata": row[6],
                "veracity": row[7],
                "created_at": row[8],
                "author_id": row[9],
                "author_type": row[10],
                "scope": row[11],
                "event_date": row[12],
                "event_date_precision": row[13],
                "channel_id": row[14],
                "trust_tier": row[15],
                "memory_store": "episodic",
            }

        return None

    @staticmethod
    def _memory_has_surviving_parent(cursor, memory_id: str) -> bool:
        """True when a working or episodic row still owns the id.

        Partial schemas (relay databases, focused tests) may omit a tier
        table, so probe only the tables that exist rather than assuming both.
        """
        existing = {
            row[0]
            for row in cursor.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        }
        checks = [
            f"SELECT 1 FROM {table} WHERE id = ?"
            for table in ("working_memory", "episodic_memory")
            if table in existing
        ]
        if not checks:
            return False
        return cursor.execute(
            " UNION ALL ".join(checks) + " LIMIT 1",
            tuple(memory_id for _ in checks),
        ).fetchone() is not None

    @staticmethod
    def _memory_parent_exists(conn, memory_id: str) -> bool:
        """True when a BEAM tier still owns the id.

        Enrichment can resume after a forget (#1100). Child writes must check
        this immediately before inserting, not only at the start of the
        operation, so a completed delete cannot be followed by a new child row.
        """
        return BeamMemory._memory_has_surviving_parent(conn, memory_id)

    @staticmethod
    def _delete_orphaned_legacy_mirror(cursor, memory_id: str) -> None:
        """Drop the legacy ``memories`` mirror once no BEAM tier owns the id.

        The mirror exists for old readers and is not a parent tier. Treating
        it as one made a tier-scoped forget retain every child forever, because
        no BEAM path removes the mirror (#1126). Delete it only after both tier
        tables are free of the id, so a surviving tier keeps its representation.
        """
        if cursor.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'memories'"
        ).fetchone() is None:
            return
        if not BeamMemory._memory_has_surviving_parent(cursor, memory_id):
            cursor.execute("DELETE FROM memories WHERE id = ?", (memory_id,))

    @staticmethod
    def _delete_derived_memory_rows(cursor, memory_id: str) -> bool:
        """Delete rows derived from a memory id that has no surviving parent.

        ``memoria_*`` rows carry ``source_memory_id`` and ``facts`` carries
        ``source_msg_id`` (the extraction paths store the memory id there).
        Neither was reached by the old cascade, so forgotten content stayed
        retrievable through the memoria and fact voices (#1131, #1035).
        Return whether the caller should compact the facts search index.
        """
        existing = {
            row[0]
            for row in cursor.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        }
        for table in (
            "memoria_facts",
            "memoria_timelines",
            "memoria_instructions",
            "memoria_preferences",
            "memoria_kg",
            "memoria_persona",
        ):
            if table in existing:
                cursor.execute(
                    f"DELETE FROM {table} WHERE source_memory_id = ?", (memory_id,)
                )
        if "facts" in existing:
            facts_cursor = cursor.execute(
                "DELETE FROM facts WHERE source_msg_id = ?", (memory_id,)
            )
            return facts_cursor.rowcount > 0
        return False

    @staticmethod
    def _delete_memory_validation_history(cursor, memory_ids) -> None:
        """Drop validation rows for forgotten ids and redact cross-memory quotes.

        A sleep conflict row is keyed by the superseded memory id but its
        ``new_content`` can quote the replacement, so clearing rows that name
        a forgotten memory as ``replacement_id`` keeps that text out too.
        Accepts one id or a batch so trim scans the table once per call.
        """
        ids = {memory_ids} if isinstance(memory_ids, str) else set(memory_ids)
        if not ids:
            return
        if cursor.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' "
            "AND name = 'memory_validations'"
        ).fetchone() is None:
            return
        conn = getattr(cursor, "connection", cursor)
        for chunk in _recall_id_batches(conn, ids, 1):
            placeholders = ",".join("?" * len(chunk))
            cursor.execute(
                f"DELETE FROM memory_validations WHERE memory_id IN ({placeholders})",
                chunk,
            )
        redact_ids = []
        for validation_id, raw_note in cursor.execute(
            "SELECT validation_id, note FROM memory_validations "
            "WHERE validator = 'llm_conflict' "
            "AND new_content IS NOT NULL AND new_content <> '' "
            "AND note IS NOT NULL AND note LIKE '%\"replacement_id\"%'"
        ).fetchall():
            try:
                note = json.loads(raw_note)
            except (TypeError, ValueError, RecursionError):
                continue
            if not isinstance(note, dict):
                continue
            replacement_id = note.get("replacement_id")
            if isinstance(replacement_id, str) and replacement_id in ids:
                redact_ids.append(validation_id)
        for chunk in _recall_id_batches(conn, redact_ids):
            placeholders = ",".join("?" * len(chunk))
            cursor.execute(
                "UPDATE memory_validations SET new_content = NULL "
                f"WHERE validation_id IN ({placeholders})",
                chunk,
            )

    @staticmethod
    def _forget_consolidated_fact_source(cursor, memory_id: str) -> None:
        """Remove a known source and erase a fully attributed fact when its last source is gone.

        Keep facts with unattributed mentions even if their source list becomes empty.
        """
        tables = {
            row[0]
            for row in cursor.execute(
                "SELECT name FROM sqlite_master WHERE name IN "
                "('consolidated_facts', 'conflicts', 'conflict_probe_pending') AND type = 'table'"
            ).fetchall()
        }
        if "consolidated_facts" not in tables:
            return
        from mnemosyne.core.veracity_consolidation import _attributed_mention_counts

        has_counts = any(
            row[1] == "source_mentions_json" for row in cursor.execute("PRAGMA table_info(consolidated_facts)")
        )
        counts_column = "source_mentions_json" if has_counts else "NULL"
        for fact_id, raw_sources, mention_count, stored_counts in cursor.execute(
            f"SELECT id, sources_json, mention_count, {counts_column} "
            "FROM consolidated_facts WHERE sources_json IS NOT NULL"
        ).fetchall():
            try:
                sources = json.loads(raw_sources)
            except (ValueError, TypeError, RecursionError):
                continue  # Historical provenance cannot safely establish ownership.
            if not isinstance(sources, list) or memory_id not in sources:
                continue
            # Never erase a fact when its mention history is only partly attributable.
            counts = _attributed_mention_counts(sources, mention_count, stored_counts)
            remaining = [source for source in sources if source != memory_id]
            if remaining or counts is None:
                removed_mentions = counts.pop(memory_id) if counts is not None else 0
                counts_update = ", source_mentions_json = ?" if has_counts else ""
                counts_params = (json.dumps(counts or {}),) if has_counts else ()
                cursor.execute(
                    "UPDATE consolidated_facts SET sources_json = ?, "
                    f"mention_count = mention_count - ?{counts_update} WHERE id = ?",
                    (json.dumps(remaining), removed_mentions, *counts_params, fact_id),
                )
            else:
                for table in ("conflicts", "conflict_probe_pending"):
                    if table in tables:
                        cursor.execute(
                            f"DELETE FROM {table} WHERE fact_a_id = ? OR fact_b_id = ?",
                            (fact_id, fact_id),
                        )
                cursor.execute("DELETE FROM consolidated_facts WHERE id = ?", (fact_id,))

    @staticmethod
    def _ensure_secure_delete(conn: sqlite3.Connection) -> None:
        """Enable SQLite page zeroing before destructive forget deletes."""
        try:
            conn.execute("PRAGMA secure_delete=ON")
        except sqlite3.Error:
            pass

    @staticmethod
    def _run_fts_optimize(cursor, table_name: str) -> None:
        """Execute FTS5 optimize for *table_name* if it exists."""
        if (
            cursor.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
                (table_name,),
            ).fetchone()
            is not None
        ):
            cursor.execute(f"INSERT INTO {table_name}({table_name}) VALUES('optimize')")

    @staticmethod
    def _optimize_fts_table(cursor, table_name: str) -> None:
        """Merge FTS5 delete tombstones so deleted tokens leave shadow tables.

        Inside a ``_deferred_commits`` batch on a ``_BeamConnection``, defers
        optimization so each affected FTS5 index is optimized once at the end
        of the batch instead of once per forgotten row (#1461).
        """
        conn = getattr(cursor, "connection", cursor)
        if isinstance(conn, _BeamConnection) and conn._defer_commit:
            conn._pending_fts_optimize[table_name] = None
            return
        BeamMemory._run_fts_optimize(cursor, table_name)

    @staticmethod
    def _delete_unambiguous_memory_children(cursor, memory_id: str) -> None:
        """Delete child rows after the caller proves no other tier owns the ID.

        ``annotations``, ``memory_embeddings``, and ``gists`` currently carry
        only ``memory_id``. They cannot distinguish a working parent from an
        episodic parent when both tiers contain the same ID. Callers must retain
        those ambiguous rows while another parent survives; guessing ownership
        here would turn a tier-local forget into cross-tier data loss (#1002).
        """
        cursor.execute("DELETE FROM annotations WHERE memory_id = ?", (memory_id,))
        cursor.execute("DELETE FROM memory_embeddings WHERE memory_id = ?", (memory_id,))
        gists_table = cursor.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'gists'"
        ).fetchone()
        if gists_table is not None:
            cursor.execute("DELETE FROM gists WHERE memory_id = ?", (memory_id,))
        if BeamMemory._delete_derived_memory_rows(cursor, memory_id):
            BeamMemory._optimize_fts_table(cursor, "fts_facts")
        BeamMemory._delete_memory_validation_history(cursor, memory_id)
        BeamMemory._forget_consolidated_fact_source(cursor, memory_id)

    def forget_working(self, memory_id: str) -> bool:
        """Delete an authorized working row without crossing tier ownership.

        Tier-specific vectors are always safe to remove. Shared child rows are
        removed only when no episodic parent with the same ID survives.
        A caller-owned transaction must already hold an immediate write lock so
        the parent set cannot change between the ownership probe and cascade.
        """
        # E6.a: the session-scoped parent DELETE is the authorization boundary.
        # Child tables have no session_id, so no cascade runs after a miss.
        cursor = self.conn.cursor()
        owns_transaction = not self.conn.in_transaction
        with _guarded_transaction(self.conn):
            if owns_transaction:
                # Freeze the parent set before ownership checks. Otherwise a
                # concurrent same-ID insert can arrive before the cascade.
                cursor.execute("BEGIN IMMEDIATE")
            self._ensure_secure_delete(self.conn)
            authorized_row = cursor.execute(
                "SELECT rowid FROM working_memory WHERE id = ? AND (session_id = ? OR scope = 'global')",
                (memory_id, self.session_id),
            ).fetchone()
            competing_parent = cursor.execute(
                "SELECT 1 FROM episodic_memory WHERE id = ? LIMIT 1",
                (memory_id,),
            ).fetchone()
            if authorized_row is not None and _wm_vec_available(self.conn):
                cursor.execute("DELETE FROM vec_working WHERE rowid = ?", (int(authorized_row["rowid"]),))
            cursor.execute(
                "DELETE FROM working_memory WHERE id = ? AND (session_id = ? OR scope = 'global')",
                (memory_id, self.session_id),
            )
            wm_rows = cursor.rowcount
            if wm_rows > 0:
                self._optimize_fts_table(cursor, "fts_working")
            if wm_rows > 0 and competing_parent is None:
                self._delete_unambiguous_memory_children(cursor, memory_id)
            if wm_rows > 0:
                self._delete_orphaned_legacy_mirror(cursor, memory_id)
        forgotten = wm_rows > 0
        if forgotten:
            self._finalize_forget_after_commit("forget_working")
        return forgotten

    def forget_episodic(self, memory_id: str) -> bool:
        """Delete an authorized episodic row without crossing tier ownership.

        The session-or-global predicate mirrors ``forget_working``. Shared
        children are retained whenever a working or legacy parent with the same
        ID survives because the current schema cannot prove their owning tier.
        A caller-owned transaction must already hold an immediate write lock so
        the parent set cannot change between the ownership probe and cascade.
        """
        cursor = self.conn.cursor()
        owns_transaction = not self.conn.in_transaction
        with _guarded_transaction(self.conn):
            if owns_transaction:
                # Keep the ownership probe and cascade under one write lock.
                cursor.execute("BEGIN IMMEDIATE")
            self._ensure_secure_delete(self.conn)
            authorized_row = cursor.execute(
                "SELECT rowid FROM episodic_memory "
                "WHERE id = ? AND (session_id = ? OR scope = 'global')",
                (memory_id, self.session_id),
            ).fetchone()
            competing_parent = cursor.execute(
                "SELECT 1 FROM working_memory WHERE id = ? LIMIT 1",
                (memory_id,),
            ).fetchone()
            if authorized_row is not None and _vec_available(self.conn):
                cursor.execute(
                    "DELETE FROM vec_episodes WHERE rowid = ?",
                    (int(authorized_row["rowid"]),),
                )
            cursor.execute(
                "DELETE FROM episodic_memory "
                "WHERE id = ? AND (session_id = ? OR scope = 'global')",
                (memory_id, self.session_id),
            )
            episodic_rows = cursor.rowcount
            if episodic_rows > 0:
                self._optimize_fts_table(cursor, "fts_episodes")
            if episodic_rows > 0 and competing_parent is None:
                self._delete_unambiguous_memory_children(cursor, memory_id)
            if episodic_rows > 0:
                self._delete_orphaned_legacy_mirror(cursor, memory_id)
        forgotten = episodic_rows > 0
        if forgotten:
            self._finalize_forget_after_commit("forget_episodic")
        return forgotten

    # ------------------------------------------------------------------
    # Episodic Memory
    # ------------------------------------------------------------------
    def _require_sleep_claim(self, ids, stamp: str) -> None:
        """Verify the claim and recheck a single source before publication.

        Takes the write lock first so the checks and the caller's following
        write are one atomic step.
        """
        if not self.conn.in_transaction:
            self.conn.execute("BEGIN IMMEDIATE")
        wanted = list(dict.fromkeys(ids))
        owned = 0
        for chunk in _recall_id_batches(self.conn, wanted, 1):
            placeholders = ",".join("?" * len(chunk))
            owned += self.conn.execute(
                f"SELECT COUNT(*) FROM working_memory WHERE id IN ({placeholders}) "
                "AND consolidation_claimed_at = ?",
                (*chunk, stamp),
            ).fetchone()[0]
        if owned != len(wanted):
            raise _SleepClaimLost(
                f"{len(wanted) - owned} of {len(wanted)} rows no longer carry claim {stamp}"
            )

        if len(wanted) == 1:
            # The source can be invalidated after it is claimed but before
            # the summarizer returns. Avoid publishing its derived content.
            active = self.conn.execute(
                f"SELECT 1 FROM working_memory WHERE id = ? AND {_SLEEP_SOURCE_ACTIVE_SQL}",
                (wanted[0], datetime.now(timezone.utc).isoformat()),
            ).fetchone()
            if active is None:
                raise _SleepClaimLost("the sole source is no longer active")

    def _claim_sleep_rows(self, rows, stamp: str) -> set:
        """Take ownership of ``rows`` for one sleep pass; return the ids won.

        Fresh rows are claimed only while ``consolidated_at`` is still NULL.
        A recovered orphan is taken over by compare-and-swap on the exact claim
        it was read with, so the swap fails if its holder finished, refreshed it
        or another pass recovered it first. ``consolidated_at`` is never NULL
        during the swap, which keeps the row exempt from trim for the whole
        recovery. Every statement honours the connection's live bind limit.
        """
        cursor = self.conn.cursor()
        fresh = [r["id"] for r in rows if r["_prev_consolidated"] is None]
        orphans = [
            (stamp, stamp, r["id"], r["_prev_consolidated"], r["_prev_claim"])
            for r in rows if r["_prev_consolidated"] is not None
        ]
        changed = 0
        for chunk in _recall_id_batches(self.conn, fresh, 2):
            placeholders = ",".join("?" * len(chunk))
            cursor.execute(
                "UPDATE working_memory SET consolidated_at = ?, consolidation_claimed_at = ? "
                f"WHERE id IN ({placeholders}) AND consolidated_at IS NULL",
                (stamp, stamp, *chunk),
            )
            changed += cursor.rowcount
        if orphans:
            cursor.executemany(
                "UPDATE working_memory SET consolidated_at = ?, consolidation_claimed_at = ? "
                "WHERE id = ? AND consolidated_at = ? AND consolidation_claimed_at = ? "
                f"AND NOT {_claim_completed_sql('working_memory')}",
                orphans,
            )
            changed += cursor.rowcount
        if changed == len(rows):
            return {r["id"] for r in rows}
        owned = set()
        for chunk in _recall_id_batches(self.conn, [r["id"] for r in rows], 1):
            placeholders = ",".join("?" * len(chunk))
            cursor.execute(
                f"SELECT id FROM working_memory WHERE id IN ({placeholders}) "
                "AND consolidation_claimed_at = ?",
                (*chunk, stamp),
            )
            owned.update(r["id"] for r in cursor.fetchall())
        return owned

    def consolidate_to_episodic(self, summary: str, source_wm_ids: List[str],
                                source: str = "consolidation", importance: float = 0.6,
                                metadata: Dict = None, valid_until: str = None,
                                scope: str = "session",
                                veracity: Optional[str] = None,
                                tier: Optional[int] = None,
                                event_timestamp: 'Optional[str]' = None,
                                event_date: 'Optional[str]' = None,
                                event_date_precision: 'Optional[str]' = None,
                                emit_event: bool = True,
                                _write_kind: object = "public",
                                _write_policy=None,
                                _claim_stamp: Optional[str] = None,
                                author_id: Optional[str] = None,
                                author_type: Optional[str] = None) -> Optional[str]:
        """
        Store a consolidated summary into episodic_memory with optional embedding.

        New rows derive trust_tier from source using the same mapping as
        remember(). Existing rows retain their stored provenance.

        ``_claim_stamp`` is private to sleep(): when set, every id in
        ``source_wm_ids`` must still carry that exact sleep claim when the
        INSERT runs, checked under the same write lock. A holder whose claim was
        recovered by another pass raises ``_SleepClaimLost`` and writes nothing.

        Post-insert field overrides (applied atomically before the committing
        vector write; never manufacture fields the caller did not supply):
          - `event_timestamp`: propagates the source-row INGEST time into
            `timestamp`. The caller is responsible for selecting the value
            (sleep() picks the chronologically latest source timestamp).
          - `event_date` / `event_date_precision`: carry a CONTENT-derived
            event date. This method never derives event_date from
            event_timestamp — ingest time and event time are distinct
            contracts (see sleep()'s aggregation rule).

        `author_id` / `author_type` are appended AFTER `emit_event` to keep the
        positional slots of the pre-existing `event_*` / `emit_event` params
        stable; every caller in-tree passes them by keyword.

        E4.a.1: `veracity` kwarg threads the aggregated source-row veracity
        into the episodic INSERT. Pre-fix the INSERT didn't include the
        veracity column at all, so post-sleep rows took the schema default
        'unknown' -- destroying the per-row veracity signal `remember_batch`
        had populated. Callers (typically `sleep()`) should compute the
        aggregate via `aggregate_veracity()` over the source rows' veracity
        values and pass it here. `None` falls back to 'unknown' (matches
        legacy behavior + schema default).

        #914 author preservation: `author_id` / `author_type` kwargs thread
        the aggregated source-row authorship into the episodic INSERT.
        Pre-fix the INSERT copied `self.author_id` (the beam-level identity),
        dropping write-side stamps at consolidation. Callers (typically
        `sleep()`) pass the unanimous source-row author pair when every
        source row agrees on BOTH fields; `None`/`None` falls back to the
        beam identity pair (previous behavior).

        The pair is resolved atomically (dplush review 5808202311): a caller
        supplying only one of the two fields has supplied an identity it
        cannot correlate with the other field's owner, so the incomplete pair
        degrades to the beam identity pair rather than emitting a mixed
        identity. Source attribution is inherited only when the full
        `(author_id, author_type)` tuple is unanimous across the source rows.

        `tier` sets the initial degradation tier of the consolidated row
        (upstream issue #506). Pre-fix the INSERT omitted the tier column, so
        every consolidation summary entered at the schema default tier 1 (full
        1.0x recall weight) and competed with the source memories it
        paraphrases at equal weight for TIER2_DAYS (30d). `None` reads
        MNEMOSYNE_CONSOLIDATION_TIER (default "3" = 0.25x weight; set "1" to
        restore legacy behavior); see `resolve_consolidation_tier()`.

        The tier multiplier REDUCES a derived row's ranking contribution; it
        does not guarantee that sources outrank summaries, since vector, FTS
        and temporal signals also feed the final score. Applied at write time
        only — rows already in the bank keep the tier they were written with.

        Note that `tier` here means RANKING WEIGHT ONLY, not stored-content
        compression. `degrade_episodic()` couples the two because it rewrites
        content as it moves a row down (LLM summarization at 1->2, key-signal
        extraction at 2->3), and its SELECTs only match rows currently at tier
        1 or 2 — so a row inserted directly at tier 3 keeps its full text
        permanently. That is intentional: the summary written by `sleep()` is
        already the compressed artifact (its sources stay in working_memory),
        and truncating it again at insert time would discard content the
        consolidation LLM just decided was worth keeping. Callers wanting a
        length bound on the stored summary should bound the summary they pass.
        """
        # Public raw-content admission must precede classification, embedding,
        # event emission, and every SQL/vector mutation. Only the sleep pipeline
        # marks its generated summary as system-derived; direct callers remain
        # public even when they choose source="sleep_consolidation".
        from mnemosyne.core.filters import admit_memory_write
        should_write, _decision = admit_memory_write(
            summary, write_kind=_write_kind, policy=_write_policy
        )
        if not should_write:
            return None

        source_wm_ids = list(dict.fromkeys(source_wm_ids))
        summary_metadata = dict(metadata or {})
        summary_metadata.pop(_SUMMARY_SOURCE_IDS_KEY, None)
        summary_of = ",".join(source_wm_ids)
        if "," in summary_of:
            # The metadata field round-trips through export and sync. Record
            # the exact list whenever CSV alone would be ambiguous.
            summary_metadata[_SUMMARY_SOURCE_IDS_KEY] = source_wm_ids
            if any("," in source_id for source_id in source_wm_ids):
                # Older readers can still parse the ordinary CSV form.
                # Omit it when it would split a literal ID.
                summary_of = ""

        # Caller-owned transaction gate (round-4): the MEMORY_CONSOLIDATED
        # event must never precede the commit that persists the row. Under
        # a caller-owned transaction this method cannot observe the outer
        # commit, so emission there is a phantom event (rollback twin:
        # event fired, row gone). Raise BEFORE any write so a catching
        # caller sees no partial effect; pass emit_event=False to opt out.
        _caller_owns_txn = self.conn.in_transaction
        _emitter_registered = self._event_emitter is not None
        if emit_event and _caller_owns_txn and _emitter_registered:
            raise MemoryTransactionStateError(
                "consolidate_to_episodic(): event emission requested while a"
                " caller-owned transaction is open; the MEMORY_CONSOLIDATED"
                " event would fire before the outer commit (phantom event on"
                " rollback). Pass emit_event=False, or commit before"
                " consolidating."
            )

        # Public-contract validation (before any work, including the
        # embed() call): explicit overrides are caller-supplied values, so
        # malformed input is a caller bug and raises. sleep() sanitizes its
        # aggregated values before calling and never trips these.
        if event_timestamp is not None:
            if not isinstance(event_timestamp, str):
                raise ValueError(
                    f"event_timestamp must be a string, got "
                    f"{type(event_timestamp).__name__}: {event_timestamp!r}"
                ) from None
            if event_timestamp:
                try:
                    _parse_iso_datetime_utc(event_timestamp)
                except (OverflowError, ValueError, TypeError):
                    raise ValueError(
                        f"event_timestamp not a parseable ISO-8601 "
                        f"datetime: {event_timestamp!r}"
                    ) from None
        if event_date is not None:
            # Strict ASCII YYYY-MM-DD real calendar date: non-padded forms
            # (2020-1-2), non-ASCII digits (Arabic-Indic ٢٠٢٦) and
            # impossible dates (2026-02-31) all fail _event_date_valid.
            # ANY non-string value (including falsy ones like b'', 0, [],
            # {}) is a caller contract violation and raises ValueError —
            # never TypeError from the shape regex or the set lookup.
            # None alone means "not provided".
            if not isinstance(event_date, str):
                raise ValueError(
                    f"event_date must be a string, got "
                    f"{type(event_date).__name__}: {event_date!r}"
                ) from None
            if event_date and not _event_date_valid(event_date):
                raise ValueError(
                    f"event_date not a real calendar date (strict "
                    f"YYYY-MM-DD): {event_date!r}"
                ) from None
        if event_date_precision is not None and not isinstance(event_date_precision, str):
            raise ValueError(
                f"event_date_precision must be a string, got "
                f"{type(event_date_precision).__name__}: "
                f"{event_date_precision!r}"
            ) from None
        if event_date_precision and event_date_precision not in _EVENT_DATE_PRECISIONS:
            raise ValueError(
                f"event_date_precision must be one of "
                f"{sorted(_EVENT_DATE_PRECISIONS)}, got {event_date_precision!r}"
            )

        memory_id = _generate_id(summary)
        timestamp = datetime.now(timezone.utc).replace(tzinfo=None).isoformat()
        # Typed memory classification
        ep_type = None
        if classify_memory is not None:
            try:
                result = classify_memory(summary)
                ep_type = result.memory_type.value
            except Exception:
                logger.info("Regex extraction failed, skipping", exc_info=True)
        # Clamp to canonical allowlist at the trust boundary. Defaults to
        # 'unknown' if not provided (back-compat with pre-E4.a.1 callers).
        if veracity is None:
            row_veracity = "unknown"
        else:
            row_veracity = clamp_veracity(
                veracity, context="consolidate_to_episodic.veracity"
            )
        # Per-write author override: the two identity fields resolve as ONE
        # unit (dplush review 5808202311). An explicit pair wins; when
        # NEITHER kwarg is supplied the beam identity pair is used (pre-#914
        # the INSERT unconditionally copied self.author_id). A HALF-supplied
        # pair -- exactly one of the two -- cannot be correlated with the
        # other field's owner, so pairing it with the beam's remaining field
        # would emit a mixed identity (two halves from different identities)
        # and misattribute the record. An incomplete pair therefore degrades
        # to the beam pair as a whole, the same way sleep() degrades non-text
        # author values to absent.
        if (author_id is None) != (author_type is None):
            logger.warning(
                "consolidate_to_episodic: incomplete author pair "
                "(author_id=%r, author_type=%r); using the beam identity pair "
                "(%r, %r) instead of emitting a mixed identity",
                author_id, author_type, self.author_id, self.author_type,
            )
            ep_author_id, ep_author_type = self.author_id, self.author_type
        elif author_id is not None:
            ep_author_id, ep_author_type = author_id, author_type
        else:
            ep_author_id, ep_author_type = self.author_id, self.author_type

        # Compute the embedding BEFORE the INSERT opens the write transaction.
        # embed() can be a network call (API embeddings, 30s timeout) or a
        # heavy CPU call; running it after the INSERT held the SQLite write
        # lock across the whole call, starving every other connection
        # (busy_timeout default 5s) for the duration of sleep().
        # An embed failure must not abort the insert: the summary row is the
        # payload, the vector is an index. Fall back to vec = None like the
        # other embed call sites (remember, remember_batch, update_working).
        valid_until = _normalize_valid_until(valid_until)
        vec = None
        if _embeddings.available():
            try:
                vec = _embeddings.embed([summary])
                if vec is not None and np.asarray(vec).size == 0:
                    vec = None
            except Exception as exc:
                logger.warning(
                    "consolidate_to_episodic: embedding failed, storing "
                    "summary without vector (%s): %s",
                    type(exc).__name__, exc,
                )
        cursor = self.conn.cursor()
        # Resolve + clamp the initial tier and include it in the INSERT
        # (previously omitted -> schema default 1). See #506.
        row_tier = resolve_consolidation_tier(tier)
        row_trust_tier = _source_to_trust_tier(source)
        # The episodic row, its metadata overrides and the vector write form
        # one transaction: a failure anywhere between the INSERT and the
        # commit rolls the whole row back (no partial episodic row can
        # persist from this path). _vec_insert runs with commit=False so
        # the committing step is the guarded transaction's own. A caller
        # with an already-open transaction keeps ownership: the guarded
        # block takes a savepoint, and the trailing commit fires only when
        # this method opened the transaction itself.
        _owned_txn = not self.conn.in_transaction
        with _guarded_transaction(self.conn):
            if _claim_stamp is not None:
                self._require_sleep_claim(source_wm_ids, _claim_stamp)
            cursor.execute("""
                INSERT INTO episodic_memory
                (id, content, source, timestamp, session_id, importance, metadata_json, summary_of, valid_until, scope,
                 author_id, author_type, channel_id, memory_type, veracity, tier, trust_tier)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (memory_id, _sanitize_utf8(summary), source, timestamp, self.session_id, importance,
                  json.dumps(summary_metadata), summary_of, valid_until, scope,
                  ep_author_id, ep_author_type, self.channel_id, ep_type, row_veracity, row_tier, row_trust_tier))
            rowid = cursor.lastrowid

            # Apply post-insert field overrides inside the same transaction.
            # Contract: `event_timestamp` propagates the source-row INGEST
            # time into `timestamp`. `event_date`/`event_date_precision`
            # carry a CONTENT-derived event date supplied by the caller
            # (sleep() only passes one when the source rows agree); this
            # method never manufactures an event date from an ingest
            # timestamp. Values were validated at the top of this method.
            if event_timestamp:
                # Store naive-UTC (offset stripped after conversion): recall
                # date filters compare this column lexicographically, and an
                # offset-bearing string sorts wrong on both day boundaries
                # (the same contract sleep()'s selection enforces).
                _norm_ts = _parse_iso_datetime_utc(event_timestamp)
                _norm_ts = _norm_ts.replace(tzinfo=None).isoformat()
                cursor.execute(
                    "UPDATE episodic_memory SET timestamp = ? WHERE id = ?",
                    (_norm_ts, memory_id),
                )
            if event_date:
                cursor.execute(
                    "UPDATE episodic_memory SET event_date = ?, event_date_precision = ? WHERE id = ?",
                    (event_date, event_date_precision or "unknown", memory_id),
                )

            dense_write_succeeded = False
            embedding = None
            if vec is not None:
                embedding = np.asarray(vec[0])
                if _vec_available(self.conn):
                    try:
                        _vec_insert(
                            self.conn, rowid, embedding.tolist(), commit=False
                        )
                    except Exception as _vec_exc:
                        # Some SQLite failures, including RAISE(ROLLBACK), can
                        # invalidate the transaction before control returns.
                        # Only degrade to JSON when both the transaction and
                        # its episodic row demonstrably survived the ANN error.
                        transaction_valid = self.conn.in_transaction
                        if transaction_valid:
                            try:
                                transaction_valid = cursor.execute(
                                    "SELECT 1 FROM episodic_memory "
                                    "WHERE rowid = ? AND id = ?",
                                    (rowid, memory_id),
                                ).fetchone() is not None
                            except sqlite3.Error:
                                transaction_valid = False
                        if not transaction_valid:
                            raise

                        # Preserve the already-produced vector for fallback
                        # search when the optional ANN write fails. This write
                        # stays inside the guarded transaction and deliberately
                        # does not take over its commit boundary.
                        try:
                            cursor.execute("""
                                INSERT OR REPLACE INTO memory_embeddings
                                (memory_id, embedding_json, model)
                                VALUES (?, ?, ?)
                            """, (
                                memory_id,
                                _embeddings.serialize(embedding),
                                _embeddings._DEFAULT_MODEL,
                            ))
                        except Exception as _fallback_exc:
                            # The fallback can itself abort the transaction
                            # (for example, a trigger using RAISE(ROLLBACK)).
                            # Only claim FTS-only storage when the transaction
                            # and this exact episodic row still exist.
                            transaction_valid = self.conn.in_transaction
                            if transaction_valid:
                                try:
                                    transaction_valid = cursor.execute(
                                        "SELECT 1 FROM episodic_memory "
                                        "WHERE rowid = ? AND id = ?",
                                        (rowid, memory_id),
                                    ).fetchone() is not None
                                except sqlite3.Error:
                                    transaction_valid = False
                            if not transaction_valid:
                                raise

                            logger.warning(
                                "consolidate_to_episodic: vec_episodes insert "
                                "and memory_embeddings fallback failed; summary "
                                "stored FTS-only (rowid=%s, vec_error=%s, "
                                "fallback_error=%s)",
                                rowid,
                                type(_vec_exc).__name__,
                                type(_fallback_exc).__name__,
                            )
                        else:
                            dense_write_succeeded = True
                            logger.warning(
                                "consolidate_to_episodic: vec_episodes insert "
                                "failed; stored memory_embeddings fallback "
                                "(rowid=%s, vec_error=%s)",
                                rowid,
                                type(_vec_exc).__name__,
                            )
                    else:
                        dense_write_succeeded = True
                else:
                    # Fallback: store in memory_embeddings table for in-memory
                    # search (still inside the guarded transaction)
                    try:
                        cursor.execute("""
                            INSERT OR REPLACE INTO memory_embeddings
                            (memory_id, embedding_json, model)
                            VALUES (?, ?, ?)
                        """, (
                            memory_id,
                            _embeddings.serialize(embedding),
                            _embeddings._DEFAULT_MODEL,
                        ))
                    except Exception as _fallback_exc:
                        # Match the ANN-failure fallback contract: degrade only
                        # while this exact row and transaction still survive.
                        transaction_valid = self.conn.in_transaction
                        if transaction_valid:
                            try:
                                transaction_valid = cursor.execute(
                                    "SELECT 1 FROM episodic_memory "
                                    "WHERE rowid = ? AND id = ?",
                                    (rowid, memory_id),
                                ).fetchone() is not None
                            except sqlite3.Error:
                                transaction_valid = False
                        if not transaction_valid:
                            raise

                        logger.warning(
                            "consolidate_to_episodic: memory_embeddings fallback "
                            "failed; summary stored FTS-only (rowid=%s, "
                            "fallback_error=%s)",
                            rowid,
                            type(_fallback_exc).__name__,
                        )
                    else:
                        dense_write_succeeded = True

            # Binary vector compression (Phase 2 -- 32x reduction)
            if dense_write_succeeded and embedding is not None and _mib is not None:
                try:
                    bv = _mib(embedding)
                    cursor.execute(
                        "UPDATE episodic_memory SET binary_vector = ? WHERE rowid = ?",
                        (bv, rowid)
                    )
                except Exception:
                    pass  # Non-blocking

        try:
            if _owned_txn:
                self.conn.commit()

            # Phase 3-4: Graph + veracity for consolidated episodic memory.
            # NOTE: enrichment helpers (episodic_graph.store_gist et al.)
            # commit internally on the shared connection; under a CALLER-
            # owned transaction (which the guarded block above deliberately
            # left open) those bare commits would steal the caller's
            # writes. Enrichment is derived and rebuildable (rerun
            # extraction rebuilds gists/facts), so under a caller-owned
            # transaction it is skipped this call rather than stealing the
            # transaction; the production path (sleep) commits its claim
            # before calling here and always enriches.
            # E4.a.1 review fix (H2): thread the aggregated row_veracity into
            # graph + fact extraction so Bayesian compounding on consolidated
            # facts uses the source-aggregated signal, not a hardcoded
            # 'inferred'. Pre-fix this line passed 'inferred' regardless, which
            # the consolidator's `consolidate_fact` then used as the veracity
            # weight in its confidence update -- undermining the very signal
            # we just preserved in the episodic INSERT.
            if _owned_txn:
                self._ingest_graph_and_veracity(memory_id, summary, source, veracity=row_veracity)

            if emit_event:
                self._emit_event(
                    "MEMORY_CONSOLIDATED", memory_id, content=summary,
                    source=source, importance=importance,
                    metadata={"summary_of": source_wm_ids, **(metadata or {})},
                )
        finally:
            if _owned_txn:
                # The new episodic row, its embeddings, and the graph/fact
                # mutations all change dense-pool eligibility for enhanced
                # recall; drop warmed cache entries after every write path,
                # even if the enrichment step fails (another worker could
                # otherwise refill the cache between the commit and the
                # graph writes).
                self._invalidate_query_cache_after_commit("consolidate_to_episodic")
            # Caller-owned transaction: the row is not yet visible to other
            # connections, so an invalidation now would let a concurrent
            # reader repopulate the cache from the pre-consolidation state;
            # the caller owns the commit and must invalidate after it.
        return memory_id

    # ------------------------------------------------------------------
    # MEMORIA: Structured Fact Extraction (Phase 1)
    # ------------------------------------------------------------------
    def detect_language(self, text: str) -> str:
        """Ultra-fast language detection, zero deps, <0.1ms.
        Returns ISO 639-1 code ('en', 'de', 'ru', etc.). Extendable."""
        if not text or not isinstance(text, str):
            return 'en'
        text_lower = text.lower()
        # Russian: detect Cyrillic chars + Russian markers
        CYRILLIC = set('абвгдеёжзийклмнопрстуфхцчшщъыьэюя')
        russian_chars = sum(1 for c in text_lower if c in CYRILLIC)
        if russian_chars >= 5:
            return 'ru'
        if russian_chars >= 2:
            ru_markers = {'я', 'ты', 'он', 'она', 'оно', 'мы', 'вы', 'они',
                          'не', 'на', 'в', 'с', 'по', 'для', 'что', 'как',
                          'это', 'так', 'но', 'да', 'нет', 'уже', 'ещё',
                          'мой', 'твой', 'наш', 'ваш', 'этот', 'тот'}
            words = set(text_lower.split())
            if len(words & ru_markers) >= 2:
                return 'ru'
        if any(c in text_lower for c in 'äöüß'):
            return 'de'
        german_markers = {'ich', 'du', 'wir', 'ist', 'nicht', 'für', 'und',
                          'der', 'die', 'das', 'ein', 'eine', 'kein', 'keine',
                          'mein', 'meine', 'dann', 'auch', 'immer', 'nie', 'niemals',
                          'mag', 'will', 'möchte', 'kann', 'kannst', 'können',
                          'habe', 'hast', 'hat', 'haben', 'bin', 'bist', 'sind', 'seid',
                          'einen', 'einer', 'eines', 'dem', 'den', 'beim', 'zum', 'zur',
                          'nach', 'mit', 'von', 'bei', 'aus', 'auf', 'vor', 'aber',
                          'oder', 'weil', 'denn', 'dass', 'sehr', 'schon', 'noch',
                          'mal', 'man', 'nur', 'wenn', 'wie', 'als', 'doch',
                          'gerne', 'gern', 'lieber', 'einfach', 'eigentlich',
                          'vielleicht', 'natürlich', 'genau', 'bereits', 'eben'}
        import re
        words = set(re.findall(r'\w+', text_lower))
        if len(words & german_markers) >= 2:
            return 'de'
        # Spanish: detect accent chars + Spanish markers
        if any(c in text_lower for c in 'ñáéíóúü¿¡'):
            return 'es'
        es_markers = {
            'y', 'de', 'por', 'con', 'para', 'que', 'qué', 'como',
            'el', 'la', 'lo', 'los', 'las', 'un', 'una', 'del',
            'este', 'esta', 'esto', 'ese', 'esa', 'eso', 'aquel',
            'mi', 'mis', 'tu', 'tus', 'su', 'sus',
            'es', 'está', 'son', 'hay', 'tiene', 'puede',
            'más', 'no', 'también', 'si', 'ya', 'nunca', 'he',
            'se', 'me', 'te', 'le', 'a', 'yo',
            'ante', 'bajo', 'contra', 'desde', 'en', 'entre',
            'hacia', 'hasta', 'según', 'sin', 'sobre', 'tras',
            'todo', 'toda', 'cada', 'muy', 'pero',
            'siempre', 'usa', 'hacer', 'antes',
            'recuerda', 'evita',
        }
        words = set(re.findall(r'\w+', text_lower))
        if len(words & es_markers) >= 2:
            return 'es'
        # Italian: detect accent chars + Italian markers
        if any(c in text_lower for c in 'àèéìòù'):
            italian_markers = {
                'e', 'il', 'la', 'i', 'le', 'di', 'che', 'non', 'un', 'una',
                'per', 'è', 'in', 'sono', 'mi', 'ha', 'ma', 'lo', 'se', 'su',
                'con', 'da', 'come', 'questo', 'quello', 'anche', 'o', 'ho',
                'ci', 'si', 'perché', 'perche', 'quando', 'chi', 'dove', 'molto',
                'del', 'della', 'delle', 'dei', 'degli', 'nel', 'nella', 'sul',
                'sulla', 'sui', 'sulle', 'al', 'alla', 'agli', 'alle',
            }
            words = set(re.findall(r'\w+', text_lower))
            if len(words & italian_markers) >= 2:
                return 'it'
        return 'en'

    MULTILINGUAL_PATTERNS = {
        'en': {
            'negation': r'\b(I(?: have|\'ve)?\s*(?:never|not)\s+[^.,;!?\n]{15,120})',
            'decision': r'(?:decided to|chose to|opted for|selected|picked|switching to)\s+([^.,;!?\n]{10,120})',
            'entity': r'(?:the|my|our|your)\s+([a-z_]+(?:\s+(?:table|model|schema|API|endpoint|function|module|route|handler|tool|plugin|script|config|setting|workflow|pipeline|process|system|server|client|service|database|query|file|repo|branch|PR|issue|task|job)))\s+(?:needs?|requires?|should|could|would|will|has|have|uses?|runs?|handles?|processes?|supports?)\s+([^.,;!?\n]{10,80})',
            'sequence': r'((?:first|second|third|fourth|fifth|finally|next|then|after that)[^.,;!?\n]{15,120})',
            'instruction_false_positives': ['i think you should leave', 'should behave', 'their work style'],
            'instruction_imperative': 'always|never|remember|use|keep|avoid|ensure|check|verify|run|test|build|deploy|push|pull|merge|commit|close|open|update|install|configure|set|enable|disable|add|remove|create|delete|start|stop|restart|reload|reset|try|implement|write|read|switch|move|copy|rename|send|reply|respond',
            'instruction': r'\b(?:always|never|must|must not|should(?: not)?(?=\s+(?:you|we|i|one)\s+(?:IMPVERBS))|need(?:s)? to(?: not)?|required to|prefer(?: not)? to|want to(?: avoid| ensure| use| keep))\s+([^.,;!?\n]{10,200})',
            'preference': (
                r'(?:'
                # First person (original) and second person
                r'(?:I|You|you|YOU)(?: |\')?(?:like|love|prefer|hate|dislike|enjoy|use|stick with|switched to|moved to|changed to|want|need|tend to|usually|would rather|don\'t like|don\'t want|not a fan of|am okay with|am comfortable with|am used to|am happy with|am tired of|am sick of|prefer not to|try to avoid|find it easier to|find it better to|find it useful to)'
                r'|'
                # Third-person names with English 3p verbs (family members)
                r'(?:Nathan|Bob|User|Amy|Zander|Zella)\s+(?:likes?|loves?|prefers?|hates?|dislikes?|enjoys?|uses?|wants?|needs?|tends\s+to|switches?\s+to|changes?\s+to|moves?\s+to)'
                r'|'
                # Structural-start verbs (bullet/heading/em-dash clause start)
                r'(?:(?<=^)|(?<=\n)|(?<=\-\s)|(?<=—\s))(?:Prefers|Likes|Loves|Hates|Dislikes|Wants|Needs|Tends to|Enjoys|Uses)'
                r')'
                r'\s+([^.,;!?\n]{10,200})'
            ),
            'event_keywords': ['meeting', 'call', 'scheduled', 'happened', 'occurred', 'plan to', 'will be on', 'due on', 'release', 'deadline', 'launched', 'deployed', 'released', 'published', 'posted', 'started', 'began', 'finished', 'completed', 'ended', 'event', 'conference', 'workshop', 'appointment'],
            'named_months': r'((?:(?<!\w)\d{1,2}(?:st|nd|rd|th)?\s+(?:January|February|March|April|May|June|July|August|September|October|November|December|Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\b(?:(?:,\s*|\s+)\d{4}(?!\w)|(?!,?\s*\d)(?!\w))|(?<!\w)(?:January|February|March|April|May|June|July|August|September|October|November|December|Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\b\s+\d{1,2}(?:st|nd|rd|th)?(?:(?:,\s*|\s+)\d{4}(?!\w)|(?!,?\s*\d)(?!\w))))',
        },
        'de': {
            'negation': r'\b(Ich(?: habe|\'ve)?\s+(?:nie|niemals|nicht)\s+[^.,;!?\n]{15,120})',
            'decision': r'(?:entschied(?: mich|en)?|habe mich entschieden|wechselte zu|umgestellt auf|umgestiegen auf|gewählt habe|ausgesucht|ausgewählt|genommen habe)\s+([^.,;!?\n]{10,120})',
            'entity': r'(?:der|die|das|mein|meine|dein|deine|unser|unsere|Ihr|Ihre)\s+([a-z_]+(?:\s+(?:Tabelle|Modell|Schema|API|Endpunkt|Funktion|Modul|Route|Handler|Tool|Plugin|Script|Konfiguration|Einstellung|Workflow|Pipeline|Prozess|System|Server|Client|Service|Datenbank|Query|Datei|Repo|Branch|PR|Issue|Task|Job)))\s+(?:braucht|benötigt|sollte|könnte|würde|wird|hat|hat|nutzt|verwendet|läuft|bearbeitet|verarbeitet|unterstützt)\s+([^.,;!?\n]{10,80})',
            'sequence': r'((?:zuerst|als erstes|als zweites|als drittes|als viertes|als fünftes|schließlich|als nächstes|dann|danach|daraufhin)[^.,;!?\n]{15,120})',
            'instruction_false_positives': [
                'du solltest gehen',
                'ich denke du solltest',
                'sollte funktionieren',
                'sollte klappen',
                'sollte passen',
                'sollte sich',
            ],
            'instruction_imperative': 'immer|nie|niemals|merke|denk|verwende|nutze|behalte|vermeide|stelle sicher|prüfe|überprüfe|teste|baue|implementiere|schreibe|lösche|installiere|konfiguriere|aktualisiere|erstelle|entferne|starte|stoppe|setze|aktiviere|deaktiviere|füge hinzu|benenne um|sende|antworte',
            'instruction': r'\b(?:immer|nie|niemals|muss|darf nicht|sollte(?: nicht)?(?=\s+(?:du|wir|ich|man|ihr)\s+(?:IMPVERBS))|braucht|benötigt|möchte(?: vermeiden|sicherstellen|nutzen|behalten)|will(?: nicht)?)\s+([^.,;!?\n]{10,200})',
            'preference': r'(?:Ich(?: |\')?(?:mag|liebe|bevorzuge|hasse|mag nicht|nutze|verwende|benutze|bin bei geblieben|habe gewechselt zu|bin umgestiegen auf|bin umgestellt auf|will|möchte|brauche|tendiere zu|normalerweise|würde lieber|finde es einfacher|finde es besser|finde es nützlich|bin zufrieden mit|bin okay mit|bin es leid|versuche zu vermeiden))\s+([^.,;!?\n]{10,200})',
            'event_keywords': ['treffen', 'meeting', 'termin', 'anruf', 'geplant', 'passiert', 'stattgefunden', 'fällig', 'release', 'deadline', 'veröffentlicht', 'deployed', 'gestartet', 'begonnen', 'beendet', 'abgeschlossen', 'konferenz', 'workshop', 'termin'],
            'named_months': r'((?:Januar|Februar|März|April|Mai|Juni|Juli|August|September|Oktober|November|Dezember|Jan|Feb|Mär|Apr|Mai|Jun|Jul|Aug|Sep|Okt|Nov|Dez)\s+\d{1,2}(?:\.)?\s*(?:\d{4})?)',
        },
        'ru': {
            'negation': r'\b((?:Я(?: |\')?(?:никогда|не)|(?:никогда|не)\s+будет)\s+[^.,;!?\n]{6,120})',
            'decision': r'(?:решил|решила|решили|выбрал|выбрала|выбрали|перешёл|перешла|перешли|переключился|переключилась|переключились|переехал|переехала|переехали|поменял|поменяла|поменяли)\s+([^.,;!?\n]{2,120})',
            'entity': r'(?:мой|моя|моё|мои|наш|наша|наше|наши|твой|твоя|твоё|твои|ваш|ваша|ваше|ваши)\s+([a-zA-Zа-яА-Я_]+(?:\s+(?:таблица|модель|схема|API|эндпоинт|функция|модуль|роут|обработчик|тул|плагин|скрипт|конфиг|настройка|воркфлоу|пайплайн|процесс|система|сервер|клиент|сервис|база|данных|запрос|файл|репозиторий|ветка|PR|ишью|таска|джоба|контейнер|образ|проект|релиз|версия))?)\s+(?:нуждается|требует|должен|должна|должны|может|могут|будет|будут|имеет|имеют|использует|используют|работает|работают|обрабатывает|поддерживает|запущен|запущена|настроен|настроена|готов|готова|готовы|запланирован|обновлён|обновлена|опубликован|опубликована|создан|создана)\s+([^.,;!?\n]{3,80})',
            'sequence': r'((?:во-первых|во-вторых|в-третьих|в-четвёртых|в-пятых|наконец|затем|потом|после этого|дальше|сначала)\s*,?\s*[^.,;!?\n]{6,120})',
            'instruction_false_positives': [],
            'instruction_imperative': 'всегда|никогда|помни|запомни|используй|пользуйся|храни|избегай|убедись|проверь|запусти|тестируй|собери|задеплой|сделай пуш|сделай пулл|мёржи|закрой|открой|обнови|установи|настрой|включи|отключи|добавь|удали|создай|удали|запусти|останови|рестартни|перезагрузи|сбрось|попробуй|реализуй|напиши|прочитай|переключи|передвинь|скопируй|переименуй|отправь|ответь',
            'preference': r'(?:(?:Я(?: |\')?(?:люблю|ненавижу|предпочитаю|терпеть не могу|не люблю|не нравится|использую|пользуюсь|остаюсь на|перешёл на|переключился на|хочу|нуждаюсь|обычно|скорее|предпочитаю не|стараюсь избегать|привык|надоело|устал от|доволен|устраивает))|мне\s+(?:нравится|не нравится|проще|удобнее|лень|надоело)|терпеть не могу|надоело|привык|устраивает)\s+([^.,;!?\n]{3,200})',
            'event_keywords': ['встреча', 'созвон', 'запланировано', 'состоялось', 'произошло', 'планирую', 'будет', 'дедлайн', 'релиз', 'запуск', 'деплой', 'опубликовано', 'начал', 'начался', 'закончил', 'завершил', 'событие', 'конференция', 'воркшоп', 'встреча'],
            'named_months': r'((?:(?:января|февраля|марта|апреля|мая|июня|июля|августа|сентября|октября|ноября|декабря|янв|фев|мар|апр|май|июн|июл|авг|сен|окт|ноя|дек)\s+\d{1,2}(?:-го)?,?\s*(?:\d{4})?)|(?:\d{1,2}\s+(?:января|февраля|марта|апреля|мая|июня|июля|августа|сентября|октября|ноября|декабря)(?:\s+\d{4})?))',
            'instruction': r'\b(?:всегда|никогда|должен|не должен|нужно|не нужно|обязательно|нельзя|не забывай|запомни|помни|следует|стоит)\s+([^.,;!?\n]{6,200})',
        },
        'it': {
            'negation': r"\b((?:Non(?: |')?(?:ho|ho mai|mai|non)\s+[^.,;!?\n]{15,120}))",
            'decision': r'(?:ho deciso|mi sono deciso|ho scelto|ho optato|ho cambiato|sono passato|sono passata|ho selezionato|scelto)\s+([^.,;!?\n]{10,120})',
            'entity': r"(?:il|la|i|le|il mio|la mia|i miei|le mie|il tuo|la tua|il nostro|la nostra)\s+([a-z_]+(?:\s+(?:tabella|modello|schema|API|endpoint|funzione|modulo|route|handler|tool|plugin|script|config|impostazione|workflow|pipeline|processo|sistema|server|client|servizio|database|query|file|repo|branch|PR|issue|task|job|progetto)))\s+(?:ha bisogno|richiede|dovrebbe|potrebbe|vorra|ha|hanno|usa|usano|funziona|gestisce|processa|supporta)\s+([^.,;!?\n]{10,80})",
            'sequence': r'((?:primo|prima|secondo|seconda|terzo|terza|quarto|quinta|infine|poi|dopo|dopodiche|successivamente|quindi)[^.,;!?\n]{15,120})',
            'instruction_false_positives': [
                'dovresti andare',
                'penso che dovresti',
                'dovrebbe funzionare',
                'dovrebbe andare',
                'dovrebbe andare bene',
                'dovrebbe essere',
                'dovrebbe bastare',
            ],
            'instruction_imperative': 'sempre|mai|ricorda|usa|tieni|evita|assicurati|controlla|verifica|esegui|testa|costruisci|distribuisci|fai push|fai pull|fai merge|chiudi|apri|aggiorna|installa|configura|imposta|abilita|disabilita|aggiungi|rimuovi|crea|elimina|avvia|ferma|riavvia|resetta|prova|implementa|scrivi|leggi|passa|sposta|copia|rinomina|invia|rispondi',
            'instruction': r'\b(?:sempre|mai|non deve|non devono|dovrebbe(?: non)?(?=\s+(?:tu|voi|noi|io|si)\s+(?:IMPVERBS))|ha bisogno di|deve|devono|preferisci(?: non)?|vuole(?: evitare|assicurarsi|usare|tenere))\s+([^.,;!?\n]{10,200})',
            'preference': r"(?:Io(?: |')?(?:mi piace|amo|preferisco|odio|non mi piace|uso|utilizzo|sono passato a|ho cambiato a|voglio|ho bisogno|tendo a|di solito|preferirei|non mi piace per niente|non voglio|non sono un fan di|mi va bene|mi trovo bene|sono abituato a|sono felice con|sono stanco di|cerco di evitare|trovo piu facile|trovo meglio|trovo utile))\s+([^.,;!?\n]{10,200})",
            'event_keywords': ['riunione', 'chiamata', 'incontro', 'programmato', 'successo', 'accaduto', 'pianifico', 'sara il', 'scadenza', 'rilascio', 'lancio', 'pubblicato', 'iniziato', 'cominciato', 'finito', 'completato', 'evento', 'conferenza', 'workshop', 'appuntamento'],
            'named_months': r'((?:(?:Gennaio|Febbraio|Marzo|Aprile|Maggio|Giugno|Luglio|Agosto|Settembre|Ottobre|Novembre|Dicembre|gen|feb|mar|apr|mag|giu|lug|ago|set|ott|nov|dic)\s+\d{1,2}(?:°)?,?\s*(?:\d{4})?))',
        },
        'es': {
            'negation': r'\b(nunca|jamás|tampoco|ni\s+(?:siquiera|de coña|loc[ao]|de broma|hablar)|no\s+(?:me\s+(?:gusta|convence|interesa|molesta|duele)|lo\s+(?:hag[ao]s|haré|haría)|hace\s+falta|quiero|voy\s+a|sé|sabía|puedo|debo|es\s+(?:para\s+tanto|plan|momento)|tiene\s+sentido|estoy\s+(?:de\s+acuerdo|seguro)|hay\s+(?:derecho|manera|tipo|quien)|teng[ao]\s+(?:ni\s+idea|claro)|pienso|creo|son|era|está|estaba|será|está\s+mal|vamos\s+mal))\s+([^.,;!?¿¡\n]{15,120})',
            'decision': r'(?:decid(?:í|ió|imos|iste|isteis|ieron|o|es|e|en)|opt(?:é|ó|amos|aste|asteis|aron|o|a|an)\s+por|cambi(?:é|ó|amos|aste|asteis|aron|o|a|an)\s+(?:de|a)|eleg(?:í|ió|imos|iste|isteis|ieron|o|es|e|en)|seleccion(?:é|ó|amos|aste|asteis|aron|o|a|an)|me\s+(?:pas|decant|escog)(?:é|ó|amos|o|a|an)\s+(?:a|por)|migr(?:é|ó|amos|aste|asteis|aron|o|a|an)\s+(?:de|a)|actualic(?:é|ó|amos|aste|asteis|aron|o|a|an)\s+(?:de|a)|sustitu(?:í|yó|imos|iste|isteis|yeron|yo|yes|ye|yen)\s+por|elimin(?:é|ó|amos|aste|asteis|aron|o|a|an)|descart(?:é|ó|amos|aste|asteis|aron|o|a|an)|y\s+si\s+[^.,;!?¿¡\n]{10,200}|mejor\s+(?:si|así))\s+([^.,;!?¿¡\n]{10,120})',
            'entity': r'(el|la|mi|tu|su|nuestr[oa]|vuestr[oa]|mis|tus|sus|los|las)\s+(servidor|maquina|vm|contenedor|docker|nodo|clúster|cluster|router|enrutador|gateway|puerta\s+de\s+enlace|switch|ap|punto\s+de\s+acceso|firewall|cortafuegos|vpn|vlan|dns|dhcp|api|endpoint|función|funcio|módulo|modulo|servicio|proceso|script|plugin|tool|skill|base\s+de\s+datos|bd|tabla|query|consulta|log|backup|snapshot|sensor|cámara|camara|luz|interruptor|alarma|estación\s+meteorológica|estacion\s+meteorologica|automatización|automatizacion|puerta|repo|repositorio|rama|branch|pr|issue|tarea|workflow|pipeline|config|configuración|configuracion|ajuste|carpeta|opciones|archivo|fichero|dashboard|interfaz|sistema|actualización|actualizacion|versión|versio|despliegue|deploy|release|entorno)(?:\s+(?:\w+))?\s+(?:necesita|requiere|debería|deberia|podría|podria|puede|tiene\s+que|usa|utiliza|ejecuta|gestiona|maneja|procesa|soporta|funciona\s+con|depende\s+de|contiene|implementa|despliega|actualiza|configura|corre\s+(?:en|sobre)|monitoriza|notifica|está|esta)\s+([^.,;!?¿¡\n]{10,80})',
            'sequence': r'((?:primero|primeramente|en\s+primer\s+lugar|segundo|en\s+segundo\s+lugar|tercero|en\s+tercer\s+lugar|para\s+empezar|yo\s+empezaría\s+por|yo\s+empezaria\s+por|por\s+mi\s+parte|por\s+otro\s+lado|luego|después|despues|a\s+continuación|a\s+continuacion|mientras\s+tanto|al\s+mismo\s+tiempo|finalmente|por\s+último|por\s+ultimo|para\s+terminar|antes\s+de|acto\s+seguido|por\s+una\s+parte|por\s+otra\s+parte|posteriormente)[^.,;!?¿¡\n]{15,120})',
            'instruction_false_positives': [
                'evita perón', 'evita peron',
                'goma de borrar',
                'guarda silencio',
                'busca la paz',
                'no cambies nunca',
                'comprimido efervescente',
                'copia de seguridad',
                'prueba a ver',
                'prueba y error',
                'mira tú por donde', 'mira tu por donde',
                'baja la cabeza',
                'no deberías preocuparte por eso ahora', 'no deberias preocuparte por eso ahora',
                'debería funcionar sin problemas', 'deberia funcionar sin problemas',
                'mejor lo dejamos así', 'mejor lo dejamos asi',
                'habría que verlo primero', 'habria que verlo primero',
                'igual deberías preguntar antes', 'igual deberias preguntar antes',
                'tendrías que probarlo tú mismo', 'tendrias que probarlo tu mismo',
                'puedes hacer lo que quieras',
                'no hace falta que hagas nada',
                'yo que tú lo dejaba correr', 'yo que tu lo dejaba correr',
                'a veces es mejor no tocar nada',
                'nunca he usado', 'nunca he probado', 'nunca he visto',
                'nunca he tenido', 'nunca he hecho', 'nunca he sido',
                'nunca has usado', 'nunca ha usado', 'nunca hemos usado',
                'nunca lo he', 'nunca lo había', 'nunca había',
            ],
            'instruction_imperative': 'siempre|nunca|recuerda|recordad|recuerde|recuerden|haz|haced|haga|hagan|usa|usad|use|usen|mantén|mantened|mantenga|mantengan|evita|evitad|evite|eviten|asegúrate|aseguraos|asegúrese|asegúrense|asegurate|aseguraos|asegurese|asegurense|verifica|verificad|verifique|verifiquen|comprueba|comprobad|compruebe|comprueben|revisa|revisad|revise|revisen|ejecuta|ejecutad|ejecute|ejecuten|prueba|probad|pruebe|prueben|pon|poned|ponga|pongan|configura|configurad|configure|configuren|instala|instalad|instale|instalen|actualiza|actualizad|actualice|actualicen|borra|borrad|borre|borren|guarda|guardad|guarde|guarden|busca|buscad|busque|busquen|despliega|desplegad|despliegue|desplieguen|crea|cread|cree|creen|memoriza|memorizad|memorice|memoricen|graba|grabad|grabe|graben|añade|añadid|añada|añadan|anade|anadid|anada|anadan|cambia|cambiad|cambie|cambien|arregla|arreglad|arregle|arreglen|sube|subid|suba|suban|baja|bajad|baje|bajen|carga|cargad|cargue|carguen|descarga|descargad|descargue|descarguen|comprime|comprimid|comprima|compriman|descomprime|descomprimid|descomprima|descompriman|copia|copiad|copie|copien|mueve|moved|mueva|muevan',
            'instruction': r'\b(?:siempre|nunca|hay\s+que|deb(?:es|éis|e|en|o|emos|éis|en)\s+|tienes\s+que|tenéis\s+que|tiene\s+que|tienen\s+que|es\s+necesario|es\s+importante|es\s+mejor|es\s+aconsejable|asegúrate\s+de|asegurate\s+de|record(?:ad|a|e|en)\s+|no\s+olvid(?:es|éis|e|en|ad)\s+)([^.,;!?¿¡\n]{10,200})',
            'preference': r'(?:(?:yo|a mí|a mi)\s+)?(?:me\s+(?:gusta|encanta|mola|flipa|chifla|va\s+bien|resulta\s+(?:cómodo|comodo|útil|util|fácil|facil|mejor))|no\s+me\s+(?:gusta|mola|interesa|va|conviene)|prefiero|preferiría|preferiria|odian?|odio|detesto|no\s+soporto|me\s+molesta|me\s+duele|no\s+quiero|paso\s+de|estoy\s+(?:harto|cansado)\s+de|estoy\s+acostumbrado\s+a|suelo\s+usar|suelo\s+trabajar|me\s+siento\s+cómodo|comodo\s+con|no\s+soy\s+fan\s+de|he\s+(?:empezado|dejado|comenzado|terminado)\s+(?:a|de)|dejé|deje|descarte|descarté|eliminé|elimine|cambié|cambie|me\s+quedo\s+con|me\s+decanto\s+por|disfruto|me\s+hace\s+feliz|estoy\s+(?:a\s+gusto|probando))\s+([^.,;!?¿¡\n]{10,200})',
            'event_keywords': [
                'reunión', 'reunion', 'llamada', 'cita', 'meeting', 'daily',
                'sprint', 'planning', 'retro', 'review', 'revisión', 'revision',
                'demo', 'demostración', 'demostracion',
                'evento', 'conferencia', 'taller', 'workshop', 'webinar', 'seminario',
                'cumpleaños', 'cumpleanos', 'aniversario', 'festivo', 'vacaciones',
                'programado', 'agendado', 'planeado', 'previsto', 'pendiente',
                'deadline', 'fecha límite', 'fecha tope', 'entrega',
                'lanzamiento', 'release', 'despliegue', 'deploy',
                'publicación', 'publicacion', 'subida',
                'empezó', 'empezo', 'comenzó', 'comenzo', 'inició', 'inicio',
                'arrancó', 'arranco', 'terminó', 'termino', 'finalizó', 'finalizo',
                'acabó', 'acabo', 'completé', 'complete',
                'lanzamos', 'publicamos', 'desplegamos', 'implementamos',
                'tengo una cita', 'tenemos una reunión', 'vamos a vernos',
                'agendé', 'agende', 'ocurrió', 'ocurrio', 'sucedió', 'sucedio',
                'pasó', 'paso',
            ],
            'named_months': r'((?:\d{1,2})\s*de\s*(?:enero|febrero|marzo|abril|mayo|junio|julio|agosto|septiembre|octubre|noviembre|diciembre|ene|feb|mar|abr|may|jun|jul|ago|sep|oct|nov|dic)\s*(?:de\s*(?:\d{4}))?)',
        },
    }

    def extract_and_store_facts(self, content: str, message_idx: int = 0,
                                source_memory_id: Optional[str] = None) -> dict:
        """Extract structured facts from a message and store in facts/timelines/kg tables.
        Uses language-specific regex patterns matching the BEAM benchmark oracles.
        MNEMOSYNE_DISABLE_MEMORIA_EXTRACTION disables this entire MEMORIA writer,
        including the optional MNEMOSYNE_REGEX_KG rules.
        MNEMOSYNE_DISABLE_REGEX_EXTRACTION disables only instructions and preferences.
        Returns dict of counts per fact_type."""
        import re as _re
        counts = {"metric": 0, "date": 0, "version": 0, "entity": 0,
                  "sequence": 0, "timeline": 0, "negation": 0, "decision": 0}
        lang = self.detect_language(content)
        if _env_truthy("MNEMOSYNE_DISABLE_MEMORIA_EXTRACTION"):
            # Preserve the commit boundary before remember() can call the LLM.
            # The normal commit still honors any enclosing deferral scope.
            self.conn.commit()
            return {**counts, "_lang": lang}

        session = self.session_id
        pat = self.MULTILINGUAL_PATTERNS.get(lang, self.MULTILINGUAL_PATTERNS['en'])

        # Metrics: numbers with units — use finditer for position info
        _metric_re_iter = list(_re.finditer(
            r'(\d+(?:[.,]\d+)?)\s*(ms|sec|seconds?|minutes?|hours?|days?|'
            r'weeks?|months?|%|KB|MB|GB|TB|rows?|columns?|roles?|features?|'
            r'bugs?|commits?|cards?|users?|items?|tests?|APIs?|endpoints?|'
            r'sprints?|tickets?)',
            content, _re.IGNORECASE))
        # Transient context keywords — metrics extracted near these are likely noise
        _TRANSIENT_KEYWORDS = (
            'forecast', 'weather', 'temperature', 'rain', 'snow', 'wind',
            'humidity', 'chance', 'regenrisiko', 'zum', 'heute', 'morgen',
            'gestern', 'today', 'tomorrow', 'yesterday', 'week', 'month'
        )
        for m in _metric_re_iter[:10]:
            num = m.group(1)
            unit = m.group(2)
            unit_clean = unit.lower()
            # Strip plural 's' but preserve "ms" (milliseconds)
            if unit_clean.endswith('s') and not unit_clean.endswith('ms'):
                unit_clean = unit_clean[:-1]
            # Extract context words before the metric to build a specific key.
            # "dashboard API response time of 250ms" → "response_time_ms"
            pre_text = content[max(0, m.start()-50):m.start()]
            # Check for transient/forecast context — skip if found
            if any(kw in pre_text.lower() for kw in _TRANSIENT_KEYWORDS):
                continue
            # Strip markdown, backticks, and code formatting from pre_text
            _clean_pre = _re.sub(r'`[^`]*`', ' ', pre_text)  # inline code
            _clean_pre = _re.sub(r'\*\*[^*]+\*\*', ' ', _clean_pre)  # bold
            _clean_pre = _re.sub(r'[*_]{1,2}[^*_\n]+[*_]{1,2}', ' ', _clean_pre)  # italic/bold
            _clean_pre = _re.sub(r'[=<>|&]', ' ', _clean_pre)  # code operators
            ctx_words = [w.strip('.,:;!?()[]"\'`*_') for w in _clean_pre.split()
                         if len(w.strip('.,:;!?()[]"\'`*_')) > 2
                         and w.lower() not in ('the', 'and', 'for', 'was', 'of', 'to', 'a', 'an', 'in', 'on', 'at', 'by', 'is', 'are', 'has', 'had', 'not', 'but', 'or')
                         and not _re.search(r'^(pt-|lg:|pr-|pl-|pb-|px-|py-|mt-|mr-|mb-|ml-|mx-|my-)', w)  # CSS utility classes
                         and not _re.search(r'^[`*\]]', w)  # stray markdown leftovers
                         ][-3:]
            prefix = '_'.join(w.lower() for w in ctx_words) if ctx_words else ''
            key = f"{prefix}_{unit_clean}" if prefix else unit_clean
            # Quality gate: reject garbage keys
            if '`' in key or '**' in key or key.count('**') > 0:
                continue
            if _re.search(r'[*_]{2,}', key):  # stray markdown emphasis
                continue
            # Reject keys that look like code (contain >2 special chars)
            if len(_re.findall(r'[`=<>|]', key)) > 2:
                continue
            # Reject % metrics in code-heavy contexts (more special chars than words)
            if unit_clean == '%':
                _nonalpha = len(_re.findall(r'[^a-zA-Z0-9\s]', _clean_pre))
                _words = len(_clean_pre.split())
                if _words > 0 and _nonalpha / _words > 0.6:
                    continue
            val = f"{num}{unit}"
            # Clean % suffix: use _pct instead of _% for readability
            if unit_clean == '%':
                key = key.replace('_%', '_pct')
                if not key.endswith('_pct'):
                    key = f"{prefix}_pct" if prefix else 'pct'
            self._insert_fact(session, message_idx, 'metric', key, val,
                              self._context_snippet(content, m.start()), 0.65,
                              source_memory_id=source_memory_id)
            counts["metric"] += 1

        # ISO Dates — require event context within 100 chars to avoid
        # file paths, report dates, and passing mentions as timeline entries
        _EVENT_KEYWORDS = pat['event_keywords']
        for m in _re.finditer(r'\b(\d{4}-\d{2}-\d{2})\b', content):
            dt = m.group(1)
            ctx = self._context_snippet(content, m.start(), width=100)
            # Check for event verbs in context (language-aware)
            _ctx_lower = ctx.lower()
            _has_event_context = any(kw in _ctx_lower for kw in _EVENT_KEYWORDS)
            if not _has_event_context:
                # Still store as a fact (date mention), but skip timeline entry
                self._insert_fact(session, message_idx, 'date', 'iso_date', dt, ctx, 0.5, source_memory_id=source_memory_id)
                counts["date"] += 1
            else:
                self._insert_fact(session, message_idx, 'date', 'iso_date', dt, ctx, 0.7, source_memory_id=source_memory_id)
                self._insert_timeline(session, dt, message_idx, ctx[:120], 'iso_date', source_memory_id=source_memory_id)
                counts["date"] += 1
                counts["timeline"] += 1

        # Named dates (e.g. March 29, 2024 — language-aware)
        for m in _re.finditer(pat['named_months'], content, _re.IGNORECASE):
            dt = m.group(1).strip()
            ctx = self._context_snippet(content, m.start())
            self._insert_fact(session, message_idx, 'date', 'named_date', dt, ctx, 0.7, source_memory_id=source_memory_id)
            counts["date"] += 1

        # Version strings — two patterns:
        # Pattern A: "PostgreSQL v14.2", "Docker 27.1.1" (name directly before version)
        for m in _VERSION_STRING_RE.finditer(content):
            name = m.group(1).strip()
            ver = m.group(2)
            key = f"{name.lower().replace(' ', '_')}_version"
            self._insert_fact(session, message_idx, 'version', key, ver,
                              self._context_snippet(content, m.start()), 0.7,
                              source_memory_id=source_memory_id)
            counts["version"] += 1
        # Pattern B: "PostgreSQL version 14.2", "Python version 3.11" (explicit 'version' word)
        _seen_versions = set()  # dedup across patterns
        for m in _re.finditer(r'([A-Z][a-zA-Z]+)\s+version\s+v?(\d+\.\d+(?:\.\d+)?)', content, _re.IGNORECASE):
            name = m.group(1).strip()
            ver = m.group(2)
            # Skip common verbs/prefixes that get caught as name prefixes
            if name.lower() in ('running', 'using', 'installed', 'upgraded', 'currently'):
                continue
            key = f"{name.lower().replace(' ', '_')}_version"
            if ver not in _seen_versions:
                _seen_versions.add(ver)
                self._insert_fact(session, message_idx, 'version', key, ver,
                                  self._context_snippet(content, m.start()), 0.7,
                                  source_memory_id=source_memory_id)
                counts["version"] += 1

        # KG regex prototype (BEAM benchmark-oracle writer): these three
        # branches hardcode (subject='user', predicate∈{negation,decision,
        # requires}, confidence∈{0.75,0.65}) rows whose objects end at raw
        # Python slices — the sole source of the junk previously found in
        # memoria_kg. Opt-in only via MNEMOSYNE_REGEX_KG (env-only; not a
        # config.yaml key); default OFF via _env_truthy.
        # The real KG path is the LLM extraction wired through
        # _extract_and_store_facts -> _store_kg_triples.
        _regex_kg_enabled = _env_truthy("MNEMOSYNE_REGEX_KG")
        if _regex_kg_enabled:
            # Negations (critical for CR) — language-aware
            for m in _re.finditer(pat['negation'], content, _re.IGNORECASE):
                neg_text = m.group(1).strip()
                # Language-aware split for "never"/"nie" vs "not"/"nicht"
                neg_lower = neg_text.lower()
                if lang == 'de':
                    split_words = ['nie', 'niemals', 'nicht']
                else:
                    split_words = ['never', 'not']
                obj = neg_text
                for sw in split_words:
                    if sw in neg_lower:
                        parts = neg_text.split(sw, 1)
                        if len(parts) > 1:
                            obj = parts[-1].strip()
                            break
                self._insert_kg(session, 'user', 'negation', obj[:80], message_idx, 0.75, source_memory_id=source_memory_id)
                counts["negation"] += 1

            # Decisions — language-aware
            for m in _re.finditer(pat['decision'], content, _re.IGNORECASE):
                decision = m.group(1).strip()
                self._insert_kg(session, 'user', 'decision', decision, message_idx, 0.65, source_memory_id=source_memory_id)
                counts["decision"] += 1

            # Entity-action pairs (MR support) — language-aware
            for m in _re.finditer(pat['entity'], content, _re.IGNORECASE):
                entity = m.group(1).strip()
                action = m.group(2).strip()
                self._insert_kg(session, entity, 'requires', action, message_idx, 0.65, source_memory_id=source_memory_id)
                counts["decision"] += 1

        # Sequence markers (EO support) — language-aware
        for m in _re.finditer(pat['sequence'], content, _re.IGNORECASE):
            seq = m.group(1).strip()
            first_word = seq.split()[0].lower()
            self._insert_fact(session, message_idx, 'sequence', first_word, seq[:120],
                              self._context_snippet(content, m.start()), 0.6,
                              source_memory_id=source_memory_id)
            counts["sequence"] += 1

        if not _env_truthy("MNEMOSYNE_DISABLE_REGEX_EXTRACTION"):
            sentences = _sentence_ends(content) if lang in ("en", "de") else None

            # Instructions (IF support): language-aware
            _INSTRUCTION_FALSE_POSITIVES = pat['instruction_false_positives']
            _INSTR_IMPERATIVE_VERBS = pat['instruction_imperative']
            instr_pattern = _re.compile(
                pat['instruction'].replace('IMPVERBS', _INSTR_IMPERATIVE_VERBS), _re.IGNORECASE
            )
            instruction_matches = (
                _english_instruction_matches(instr_pattern, content)
                if lang == "en" else instr_pattern.finditer(content)
            )
            for m in instruction_matches:
                instr = m.group(0).strip()
                topic = m.group(1).strip()[:60]
                if sentences and _is_in_question(content, m.start(), sentences, lang):
                    continue
                # Skip known false positives
                _instr_lower = instr.lower()
                if any(fp in _instr_lower for fp in _INSTRUCTION_FALSE_POSITIVES):
                    continue
                # Skip bare "should"/"sollte"/"dovrebbe"/"dovresti" questions not directed at anyone
                if _re.match(r'^(?:should|sollte|dovrebbe|dovresti)\s+(?:i|we|it|they|he|she|the|ich|wir|es|man|der|die|das|io|noi|lui|lei|loro)\b', instr, _re.IGNORECASE):
                    continue
                self.conn.execute(
                    "INSERT INTO memoria_instructions (session_id, message_idx, instruction, topic, context_snippet, source_memory_id) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (session, message_idx, instr[:200], topic, self._context_snippet(content, m.start()), source_memory_id))
                counts["instruction"] = counts.get("instruction", 0) + 1

            # Preferences (PF support): evolving user tastes — language-aware
            pref_pattern = _re.compile(pat['preference'], _re.IGNORECASE)
            preference_matches = (
                _english_preference_matches(pref_pattern, content)
                if lang == "en" else pref_pattern.finditer(content)
            )
            for m in preference_matches:
                if sentences and _is_in_question(content, m.start(), sentences, lang):
                    continue
                pref = m.group(0).strip()
                topic = m.group(1).strip()[:60]
                # Extract a clean topic key from the preference for dedup
                _topic_key = ' '.join(
                    w for w in _re.findall(r'[a-zA-Z]{4,}', topic)
                    if w.lower() not in _FACT_MATCH_STOPWORDS
                )[:30] or topic[:20]
                # Check for evolution: did this topic already have a preference?
                existing = self.conn.execute(
                    "SELECT preference, topic FROM memoria_preferences "
                    "WHERE session_id = ? AND (topic LIKE ? OR preference LIKE ?) "
                    "ORDER BY message_idx DESC LIMIT 1",
                    (session, f'%{_topic_key}%', f'%{_topic_key}%')
                ).fetchone()
                evolution = None
                if existing:
                    evolution = f"was: {existing[0][:120]}"
                snippet = self._context_snippet(content, m.start())
                # Keep the speaker marker when the context window cuts it off.
                if content.startswith('[ASSISTANT]') and not snippet.startswith('[ASSISTANT]'):
                    snippet = '[ASSISTANT] ' + snippet
                self.conn.execute(
                    "INSERT INTO memoria_preferences (session_id, message_idx, preference, topic, evolution, context_snippet, source_memory_id) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (session, message_idx, pref[:200], topic, evolution, snippet, source_memory_id))
                counts["preference"] = counts.get("preference", 0) + 1

        self.conn.commit()
        counts["_lang"] = lang  # Tag extraction with detected language
        return counts

    def _insert_fact(self, session: str, msg_idx: int, ftype: str,
                     key: str, value: str, ctx: str, importance: float,
                     source_memory_id: Optional[str] = None):
        # Dates all share generic keys (e.g. "named_date", "iso_date").
        # Versioning would create false evolution chains when different
        # events happen on different dates. Skip versioning for dates.
        if ftype == 'date':
            self.conn.execute(
                "INSERT INTO memoria_facts (session_id, message_idx, fact_type, key, value, "
                "context_snippet, importance, valid_from_msg_idx, source_memory_id) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (session, msg_idx, ftype, key, value, ctx, importance, msg_idx, source_memory_id))
            return

        # Check if this key already has a fact with a different value
        existing = self.conn.execute(
            "SELECT id, value FROM memoria_facts "
            "WHERE session_id = ? AND key = ? AND fact_type = ? AND valid_to_msg_idx IS NULL "
            "ORDER BY version_id DESC LIMIT 1",
            (session, key, ftype)
        ).fetchone()
        if existing and existing[1] != value:
            # Mark old row as replaced
            self.conn.execute(
                "UPDATE memoria_facts SET valid_to_msg_idx = ?, previous_value = value "
                "WHERE id = ?",
                (msg_idx, existing[0])
            )
            # Insert new version with previous_value pointer
            prev_version = self.conn.execute(
                "SELECT version_id FROM memoria_facts WHERE id = ?",
                (existing[0],)
            ).fetchone()
            new_version = (prev_version[0] + 1) if prev_version else 1
            self.conn.execute(
                "INSERT INTO memoria_facts (session_id, message_idx, fact_type, key, value, "
                "context_snippet, importance, version_id, previous_value, updated_msg_idx, "
                "valid_from_msg_idx, source_memory_id) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (session, msg_idx, ftype, key, value, ctx, importance,
                 new_version, existing[1], msg_idx, msg_idx, source_memory_id))
        else:
            self.conn.execute(
                "INSERT INTO memoria_facts (session_id, message_idx, fact_type, key, value, "
                "context_snippet, importance, valid_from_msg_idx, source_memory_id) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (session, msg_idx, ftype, key, value, ctx, importance, msg_idx, source_memory_id))

    def _insert_timeline(self, session: str, date: str, msg_idx: int,
                         desc: str, source: str = 'extraction',
                         source_memory_id: Optional[str] = None):
        self.conn.execute(
            "INSERT INTO memoria_timelines (session_id, date, message_idx, description, source, source_memory_id) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (session, date, msg_idx, desc, source, source_memory_id))

    def _insert_kg(self, session: str, subject: str, predicate: str,
                   obj: str, msg_idx: int, confidence: float = 0.7,
                   source_memory_id: Optional[str] = None):
        self.conn.execute(
            "INSERT INTO memoria_kg (session_id, subject, predicate, object, message_idx, confidence, source_memory_id) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (session, subject, predicate, obj, msg_idx, confidence, source_memory_id))

    @staticmethod
    def _context_snippet(content: str, pos: int, width: int = 60) -> str:
        """Extract surrounding context around a position in content."""
        start = max(0, pos - width)
        end = min(len(content), pos + width)
        snippet = content[start:end].strip()
        if start > 0:
            snippet = f"...{snippet}"
        if end < len(content):
            snippet = f"{snippet}..."
        return snippet[:200]

    @staticmethod
    def _normalize_spanish_accent(text: str) -> str:
        """Strip Spanish diacritics so 'configuración' matches 'configuracion'."""
        _accent_map = {
            'á': 'a', 'é': 'e', 'í': 'i', 'ó': 'o', 'ú': 'u',
            'Á': 'A', 'É': 'E', 'Í': 'I', 'Ó': 'O', 'Ú': 'U',
            'ü': 'u', 'Ü': 'U', 'ñ': 'n', 'Ñ': 'N',
        }
        return ''.join(_accent_map.get(c, c) for c in text)

    # ------------------------------------------------------------------
    # MEMORIA: Structured Fact Retrieval (Phase 2)
    # ------------------------------------------------------------------
    def _derived_source_is_alive(self, source_id: Optional[str]) -> bool:
        """True when a derived row's source memory still exists.

        Rows extracted before the 4.0 deletion cascade, or preserved by an
        import, can point at a memory that no longer exists. Derived retrieval
        must not surface forgotten content. Only the generated id shape is
        checked: a legacy ``source_msg_id`` can be a message index.
        """
        source = str(source_id or "").strip()
        if not _MEMORY_ID_RE.match(source):
            return True
        return self._memory_has_surviving_parent(self.conn, source)

    def memoria_retrieve(self, query: str, ability: str = None, top_k: int = 10) -> dict:
        """Route a query to the appropriate MEMORIA specialist table.
        Returns dict with keys: context (str), facts (list), source (str).
        Falls back to {'context': '', 'facts': [], 'source': 'fallback'} when empty."""
        result = {"context": "", "facts": [], "source": "fallback"}

        # Determine ability from query if not provided
        if not ability:
            ability = self._classify_ability(query)

        if ability in ('IE', 'KU'):
            result = self._memoria_fact_retrieve(query, top_k)
        elif ability == 'TR':
            result = self._memoria_timeline_retrieve(query, top_k)
        elif ability == 'CR':
            result = self._memoria_negation_retrieve(query, top_k)
        elif ability == 'MR':
            result = self._memoria_entity_retrieve(query, top_k)
        elif ability == 'EO':
            result = self._memoria_chrono_retrieve(query, top_k)
        elif ability == 'IF':
            result = self._memoria_instruction_retrieve(query, top_k)
        elif ability == 'PF':
            result = self._memoria_preference_retrieve(query, top_k)
        else:
            return result

        facts = result.get("facts") or []
        if facts:
            result["facts"] = [
                fact for fact in facts
                if self._derived_source_is_alive(fact.get("source_memory_id"))
            ]
        return result

    _MEMORIA_RELEVANCE_MIN = 0.35

    def _retrieve_gated_memoria(
        self,
        query: str,
        lexical_query: Optional[_LexicalQuery] = None,
        *,
        top_k: int = 3,
    ) -> Optional[Tuple[Dict, str, float]]:
        """Run ``memoria_retrieve`` and admit the supplement only when its
        context clears the shared lexical relevance floor.

        MEMORIA facts are regex-derived and can match on generic dates,
        sequences, or unit hints alone, so both linear and polyphonic recall
        gate them through the same lexical overlap check before ranking.
        """
        memoria_result = self.memoria_retrieve(query, top_k=top_k)
        if not memoria_result:
            return None
        source = memoria_result.get("source")
        if not source or source == "fallback":
            return None
        ctx = memoria_result.get("context", "")
        if not ctx:
            return None
        if lexical_query is None:
            query_lower = query.lower()
            lexical_query = _prepare_lexical_query(
                _recall_tokens(query_lower), query_lower
            )
        relevance = _lexical_relevance_for_query(lexical_query, ctx)
        if relevance < self._MEMORIA_RELEVANCE_MIN:
            return None
        return memoria_result, ctx, relevance

    @staticmethod
    def _classify_ability(query: str) -> str:
        """Classify a question into BEAM ability based on keywords.
        Returns ability string or empty for unclassified."""
        q = query.lower()

        # Temporal reasoning
        if any(w in q for w in ['how many days', 'how many weeks', 'how many months',
                                'how long', 'how much time', 'what date', 'what day',
                                'when did', 'when does', 'what is the deadline',
                                'how many years', 'between which dates',
                                'timeline', 'how far apart']):
            return 'TR'

        # Event ordering
        if any(w in q for w in ['list the order', 'walk me through', 'order in which',
                                'chronological', 'in what order', 'sequence of events']):
            return 'EO'

        # Contradiction
        if any(w in q for w in ['have i', 'did i', 'am i', 'has this',
                                'contradict', 'contradiction', 'conflict']):
            return 'CR'

        # Information extraction / knowledge update (factual)
        if any(w in q for w in ['how many', 'what is the', 'what are the',
                                'what was the', 'what were the', 'what was my',
                                'when does', 'what is', 'what was',
                                'what version', 'which version',
                                'when was', 'when were',
                                'how much', 'how big', 'how large', 'how fast']):
            if not any(w in q for w in ['how many days', 'how many weeks',
                                        'how many months', 'how many years',
                                        'how far apart']):  # not TR
                return 'IE'

        # Preference (PF): user-asking-about-own-tastes questions.
        # Placed after IE so count-style queries ("how many things do I need")
        # still route to IE. Placed before Abstention/MR/catch-all because
        # preference queries are specific. Without this branch, the read
        # path never reaches _memoria_preference_retrieve — the PF return in
        # the ability dispatcher (line ~3803) was dead code.
        if any(w in q for w in [
            'my preference', 'my preferences',
            'what do i like', 'what do i prefer', 'what do i hate',
            'what do i dislike', 'what do i love', 'what do i want',
            'what do i need', 'what do i tend',
            'do i like', 'do i prefer', 'do i hate', 'do i dislike',
            'do i love', 'do i want', 'do i need',
            'my favorite', 'my favourite', 'my fav',
            'things i like', 'things i love', 'things i hate',
            'things i dislike', 'things i prefer', 'things i tend',
            'things i don', 'things i avoid',
            'what i like', 'what i love', 'what i hate',
            'what i dislike', 'what i prefer', 'what i tend',
            'what i don', 'what i avoid',
            'preferences',
        ]):
            return 'PF'

        # Abstention
        if any(w in q for w in ['tell me about my background', 'previous development',
                                'work experience', 'personal background']):
            return 'ABS'

        # Multi-hop
        if any(w in q for w in ['across my', 'across all', 'in my project',
                                'in my sessions', 'across sessions']):
            return 'MR'

        # Catch-all: any question starting with a wh-word that wasn't caught
        # by a more specific ability (TR/EO/CR) defaults to IE.
        if q.startswith(('what ', 'when ', 'where ', 'which ', 'who ', 'how ')):
            return 'IE'

        return ''

    def _memoria_fact_retrieve(self, query: str, top_k: int = 10) -> dict:
        """Query memoria_facts table for exact metric/version/entity matches.
        Uses multi-pass strategy:
          Pass 1: numbers from query → search fact values
          Pass 2: capitalized terms → search keys + values
          Pass 3: synonym map (latency→ms, version→version, etc.) → search by type+unit
          Pass 4: context_snippet fallback → search raw surrounding text
        Returns {'context': str, 'facts': list, 'source': str} or fallback."""
        import re as _re
        facts = []
        seen = set()
        cursor = self.conn
        q_lower = query.lower()

        # -- Pass 1: Numbers in query → find matching fact values --
        numbers = _re.findall(r'\b(\d+)\b', query)
        for num in numbers[:3]:
            rows = cursor.execute(
                "SELECT fact_type, key, value, context_snippet, previous_value, updated_msg_idx, version_id, source_memory_id FROM memoria_facts "
                "WHERE value LIKE ? AND session_id = ? LIMIT ?",
                (f'%{num}%', self.session_id, top_k)
            ).fetchall()
            for row in rows:
                fk = (row[1], row[2])
                if fk not in seen:
                    seen.add(fk)
                    facts.append(dict(zip(['type', 'key', 'value', 'context', 'previous_value', 'updated_msg_idx', 'version_id', 'source_memory_id'], row)))

        # -- Pass 2: Capitalized/key terms in query → search key + value --
        terms = _re.findall(r'\b[A-Z][a-z]+(?:[-][A-Z][a-z]+)*\b', query)
        stop_words = {'Have', 'Did', 'Do', 'Can', 'Will', 'Would', 'Should', 'What',
                      'When', 'Where', 'Which', 'Who', 'How', 'Why', 'Is', 'Are',
                      'Was', 'Were', 'The', 'A', 'An', 'This', 'That', 'My', 'Me',
                      'I', 'You', 'How', 'Many', 'Much'}
        terms = [t for t in terms if t not in stop_words]
        for term in terms[:5]:
            rows = cursor.execute(
                "SELECT fact_type, key, value, context_snippet, previous_value, updated_msg_idx, version_id, source_memory_id FROM memoria_facts "
                "WHERE (key LIKE ? OR value LIKE ?) AND session_id = ? LIMIT ?",
                (f'%{term}%', f'%{term}%', self.session_id, top_k)
            ).fetchall()
            for row in rows:
                fk = (row[1], row[2])
                if fk not in seen:
                    seen.add(fk)
                    facts.append(dict(zip(['type', 'key', 'value', 'context', 'previous_value', 'updated_msg_idx', 'version_id', 'source_memory_id'], row)))

        # -- Pass 3: Synonym/keyword mapping --
        # Maps common question words to (fact_type, [unit_hints]).
        # unit_hints=None means return all facts of that type.
        _SYNONYM_MAP = [
            ('version', 'version', None),
            ('latency', 'metric', ['ms']),
            ('speed', 'metric', ['ms']),
            ('response time', 'metric', ['ms']),
            ('how many', 'metric', None),
            ('how much', 'metric', None),
            ('what date', 'date', None),
            ('what day', 'date', None),
            ('deployed', 'date', None),
            ('deploy', 'date', None),
            ('released', 'date', None),
            ('release', 'date', None),
            ('launched', 'date', None),
        ]
        if not facts:
            for phrase, ftype, unit_hints in _SYNONYM_MAP:
                if phrase in q_lower:
                    if unit_hints:
                        for unit in unit_hints:
                            rows = cursor.execute(
                                "SELECT fact_type, key, value, context_snippet, previous_value, updated_msg_idx, version_id, source_memory_id FROM memoria_facts "
                                "WHERE fact_type = ? AND key LIKE ? AND session_id = ? LIMIT ?",
                                (ftype, f'%{unit}%', self.session_id, top_k)
                            ).fetchall()
                    else:
                        rows = cursor.execute(
                            "SELECT fact_type, key, value, context_snippet, previous_value, updated_msg_idx, version_id, source_memory_id FROM memoria_facts "
                            "WHERE fact_type = ? AND session_id = ? LIMIT ?",
                            (ftype, self.session_id, top_k)
                        ).fetchall()
                    for row in rows:
                        fk = (row[1], row[2])
                        if fk not in seen:
                            seen.add(fk)
                            facts.append(dict(zip(['type', 'key', 'value', 'context', 'previous_value', 'updated_msg_idx', 'version_id', 'source_memory_id'], row)))
                    if facts:
                        break

        # -- Pass 4: context_snippet fallback --
        # Search the original surrounding text for meaningful query words.
        # Catches "What is the latency?" where "latency" is in the snippet
        # but not in the structured key/value fields.
        if not facts:
            q_stop = {'what', 'when', 'where', 'which', 'who', 'how', 'why',
                      'is', 'are', 'was', 'were', 'do', 'does', 'did',
                      'can', 'will', 'would', 'should', 'could', 'may',
                      'the', 'a', 'an', 'in', 'on', 'at', 'to', 'for',
                      'of', 'with', 'my', 'me', 'i', 'you', 'it', 'its',
                      'this', 'that', 'these', 'those', 'tell', 'list',
                      'describe', 'explain', 'walk', 'me', 'through'}
            q_words = [w for w in _re.findall(r'\b[a-zA-Z]{3,}\b', q_lower)
                       if w not in q_stop]
            for word in q_words[:5]:
                rows = cursor.execute(
                    "SELECT fact_type, key, value, context_snippet, previous_value, updated_msg_idx, version_id, source_memory_id FROM memoria_facts "
                    "WHERE context_snippet LIKE ? AND session_id = ? LIMIT ?",
                    (f'%{word}%', self.session_id, top_k)
                ).fetchall()
                for row in rows:
                    fk = (row[1], row[2])
                    if fk not in seen:
                        seen.add(fk)
                        facts.append(dict(zip(['type', 'key', 'value', 'context', 'previous_value', 'updated_msg_idx', 'version_id', 'source_memory_id'], row)))
                if facts:
                    break

        if facts:
            # Group by key, keep only the latest (highest version_id) per key.
            # Multiple versions of the same key confuse the LLM: it sees
            # contradictory values without knowing which is current.
            from collections import defaultdict
            by_key: dict = defaultdict(list)
            for f in facts:
                by_key[f['key']].append(f)
            latest: list = []
            for key, versions in by_key.items():
                versions.sort(key=lambda x: x.get('version_id', 0), reverse=True)
                newest = versions[0]
                if len(versions) > 1:
                    # Build a compact evolution chain
                    prevs = [v['value'] for v in versions[1:]]
                    newest['evolution'] = ' -> '.join(reversed(prevs)) + f" -> {newest['value']}"
                latest.append(newest)
            # Sort by version_id descending so recently-updated facts are prominent
            latest.sort(key=lambda x: x.get('version_id', 0), reverse=True)

            ctx_lines = []
            for f in latest[:top_k]:
                line = f"[Fact {f['type']}] {f['key']}: {f['value']}"
                if f.get('evolution'):
                    line += f" (evolved: {f['evolution']})"
                elif f.get('previous_value') and f.get('version_id', 0) > 0:
                    line += f" (was: {f['previous_value']}, updated at msg_idx {f.get('updated_msg_idx', '?')})"
                ctx_lines.append(line)
            return {
                "context": "\n".join(ctx_lines),
                "facts": latest[:top_k],
                "source": "memoria_facts",
                "source_memory_ids": [
                    f["source_memory_id"] for f in latest[:top_k]
                    if f.get("source_memory_id")
                ],
            }
        return {"context": "", "facts": [], "source": "fallback"}

    def _memoria_timeline_retrieve(self, query: str, top_k: int = 10) -> dict:
        """Query memoria_timelines for chronological events matching query terms."""
        import re as _re
        cursor = self.conn

        # Extract dates from query
        date_terms = _re.findall(r'\b(\d{4}-\d{2}-\d{2})\b', query)
        month_names = ['january', 'february', 'march', 'april', 'may', 'june',
                       'july', 'august', 'september', 'october', 'november', 'december']
        months_in_query = [m for m in month_names if m in query.lower()]

        if date_terms:
            rows = cursor.execute(
                "SELECT date, description, message_idx FROM memoria_timelines "
                "WHERE date LIKE ? AND session_id = ? ORDER BY date LIMIT ?",
                (f'%{date_terms[0]}%', self.session_id, top_k)
            ).fetchall()
        elif months_in_query:
            month = months_in_query[0][:3]
            rows = cursor.execute(
                "SELECT date, description, message_idx FROM memoria_timelines "
                "WHERE date LIKE ? AND session_id = ? ORDER BY date LIMIT ?",
                (f'{month}%', self.session_id, top_k)
            ).fetchall()
        else:
            # Recent timeline events
            rows = cursor.execute(
                "SELECT date, description, message_idx FROM memoria_timelines "
                "WHERE session_id = ? ORDER BY date DESC LIMIT ?",
                (self.session_id, top_k)
            ).fetchall()

        if rows:
            facts = [dict(zip(['date', 'description', 'msg_idx'], r)) for r in rows]
            ctx_lines = [f"[{r[0]}] {r[1][:120]}" for r in rows]
            return {"context": "\n".join(ctx_lines), "facts": facts, "source": "memoria_timelines"}
        return {"context": "", "facts": [], "source": "fallback"}

    def _memoria_negation_retrieve(self, query: str, top_k: int = 10) -> dict:
        """Query memoria_kg for negation predicates matching query terms."""
        import re as _re
        cursor = self.conn

        terms = _re.findall(r'\b[A-Z][a-z]+\b', query)
        stop_words = {'Have', 'Did', 'Do', 'Can', 'Will', 'Would', 'Should'}
        terms = [t for t in terms if len(t) > 3 and t not in stop_words]

        if not terms:
            terms = [w for w in query.split() if len(w) > 3][:3]

        for term in terms:
            rows = cursor.execute(
                "SELECT subject, object, message_idx FROM memoria_kg "
                "WHERE predicate='negation' AND (subject LIKE ? OR object LIKE ?) "
                "AND session_id = ? LIMIT ?",
                (f'%{term}%', f'%{term}%', self.session_id, top_k)
            ).fetchall()
            if rows:
                facts = [dict(zip(['subject', 'object', 'msg_idx'], r)) for r in rows]
                ctx_lines = [f"[Negation] user said never/not: {r[1]}" for r in rows]
                return {"context": "\n".join(ctx_lines), "facts": facts, "source": "memoria_kg_negation"}

        return {"context": "", "facts": [], "source": "fallback"}

    def _memoria_entity_retrieve(self, query: str, top_k: int = 10) -> dict:
        """Query memoria_kg for entity-action pairs (predicates: requires, decision)."""
        import re as _re
        cursor = self.conn

        terms = _re.findall(r'\b[A-Z][a-z]+\b', query)
        stop_words = {'Have', 'Did', 'Do', 'Can', 'Will', 'Would', 'Should',
                      'What', 'When', 'Where', 'Which', 'Who', 'How', 'Why'}
        entities = [t.lower() for t in terms if t not in stop_words and len(t) > 3]

        rows = []
        if entities:
            for entity in entities[:3]:
                rows = cursor.execute(
                    "SELECT subject, predicate, object, message_idx FROM memoria_kg "
                    "WHERE (subject LIKE ? OR object LIKE ?) AND session_id = ? LIMIT ?",
                    (f'%{entity}%', f'%{entity}%', self.session_id, top_k)
                ).fetchall()
                if rows:
                    break

        if not rows:
            rows = cursor.execute(
                "SELECT subject, predicate, object, message_idx FROM memoria_kg "
                "WHERE session_id = ? ORDER BY message_idx LIMIT ?",
                (self.session_id, top_k)
            ).fetchall()

        if rows:
            facts = [dict(zip(['subject', 'predicate', 'object', 'msg_idx'], r)) for r in rows]
            ctx_lines = [f"[{r[1]}] {r[0]} -> {r[2]}" for r in rows]
            return {"context": "\n".join(ctx_lines), "facts": facts, "source": "memoria_kg"}
        return {"context": "", "facts": [], "source": "fallback"}

    def _memoria_chrono_retrieve(self, query: str, top_k: int = 10) -> dict:
        """Query memoria_facts for sequence markers, ordered by message_idx."""
        cursor = self.conn
        rows = cursor.execute(
            "SELECT value, message_idx FROM memoria_facts "
            "WHERE fact_type='sequence' AND session_id = ? "
            "ORDER BY message_idx ASC LIMIT ?",
            (self.session_id, top_k)
        ).fetchall()
        if rows:
            facts = [dict(zip(['sequence', 'msg_idx'], r)) for r in rows]
            ctx_lines = [f"[{i+1}] {r[0]}" for i, r in enumerate(rows)]
            return {"context": "\n".join(ctx_lines), "facts": facts, "source": "memoria_sequences"}
        return {"context": "", "facts": [], "source": "fallback"}

    def _memoria_instruction_retrieve(self, query: str, top_k: int = 10) -> dict:
        """Query memoria_instructions for user constraints matching query terms."""
        import re as _re
        cursor = self.conn
        q_lower = query.lower()

        # Extract topic words from query
        stop_words = {'what', 'when', 'where', 'which', 'who', 'how', 'why',
                      'is', 'are', 'was', 'were', 'do', 'does', 'did',
                      'can', 'will', 'would', 'should', 'could', 'may',
                      'the', 'a', 'an', 'in', 'on', 'at', 'to', 'for',
                      'of', 'with', 'my', 'me', 'i', 'you', 'it', 'its',
                      'this', 'that', 'these', 'those', 'tell', 'list',
                      'describe', 'explain', 'have', 'has', 'had', 'am'}
        q_words = [w for w in _re.findall(r'\b[a-zA-Z]{3,}\b', q_lower)
                   if w not in stop_words]

        rows = []
        if q_words:
            for word in q_words[:5]:
                rows = cursor.execute(
                    "SELECT instruction, topic, message_idx, context_snippet FROM memoria_instructions "
                    "WHERE (instruction LIKE ? OR topic LIKE ?) AND session_id = ? AND active = 1 LIMIT ?",
                    (f'%{word}%', f'%{word}%', self.session_id, top_k)
                ).fetchall()
                if rows:
                    break

        if not rows:
            # Fallback: return all active instructions
            rows = cursor.execute(
                "SELECT instruction, topic, message_idx, context_snippet FROM memoria_instructions "
                "WHERE session_id = ? AND active = 1 ORDER BY message_idx DESC LIMIT ?",
                (self.session_id, top_k)
            ).fetchall()

        if rows:
            facts = [dict(zip(['instruction', 'topic', 'msg_idx', 'context'], r)) for r in rows]
            ctx_lines = [f"[Instruction] {r[0][:120]}" for r in rows]
            return {"context": "\n".join(ctx_lines), "facts": facts, "source": "memoria_instructions"}
        return {"context": "", "facts": [], "source": "fallback"}

    def _memoria_preference_retrieve(self, query: str, top_k: int = 10) -> dict:
        """Query memoria_preferences for evolving user tastes matching query terms."""
        import re as _re
        cursor = self.conn
        q_lower = query.lower()

        stop_words = {'what', 'when', 'where', 'which', 'who', 'how', 'why',
                      'is', 'are', 'was', 'were', 'do', 'does', 'did',
                      'can', 'will', 'would', 'should', 'could', 'may',
                      'the', 'a', 'an', 'in', 'on', 'at', 'to', 'for',
                      'of', 'with', 'my', 'me', 'i', 'you', 'it', 'its',
                      'this', 'that', 'these', 'those', 'tell', 'list',
                      'describe', 'explain', 'have', 'has', 'had', 'am'}
        q_words = [w for w in _re.findall(r'\b[a-zA-Z]{3,}\b', q_lower)
                   if w not in stop_words]

        rows = []
        if q_words:
            for word in q_words[:5]:
                rows = cursor.execute(
                    "SELECT preference, topic, message_idx, evolution, context_snippet, source_memory_id FROM memoria_preferences "
                    "WHERE (preference LIKE ? OR topic LIKE ?) AND session_id = ? LIMIT ?",
                    (f'%{word}%', f'%{word}%', self.session_id, top_k)
                ).fetchall()
                if rows:
                    break

        if not rows:
            # Fallback: return all preferences
            rows = cursor.execute(
                "SELECT preference, topic, message_idx, evolution, context_snippet, source_memory_id FROM memoria_preferences "
                "WHERE session_id = ? ORDER BY message_idx DESC LIMIT ?",
                (self.session_id, top_k)
            ).fetchall()

        # A search for "like" can miss a later "hate". Keep the original
        # ranking, but refresh each direct taste from the same session.
        taste = _re.compile(r"I (?:like|love|enjoy|hate|dislike|don't like)\s+(.+)", _re.I)

        def taste_key(row):
            # Topics can be truncated or shared with other speakers.
            pref = row[0] or ""
            match = taste.fullmatch(pref)
            return match[1].casefold() if match else None

        wanted = {key for row in rows if row[1] and (key := taste_key(row))}
        if wanted:
            # Include the Unicode bucket even for ASCII queries (STRASSE / Straße).
            topics = {key[:60] for key in wanted} | {""}
            placeholders = ",".join("?" for _ in topics)
            # The copied 'was' note has no source ID to check after a deletion.
            candidates = cursor.execute(
                "SELECT preference, topic, message_idx, NULL AS evolution, context_snippet, source_memory_id, "
                "COALESCE(w.timestamp, e.timestamp), COALESCE(w.content, e.content), "
                "COALESCE(w.valid_until, e.valid_until) "
                "FROM memoria_preferences p "
                "LEFT JOIN working_memory w ON w.id = p.source_memory_id "
                "LEFT JOIN episodic_memory e ON w.id IS NULL AND e.id = p.source_memory_id "
                f"WHERE p.session_id = ? AND {_PREF_TOPIC_KEY} IN ({placeholders}) "
                "AND w.superseded_by IS NULL AND e.superseded_by IS NULL "
                "ORDER BY source_memory_id IS NULL, message_idx DESC, p.id DESC", (self.session_id, *topics)
            )
            # Indexed messages and remembered sources have different clocks.
            # Extraction order can change during replay or concurrent writes.
            indexed, remembered = {}, {}
            now_iso = datetime.now(timezone.utc).isoformat()
            for candidate in candidates:
                # Linked sources come first. Once all indexed matches are known,
                # older indexed rows cannot change the result.
                if len(indexed) == len(wanted):
                    break
                key = taste_key(candidate)
                if not key or (candidate[4] or '').startswith('[ASSISTANT]'):
                    continue
                source, timestamp, content, expiry = candidate[5:]
                if source is not None:
                    if not content or content.startswith('[ASSISTANT]'):
                        continue
                    if expiry is not None and not _valid_until_active(expiry, now_iso):
                        continue
                    # A case-only edit does not withdraw the original preference.
                    if candidate[0] not in content and candidate[0].casefold() not in content.casefold():
                        continue
                # A longer verb may cut the same object short at the storage limit.
                truncated = len(candidate[0]) >= 200
                keys = (obj for obj in wanted if obj.startswith(key)) if truncated else (key,)
                for obj in keys:
                    if obj not in wanted:
                        continue
                    value = None if truncated else candidate[:6]
                    if source is None:
                        indexed.setdefault(obj, value)
                        continue
                    when = _parse_ts_fast(timestamp)
                    if obj not in remembered:
                        remembered[obj] = (when, value)
                        continue
                    prior, previous = remembered[obj]
                    if not when or not prior:
                        remembered[obj] = (None, None)
                    elif when > prior:
                        remembered[obj] = (when, value)
                    elif when == prior and (not previous or previous[5] != source):
                        remembered[obj] = (when, None)

            resolved = []
            for row in rows:
                key = taste_key(row)
                if key in wanted:
                    if key in remembered and key in indexed:
                        continue  # No common chronology: do not assert either preference.
                    row = remembered[key][1] if key in remembered else indexed.get(key)
                    if row is None or row in resolved:
                        continue
                resolved.append(row)
            rows = resolved

        rows = [r[:5] for r in rows if self._derived_source_is_alive(r[5])]
        if rows:
            facts = [dict(zip(['preference', 'topic', 'msg_idx', 'evolution', 'context'], r)) for r in rows]
            ctx_lines = []
            for r in rows:
                line = f"[Preference] {r[0][:120]}"
                if r[3]:
                    line += f" ({r[3]})"
                ctx_lines.append(line)
            return {"context": "\n".join(ctx_lines), "facts": facts, "source": "memoria_preferences"}
        return {"context": "", "facts": [], "source": "fallback"}

    def recall_with_evidence_pack(
        self, query: str, top_k: int = 10, *, candidate_k: int = 20,
        pack_k: int = 5, **kwargs: Any,
    ) -> dict[str, list[dict[str, Any]]]:
        """Return normal recall plus bounded supplemental evidence.

        The primary call preserves the public ``recall()`` behavior. The wider
        candidate call reuses its exact visibility scope and filters but does
        not update recall-use telemetry. Consequently, session-scoped calls
        normally return an empty pack; multi-session evidence requires an
        already-authorized cross-session/global recall scope. This method is
        opt-in and never exposes the raw candidate pool.
        """
        if candidate_k < top_k:
            raise ValueError("candidate_k must be at least top_k")
        if pack_k < 0:
            raise ValueError("pack_k must be non-negative")
        if pack_k > 0 and candidate_k <= top_k:
            raise ValueError("candidate_k must exceed top_k when pack_k is positive")
        if kwargs.get("explain"):
            raise ValueError("explain is not supported by recall_with_evidence_pack")
        if any(name.startswith("_") for name in kwargs):
            raise ValueError("internal recall controls are managed by recall_with_evidence_pack")

        primary = self.recall(query, top_k=top_k, **kwargs)
        primary_rows = primary.get("results", []) if isinstance(primary, dict) else primary
        from mnemosyne.core.evidence_packs import build_evidence_pack
        if pack_k == 0:
            return build_evidence_pack(primary_rows, [], max_items=0)

        candidates = self.recall(query, top_k=candidate_k, _track_recall=False, **kwargs)
        candidate_rows = candidates.get("results", []) if isinstance(candidates, dict) else candidates
        # Only storage-backed tiers can receive a verified source-session backfill.
        candidate_rows = [
            row for row in candidate_rows if row.get("tier") in {"working", "episodic"}
        ]
        # Keep consolidated originals available to normal recall for provenance,
        # but do not let them compete with hot memories in supplemental packs.
        # The candidate rows already passed recall()'s visibility filters.
        working_candidate_ids = {
            str(row["id"])
            for row in candidate_rows
            if row.get("tier") == "working" and row.get("id") is not None
        }
        if working_candidate_ids:
            consolidated_ids = {
                str(row["id"])
                for row in _select_recall_rows_by_ids(
                    self.conn, "SELECT id, consolidated_at FROM working_memory WHERE id IN ({placeholders})",
                    list(working_candidate_ids),
                )
                if row["consolidated_at"] is not None
            }
            candidate_rows = [
                row
                for row in candidate_rows
                if not (row.get("tier") == "working" and str(row.get("id")) in consolidated_ids)
            ]
        all_rows = primary_rows + candidate_rows
        sessions: dict[tuple[str, str], str] = {}
        for table, tier in (("working_memory", "working"), ("episodic_memory", "episodic")):
            ids = list({str(row["id"]) for row in all_rows if row.get("tier") == tier and row.get("id") is not None})
            if not ids:
                continue
            rows = _select_recall_rows_by_ids(
                self.conn, f"SELECT id, session_id FROM {table} WHERE id IN ({{placeholders}})", ids)
            sessions.update(
                {
                    (tier, str(row["id"])): str(row["session_id"])
                    for row in rows
                    if row["session_id"] is not None
                }
            )
        for row in all_rows:
            session_id = sessions.get((str(row.get("tier")), str(row.get("id"))))
            if session_id is not None:
                row["session_id"] = session_id

        return build_evidence_pack(primary_rows, candidate_rows, max_items=pack_k)

    def recall(self, query: str, top_k: int = 40, *,
               from_date: Optional[str] = None, to_date: Optional[str] = None,
               source: Optional[str] = None, topic: Optional[str] = None,
               author_id: Optional[str] = None,
               author_type: Optional[str] = None,
               channel_id: Optional[str] = None,
               veracity: Optional[str] = None,
               memory_type: Optional[str] = None,
               temporal_weight: float = 0.0,
               query_time: Optional[Any] = None,
               temporal_halflife: Optional[float] = None,
               vec_weight: float = None,
               fts_weight: float = None,
               importance_weight: float = None,
               explain: bool = False,
               _cross_session: Optional[bool] = None,
               _skip_provenance: bool = False,
               _resolved_weights: Optional[_RecallWeightSnapshot] = None,
               exclude_captures: Optional[ExclusionSnapshot] = None,
               _track_recall: bool = True) -> List[Dict]:
        """
        Hybrid recall across working_memory + episodic_memory.
        Uses sqlite-vec + FTS5 for episodic, FTS5 for working.
        Falls back to recency-only for working memory if FTS5 unavailable.

        Temporal filtering:
            from_date/to_date: ISO date strings (YYYY-MM-DD) to filter by timestamp.
            source: Filter by memory source (e.g., 'cron', 'user', 'conversation').
            topic: Filter by topic tag (stored in source field for now, pending dedicated column).

        Multi-agent identity filtering (v2.1):
            author_id: Filter by author (e.g., 'abdias', 'codex-agent').
            author_type: Filter by author type ('human', 'agent', 'system').
            channel_id: Filter by channel/group (e.g., 'fluxspeak-team').

        Temporal scoring (Phase 3):
            temporal_weight: Float 0.0-1.0. Soft boost for memories near query_time.
                0.0 = no temporal boost (default, backward compatible).
            query_time: Target time for temporal scoring. None = current UTC time.
            temporal_halflife: Hours for temporal decay. None = env var or 24h default.

        Temporal scoring (Phase 3):
            temporal_weight: Float 0.0-1.0. Soft boost for memories near query_time.
                0.0 = no temporal boost (default, backward compatible).
            query_time: Target time for temporal scoring. None = current UTC time.
            temporal_halflife: Hours for temporal decay. None = env var or 24h default.

        Configurable hybrid scoring (Phase 4):
            vec_weight: Weight for vector (dense) similarity in episodic scoring.
                None = resolve config.yaml, then MNEMOSYNE_VEC_WEIGHT, then default 0.5.
            fts_weight: Weight for FTS5 text relevance in episodic scoring.
                None = resolve config.yaml, then MNEMOSYNE_FTS_WEIGHT, then default 0.3.
            importance_weight: Weight for importance score in all scoring.
                None = resolve config.yaml, then MNEMOSYNE_IMPORTANCE_WEIGHT, then default 0.2.

            The three episodic weights are automatically normalized to sum to 1.0.
            Working memory uses a derived split: keyword gets (1 - importance_weight) * 0.6,
            recency gets (1 - importance_weight) * 0.4.

        Self-echo exclusion:
            exclude_captures: Optional revocable provider-owned capture proofs.
                Only unchanged, freshly marked working rows can be excluded.
                No content-global/session-global exclusion or time window.
                Explicit recall without this opt-in argument is unchanged.

        Polyphonic recall (E5, gated by MNEMOSYNE_POLYPHONIC_RECALL=1):
            When the env flag is set to "1", recall delegates to
            PolyphonicRecallEngine (mnemosyne/core/polyphonic_recall.py).
            The engine runs 4 voices in parallel -- vector / graph /
            fact / temporal -- fuses them via RRF (k=60) and diversity-
            reranks the combined results. Each result dict carries
            `voice_scores` for per-signal provenance.

            Flag unset or "0" (default): the existing linear scorer
            below runs unchanged. Zero behavior change for production.
        """
        cross_session = _cross_session_enabled() if _cross_session is None else _cross_session

        # E5 feature flag -- read per call so operators can toggle
        # without rebuilding BeamMemory (critical for A/B experiments
        # in the same process). All recall filter kwargs flow through
        # so the engine path enforces the same isolation/validity
        # contract as the linear path. /review found that omitting
        # them under flag=ON was a data-isolation regression (P1).
        if os.environ.get("MNEMOSYNE_POLYPHONIC_RECALL", "0") == "1":
            poly_results = self._recall_polyphonic(
                query, top_k,
                from_date=from_date, to_date=to_date,
                source=source, topic=topic,
                author_id=author_id, author_type=author_type,
                channel_id=channel_id,
                veracity=veracity, memory_type=memory_type,
                cross_session=cross_session,
                exclude_captures=exclude_captures,
                _track_recall=_track_recall,
            )
            # [C4] Polyphonic path diagnostics. The linear-path recording
            # below (record_call / record_tier_hits at the end of recall())
            # is unreachable when POLYPHONIC_RECALL=1 because this branch
            # returns first, so every production recall under the polyphonic
            # engine stayed invisible to mnemosyne_recall_diagnostics. Record
            # here instead. Voice -> tier mapping is approximate: vector->
            # wm_vec, graph->em_vec, fact->em_fts, temporal->wm_fts.
            # Diagnostics are read-only signal; they never alter recall
            # behavior.
            from mnemosyne.core.recall_diagnostics import get_diagnostics as _get_recall_diag
            _recall_diag = _get_recall_diag()
            _voice_tier_map = {
                "vector": "wm_vec",
                "graph": "em_vec",
                "fact": "em_fts",
                "temporal": "wm_fts",
            }
            _tier_kept = {
                "wm_fts": 0, "wm_vec": 0, "wm_fallback": 0,
                "em_fts": 0, "em_vec": 0, "em_fallback": 0,
            }
            _kept = 0
            for _r in poly_results:
                _kept += 1
                _vs = _r.get("voice_scores") or {}
                for _v, _t in _voice_tier_map.items():
                    if _vs.get(_v):
                        _tier_kept[_t] += 1
            if _track_recall:
                for _t, _n in _tier_kept.items():
                    _recall_diag.record_tier_hits(_t, _n)
                # [C4] Record degraded-path usage on the polyphonic path.
                # The engine has no substring fallback tier (so wm stays
                # False by design), but the vector voice degrades from the
                # sqlite-vec fast path to a numpy full-scan when sqlite-vec
                # is absent/fails or its top-K ANN hits all drop out. That
                # is the polyphonic analogue of the linear path's EM
                # fallback and alarms the same way: em_fallback_rate > 0
                # means the vec index is not serving this recall.
                _recall_diag.record_fallback_used(
                    em=bool(getattr(self, "_last_polyphonic_fallback", {}).get("em"))
                )
                _recall_diag.record_call(truly_empty=(_kept == 0))
            if explain:
                return {
                    "query": query,
                    "top_k": top_k,
                    "engine": "polyphonic",
                    "results": _cap_recall_results(poly_results),
                    "explain": {
                        "unsupported": True,
                        "reason": "polyphonic recall explain is not implemented in v1; inspect per-result voice_scores instead.",
                    },
                }
            return _cap_recall_results(poly_results)

        results = []
        query_lower = query.lower()
        query_words = _recall_tokens(query_lower)
        # Row-independent half of `_lexical_relevance()`, built once for every
        # tier this call scores instead of once per candidate row (#1124).
        lexical_query = _prepare_lexical_query(query_words, query_lower)
        query_has_literal_flag = bool(_leading_hyphen_fragments(query_lower))
        literal_candidate_content: Dict[tuple[str, str], str] = {}

        def _track_literal_content(tier: str, memory_id: str, content: str) -> None:
            if query_has_literal_flag:
                literal_candidate_content[(tier, memory_id)] = content

        # ---- Configurable hybrid scoring setup (Phase 4) ----
        weight_snapshot = (
            _resolved_weights
            if _resolved_weights is not None
            else _resolve_recall_weights(vec_weight, fts_weight, importance_weight)
        )
        vw, fw, iw = weight_snapshot.as_tuple()
        _explain_trace = None

        # ---- Query intent weight adjustment ----
        # This is deliberately a small opt-in shim, not a new recall mode:
        # keep the existing hybrid pipeline, but bias its vector/FTS/importance
        # weights toward the query shape when no caller supplied weights.
        # Example: temporal/status queries should care more about recency and
        # exact terms, while preference/fact lookups can lean more on semantic
        # similarity. The env gate preserves current default behavior for
        # deployments that have not explicitly chosen intent-aware recall.
        # If any weight was explicitly passed by the caller, skip intent
        # adjustment -- explicit caller weights win.
        if (os.environ.get("MNEMOSYNE_QUERY_INTENT", "0") == "1"
                and _resolved_weights is None
                and vec_weight is None and fts_weight is None
                and importance_weight is None):
            try:
                from mnemosyne.core.query_intent import classify_intent, adjust_weights
                _intent = classify_intent(query)
                vw, fw, iw = adjust_weights(
                    base_vec=vw, base_fts=fw, base_importance=iw,
                    intent=_intent,
                )
                vw, fw, iw = _normalize_recall_weight_values(vw, fw, iw).as_tuple()
            except Exception:
                logger.debug("query intent adjustment failed, using default weights", exc_info=True)

        if explain:
            from mnemosyne.core.recall_diagnostics import RecallExplainTrace
            _explain_trace = RecallExplainTrace(
                query=query,
                top_k=top_k,
                engine="linear",
                filters={
                    "from_date": from_date,
                    "to_date": to_date,
                    "source": source,
                    "topic": topic,
                    "author_id": author_id,
                    "author_type": author_type,
                    "channel_id": channel_id,
                    "veracity": veracity,
                    "memory_type": memory_type,
                },
                weights={"vec": vw, "fts": fw, "importance": iw, "temporal": temporal_weight},
            )

        # Query embeddings are used by several recall subpaths. Compute the
        # vector at most once per recall() call, then reuse it for working
        # memory vector search, binary-vector scoring, and episodic vector
        # search.
        embeddings_available = _embeddings.available()
        query_embedding = None
        query_embedding_computed = False

        def _get_query_embedding():
            nonlocal query_embedding, query_embedding_computed
            if not embeddings_available:
                return None
            if not query_embedding_computed:
                query_embedding_computed = True
                try:
                    query_embedding = _embeddings.embed_query(query)
                except Exception:
                    logger.info("Query embedding failed, skipping vector recall paths", exc_info=True)
                    query_embedding = None
            return query_embedding

        # ---- Temporal scoring setup ----
        parsed_query_time = _parse_query_time(query_time)
        th_halflife = _resolve_temporal_halflife(temporal_halflife)

        # [C4] Recall path diagnostics -- lazy import to avoid module-
        # load coupling. Counters are recorded AFTER the per-row
        # scoring loops below so they reflect POST-FILTER kept rows
        # (not pre-filter candidate sets). /review caught the
        # pre-filter shape as misleading.
        from mnemosyne.core.recall_diagnostics import get_diagnostics as _get_recall_diag
        _recall_diag = _get_recall_diag()
        # Per-call kept-row accumulators. Incremented as the scoring
        # loops append to `results`. Final values recorded to the
        # diagnostics in the try/finally at the end of recall().
        _wm_fts_kept = 0
        _wm_vec_kept = 0
        _wm_fallback_kept = 0
        _em_fts_kept = 0
        _em_vec_kept = 0
        _em_kana_kept = 0
        _em_fallback_kept = 0
        _wm_fallback_used = False
        _em_fallback_used = False

        # ---- Working memory (FTS5 fast path) ----
        # A proof resolves to ONE owned row ID, never every equal-content
        # row. Overfetch by excluded ROWS bounds all possible FTS dropouts.
        _excluded_wm_ids = resolve_exclusions(self.conn, exclude_captures)
        _echo_overfetch = len(_excluded_wm_ids)
        # Build temporal/filter clause for working memory before vector search
        # so _wm_vec_search can push the same recall filters into SQL instead
        # of scanning broad memory_embeddings rows and filtering later.
        wm_where_clauses = [
            "(valid_until IS NULL OR julianday(valid_until) > julianday(?))",
            "superseded_by IS NULL"
        ]
        wm_params = [datetime.now(timezone.utc).isoformat()]
        
        scope_clause, scope_params = _recall_scope_where(
            session_id=self.session_id, cross_session=cross_session,
            author_id=author_id, author_type=author_type, channel_id=channel_id,
        )
        wm_where_clauses.append(scope_clause)
        wm_params.extend(scope_params)

        # The filtered FTS probes still honor visibility and the requested
        # channel or author when checking for matches outside date/source.
        fts_scope = [scope_clause]
        fts_scope_params = list(scope_params)
        for column, value in (("channel_id", channel_id), ("author_id", author_id), ("author_type", author_type)):
            if value:
                fts_scope.append(f"{column} = ?")
                fts_scope_params.append(value)
        fts_scope_sql = " AND ".join(fts_scope) if fts_scope != ["(1=1)"] else None
        fts_scope_params = tuple(fts_scope_params)

        _echo_clause, _echo_params = exclusion_sql(_excluded_wm_ids)
        if _echo_clause:
            wm_where_clauses.append(_echo_clause.removeprefix(" AND "))
            wm_params.extend(_echo_params)
        date_source_clauses, date_source_params = _recall_write_date_and_source(
            from_date, to_date, source,
        )
        wm_where_clauses.extend(date_source_clauses)
        wm_params.extend(date_source_params)
        if topic:
            # Topic stored in source field for now (pending dedicated topic column)
            wm_where_clauses.append("source = ?")
            wm_params.append(topic)
        if veracity:
            wm_where_clauses.append("veracity = ?")
            wm_params.append(veracity)
        if memory_type:
            wm_where_clauses.append("memory_type = ?")
            wm_params.append(memory_type)
        if author_id:
            wm_where_clauses.append("author_id = ?")
            wm_params.append(author_id)
        if author_type:
            wm_where_clauses.append("author_type = ?")
            wm_params.append(author_type)
        if channel_id:
            wm_where_clauses.append("channel_id = ?")
            wm_params.append(channel_id)
        
        wm_where = " AND ".join(wm_where_clauses)
        # Explicit recall filters can exclude the entire global FTS window.
        # Fill the bounded pool from eligible rows for these calls.
        filter_fts_before_limit = bool(
            from_date or to_date or source or veracity or memory_type
        )
        wm_fts_budget = max(top_k * 3, 50)
        if not filter_fts_before_limit:
            wm_fts_budget += _echo_overfetch

        try:
            wm_fts = _fts_search_working(
                self.conn, query, k=wm_fts_budget,
                where_sql=wm_where, where_params=tuple(wm_params),
                filter_before_limit=filter_fts_before_limit,
                scope_sql=fts_scope_sql if filter_fts_before_limit else None,
                scope_params=fts_scope_params if filter_fts_before_limit else (),
            )
        except Exception:
            wm_fts = []
        _wm_fts_raw_count = len(wm_fts)

        wm_ids = {r["id"] for r in wm_fts}
        wm_ranks = {r["id"]: r["rank"] for r in wm_fts if not r.get("cjk_supplement")}
        cjk_supplement_ids = wm_ids - wm_ranks.keys()

        # Vector pool isolation (#696): raw dialog capture (source='conversation',
        # source='honcho_message') stays fully FTS-reachable but is excluded from
        # the working-memory DENSE candidate pool. Conversational queries are
        # topically identical to their own dialog rows, so the nearest-N pool
        # saturates with them and starves distilled facts out of the dense
        # voice (facts semantically matching a query can rank beyond the pool
        # and surface with dense_score=0.0 or not at all). Durable honcho rows
        # are NOT raw dialog and stay eligible for a dense score:
        # honcho_summary is a deliberate session summary with higher
        # importance, honcho_import is a generic import default. Consolidated
        # rows (consolidated_at IS NOT NULL) are likewise kept out of the
        # default dense candidates: per #427 they must not compete with hot
        # unconsolidated memories (mirrors get_context). An explicit
        # source=/topic= filter keeps the caller in control — asking for
        # conversation rows directly still works.
        wm_vec_where = wm_where
        if not (source or topic):
            wm_vec_where = (
                f"{wm_where} AND (source IS NULL OR "
                f"(source <> 'conversation' AND source <> 'honcho_message'))"
                f" AND consolidated_at IS NULL"
            )

        # ---- Working memory (vector search) ----
        wm_vec_sims = {}
        wm_dense_search_completed = False
        wm_gate_sims = {}
        sem_gate = _wm_sem_gate()
        if embeddings_available:
            try:
                emb_result = _get_query_embedding()
                if emb_result is not None:
                    wm_vec = _wm_vec_search(self.conn, emb_result,
                                              k=max(top_k, 20) if _BEAM_MODE else max(top_k * 3, 50),
                                              where_sql=wm_vec_where,
                                              where_params=tuple(wm_params),
                                              report_incomplete=True,
                                              verify_gate_cosine=sem_gate > 0.0)
                    if wm_vec is not None:
                        for vr in wm_vec:
                            wm_vec_sims[vr["id"]] = vr["sim"]
                            if sem_gate > 0.0:
                                wm_gate_sims[vr["id"]] = vr.get("gate_sim", vr["sim"])
                            wm_ids.add(vr["id"])  # Merge vector results with FTS5 results
                        wm_dense_search_completed = True
            except Exception:
                logger.info("Regex extraction failed, skipping", exc_info=True)
        wm_matches_excluded = isinstance(wm_fts, _FTSRowsWithExcludedMatches)
        # A visible MATCH still suppresses the recent-row fallback even
        # when eligibility filters remove every ranked candidate.
        _wm_fallback_used = not wm_ids and not wm_matches_excluded
        if _wm_fallback_used:
            if _track_recall:
                _recall_diag.record_fallback_used(wm=True)

        if wm_ids:
            rows = _select_recall_rows_by_ids(
                self.conn, f"""
                SELECT id, content, source, timestamp, importance, recall_count, last_recalled, valid_until, superseded_by, scope, author_id, author_type, channel_id, veracity, memory_type
                FROM working_memory
                WHERE id IN ({{placeholders}})
                  AND {wm_where}
            """, wm_ids, wm_params
            )
        elif _wm_fallback_used:
            # Fallback: fetch recent items and score in Python (old path)
            cursor = self.conn.cursor()
            cursor.execute(f"""
                SELECT id, content, source, timestamp, importance, recall_count, last_recalled, valid_until, superseded_by, scope, author_id, author_type, channel_id, veracity, memory_type
                FROM working_memory
                WHERE {wm_where}
                ORDER BY timestamp DESC
                LIMIT {min(EPISODIC_RECALL_LIMIT, 2000)}
            """, wm_params)
            rows = cursor.fetchall()
            # [C4] _wm_fallback_kept incremented per-row inside the
            # scoring loop above. record_fallback_used was already
            # called when wm_ids was empty.

        else:
            rows = []

        _wm_after_filter_count = len(rows)

        # Precompute min_rank/rng for wm_ranks normalization
        if wm_ranks:
            min_rank = min(wm_ranks.values())
            max_rank = max(wm_ranks.values())
            rng = max_rank - min_rank if max_rank != min_rank else 1.0
        else:
            min_rank = 0.0
            rng = 1.0

        min_relevance = _minimum_recall_relevance(query_words)
        wm_vec_weight = _wm_vec_weight()
        single_token_relevance = 1.0 / max(len(query_words), 1)
        matched_query_tokens: Set[str] = set()
        multi_hit_word_set = set(query_words) if len(query_words) >= 4 else None
        # One content preparation per row serves both the multi-hit pre-pass
        # and the score of that row below. An unmatchable query scores every
        # row 0.0 without tokenizing any content.
        wm_lexical_query = (
            _prepare_lexical_query(query_words, query_lower, cjk_bigram=True)
            if lexical_query.query_cjk and _wm_cjk_bigram_enabled()
            else lexical_query
        )
        wm_lexical: List[float] = []
        for candidate_row in rows:
            if not wm_lexical_query.matchable:
                wm_lexical.append(0.0)
                continue
            candidate_content = _prepare_lexical_content(candidate_row["content"])
            wm_lexical.append(
                _prepared_lexical_relevance(wm_lexical_query, candidate_content)
            )
            if multi_hit_word_set is not None:
                matched_query_tokens.update(
                    multi_hit_word_set & candidate_content.base_tokens
                )
        broad_multi_hit_query = len(query_words) >= 4 and len(matched_query_tokens) >= 2
        for row, row_lexical in zip(rows, wm_lexical, strict=True):
            if wm_ranks and row["id"] in wm_ranks:
                normalized = 1.0 - ((wm_ranks[row["id"]] - min_rank) / rng)
                lexical = row_lexical
                # FTS rank is a candidate-order signal, not a hard relevance
                # ceiling. Multi-fact queries can legitimately need several
                # different rows. If several distinct query terms match across
                # the candidate set, admit one-token-per-row hits so prefetch
                # and multi-aspect recall can assemble the full answer without
                # letting single-token nonsense queries leak through.
                row_min_relevance = single_token_relevance if broad_multi_hit_query else min_relevance
                relevance = max(lexical, (0.75 * lexical + 0.25 * normalized)) if lexical >= row_min_relevance else 0.0
            else:
                relevance = row_lexical
                row_min_relevance = single_token_relevance if broad_multi_hit_query else min_relevance
            vec_sim = wm_vec_sims.get(row["id"], 0.0)
            gate_sim = wm_gate_sims.get(row["id"])
            sem_pass = gate_sim is not None and gate_sim >= sem_gate
            if (
                relevance >= row_min_relevance
                or sem_pass
                or (wm_ranks and len(query_words) <= 1 and relevance > 0)
            ):
                decay = _recency_decay(row["timestamp"])
                # Phase 4: configurable scoring for working memory
                # keyword_share = (1 - importance_weight) * 0.6, recency_share = (1 - importance_weight) * 0.4
                kw_share = (1.0 - iw) * 0.6
                rc_share = (1.0 - iw) * 0.4
                base_score = relevance * kw_share + row["importance"] * iw + (relevance ** 2) * 0.08
                # Blend vector similarity into working memory score (weighted toward keyword precision)
                if vec_sim > 0 and wm_vec_weight > 0.0:
                    base_score = base_score * (1.0 - wm_vec_weight) + vec_sim * wm_vec_weight
                score = base_score * (rc_share + (1.0 - rc_share) * decay)
                score += _current_state_recency_bonus(query_words, row["content"])
                # A literal leading-hyphen flag match ("--force") must not be
                # outranked by an ordinary occurrence of the bare word.
                score += _literal_flag_bonus(query_lower, row["content"])
                # Temporal boost (Phase 3)
                if temporal_weight > 0.0:
                    t_boost = _temporal_boost(row["timestamp"], parsed_query_time, th_halflife)
                    score *= (1.0 + temporal_weight * t_boost)
                # [C4] The primary lexical tier counts both ranked FTS
                # and CJK supplements. Lexical/vector overlaps count once.
                # Rows reached via the fallback branch (wm_ids empty)
                # credit wm_fallback. Each row credits exactly one
                # tier so `wm_fts + wm_vec + wm_fallback` = total
                # kept WM rows for this call.
                if _wm_fallback_used:
                    _wm_fallback_kept += 1
                elif row["id"] in wm_ranks or row["id"] in cjk_supplement_ids:
                    _wm_fts_kept += 1
                elif row["id"] in wm_vec_sims:
                    _wm_vec_kept += 1
                _track_literal_content("working", row["id"], row["content"])
                results.append({
                    "id": row["id"],
                    "content": row["content"][:RECALL_CONTENT_CAP],
                    "source": row["source"],
                    "timestamp": row["timestamp"],
                    "tier": "working",
                    "score": round(score, 4),
                    "keyword_score": round(relevance, 4),
                    "dense_score": round(vec_sim, 4),
                    "fts_score": round(relevance, 4) if wm_ranks else 0.0,
                    "importance": row["importance"],
                    "recall_count": row["recall_count"] or 0,
                    "last_recalled": row["last_recalled"],
                    "recency_decay": round(decay, 4),
                    "scope": row["scope"] if "scope" in row.keys() else "session",
                    "author_id": row["author_id"] if "author_id" in row.keys() else None,
                    "author_type": row["author_type"] if "author_type" in row.keys() else None,
                    "channel_id": row["channel_id"] if "channel_id" in row.keys() else None,
                    "veracity": row["veracity"] if "veracity" in row.keys() else "unknown",
                    "valid_until": row["valid_until"] if "valid_until" in row.keys() else None,
                    "superseded_by": row["superseded_by"] if "superseded_by" in row.keys() else None
                })

        if _wm_fallback_used and rows and _wm_fallback_kept == 0:
            # Diagnostics contract: fallback total_hits records that the
            # fallback scanned candidate rows, even if the stricter relevance
            # gate abstained from returning them.
            _wm_fallback_kept = len(rows)

        if _explain_trace is not None:
            _explain_trace.add_stage(
                "wm_fallback" if _wm_fallback_used else "wm_primary",
                raw_count=_wm_fts_raw_count + len(wm_vec_sims),
                after_filter_count=_wm_after_filter_count,
                kept_count=_wm_fts_kept + _wm_vec_kept + _wm_fallback_kept,
                fallback_used=_wm_fallback_used,
            )

        # ---- Entity-aware recall ----
        entity_memory_ids = _find_memories_by_entity(self, query)
        if entity_memory_ids:
            # Fetch entity-matched memories and boost their scores
            entity_rows = _select_recall_rows_by_ids(
                self.conn, f"""
                SELECT id, content, source, timestamp, importance, recall_count, last_recalled, valid_until, superseded_by, scope, author_id, author_type, channel_id, veracity, memory_type
                FROM working_memory
                WHERE id IN ({{placeholders}})
                  AND {wm_where}
            """, entity_memory_ids, wm_params
            )
            
            # Entity matches can strengthen an existing query candidate, but
            # must not introduce annotation-only rows with no query evidence.
            existing_ids = {r["id"] for r in results if r.get("tier") == "working"}
            for row in entity_rows:
                if row["id"] in existing_ids:
                    # Boost existing result
                    for r in results:
                        if r.get("tier") == "working" and r["id"] == row["id"]:
                            r["score"] = round(min(r["score"] * 1.3, 1.0), 4)
                            r["entity_match"] = True
                            break

            
            # Also check episodic memory for entity matches
            if channel_id:
                em_entity_scope = _session_scope_filter("channel_id", cross_session=cross_session)
                em_entity_params = [*_session_scope_params(self.session_id, channel_id, cross_session=cross_session)]
            elif author_id or author_type:
                em_entity_scope = "(1=1)"
                em_entity_params = []
            else:
                em_entity_scope = _session_scope_filter(cross_session=cross_session)
                em_entity_params = [*_session_scope_params(self.session_id, cross_session=cross_session)]
            em_entity_params.extend([datetime.now(timezone.utc).isoformat()])
            em_entity_rows = _select_recall_rows_by_ids(
                self.conn, f"""
                SELECT id, content, source, timestamp, importance, recall_count, last_recalled, valid_until, superseded_by, scope, author_id, author_type, channel_id, veracity, memory_type
                FROM episodic_memory
                WHERE id IN ({{placeholders}})
                  AND {em_entity_scope}
                  AND (valid_until IS NULL OR julianday(valid_until) > julianday(?))
                  AND superseded_by IS NULL
            """, entity_memory_ids, em_entity_params
            )
            
        # ---- Fact-aware recall ----
        fact_memory_ids = _find_memories_by_fact(self, query)
        if fact_memory_ids:
            fact_rows = _select_recall_rows_by_ids(
                self.conn, f"""
                SELECT id, content, source, timestamp, importance, recall_count, last_recalled, valid_until, superseded_by, scope, author_id, author_type, channel_id, veracity, memory_type
                FROM working_memory
                WHERE id IN ({{placeholders}})
                  AND {wm_where}
            """, fact_memory_ids, wm_params
            )
            
            existing_ids = {r["id"] for r in results}
            for row in fact_rows:
                if row["id"] in existing_ids:
                    for r in results:
                        if r["id"] == row["id"]:
                            r["score"] = round(min(r["score"] * 1.2, 1.0), 4)
                            r["fact_match"] = True
                            break
                else:
                    decay = _recency_decay(row["timestamp"])
                    score = (0.5 + row["importance"] * 0.2) * (0.7 + 0.3 * decay)
                    score += _current_state_recency_bonus(query_words, row["content"])
                    # Temporal boost (Phase 3)
                    if temporal_weight > 0.0:
                        t_boost = _temporal_boost(row["timestamp"], parsed_query_time, th_halflife)
                        score *= (1.0 + temporal_weight * t_boost)
                    _track_literal_content("working", row["id"], row["content"])
                    results.append({
                        "id": row["id"],
                        "content": row["content"][:RECALL_CONTENT_CAP],
                        "source": row["source"],
                        "timestamp": row["timestamp"],
                        "tier": "working",
                        "score": round(score, 4),
                        "keyword_score": 0.0,
                        "dense_score": round(wm_vec_sims.get(row["id"], 0.0), 4),
                        "fts_score": 0.0,
                        "importance": row["importance"],
                        "recall_count": row["recall_count"] or 0,
                        "last_recalled": row["last_recalled"],
                        "recency_decay": round(decay, 4),
                        "scope": row["scope"] if "scope" in row.keys() else "session",
                        "author_id": row["author_id"] if "author_id" in row.keys() else None,
                        "author_type": row["author_type"] if "author_type" in row.keys() else None,
                        "channel_id": row["channel_id"] if "channel_id" in row.keys() else None,
                        "veracity": row["veracity"] if "veracity" in row.keys() else "unknown",
                        "valid_until": row["valid_until"] if "valid_until" in row.keys() else None,
                        "superseded_by": row["superseded_by"] if "superseded_by" in row.keys() else None,
                        "fact_match": True
                    })
            
            # Apply recall filters to the episodic row, not its fact annotation.
            fact_em_where, fact_em_params = _episodic_recall_where(
                session_id=self.session_id,
                now_iso=datetime.now(timezone.utc).isoformat(),
                cross_session=cross_session,
                from_date=from_date,
                to_date=to_date,
                source=source,
                topic=topic,
                author_id=author_id,
                author_type=author_type,
                channel_id=channel_id,
                veracity=veracity,
                memory_type=memory_type,
            )
            em_fact_rows = _select_recall_rows_by_ids(
                self.conn, f"""
                SELECT id, content, source, timestamp, importance, recall_count, last_recalled, valid_until, superseded_by, scope, author_id, author_type, channel_id, veracity, memory_type
                FROM episodic_memory
                WHERE id IN ({{placeholders}})
                  AND {fact_em_where}
            """, fact_memory_ids, fact_em_params
            )
            
            em_existing_ids = {r["id"] for r in results}
            for row in em_fact_rows:
                if row["id"] in em_existing_ids:
                    for r in results:
                        if r["id"] == row["id"]:
                            r["score"] = round(min(r["score"] * 1.2, 1.0), 4)
                            r["fact_match"] = True
                            break
                else:
                    decay = _recency_decay(row["timestamp"])
                    score = (0.5 + row["importance"] * 0.2) * (0.7 + 0.3 * decay)
                    score += _current_state_recency_bonus(query_words, row["content"])
                    # Temporal boost (Phase 3)
                    if temporal_weight > 0.0:
                        t_boost = _temporal_boost(row["timestamp"], parsed_query_time, th_halflife)
                        score *= (1.0 + temporal_weight * t_boost)
                    _track_literal_content("episodic", row["id"], row["content"])
                    results.append({
                        "id": row["id"],
                        "content": row["content"][:RECALL_CONTENT_CAP],
                        "source": row["source"],
                        "timestamp": row["timestamp"],
                        "tier": "episodic",
                        "score": round(score, 4),
                        "keyword_score": 0.0,
                        # C30: episodic rows never key into wm_vec_sims
                        # (that dict holds working_memory ids only). Set
                        # 0.0 explicitly rather than lookup-that-always-
                        # returns-default, so post-run analysis isn't
                        # misled into thinking dense similarity was
                        # computed. The entity/fact-matched episodic
                        # paths don't compute ep dense sim themselves.
                        "dense_score": 0.0,
                        "fts_score": 0.0,
                        "importance": row["importance"],
                        "recall_count": row["recall_count"] or 0,
                        "last_recalled": row["last_recalled"],
                        "recency_decay": round(decay, 4),
                        "scope": row["scope"] if "scope" in row.keys() else "session",
                        "author_id": row["author_id"] if "author_id" in row.keys() else None,
                        "author_type": row["author_type"] if "author_type" in row.keys() else None,
                        "channel_id": row["channel_id"] if "channel_id" in row.keys() else None,
                        "veracity": row["veracity"] if "veracity" in row.keys() else "unknown",
                        "valid_until": row["valid_until"] if "valid_until" in row.keys() else None,
                        "superseded_by": row["superseded_by"] if "superseded_by" in row.keys() else None,
                        "fact_match": True
                    })

        # ---- Pre-compute query binary vector (Phase 5 binary voice) ----
        query_bv = None
        if embeddings_available and _mib is not None:
            emb_result = _get_query_embedding()
            if emb_result is not None:
                query_bv = _mib(emb_result)

        # Build the complete episodic eligibility predicate before vector
        # candidate selection. Legacy stores scan exact cosine over this
        # eligible relation, so another session/channel/source cannot occupy
        # the bounded top-k heap and starve a valid local row.
        em_where, em_params = _episodic_recall_where(
            session_id=self.session_id,
            now_iso=datetime.now(timezone.utc).isoformat(),
            cross_session=cross_session,
            from_date=from_date,
            to_date=to_date,
            source=source,
            topic=topic,
            author_id=author_id,
            author_type=author_type,
            channel_id=channel_id,
            veracity=veracity,
            memory_type=memory_type,
        )

        # ---- Episodic memory (vec + FTS5 hybrid) ----
        vec_results = {}
        if embeddings_available:
            emb_result = _get_query_embedding()
            if emb_result is not None:
                _vec_type = None
                _q_blob = None
                _regime = "unknown"
                try:
                    _regime = _classify_vec_store_regime(self.conn, "vec_episodes")
                except Exception:
                    logger.debug("vec regime classification failed", exc_info=True)
                _used_legacy_scan = False
                if _regime != "pure" or (
                    _vec_available(self.conn) and not _vec_supports_rowid_in()
                ):
                    # Only a readable normalized-format marker proves raw-L2
                    # KNN is safe. On SQLite < 3.38.0 (no virtual-table IN
                    # pre-filter), route through the same eligible-join scan
                    # so filtered recall cannot starve past the KNN limit.
                    _used_legacy_scan = True
                    if _regime == "legacy":
                        _warn_vec_store_legacy_once()
                    elif _regime != "pure":
                        _warn_vec_store_unknown_once()
                    logger.debug(
                        "vec store regime=%s: episodic candidates via "
                        "full-scan blob scoring this call",
                        _regime,
                    )
                    try:
                        vec_rows, _q_blob = _vec_legacy_scan_with_blobs(
                            self.conn,
                            emb_result.tolist(),
                            k=max(top_k * 3, 20),
                            eligibility_sql=em_where,
                            eligibility_params=em_params,
                        )
                        _vec_type = _vec_table_type_strict(self.conn)
                    except Exception:
                        logger.warning(
                            "legacy vec scan failed; no vector candidates "
                            "this call",
                            exc_info=True,
                        )
                        vec_rows, _q_blob = [], None
                elif _vec_available(self.conn):
                    try:
                        vec_rows, _q_blob = _vec_search_with_blobs(
                            self.conn,
                            emb_result.tolist(),
                            k=max(top_k * 3, 20),
                            eligibility_sql=em_where,
                            eligibility_params=em_params,
                        )
                        _vec_type = _vec_table_type_strict(self.conn)
                    except Exception:
                        # Unknown arm -> abstain (0.0): fail toward
                        # under-admission, but say so. NOTE: the sentinel
                        # must NOT be None — None selects the in-memory
                        # (1 - cosine) conversion, which would misread
                        # native-table distances as high scores.
                        logger.warning(
                            "vec search or table type detection failed; "
                            "vector candidates will not be admitted this call",
                            exc_info=True,
                        )
                        _vec_type = "unknown"
                        try:
                            # _vec_search re-detects the table type; if the
                            # original failure was persistent (lock,
                            # corruption), this re-raises — degrade to no
                            # vector candidates instead of crashing recall.
                            vec_rows, _q_blob = _vec_search(
                                self.conn,
                                emb_result.tolist(),
                                k=max(top_k * 3, 20),
                                eligibility_sql=em_where,
                                eligibility_params=em_params,
                            ), None
                        except Exception:
                            logger.warning(
                                "vec fallback search also failed; no "
                                "vector candidates this call",
                                exc_info=True,
                            )
                            vec_rows, _q_blob = [], None
                else:
                    # Fallback: in-memory cosine similarity search
                    vec_rows = _in_memory_vec_search(self.conn, emb_result, k=max(top_k * 3, 20))
                if vec_rows:
                    # Legacy stores were routed above: regime=legacy sends
                    # candidate selection through the in-memory exact-
                    # cosine scan (raw-L2 KNN would bury un-normalized
                    # rows). Regime=pure keeps the native KNN path; the
                    # per-row blob scorer below then recovers saturated
                    # int8 rows whose quantized direction survives.
                    # Absolute cosine per row. int8 rows are scored from
                    # their own stored quantized bytes against the query's
                    # quantized bytes (see _vec_int8_blob_cosine): the
                    # score depends only on the two vectors — never on the
                    # KNN batch size or composition, never on an assumed
                    # quantization scale — and saturated legacy rows fall
                    # back to sign-bit cosine. float32 and bit candidates are
                    # likewise scored from their stored/query blobs. Only the
                    # in-memory fallback converts distance = 1 - cosine.
                    # Resolve the bit width once before the loop.
                    # _vec_table_dim_strict propagates sqlite3.Error and
                    # must not run per-candidate inside recall. Unknown width
                    # -> abstain (no candidates) rather than normalizing by
                    # the configured EMBEDDING_DIM (the mis-scale this branch
                    # exists to avoid).
                    _bit_width = None
                    if _vec_type == "bit":
                        if _q_blob:
                            _bit_width = len(_q_blob) * 8
                        else:
                            try:
                                _bit_width = _vec_table_dim_strict(
                                    self.conn, "vec_episodes"
                                )
                            except sqlite3.Error:
                                logger.warning(
                                    "bit width lookup failed; bit candidates "
                                    "will not be admitted this call",
                                    exc_info=True,
                                )
                                _bit_width = None
                        if _bit_width is None:
                            vec_rows = []
                    for vr in vec_rows:
                        if _vec_type == "int8" and _q_blob is not None:
                            sim = _vec_int8_blob_cosine(
                                _q_blob, vr.get("blob") or b""
                            )
                        elif _vec_type == "float32" and vr.get("blob") is not None:
                            # Exact cosine from the stored floats — covers
                            # legacy un-normalized rows (see
                            # _vec_float32_blob_cosine).
                            sim = _vec_float32_blob_cosine(
                                emb_result, vr["blob"]
                            )
                        elif _vec_type == "bit":
                            if vr.get("blob") is not None and _q_blob is not None:
                                # Blob-based Hamming is required because the
                                # legacy scan carries distance 0.0
                                # placeholders; scoring the packed blobs
                                # directly keeps the bit arm exact on both
                                # the KNN and scan paths.
                                sim = _vec_bit_blob_cosine(
                                    _q_blob, vr["blob"], width=_bit_width,
                                )
                            else:
                                sim = _vec_distance_sim(
                                    vr["distance"], _vec_type,
                                    bit_width=_bit_width,
                                )
                        else:
                            sim = _vec_distance_sim(vr["distance"], _vec_type)
                        vec_results[vr["rowid"]] = sim
                if explain and _explain_trace is not None:
                    if _used_legacy_scan:
                        _explain_trace.set_vec_mode("legacy_scan")
                    elif _vec_type == "bit":
                        _explain_trace.set_vec_mode("knn_bit")
                    elif _vec_type == "float32":
                        _explain_trace.set_vec_mode("knn_float32")
                    elif _vec_type == "int8":
                        _explain_trace.set_vec_mode("knn_int8")
                    else:
                        _explain_trace.set_vec_mode("in_memory")
                if _used_legacy_scan and len(vec_results) > max(top_k * 3, 20):
                    # Conservative full-scan produced more candidates than the
                    # KNN path ever would: keep the top-k by exact cosine
                    # so downstream IN() hydration stays bounded.
                    _keep = set(sorted(
                        vec_results, key=vec_results.get, reverse=True
                    )[:max(top_k * 3, 20)])
                    vec_results = {r: v for r, v in vec_results.items()
                                   if r in _keep}

        fts_results = {}
        fts_rows = _fts_search(
            self.conn, query, k=max(top_k * 3, 20),
            where_sql=em_where, where_params=em_params, vector_rowids=vec_results,
            filter_before_limit=filter_fts_before_limit,
            scope_sql=fts_scope_sql, scope_params=fts_scope_params,
        )
        ranked_fts = [row for row in fts_rows if not row.get("cjk_supplement")]
        kana_supplement_ids = {row["rowid"] for row in fts_rows if row.get("cjk_supplement")}
        if ranked_fts:
            min_rank = min(r["rank"] for r in ranked_fts)
            max_rank = max(r["rank"] for r in ranked_fts)
            rng = max_rank - min_rank if max_rank != min_rank else 1.0
            for fr in ranked_fts:
                normalized = 1.0 - ((fr["rank"] - min_rank) / rng)
                fts_results[fr["rowid"]] = normalized

        episodic_rowids = set(vec_results) | set(fts_results) | kana_supplement_ids
        em_matches_excluded = isinstance(fts_rows, _FTSRowsWithExcludedMatches)
        # [C4] em_fts/em_vec kept counts are accumulated per-row
        # inside the scoring loop below so the counters reflect
        # post-filter results, not pre-filter candidate sets.
        # /review caught the pre-filter recording as misleading --
        # rows that pass FTS but get dropped by wm_where/em_where
        # (session/channel/date) inflated the counter.
        
        if episodic_rowids:
            _em_candidate_rows = _select_recall_rows_by_ids(
                self.conn, f"""
                SELECT rowid, id, content, source, timestamp, importance, recall_count, last_recalled, valid_until, superseded_by, scope, author_id, author_type, channel_id, memory_type, binary_vector
                FROM episodic_memory
                WHERE rowid IN ({{placeholders}})
                  AND {em_where}
            """, episodic_rowids, em_params, key="rowid"
            )
        else:
            _em_candidate_rows = []
        for row in _em_candidate_rows:
            rid = row["rowid"]
            sim = vec_results.get(rid, 0.0)
            fts = fts_results.get(rid, 0.0)
            decay = _recency_decay(row["timestamp"])
            # Phase 4: configurable hybrid scoring for episodic memory
            # vec_weight + fts_weight + importance_weight are normalized to sum to 1.0
            base_score = sim * vw + fts * fw + row["importance"] * iw

            # Phase 5: Graph + fact voices (polyphonic recall bonus).
            # Each block gated by an A/B toggle: `MNEMOSYNE_GRAPH_BONUS=0`,
            # `MNEMOSYNE_FACT_BONUS=0`, `MNEMOSYNE_BINARY_BONUS=0` to
            # disable individually for ablation. Default ON -- production
            # behavior unchanged.
            graph_bonus = 0.0
            fact_bonus = 0.0
            binary_bonus = 0.0
            memory_id = row["id"]
            bv = row["binary_vector"]
            lexical = _lexical_relevance_for_query(lexical_query, row["content"])
            # FTS rank says a candidate matched *a* term; it does not mean the
            # candidate answers a broad natural-language query. Require enough
            # lexical coverage before admitting FTS-only episodic rows, while
            # still allowing genuinely strong vector-only hits through.
            if lexical < min_relevance and sim < EM_VEC_ADMIT:
                continue
            if self.episodic_graph is not None and not _env_disabled("MNEMOSYNE_GRAPH_BONUS"):
                try:
                    # Count graph edges for this memory (well-connected = more relevant)
                    cursor2 = self.conn.cursor()
                    cursor2.execute(
                        "SELECT COUNT(*) FROM graph_edges WHERE source LIKE ? OR target LIKE ?",
                        (f"%{memory_id}%", f"%{memory_id}%"))
                    edge_count = cursor2.fetchone()[0]
                    graph_bonus = min(edge_count * 0.02, 0.08)
                except Exception:
                    logger.info("Regex extraction failed, skipping", exc_info=True)
            if self.episodic_graph is not None and not _env_disabled("MNEMOSYNE_FACT_BONUS"):
                try:
                    # Check if facts from graph match query terms via set-overlap
                    cursor2 = self.conn.cursor()
                    cursor2.execute(
                        "SELECT subject, predicate, object FROM facts WHERE source_msg_id = ?",
                        (memory_id,))
                    query_word_set = {w for w in query.lower().split() if len(w) > 2}
                    match_count = 0
                    for frow in cursor2.fetchall():
                        fact_tokens = {t.lower() for t in (f"{frow['subject']} {frow['predicate']} {frow['object']}").split() if len(t) > 2}
                        if query_word_set & fact_tokens:
                            match_count += 1
                    fact_bonus = min(match_count * 0.04, 0.1)
                except Exception:
                    logger.info("Regex extraction failed, skipping", exc_info=True)
            # Binary vector voice (Phase 5): re-enabled -- binary vectors are now
            # backfilled for all episodic entries. ITS discriminability improves at
            # scale (1033 entries); clustering concern was for small synthetic sets.
            if query_bv is not None and bv is not None and not _env_disabled("MNEMOSYNE_BINARY_BONUS"):
                binary_bonus = _binary_bonus(query_bv, bv)
            else:
                binary_bonus = 0.0

            score = max(base_score, lexical * 0.8) * (0.7 + 0.3 * decay)
            score += _current_state_recency_bonus(query_words, row["content"])
            score += graph_bonus + fact_bonus + binary_bonus  # Phase 5: polyphonic bonuses
            # A literal leading-hyphen flag match ("--force") must not be
            # outranked by an ordinary occurrence of the bare word.
            score += _literal_flag_bonus(query_lower, row["content"])
            # Temporal boost (Phase 3)
            if temporal_weight > 0.0:
                t_boost = _temporal_boost(row["timestamp"], parsed_query_time, th_halflife)
                score *= (1.0 + temporal_weight * t_boost)
            # [C4] Attribute each kept row once, in FTS, vector, then
            # Kana supplement order.
            rid = row["rowid"]
            if rid in fts_results:
                _em_fts_kept += 1
            elif rid in vec_results:
                _em_vec_kept += 1
            elif rid in kana_supplement_ids:
                _em_kana_kept += 1
            _track_literal_content("episodic", row["id"], row["content"])
            results.append({
                "id": row["id"],
                "content": row["content"][:RECALL_CONTENT_CAP],
                "source": row["source"],
                "timestamp": row["timestamp"],
                "tier": "episodic",
                "score": round(score, 4),
                "keyword_score": round(lexical, 4),
                "dense_score": round(sim, 4),
                "fts_score": round(fts, 4),
                "importance": row["importance"],
                "recall_count": row["recall_count"] or 0,
                "last_recalled": row["last_recalled"],
                "recency_decay": round(decay, 4),
                "scope": row["scope"] if "scope" in row.keys() else "session",
                "author_id": row["author_id"] if "author_id" in row.keys() else None,
                "author_type": row["author_type"] if "author_type" in row.keys() else None,
                "channel_id": row["channel_id"] if "channel_id" in row.keys() else None,
                "valid_until": row["valid_until"] if "valid_until" in row.keys() else None,
                "superseded_by": row["superseded_by"] if "superseded_by" in row.keys() else None
            })

        if _explain_trace is not None and episodic_rowids:
            kana_visible = sum(row["rowid"] in kana_supplement_ids for row in _em_candidate_rows)
            _explain_trace.add_stage(
                "em_primary",
                raw_count=len(ranked_fts) + len(vec_results),
                after_filter_count=len(_em_candidate_rows) - kana_visible,
                kept_count=_em_fts_kept + _em_vec_kept,
            )
            if kana_supplement_ids:
                _explain_trace.add_stage(
                    "em_kana_supplement",
                    raw_count=len(kana_supplement_ids),
                    after_filter_count=kana_visible,
                    kept_count=_em_kana_kept,
                )

        # Fallback: if no episodic matches from vec/FTS, scan recent episodic entries
        if not episodic_rowids and not em_matches_excluded:
            _em_fallback_used = True
            # [C4] Record EM fallback firing so operators see how
            # often recall comes from the weak-signal substring path
            # rather than vec/FTS. High em_fallback_rate during a
            # benchmark means recall scores aren't measuring what
            # the experiment thinks they're measuring.
            if _track_recall:
                _recall_diag.record_fallback_used(em=True)
            cursor = self.conn.cursor()
            cursor.execute(f"""
                SELECT rowid, id, content, source, timestamp, importance, recall_count, last_recalled, valid_until, superseded_by, scope, author_id, author_type, channel_id, memory_type, binary_vector
                FROM episodic_memory
                WHERE {em_where}
                ORDER BY timestamp DESC
                LIMIT {min(EPISODIC_RECALL_LIMIT, 500)}
            """, em_params)
            _em_fallback_rows = cursor.fetchall()
            # [C4] em_fallback kept count is incremented per-row
            # inside the loop below (only rows passing the
            # relevance>0.02 threshold) so the counter reflects
            # results-attributable contributions, not scanned rows.
            for row in _em_fallback_rows:
                relevance = _lexical_relevance_for_query(lexical_query, row["content"])
                if relevance >= min_relevance:
                    decay = _recency_decay(row["timestamp"])
                    # Phase 4: configurable scoring for episodic fallback
                    kw_share = (1.0 - iw) * 0.6
                    rc_share = (1.0 - iw) * 0.4
                    base_score = relevance * kw_share + row["importance"] * iw + (relevance ** 2) * 0.08
                    score = base_score * (rc_share + (1.0 - rc_share) * decay)
                    score += _current_state_recency_bonus(query_words, row["content"])
                    # A literal leading-hyphen flag match ("--force") must not
                    # be outranked by an ordinary occurrence of the bare word.
                    score += _literal_flag_bonus(query_lower, row["content"])

                    # Phase 5: Graph + fact + binary bonuses for fallback.
                    # Gated by the same toggles as the main loop above
                    # so ablation behavior is consistent across both
                    # episodic paths.
                    graph_b = 0.0
                    fact_b = 0.0
                    binary_b = 0.0
                    if not _env_disabled("MNEMOSYNE_GRAPH_BONUS"):
                        try:
                            cursor2 = self.conn.cursor()
                            cursor2.execute(
                                "SELECT COUNT(*) FROM graph_edges WHERE source LIKE ? OR target LIKE ?",
                                (f"%{row['id']}%", f"%{row['id']}%"))
                            graph_b = min(cursor2.fetchone()[0] * 0.02, 0.08)
                        except Exception:
                            logger.info("Regex extraction failed, skipping", exc_info=True)
                    if not _env_disabled("MNEMOSYNE_FACT_BONUS"):
                        try:
                            cursor2 = self.conn.cursor()
                            cursor2.execute(
                                "SELECT subject, predicate, object FROM facts WHERE source_msg_id = ?",
                                (row["id"],))
                            q_word_set = {w for w in query.lower().split() if len(w) > 2}
                            mc = 0
                            for frow in cursor2.fetchall():
                                f_tokens = {t.lower() for t in (f"{frow['subject']} {frow['predicate']} {frow['object']}").split() if len(t) > 2}
                                if q_word_set & f_tokens:
                                    mc += 1
                            fact_b = min(mc * 0.04, 0.1)
                        except Exception:
                            logger.info("Regex extraction failed, skipping", exc_info=True)
                    # Binary vector bonus disabled (same reason as main path -- ITS clustering)
                    binary_b = 0.0
                    score += graph_b + fact_b + binary_b
                    # Temporal boost (Phase 3)
                    if temporal_weight > 0.0:
                        t_boost = _temporal_boost(row["timestamp"], parsed_query_time, th_halflife)
                        score *= (1.0 + temporal_weight * t_boost)
                    # [C4] Kept-row credit for em_fallback tier.
                    _em_fallback_kept += 1
                    _track_literal_content("episodic", row["id"], row["content"])
                    results.append({
                        "id": row["id"],
                        "content": row["content"][:RECALL_CONTENT_CAP],
                        "source": row["source"],
                        "timestamp": row["timestamp"],
                        "tier": "episodic",
                        "score": round(score, 4),
                        "keyword_score": round(relevance, 4),
                        # C30: dense_score is 0.0 by design for EM
                        # fallback rows -- they reach this loop precisely
                        # because the vec/FTS-driven episodic path
                        # produced no candidates (no `sim` is computed
                        # here). Pre-fix this line looked up
                        # `wm_vec_sims[row["id"]]` which always returned
                        # 0.0 since `row["id"]` is an episodic id, not
                        # a working-memory id -- same numeric value,
                        # misleading provenance. Now explicit.
                        "dense_score": 0.0,
                        "fts_score": 0.0,
                        "importance": row["importance"],
                        "recall_count": row["recall_count"] or 0,
                        "last_recalled": row["last_recalled"],
                        "recency_decay": round(decay, 4),
                        "scope": row["scope"] if "scope" in row.keys() else "session",
                        "author_id": row["author_id"] if "author_id" in row.keys() else None,
                        "author_type": row["author_type"] if "author_type" in row.keys() else None,
                        "channel_id": row["channel_id"] if "channel_id" in row.keys() else None,
                        "veracity": row["veracity"] if "veracity" in row.keys() else "unknown",
                        "valid_until": row["valid_until"] if "valid_until" in row.keys() else None,
                        "superseded_by": row["superseded_by"] if "superseded_by" in row.keys() else None
                    })

            if _explain_trace is not None:
                _explain_trace.add_stage(
                    "em_fallback",
                    raw_count=len(_em_fallback_rows),
                    after_filter_count=len(_em_fallback_rows),
                    kept_count=_em_fallback_kept,
                    fallback_used=True,
                )

        # Entity lookup runs before episodic candidate assembly, so apply its
        # annotation only after both primary and fallback episodic candidates
        # are present. Match the tier as well as the id: ids are not a
        # cross-tier identity contract.
        if entity_memory_ids:
            episodic_entity_ids = {row["id"] for row in em_entity_rows}
            for result in results:
                if (
                    result.get("tier") == "episodic"
                    and result["id"] in episodic_entity_ids
                ):
                    result["score"] = round(min(result["score"] * 1.3, 1.0), 4)
                    result["entity_match"] = True

        # --- Tiered degradation weighting: apply tier multiplier to episodic scores ---
        weight_map = {1: TIER1_WEIGHT, 2: TIER2_WEIGHT, 3: TIER3_WEIGHT}
        veracity_map = {"stated": STATED_WEIGHT, "inferred": INFERRED_WEIGHT,
                        "tool": TOOL_WEIGHT, "imported": IMPORTED_WEIGHT,
                        "unknown": UNKNOWN_WEIGHT}
        em_ids_for_tier = [r["id"] for r in results if r.get("tier") == "episodic"]
        # E3.a.3: pull source links in the same round trip so the dedup
        # helper can use a precomputed map instead of issuing a second
        # SELECT for the same ep ids.
        ep_summary_of_map: Dict[str, Tuple[str, ...]] = {}
        if em_ids_for_tier:
            tier_rows = _select_recall_rows_by_ids(
                self.conn,
                "SELECT id, tier, veracity, summary_of, metadata_json FROM episodic_memory WHERE id IN ({placeholders})",
                em_ids_for_tier
            )
            tier_lookup = {r["id"]: (r["tier"] or 1) for r in tier_rows}
            veracity_lookup = {r["id"]: (r["veracity"] or "unknown") for r in tier_rows}
            ep_summary_of_map = {
                row["id"]: _summary_source_ids(row["summary_of"], row["metadata_json"])
                for row in tier_rows
            }
            # A/B toggle: `MNEMOSYNE_VERACITY_MULTIPLIER=0` short-circuits
            # the multiplier so ranking depends on hybrid score alone.
            # Useful for Phase 0/1 ablation in the BEAM-recovery
            # experiment. Default ON.
            apply_veracity = not _env_disabled("MNEMOSYNE_VERACITY_MULTIPLIER")
            for r in results:
                if r.get("tier") == "episodic":
                    ep_tier = tier_lookup.get(r["id"], 1)
                    ep_veracity = veracity_lookup.get(r["id"], "unknown")
                    r["degradation_tier"] = ep_tier
                    r["veracity"] = ep_veracity
                    r["score"] *= weight_map.get(ep_tier, 1.0)
                    if apply_veracity:
                        r["score"] *= veracity_map.get(ep_veracity, UNKNOWN_WEIGHT)

        # [E4] Apply the veracity multiplier to working_memory results
        # too. Pre-E4 the multiplier was episodic-only, so per-row
        # veracity on working_memory rows (now populated by
        # remember_batch with per-row labels) had no scoring effect --
        # batch-ingested 'stated' content didn't rank above 'unknown'.
        # The row dicts already carry "veracity" from the SELECT
        # populated earlier in this function, so no second query needed.
        if not _env_disabled("MNEMOSYNE_VERACITY_MULTIPLIER"):
            for r in results:
                if r.get("tier") == "working":
                    wm_veracity = r.get("veracity") or "unknown"
                    r["score"] *= veracity_map.get(wm_veracity, UNKNOWN_WEIGHT)

        # Gap G: linear-path voice_scores parity with the polyphonic
        # engine. Each result already carries per-signal fields
        # (dense_score, fts_score, keyword_score) and ranking inputs
        # (importance, recency_decay). Collapse them into a
        # `voice_scores` dict so downstream analysis can treat linear
        # + polyphonic results uniformly when computing per-signal
        # contributions across arms. The polyphonic engine sets the
        # same field at beam.py:~3544 -- same contract, different keys
        # because the engines have different signal sources.
        for r in results:
            r.setdefault("voice_scores", {
                "vec": r.get("dense_score", 0.0),
                "fts": r.get("fts_score", 0.0),
                "keyword": r.get("keyword_score", 0.0),
                "importance": r.get("importance", 0.0),
                "recency_decay": r.get("recency_decay", 0.0),
            })

        results.sort(key=lambda x: x["score"], reverse=True)
        # E3.a.3: collapse (episodic_summary, working_memory_source)
        # duplicates before top-K truncation and recall_count attribution.
        # Post-E3 additive sleep leaves originals alongside summaries, so
        # a query matching both compounds recall_count twice per fact.
        # Pass the precomputed source map from the tier-lookup
        # SELECT above so the helper doesn't issue a redundant query.
        results = self._dedup_cross_tier_summary_links(
            results, ep_summary_of_map=ep_summary_of_map
        )
        # --- MEMORIA structured fact supplement ---
        # Treat structured facts as another candidate source, not a forced
        # top result. MEMORIA facts are regex-derived and often generic
        # (dates/sequences); they must show meaningful lexical overlap before
        # entering the result set.
        try:
            _gated_memoria = self._retrieve_gated_memoria(
                query, lexical_query=lexical_query, top_k=3
            )
            if _gated_memoria is not None:
                _memoria_result, _ctx, _memoria_relevance = _gated_memoria
                results.append({
                    "id": f"memoria_{_memoria_result['source']}",
                    "content": f"[MEMORIA {_memoria_result['source']}]\n{_ctx}",
                    "source": f"memoria_{_memoria_result['source']}",
                    "score": round(min(0.6, _memoria_relevance * 0.6), 4),
                    "tier": "memoria",
                    "fts_score": 0.0,
                    "dense_score": 0.0,
                    "keyword_score": round(_memoria_relevance, 4),
                    "importance": 0.5,
                    "timestamp": "",
                    "session_id": self.session_id,
                })
                _source_ids = [
                    sid for sid in _memoria_result.get("source_memory_ids", [])
                    if sid
                ]
                if _source_ids:
                    _src_rows = _select_recall_rows_by_ids(
                        self.conn, "SELECT id, content, source, timestamp, importance, scope, veracity "
                        "FROM working_memory WHERE id IN ({placeholders}) AND " + wm_where,
                        _source_ids, wm_params,
                    )
                    for _row in _src_rows:
                        memoria_source_id = f"memoria_source_{_row['id']}"
                        _track_literal_content(
                            "memoria_source", memoria_source_id, _row["content"]
                        )
                        results.append({
                            "id": memoria_source_id,
                            "content": _row["content"][:RECALL_CONTENT_CAP],
                            "source": _row["source"],
                            "timestamp": _row["timestamp"],
                            "tier": "memoria_source",
                            "score": round(min(0.59, 0.2 + _memoria_relevance * 0.8), 4),
                            "fts_score": 0.0,
                            "dense_score": 0.0,
                            "keyword_score": round(_memoria_relevance, 4),
                            "importance": _row["importance"],
                            "scope": _row["scope"] if "scope" in _row.keys() else "session",
                            "veracity": _row["veracity"] if "veracity" in _row.keys() else "unknown",
                            "source_memory_id": _row["id"],
                        })
                results.sort(key=lambda x: x["score"], reverse=True)
        except Exception:
            pass  # MEMORIA retrieval is best-effort

        if len(query_words) >= 4 and len(results) > top_k:
            # Multi-aspect questions often need several rows, not five variants
            # of one aspect. Greedily prefer rows that add not-yet-covered exact
            # query terms while keeping the underlying score as the base signal.
            selected = []
            covered: Set[str] = set()
            pool = list(results)
            q_word_set = set(_expanded_query_tokens(query_words))
            while pool and len(selected) < top_k:
                best_idx = max(
                    range(len(pool)),
                    key=lambda i: (
                        pool[i].get("score", 0.0)
                        + 0.06 * len(set(_recall_tokens(pool[i].get("content", "").lower())) & q_word_set - covered)
                    ),
                )
                picked = pool.pop(best_idx)
                selected.append(picked)
                covered.update(set(_recall_tokens(picked.get("content", "").lower())) & q_word_set)
            results = selected + pool

        # Literal CLI flags are a selection invariant, not a fixed score
        # bonus. Reject candidates that expose only a bare flag component
        # ("force" for "--force") after every linear candidate source has
        # contributed and before top-K truncation. Candidate assembly already
        # has the full persisted content, so retain references in a local side
        # map instead of querying SQLite again or changing the public result
        # shape. The polyphonic feature-mode path returns above and
        # intentionally keeps its separate contract.
        filtered_results = []
        for result in results:
            literal_content = literal_candidate_content.get(
                (result.get("tier"), result.get("id")),
                result.get("content", ""),
            )
            if (not query_has_literal_flag
                    or not _is_bare_literal_flag_collision(query_lower, literal_content)):
                filtered_results.append(result)
        results = filtered_results
        _ranked_results_for_explain = list(results) if _explain_trace is not None else None
        final_results = results[:top_k]

        # --- Recall tracking: increment counts + set last_recalled ---
        now_iso = datetime.now(timezone.utc).replace(tzinfo=None).isoformat()
        wm_ids = [r["id"] for r in final_results if r.get("tier") == "working"]
        em_ids = [r["id"] for r in final_results if r.get("tier") == "episodic"]
        cursor = self.conn.cursor()
        if channel_id:
            rec_scope = _session_scope_filter("channel_id", cross_session=cross_session)
        elif author_id or author_type:
            rec_scope = "(1=1)"
        else:
            rec_scope = _session_scope_filter(cross_session=cross_session)
        rec_scope_params = []
        if channel_id:
            rec_scope_params = _session_scope_params(self.session_id, channel_id, cross_session=cross_session)
        elif not (author_id or author_type):
            rec_scope_params = _session_scope_params(self.session_id, cross_session=cross_session)
        if _track_recall and (wm_ids or em_ids):
            conn = self.conn
            with _recall_credit_transaction(conn):
                for table, ids in (("working_memory", wm_ids), ("episodic_memory", em_ids)):
                    for chunk in _recall_id_batches(conn, ids, 1 + len(rec_scope_params)):
                        placeholders = ",".join("?" * len(chunk))
                        cursor.execute(f"""
                            UPDATE {table}
                            SET recall_count = recall_count + 1, last_recalled = ?
                            WHERE id IN ({placeholders}) AND {rec_scope}
                        """, (now_iso, *chunk, *rec_scope_params))

        if _track_recall:
            # [C4] Final tier-attribution records. Each counter holds the
            # number of kept rows attributed to that tier on this call.
            # Summing across tiers gives total kept rows for the call.
            # `truly_empty` is gated on whether ANY layer (primary OR
            # fallback) produced candidates -- distinct from "final
            # results empty after top_k slicing / post-filter dropouts."
            _recall_diag.record_tier_hits("wm_fts", _wm_fts_kept)
            _recall_diag.record_tier_hits("wm_vec", _wm_vec_kept)
            _recall_diag.record_tier_hits("wm_fallback", _wm_fallback_kept)
            _recall_diag.record_tier_hits("em_fts", _em_fts_kept)
            _recall_diag.record_tier_hits("em_vec", _em_vec_kept)
            _recall_diag.record_tier_hits("em_fallback", _em_fallback_kept)
            # truly_empty = final results empty AND no tier attributed
            # a kept row. Distinguishes "post-filter dropouts" (some
            # tier counted hits but they got filtered) from "no signal
            # anywhere" (zero kept across all tiers). top_k=0 callers
            # also land here, but that's an artifact of the caller's
            # choice, not a recall failure -- operators wanting to
            # exclude artifact cases can check top_k > 0 from their
            # side.
            _total_kept = (
                _wm_fts_kept + _wm_vec_kept + _wm_fallback_kept
                + _em_fts_kept + _em_vec_kept + _em_kana_kept + _em_fallback_kept
            )
            _truly_empty = (len(final_results) == 0) and (_total_kept == 0)
            _recall_diag.record_call(truly_empty=_truly_empty)

        # [Fact Recall Integration] Optionally merge LLM-extracted facts
        # into the standard recall output. Gated behind
        # MNEMOSYNE_FACT_RECALL_ENABLED=1 for backward compatibility.
        # Filtered calls use the source memories' write metadata and visibility.
        if os.environ.get("MNEMOSYNE_FACT_RECALL_ENABLED", "0") == "1":
            try:
                fact_rows = self.fact_recall(
                    query, top_k=max(top_k, 10), from_date=from_date, to_date=to_date,
                    source=source, veracity=veracity, memory_type=memory_type,
                    channel_id=channel_id, author_id=author_id, author_type=author_type,
                    _cross_session=cross_session,
                )
                for fr in fact_rows:
                    if _is_bare_literal_flag_collision(query_lower, fr["content"]):
                        continue
                    # Dedup against existing results by content hash
                    content_hash = hashlib.md5(fr["content"].encode()).hexdigest()
                    if content_hash in {hashlib.md5(r["content"].encode()).hexdigest() for r in final_results}:
                        continue
                    final_results.append({
                        "id": f"cf_{fr['fact_id']}",
                        "content": fr["content"],
                        "score": fr["score"] * 0.9,  # slight discount vs direct memory
                        "source": "fact_recall",
                        "tier": "fact",
                        "fact": {"subject": fr["subject"], "predicate": fr["predicate"]},
                    })
                # Re-sort by score descending
                final_results.sort(key=lambda x: x["score"], reverse=True)
                # Re-apply top_k cap
                final_results = final_results[:top_k]
            except Exception:
                logger.debug("fact recall integration failed (non-fatal)", exc_info=True)

        # Attached after ranking so that every linear episodic producer
        # reports the stored value, including an explicit NULL.
        self._attach_episodic_trust(final_results)

        if _explain_trace is not None:
            _explain_trace.set_embedding(
                available=embeddings_available,
                computed=query_embedding_computed,
                refusal=_embeddings.policy_refusal_message(),
            )
            _explain_trace.add_ranked_candidates(
                _ranked_results_for_explain or [], final_results,
                wm_dense_candidate_ids=wm_vec_sims if wm_dense_search_completed else None,
            )
            return {
                "query": query,
                "top_k": top_k,
                "engine": "linear",
                "results": _cap_recall_results(final_results),
                "explain": _explain_trace.to_dict(),
            }

        # [Recall provenance] Persistent query->result-ids audit line
        # (JSONL at <db>.recall_provenance.jsonl, one file per db).
        # Opt-in via env flag, read per call (same pattern as the
        # polyphonic flag above) so operators can toggle without
        # rebuilding BeamMemory. append_recall_provenance never raises;
        # the default is OFF so no surprise disk writes. explain=True
        # intentionally excluded: its trace object above is already
        # the audit surface for that call. Linear path only:
        # enhanced/polyphonic return before this point.
        # Internal delegation (recall_enhanced) passes _skip_provenance=True
        # so its expanded query + doubled top_k are not mislogged.
        # An untracked recall is read-only and must not record the query.
        if (_track_recall and not _skip_provenance
                and os.environ.get("MNEMOSYNE_RECALL_PROVENANCE", "0") == "1"):
            append_recall_provenance(str(self.db_path), query, final_results, top_k)

        return _cap_recall_results(final_results)

    # Bump whenever the enhanced-recall candidate or ranking algorithm changes
    # so entries cached under an older digest are not reused. Part of the
    # hashed payload; the opaque key keeps the "v2:" prefix because QueryCache's
    # opaque-path recognition (_OPAQUE_V2_KEY_RE) keys off that prefix.
    # 16: clamp future-dated recency ages before exponentiation.
    # 17: strongest eligible graph traversal and scoped active-seed selection.
    # 18: local embedding input caps and effective cap policy in cache keys.
    # 19: Cyrillic ё/е folding in fallback candidates and scores.
    # 20: Bounded CJK supplement for linear working-memory recall.
    # 21: UTC-Z timestamps remain temporally eligible on Python 3.10.
    # 22: polyphonic voices return the requested top_k.
    # 23: Han FTS indexing and mixed-query admission.
    # 24: Recover unranked Han expansion hits in the working-memory supplement.
    # 25: Count regular matches toward CJK supplement saturation.
    # 26: Recover eligible Kana substrings alongside episodic FTS hits.
    # 27: Count visible episodic FTS hits toward Kana supplement capacity.
    # 28: Include the entire final day of a date-filtered recall.
    # 29: Apply write-date and source filters to episodic fact matches.
    # 30: Apply write-date and source filters to the opt-in fact merge.
    # 31: Filter linear FTS candidates by eligibility before the pool limit.
    # 32: Preserve FTS fallback routing when every ranked match is excluded.
    # 33: Preserve relevant long notes when opt-in CJK bigram scoring is enabled.
    # 34: Apply veracity and memory_type filters across linear FTS, episodic facts, and opt-in fact recall.
    # Recheck the actual predecessor before each semantic integration.
    # 36: Episodic results carry the stored trust_tier.
    _ENHANCED_RECALL_CACHE_VERSION = 36
    # NOTE: the key carries the env MNEMOSYNE_VEC_TYPE, not the table's
    # live DDL type — a reindex under a different type without a version
    # bump serves stale admission/ranking. Reindex flows must bump.

    def _enhanced_recall_cache_key(
        self,
        *,
        original_query: str,
        expanded_query: str,
        top_k: int,
        runtime: Any,
        use_weibull: bool,
        use_mmr: bool,
        use_intent: bool,
        use_synonyms: bool,
        use_associative: bool,
        associative_depth: int,
        mmr_lambda: float,
        recall_kwargs: Dict[str, Any],
        weights: Optional[tuple[float, float, float]] = None,
    ) -> str:
        """Build a versioned opaque key for one effective enhanced request."""
        def canonicalize(value: Any) -> Any:
            if isinstance(value, datetime):
                return _normalize_datetime_utc(value).isoformat()
            if isinstance(value, Path):
                return str(value.resolve())
            if isinstance(value, dict):
                return {str(key): canonicalize(val) for key, val in value.items()}
            if isinstance(value, (list, tuple)):
                return [canonicalize(item) for item in value]
            if isinstance(value, set):
                return sorted(canonicalize(item) for item in value)
            if isinstance(value, float):
                return value if math.isfinite(value) else None
            if value is None or isinstance(value, (str, int, bool)):
                return value
            return str(value)

        if weights is None:
            raw_weights = (
                recall_kwargs.get("vec_weight"),
                recall_kwargs.get("fts_weight"),
                recall_kwargs.get("importance_weight"),
            )
            resolved_weights = _resolve_recall_weights(*raw_weights).as_tuple()
            if (all(weight is None for weight in raw_weights)
                    and use_intent
                    and os.environ.get("MNEMOSYNE_QUERY_INTENT", "0") == "1"
                    and classify_intent is not None and adjust_weights is not None):
                try:
                    resolved_weights = _normalize_recall_weight_values(
                        *adjust_weights(
                            base_vec=resolved_weights[0],
                            base_fts=resolved_weights[1],
                            base_importance=resolved_weights[2],
                            intent=classify_intent(expanded_query),
                        )
                    ).as_tuple()
                except Exception:
                    logger.debug("query intent adjustment failed while building cache key", exc_info=True)
        else:
            resolved_weights = weights

        temporal_halflife = _resolve_temporal_halflife(recall_kwargs.get("temporal_halflife"))
        effective_recall_kwargs = dict(recall_kwargs)
        if "temporal_halflife" in effective_recall_kwargs:
            effective_recall_kwargs["temporal_halflife"] = temporal_halflife

        # The vec store's durable regime (user_version legacy bit) belongs
        # in the key material: recall() routes legacy stores through the
        # full-scan blob path with different candidate admission than the
        # KNN path, and a pure-store result must not be replayed after the
        # store is classified legacy (or after a reindex clears the bit).
        # A marker read failure must BYPASS caching entirely (None), never
        # fall back to a bit-less key that collides with a pure-store one.
        try:
            _uv = self.conn.execute("PRAGMA user_version").fetchone()[0]
            # The routing boundary is the normalized-format marker: its
            # ABSENCE means recall() routes through the conservative
            # full-scan path (different candidate admission than KNN).
            # Same predicate as _classify_vec_store_regime: conservative
            # when the historical legacy bit is set OR the marker is
            # absent — key material and routing can never drift.
            _vec_store_legacy = bool(_uv & 0x10000000) or not bool(
                _uv & _VEC_NORM_BIT
            )
        except Exception as exc:
            _warn_vec_store_unknown_once()
            logger.debug(
                "enhanced-recall cache: user_version read failed (%s); "
                "caching disabled for this call", type(exc).__name__,
            )
            return None

        db_namespace = str(self.db_path.resolve())
        payload = {
            "version": self._ENHANCED_RECALL_CACHE_VERSION,
            "vec_store_legacy": _vec_store_legacy,
            "db_namespace": hashlib.sha256(db_namespace.encode("utf-8")).hexdigest(),
            "query": {"original": original_query, "expanded": expanded_query},
            "scope": {
                "session_id": self.session_id,
                "cross_session": bool(runtime.cross_session),
            },
            "top_k": top_k,
            "recall_kwargs": canonicalize(effective_recall_kwargs),
            "resolved": {
                "weights": resolved_weights,
                "embedding_input_caps": tuple(max(0, cap) for cap in _embeddings._embedding_caps()),
                "temporal_halflife": temporal_halflife,
                "recency_halflife": RECENCY_HALFLIFE_HOURS,
                "veracity_weights": {
                    "stated": STATED_WEIGHT,
                    "inferred": INFERRED_WEIGHT,
                    "tool": TOOL_WEIGHT,
                    "imported": IMPORTED_WEIGHT,
                    "unknown": UNKNOWN_WEIGHT,
                },
            },
            "enhanced": {
                "weibull": use_weibull,
                "mmr": use_mmr,
                "intent": use_intent,
                "synonyms": use_synonyms,
                "associative": use_associative,
                "associative_depth": associative_depth,
                "mmr_lambda": mmr_lambda,
            },
            # Keep every dynamic recall mode in the material.  This is
            # intentionally conservative: a harmless extra miss is preferable
            # to returning a result ranked by a different active pipeline.
            "active": {
                "weibull_module": weibull_boost is not None,
                "mmr_module": mmr_rerank is not None,
                "intent_modules": classify_intent is not None and adjust_weights is not None,
                "synonym_module": expand_query is not None,
                "associative_graph": self.episodic_graph is not None,
                "embeddings_available": _embeddings.available(),
                "em_vec_admit": EM_VEC_ADMIT,
                "wm_cjk_bigram": _wm_cjk_bigram_enabled(),
                "wm_vec_weight": _wm_vec_weight(),
                "wm_sem_gate": _wm_sem_gate(),
                "recall_content_cap": RECALL_CONTENT_CAP,
                "embedding_model": getattr(_embeddings, "_DEFAULT_MODEL", None),
                "embedding_dimension": getattr(_embeddings, "EMBEDDING_DIM", None),
                "embedding_query_prefix": os.environ.get("MNEMOSYNE_EMBEDDING_QUERY_PREFIX", ""),
                "beam_optimizations": _BEAM_MODE,
                # Invalidate cached polyphonic entries predating gated RRF
                # fusion, weighted diversity and the duplicate refill (#1283).
                # Keep linear keys stable.
                "polyphonic_recall": (
                    "gated_memoria_weighted_rrf_refill"
                    if os.environ.get("MNEMOSYNE_POLYPHONIC_RECALL", "0") == "1"
                    else False
                ),
                "query_intent": os.environ.get("MNEMOSYNE_QUERY_INTENT", "0") == "1",
                # Invalidate the old permissive fallback only for cached
                # recall with the optional fact arm enabled.
                "fact_recall": (
                    "strict_raw_fallback" if os.environ.get("MNEMOSYNE_FACT_RECALL_ENABLED", "0") == "1"
                    else False
                ),
                "lenient_fact_match": _env_truthy("MNEMOSYNE_LENIENT_FACT_MATCH"),
                "graph_bonus": not _env_disabled("MNEMOSYNE_GRAPH_BONUS"),
                "fact_bonus": not _env_disabled("MNEMOSYNE_FACT_BONUS"),
                "binary_bonus": not _env_disabled("MNEMOSYNE_BINARY_BONUS"),
                "veracity_multiplier": not _env_disabled("MNEMOSYNE_VERACITY_MULTIPLIER"),
                "cross_tier_dedup": not _env_disabled("MNEMOSYNE_CROSS_TIER_DEDUP"),
                "vec_type": VEC_TYPE,
                "recall_stopwords": sorted(_extra_recall_stopwords),
                "episodic_recall_limit": EPISODIC_RECALL_LIMIT,
                "tier_days": (TIER2_DAYS, TIER3_DAYS),
                "tier_weights": (TIER1_WEIGHT, TIER2_WEIGHT, TIER3_WEIGHT),
            },
        }
        material = json.dumps(canonicalize(payload), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        # Staged FTS candidate membership/order changed (#896), so pre-change
        # opaque cache entries can contain candidates the current pipeline
        # would not select. _ENHANCED_RECALL_CACHE_VERSION is part of the
        # hashed payload; bumping it guarantees those entries are never reused.
        # The "v2:" prefix stays fixed because QueryCache's opaque-path
        # recognition keys off that exact prefix.
        return "v2:" + hashlib.sha256(material.encode("utf-8")).hexdigest()

    def _cached_recall_rows_active(self, results: List[Dict]) -> bool:
        """Validate cached working and episodic hits against the memory bank.

        Other connections can retain an in-memory hit or finish persisting a
        pre-commit result after the writer clears the shared cache database.
        """
        now = datetime.now(timezone.utc).isoformat()
        for tier in ("working", "episodic"):
            ids = {row["id"] for row in results if row.get("tier") == tier}
            if not ids:
                continue
            try:
                active = _select_recall_rows_by_ids(
                    self.conn,
                    f"""SELECT id FROM {tier}_memory WHERE id IN ({{placeholders}})
                        AND superseded_by IS NULL
                        AND (valid_until IS NULL OR julianday(valid_until) > julianday(?))""",
                    ids, (now,),
                )
            except sqlite3.Error:
                return False
            if len(active) != len(ids):
                return False
        return True

    @_embeddings._embedding_cap_snapshot()
    def recall_enhanced(self, query: str, top_k: int = 40, *,
                        use_cache: bool = True,
                        use_weibull: bool = True,
                        use_mmr: bool = True,
                        use_intent: bool = True,
                        use_synonyms: bool = True,
                        use_associative: bool = False,
                        associative_depth: int = 1,
                        mmr_lambda: float = 0.7,
                        **kwargs) -> List[Dict]:
        """
        Enhanced recall with all enhanced recall features.

        Wraps the existing recall() pipeline and adds:
        - Query intent classification, adjusted vec/fts/importance weights
        - Synonym expansion, broader FTS5/vector matching
        - Weibull decay, per-memory-type temporal scoring
        - MMR re-ranking, diversity optimization
        - Query cache, 5-tier semantic caching
        - Associative retrieval, graph-traversal for related memories

        Feature-gated by MNEMOSYNE_ENHANCED_RECALL=1 for backward compatibility.
        Without the flag, falls through to original recall() unchanged.
        """
        import os as _os
        if _os.environ.get("MNEMOSYNE_ENHANCED_RECALL", "0") != "1":
            return self.recall(query, top_k=top_k, **kwargs)

        # A caller-owned snapshot may not match the shared cache generation.
        use_cache = use_cache and not self.conn.in_transaction
        # Cached fact results do not carry the source rows needed to recheck
        # eligibility after a source expires, including expiry without a write.
        if (
            _os.environ.get("MNEMOSYNE_FACT_RECALL_ENABLED") == "1"
            and _os.environ.get("MNEMOSYNE_POLYPHONIC_RECALL") != "1"
            and any(kwargs.get(name) for name in (
                "from_date", "to_date", "source", "veracity", "memory_type",
                "channel_id", "author_id", "author_type",
            ))
        ):
            use_cache = False

        original_query = query
        expanded_query = query
        if "temporal_halflife" in kwargs:
            kwargs["temporal_halflife"] = _resolve_temporal_halflife(kwargs["temporal_halflife"])
        raw_weights = (
            kwargs.get("vec_weight"),
            kwargs.get("fts_weight"),
            kwargs.get("importance_weight"),
        )
        weight_snapshot = _resolve_recall_weights(*raw_weights)
        intent_adjusted_weights = False

        # 1. Query intent classification
        if (all(weight is None for weight in raw_weights)
                and use_intent and classify_intent is not None):
            intent = classify_intent(query)
            if intent.category != "general" and adjust_weights is not None:
                vw, fw, iw = adjust_weights(
                    base_vec=weight_snapshot.vec,
                    base_fts=weight_snapshot.fts,
                    base_importance=weight_snapshot.importance,
                    intent=intent,
                )
                weight_snapshot = _normalize_recall_weight_values(vw, fw, iw)
                intent_adjusted_weights = True
                kwargs["vec_weight"] = weight_snapshot.vec
                kwargs["fts_weight"] = weight_snapshot.fts
                kwargs["importance_weight"] = weight_snapshot.importance

        # 2. Synonym expansion
        if use_synonyms and expand_query is not None:
            expanded_query = expand_query(query)

        if (not intent_adjusted_weights
                and all(weight is None for weight in raw_weights)
                and use_intent
                and os.environ.get("MNEMOSYNE_QUERY_INTENT", "0") == "1"
                and classify_intent is not None and adjust_weights is not None):
            try:
                vw, fw, iw = adjust_weights(
                    base_vec=weight_snapshot.vec,
                    base_fts=weight_snapshot.fts,
                    base_importance=weight_snapshot.importance,
                    intent=classify_intent(expanded_query),
                )
                weight_snapshot = _normalize_recall_weight_values(vw, fw, iw)
            except Exception:
                logger.debug("query intent adjustment failed while resolving enhanced weights", exc_info=True)

        # The opaque cache key contains raw recall kwargs too.  Store the
        # effective finite snapshot there, so an explicit ``inf``/``nan``
        # cannot enter key material even though it was safely defaulted above.
        kwargs["vec_weight"] = weight_snapshot.vec
        kwargs["fts_weight"] = weight_snapshot.fts
        kwargs["importance_weight"] = weight_snapshot.importance

        # 3. Query cache check.  Opaque v3 keys use QueryCache's exact-only
        # path, so no semantic tier can reuse a different effective request.
        runtime = resolve_beam_runtime()
        explain = bool(kwargs.get("explain", False))
        cache_key = self._enhanced_recall_cache_key(
            original_query=original_query,
            expanded_query=expanded_query,
            top_k=top_k,
            runtime=runtime,
            use_weibull=use_weibull,
            use_mmr=use_mmr,
            use_intent=use_intent,
            use_synonyms=use_synonyms,
            use_associative=use_associative,
            associative_depth=associative_depth,
            mmr_lambda=mmr_lambda,
            recall_kwargs=kwargs,
            weights=weight_snapshot.as_tuple(),
        )
        cache_obj = None
        cached = None
        cache_generation = None
        if (cache_key is not None and use_cache and not explain
                and QueryCache is not None):
            if not hasattr(self, '_query_cache'):
                cache_db = self.db_path.parent / "query_cache.db"
                self._query_cache = QueryCache(db_path=cache_db)
            cache_obj = self._query_cache
            cache_generation = cache_obj.snapshot_generation()
            cached = cache_obj.get_opaque(cache_key)

        if cached is not None and self._cached_recall_rows_active(cached):
            # ``top_k`` is part of the v2 digest, so truncating here would
            # make a hit differ from the cached pipeline result (notably when
            # associative retrieval appends related memories after top-k).
            return _cap_recall_results(cached)

        # 4. Run base recall with expanded query
        results = self.recall(
            expanded_query,
            top_k=top_k * 2,
            _cross_session=runtime.cross_session,
            _resolved_weights=weight_snapshot,
            _skip_provenance=True,
            **kwargs,
        )
        if explain:
            return results

        # 5. Weibull re-scoring (if not already using temporal_weight)
        if use_weibull and weibull_boost is not None:
            temporal_weight = kwargs.get("temporal_weight", 0.0)
            if temporal_weight == 0.0:
                memory_types = {}
                wm_ids = [r["id"] for r in results if r.get("tier") == "working"]
                em_ids = [r["id"] for r in results if r.get("tier") == "episodic"]
                if wm_ids:
                    rows = _select_recall_rows_by_ids(
                        self.conn, "SELECT id, memory_type FROM working_memory WHERE id IN ({placeholders})",
                        wm_ids
                    )
                    for row in rows:
                        memory_types[row["id"]] = row["memory_type"]
                if em_ids:
                    rows = _select_recall_rows_by_ids(
                        self.conn, "SELECT id, memory_type FROM episodic_memory WHERE id IN ({placeholders})",
                        em_ids
                    )
                    for row in rows:
                        memory_types[row["id"]] = row["memory_type"]

                from datetime import datetime as _dt
                now = _dt.now()
                for r in results:
                    memory_type = memory_types.get(r["id"], r.get("memory_type", "general"))
                    if not memory_type or memory_type == "unknown":
                        memory_type = "general"
                    wb = weibull_boost(
                        r.get("timestamp"), now,
                        memory_type=memory_type,
                    )
                    r["score"] = round(r["score"] * 0.7 + wb * 0.3, 4)
                    r["weibull_boost"] = round(wb, 4)
                    r["memory_type"] = memory_type

        # 6. MMR diversity re-ranking
        if use_mmr and mmr_rerank is not None and len(results) > 1:
            results = mmr_rerank(results, lambda_param=mmr_lambda, top_k=top_k * 2)

        # 7. Sort by score and take top results
        results.sort(key=lambda x: x.get("score", 0), reverse=True)
        results = results[:top_k]

        # 8. Associative retrieval via graph traversal
        if use_associative and self.episodic_graph is not None:
            try:
                existing_ids = {r["id"] for r in results}
                assoc_ids = set()
                assoc_results = []
                for r in results[:5]:
                    related = self.episodic_graph.find_related_memories(
                        r["id"], depth=associative_depth
                    )
                    for rel in related:
                        mid = rel["memory_id"]
                        if mid not in existing_ids and mid not in assoc_ids:
                            assoc_ids.add(mid)
                            assoc_results.append({
                                "id": mid,
                                "content": f"[Associative: {rel.get('edge_type', 'related')}]",
                                "source": "associative",
                                "score": round(rel.get("weight", 0.3), 4),
                                "tier": "associative",
                                "timestamp": "",
                                "importance": 0.3,
                                "keyword_score": 0.0,
                                "dense_score": 0.0,
                                "fts_score": 0.0,
                                "recall_count": 0,
                                "last_recalled": None,
                                "recency_decay": 0.0,
                                "associative": True,
                                "connecting_edge": rel.get("edge_type", "related"),
                                "assoc_depth": rel.get("depth", 1),
                            })
                results.extend(assoc_results[:5])
            except Exception:
                logger.info("Regex extraction failed, skipping", exc_info=True)

        # 9. Cap after all augmentation, before persistence and public return.
        results = _cap_recall_results(results)

        # 10. Cache results only when no concurrent forget/invalidation has
        # advanced the cache generation since base recall began.
        if cache_obj is not None:
            cache_obj.put_opaque(cache_key, results, expected_generation=cache_generation)

        return results

    def _dedup_cross_tier_summary_links(
        self,
        results: List[Dict],
        *,
        ep_summary_of_map: Optional[Dict[str, Tuple[str, ...]]] = None,
    ) -> List[Dict]:
        """E3.a.3: drop the lower-scored side of any (episodic_summary,
        working_memory_sources) cluster where both surface in the same recall.

        Pre-E3, `sleep()` DELETEd source `working_memory` rows when creating
        a summary, so dual-surface duplication couldn't happen. Post-E3
        (additive sleep), sources survive alongside summaries by design.
        A recall whose query matches both raw and summary text ranks them
        side-by-side AND compounds `recall_count` twice for the same
        logical fact -- the row's history boost double-counts on every call.

        Dedup rule (per-cluster, not per-edge):
          - For each episodic row with source links, collect the
            wm_ids it covers that are also present in `results`.
          - If the ep's score is >= the score of EVERY covered wm in
            results, drop those wms and keep the ep (summary wins the
            whole cluster).
          - Otherwise -- some covered wm beats the ep -- drop the ep and
            keep all covered wms (sources win; the dropped ep no longer
            represents those wms in the result set).

        Per-cluster decisions avoid the per-edge bug where a wm could
        lose to a summary that itself was being dropped by a different
        wm. Example fixed by this shape: ep covers wm-1 (0.9) + wm-2 (0.3)
        with ep at 0.6. Per-edge would drop ep (lost to wm-1) AND wm-2
        (lost to ep) -- but wm-2's representative ep is itself gone, so
        wm-2 was being dropped against a phantom. Per-cluster correctly
        keeps both wms.

        Ties (ep_score == wm_score) keep the episodic side (later-stage
        representation; matches polyphonic engine's diversity-rerank
        posture). The comparison runs on the post-multiplier `score`
        field, so the dedup decision reflects the rank the user would
        have seen.

        Preserves input order on retained rows. Returns the input list
        unchanged (same object) if no episodic rows are present or no
        summary_of linkage exists.

        Args:
            results: scored row dicts; each carries `id`, `tier`, `score`.
            ep_summary_of_map: optional precomputed `{ep_id: source_ids}`
                from a caller that already SELECT-ed `episodic_memory`
                rows. When provided, skips the helper's own SELECT -- keeps
                a single source of truth and avoids one round-trip per
                recall on paths that have already fetched the data.

        Caller pattern: linear path passes the tier-lookup SELECT's
        precomputed source links; the polyphonic path lets the helper
        do its own SELECT since it has no prior per-ep query.

        Caveats:
          - Does NOT dedup ep ↔ ep (two summaries covering overlapping
            wm sets). `sleep()` doesn't re-summarize already-consolidated
            rows by design (it skips `consolidated_at IS NOT NULL` per
            E3), so this is rare in practice. If it happens via external
            re-consolidation tooling, both summaries survive.
          - The summary_of SELECT and the subsequent recall_count UPDATE
            are NOT wrapped in a single transaction. A concurrent
            `sleep()` / `forget()` between them could yield stale linkage
            data. Acceptable under SQLite WAL + busy_timeout: the worst
            case is a one-call dedup miss, not data loss.

        A/B toggle: `MNEMOSYNE_CROSS_TIER_DEDUP=0` disables the dedup,
        returning the input list unchanged. Used by the BEAM-recovery
        Phase 4 ablation to isolate the dedup's contribution.
        """
        if _env_disabled("MNEMOSYNE_CROSS_TIER_DEDUP"):
            return results
        ep_ids = [r["id"] for r in results if r.get("tier") == "episodic"]
        if not ep_ids:
            return results

        # Build summary_map from either precomputed map or own SELECT.
        summary_map: Dict[str, set] = {}
        if ep_summary_of_map is not None:
            for ep_id in ep_ids:
                wm_ids = set(ep_summary_of_map.get(ep_id, ()))
                if wm_ids:
                    summary_map[ep_id] = wm_ids
        else:
            rows = _select_recall_rows_by_ids(
                self.conn,
                "SELECT id, summary_of, metadata_json FROM episodic_memory WHERE id IN ({placeholders})",
                ep_ids,
            )
            for row in rows:
                wm_ids = set(_summary_source_ids(row["summary_of"], row["metadata_json"]))
                if wm_ids:
                    summary_map[row["id"]] = wm_ids

        if not summary_map:
            return results

        # Per-tier score lookups disambiguate cross-tier id collisions
        # (theoretically possible since `id TEXT PRIMARY KEY` is per-table).
        wm_scores = {r["id"]: r.get("score", 0.0) for r in results
                     if r.get("tier") == "working"}
        wm_keyword_scores = {r["id"]: r.get("keyword_score", 0.0) for r in results
                             if r.get("tier") == "working"}
        ep_scores = {r["id"]: r.get("score", 0.0) for r in results
                     if r.get("tier") == "episodic"}
        drop_wm_ids: set = set()
        drop_ep_ids: set = set()

        for ep_id, covered_wm_ids in summary_map.items():
            if ep_id not in ep_scores:
                continue
            ep_score = ep_scores[ep_id]
            # Filter to wms actually present in results.
            present_wms = [w for w in covered_wm_ids if w in wm_scores]
            if not present_wms:
                continue
            # Per-cluster: ep wins only if it beats or ties EVERY present wm.
            # Exception: an exact/distinctive query hit on the raw working row
            # keeps the original recallable after additive sleep.
            exact_source_hit = any(wm_keyword_scores.get(w, 0.0) >= 0.95 for w in present_wms)
            ep_wins_cluster = (not exact_source_hit) and all(ep_score >= wm_scores[w] for w in present_wms)
            if ep_wins_cluster:
                drop_wm_ids.update(present_wms)
            else:
                drop_ep_ids.add(ep_id)

        if not (drop_wm_ids or drop_ep_ids):
            return results

        return [
            r for r in results
            if not (
                (r.get("tier") == "working" and r["id"] in drop_wm_ids)
                or (r.get("tier") == "episodic" and r["id"] in drop_ep_ids)
            )
        ]

    # ── Phase NAI-0: Context Formatting ────────────────────────────

    def _sandwich_order(self, results: List[Dict], top_k: int = 10) -> dict:
        """Sort by score and partition into high/medium/closing for sandwich ordering.

        U-shaped attention: LLMs pay most attention to first AND last items.
        High-scored facts go first, medium in the middle, high-scored again at end.
        """
        scored = sorted(results, key=lambda r: r.get("score", 0), reverse=True)
        high = [r for r in scored if r.get("score", 0) > 0.7][:3]
        medium = [r for r in scored if 0.3 < r.get("score", 0) <= 0.7][:5]
        # Closing: last few high-scored items (not already in high)
        closing_pool = [r for r in scored if r not in high][:3]
        closing = closing_pool if closing_pool else high[:2]
        return {"high": high, "medium": medium, "closing": closing}

    def _fact_line(self, result: Dict) -> str:
        """Clean one-line fact: 'User prefers dark mode (2026-05-09, user, c:0.9)'"""
        content = (result.get("content") or "")[:200].strip()
        ts_raw = result.get("timestamp") or ""
        ts = ts_raw[:10] if ts_raw else "?"
        source = result.get("source", "unknown")
        score = result.get("score") or result.get("importance") or 0
        return f"{content} ({ts}, {source}, c:{score:.1f})"

    def format_context(self, results: List[Dict], format: str = "bullet") -> str:
        """Format recall results as structured context for LLM injection.

        Args:
            results: List of recall result dicts (from recall() or polyphonic recall)
            format: 'bullet' (default) for markdown bullets, 'json' for structured JSON

        Returns:
            Formatted context string ready for LLM prompt injection.
        """
        sandwich = self._sandwich_order(results)

        if format == "json":
            return self._format_context_json(sandwich)
        return self._format_context_bullet(sandwich)

    def _format_context_json(self, sandwich: dict) -> str:
        """JSON structured context with sandwich ordering."""
        import json as _json
        context = {
            "top_facts": [self._fact_line(r) for r in sandwich["high"]],
            "supporting_context": [self._fact_line(r) for r in sandwich["medium"]],
            "recent_memories": [self._fact_line(r) for r in sandwich["closing"]],
            "total_memories": sum(len(v) for v in sandwich.values()),
        }
        return _json.dumps(context, indent=2, ensure_ascii=False)

    def _format_context_bullet(self, sandwich: dict) -> str:
        """Bullet-point context with sandwich ordering (U-shaped attention).

        Highest-scored first, medium middle, high-scored again at end.
        """
        lines = []
        lines.append("## Top Facts")
        for r in sandwich["high"]:
            lines.append(f"- {self._fact_line(r)}")
        if sandwich["medium"]:
            lines.append("")
            lines.append("## Supporting Context")
            for r in sandwich["medium"]:
                lines.append(f"- {self._fact_line(r)}")
        if sandwich["closing"]:
            lines.append("")
            lines.append("## Recent Signals")
            for r in sandwich["closing"]:
                lines.append(f"- {self._fact_line(r)}")
        total = sum(len(v) for v in sandwich.values())
        lines.append(f"\n_({total} memories retrieved)_")
        return "\n".join(lines)

    def _attach_episodic_trust(self, results: List[Dict]) -> None:
        """Copy each episodic result's stored ``trust_tier`` onto it."""
        ids = [r["id"] for r in results if r.get("tier") == "episodic"]
        if not ids:
            return
        # Large result sets exceed SQLite's bound-variable limit.
        stored = {
            row["id"]: row["trust_tier"]
            for row in _select_recall_rows_by_ids(
                self.conn,
                "SELECT id, trust_tier FROM episodic_memory WHERE id IN ({placeholders})",
                ids,
            )
        }
        for result in results:
            if result.get("tier") == "episodic" and result["id"] in stored:
                result["trust_tier"] = stored[result["id"]]

    def _recall_polyphonic(self, query: str, top_k: int,
                           *,
                           from_date: Optional[str] = None,
                           to_date: Optional[str] = None,
                           source: Optional[str] = None,
                           topic: Optional[str] = None,
                           author_id: Optional[str] = None,
                           author_type: Optional[str] = None,
                           channel_id: Optional[str] = None,
                           veracity: Optional[str] = None,
                           memory_type: Optional[str] = None,
                           cross_session: Optional[bool] = None,
                           exclude_captures: Optional[ExclusionSnapshot] = None,
                           _track_recall: bool = True) -> List[Dict]:
        """[E5] Polyphonic recall path.

        Delegates to PolyphonicRecallEngine when MNEMOSYNE_POLYPHONIC_RECALL=1.
        Engine runs vector + graph + fact + temporal voices, fuses via RRF,
        and diversity-reranks. Maps PolyphonicResult objects back to
        recall()'s dict shape.

        Each result carries `voice_scores` for per-signal provenance.
        Engine's RRF combined_score lands in the `score` field; the
        post-E4 veracity multiplier and tier-degradation multiplier
        are then composed on top so flag=ON callers don't lose the
        recent ranking work.

        Filters from the caller (session/scope/valid_until/superseded/
        author/channel/source/veracity/memory_type/from_date/to_date)
        are applied during row fetch -- same isolation contract as the
        linear path. /review caught the original implementation
        bypassing these (data-isolation regression, P1).

        Synthetic fact-voice ids (`cf_...`) currently can't be mapped
        back to source rows (the engine returns the fact key, not the
        producing memory_id). They're skipped; the fact voice still
        contributes ranking signal via RRF onto real memory_ids
        surfaced by other voices. Known limitation, documented in
        CHANGELOG.
        """
        if cross_session is None:
            cross_session = _cross_session_enabled()
        engine = self._get_polyphonic_engine()

        query_embedding = None
        if _embeddings.available():
            try:
                query_embedding = _embeddings.embed_query(query)
            except Exception:
                query_embedding = None

        now_iso = datetime.now(timezone.utc).isoformat()
        em_where, em_params = _episodic_recall_where(
            session_id=self.session_id,
            now_iso=now_iso,
            cross_session=cross_session,
            from_date=from_date,
            to_date=to_date,
            source=source,
            topic=topic,
            author_id=author_id,
            author_type=author_type,
            channel_id=channel_id,
            veracity=veracity,
            memory_type=memory_type,
        )
        scope_where, scope_params = _polyphonic_scope_where(
            session_id=self.session_id, cross_session=cross_session,
            author_id=author_id, author_type=author_type, channel_id=channel_id,
            veracity=veracity, memory_type=memory_type,
            from_date=from_date, to_date=to_date, source=source, topic=topic,
        )
        # --- MEMORIA structured fact supplement (gated voice for RRF) ---
        # Apply the same lexical relevance gate as the linear path before
        # handing the supplement to PolyphonicRecallEngine._combine_voices so
        # it participates in RRF (1 / (60 + rank)) rather than forcing slot 0
        # at a hardcoded 0.95 above the RRF scale (#1299).
        memoria_voice_results = []
        memoria_entry_data = None
        try:
            _gated_memoria = self._retrieve_gated_memoria(query, top_k=3)
            if _gated_memoria is not None:
                from mnemosyne.core.polyphonic_recall import RecallResult as _PolyRecallResult

                _memoria_result, _ctx, _memoria_relevance = _gated_memoria
                _memoria_source = _memoria_result["source"]
                _memoria_public_id = f"memoria_{_memoria_source}"
                _memoria_internal_id = f"\x00memoria:{_memoria_source}"
                _memoria_content = f"[MEMORIA {_memoria_source}]\n{_ctx}"
                memoria_voice_results = [
                    _PolyRecallResult(
                        memory_id=_memoria_internal_id,
                        score=_memoria_relevance,
                        voice="memoria",
                        metadata={
                            "_memoria_supplement": True,
                            "content": _memoria_content,
                            "keyword_score": round(_memoria_relevance, 4),
                        },
                    )
                ]
                memoria_entry_data = (
                    _memoria_internal_id,
                    {
                        "id": _memoria_public_id,
                        "content": _memoria_content,
                        "source": _memoria_public_id,
                        "tier": "memoria",
                        "fts_score": 0.0,
                        "dense_score": 0.0,
                        "keyword_score": round(_memoria_relevance, 4),
                        "importance": 0.5,
                        "veracity": "inferred",
                        "timestamp": "",
                        "session_id": self.session_id,
                    },
                )
        except Exception:
            logger.info("MEMORIA retrieval failed, skipping", exc_info=True)

        # Map → recall's dict shape with filters + multipliers applied.
        weight_map = {"stated": STATED_WEIGHT, "inferred": INFERRED_WEIGHT,
                      "tool": TOOL_WEIGHT, "imported": IMPORTED_WEIGHT,
                      "unknown": UNKNOWN_WEIGHT}
        tier_weight_map = {1: TIER1_WEIGHT, 2: TIER2_WEIGHT, 3: TIER3_WEIGHT}

        use_veracity_weight = not _env_disabled("MNEMOSYNE_VERACITY_MULTIPLIER")
        cursor = self.conn.cursor()

        to_date_exclusive = _recall_to_date_exclusive(to_date) if to_date else None

        def make_recall_row(r):
            memory_id = r.memory_id
            if memory_id.startswith("cf_"):
                return None
            if (
                memoria_entry_data is not None
                and r.metadata.get("_memoria_supplement")
                and memory_id == memoria_entry_data[0]
            ):
                row_dict = dict(memoria_entry_data[1])
            else:
                # Apply caller-supplied filters and the always-on
                # isolation/validity contract to each tier the hit could be in.
                row_dict = self._fetch_polyphonic_row(
                    cursor, memory_id, tier=r.metadata.get("_self_echo_tier"),
                    passes=lambda d: self._polyphonic_row_passes_filters(
                        d, from_date=from_date, to_date_exclusive=to_date_exclusive,
                        source=source, topic=topic, author_id=author_id,
                        author_type=author_type, channel_id=channel_id,
                        veracity=veracity, memory_type=memory_type, now_iso=now_iso,
                        cross_session=cross_session,
                    ),
                )
            if row_dict is None:
                return None

            # Compose RRF combined_score with post-E4 multipliers so
            # flag=ON callers don't silently lose the veracity rank
            # signal or tier degradation. Veracity multiplier applies
            # to both tiers (matching the post-E4 linear behavior).
            # A/B toggle: `MNEMOSYNE_VERACITY_MULTIPLIER=0` disables
            # veracity scaling here too -- mirroring the linear path so
            # both arms ablate identically.
            score = r.combined_score
            row_veracity = row_dict.get("veracity") or "unknown"
            if use_veracity_weight:
                score *= weight_map.get(row_veracity, UNKNOWN_WEIGHT)
            if row_dict.get("tier") == "episodic":
                ep_tier = row_dict.get("degradation_tier") or 1
                score *= tier_weight_map.get(ep_tier, 1.0)

            row_dict["score"] = score
            row_dict["voice_scores"] = dict(r.voice_scores)
            return row_dict

        ranked_rows = {}

        def diversity_score(result):
            # Choose near-duplicates using the same filtered, weighted rows
            # that Beam returns. The engine may have hydrated a different
            # tier's content for the same ID.
            row = make_recall_row(result)
            if row is None:
                return None
            ranked_rows[result.memory_id] = row
            result.content = _cap_recall_content(row["content"])
            return row["score"]

        selected_rows = {}

        def collect_rows(results):
            rows = {}
            for result in results:
                mid = result.memory_id
                if mid in selected_rows:
                    continue
                row = ranked_rows.get(mid)
                if row is None:
                    row = make_recall_row(result)
                if row is not None:
                    rows[mid] = row
            return rows

        def prune_refill(results):
            # Only reuse slots if summary dedup exhausts the 2x reserve.
            batch = collect_rows(results)
            kept = self._dedup_cross_tier_summary_links(list(batch.values()))
            # Retain the full batch for final scoring. A later, stronger
            # source can defeat a summary and restore its earlier sources.
            selected_rows.update(batch)
            if len(kept) >= top_k:
                return results
            kept_ids = {(row["tier"], row["id"]) for row in kept}
            return [r for r in results if (row := batch.get(r.memory_id)) is not None
                    and (row["tier"], row["id"]) in kept_ids]

        try:
            polyphonic_results = engine.recall(
                query=query,
                query_embedding=query_embedding,
                top_k=top_k * 2,  # over-fetch for filter dropouts
                # ...but widen a duplicate-filled voice only when the caller's
                # own top_k would otherwise come up short (#1283).
                min_results=top_k,
                prune_refill=prune_refill,
                # Explicit source=/topic= filters must not be pre-empted by
                # the default dense-source exclusion (dialog / honcho /
                # consolidated rows) inside the vector voice — the caller
                # asked for those rows directly (#696). The explicit values
                # are propagated as real predicates so they apply BEFORE
                # top-K selection, mirroring the linear wm_where semantics.
                default_dense_source_filter=not (source or topic),
                source=source,
                topic=topic,
                episodic_where=em_where,
                episodic_params=em_params,
                scope_where=scope_where,
                scope_params=scope_params,
                # Shared revocable ownership contract; the engine removes
                # proven WM contributions before limits/dedup/fusion.
                **(
                    {"exclude_captures": exclude_captures}
                    if exclude_captures
                    else {}
                ),
                **(
                    {
                        "extra_voices": (memoria_voice_results,),
                        "diversity_score": diversity_score,
                    }
                    if memoria_voice_results
                    else {}
                ),
            )
        except Exception as exc:
            logger.exception("polyphonic recall engine failed: %s", exc)
            # Degraded path signal stays default on engine failure so
            # diagnostics don't attribute a broken call to fallback.
            self._last_polyphonic_fallback = {"em": False, "wm": False}
            return []

        # [C4] Surface the engine's per-call degraded-path signal so
        # recall()'s diagnostics block can record em_fallback_used
        # (the vector voice's sqlite-vec -> numpy full-scan fallback).
        self._last_polyphonic_fallback = dict(
            getattr(engine, "last_call_fallback", {"em": False, "wm": False})
        )

        selected_rows.update(collect_rows(polyphonic_results))
        final = list(selected_rows.values())

        # Re-sort post-multiplier composition so the final order reflects
        # both RRF and the veracity/tier weights.
        final.sort(key=lambda x: x["score"], reverse=True)
        # E3.a.3: apply identical cross-tier dedup as the linear path --
        # keeps experiment Arm A vs Arm B comparison apples-to-apples
        # rather than relying on the diversity rerank to handle
        # summary↔source duplicates implicitly.
        final = self._dedup_cross_tier_summary_links(final)
        final = final[:top_k]
        # Rebuild recall_count attribution lists from the deduped final
        # so dropped duplicates aren't credited with a recall.
        recalled_episodic_ids = [r["id"] for r in final if r.get("tier") == "episodic"]
        recalled_working_ids = [r["id"] for r in final if r.get("tier") == "working"]

        # E3.a.3 review fix: apply the same session/channel/scope guard
        # the linear path uses (beam.py:~2734-2763). Pre-fix the
        # polyphonic UPDATEs ran on `WHERE id IN (...)` with no scope
        # check, so a recall returning a foreign-session row would bump
        # that row's recall_count, polluting cross-session ranking. The
        # in-loop construction this commit removed was reinforcing the
        # gap; rebuilding from `final` post-dedup is the right shape, so
        # add the scope guard here too.
        rec_scope, rec_scope_params = _recall_scope_where(
            session_id=self.session_id, cross_session=cross_session,
            author_id=author_id, author_type=author_type, channel_id=channel_id,
        )

        # Update recall_count / last_recalled for engine results too --
        # the linear path updates them and downstream features (decay
        # scheduling, importance reinforcement) depend on the signal.
        # /review caught the missing update as a silent telemetry loss.
        # Batched: a large top_k can pass SQLite's 999-variable
        # limit, and the timestamp and scope parameters share that budget.
        if _track_recall and (recalled_episodic_ids or recalled_working_ids):
            # A failure between chunks, interrupts included, rolls back every
            # chunk: inside a caller's transaction only to a savepoint, so the
            # failed recall credits nothing even if the caller commits later.
            with _recall_credit_transaction(self.conn):
                for table, ids in (("episodic_memory", recalled_episodic_ids),
                                   ("working_memory", recalled_working_ids)):
                    for chunk in _recall_id_batches(self.conn, ids, 1 + len(rec_scope_params)):
                        placeholders = ",".join("?" * len(chunk))
                        self.conn.execute(
                            f"UPDATE {table} SET recall_count = recall_count + 1, "
                            f"last_recalled = ? WHERE id IN ({placeholders}) AND {rec_scope}",
                            (now_iso, *chunk, *rec_scope_params),
                        )

        return final

    def _get_polyphonic_engine(self):
        """Lazy-cached engine instance per BeamMemory.

        Pre-fix: a fresh engine was constructed on every recall call,
        which re-ran BinaryVectorStore + EpisodicGraph + VeracityConsolidator
        constructors and their schema-ensure SQL (`CREATE TABLE IF NOT
        EXISTS` + `CREATE INDEX IF NOT EXISTS` + commit) on every call.
        Under prefetch/A/B-flag workloads that's a wasteful commit
        storm. /review caught the per-call instantiation.

        Engine state is read-only between calls; the shared
        `self.conn` is the only mutable dependency and it's pinned at
        BeamMemory init.
        """
        engine = getattr(self, "_polyphonic_engine", None)
        if engine is None:
            from mnemosyne.core.polyphonic_recall import PolyphonicRecallEngine
            caller_transaction = self.conn.in_transaction
            engine = PolyphonicRecallEngine(
                db_path=self.db_path, conn=self.conn,
            )
            # The caller can still roll back any schema setup during the first
            # recall. Cache only an engine whose setup did not join that scope.
            if not caller_transaction:
                self._polyphonic_engine = engine
        return engine

    def _polyphonic_row_passes_filters(self, row_dict: Dict, *,
                                       from_date: Optional[str],
                                       to_date_exclusive: Optional[str],
                                       source: Optional[str],
                                       topic: Optional[str],
                                       author_id: Optional[str],
                                       author_type: Optional[str],
                                       channel_id: Optional[str],
                                       veracity: Optional[str],
                                       memory_type: Optional[str],
                                       now_iso: str,
                                       cross_session: bool) -> bool:
        """Mirror the linear path's filter set for the engine path.
        Always-on filters: session scope, valid_until, superseded_by.
        Conditional filters: caller-supplied kwargs.
        """
        # Session scope filter (honors MNEMOSYNE_CROSS_SESSION).
        if not cross_session:
            row_session = row_dict.get("session_id") if "session_id" in row_dict else None
            row_scope = row_dict.get("scope") or "session"
            channel_matches = channel_id and row_dict.get("channel_id") == channel_id
            if (
                not (author_id or author_type)
                and row_scope != "global"
                and row_session is not None
                and row_session != self.session_id
                and not channel_matches
            ):
                return False

        # Validity filters.
        valid_until = row_dict.get("valid_until")
        if valid_until and not _valid_until_active(valid_until, now_iso):
            return False
        if row_dict.get("superseded_by"):
            return False

        # Caller-supplied filters.
        if from_date and (row_dict.get("timestamp") or "") < from_date:
            return False
        if to_date_exclusive and (row_dict.get("timestamp") or "") >= to_date_exclusive:
            return False
        if source and row_dict.get("source") != source:
            return False
        # topic is stored in the source field (pending a dedicated topic
        # column) — match EXACTLY like the linear path's `source = ?`, so a
        # non-vector voice returning source='conversation_archive' cannot
        # pass topic='conversation'.
        if topic and row_dict.get("source") != topic:
            return False
        if author_id and row_dict.get("author_id") != author_id:
            return False
        if author_type and row_dict.get("author_type") != author_type:
            return False
        if channel_id and row_dict.get("channel_id") != channel_id:
            return False
        if veracity and row_dict.get("veracity") != veracity:
            return False
        if memory_type and row_dict.get("memory_type") != memory_type:
            return False

        return True

    def _fetch_polyphonic_row(self, cursor, memory_id: str, tier=None,
                              passes=None) -> Optional[Dict]:
        """Hydrate the producing tier, never replace an episodic hit with WM.

        Untyped hits (graph, fact) try episodic first and take the first row
        that ``passes``: the same id can exist in both tiers with different
        owners, and a foreign episodic row must not hide the caller's working
        row. A typed result must not fall through to a different tier if
        deleted or filtered out.
        """
        tiers = (tier,) if tier in ("working", "episodic") else ("episodic", "working")
        for label in tiers:
            table = "episodic_memory" if label == "episodic" else "working_memory"
            columns = ("id, content, source, timestamp, session_id, importance, "
                       "recall_count, last_recalled, valid_until, superseded_by, "
                       "scope, author_id, author_type, channel_id, veracity, memory_type")
            if label == "episodic":
                columns += ", tier, trust_tier"
            cursor.execute(f"SELECT {columns} FROM {table} WHERE id = ?", (memory_id,))
            row = cursor.fetchone()
            if row is not None:
                row_dict = self._polyphonic_row_to_dict(row, tier_label=label)
                if passes is None or passes(row_dict):
                    return row_dict
        return None

    def _polyphonic_row_to_dict(self, row, *, tier_label: str) -> Dict:
        """Shared row → recall-dict mapper. /review caught the
        near-duplicate column mapping across episodic/working
        branches -- single helper now. Content is capped through
        _cap_recall_content so the polyphonic result shape obeys the
        same public recall content bound as the linear producers."""
        d = {
            "id": row["id"],
            "content": _cap_recall_content(row["content"]),
            "source": row["source"],
            "timestamp": row["timestamp"],
            "session_id": row["session_id"] if "session_id" in row.keys() else None,
            "importance": row["importance"],
            "recall_count": row["recall_count"] or 0,
            "last_recalled": row["last_recalled"],
            "scope": row["scope"] if "scope" in row.keys() else "session",
            "author_id": row["author_id"] if "author_id" in row.keys() else None,
            "author_type": row["author_type"] if "author_type" in row.keys() else None,
            "channel_id": row["channel_id"] if "channel_id" in row.keys() else None,
            "veracity": row["veracity"] if "veracity" in row.keys() else "unknown",
            "memory_type": row["memory_type"] if "memory_type" in row.keys() else "unknown",
            "valid_until": row["valid_until"] if "valid_until" in row.keys() else None,
            "superseded_by": row["superseded_by"] if "superseded_by" in row.keys() else None,
            "tier": tier_label,
        }
        if tier_label == "episodic":
            d["degradation_tier"] = row["tier"] if "tier" in row.keys() else 1
            d["trust_tier"] = row["trust_tier"]
        return d

    def fact_recall(
        self, query: str, top_k: int = 30, *,
        from_date: Optional[str] = None, to_date: Optional[str] = None,
        source: Optional[str] = None, veracity: Optional[str] = None,
        memory_type: Optional[str] = None, channel_id: Optional[str] = None,
        author_id: Optional[str] = None, author_type: Optional[str] = None,
        _cross_session: Optional[bool] = None,
    ) -> List[Dict]:
        """Search both the facts table and consolidated_facts for structured knowledge.

        Returns facts as list of dicts with: content, score, fact_id, subject, predicate.

        Falls back gracefully if facts tables are empty or sqlite-vec unavailable.
        Also queries consolidated_facts (sleep-consolidated LLM fact triples) when
        the veracity consolidator is available — covers the polyphonic fact voice
        source without requiring MNEMOSYNE_POLYPHONIC_RECALL=1.

        Write-date, source, veracity, memory_type, channel and author filters
        require an active, visible backing memory that satisfies them.
        Consolidated facts need all recorded mentions to be attributed to
        matching sources. Stored IDs refer to current memory rows and do not
        distinguish replacements that reuse the same ID.
        """
        if not any((
            from_date, to_date, source, veracity, memory_type,
            channel_id, author_id, author_type,
        )):
            return self._search_facts(query, top_k, "", [])

        cross_session = _cross_session_enabled() if _cross_session is None else _cross_session
        source_where, source_params = _episodic_recall_where(
            session_id=self.session_id, now_iso=datetime.now(timezone.utc).isoformat(),
            cross_session=cross_session, from_date=from_date, to_date=to_date, source=source,
            veracity=veracity, memory_type=memory_type,
            channel_id=channel_id, author_id=author_id, author_type=author_type,
        )
        # The candidate, hydration and provenance reads must share a snapshot.
        # End only the transaction we started and leave caller writes pending.
        conn = self.conn
        owns_snapshot = not conn.in_transaction
        if owns_snapshot:
            conn.execute("BEGIN")
        try:
            return self._search_facts(query, top_k, source_where, source_params)
        finally:
            if owns_snapshot:
                conn.rollback()

    def _search_facts(
        self, query: str, top_k: int, source_where: str, source_params: List[Any],
    ) -> List[Dict]:
        cursor = self.conn.cursor()
        results = []
        query_lower = query.lower()
        fts_from = "fts_facts"
        raw_source_filter = ""
        if source_where:
            # For IDs present in both tiers, require both rows to match.
            source_matches = f"""
                {{source_id}} IS NOT NULL AND trim({{source_id}}) <> ''
                AND (
                    SELECT MIN(COALESCE(({source_where}), 0))
                    FROM (
                        SELECT timestamp, source, session_id, scope, valid_until, superseded_by,
                               channel_id, author_id, author_type, veracity, memory_type
                        FROM working_memory WHERE id = {{source_id}}
                        UNION ALL
                        SELECT timestamp, source, session_id, scope, valid_until, superseded_by,
                               channel_id, author_id, author_type, veracity, memory_type
                        FROM episodic_memory WHERE id = {{source_id}}
                    )
                ) = 1
            """
            # Raw legacy rows can use a decimal message index in this column.
            # Generated IDs have 16 hex characters, including all-digit IDs.
            raw_source_filter = (
                " AND (length(facts.source_msg_id) = 16 OR trim(facts.source_msg_id) GLOB '*[^0-9]*') AND "
                + source_matches.format(source_id="facts.source_msg_id")
            )
            fts_from += " JOIN facts ON facts.rowid = fts_facts.rowid"

        # --- Source 1: raw facts table (FTS5 + LIKE fallback) ---
        try:
            fts_rows = cursor.execute(
                f"SELECT fts_facts.rowid, rank FROM {fts_from} "
                f"WHERE fts_facts MATCH ?{raw_source_filter} ORDER BY rank, fts_facts.rowid LIMIT ?",
                (query, *source_params, top_k * 3),
            ).fetchall()
        except Exception:
            fts_rows = []

        if not fts_rows:
            query_terms = _fact_match_tokens(query)
            checked_ids = set()
            for word in query_lower.split()[:6]:
                if len(word) < 3:
                    continue
                pattern = f"%{word}%"
                try:
                    like_rows = cursor.execute(
                        "SELECT rowid, subject, predicate, object FROM facts "
                        f"WHERE (subject LIKE ? OR predicate LIKE ? OR object LIKE ?){raw_source_filter} "
                        "ORDER BY rowid LIMIT ?",
                        (pattern, pattern, pattern, *source_params, top_k),
                    ).fetchall()
                except Exception:
                    continue
                for row in like_rows:
                    rowid = row["rowid"]
                    if rowid in checked_ids:
                        continue
                    checked_ids.add(rowid)
                    subject = row["subject"] or ""
                    predicate = row["predicate"] or ""
                    obj = row["object"] or ""
                    # LIKE supplies candidates, but an incidental substring or
                    # predicate alone does not establish relevance to the query.
                    if not (
                        _strict_fact_matches(query, f"{subject} {predicate} {obj}")
                        or _raw_fact_matches_short_subject_lookup(query_terms, subject, predicate)
                    ):
                        continue
                    if len(query_terms) > 1 and query_terms.isdisjoint(
                        _fact_match_tokens(f"{subject} {obj}")
                    ):
                        continue
                    fts_rows.append({"rowid": rowid})

        if fts_rows:
            # Keep the FTS relevance ORDER and each fact's rank position so the
            # score can reflect how well the fact matches the *query*, not just how
            # confident we are it is true. (Previously the rows were re-ordered by
            # confidence and the FTS rank was discarded, so every fact for a query
            # scored at its stored confidence and outranked relevance-scored
            # memories in the merged result.)
            ranked_ids = [r["rowid"] for r in fts_rows[:top_k]]
            rank_pos = {rid: i for i, rid in enumerate(ranked_ids)}
            placeholders = ",".join("?" * len(ranked_ids))
            try:
                cursor.execute(f"""
                    SELECT rowid, fact_id, subject, predicate, object,
                           timestamp, confidence, source_msg_id
                    FROM facts
                    WHERE rowid IN ({placeholders})
                """, (*ranked_ids,))
                fact_rows = cursor.fetchall()
            except Exception:
                fact_rows = []

            n = max(len(ranked_ids), 1)
            for raw_row in fact_rows:
                row = dict(raw_row)
                confidence = row.get("confidence")
                confidence = confidence if confidence is not None else 0.5
                subject = row.get("subject") or ""
                predicate = row.get("predicate") or ""
                obj = row.get("object") or ""
                # Full subject-predicate-object triple: a bare object is
                # meaningless once merged into general recall output.
                fact_text = " ".join(p for p in (subject, predicate, obj) if p).strip() or obj
                # Relevance from the FTS rank position (top hit -> ~1.0, decaying),
                # combined with confidence. Replaces the flat per-fact confidence
                # that made every hit score identically.
                pos = rank_pos.get(row["rowid"], n - 1)
                relevance = 1.0 - (pos / n)
                results.append({
                    "content": fact_text,
                    "score": relevance * confidence,
                    "fact_id": row["fact_id"],
                    "subject": subject,
                    "predicate": predicate,
                    "source_msg_id": row.get("source_msg_id"),
                })

        # --- Source 2: consolidated_facts (sleep-consolidated LLM triples) ---
        try:
            # Import lazily so the consolidator module is only loaded on-demand
            from mnemosyne.core.veracity_consolidation import VeracityConsolidator
            consolidator = VeracityConsolidator(
                conn=self.conn, db_path=self.db_path, _initialize_schema=not source_where,
            )
            seen_subjects: set = set()
            source_eligibility: Dict[str, bool] = {}
            if source_where:
                # The same bound ID is used for every lookup in the predicate.
                source_check_sql = "SELECT " + source_matches.format(source_id="?1")

            def source_is_eligible(memory_id: str) -> bool:
                if memory_id not in source_eligibility:
                    source_eligibility[memory_id] = bool(
                        cursor.execute(source_check_sql, (memory_id, *source_params)).fetchone()[0]
                    )
                return source_eligibility[memory_id]

            for word in query_lower.split()[:6]:
                if len(word) < 3:
                    continue
                subj = word.capitalize()
                if subj in seen_subjects:
                    continue
                seen_subjects.add(subj)
                cfacts = consolidator.get_consolidated_facts(
                    subject=subj, min_confidence=0.3
                )
                for cf in cfacts:
                    if source_where and (
                        not cf.all_mentions_attributed
                        or not all(source_is_eligible(mid) for mid in cf.sources)
                    ):
                        continue
                    fact_text = f"{cf.subject} {cf.predicate} {cf.object}"
                    # Dedup against existing facts results
                    if any(r.get("content") == fact_text for r in results):
                        continue
                    results.append({
                        "content": fact_text,
                        "score": cf.confidence * 0.85,
                        "fact_id": cf.id,
                        "subject": cf.subject,
                        "predicate": cf.predicate,
                    })
        except Exception:
            pass  # consolidated_facts search is best-effort

        # Sort by score descending, respect top_k, and apply the same public
        # content boundary as recall() / recall_enhanced().
        results = [
            result for result in results
            if self._derived_source_is_alive(result.get("source_msg_id"))
        ]
        results.sort(key=lambda x: x["score"], reverse=True)
        return _cap_recall_results(results[:top_k])

    def get_episodic_stats(self, author_id: str = None, author_type: str = None,
                           channel_id: str = None) -> Dict:
        cursor = self.conn.cursor()
        where_clauses = []
        params = []
        if author_id:
            where_clauses.append("author_id = ?")
            params.append(author_id)
        if author_type:
            where_clauses.append("author_type = ?")
            params.append(author_type)
        if channel_id:
            where_clauses.append("channel_id = ?")
            params.append(channel_id)
        where_str = f" WHERE {' AND '.join(where_clauses)}" if where_clauses else ""
        
        cursor.execute(f"SELECT COUNT(*) FROM episodic_memory{where_str}", params)
        total = cursor.fetchone()[0]
        cursor.execute(f"SELECT timestamp FROM episodic_memory{where_str} ORDER BY timestamp DESC LIMIT 1", params)
        last = cursor.fetchone()
        # Report the vector coverage that recall *actually* uses, in
        # priority order. Previously this only counted the sqlite-vec ANN
        # table (vec_episodes). When the SQLite build can't load the
        # sqlite-vec extension, that table never exists and the count is
        # always 0 -- even though semantic recall is fully functional via
        # the binary-vector voice (episodic_memory.binary_vector) or the
        # float32 JSON embeddings (memory_embeddings). Reporting 0 there is
        # misleading and trips a false "episodic vectors=0, run sleep" hint
        # in diagnose. Fall back to whichever representation is populated.
        def _filtered(extra_pred: str) -> str:
            # Append a predicate to the (optional) author/channel filter,
            # reusing `where_str`/`params` so both filtered and unfiltered
            # callers stay correct.
            joiner = " AND" if where_clauses else " WHERE"
            return f"{where_str}{joiner} {extra_pred}"

        vec_count = 0
        vec_type = "none"
        if _vec_available(self.conn):
            try:
                vec_count = cursor.execute("SELECT COUNT(*) FROM vec_episodes").fetchone()[0]
                vec_type = _effective_vec_type(self.conn)
            except Exception:
                logger.info("vec_episodes count failed; falling back to non-ANN vectors", exc_info=True)
        if vec_count == 0:
            # Binary-vector voice: packed Hamming vector stored inline.
            try:
                vec_count = cursor.execute(
                    f"SELECT COUNT(*) FROM episodic_memory{_filtered('binary_vector IS NOT NULL')}",
                    params,
                ).fetchone()[0]
                if vec_count:
                    vec_type = "binary"
            except Exception:
                logger.info("binary_vector count failed", exc_info=True)
        if vec_count == 0:
            # Float32 JSON embeddings (brute-force cosine fallback).
            try:
                vec_count = cursor.execute(
                    f"SELECT COUNT(*) FROM episodic_memory"
                    f"{_filtered('id IN (SELECT memory_id FROM memory_embeddings)')}",
                    params,
                ).fetchone()[0]
                if vec_count:
                    vec_type = "json"
            except Exception:
                logger.info("memory_embeddings count failed", exc_info=True)
        # No usable vectors of any kind -> no backend is serving recall.
        # Normalize vec_type to "none" so an empty-but-present ANN table
        # (vec_episodes exists with 0 rows -> _effective_vec_type would say
        # "int8"/"float32") doesn't report a backend that has nothing to
        # serve. Keeps the (vectors=0 <-> vec_type="none") contract stable
        # across environments with and without the sqlite-vec extension.
        if vec_count == 0:
            vec_type = "none"
        return {"total": total, "last": last[0] if last else None, "vectors": vec_count, "vec_type": vec_type}

    def get_memoria_stats(self) -> Dict:
        """Return MEMORIA structured-fact table counts."""
        cursor = self.conn.cursor()
        stats = {}
        for table in ("memoria_facts", "memoria_timelines", "memoria_kg",
                       "memoria_instructions", "memoria_preferences"):
            try:
                cursor.execute(f"SELECT COUNT(*) FROM {table}")
                stats[table] = cursor.fetchone()[0]
            except Exception:
                stats[table] = 0
        return stats

    # ------------------------------------------------------------------
    # Scratchpad
    # ------------------------------------------------------------------
    def scratchpad_write(self, content: str) -> Optional[str]:
        from mnemosyne.core.filters import admit_memory_write

        if not admit_memory_write(content)[0]:
            return None
        pad_id = _generate_id(content)
        ts = datetime.now().isoformat()
        self.conn.execute("""
            INSERT INTO scratchpad (id, content, session_id, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET content=excluded.content, updated_at=excluded.updated_at
        """, (pad_id, content, self.session_id, ts, ts))
        self.conn.commit()
        return pad_id

    def scratchpad_read(self) -> List[Dict]:
        cursor = self.conn.cursor()
        cursor.execute(f"""
            SELECT id, content, created_at, updated_at
            FROM scratchpad
            WHERE session_id = ?
            ORDER BY updated_at DESC
            LIMIT {SCRATCHPAD_MAX_ITEMS}
        """, (self.session_id,))
        return [dict(row) for row in cursor.fetchall()]

    def scratchpad_clear(self):
        self.conn.execute("DELETE FROM scratchpad WHERE session_id = ?", (self.session_id,))
        self.conn.commit()

    # ------------------------------------------------------------------
    # Tiered Episodic Degradation
    # ------------------------------------------------------------------
    def _extract_key_signal(self, content: str, max_chars: int = 300) -> str:
        """Extract the highest-signal sentences from content for tier 3 compression.

        Scores each sentence by entity/keyword density (proper nouns, technical
        terms, preference indicators) and keeps top-scoring sentences until the
        character budget is reached. Falls back to first-N-chars if content has
        no clear sentence boundaries.
        """
        import re
        if len(content) <= max_chars:
            return content

        # Split into sentences
        sentences = re.split(r'(?<=[.!?])\s+', content)
        if len(sentences) <= 1:
            # No sentence boundaries -- take first max_chars
            return content[:max_chars] + " [...]"

        # Scoring patterns
        signal_patterns = [
            (r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b', 3),     # Proper nouns: "GitHub Actions", "Docker Compose"
            (r'\b[A-Z]{2,}\b', 3),                            # Acronyms: "XKCD", "CI/CD", "API", "AWS"
            (r'\b(Docker|Kubernetes|AWS|GCP|Azure|Terraform|Python|Rust|Go|TypeScript|React|Next\.?js|Node\.?js|SQLite|Postgres|Redis|nginx|systemd|Linux|macOS|Windows)\b', 4),
            (r'\b(prefers?|uses?|likes?|loves?|hates?|dislikes?|wants?|needs?)\b', 2),  # Preference indicators
            (r'\b(password|token|secret|key|credential|auth|encrypt|decrypt|private)\b', 3),  # Security terms
            (r'\b(production|staging|deploy|database|backup|migration)\b', 2),  # Infra terms
            (r'\b(critical|urgent|important|breaking|incident|outage|down)\b', 3),  # Urgency
            (r'\b(always|never|every|must|should)\b', 1),  # Emphasis words
            (r'\b(\d{1,3}\.\d{1,3}\.\d{1,3})\b', 3),  # Version numbers
            (r'\b(https?://|www\.|[a-z]+\.[a-z]{2,})\b', 2),  # URLs / domains
            (r'["\'].*?["\']', 1),  # Quoted strings
        ]

        scored = []
        for sentence in sentences:
            if not sentence.strip():
                continue
            score = 0
            # Bonus for shorter sentences (signal density)
            if len(sentence) < 120:
                score += 1
            for pattern, weight in signal_patterns:
                score += len(re.findall(pattern, sentence)) * weight
            scored.append((score, sentence))

        # Sort by score descending, keep top sentences up to max_chars
        scored.sort(key=lambda x: x[0], reverse=True)
        result = []
        used = 0
        for _, sentence in scored:
            if used + len(sentence) + 1 > max_chars:
                break
            result.append(sentence)
            used += len(sentence) + 1  # +1 for space

        if not result:
            return content[:max_chars] + " [...]"

        compressed = " ".join(result)
        if len(content) > len(compressed):
            compressed += " [...]"
        return compressed

    def _prepare_episodic_embedding(self, content: str):
        """Compute external embedding work before opening a degradation savepoint."""
        if _embeddings.available():
            try:
                return _embeddings.embed([content])
            except Exception as exc:
                # Provider exception text can contain credentials or input.
                logger.warning(
                    "degrade_episodic: embedding failed (%s); "
                    "stale vectors will be invalidated if the row is applied",
                    type(exc).__name__,
                )
        return None

    def _refresh_episodic_embedding(
        self, memory_id: str, rowid: int, new_content: str,
        *, prepared_embedding=_EPISODIC_EMBEDDING_UNSET,
    ):
        """Refresh dense-recall embedding stores for an episodic row whose
        content has been mutated (degraded). Without this the
        vec_episodes / memory_embeddings / binary_vector entries continue
        representing the pre-mutation content, so dense recall scores
        rows by semantics that no longer match what the row displays.
        See C18.b in the memory-contract ledger.

        - If embeddings provider is available: regenerate using the new
          content and overwrite the existing vector store entries.
        - If unavailable and no vec table exists: invalidate the JSON/binary
          fallback entries so dense recall stops returning misleading hits.
        - If a vec table exists but is unusable: abort so the caller rolls
          back the row rather than leaving its ANN entry stale.
        """
        cursor = self.conn.cursor()

        vec_available_now = _vec_available(self.conn)
        if not vec_available_now and _vec_table_exists(self.conn, "vec_episodes"):
            logger.warning(
                "Cannot refresh embedding for memory_id=%s: persisted vec_episodes "
                "is unavailable; caller must roll back",
                memory_id,
            )
            raise RuntimeError(
                "vec_episodes exists but is unavailable; refusing partial "
                "embedding refresh"
            )

        vec = (self._prepare_episodic_embedding(new_content)
               if prepared_embedding is _EPISODIC_EMBEDDING_UNSET
               else prepared_embedding)
        if vec is not None:
            # vec_episodes is a sqlite-vec virtual table; vec0 doesn't
            # support UPDATE on the embedding column reliably, so we
            # DELETE+INSERT to refresh.
            if vec_available_now:
                cursor.execute("DELETE FROM vec_episodes WHERE rowid = ?", (rowid,))
                _vec_insert(
                    self.conn, rowid, np.asarray(vec[0]).tolist(), commit=False
                )
            else:
                cursor.execute("""
                    INSERT OR REPLACE INTO memory_embeddings (memory_id, embedding_json, model)
                    VALUES (?, ?, ?)
                """, (memory_id, _embeddings.serialize(np.asarray(vec[0])), _embeddings._DEFAULT_MODEL))

            if _mib is not None:
                try:
                    bv = _mib(vec[0])
                    cursor.execute(
                        "UPDATE episodic_memory SET binary_vector = ? WHERE id = ?",
                        (bv, memory_id),
                    )
                except Exception:
                    logger.info("Regex extraction failed, skipping", exc_info=True)
            return

        # Provider unavailable (or embed() returned None). Invalidate the
        # stale entries so dense recall doesn't lie. The row keeps its
        # FTS-searchable content and remains otherwise intact. Each DELETE
        # is gated on the matching store's availability. A persisted but
        # unusable vec_episodes table was rejected above; when no vec table
        # exists, an unconditional DELETE would raise OperationalError and
        # the caller's broad except would skip the fallback cleanup too.
        if vec_available_now:
            cursor.execute("DELETE FROM vec_episodes WHERE rowid = ?", (rowid,))
        cursor.execute("DELETE FROM memory_embeddings WHERE memory_id = ?", (memory_id,))
        if _mib is not None:
            cursor.execute(
                "UPDATE episodic_memory SET binary_vector = NULL WHERE id = ?",
                (memory_id,),
            )

    def _apply_episodic_degradation(self, row, content, old_tier, now):
        """Apply a prepared row transition only while its source snapshot still matches."""
        content = _sanitize_utf8(content)
        changed = content != row["content"]
        prepared = self._prepare_episodic_embedding(content) if changed else None
        cursor = self.conn.cursor()
        cursor.execute("SAVEPOINT degrade_row")
        try:
            cursor.execute(
                "UPDATE episodic_memory SET content = ?, tier = ?, degraded_at = ? "
                "WHERE id = ? AND rowid = ? AND tier = ? AND content = ? AND created_at = ?",
                (content, old_tier + 1, now.isoformat(), row["id"], row["rowid"],
                 old_tier, row["content"], row["created_at"]),
            )
            applied = cursor.rowcount == 1
            if applied and changed:
                self._refresh_episodic_embedding(
                    row["id"], row["rowid"], content, prepared_embedding=prepared,
                )
            cursor.execute("RELEASE degrade_row")
            return applied
        except BaseException:
            try:
                cursor.execute("ROLLBACK TO degrade_row")
                cursor.execute("RELEASE degrade_row")
            except sqlite3.Error:
                # SQLite may already have rolled back the transaction and
                # removed the savepoint. Preserve the original failure.
                pass
            raise

    def degrade_episodic(self, dry_run: bool = False) -> Dict:
        """Degrade old episodic memories through tier 1→2→3 compression.

        Tier 1 (0-TIER2_DAYS): Full detail, 1.0x recall weight
        Tier 2 (TIER2_DAYS-TIER3_DAYS): LLM-summarized, 0.5x weight
        Tier 3 (TIER3_DAYS+): Text extraction compressed, 0.25x weight

        Each tier transition that mutates content also refreshes the
        row's dense-recall embedding (or invalidates it if the embeddings
        provider is unavailable) so vec_episodes / memory_embeddings /
        binary_vector stay aligned with the displayed text. See C18.b.

        Returns summary of tier transitions performed.
        """
        # Resolve once so a config reload cannot make the tier-1 and tier-2
        # candidate queries use different batch semantics mid-operation.
        # MnemosyneConfig preserves config.yaml > env > default precedence.
        from mnemosyne.core.config import get_config
        degrade_batch_size = get_config().get_int("degrade_batch", DEGRADE_BATCH_SIZE)

        cursor = self.conn.cursor()
        # created_at is UTC by schema default (CURRENT_TIMESTAMP) and no
        # in-repo producer writes it otherwise: the tier cutoffs must be
        # UTC too, else on a UTC+ host rows are demoted (content-rewriting
        # re-summarization) up to the host offset early.
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        results = {"status": "dry_run" if dry_run else "degraded",
                   "tier1_to_tier2": 0, "tier2_to_tier3": 0}

        # --- Find candidates for degradation ---
        tier2_cutoff = (now - timedelta(days=TIER2_DAYS)).isoformat()
        tier3_cutoff = (now - timedelta(days=TIER3_DAYS)).isoformat()

        # Tier 1 → Tier 2: old enough, still at tier 1.
        # rowid is selected so the embedding refresh can address vec_episodes.
        try:
            cursor.execute("""
                SELECT id, rowid, content, importance, created_at FROM episodic_memory
                WHERE tier = 1 AND created_at < ?
                ORDER BY created_at ASC LIMIT ?
            """, (tier2_cutoff, degrade_batch_size))
            tier1_rows = cursor.fetchall()
        except Exception as exc:
            logger.warning(
                "degrade_episodic: tier1 SELECT failed (possibly corrupt UTF-8 "
                "in episodic_memory.content): %s. Skipping tier-1→2 degradation.",
                exc,
            )
            tier1_rows = []

        # Tier 2 → Tier 3: very old, at tier 2
        try:
            cursor.execute("""
                SELECT id, rowid, content, created_at FROM episodic_memory
                WHERE tier = 2 AND created_at < ?
                ORDER BY created_at ASC LIMIT ?
            """, (tier3_cutoff, degrade_batch_size // 2))
            tier2_rows = cursor.fetchall()
        except Exception as exc:
            logger.warning(
                "degrade_episodic: tier2 SELECT failed (possibly corrupt UTF-8 "
                "in episodic_memory.content): %s. Skipping tier-2→3 degradation.",
                exc,
            )
            tier2_rows = []

        if dry_run:
            results["tier1_to_tier2"] = len(tier1_rows)
            results["tier2_to_tier3"] = len(tier2_rows)
            return results

        # Compute external work before taking this row's write lock. Each
        # UPDATE and vector refresh stays atomic inside the row savepoint.
        # A caller-owned outer transaction can still hold its own write lock.
        from mnemosyne.core import local_llm
        for row in tier1_rows:
            try:
                compressed = row["content"]
                if local_llm.llm_available() and len(row["content"]) > 300:
                    summary = local_llm.summarize_memories([row["content"]])
                    if summary:
                        compressed = summary[:400]
                if self._apply_episodic_degradation(row, compressed[:800], 1, now):
                    results["tier1_to_tier2"] += 1
            except Exception:
                logger.info("degrade_episodic: row skipped", exc_info=True)

        for row in tier2_rows:
            try:
                content = row["content"]
                if SMART_COMPRESS and len(content) > TIER3_MAX_CHARS:
                    compressed = self._extract_key_signal(content, max_chars=TIER3_MAX_CHARS)
                else:
                    compressed = content[:TIER3_MAX_CHARS]
                    if len(content) > TIER3_MAX_CHARS:
                        compressed += " [...]"
                if self._apply_episodic_degradation(row, compressed, 2, now):
                    results["tier2_to_tier3"] += 1
            except Exception:
                logger.info("degrade_episodic: row skipped", exc_info=True)

        self.conn.commit()
        # Tier demotion changes episodic content + embeddings; drop warmed
        # enhanced-recall entries. Also covers direct degrade_episodic()
        # calls and the sleep_all_sessions() degradation pass, which do not
        # go through sleep()'s own invalidation.
        self._invalidate_query_cache_after_commit("degrade_episodic")
        return results

    def get_contaminated(self, limit: int = 50, min_importance: float = 0.0) -> List[Dict]:
        """Return potentially contaminated memories for review.

        Contaminated = veracity in ('inferred', 'tool', 'imported', 'unknown')
        -- i.e., anything not explicitly stated by the user. Sorted by
        importance descending so the highest-stakes items surface first.

        Args:
            limit: Max memories to return
            min_importance: Only return memories with importance >= this
        """
        cursor = self.conn.cursor()
        cursor.execute("""
            SELECT id, content, source, veracity, tier, importance,
                   created_at, degraded_at, session_id
            FROM episodic_memory
            WHERE veracity IN ('inferred', 'tool', 'imported', 'unknown')
              AND importance >= ?
            ORDER BY importance DESC, created_at DESC
            LIMIT ?
        """, (min_importance, limit))
        return [dict(row) for row in cursor.fetchall()]

    # ------------------------------------------------------------------
    # Consolidation Health Check
    # ------------------------------------------------------------------
    def health(self, stale_threshold_hours: float = 24.0) -> Dict:
        """Return consolidation health status for monitoring/alerting.

        Checks:
        - last successful consolidation timestamp (from consolidation_log)
        - error count in recent attempts (last 100 log entries)
        - stale threshold alert: no consolidation in `stale_threshold_hours`

        Returns a dict with keys: ``status`` (\"healthy\" | \"stale\" | \"no_data\"),
        ``last_successful_consolidation``, ``error_count``, ``stale_hours``,
        ``details``, and ``recommendation``.
        """
        cursor = self.conn.cursor()

        # Last successful consolidation across ALL sessions (not just
        # self.session_id) so a health monitor run from an active session
        # can detect that an inactive-session's sleep_all_sessions
        # maintenance broke silently.
        cursor.execute("""
            SELECT max(created_at) AS last_consolidation
            FROM consolidation_log
            WHERE items_consolidated > 0
        """)
        row = cursor.fetchone()
        last_ts_str = row["last_consolidation"] if row and row["last_consolidation"] else None

        # Error count: look at entries with zero items_consolidated but
        # a non-empty summary_preview that suggests an attempted run.
        # Also scan sleep_all_sessions "errors" recorded via
        # summary_preview text patterns.
        cursor.execute("""
            SELECT count(*) AS err_count
            FROM consolidation_log
            WHERE created_at > datetime('now', '-7 days')
              AND items_consolidated = 0
              AND (
                  summary_preview LIKE '%error%'
                  OR summary_preview LIKE '%fail%'
              )
        """)
        error_count = cursor.fetchone()["err_count"]

        # UTC-stripped: consolidation_log timestamps are written
        # naive-UTC (round-6 producers); a naive-LOCAL here inflates
        # stale_hours by the host offset.
        now = datetime.now(timezone.utc).replace(tzinfo=None)

        # Determine status
        if last_ts_str is None:
            status = "no_data"
            stale_hours = None
            recommendation = (
                "No consolidation_log entries found with items_consolidated > 0. "
                "Either sleep() has never run, or all runs have produced zero "
                "summaries. Run sleep_all_sessions() or check logs."
            )
        else:
            last_ts = datetime.fromisoformat(last_ts_str)
            stale_hours = round((now - last_ts).total_seconds() / 3600.0, 2)
            if stale_hours > stale_threshold_hours:
                status = "stale"
                recommendation = (
                    f"Last successful consolidation was {stale_hours:.1f} hours ago "
                    f"(threshold: {stale_threshold_hours:.0f}h). "
                    "Run sleep_all_sessions() to catch up, and investigate why "
                    "scheduled consolidation stopped (e.g. LLM unreachable, "
                    "silent failures in summarize_memories, or cron/loop down)."
                )
            else:
                status = "healthy"
                recommendation = "Consolidation is within the healthy window."

        return {
            "status": status,
            "last_successful_consolidation": last_ts_str,
            "error_count": error_count,
            "stale_hours": stale_hours,
            "stale_threshold_hours": stale_threshold_hours,
            "details": {
                "stale": status == "stale",
                "consolidation_log_entries_checked": "last 7 days",
            },
            "recommendation": recommendation,
        }

    # ------------------------------------------------------------------
    # Consolidation / Sleep
    # ------------------------------------------------------------------
    def reclaim_orphans(
        self,
        dry_run: bool = False,
        stale_after_seconds: int = 3600,
        limit: int = 1000,
    ) -> Dict:
        """Clear stale sleep claims that no episodic summary completed.

        This is the manual maintenance entry point. sleep() performs the same
        recovery automatically, but without ever clearing ``consolidated_at``
        (which would end the row's trim exemption); prefer it. Clearing the
        marker here makes the row trim-eligible again until the next sleep, so
        run this only when sleep() cannot be (for example to inspect with
        ``dry_run=True``).

        sleep() claims working rows by setting ``consolidated_at`` before it
        writes the episodic summary. A process crash in that narrow window can
        leave rows permanently skipped by later sleep() runs. This maintenance
        helper finds old claims whose id does not appear in any
        episodic source link written at or after the claim
        and clears the marker so a later sleep pass can summarize them. A
        summary of an EARLIER claim of the same row does not count as
        completion.
        """
        # Clamp to a finite, overflow-safe window (round-7 R7-I): inf/nan
        # or 10**12 would otherwise escape as OverflowError/ValueError from
        # the timedelta arithmetic below.
        import math as _math
        if isinstance(stale_after_seconds, float) and not _math.isfinite(stale_after_seconds):
            raise ValueError("stale_after_seconds must be a finite number")
        stale_after_seconds = max(0, min(int(stale_after_seconds), 10**9))
        limit = max(0, int(limit))
        cutoff = (datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(seconds=stale_after_seconds)).isoformat()
        if limit == 0:
            return {
                "status": "dry_run" if dry_run else "no_op",
                "stale_after_seconds": stale_after_seconds,
                "cutoff": cutoff,
                "candidates": 0,
                "reclaimed": 0,
                "candidate_ids": [],
            }

        cursor = self.conn.cursor()
        orphan_query = f"""
            SELECT wm.id, wm.consolidation_claimed_at AS claim
            FROM working_memory wm
            WHERE wm.consolidated_at IS NOT NULL
              AND wm.consolidation_claimed_at IS NOT NULL
              AND wm.consolidation_claimed_at < ?
              AND NOT {_claim_completed_sql('wm')}
            ORDER BY wm.consolidated_at ASC
            LIMIT ?
        """
        cursor.execute(orphan_query, (cutoff, limit))
        _orphan_rows = cursor.fetchall()
        candidate_ids = [row["id"] for row in _orphan_rows]
        if not candidate_ids:
            return {
                "status": "dry_run" if dry_run else "no_op",
                "stale_after_seconds": stale_after_seconds,
                "cutoff": cutoff,
                "candidates": 0,
                "reclaimed": 0,
                "candidate_ids": [],
            }

        if dry_run:
            return {
                "status": "dry_run",
                "stale_after_seconds": stale_after_seconds,
                "cutoff": cutoff,
                "candidates": len(candidate_ids),
                "reclaimed": 0,
                "candidate_ids": candidate_ids,
            }

        # Compare-and-swap on the exact claim each row was read with, so a
        # holder that finished (or a pass that already recovered the row) is
        # never overwritten. One statement per row keeps the bind count at
        # three regardless of how many candidates there are, so SQLite's
        # variable limit cannot make a large backlog silently unrecoverable.
        cursor.executemany(
            f"""
            UPDATE working_memory
            SET consolidated_at = NULL,
                consolidation_claimed_at = NULL
            WHERE id = ?
              AND consolidated_at IS NOT NULL
              AND consolidation_claimed_at = ?
              AND NOT {_claim_completed_sql('working_memory')}
            """,
            [(row["id"], row["claim"]) for row in _orphan_rows],
        )
        reclaimed = cursor.rowcount
        self.conn.commit()
        # Clearing consolidated_at re-admits rows to the default dense
        # pool; warmed enhanced-recall entries are no longer accurate.
        self._invalidate_query_cache_after_commit("reclaim_orphans")
        logger.info("reclaim_orphans: reclaimed=%d candidates=%d", reclaimed, len(candidate_ids))
        return {
            "status": "reclaimed" if reclaimed else "no_op",
            "stale_after_seconds": stale_after_seconds,
            "cutoff": cutoff,
            "candidates": len(candidate_ids),
            "reclaimed": reclaimed,
            "candidate_ids": candidate_ids,
        }

    def fleet_conflict_census(self) -> Dict:
        """Read-only census of conflict rows across every bank in the fleet.

        Wraps :func:`mnemosyne.core.fleet_census.census`, which walks the
        fleet root and reports, per bank holding a ``conflicts`` table, the
        open-conflict count and the order-normalized pair set, cross-joins
        those pairs across banks, and flags any normalized pair held by two
        or more NON-shared banks as a home↔home twin. That count is the
        accepted-scope bound the disposition policy is stated against, so it
        is recomputed rather than inherited.

        Discovery only: no writes, no dedup, no LLM, and a bank that cannot
        be read is reported under ``unreadable`` instead of raising.
        """
        from mnemosyne.core import fleet_census
        return fleet_census.census()

    def _attach_fleet_conflict_census(self, result: Dict, enabled: bool = True) -> Dict:
        """Attach the fleet census to a sleep result (never fails the sleep).

        The census sits on the sleep-time path because the bound it reports
        is supposed to be recomputed at every sleep pass. But it is a
        diagnostic reading OTHER banks, not a consolidation step for this
        one: an unreadable fleet — or any census bug — must not turn a
        completed consolidation into an error, so failures are logged and
        recorded in the result instead of raised.

        Two independent opt-outs, both resolved at call time:
        ``enabled`` (the private ``_fleet_census`` flag, which
        ``sleep_all_sessions`` uses to take the census once per pass instead
        of once per session) and ``MNEMOSYNE_FLEET_CENSUS`` set falsy, which
        stops the full-fleet walk entirely — ``sleep()`` may run often and
        the walk's cost tracks the size of the tree, so an operator needs a
        switch that does not require a code change.
        """
        if not enabled:
            return result
        from mnemosyne.core import fleet_census
        if not fleet_census.census_enabled():
            return result
        try:
            result["fleet_conflict_census"] = self.fleet_conflict_census()
        except Exception as exc:
            logger.warning(
                "fleet conflict census failed (%s); sleep result unaffected",
                type(exc).__name__,
            )
            result["fleet_conflict_census"] = {"error": type(exc).__name__}
        return result

    def _conflict_retry_scope(self, sweep):
        """Bind a sweep's queued-probe state to this beam's consolidator."""
        if sweep is None or self.veracity_consolidator is None:
            return contextlib.nullcontext()
        return self.veracity_consolidator.conflict_retry_scope(sweep)

    def _federation_retry_status(self, sweep, *, dry_run: bool) -> Dict:
        """Deferred flag and aggregate retry counts for one sweep."""
        return {
            "federation_deferred": (
                not dry_run and sweep is not None and sweep.deferred(self.conn)
            ),
            "federation_retry_counts": sweep.counts() if sweep is not None else {},
        }

    def _run_sleep_maintenance(self, dry_run: bool) -> Dict:
        """Retry queued conflicts and degrade episodic rows independently of working rows."""
        veracity_conflict_pass = None
        if not dry_run and self.veracity_consolidator is not None:
            try:
                resolutions = self.veracity_consolidator.run_consolidation_pass(
                    pair_budget=_CONFLICT_PAIR_BUDGET,
                    time_budget_s=_CONFLICT_TIME_BUDGET_S,
                )
                veracity_conflict_pass = {"resolutions": resolutions}
            except Exception as exc:
                logger.warning(
                    "veracity conflict pass failed (%s); sleep result unaffected",
                    type(exc).__name__,
                )
                veracity_conflict_pass = {"error": type(exc).__name__}

        return {
            "veracity_conflict_pass": veracity_conflict_pass,
            "degradation": self.degrade_episodic(dry_run=dry_run),
        }

    @_snapshot_beam_host_llm
    def sleep(self, dry_run: bool = False, force: bool = False,
              _fleet_census: bool = True) -> Dict:
        """
        Consolidate old working_memory for this session into episodic summaries.
        Uses a local lightweight LLM when available; falls back to aaak
        compression if the model is missing or inference fails.

        Post-E3 (additive): the source working_memory rows are NOT
        deleted. Instead they're marked with consolidated_at = NOW
        so the next sleep cycle skips them. Originals remain
        recallable alongside the new episodic summary.

        Note: this method intentionally remains session-scoped. Use
        sleep_all_sessions() for maintenance that consolidates eligible old
        working memories across inactive sessions.

        When force=True, skips the age cutoff and consolidates all
        non-consolidated working memories immediately regardless of age.

        Post-E8b (additive): every sleep pass also emits
        ``fleet_conflict_census`` — a read-only cross-bank census of conflict
        rows (see :mod:`mnemosyne.core.fleet_census`) recomputed here rather
        than inherited, because the disposition policy's accepted-scope bound
        is stated against it and an asserted bound decays. It runs on the
        no-op paths too: a pass with nothing to consolidate still owes the
        bound. ``_fleet_census=False`` is a private opt-out for
        sleep_all_sessions, which runs this method once per session and
        therefore takes the census once for the whole pass instead of N times.

        Conflict-ledger drain (additive): a non-dry-run sleep also runs the
        veracity consolidator's documented conflict pass once
        (``run_consolidation_pass``), bounded by the same
        MNEMOSYNE_CONFLICT_PAIR_BUDGET / MNEMOSYNE_CONFLICT_TIME_BUDGET_S
        limits as LLM conflict validation and recorded under
        ``veracity_conflict_pass`` in the result. Best-effort: a pass
        failure is logged and never fails the sleep; dry runs skip it
        (the pass writes).
        """
        from mnemosyne.core.aaak import encode as aaak_encode
        from mnemosyne.core import local_llm
        from mnemosyne.core.filters import current_write_policy

        sleep_write_policy = None
        cursor = self.conn.cursor()
        selection_time = datetime.now(timezone.utc)
        _cutoff_raw = (
            selection_time - timedelta(hours=WORKING_MEMORY_TTL_HOURS // 2)
        ).isoformat()
        if force:
            # Skip age cutoff: consolidate all non-consolidated working memories
            _cutoff_raw = datetime.max.isoformat()
        # Naive-UTC normalized for the chronological SQL predicate (see
        # _utc_cutoff_sql: SQL-side datetime(?) on the 9999 sentinel is
        # NULL on some SQLite builds, which would make force a silent no-op).
        cutoff = _utc_cutoff_sql(_cutoff_raw)
        # COALESCE(session_id, 'default') so a "default"-session beam also
        # consolidates rows with literal NULL session_id (which can land
        # via imports or schema migrations). Without the COALESCE these
        # NULL-session rows are stranded -- sleep_all_sessions's GROUP BY
        # collects them as a NULL group, maps to "default" for the loop,
        # then beam.sleep("default") would query session_id = 'default'
        # and miss the NULL rows. See Codex /review note for C9.
        # consolidated_at IS NULL filters out rows already processed by
        # a prior sleep so we don't re-summarize the same originals.
        # pinned = 1 items survive consolidation and stay in working memory.
        # Chronological selection: datetime() parses ISO-8601 including
        # UTC offsets and normalizes to UTC, so offset-bearing rows hit the
        # right side of the cutoff (a raw TEXT compare misclassifies them
        # at day boundaries). Unparseable values — and datetime() keyword
        # inputs like 'now'/'subsec', which would otherwise read the live
        # clock and become immortal — degrade to the epoch so every poison
        # form stays eligible (never stranded, never immortal) and sorts
        # earliest, the same degradation contract as the Python side in
        # _row_sort_key.
        cursor.execute(f"""
            SELECT id, content, source, timestamp, importance, metadata_json, scope, valid_until, veracity, event_date, event_date_precision, superseded_by,
                   consolidated_at AS _prev_consolidated,
                   consolidation_claimed_at AS _prev_claim,
                   author_id, author_type
            FROM working_memory
            WHERE COALESCE(session_id, 'default') = ?
              AND {_SQL_CHRONO_TS} < ?
              -- Round-7 R7-B1: exclude rows whose timestamp cannot be
              -- placed on the timeline BEFORE the LIMIT window. Without
              -- this, a backlog of unplaceable rows fills the whole
              -- batch every pass (they sort first) and eligible rows
              -- behind them never consolidate. The Python filter below
              -- stays as a second validation gate.
              AND {_SQL_PLACEABLE_TS}
              AND {_SLEEP_ELIGIBLE_SQL}
              AND (pinned IS NULL OR pinned = 0)
            ORDER BY {_SQL_CHRONO_TS} ASC
            LIMIT {SLEEP_BATCH_SIZE}
        """, (self.session_id, cutoff, selection_time.isoformat(), _orphan_cutoff()))
        rows = cursor.fetchall()
        # Skip rows whose timestamp cannot actually be placed on the
        # timeline (round-6 F3a): consolidating an all-bad group stamped
        # the summary 1970 and excluded it from every date window. The
        # 'now'/'subsec' producer sentinels ARE placeable (the SQL
        # predicate epoch-degrades them to the current instant by
        # design), so only genuinely unplaceable values are skipped;
        # they stay unclaimed and trim's epoch-degrade collects them.
        rows = [r for r in rows
                if (isinstance(r["timestamp"], str)
                    and r["timestamp"].strip().lower() in ("now", "subsec"))
                or _import_timestamp_ok(r["timestamp"])]
        if not rows:
            # Round-7 R7-B2: make a poisoned backlog visible instead of a
            # bare no_op — unplaceable-timestamp rows are excluded by the
            # SQL predicate above; surface the count so operators can act.
            cursor.execute(f"""
                SELECT COUNT(*) AS n
                FROM working_memory
                WHERE COALESCE(session_id, 'default') = ?
                  AND NOT {_SQL_PLACEABLE_TS}
                  AND consolidated_at IS NULL
                  AND (pinned IS NULL OR pinned = 0)
            """, (self.session_id,))
            blocked = cursor.fetchone()["n"]
            result = {"status": "no_op", "message": "No old working memories to consolidate",
                      "conflicts_resolved": 0, "conflicts_detected_only": 0}
            if blocked:
                result["filtered_unplaceable"] = blocked
                result["message"] = (
                    f"No eligible rows; {blocked} row(s) have unparseable "
                    "timestamps and are excluded from consolidation"
                )
            else:
                # Pinned rows (import-quarantine backlog: epoch + pinned=1)
                # are exempt from sleep by design; surface them so a
                # growing quarantine set is visible instead of a bare
                # no_op (they are reclaimable only via update_working).
                cursor.execute("""
                    SELECT COUNT(*) AS n
                    FROM working_memory
                    WHERE COALESCE(session_id, 'default') = ?
                      AND pinned = 1
                      AND consolidated_at IS NULL
                """, (self.session_id,))
                pinned_exempt = cursor.fetchone()["n"]
                if pinned_exempt:
                    result["pinned_exempt"] = pinned_exempt
                    result["message"] = (
                        f"No eligible rows; {pinned_exempt} pinned row(s) "
                        "are exempt from consolidation (import quarantine); "
                        "re-date or unpin via update_working"
                    )
            result.update(self._run_sleep_maintenance(dry_run))
            return self._attach_fleet_conflict_census(result, _fleet_census)

        # Atomic claim: mark rows consolidated_at BEFORE writing the
        # episodic summary, gated on consolidated_at IS STILL NULL.
        # This serves two roles at once:
        # (1) concurrent sleep() callers -- a second process that also
        #     SELECTed the same rows finds rowcount=0 on its claim and
        #     bails before producing a duplicate summary
        # (2) crash safety -- if the process dies after the claim but
        #     before episodic INSERT, the next sleep cycle finds
        #     consolidated_at set and skips them rather than producing
        #     a duplicate. The flip side is a possible orphan claim
        #     (marker set, no summary) -- acceptable; the originals
        #     remain recallable and a manual "reclaim" can clear
        #     consolidated_at if needed.
        # The dry_run branch skips the claim entirely so it stays
        # side-effect-free.
        recovered_orphans = 0
        claim_stamp = None
        if not dry_run:
            now_iso = datetime.now(timezone.utc).replace(tzinfo=None).isoformat()
            claim_stamp = now_iso
            # Fresh rows are claimed while consolidated_at is NULL; a stale
            # orphan is taken over by compare-and-swap on the claim it was read
            # with, so it never leaves the trim exemption and a holder that is
            # merely slow loses the swap instead of racing us. Both honour the
            # connection's live bind limit.
            claimed_ids = self._claim_sleep_rows(rows, claim_stamp)

            if not claimed_ids:
                # Lost the race entirely. Close the connection, then still
                # report the fleet bound: this pass ran, even if it did no work.
                self.conn.commit()
                return self._attach_fleet_conflict_census({
                    "status": "no_op",
                    "message": "All eligible rows claimed by concurrent sleep",
                    "conflicts_resolved": 0,
                    "conflicts_detected_only": 0,
                }, _fleet_census)

            # Filter rows to only those we successfully claimed.
            recovered_orphans = sum(
                1 for r in rows
                if r["id"] in claimed_ids and r["_prev_consolidated"] is not None
            )
            rows = [r for r in rows if r["id"] in claimed_ids]
            self.conn.commit()
            # The claim flips consolidated_at on live working rows, which
            # changes default dense-pool eligibility (#427 predicate);
            # drop warmed enhanced-recall entries immediately so a stale
            # result set is never served while summaries are being written.
            self._invalidate_query_cache_after_commit("sleep.claim")

        by_source: Dict[str, List[Dict]] = {}
        grouped: Dict[Tuple[str, str], List[Dict]] = {}
        for row in rows:
            item = dict(row)
            row_scope = "global" if row["scope"] == "global" else "session"
            by_source.setdefault(row["source"], []).append(item)
            grouped.setdefault((row["source"], row_scope), []).append(item)

        consolidated_ids = []
        summaries_created = 0
        claims_lost = 0
        llm_used_count = 0
        conflicts_resolved = 0
        conflicts_detected_only = 0
        model_refresh_proposals = 0
        model_refresh_applied = 0
        import time as _time

        conflict_deadline = _time.monotonic() + _CONFLICT_TIME_BUDGET_S
        conflict_calls = 0
        pairs_skipped_budget = 0
        superseded_older_ids = set()
        cross_scope_retired_ids = set()
        # Validate same-source conflicts before building scope-specific summaries.
        for items in by_source.values():
            # --- Phase 1: heuristic conflict detection (no LLM) ---
            if len(items) >= 2:
                global_ids = {item["id"] for item in items if item["scope"] == "global"}
                # A session-only replacement cannot supersede a globally visible row.
                conflicts = [
                    (older_id, newer_id) for older_id, newer_id in self._detect_conflicts(items)
                    if older_id not in global_ids or newer_id in global_ids
                ]
                # Account for every candidate up front; only a successful
                # durable invalidation moves a pair into the resolved bucket.
                conflicts_detected_only += len(conflicts)
                from mnemosyne.core.llm_conflict_detector import (
                    LLM_CONFLICT_DETECTION_ENABLED,
                    conflict_endpoint_is_safe,
                    validate_conflict_pair,
                )
                if LLM_CONFLICT_DETECTION_ENABLED and conflict_endpoint_is_safe():
                    content_map = {item["id"]: item["content"] for item in items}
                    for older_id, newer_id in conflicts:
                        if dry_run or older_id in superseded_older_ids:
                            continue
                        if (conflict_calls >= _CONFLICT_PAIR_BUDGET
                                or _time.monotonic() >= conflict_deadline):
                            pairs_skipped_budget += 1
                            continue
                        conflict_calls += 1
                        cross_scope = newer_id in global_ids and older_id not in global_ids
                        try:
                            is_conflict, confidence, correct_fact, _status = validate_conflict_pair(
                                content_map.get(older_id, ""),
                                content_map.get(newer_id, ""),
                                session_id=self.session_id,
                                db_path=self.db_path,
                                deadline=conflict_deadline,
                            )
                            if is_conflict is not True:
                                continue
                            # The supersession and its provenance are one unit.
                            # Begin before invalidate() so it joins this transaction
                            # instead of committing an unlogged invalidation itself.
                            with _guarded_transaction(self.conn):
                                if not self.conn.in_transaction:
                                    self.conn.execute("BEGIN IMMEDIATE")
                                unchanged = self._reviewed_text_unchanged(tuple(
                                    ("working_memory", mid, content_map[mid])
                                    for mid in (older_id, newer_id)
                                ))
                                invalidated = unchanged and self.invalidate(
                                    older_id, replacement_id=newer_id,
                                    bank="working_memory", replacement_bank="working_memory",
                                    defer_cache_invalidation=True,
                                )
                                if invalidated:
                                    validation_cursor = self.conn.execute(
                                        "INSERT INTO memory_validations"
                                        " (memory_id, validator, action, new_content, note)"
                                        " VALUES (?, ?, ?, ?, ?)",
                                        (
                                            older_id,
                                            "llm_conflict",
                                            "invalidated",
                                            # A cross-scope verdict can quote the private input.
                                            content_map[newer_id] if cross_scope else (correct_fact or ""),
                                            json.dumps({
                                                "confidence": confidence,
                                                "replacement_id": newer_id,
                                            }),
                                        ),
                                    )
                                    if validation_cursor.rowcount != 1:
                                        raise sqlite3.IntegrityError("Conflict provenance was not inserted")
                                    if cross_scope:
                                        self.conn.execute(
                                            "UPDATE working_memory SET consolidation_claimed_at = NULL "
                                            "WHERE id = ? AND consolidation_claimed_at = ?",
                                            (older_id, claim_stamp),
                                        )
                        except Exception as exc:
                            # Exception messages may contain prompts, URLs or credentials.
                            logger.warning(
                                "Conflict validation/persistence failed (%s); pair left detected-only",
                                type(exc).__name__,
                            )
                            continue
                        if invalidated:
                            # Invalidate only after commit: another reader may have
                            # refilled the cache before this transaction became visible.
                            self._invalidate_query_cache_after_commit("sleep.conflict")
                            superseded_older_ids.add(older_id)
                            if cross_scope:
                                cross_scope_retired_ids.add(older_id)
                            conflicts_resolved += 1
                            conflicts_detected_only -= 1
                elif LLM_CONFLICT_DETECTION_ENABLED:
                    logger.warning(
                        "Conflict LLM endpoint missing or unsafe; %d detected pair(s) left untouched",
                        len(conflicts),
                    )
                else:
                    # Heuristic-only detection must never invalidate. Cosine
                    # similarity alone cannot distinguish a true contradiction
                    # from a benign restatement of the same fact: in
                    # production this branch silently expired 59% of the
                    # memory pool (142/243 items) because weekly
                    # consolidation kept re-storing similar-looking rows and
                    # each pass invalidated the previous one with no log and
                    # no recovery (valid_until excludes the row from recall
                    # permanently). Log the pairs so operators can audit
                    # them; actual invalidation stays reserved for the
                    # LLM-validated path above.
                    if conflicts:
                        logger.info(
                            "conflict heuristics: %d similar pair(s) detected, "
                            "not auto-invalidating (LLM conflict validation disabled "
                            "via %s); enable LLM validation to resolve conflicts",
                            len(conflicts),
                            "MNEMOSYNE_LLM_CONFLICT_DETECTION",
                        )


        for (source, aggregated_scope), items in grouped.items():
            items = [
                item for item in items
                if item["id"] not in cross_scope_retired_ids
            ]
            if not items:
                continue
            lines = [item["content"] for item in items]
            ids = [item["id"] for item in items]

            aggregated_valid_until = None
            for item in items:
                valid_until = item.get("valid_until")
                # Non-text legacy values are normalized to no expiry on write.
                if isinstance(valid_until, str) and valid_until:
                    if aggregated_valid_until is None or _valid_until_active(
                        aggregated_valid_until, valid_until
                    ):
                        aggregated_valid_until = valid_until

            # E4.a.1: aggregate per-row veracity into the summary's
            # veracity label. Mode of sources with conservative tie-break.
            # Pre-fix the episodic INSERT omitted veracity and the row
            # took 'unknown' (0.8 multiplier) regardless of how confident
            # the sources were.
            aggregated_veracity = aggregate_veracity(
                [item.get("veracity") for item in items]
            )

            # #914 + dplush review 5808202311: aggregate per-row authorship
            # into the summary. The two identity fields are ONE unit: the
            # source stamp is inherited ONLY when the full
            # ``(author_id, author_type)`` tuple is identical -- unanimous --
            # across EVERY source row. Aggregating the fields independently
            # let a group of ``alice/human`` + ``bob/human`` emit
            # ``<beam author_id>/human``: a pair whose halves come from
            # different identities, misattributing the episodic record. On
            # any tuple mismatch (including an absent field on any row) BOTH
            # fields fall back to the beam identity together, matching the
            # pre-fix behavior. Rows may carry non-text author values
            # (legacy/foreign writes), so degrade those to absent.
            def _wm_author_text(item, key):
                v = item.get(key)
                if v is None:
                    return ""
                if not isinstance(v, str):
                    logger.warning(
                        "sleep: group row %r has non-text %s %r; treated as absent",
                        item.get("id"), key, v,
                    )
                    return ""
                return v if v.strip() else ""

            _author_pairs = [
                (
                    _wm_author_text(item, "author_id"),
                    _wm_author_text(item, "author_type"),
                )
                for item in items
            ]
            # Unanimous only when EVERY row carries the same COMPLETE
            # non-empty pair. A sibling row with an absent field, or any
            # disagreement on either field, must not be attributed to the
            # present rows' identity: the whole pair falls back below.
            _unanimous_pair = (
                _author_pairs[0]
                if _author_pairs
                and all(pair == _author_pairs[0] for pair in _author_pairs)
                and all(_author_pairs[0])
                else None
            )
            if _unanimous_pair is not None:
                aggregated_author_id, aggregated_author_type = _unanimous_pair
            else:
                # Pair-atomic fallback: never emit a source author_id beside
                # an uncorrelated author_type. `None` for both lets
                # consolidate_to_episodic resolve the beam identity pair.
                aggregated_author_id = None
                aggregated_author_type = None

            # --- Try LLM summarization (chunked to fit context) ---
            summary = None
            llm_succeeded = False
            if not dry_run and local_llm.llm_available():
                # --- Optional pre-compression for small local LLMs ---
                # Uses CompressionPlugin (registered in plugins.py). The env
                # var MNEMOSYNE_USE_CAVEMAN still works as a deprecated
                # fallback — see CompressionPlugin for deprecation warning.
                compression_plugin = _plugins.get_manager().get_plugin("compression")
                if compression_plugin and compression_plugin.enabled:
                    lines = compression_plugin.compress_lines(lines)

                chunks = local_llm.chunk_memories_by_budget(lines, source=source)
                if chunks and sum(len(chunk) for chunk in chunks) == len(lines):
                    invalid_reasoning = False
                    if len(chunks) == 1:
                        # All memories fit in one prompt.
                        summary = local_llm._summarize_memories(chunks[0], source=source)
                        invalid_reasoning = local_llm._is_invalid_reasoning_output(summary)
                    else:
                        # Every chunk must succeed; otherwise fall back over
                        # the complete lines list instead of publishing a subset.
                        chunk_summaries = []
                        incomplete_summary = False
                        for chunk in chunks:
                            chunk_summary = local_llm._summarize_memories(chunk, source=source)
                            if local_llm._is_invalid_reasoning_output(chunk_summary):
                                invalid_reasoning = True
                                break
                            if not chunk_summary:
                                incomplete_summary = True
                                break
                            chunk_summaries.append(chunk_summary)
                        if not invalid_reasoning and not incomplete_summary and chunk_summaries:
                            # Second-pass: summarize the chunk summaries.
                            if len(chunk_summaries) == 1:
                                summary = chunk_summaries[0]
                            else:
                                summary = local_llm._summarize_memories(
                                    chunk_summaries,
                                    source=f"{source} (consolidated)",
                                )
                                invalid_reasoning = local_llm._is_invalid_reasoning_output(summary)
                                # A failed merge leaves summary unset: the
                                # complete-input AAAK fallback below owns recovery.
                    if invalid_reasoning:
                        logger.warning(
                            "sleep: malformed reasoning trace for source=%r (items=%d) "
                            "— falling back to AAAK compression",
                            source,
                            len(items),
                        )
                        summary = None
                    if summary:
                        llm_used_count += 1
                        llm_succeeded = True

            # --- Fallback to aaak encoding ---
            if summary is None:
                if not dry_run:
                    logger.warning(
                        "sleep: LLM summarization failed for source=%r (items=%d, "
                        "llm_available=%s, last_error=%s) — falling back to AAAK compression",
                        source, len(items), local_llm.llm_available(),
                        local_llm.last_llm_failure(),
                    )
                combined = " | ".join(lines)
                compressed = aaak_encode(combined)
                summary = f"[{source}] {compressed}"

            # --- Phase 2: model-refresh inference for canonical model slots ---
            # This follows sleep by default. It asks the same configured LLM path
            # for structured candidate updates, then stores pending proposal rows
            # instead of directly overwriting canonical facts.
            proposals = []
            agent_context = str(getattr(self, "agent_context", "") or "").strip().lower()
            model_refresh_owner_id = str(getattr(self, "canonical_owner_id", "") or "").strip() or "default"
            if not dry_run and agent_context != "cron":
                try:
                    from mnemosyne.core import model_refresh
                    proposals = model_refresh.infer_model_update_proposals(items)
                except Exception:
                    proposals = []
            model_refresh_proposals += len(proposals)

            if not dry_run:
                # Originals are already claimed (consolidated_at set above).
                # Just write the summary. If consolidate_to_episodic raises
                # the claim survives -- the rows show as consolidated but
                # without a summary. That's preferable to a phantom-summary-
                # without-claim race the previous ordering allowed.
                # Summary inherits the chronologically latest source-row
                # INGEST timestamp (parsed as UTC instants; original string
                # preserved). See _latest_iso_string.
                _event_ts = None
                try:
                    _event_ts = _latest_iso_string(
                        (item.get("timestamp") for item in items),
                        normalized=True,
                    )
                except Exception:
                    _event_ts = None
                # Content-derived event date: propagate ONLY when EVERY row
                # in this group carries an event_date and all dates agree
                # (agreement is on the date string; precision is carried from
                # any dated row). A single dated row among undated ones does
                # NOT stamp the whole summary — the group's other rows may
                # describe different events. Otherwise the episodic
                # event_date stays unknown rather than being manufactured
                # from ingest time.
                _agg_event_date = None
                _agg_event_date_precision = None

                def _wm_event_date_text(item):
                    # Stored rows can carry non-text event_date values
                    # (legacy/foreign writes: BLOB, number, dict). The
                    # rows are ALREADY claimed and committed at this
                    # point, so a raise here would strand them with claim
                    # markers set and no episodic summary. Degrade any
                    # non-text value to undated instead.
                    v = item.get("event_date")
                    if v is None:
                        return ""
                    if not isinstance(v, str):
                        logger.warning(
                            "sleep: group row %r has non-text event_date "
                            "%r; treated as undated", item.get("id"), v,
                        )
                        return ""
                    return v.strip()

                _dated = [
                    item
                    for item in items
                    if _wm_event_date_text(item)
                ]
                if len(_dated) == len(items) and len(items) > 0:
                    _distinct_dates = {
                        _wm_event_date_text(item)
                        for item in _dated
                    }
                    if len(_distinct_dates) == 1:
                        _agg_event_date = _distinct_dates.pop()
                        # carry precision from the NEWEST dated row, matching
                        # the timestamp selection rule. PARSE-TOLERANT: an
                        # unparseable row sorts as the epoch instead of
                        # raising — one poison timestamp must never abort
                        # the whole consolidation batch (rows are already
                        # claimed at this point).
                        def _row_sort_key(it):
                            try:
                                return _parse_iso_datetime_utc(str(it.get("timestamp")))
                            except (TypeError, ValueError):
                                return _parse_iso_datetime_utc("1970-01-01T00:00:00")
                        _newest = max(_dated, key=_row_sort_key)
                        _newest_precision = _newest.get("event_date_precision")
                        if isinstance(_newest_precision, str):
                            _agg_event_date_precision = (
                                _newest_precision.strip() or "unknown"
                            )
                        else:
                            _agg_event_date_precision = "unknown"
                # Sanitize aggregated values: they come from stored
                # working-memory rows (import/export can carry arbitrary
                # strings), and a raise here would strand the already-
                # claimed group with no summary. Invalid -> undated group /
                # unknown precision; direct public callers of
                # consolidate_to_episodic still get the ValueError contract.
                if _agg_event_date:
                    if not _event_date_valid(_agg_event_date):
                        logger.warning(
                            "sleep: group event_date %r is not a real "
                            "YYYY-MM-DD calendar date; storing summary "
                            "without an event date",
                            _agg_event_date[:40],
                        )
                        _agg_event_date = None
                        _agg_event_date_precision = "unknown"
                if _agg_event_date_precision not in _EVENT_DATE_PRECISIONS:
                    _agg_event_date_precision = "unknown"
                if sleep_write_policy is None:
                    sleep_write_policy = current_write_policy()
                try:
                    self.consolidate_to_episodic(
                        summary=summary,
                        source_wm_ids=ids,
                        source="sleep_consolidation",
                        event_timestamp=_event_ts,
                        event_date=_agg_event_date,
                        event_date_precision=_agg_event_date_precision,
                        importance=0.6,
                        scope=aggregated_scope,
                        valid_until=aggregated_valid_until,
                        veracity=aggregated_veracity,
                        _write_kind=_SYSTEM_DERIVED_WRITE_CAPABILITY,
                        _write_policy=sleep_write_policy,
                        _claim_stamp=claim_stamp,
                        author_id=aggregated_author_id,
                        author_type=aggregated_author_type,
                        metadata={
                            "original_count": len(items),
                            "source": source,
                            "llm_used": llm_succeeded
                        }
                    )
                except _SleepClaimLost:
                    # An invalidation or another pass can make the claimed
                    # input stale while the summarizer is running.
                    logger.warning(
                        "sleep: claim %s on %d row(s) no longer allows publication; "
                        "discarding this summary", claim_stamp, len(ids),
                    )
                    claims_lost += 1
                    continue
                if proposals:
                    from mnemosyne.core import model_refresh
                    proposal_ts = datetime.now(timezone.utc).replace(tzinfo=None).isoformat()
                    for proposal in proposals:
                        metadata = model_refresh.prepare_proposal_metadata(proposal, source_wm_ids=ids)
                        proposal_id = self.remember(
                            model_refresh.proposal_to_memory_content(proposal),
                            source="sleep_model_refresh_proposal",
                            # Compose both hardenings: coerce_confidence()
                            # degrades NaN/Infinity/text/bool to 0.5 and
                            # clamps to [0, 1] (this runs AFTER the claim
                            # commit, so a raise or a NaN here strands this
                            # group's consolidation_claimed_at); then
                            # cap_proposal_importance() caps the result —
                            # the LLM's self-reported confidence is not a
                            # retrieval priority. Raw value stays in
                            # metadata. (#506)
                            importance=cap_proposal_importance(
                                model_refresh.coerce_confidence(
                                    proposal.get("confidence"), 0.5
                                )
                            ),
                            metadata=metadata,
                            scope="session",
                            veracity="inferred",
                            trust_tier="DERIVED",
                            _write_kind=_SYSTEM_DERIVED_WRITE_CAPABILITY,
                        )
                        # Proposal rows are review artifacts from this sleep pass,
                        # not fresh raw memories that should recursively trigger
                        # another sleep loop.
                        cursor.execute(
                            "UPDATE working_memory SET consolidated_at = ?, consolidation_claimed_at = NULL WHERE id = ?",
                            (proposal_ts, proposal_id),
                        )
                        if model_refresh.maybe_auto_apply_model_refresh_proposal(self, proposal_id, owner_id=model_refresh_owner_id):
                            model_refresh_applied += 1
                    self.conn.commit()
                for _chunk in _recall_id_batches(self.conn, ids, 1):
                    group_placeholders = ",".join("?" * len(_chunk))
                    cursor.execute(
                        f"UPDATE working_memory SET consolidation_claimed_at = NULL "
                        f"WHERE id IN ({group_placeholders}) "
                        f"AND consolidation_claimed_at = ?",
                        (*_chunk, claim_stamp),
                    )
                # Commit the claim-clear NOW. Leaving this UPDATE uncommitted
                # opened an implicit write transaction that stayed open across
                # the NEXT group's LLM calls (validate_conflict_pair /
                # summarize_memories — remote API seconds-to-minutes, local
                # GGUF fallback unbounded), holding the SQLite write lock the
                # whole time and failing every concurrent tool call with
                # "database is locked". Observed wedging a live instance for
                # 7+ hours with a frozen 52MB WAL.
                self.conn.commit()
            consolidated_ids.extend(ids)
            summaries_created += 1

        method = "llm" if llm_used_count == summaries_created else ("llm+aaak" if llm_used_count > 0 else "aaak")
        if not dry_run:
            cursor.execute("""
                INSERT INTO consolidation_log (session_id, items_consolidated, summary_preview, created_at)
                VALUES (?, ?, ?, ?)
            """, (
                self.session_id,
                len(consolidated_ids),
                f"{summaries_created} summaries ({method}) from {len(consolidated_ids)} items",
                datetime.now(timezone.utc).replace(tzinfo=None).isoformat(),
            ))
            self.conn.commit()

        if pairs_skipped_budget:
            logger.warning(
                "conflict validation budget reached: %d pair(s)"
                " skipped this sleep", pairs_skipped_budget,
            )

        maintenance = self._run_sleep_maintenance(dry_run)
        if not dry_run:
            # Summaries + degradation both changed recallable content.
            self._invalidate_query_cache_after_commit("sleep")

        logger.info(
            "sleep: consolidated=%d summaries=%d conflicts=%d llm=%s method=%s",
            len(consolidated_ids), summaries_created, conflicts_resolved,
            llm_used_count > 0, method,
        )

        result = {
            "status": "dry_run" if dry_run else "consolidated",
            "items_consolidated": len(consolidated_ids),
            "summaries_created": summaries_created,
            "conflicts_resolved": conflicts_resolved,
            "conflicts_detected_only": conflicts_detected_only,
            "llm_used": llm_used_count,
            "method": method,
            "consolidated_ids": consolidated_ids,
            "recovered_orphans": recovered_orphans,
            "claims_lost": claims_lost,
            **maintenance,
            "model_refresh": {
                "proposals": model_refresh_proposals,
                "applied": model_refresh_applied,
            }
        }
        return self._attach_fleet_conflict_census(result, _fleet_census)

    @_snapshot_beam_host_llm
    def sleep_all_sessions(self, dry_run: bool = False, force: bool = False) -> Dict:
        """
        Consolidate eligible old working memories across all sessions.

        This is the maintenance-oriented counterpart to sleep(), which remains
        scoped to self.session_id. It prevents inactive sessions from leaving
        old working_memory rows stranded after they pass the sleep cutoff.

        When force=True, skips the age cutoff and consolidates all
        non-consolidated working memories across all sessions immediately.

        Queued conflict probes are shared across the sweep: each queue entry
        is retried at most once, not once per session. ``federation_deferred``
        reports whether queued work was left for a later run, and
        ``federation_retry_counts`` carries aggregate counters. A dry run
        probes nothing, so it reports False and zeros.
        """
        # Never carry sweep state into the next run.
        retry_sweep = ConflictRetrySweep() if ConflictRetrySweep is not None else None
        # Claims a crashed sleep() left behind (consolidated_at set, no summary
        # completing that claim) are recovered inside sleep() itself, per
        # session, by compare-and-swap on the claim they were read with. The
        # row keeps its trim exemption throughout and is re-summarized in the
        # same pass, so there is no window between "released" and "summarized".
        reclaimed_orphans = 0
        cursor = self.conn.cursor()
        selection_time = datetime.now(timezone.utc)
        _cutoff_raw = (
            selection_time - timedelta(hours=WORKING_MEMORY_TTL_HOURS // 2)
        ).isoformat()
        if force:
            _cutoff_raw = datetime.max.isoformat()
        cutoff = _utc_cutoff_sql(_cutoff_raw)
        # Mirror sleep()'s filter: only count rows that haven't been
        # consolidated yet, so we don't redo work on every maintenance pass.
        cursor.execute(f"""
            SELECT session_id, COUNT(*) AS eligible
            FROM working_memory
            WHERE {_SQL_CHRONO_TS} < ?
              AND {_SQL_PLACEABLE_TS}
              AND {_SLEEP_ELIGIBLE_SQL}
              AND (pinned IS NULL OR pinned = 0)
            GROUP BY session_id
            ORDER BY MIN({_SQL_CHRONO_TS}) ASC
        """, (cutoff, selection_time.isoformat(), _orphan_cutoff()))
        session_rows = cursor.fetchall()
        if not session_rows:
            with self._conflict_retry_scope(retry_sweep):
                maintenance = self._run_sleep_maintenance(dry_run)
            if not dry_run:
                self._deduplicate_memoria_cross_session()
            return self._attach_fleet_conflict_census({
                "status": "no_op",
                "message": "No old working memories to consolidate",
                "conflicts_resolved": 0,
                "conflicts_detected_only": 0,
                "sessions_scanned": 0,
                "reclaimed_orphans": reclaimed_orphans,
                "sessions_consolidated": 0,
                "items_consolidated": 0,
                "summaries_created": 0,
                "llm_used": 0,
                "errors": 0,
                "model_refresh": {"proposals": 0, "applied": 0},
                "session_results": [],
                **maintenance,
                **self._federation_retry_status(retry_sweep, dry_run=dry_run),
            })

        session_results = []
        sessions_consolidated = 0
        items_consolidated = 0
        summaries_created = 0
        llm_used = 0
        errors = []
        model_refresh_proposals = 0
        model_refresh_applied = 0
        conflicts_resolved = 0
        conflicts_detected_only = 0

        for row in session_rows:
            session_id = row["session_id"] if hasattr(row, "keys") else row[0]
            if session_id is None:
                session_id = "default"
            try:
                # Pass author_id/author_type so the alien-session BeamMemory
                # tags consolidated episodic rows with the caller's authorship
                # (e.g. a maintenance bot can audit-recall its own work).
                #
                # channel_id is intentionally NOT propagated. BeamMemory.__init__
                # defaults channel_id to its own session_id when None -- passing
                # self.channel_id (which may itself be the caller's defaulted
                # session_id) would tag alien rows with the caller's channel,
                # creating cross-session pollution where filter by
                # channel_id=caller surfaces alien content. Letting it default
                # to the alien session_id is the semantically correct behavior.
                # See C9 + adversarial review in the memory-contract ledger.
                beam = self if session_id == self.session_id else BeamMemory(
                    session_id=session_id,
                    db_path=self.db_path,
                    author_id=self.author_id,
                    author_type=self.author_type,
                )
                # Covers the whole session sleep, not just its maintenance:
                # storing a summary can also drain the queue.
                with beam._conflict_retry_scope(retry_sweep):
                    result = beam.sleep(dry_run=dry_run, force=force, _fleet_census=False)
                result = dict(result)
                result["session_id"] = session_id
                result["eligible"] = row["eligible"] if hasattr(row, "keys") else row[1]
                reclaimed_orphans += int(result.get("recovered_orphans", 0) or 0)
                session_results.append(result)

                if result.get("status") in ("consolidated", "dry_run"):
                    sessions_consolidated += 1
                    items_consolidated += int(result.get("items_consolidated", 0) or 0)
                    summaries_created += int(result.get("summaries_created", 0) or 0)
                    llm_used += int(result.get("llm_used", 0) or 0)
                    conflicts_resolved += int(result.get("conflicts_resolved", 0) or 0)
                    conflicts_detected_only += int(result.get("conflicts_detected_only", 0) or 0)
                    refresh = result.get("model_refresh") or {}
                    model_refresh_proposals += int(refresh.get("proposals", 0) or 0)
                    model_refresh_applied += int(refresh.get("applied", 0) or 0)
            except Exception as exc:
                logger.error(
                    "sleep_all_sessions: session %r consolidation failed: %s",
                    session_id, exc, exc_info=True,
                )
                errors.append({"session_id": session_id, "error": repr(exc)})

        # Run tiered degradation after all-sessions consolidation
        degrade_result = self.degrade_episodic(dry_run=dry_run)

        # Cross-session MEMORIA dedup: clean up redundant entries across sessions
        if not dry_run:
            self._deduplicate_memoria_cross_session()

        result = {
            "status": "dry_run" if dry_run else ("consolidated" if items_consolidated else "no_op"),
            "sessions_scanned": len(session_rows),
            "reclaimed_orphans": reclaimed_orphans,
            "sessions_consolidated": sessions_consolidated,
            "items_consolidated": items_consolidated,
            "summaries_created": summaries_created,
            "llm_used": llm_used,
            "errors": len(errors),
            "error_details": errors,
            "conflicts_resolved": conflicts_resolved,
            "conflicts_detected_only": conflicts_detected_only,
            "model_refresh": {
                "proposals": model_refresh_proposals,
                "applied": model_refresh_applied,
            },
            "session_results": session_results,
            "degradation": degrade_result,
            **self._federation_retry_status(retry_sweep, dry_run=dry_run),
        }
        # One census for the whole maintenance pass: the per-session
        # beam.sleep() calls above ran with _fleet_census=False.
        return self._attach_fleet_conflict_census(result)

    def _supersede_with_provenance(self, older: Dict, newer: Dict, note: Dict) -> bool:
        """Supersede `older` with `newer` and record why, as one unit.

        Both are scanned rows: `_table` names the bank and `content` is the text
        the verdict was given for.

        Returns False, leaving the row untouched, when either text changed since
        the scan, the row cannot be superseded or its `memory_validations` record
        cannot be written.
        The record holds no memory text: forgetting a memory does not remove it.
        """
        older_id, newer_id = older["id"], newer["id"]
        owns_transaction = not self.conn.in_transaction
        try:
            with _guarded_transaction(self.conn):
                # Begin before invalidate() so it joins this transaction
                # instead of committing an unlogged supersession itself.
                if owns_transaction:
                    self.conn.execute("BEGIN IMMEDIATE")
                if not self._reviewed_text_unchanged(tuple(
                    (row["_table"], row["id"], row["content"]) for row in (older, newer)
                )):
                    return False
                if not self.invalidate(
                    older_id, replacement_id=newer_id, bank=older["_table"],
                    replacement_bank=newer["_table"], defer_cache_invalidation=True,
                ):
                    return False
                cursor = self.conn.execute(
                    "INSERT INTO memory_validations"
                    " (memory_id, validator, action, new_content, note)"
                    " VALUES (?, ?, ?, ?, ?)",
                    (older_id, "llm_conflict", "invalidated", "", json.dumps(note)),
                )
                if cursor.rowcount != 1:
                    raise sqlite3.IntegrityError("Conflict provenance was not inserted")
        except Exception as exc:
            # Exception messages may contain memory content.
            logger.warning(
                "Cross-session conflict persistence failed (%s); pair left unresolved",
                type(exc).__name__,
            )
            return False
        if owns_transaction:
            self._invalidate_query_cache_after_commit("resolve.conflict")
        else:
            self._invalidate_query_cache()
            # A reader can refill the cache before the outer commit.
            self.conn._after_commit_hooks.append(
                lambda: self._invalidate_query_cache_after_commit("resolve.conflict")
            )
        return True

    def resolve_cross_session_conflicts(
        self,
        dry_run: bool = False,
        min_gap_hours: Optional[float] = None,
        max_candidates: Optional[int] = None,
        max_llm_validations: Optional[int] = None,
        llm_eval: bool = False,
    ) -> Dict:
        """Resolve factual contradictions among global-scope memories across
        sessions, exposed as an on-demand, operator-invoked tool.

        Selects not-superseded `scope='global'` rows from BOTH working_memory
        and episodic_memory across all sessions, groups them by `source`, then
        runs the existing heuristic `_detect_conflicts` over each group (sorted
        ascending). For each confirmed pair the older row is superseded via the
        cross-session-safe ``invalidate(older_id, replacement_id=newer_id)``
        (recall already filters `superseded_by IS NULL`, so the loser vanishes
        from every surface while its history is preserved).

        An apply writes one `memory_validations` row (`validator='llm_conflict'`,
        the replacement id, confidence and model in `note`) in the same
        transaction as each supersession. If that row cannot be written, the
        supersession is rolled back and the pair stays unresolved.

        Confirmation is LLM-backed via `validate_conflict_pair` only when
        `MNEMOSYNE_LLM_CONFLICT_DETECTION` is on *and* this is an explicit apply
        (`dry_run=False`). With the flag off, detector pairs are reported in
        `pairs_flagged` only: heuristics alone never supersede a row. A dry run is deterministic by default (no LLM calls,
        no memory supersession). Passing `llm_eval=True` invokes LLM vetting
        and can write cost records, but still never supersedes memories. Both
        modes return aggregate counters, not pair identities, similarity scores
        or individual verdicts. `pairs_flagged` counts detector pairs;
        `conflicts_resolved` counts the pairs this preview would supersede;
        `llm_validations` counts validator invocations, including attempts with
        no usable response. Zero confirmations do not by themselves establish
        successful negative model verdicts. A later apply can observe different
        database state or model responses.
        `min_gap_hours` relaxes the intra-conversation back-to-back heuristic
        for independent threads (default 0).

        Session-private rows are never considered (they cannot be seen
        cross-thread), so session isolation is preserved. The candidate scan is
        bounded per bank by `max_candidates` (default from
        `MNEMOSYNE_CROSS_SESSION_MAX_CANDIDATES`, else 10000) to keep the
        pairwise scan and embedding load bounded; truncation is reported in the
        result payload. LLM confirmation is also bounded per run by
        `max_llm_validations` (default from
        `MNEMOSYNE_CROSS_SESSION_MAX_LLM_VALIDATIONS`, else 20): when the cap is
        reached the pass stops issuing further validation calls and leaves any
        remaining candidate pairs pending for a later explicit run — this bounds
        network round-trips that a provider tool performs while its shared Beam
        access lock is held.

        Rejected (LLM-declined) pairs are persisted with a TTL in a local
        `cross_session_verdict_cache` table, so later runs skip already
        adjudicated pairs without re-issuing the LLM call (each run re-scans
        the whole queue, and without this the same rejected pairs burned an
        LLM validation on every run). Only VALID negative verdicts are
        cached: a validation failure (provider unavailable, invalid response
        type, malformed JSON) is a distinct status and is never persisted, so
        the next run retries the validation. Each verdict is bound to the
        content snapshots of both memories (a `content_sig`): if either
        memory is later edited (e.g. `update_working` keeps the id), the
        verdict is deleted and the pair re-adjudicated. The TTL —
        `MNEMOSYNE_CROSS_SESSION_VERDICT_TTL_DAYS`, default 30 days — bounds
        how long a verdict is trusted, so context drift is eventually
        re-adjudicated. Skipped pairs are counted in the result payload as
        `skipped_cached`. Cache reads never create schema (a missing table
        reads as an empty cache), cache writes only happen on an explicit
        apply, and they are queued during the run and flushed once after
        every LLM validation call has finished — so a cache write never
        holds the writer lock across a validation call and a dry run (incl.
        `llm_eval`) stays read-only. The flush runs on a dedicated fresh
        connection and self-commits — it is derived, best-effort state that
        deliberately does not share the caller's transaction, because a
        resolver connection whose WAL snapshot predates a concurrent writer's
        commit fails instantly (SQLITE_BUSY_SNAPSHOT) on its first write.
        The cache is best-effort: any cache failure degrades to
        the normal always-LLM behavior.

        This is phase one of the cross-session resolution work: candidate
        reporting (`dry_run=True`) and explicit apply (`dry_run=False`). An
        automatic invocation from `sleep_all_sessions` is deliberately deferred
        to a follow-up PR, so resolution only ever happens on an explicit
        operator action.

        Gated by ``MNEMOSYNE_CROSS_SESSION_CONFLICT_RESOLUTION`` (default off);
        when disabled this returns a no-op result.
        """
        if not _cross_session_conflict_resolution_enabled():
            return {
                "status": "disabled",
                "message": "cross-session conflict resolution disabled "
                           "(set MNEMOSYNE_CROSS_SESSION_CONFLICT_RESOLUTION=1)",
                "rows_scanned": 0, "pairs_flagged": 0,
                "conflicts_resolved": 0, "invalidated": 0,
                "llm_validations": 0, "skipped_cached": 0, "llm_cap_reached": False,
                "candidates_truncated": False,
            }

        if min_gap_hours is None:
            min_gap_hours = _cross_session_min_gap_hours()
        if max_candidates is None:
            max_candidates = _cross_session_max_candidates()
        # Normalize direct overrides too: a negative/zero value would otherwise
        # make LIMIT return an unbounded result set.
        max_candidates = max(1, int(max_candidates))
        if max_llm_validations is None:
            max_llm_validations = _cross_session_max_llm_validations()
        # Clamp direct overrides too: a negative/zero value would otherwise
        # make the cap trigger immediately (resolving no LLM-confirmed conflicts).
        max_llm_validations = max(1, int(max_llm_validations))

        cursor = self.conn.cursor()
        now = datetime.now(timezone.utc).isoformat()

        rows = []
        truncated = False
        scan_error = None
        for table in ("working_memory", "episodic_memory"):
            try:
                # Fetch one extra row to detect truncation accurately: the flag
                # is set only when the cap is actually hit (an exactly-full bank
                # is not truncated).
                cursor.execute(
                    f"SELECT id, content, source, timestamp, scope, session_id, superseded_by "
                    f"FROM {table} WHERE scope = 'global' "
                    f"AND superseded_by IS NULL "
                    f"AND (valid_until IS NULL OR julianday(valid_until) > julianday(?)) "
                    f"ORDER BY timestamp ASC LIMIT ?",
                    (now, max_candidates + 1),
                )
                fetched = cursor.fetchall()
                if len(fetched) > max_candidates:
                    truncated = True
                    fetched = fetched[:max_candidates]
                for r in fetched:
                    d = dict(r)
                    d["_table"] = table
                    rows.append(d)
            except Exception as exc:
                scan_error = (table, repr(exc))
                break

        if scan_error is not None:
            # A bank query failed: abort before any resolution so we never
            # mutate on a partial cross-bank scan, and surface the failure.
            # Report skipped_cached=0 so the result shape matches the other
            # paths (no cache was consulted or skipped on this abort).
            return {
                "status": "failed",
                "message": f"could not scan bank {scan_error[0]}: {scan_error[1]}",
                "rows_scanned": len(rows),
                "pairs_flagged": 0, "conflicts_resolved": 0, "invalidated": 0,
                "skipped_cached": 0,
                "llm_validations": 0, "llm_cap_reached": False,
                "candidates_truncated": truncated,
            }

        # An id is only unique per bank, so the same id can legitimately appear in
        # both working_memory and episodic_memory (or with different sources).
        # Build the ambiguous set across ALL scanned rows before grouping so a
        # duplicate anywhere makes every pair touching that id unactionable.
        id_counts: Dict[str, int] = {}
        for row in rows:
            id_counts[row["id"]] = id_counts.get(row["id"], 0) + 1
        ambiguous_ids = {mid for mid, count in id_counts.items() if count > 1}

        grouped: Dict[str, List[Dict]] = {}
        for row in rows:
            grouped.setdefault(row.get("source") or "unknown", []).append(row)
        for key in grouped:
            grouped[key].sort(key=lambda x: (x.get("timestamp") or ""))

        from mnemosyne.core.llm_conflict_detector import (
            CONFLICT_LLM_MODEL,
            LLM_CONFLICT_DETECTION_ENABLED,
            validate_conflict_pair,
        )

        pairs_flagged = 0
        conflicts_resolved = 0
        invalidated = 0
        llm_validations = 0
        llm_cap_reached = False
        # Negative cache of LLM 'reject' verdicts so repeated runs don't
        # re-burn the same already-adjudicated pairs forever (each sleep
        # re-flags the queue; without this the same first ~20 pairs in
        # sorted order spent an LLM call every run with the cap always
        # reached). Best-effort: any cache failure degrades to the normal
        # always-LLM path.
        cached_rejects = {}
        try:
            cached_rejects = self._csverdict_cached_rejects()
        except Exception:
            cached_rejects = {}
        skipped_cached = 0
        # Rejects queued during the LLM loop; flushed once, after EVERY
        # validate_conflict_pair call in this run has finished, so a cache
        # write never holds the writer lock across a later validation call.
        # Stale verdicts (content changed since the verdict) are queued for
        # deletion in the same flush.
        pending_verdicts = []
        stale_verdicts = []
        # IDs superseded, or used as a replacement/target, during THIS run.
        # Rows are SELECTed once, so in-memory state is authoritative here.
        # The sets guard chained detector pairs such as (A,B),(B,C): without
        # them we would supersede A by B and then B by C, leaving A pointing at
        # a row (B) that is itself hidden.
        superseded_now: Set[str] = set()
        replacement_now: Set[str] = set()
        for source, items in grouped.items():
            if len(items) < 2:
                continue
            conflicts = self._detect_conflicts(items, min_gap_hours=min_gap_hours)
            pairs_flagged += len(conflicts)
            if not conflicts:
                continue
            content_map = {i["id"]: i.get("content", "") for i in items}
            for older_id, newer_id in conflicts:
                if older_id in replacement_now or newer_id in replacement_now:
                    continue
                if older_id in superseded_now or newer_id in superseded_now:
                    continue
                # A duplicate id anywhere in the scanned rows is ambiguous —
                # the detector's id-only pair can't tell which copy it means, so
                # skip (never cross-supersede another bank's row).
                if older_id in ambiguous_ids or newer_id in ambiguous_ids:
                    continue
                older = next((i for i in items if i["id"] == older_id), None)
                newer = next((i for i in items if i["id"] == newer_id), None)
                if older is None or newer is None:
                    continue
                if older.get("superseded_by") or newer.get("superseded_by"):
                    continue
                # Heuristics alone never retire a row. Cosine similarity cannot
                # tell a contradiction from a restatement, so without the flag
                # (and without an llm_eval preview) the pair stays unresolved.
                confirmed = LLM_CONFLICT_DETECTION_ENABLED
                confidence = None
                # LLM confirmation runs on an explicit apply when the env flag
                # is on; a dry run is deterministic by default but can opt into
                # LLM vetting via llm_eval=True. The preview reports aggregate
                # counts without superseding memory; validation can log costs.
                run_llm = LLM_CONFLICT_DETECTION_ENABLED and not dry_run
                if dry_run and llm_eval:
                    run_llm = True
                older_content = content_map.get(older_id, "")
                newer_content = content_map.get(newer_id, "")
                pair_sig = _csverdict_content_sig(older_content, newer_content)
                cache_hit = cached_rejects.get((older_id, newer_id))
                if cache_hit is not None:
                    _conf, _expires_at, _cached_sig = cache_hit
                    if _cached_sig != pair_sig:
                        # Either memory's content changed since the verdict
                        # was recorded (e.g. update_working keeps the id),
                        # or the row predates the content_sig column and
                        # carries no signature: the verdict is stale —
                        # queue the row for deletion and fall through to
                        # re-adjudicate the pair.
                        cached_rejects.pop((older_id, newer_id))
                        stale_verdicts.append((older_id, newer_id))
                    else:
                        # This (older,newer) pair was already LLM-adjudicated
                        # as a non-contradiction for the SAME content and is
                        # still within its TTL — skip the LLM call entirely.
                        # Checked outside `if run_llm:` so a plain dry run
                        # reports the same cache skips as an apply (dry-run
                        # == apply parity).
                        cached_rejects.pop((older_id, newer_id))
                        skipped_cached += 1
                        continue
                if run_llm:
                    if llm_validations >= max_llm_validations:
                        llm_cap_reached = True
                        break
                    is_conflict, confidence, _, verdict_status = validate_conflict_pair(
                        content_map.get(older_id, ""),
                        content_map.get(newer_id, ""),
                        session_id=self.session_id,
                        db_path=self.db_path,
                    )
                    llm_validations += 1
                    confirmed = is_conflict
                    if not is_conflict and not dry_run and verdict_status == "valid":
                        # Queue the reject so later runs skip this pair.
                        # A validation FAILURE (verdict_status == "failed":
                        # unavailable response, invalid type, malformed
                        # JSON) is NOT a negative verdict — it is left
                        # uncached so the next run retries the validation.
                        # Only on a real apply: a dry run (incl. llm_eval)
                        # must stay read-only, so it reports cache hits but
                        # never pre-warms the table. The TTL bounds staleness.
                        pending_verdicts.append(
                            (older_id, newer_id, confidence,
                             older_content, newer_content))
                if not confirmed:
                    continue
                # Track chained pairs in both modes using the same simulation
                # rules. A preview never calls invalidate(); a later apply may
                # observe different state or validation responses.
                mutated = dry_run
                if not dry_run and self._supersede_with_provenance(
                    older, newer,
                    {"confidence": confidence, "replacement_id": newer_id,
                     "model": CONFLICT_LLM_MODEL, "resolver": "cross_session",
                     "bank": older["_table"], "replacement_bank": newer["_table"]},
                ):
                    invalidated += 1
                    mutated = True
                if mutated:
                    superseded_now.add(older_id)
                    replacement_now.add(newer_id)
                    # Count only pairs that were actually resolved (or, for a
                    # dry run, that would be): an invalidate() that returned
                    # False is not a resolved conflict.
                    conflicts_resolved += 1

        # Flush the queued verdicts after every LLM validation call in this
        # run has completed, so the cache never holds the writer lock across
        # a validate_conflict_pair call. A dry run (incl. llm_eval) stays
        # read-only: it reports cache hits but never writes.
        #
        # When the connection carries a caller-owned transaction, the flush
        # is queued through the connection's after-commit hook machinery: it
        # runs only AFTER the caller has committed (the writer lock must be
        # released before the flush's dedicated connection writes), and a
        # rollback drops it — the best-effort cache must not outlive the
        # rolled-back mutation, and a dropped flush simply degrades the next
        # run to re-validation. With no open transaction there is no lock to
        # wait out, so the flush runs immediately on its own connection.
        if not dry_run and (pending_verdicts or stale_verdicts):
            if self.conn.in_transaction:
                self.conn._after_commit_hooks.append(
                    lambda: self._csverdict_flush(pending_verdicts, stale_verdicts))
            else:
                try:
                    self._csverdict_flush(pending_verdicts, stale_verdicts)
                except Exception:
                    logger.debug(
                        "cross-session verdict cache flush skipped", exc_info=True)

        if pairs_flagged and not LLM_CONFLICT_DETECTION_ENABLED and not llm_eval:
            logger.info(
                "cross-session conflicts: %d pair(s) flagged, not superseding "
                "(enable MNEMOSYNE_LLM_CONFLICT_DETECTION to resolve them)",
                pairs_flagged,
            )

        if dry_run:
            status = "dry_run"
        elif invalidated:
            status = "resolved"
        elif conflicts_resolved:
            status = "partial"
        else:
            status = "no_op"

        return {
            "status": status,
            "pairs_flagged": pairs_flagged,
            "conflicts_resolved": conflicts_resolved,
            "invalidated": invalidated,
            "rows_scanned": len(rows),
            "llm_validations": llm_validations,
            "skipped_cached": skipped_cached,
            "llm_cap_reached": llm_cap_reached,
            "candidates_truncated": truncated,
        }

    # ------------------------------------------------------------------
    # Cross-session LLM reject negative-cache
    # ------------------------------------------------------------------
    _CSVERDICT_TABLE = "cross_session_verdict_cache"

    def _csverdict_table_readable(self) -> bool:
        """Return True only if the verdict-cache table exists WITH the
        content_sig column. Pure read: never creates or alters schema, so a
        dry run cannot mutate the database. An absent or legacy table reads
        as an empty cache (the apply-time writer creates/migrates it).
        """
        try:
            exists = self.conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
                (self._CSVERDICT_TABLE,),
            ).fetchone()
            if not exists:
                return False
            cols = {r[1] for r in self.conn.execute(
                f"PRAGMA table_info({self._CSVERDICT_TABLE})")}
            return "content_sig" in cols
        except Exception:
            return False

    def _csverdict_ensure_schema(self, conn: "sqlite3.Connection" = None) -> None:
        """Apply-time writer: create the verdict-cache table if absent,
        or migrate a legacy (pre-content_sig) table in place. Only the
        flush path calls this — reads never create schema. ``conn``
        defaults to ``self.conn``; the flush passes its dedicated
        connection (see ``_csverdict_flush``).
        """
        conn = conn if conn is not None else self.conn
        try:
            exists = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
                (self._CSVERDICT_TABLE,),
            ).fetchone()
        except Exception:
            exists = None
        if not exists:
            conn.execute(
                f"CREATE TABLE IF NOT EXISTS {self._CSVERDICT_TABLE} ("
                " older_id TEXT NOT NULL, newer_id TEXT NOT NULL, "
                " content_sig TEXT, "
                " verdict TEXT NOT NULL, confidence REAL, "
                " decided_at TEXT NOT NULL, expires_at TEXT NOT NULL, "
                " PRIMARY KEY (older_id, newer_id))"
            )
            return
        cols = {r[1] for r in conn.execute(
            f"PRAGMA table_info({self._CSVERDICT_TABLE})")}
        if "content_sig" not in cols:
            # Legacy shape from before content binding: add the column.
            # Rows without a signature read as stale and are re-adjudicated.
            conn.execute(
                f"ALTER TABLE {self._CSVERDICT_TABLE} "
                "ADD COLUMN content_sig TEXT")

    def _csverdict_cached_rejects(self) -> Dict[tuple, tuple]:
        """Return {(older_id, newer_id): (confidence, expires_at,
        content_sig)} for non-expired cached reject verdicts. Empty dict if
        the table is absent (or legacy) or on any error — callers treat
        that as no-cache. Never creates schema: a missing table reads as an
        empty cache, so a dry run stays read-only.
        """
        if not self._csverdict_table_readable():
            return {}
        now_iso = datetime.now(timezone.utc).isoformat()
        cursor = self.conn.cursor()
        cursor.execute(
            f"SELECT older_id, newer_id, confidence, expires_at, content_sig "
            f"FROM {self._CSVERDICT_TABLE} WHERE verdict = 'reject'"
        )
        out: Dict[tuple, tuple] = {}
        for older_id, newer_id, conf, expires_at, sig in cursor.fetchall():
            if expires_at and expires_at < now_iso:
                continue
            out[(older_id, newer_id)] = (conf, expires_at, sig)
        return out

    def _csverdict_flush(self, pending: list, stale: list) -> None:
        """Persist queued rejects (and delete stale rows) in one batch.

        Runs on a dedicated fresh connection, not ``self.conn``. The
        resolver's connection opened a WAL read snapshot when it loaded
        the memories at the start of the run, and in WAL mode any
        connection whose snapshot predates a concurrent writer's commit
        fails INSTANTLY (SQLITE_BUSY_SNAPSHOT — no busy-timeout wait)
        when it makes its first write. That is exactly the concurrent
        scenario this cache must survive: another session writing while
        the apply validates. A fresh connection takes a fresh snapshot,
        applies the standard busy timeout, and commits the batch itself.

        The cache is derived, best-effort state, so it deliberately does
        NOT share the caller's transaction: a rolled-back invalidate
        still leaves a valid reject verdict, and a failed flush simply
        degrades the next run to re-validation. It is invoked either
        directly (no open transaction on the connection, so no writer lock
        to wait out) or through an after-commit hook (a caller-owned
        transaction is still open, so the caller's commit must land first);
        in neither case does it commit the caller's transaction.
        Stale deletions run first so a pair that is both stale and
        re-rejected this run ends up with its NEW verdict.
        """
        import sqlite3 as _sqlite3

        conn = _sqlite3.connect(str(self.db_path), timeout=5.0)
        try:
            self._csverdict_ensure_schema(conn)
            now = datetime.now(timezone.utc)
            expires = now + timedelta(days=_cross_session_verdict_ttl_days())
            now_iso = now.isoformat()
            expires_iso = expires.isoformat()

            for older_id, newer_id in stale:
                conn.execute(
                    f"DELETE FROM {self._CSVERDICT_TABLE} "
                    "WHERE older_id = ? AND newer_id = ?",
                    (older_id, newer_id),
                )
            for older_id, newer_id, conf, older_c, newer_c in pending:
                sig = _csverdict_content_sig(older_c, newer_c)
                conn.execute(
                    f"INSERT INTO {self._CSVERDICT_TABLE} "
                    "(older_id, newer_id, content_sig, verdict, confidence, "
                    " decided_at, expires_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?) "
                    "ON CONFLICT(older_id, newer_id) DO UPDATE SET "
                    "content_sig=excluded.content_sig, "
                    "verdict=excluded.verdict, confidence=excluded.confidence, "
                    "decided_at=excluded.decided_at, expires_at=excluded.expires_at",
                    (older_id, newer_id, sig, "reject", conf,
                     now_iso, expires_iso),
                )
            conn.commit()
        finally:
            conn.close()

    def get_consolidation_log(self, limit: int = 10) -> List[Dict]:
        cursor = self.conn.cursor()
        cursor.execute("""
            SELECT id, session_id, items_consolidated, summary_preview, created_at
            FROM consolidation_log
            WHERE session_id = ?
            ORDER BY created_at DESC
            LIMIT ?
        """, (self.session_id, limit))
        return [dict(row) for row in cursor.fetchall()]

    # ------------------------------------------------------------------
    # MEMORIA dedup
    # ------------------------------------------------------------------
    def _deduplicate_memoria_cross_session(self) -> dict:
        """Cross-session dedup for MEMORIA tables.

        During sleep_all_sessions, redundant entries accumulate across
        sessions (same fact key, same instruction topic, same preference).
        This method:
        - Keeps the most recent entry per unique key+topic across all sessions
        - For instructions: deactivates duplicates (active=0)
        - For preferences: merges evolution chains
        Returns summary counts.
        """
        result = {}
        cursor = self.conn.cursor()

        # 1. Instructions: deactivate duplicates by topic
        cursor.execute("""
            SELECT topic, COUNT(*) as cnt, MAX(message_idx) as latest
            FROM memoria_instructions
            GROUP BY topic
            HAVING cnt > 1
        """)
        dup_topics = cursor.fetchall()
        deactivated = 0
        for topic, cnt, latest_idx in dup_topics:
            cursor.execute("""
                UPDATE memoria_instructions
                SET active = 0
                WHERE topic = ? AND message_idx < ? AND active = 1
            """, (topic, latest_idx))
            deactivated += cursor.rowcount
        result["instructions_deactivated"] = deactivated

        # 2. Preferences: merge evolution chains by topic key
        cursor.execute("""
            SELECT topic, COUNT(*) as cnt, MAX(message_idx) as latest
            FROM memoria_preferences
            GROUP BY topic
            HAVING cnt > 1
        """)
        dup_prefs = cursor.fetchall()
        merged_evo = 0
        for topic, cnt, latest_idx in dup_prefs:
            # Get previous preference to set as evolution
            prev = cursor.execute("""
                SELECT preference FROM memoria_preferences
                WHERE topic = ? AND message_idx < ?
                ORDER BY message_idx DESC LIMIT 1
            """, (topic, latest_idx)).fetchone()
            if prev:
                cursor.execute("""
                    UPDATE memoria_preferences
                    SET evolution = ?
                    WHERE topic = ? AND message_idx = ?
                """, (f"was: {prev[0][:120]}", topic, latest_idx))
                merged_evo += 1
        result["preference_evolutions_merged"] = merged_evo

        # 3. KG: remove exact duplicate triples
        cursor.execute("""
            DELETE FROM memoria_kg
            WHERE rowid NOT IN (
                SELECT MIN(rowid) FROM memoria_kg
                GROUP BY subject, predicate, object
            )
        """)
        result["kg_duplicates_removed"] = cursor.rowcount

        self.conn.commit()
        result["status"] = "ok"
        return result

    # ------------------------------------------------------------------
    # Export / Import
    # ------------------------------------------------------------------
    def export_to_dict(self) -> Dict:
        """
        Export all BEAM data to a portable dictionary.
        Includes working_memory, episodic_memory, embeddings, scratchpad,
        and consolidation_log across ALL sessions (not just current).
        """
        cursor = self.conn.cursor()
        export = {
            "mnemosyne_export": {
                "version": "1.0",
                "export_date": datetime.now().isoformat(),
                "source_db": str(self.db_path),
                "component": "beam"
            }
        }

        # Working memory (all sessions). veracity is now part of the
        # row's recall-scoring identity (post-E4 -- the multiplier
        # applies to working_memory hits), so it must survive
        # backup/restore. Without it, restored rows collapse to
        # 'unknown' and lose their per-row trust signal.
        # post-E3: consolidated_at carries the sleep marker; without it
        # on the export, restored DBs would re-summarize every already-
        # slept row on next sleep.
        # NOTE: the recall multiplier at beam.py::recall (the
        # `if r.get("tier") == "working":` block) depends on veracity
        # being in the row dict; do not drop it from this
        # SELECT without updating the multiplier path.
        cursor.execute("""
            SELECT id, content, source, timestamp, session_id, importance,
                   metadata_json, valid_until, superseded_by, scope,
                   recall_count, last_recalled, created_at, veracity,
                   consolidated_at, consolidation_claimed_at,
                   event_date, event_date_precision, pinned, channel_id, trust_tier,
                   author_id, author_type
            FROM working_memory
            ORDER BY session_id, timestamp
        """)
        export["working_memory"] = [dict(row) for row in cursor.fetchall()]

        # Episodic memory (all sessions)
        cursor.execute("""
            SELECT rowid, id, content, source, timestamp, session_id, importance,
                   metadata_json, summary_of, valid_until, superseded_by, scope,
                   recall_count, last_recalled, created_at,
                   event_date, event_date_precision, channel_id, trust_tier,
                   author_id, author_type
            FROM episodic_memory
            ORDER BY session_id, timestamp
        """)
        export["episodic_memory"] = [dict(row) for row in cursor.fetchall()]

        # Episodic embeddings from vec_episodes
        export["episodic_embeddings"] = []
        if _vec_available(self.conn):
            try:
                cursor.execute("SELECT rowid, embedding FROM vec_episodes")
                for row in cursor.fetchall():
                    emb = row["embedding"]
                    if isinstance(emb, bytes):
                        emb = list(emb)
                    elif isinstance(emb, str):
                        try:
                            emb = json.loads(emb)
                        except Exception:
                            logger.info("Regex extraction failed, skipping", exc_info=True)
                    export["episodic_embeddings"].append({
                        "rowid": row["rowid"],
                        "embedding": emb
                    })
            except Exception:
                logger.info("Regex extraction failed, skipping", exc_info=True)

        # Scratchpad (all sessions)
        cursor.execute("""
            SELECT id, content, session_id, created_at, updated_at
            FROM scratchpad
            ORDER BY session_id, updated_at
        """)
        export["scratchpad"] = [dict(row) for row in cursor.fetchall()]

        # Consolidation log (all sessions)
        cursor.execute("""
            SELECT id, session_id, items_consolidated, summary_preview, created_at
            FROM consolidation_log
            ORDER BY session_id, created_at
        """)
        export["consolidation_log"] = [dict(row) for row in cursor.fetchall()]

        return export

    def import_from_dict(self, data: Dict, force: bool = False) -> Dict:
        """
        Import BEAM data from a dictionary produced by export_to_dict().
        Idempotent by default: skips records whose id already exists.
        Set force=True to overwrite existing records.
        Returns import statistics.
        """
        stats = {
            "working_memory": {"inserted": 0, "skipped": 0, "overwritten": 0},
            "episodic_memory": {"inserted": 0, "skipped": 0, "overwritten": 0, "embeddings_inserted": 0},
            "scratchpad": {"inserted": 0, "updated": 0},
            "consolidation_log": {"inserted": 0, "skipped": 0, "overwritten": 0},
        }
        cursor = self.conn.cursor()

        # -- Working memory --
        for item in data.get("working_memory", []):
            mid = item.get("id")
            # Quarantine policy for rows with unusable timestamps: the row
            # is preserved (not dropped — a restore must not be lossy) with
            # the epoch timestamp actually bound below, and pinned=1 so
            # neither trim nor sleep collects it. The operator re-dates or
            # unpins explicitly; nothing happens to the row silently.
            _ts_for_insert = item.get("timestamp")
            _pin_for_insert = item.get("pinned", 0)
            if not isinstance(_pin_for_insert, int) or isinstance(_pin_for_insert, bool):
                _pin_for_insert = 1 if _pin_for_insert else 0
            if not _import_timestamp_ok(item.get("timestamp")):
                _ts_for_insert = "1970-01-01T00:00:00"
                _pin_for_insert = 1
                stats["working_memory"]["imported_bad_timestamp"] = (
                    stats["working_memory"].get("imported_bad_timestamp", 0) + 1
                )
                logger.warning(
                    "import_from_dict: working row %r has unusable timestamp"
                    " %r; preserved with epoch timestamp and pinned=1"
                    " (exempt from trim and sleep until re-dated/unpinned)",
                    mid, item.get("timestamp"),
                )
            else:
                # Accepted values may carry an offset or Z suffix (RFC 3339);
                # store naive UTC so recall()'s lexicographic date filters
                # and the UTC cutoffs place the row on the right day.
                _ts_for_insert = _parse_iso_datetime_utc(
                    item.get("timestamp").strip()
                ).replace(tzinfo=None).isoformat()
            cursor.execute("SELECT 1 FROM working_memory WHERE id = ?", (mid,))
            exists = cursor.fetchone() is not None
            if exists and not force:
                stats["working_memory"]["skipped"] += 1
                continue
            _existing_pinned = 0
            if exists and force:
                existing_row = cursor.execute(
                    "SELECT rowid, pinned FROM working_memory WHERE id = ?", (mid,)
                ).fetchone()
                if existing_row is not None:
                    _existing_pinned = existing_row["pinned"] or 0
                    # Pin monotone on overwrite (round-7 R7-A1): a force
                    # re-import whose payload lacks `pinned` (older
                    # export) must not silently lift the live row's pin —
                    # including a pin from a previous quarantine.
                    _pin_for_insert = max(_pin_for_insert, _existing_pinned)
                if existing_row is not None and _wm_vec_available(self.conn):
                    try:
                        cursor.execute("DELETE FROM vec_working WHERE rowid = ?", (int(existing_row["rowid"]),))
                    except sqlite3.Error as cleanup_exc:
                        logger.warning(
                            "import_from_dict: vec_working cleanup failed for rowid=%s: %s; continuing",
                            existing_row["rowid"], cleanup_exc,
                        )
                cursor.execute("DELETE FROM memory_embeddings WHERE memory_id = ?", (mid,))
                cursor.execute("DELETE FROM working_memory WHERE id = ?", (mid,))
                stats["working_memory"]["overwritten"] += 1
            else:
                stats["working_memory"]["inserted"] += 1
            # veracity preserves the per-row trust signal across
            # backup/restore. Pre-E4 1.0 exports (no key in dict) get
            # NULL, which the recall multiplier handles via the
            # 'unknown' fallback. The clamp at write time means new
            # rows always carry a canonical label.
            cursor.execute("""
                INSERT INTO working_memory
                (id, content, source, timestamp, session_id, importance, metadata_json,
                 valid_until, superseded_by, scope, recall_count, last_recalled, created_at,
                 veracity, consolidated_at, consolidation_claimed_at,
                 event_date, event_date_precision, pinned, channel_id, trust_tier,
                 author_id, author_type)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                mid, item.get("content"), item.get("source"), _ts_for_insert,
                item.get("session_id", "default"), item.get("importance", 0.5),
                item.get("metadata_json", "{}"), _normalize_valid_until(item.get("valid_until")),
                item.get("superseded_by"), item.get("scope", "session"),
                item.get("recall_count", 0), item.get("last_recalled"), item.get("created_at"),
                item.get("veracity"),
                # consolidated_at: pre-E3 exports (no key) get NULL --
                # treated as "not yet consolidated" so the next sleep
                # cycle on the importing DB processes them normally.
                item.get("consolidated_at"),
                item.get("consolidation_claimed_at"),
                # content-derived event date survives backup/restore so a
                # restored row can still be consolidated with its date;
                # pinned rows keep their consolidation/trim exemption.
                *_sanitize_import_event_date(item.get("event_date"), item.get("event_date_precision")),
                _pin_for_insert,
                # Missing keys retain the old import defaults; explicit NULL
                # provenance must survive without adopting the reader's channel.
                item.get("channel_id"), item.get("trust_tier", "STATED"),
                # author stamps survive backup/restore (per-write authorship
                # is row data, not derived state); pre-PR exports carry no
                # key and restore as NULL, matching the column default.
                item.get("author_id"), item.get("author_type"),
            ))
        self.conn.commit()
        try:
            _backfill_vec_working_from_memory_embeddings(self.conn)
        except Exception:
            logger.info("vec_working backfill skipped after working import", exc_info=True)

        # -- Episodic memory --
        # Capture sqlite-vec availability once before the loop. Reused
        # both for the cascade-cleanup below AND the episodic_embeddings
        # import section further down.
        vec_ok = _vec_available(self.conn)

        old_to_new_rowid = {}
        for item in data.get("episodic_memory", []):
            mid = item.get("id")
            cursor.execute("SELECT rowid FROM episodic_memory WHERE id = ?", (mid,))
            existing = cursor.fetchone()
            if existing and not force:
                stats["episodic_memory"]["skipped"] += 1
                old_to_new_rowid[item.get("rowid")] = existing["rowid"]
                continue
            if existing and force:
                # Cascade-cleanup vec_episodes before deleting the
                # episodic_memory row. sqlite-vec's `vec_episodes` is
                # a virtual table keyed by `episodic_memory.rowid`;
                # without this DELETE the row vanishes from
                # episodic_memory but its vector embedding stays in
                # vec_episodes forever, pointing at a rowid that
                # episodic_memory's AUTOINCREMENT will never re-issue.
                # The INSERT below assigns a new rowid via lastrowid;
                # the orphan from the deleted row would never be
                # cleaned by natural reuse. Operators with high
                # import churn would see vec_episodes grow indefinitely
                # while episodic_memory stays bounded.
                # /review (E2.a.5 Codex adversarial L6, deferred sibling
                # cleanup item) flagged this as the canonical orphan
                # site.
                if vec_ok:
                    try:
                        cursor.execute(
                            "DELETE FROM vec_episodes WHERE rowid = ?",
                            (existing["rowid"],),
                        )
                    except sqlite3.Error as cleanup_exc:
                        # Broad sqlite3.Error catch (covers
                        # OperationalError, DatabaseError,
                        # NotSupportedError, etc.) -- `working_memory`
                        # was already committed at line 3978, so
                        # propagating a non-OperationalError mid-loop
                        # would leave partial state. Best-effort
                        # cleanup: log and continue with the
                        # episodic_memory DELETE. Data integrity > orphan
                        # cleanup. /review (Claude H2 + Codex H2 on
                        # commit 1) flagged the narrow OperationalError
                        # catch as a mid-import abort risk.
                        logger.warning(
                            "import_from_dict: vec_episodes cleanup "
                            "failed for rowid=%s: %s; continuing with "
                            "episodic DELETE (orphan may remain)",
                            existing["rowid"], cleanup_exc,
                        )
                cursor.execute("DELETE FROM episodic_memory WHERE id = ?", (mid,))
                stats["episodic_memory"]["overwritten"] += 1
            else:
                stats["episodic_memory"]["inserted"] += 1
            # Same quarantine contract as the working-memory loop: an
            # unusable timestamp is stored as the epoch (pinned has no
            # episodic equivalent; recall's date filters treat the epoch
            # row as out-of-window rather than crashing on junk).
            _ts_for_insert = item.get("timestamp")
            if not _import_timestamp_ok(item.get("timestamp")):
                _ts_for_insert = "1970-01-01T00:00:00"
                stats["episodic_memory"]["imported_bad_timestamp"] = (
                    stats["episodic_memory"].get("imported_bad_timestamp", 0) + 1
                )
                logger.warning(
                    "import_from_dict: episodic row %r has unusable "
                    "timestamp %r; preserved with epoch timestamp",
                    mid, item.get("timestamp"),
                )
            else:
                # Accepted values may carry an offset or Z suffix (RFC 3339);
                # store naive UTC so date filters and cutoffs stay aligned.
                _ts_for_insert = _parse_iso_datetime_utc(
                    item.get("timestamp").strip()
                ).replace(tzinfo=None).isoformat()
            cursor.execute("""
                INSERT INTO episodic_memory
                (id, content, source, timestamp, session_id, importance, metadata_json,
                 summary_of, valid_until, superseded_by, scope, recall_count, last_recalled, created_at,
                 event_date, event_date_precision, channel_id, trust_tier,
                 author_id, author_type)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                mid, item.get("content"), item.get("source"), _ts_for_insert,
                item.get("session_id", "default"), item.get("importance", 0.5),
                item.get("metadata_json", "{}"), item.get("summary_of", ""),
                _normalize_valid_until(item.get("valid_until")), item.get("superseded_by"),
                item.get("scope", "session"), item.get("recall_count", 0),
                item.get("last_recalled"), item.get("created_at"),
                *_sanitize_import_event_date(item.get("event_date"), item.get("event_date_precision")),
                item.get("channel_id"), item.get("trust_tier", "STATED"),
                # author stamps survive backup/restore; absent keys (pre-PR
                # exports) restore as NULL.
                item.get("author_id"), item.get("author_type"),
            ))
            new_rowid = cursor.lastrowid
            old_to_new_rowid[item.get("rowid")] = new_rowid
        self.conn.commit()

        # -- Episodic embeddings --
        # vec_ok was set above before the episodic_memory loop so the
        # cascade-cleanup of vec_episodes shares the same availability
        # check. Reused here.
        for emb_item in data.get("episodic_embeddings", []):
            old_rowid = emb_item.get("rowid")
            new_rowid = old_to_new_rowid.get(old_rowid)
            if not new_rowid:
                continue
            embedding = emb_item.get("embedding")
            if not embedding:
                continue
            if vec_ok:
                try:
                    _vec_insert(self.conn, new_rowid, embedding)
                    stats["episodic_memory"]["embeddings_inserted"] += 1
                except Exception:
                    logger.info("Regex extraction failed, skipping", exc_info=True)
        if vec_ok:
            self.conn.commit()

        # -- Scratchpad --
        for item in data.get("scratchpad", []):
            pid = item.get("id")
            cursor.execute("SELECT 1 FROM scratchpad WHERE id = ?", (pid,))
            exists = cursor.fetchone() is not None
            if exists:
                cursor.execute("""
                    UPDATE scratchpad SET content=?, session_id=?, created_at=?, updated_at=?
                    WHERE id=?
                """, (item.get("content"), item.get("session_id", "default"),
                      item.get("created_at"), item.get("updated_at"), pid))
                stats["scratchpad"]["updated"] += 1
            else:
                cursor.execute("""
                    INSERT INTO scratchpad (id, content, session_id, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?)
                """, (pid, item.get("content"), item.get("session_id", "default"),
                      item.get("created_at"), item.get("updated_at")))
                stats["scratchpad"]["inserted"] += 1
        self.conn.commit()

        # -- Consolidation log --
        for item in data.get("consolidation_log", []):
            log_id = item.get("id")
            if log_id is not None:
                exists = cursor.execute(
                    "SELECT 1 FROM consolidation_log WHERE id = ?", (log_id,)
                ).fetchone() is not None
                if not force:
                    cursor.execute(
                        """
                        INSERT OR IGNORE INTO consolidation_log
                            (id, session_id, items_consolidated, summary_preview, created_at)
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        (log_id, item.get("session_id", "default"),
                         item.get("items_consolidated", 0), item.get("summary_preview", ""),
                         item.get("created_at")),
                    )
                    stats["consolidation_log"][
                        "skipped" if cursor.rowcount == 0 else "inserted"
                    ] += 1
                else:
                    cursor.execute(
                        """
                        INSERT INTO consolidation_log
                            (id, session_id, items_consolidated, summary_preview, created_at)
                        VALUES (?, ?, ?, ?, ?)
                        ON CONFLICT(id) DO UPDATE SET
                            session_id=excluded.session_id,
                            items_consolidated=excluded.items_consolidated,
                            summary_preview=excluded.summary_preview,
                            created_at=excluded.created_at
                        """,
                        (log_id, item.get("session_id", "default"),
                         item.get("items_consolidated", 0), item.get("summary_preview", ""),
                         item.get("created_at")),
                    )
                    stats["consolidation_log"]["overwritten" if exists else "inserted"] += 1
            else:
                # Pre-ID exports cannot be matched to an existing log entry;
                # preserve their historical append behavior.
                cursor.execute("""
                    INSERT INTO consolidation_log
                        (session_id, items_consolidated, summary_preview, created_at)
                    VALUES (?, ?, ?, ?)
                """, (item.get("session_id", "default"), item.get("items_consolidated", 0),
                      item.get("summary_preview", ""), item.get("created_at")))
                stats["consolidation_log"]["inserted"] += 1
        self.conn.commit()

        return stats

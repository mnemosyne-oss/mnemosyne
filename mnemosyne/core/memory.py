"""
Mnemosyne Core - Direct SQLite Integration
No HTTP, no server, just pure Python + SQLite

This is the heart of Mnemosyne — a zero-dependency memory system
that delivers sub-millisecond performance through direct SQLite access.

Now upgraded with BEAM architecture:
- working_memory: hot context auto-injected into prompts
- episodic_memory: long-term storage with sqlite-vec + FTS5
- scratchpad: temporary agent reasoning workspace
"""

import sqlite3
import json
import hashlib
import functools
import logging
import threading
import tempfile
from datetime import datetime, timezone
from typing import List, Dict, Optional, Any
from pathlib import Path

import os

logger = logging.getLogger(__name__)

from mnemosyne.core import embeddings as _embeddings
from mnemosyne.core import beam as beam_module
from mnemosyne.core._connection_gc import collect_connection_cycles
from mnemosyne.core.connection_release import instance_connection
from mnemosyne.core.beam import (
    BeamMemory,
    MemoryIdConflictError,
    MemoryTransactionStateError,
    _BeamConnection,
    _deferred_commits,
)
from mnemosyne.core.journal import journal_mode


def _atomic_import(method):
    """Run one JSON import under a single deferred-commit scope.

    The import crosses BEAM, legacy, triple, annotation, canonical and
    sync-event writes, and each of them commits. Suppressing those commits
    until the whole import succeeds makes a later failure leave the target
    unchanged (#727). Dry runs already import into a disposable clone and are
    not wrapped.
    """

    @functools.wraps(method)
    def wrapper(
        self,
        input_path,
        force=False,
        dry_run=False,
        _owned_store_connections=None,
    ):
        if dry_run:
            return method(
                self,
                input_path,
                force=force,
                dry_run=True,
                _owned_store_connections=_owned_store_connections,
            )
        with _deferred_commits(self.conn, immediate=True):
            return method(
                self,
                input_path,
                force=force,
                dry_run=False,
                _owned_store_connections=_owned_store_connections,
            )

    return wrapper


_thread_local = threading.local()

# Default data directory
# NOTE: On Fly.io and ephemeral VMs, only ~/.hermes is persisted.
# This MUST match beam.py's DEFAULT_DATA_DIR to avoid split-brain.
_DEFAULT_ROOT = Path(
    os.environ.get("HERMES_HOME")
    or (Path(os.environ["HOME"]) / ".hermes" if os.environ.get("HOME") else Path.home() / ".hermes")
)
DEFAULT_DATA_DIR = _DEFAULT_ROOT / "mnemosyne" / "data"
DEFAULT_DB_PATH = DEFAULT_DATA_DIR / "mnemosyne.db"

# The portable JSON format carries these physical tables through the named
# sections below. Do not assume a represented table is lossless: this mapping
# makes populated fields omitted by a section visible in the export manifest.
_EXPORTED_SURFACES = {
    "working_memory": ("working_memory", {
        "id", "content", "source", "timestamp", "session_id", "importance",
        "metadata_json", "valid_until", "superseded_by", "scope", "recall_count",
        "last_recalled", "created_at", "veracity", "consolidated_at",
        "consolidation_claimed_at", "event_date", "event_date_precision",
        "pinned", "author_id", "author_type",
    }),
    "episodic_memory": ("episodic_memory", {
        "rowid", "id", "content", "source", "timestamp", "session_id",
        "importance", "metadata_json", "summary_of", "valid_until",
        "superseded_by", "scope", "recall_count", "last_recalled", "created_at",
        "event_date", "event_date_precision", "author_id", "author_type",
    }),
    "scratchpad": ("scratchpad", {"id", "content", "session_id", "created_at", "updated_at"}),
    "consolidation_log": ("consolidation_log", {"id", "session_id", "items_consolidated", "summary_preview", "created_at"}),
    "legacy_memories": ("memories", {"id", "content", "source", "timestamp", "session_id", "importance", "metadata_json", "created_at"}),
    "legacy_embeddings": ("memory_embeddings", {"memory_id", "embedding_json", "model", "created_at"}),
    "triples": ("triples", {"id", "subject", "predicate", "object", "valid_from", "valid_until", "source", "confidence", "created_at"}),
    "annotations": ("annotations", {"id", "memory_id", "kind", "value", "source", "confidence", "created_at"}),
    "canonical_facts": ("canonical_facts", {"id", "owner_id", "category", "name", "body", "source", "confidence", "version", "valid_from", "valid_until", "created_at"}),
    "sync_events": ("memory_events", {"event_id", "memory_id", "operation", "timestamp", "device_id", "payload", "parent_event_ids", "importance", "expiry", "event_hash", "synced_at"}),
}
_REBUILDABLE_EXPORT_PREFIXES = ("fts_", "vec_")
_OMITTED_EXPORT_GUIDANCE = {
    "facts": "Derived recall facts are not included; rerun extraction after restore.",
    "gists": "Episodic graph summaries are not included; rerun graph extraction after restore.",
    "graph_edges": "Episodic graph edges are not included; rerun graph extraction after restore.",
    "consolidated_facts": "Veracity consolidation output is not included; rerun consolidation after restore.",
    "conflicts": "Veracity conflict history is not included; rerun consolidation after restore.",
    "memory_events": "Sync events are omitted unless export uses --include-sync-events.",
}


def _quoted_identifier(identifier: str) -> str:
    """Quote a SQLite identifier from sqlite_master safely."""
    return '"' + identifier.replace('"', '""') + '"'


_UNKNOWN_RESTORE_DEFAULT = object()


def _sqlite_restore_default(default_sql: Optional[str]) -> Any:
    """Decode SQLite literal defaults without evaluating schema-supplied SQL."""
    if default_sql is None:
        return None
    default_sql = default_sql.strip()
    while default_sql.startswith("(") and default_sql.endswith(")"):
        default_sql = default_sql[1:-1].strip()
    upper = default_sql.upper()
    if upper == "NULL":
        return None
    if upper == "TRUE":
        return 1
    if upper == "FALSE":
        return 0
    if len(default_sql) >= 2 and default_sql[0] in "\"'" and default_sql[-1] == default_sql[0]:
        quote = default_sql[0]
        return default_sql[1:-1].replace(quote * 2, quote)
    if len(default_sql) >= 3 and upper.startswith("X'") and default_sql.endswith("'"):
        try:
            return bytes.fromhex(default_sql[2:-1])
        except ValueError:
            return _UNKNOWN_RESTORE_DEFAULT
    try:
        return int(default_sql)
    except ValueError:
        try:
            return float(default_sql)
        except ValueError:
            return _UNKNOWN_RESTORE_DEFAULT


def _export_completeness(conn: sqlite3.Connection, *, include_sync_events: bool) -> Dict[str, Any]:
    """Describe persisted values the portable JSON export does not carry."""
    exported_tables = {
        table for section, (table, _) in _EXPORTED_SURFACES.items()
        if include_sync_events or section != "sync_events"
    }
    omitted_surfaces = []
    partial_surfaces = []
    catalog = conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
    ).fetchall()
    for (table,) in catalog:
        if table.startswith(_REBUILDABLE_EXPORT_PREFIXES):
            continue
        row_count = int(conn.execute(
            f"SELECT COUNT(*) FROM {_quoted_identifier(table)}"
        ).fetchone()[0])
        if not row_count:
            continue
        if table not in exported_tables:
            omitted_surfaces.append({
                "table": table,
                "row_count": row_count,
                "rebuild_guidance": _OMITTED_EXPORT_GUIDANCE.get(
                    table,
                    "This persisted surface is not included in the portable JSON export; preserve the source database until dedicated portability support exists.",
                ),
            })
            continue
        section, (_, exported_fields) = next(
            (name, surface) for name, surface in _EXPORTED_SURFACES.items()
            if surface[0] == table
        )
        actual_fields = {
            row[1]: row[4]
            for row in conn.execute(f"PRAGMA table_info({_quoted_identifier(table)})")
        }
        omitted_fields = []
        for field in sorted(set(actual_fields) - exported_fields):
            restore_default = _sqlite_restore_default(actual_fields[field])
            if restore_default is _UNKNOWN_RESTORE_DEFAULT:
                predicate = f"{_quoted_identifier(field)} IS NOT NULL"
                params = ()
            else:
                predicate = f"{_quoted_identifier(field)} IS NOT ?"
                params = (restore_default,)
            affected_rows = int(conn.execute(
                f"SELECT COUNT(*) FROM {_quoted_identifier(table)} WHERE {predicate}", params
            ).fetchone()[0])
            if affected_rows:
                omitted_fields.append({
                    "field": field,
                    "affected_rows": affected_rows,
                })
        if omitted_fields:
            partial_surfaces.append({
                "section": section,
                "table": table,
                "row_count": row_count,
                "omitted_fields": omitted_fields,
            })
    omitted_surfaces.sort(key=lambda surface: surface["table"])
    partial_surfaces.sort(key=lambda surface: surface["section"])
    return {
        "complete": not omitted_surfaces and not partial_surfaces,
        "omitted_surfaces": omitted_surfaces,
        "partial_surfaces": partial_surfaces,
    }

# Allow override via environment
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


def _get_connection(db_path = None) -> sqlite3.Connection:
    """Get thread-local database connection"""
    path = (Path(db_path) if db_path else _default_db_path()).expanduser().resolve()
    needs_reconnect = (
        not hasattr(_thread_local, "conn")
        or _thread_local.conn is None
        or getattr(_thread_local, "db_path", None) != str(path)
    )
    if not needs_reconnect:
        # Public callers can close Mnemosyne.conn. Do not return that stale
        # core-cache handle; recreating it below also re-establishes BEAM's
        # shared owner-aware _BeamConnection for this path.
        try:
            _thread_local.conn.execute("SELECT 1")
        except Exception:
            needs_reconnect = True

    if needs_reconnect:
        path.parent.mkdir(parents=True, exist_ok=True)
        _thread_local.conn = sqlite3.connect(
            str(path), check_same_thread=False, factory=_BeamConnection
        )
        _thread_local.conn.row_factory = sqlite3.Row
        _thread_local.conn.execute(f"PRAGMA journal_mode={journal_mode()}")
        _thread_local.conn.execute("PRAGMA busy_timeout=5000")
        _thread_local.conn.execute("PRAGMA foreign_keys=ON")
        _thread_local.conn.execute("PRAGMA secure_delete=ON")
        # Load sqlite-vec extension for vector search (matches beam._get_connection)
        try:
            import sqlite_vec
            _thread_local.conn.enable_load_extension(True)
            sqlite_vec.load(_thread_local.conn)
        except Exception:
            pass
        _thread_local.db_path = str(path)
        collect_connection_cycles()
    # BeamMemory consults its own TLS cache during construction. Re-publish on
    # every successful core lookup, not only reconnection, because a standalone
    # BeamMemory for another path may have replaced that cache in the meantime.
    beam_module._thread_local.conn = _thread_local.conn
    beam_module._thread_local.db_path = str(path)
    return _thread_local.conn


def close_thread_connection(db_path=None, *, allow_main_thread: bool = False) -> bool:
    """Close this thread's cached SQLite connection (mnemosyne#1163).

    Thin re-export of
    :func:`mnemosyne.core.connection_release.close_thread_connection`, which
    owns the contract, the caches it covers and the close-failure policy.

    The logic lives in that module so the release can be reached without
    importing this one. This module no longer opens the default database at
    import time, but keeping the release helper independent of this module's
    imports still guarantees cleanup never creates or displaces a cached
    handle before the caller has selected the one to close.
    """
    from mnemosyne.core.connection_release import close_thread_connection as _close

    return _close(db_path, allow_main_thread=allow_main_thread)


def _close_dry_run_clone(
    thread_local_states: List[tuple[Any, Dict[str, Any]]],
    clone_store_connections: List[Any],
    clone_query_caches: List[Any],
) -> None:
    """Close clone-only resources and restore caller-owned thread-local state."""
    closed_query_caches = set()
    for cache in clone_query_caches:
        if id(cache) in closed_query_caches:
            continue
        closed_query_caches.add(id(cache))
        try:
            cache.close()
        except Exception:
            pass

    closed_connections = set()
    for connection in clone_store_connections:
        if id(connection) in closed_connections:
            continue
        closed_connections.add(id(connection))
        try:
            connection.close()
        except Exception:
            pass

    for local, original_state in thread_local_states:
        # The clone replaces a thread-local connection when it initializes.
        # Close any replacement by identity before restoring the caller state;
        # this is robust to string-versus-Path cache keys and derived clone paths.
        connection = getattr(local, "conn", None)
        if connection is not None and connection is not original_state.get("conn"):
            try:
                connection.close()
            except Exception:
                pass
        try:
            for attribute in list(vars(local)):
                delattr(local, attribute)
            for attribute, value in original_state.items():
                setattr(local, attribute, value)
        except Exception:
            logger.debug("Unable to fully restore dry-run thread-local state", exc_info=True)


def init_db(db_path: Path = None):
    """Initialize legacy and BEAM schemas under the same path lock."""
    with beam_module._schema_init_lock(db_path if db_path is not None else _default_db_path()) as path:
        _init_db_locked(path)


def _init_db_locked(db_path):
    conn = _get_connection(db_path)
    cursor = conn.cursor()

    # Legacy memories table (kept for backward compatibility)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS memories (
            id TEXT PRIMARY KEY,
            content TEXT NOT NULL,
            source TEXT,
            timestamp TEXT,
            session_id TEXT DEFAULT 'default',
            importance REAL DEFAULT 0.5,
            metadata_json TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_session ON memories(session_id)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_timestamp ON memories(timestamp)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_source ON memories(source)")

    # Legacy embeddings table — no FK to memories(id) (see beam.py DDL).
    # The FK was removed because working_memory ids (not memories ids)
    # are stored here, making the constraint invalid. See issue #451.
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS memory_embeddings (
            memory_id TEXT PRIMARY KEY,
            embedding_json TEXT NOT NULL,
            model TEXT DEFAULT 'bge-small-en-v1.5',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    conn.commit()

    # Already inside the shared schema lock.
    beam_module._init_beam_locked(db_path)


def generate_id(content: str) -> str:
    """Generate unique ID for memory"""
    return hashlib.sha256(f"{content}{datetime.now().isoformat()}".encode()).hexdigest()[:16]


class _StreamRelay:
    """BeamMemory's event emitter: forwards to the stream, if there is one.

    BeamMemory holds this instead of a bound ``Mnemosyne`` method, which would
    tie the two in a reference cycle. A dropped instance would then stay alive
    until the cycle collector ran and keep its claim on the cached SQLite
    handle, so every instance built meanwhile opened a new one (#1584).
    """

    __slots__ = ("stream",)

    def __init__(self) -> None:
        self.stream = None

    def __call__(self, event) -> None:
        if self.stream is not None:
            self.stream.emit(event)


class Mnemosyne:
    """
    Native memory interface - no HTTP, direct SQLite.
    Now backed by BEAM architecture for scalable retrieval.

    Supports memory bank isolation via the `bank` parameter.
    Each bank is a separate SQLite database for complete isolation.
    """

    def __init__(self, session_id: str = "default", db_path: Path = None, bank: str = None,
                 author_id: str = None, author_type: str = None,
                 channel_id: str = None):
        # Auto-seed config.yaml on first Mnemosyne init
        from mnemosyne.core.config import get_config
        get_config()  # triggers _seed() if config.yaml doesn't exist

        self.session_id = session_id
        self.bank = bank or "default"
        self.author_id = author_id
        self.author_type = author_type
        self.channel_id = channel_id or session_id  # default channel = session

        # Resolve database path based on bank
        if db_path:
            self.db_path = db_path
        elif bank and bank != "default":
            from mnemosyne.core.banks import BankManager
            self.db_path = BankManager().get_bank_db_path(bank)
        else:
            self.db_path = _default_db_path()

        with instance_connection(self.db_path):
            init_db(self.db_path)
            self.conn = _get_connection(self.db_path)

            # Phase 8: Streaming + Patterns + Plugins (lazy init)
            self._stream_emit = _StreamRelay()
            self._compressor = None
            self._pattern_detector = None
            self._delta_sync = None
            self._plugin_manager = None

            # Create beam with streaming emitter wired
            self.beam = BeamMemory(session_id=session_id, db_path=self.db_path,
                                   author_id=author_id, author_type=author_type,
                                   channel_id=channel_id,
                                   event_emitter=self._stream_emit)
            self.init_result = self.beam.init_result
        # ``self.conn`` is ``self.beam.conn``: the wrapper and its Beam
        # dual-write through one transaction-capable handle, which no other
        # live instance uses.

    # ─── Phase 8: Streaming ─────────────────────────────────────────

    @property
    def stream(self):
        """Lazy-initialized memory event stream."""
        if self._stream is None:
            from mnemosyne.core.streaming import MemoryStream
            self._stream_emit.stream = MemoryStream()
        return self._stream

    @property
    def _stream(self):
        """The event stream, or None while nothing has asked for it."""
        return self._stream_emit.stream

    def enable_streaming(self) -> "Mnemosyne":
        """Enable event streaming for this memory instance.

        Wires the stream into BeamMemory so all write operations emit events.
        Call once after construction to activate the streaming subsystem.
        """
        _ = self.stream  # Force init
        # Retroactively wire emitter into existing beam (handles lazy init case)
        if self.beam._event_emitter is None:
            self.beam._event_emitter = self._stream_emit
        return self

    # ─── Phase 8: Compression ───────────────────────────────────────

    @property
    def compressor(self):
        """Lazy-initialized memory compressor."""
        if self._compressor is None:
            from mnemosyne.core.patterns import MemoryCompressor
            self._compressor = MemoryCompressor()
        return self._compressor

    def compress(self, content: str, method: str = "auto"):
        """Compress memory content. Returns (compressed, stats)."""
        return self.compressor.compress(content, method=method)

    def decompress(self, content: str, method: str = "dict") -> str:
        """Decompress memory content."""
        return self.compressor.decompress(content, method=method)

    def compress_memories(self, memories: list, method: str = "auto"):
        """Compress a batch of memories. Returns (compressed_memories, stats)."""
        return self.compressor.compress_batch(memories, method=method)

    # ─── Phase 8: Pattern Detection ─────────────────────────────────

    @property
    def patterns(self):
        """Lazy-initialized pattern detector."""
        if self._pattern_detector is None:
            from mnemosyne.core.patterns import PatternDetector
            self._pattern_detector = PatternDetector()
        return self._pattern_detector

    def detect_patterns(self, memories: list = None) -> list:
        """Detect patterns in memories. Uses all working+episodic if none provided."""
        if memories is None:
            memories = self.get_all_memories()
        return self.patterns.detect_all(memories)

    def summarize_patterns(self, memories: list = None) -> dict:
        """Generate a summary of detected patterns."""
        if memories is None:
            memories = self.get_all_memories()
        return self.patterns.summarize_patterns(memories)

    def get_all_memories(self) -> List[Dict]:
        """Return all working + episodic rows for pattern analysis.

        Scoped to the active session (and global memories), with the same
        validity filters that get_context() and recall() apply: invalidated
        and expired memories are excluded so retracted notes do not skew
        pattern detection.
        """
        now = datetime.now(timezone.utc).isoformat()
        cursor = self.beam.conn.cursor()
        cursor.execute("""
            SELECT id, content, source, timestamp, session_id, importance
            FROM working_memory
            WHERE (session_id = ? OR scope = 'global')
              AND (valid_until IS NULL OR julianday(valid_until) > julianday(?))
              AND superseded_by IS NULL
        """, (self.session_id, now))
        rows = [dict(row) for row in cursor.fetchall()]
        seen_ids = {r["id"] for r in rows}
        cursor.execute("""
            SELECT id, content, source, timestamp, session_id, importance
            FROM episodic_memory
            WHERE (session_id = ? OR scope = 'global')
              AND (valid_until IS NULL OR julianday(valid_until) > julianday(?))
              AND superseded_by IS NULL
        """, (self.session_id, now))
        for row in cursor.fetchall():
            if row["id"] not in seen_ids:
                rows.append(dict(row))
        return rows

    # ─── Phase 8: Delta Sync ──────────────────────────────────────

    @property
    def delta_sync(self):
        """Lazy-initialized delta sync."""
        if self._delta_sync is None:
            from mnemosyne.core.streaming import DeltaSync
            self._delta_sync = DeltaSync(self)
        return self._delta_sync

    def sync_to(self, peer_id: str, table: str = "working_memory") -> dict:
        """Compute delta for a peer. Returns {peer_id, table, delta, count}."""
        return self.delta_sync.sync_to(peer_id, table)

    def sync_from(self, peer_id: str, delta: list, table: str = "working_memory") -> dict:
        """Apply delta from a peer. Returns {peer_id, table, stats, checkpoint}."""
        return self.delta_sync.sync_from(peer_id, delta, table)

    # ─── Phase 8: Plugins ───────────────────────────────────────────

    @property
    def plugins(self):
        """Lazy-initialized plugin manager."""
        if self._plugin_manager is None:
            from mnemosyne.core.plugins import PluginManager
            self._plugin_manager = PluginManager()
        return self._plugin_manager

    @plugins.setter
    def plugins(self, manager):
        """Attach an external PluginManager."""
        self._plugin_manager = manager

    def remember(self, content: str, source: str = "conversation",
                 importance: float = 0.5, metadata: Dict = None,
                 valid_until: str = None, scope: str = "session",
                 extract_entities: bool = False,
                 extract: bool = False,
                 veracity: str = "unknown",
                 trust_tier: str = None,
                 memory_type: str = None,
                 dedupe: bool = True,
                 _write_kind: object = "public",
                 memory_id: str = None,
                 author_id: Optional[str] = None,
                 author_type: Optional[str] = None) -> Optional[str]:
        """
        Store a memory directly to SQLite.
        Writes to both BEAM working_memory and legacy memories table.

        Args:
            extract_entities: If True, extract entities from content and store
                in the AnnotationStore (kind='mentions') for fuzzy entity-aware
                recall. Default False. (Pre-E6 wrote to TripleStore; the storage
                target moved as part of E6 — see mnemosyne.core.annotations.)
            extract: If True, extract structured facts from content using LLM
                and store in the AnnotationStore (kind='fact'). Default False.
            trust_tier: Trust classification for prompt-injection defense.
                None = use beam default ('STATED'). 'EXTERNAL_WRITE' for MCP
                tool calls, 'IMPORTED' for bulk imports.
            memory_type: Optional explicit MemoryType value; overrides the
                content classifier. See BeamMemory.remember.
            dedupe: When False, always write a new row instead of folding into
                an exact content match. See BeamMemory.remember.
            memory_id: Optional ID for the stored memory. Pass a stable ID with
                dedupe=False when distinct records may share the same content.

        Returns:
            memory_id on success, or None if the content was filtered by
            the write classifier (noise pattern or secret detection).

        Note for programmatic writers: this facade can return None, because
        the write filter below may veto the content outright. Callers that
        need to control the ID can pass ``memory_id``; writes still go through
        the legacy-compatible dual-write path.
        """
        from mnemosyne.core.filters import (
            admit_memory_metadata,
            admit_memory_write,
            current_write_policy,
        )

        policy = current_write_policy()
        if not admit_memory_write(
            content, write_kind=_write_kind, policy=policy
        )[0]:
            return None
        # Screen metadata before sanitization writes blob files; beam.remember
        # re-checks it, but by then an orphan blob would already be on disk.
        if not admit_memory_metadata(
            metadata, write_kind=_write_kind, policy=policy
        ):
            return None

        # BEAM write first (generates its own ID). Extract flags are passed
        # through so BeamMemory's canonical _extract_and_store_entities and
        # _extract_and_store_facts helpers run — these populate the `facts`
        # table that fact_recall() queries (the wrapper used to reimplement
        # only the triples half of extraction inline, leaving facts table
        # writes silently skipped — see C12.a).

        # Content sanitization: extract binary payloads to blob storage.
        # Applied here so the legacy memories table row also gets the
        # sanitized content (not just the BEAM working_memory row).
        from mnemosyne.core.content_sanitizer import sanitize_content as _sanitize
        sanitized_content, blob_meta = _sanitize(content)
        if blob_meta:
            metadata = (metadata or {}).copy()
            metadata["_blob"] = blob_meta

        _content = sanitized_content if blob_meta else content

        # Temporal tagging pass — store annotations in metadata, not content.
        # Appending [DATES:]/[DURATIONS:] to the content field mutates the
        # caller's stored text, surprising workflows that expect verbatim
        # reproduction (#387).
        import re
        dates = re.findall(r'\b\d{4}-\d{2}-\d{2}\b', _content)
        durations = re.findall(r'\b\d+\s(?:days|weeks|months|years)\b', _content, re.IGNORECASE)
        if dates or durations:
            metadata = (metadata or {}).copy()
            if dates:
                metadata["_dates"] = dates
            if durations:
                metadata["_durations"] = durations

        with _deferred_commits(self.conn, immediate=True):
            if memory_id is not None:
                legacy_row = self.conn.execute(
                    "SELECT content FROM memories WHERE id = ?", (memory_id,)
                ).fetchone()
                if legacy_row is not None and legacy_row[0] != _content:
                    raise MemoryIdConflictError(
                        "Memory ID is already in use by a legacy memory"
                    )

            memory_id = self.beam.remember(
                _content, source=source,
                importance=importance, metadata=metadata,
                valid_until=valid_until, scope=scope,
                memory_id=memory_id,
                extract_entities=extract_entities, extract=extract,
                veracity=veracity,
                trust_tier=trust_tier,
                memory_type=memory_type,
                author_id=author_id,
                author_type=author_type,
                dedupe=dedupe,
                _write_kind=_write_kind,
                _write_policy=policy,
                _write_policy_content=content,
            )
            if memory_id is None:
                return None
            timestamp = datetime.now().isoformat()

            # Legacy dual-write with same ID (INSERT OR REPLACE for dedup safety).
            # The memories table has no scope column, so scope MUST ride in
            # metadata_json or it is lost entirely from this table. Assignment
            # keeps the mirror authoritative even if caller metadata carries a
            # scope key.
            _meta = dict(metadata or {})
            _meta["scope"] = scope
            cursor = self.conn.cursor()
            cursor.execute("""
                INSERT OR REPLACE INTO memories (id, content, source, timestamp, session_id, importance, metadata_json)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (
                memory_id, _content, source, timestamp, self.session_id,
                importance, json.dumps(_meta)
            ))

            # Legacy embedding store
            if _embeddings.available():
                try:
                    vec = _embeddings.embed([_content])
                except Exception as exc:
                    logger.warning(
                        "legacy embedding storage failed for %s (%s): %s",
                        memory_id, type(exc).__name__, exc,
                    )
                    vec = None
                if vec is not None:
                    cursor.execute("""
                        INSERT OR REPLACE INTO memory_embeddings (memory_id, embedding_json, model)
                        VALUES (?, ?, ?)
                    """, (memory_id, _embeddings.serialize(vec[0]), _embeddings._DEFAULT_MODEL))

            self.conn.commit()

        # The first BEAM write already inserted the working_memory row with
        # the correct memory_id (we used it for the legacy dual-write above)
        # and, because we passed extract_entities/extract through, BeamMemory
        # already ran _extract_and_store_entities / _extract_and_store_facts
        # to populate annotations (post-E6) and the facts table. A second
        # beam.remember call would only re-run the dedup branch and
        # _ingest_graph_and_veracity — duplicating gist/fact graph edges and
        # bumping mention_count for what is a single user-level remember. So
        # this function returns directly after the legacy write.
        return memory_id

    def recall(self, query: str, top_k: int = 5, *,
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
               explain: bool = False) -> List[Dict]:
        """
        Search memories with hybrid relevance scoring.
        Uses BEAM episodic + working memory retrieval (sqlite-vec + FTS5).
        Supports temporal and write-metadata filtering: from_date, to_date, source, topic, veracity, memory_type.
        Supports multi-agent identity filtering: author_id, author_type, channel_id.
        Supports temporal scoring: temporal_weight, query_time, temporal_halflife.
        Supports scoring weight overrides: vec_weight, fts_weight, importance_weight.
        """
        import os as _os
        if _os.environ.get("MNEMOSYNE_ENHANCED_RECALL", "0") == "1":
            return self.beam.recall_enhanced(query, top_k=top_k,
                                             from_date=from_date, to_date=to_date,
                                             source=source, topic=topic,
                                             author_id=author_id, author_type=author_type,
                                             channel_id=channel_id,
                                             veracity=veracity, memory_type=memory_type,
                                             temporal_weight=temporal_weight,
                                             query_time=query_time,
                                             temporal_halflife=temporal_halflife,
                                             vec_weight=vec_weight,
                                             fts_weight=fts_weight,
                                             importance_weight=importance_weight,
                                             explain=explain)
        return self.beam.recall(query, top_k=top_k,
                                from_date=from_date, to_date=to_date,
                                source=source, topic=topic,
                                author_id=author_id, author_type=author_type,
                                channel_id=channel_id,
                                veracity=veracity, memory_type=memory_type,
                                temporal_weight=temporal_weight,
                                query_time=query_time,
                                temporal_halflife=temporal_halflife,
                                vec_weight=vec_weight,
                                fts_weight=fts_weight,
                                importance_weight=importance_weight,
                                explain=explain)

    def _emit_wrapper(self, event_type: str, memory_id: str, **kwargs) -> None:
        """Emit a streaming event through the Mnemosyne wrapper layer."""
        if self._stream is not None:
            try:
                from mnemosyne.core.streaming import MemoryEvent, EventType
                evt = EventType[event_type]
                event = MemoryEvent(
                    event_type=evt,
                    memory_id=memory_id,
                    session_id=self.session_id,
                    **kwargs,
                )
                self._stream.emit(event)
            except Exception:
                pass

    def _emit_after_commit(self, event_type: str, memory_id: str, **kwargs) -> None:
        """Emit now, or defer until the caller's transaction commits (see #963).

        When this call owns the transaction it is already committed by the
        time this runs, so emit immediately (historical behavior). When a
        caller-owned transaction is still open, emitting now would fire
        before the caller's commit — a phantom event if they roll back —
        so queue an after-commit hook on the connection instead. The hook
        fires on the next real commit and is discarded unseen on rollback,
        including a ROLLBACK TO a savepoint taken before the hook was
        queued (the connection mirrors savepoint scope; see #963). On a
        non-BEAM connection (no hook support) fall back to immediate
        emission.
        """
        conn = self.conn
        if isinstance(conn, _BeamConnection) and conn.in_transaction:
            conn._after_commit_hooks.append(
                lambda: self._emit_wrapper(event_type, memory_id, **kwargs)
            )
        else:
            self._emit_wrapper(event_type, memory_id, **kwargs)

    def get_context(self, limit: int = 10) -> List[Dict]:
        """
        Get recent memories from current session for context injection.
        Pulls from BEAM working_memory.
        """
        return self.beam.get_context(limit=limit)

    def get_stats(self, author_id: str = None, author_type: str = None,
                  channel_id: str = None) -> Dict:
        """Get memory system statistics (legacy + BEAM). Supports multi-agent identity filters."""
        cursor = self.conn.cursor()

        cursor.execute("SELECT COUNT(*) FROM memories")
        total_legacy = cursor.fetchone()[0]

        cursor.execute("SELECT COUNT(DISTINCT session_id) FROM memories")
        sessions = cursor.fetchone()[0]

        cursor.execute("SELECT source, COUNT(*) FROM memories GROUP BY source")
        sources = {row[0]: row[1] for row in cursor.fetchall()}

        cursor.execute("SELECT timestamp FROM memories ORDER BY timestamp DESC LIMIT 1")
        last = cursor.fetchone()

        beam_wm = self.beam.get_working_stats(author_id=author_id, author_type=author_type,
                                               channel_id=channel_id)
        beam_ep = self.beam.get_episodic_stats(author_id=author_id, author_type=author_type,
                                                channel_id=channel_id)

        # Triples count — table is created lazily by TripleStore.init_triples;
        # if it does not exist yet (no triple has ever been written), report 0.
        # Narrow the suppression to the missing-table case so DB locks, I/O
        # errors, and corruption are not silently turned into "0 triples".
        triple_total = 0
        try:
            cursor.execute("SELECT COUNT(*) FROM triples")
            triple_total = cursor.fetchone()[0]
        except sqlite3.OperationalError as e:
            if "no such table" not in str(e).lower():
                raise

        # Bank list — scoped to the same data dir as this Mnemosyne instance so
        # a per-bank or per-tmp-dir caller does not get bank names from the
        # default ~/.hermes tree. Banks live at <data_dir>/banks/, where
        # data_dir is the parent of self.db_path.
        try:
            from mnemosyne.core.banks import BankManager
            banks = BankManager(data_dir=Path(self.db_path).parent).list_banks()
        except Exception:
            banks = ["default"]

        return {
            "total_memories": total_legacy,
            "total_sessions": sessions,
            "sources": sources,
            "last_memory": last[0] if last else None,
            "database": str(self.db_path),
            "mode": "beam",
            "banks": banks,
            "beam": {
                "working_memory": beam_wm,
                "episodic_memory": beam_ep,
                "triples": {"total": triple_total},
            }
        }

    def get(self, memory_id: str) -> Optional[Dict]:
        """Retrieve a single memory by its primary key.
        Pure read, no side effects.
        Delegates to BeamMemory.get() which checks working_memory
        first (fast path), then episodic_memory (fallback)."""
        return self.beam.get(memory_id)

    def forget(self, memory_id: str) -> bool:
        """Delete a memory by ID from legacy, working, or episodic storage."""
        emit_invalidation = True
        with _deferred_commits(self.conn, immediate=True):
            self.beam._ensure_secure_delete(self.conn)
            cursor = self.conn.cursor()
            # Authorize from the authoritative BEAM row before deleting either
            # representation. A global row may be removed cross-session, but
            # its legacy mirror belongs to the creating session, not the caller.
            owner = cursor.execute(
                """
                SELECT session_id FROM working_memory
                WHERE id = ? AND (session_id = ? OR scope = 'global')
                """,
                (memory_id, self.session_id),
            ).fetchone()
            if owner is None:
                # Trimming removes only the BEAM working row. Preserve the
                # historical owner-only legacy delete for that orphaned mirror,
                # while never authorizing a foreign session through fallback.
                legacy_owner = cursor.execute(
                    "SELECT 1 FROM memories WHERE id = ? AND session_id = ?",
                    (memory_id, self.session_id),
                ).fetchone()
                if legacy_owner is None:
                    result = self.beam.forget_episodic(memory_id)
                    emit_invalidation = result
                else:
                    cursor.execute(
                        "DELETE FROM memories WHERE id = ? AND session_id = ?",
                        (memory_id, self.session_id),
                    )
                    legacy_deleted = cursor.rowcount > 0
                    self.conn.commit()
                    result = self.beam.forget_episodic(memory_id)
                    if legacy_deleted and not result:
                        if not self.beam._memory_has_surviving_parent(cursor, memory_id):
                            self.beam._delete_memory_validation_history(cursor, memory_id)
                            self.beam._forget_consolidated_fact_source(cursor, memory_id)
                        self.beam._finalize_forget_after_commit("forget_legacy")
                    emit_invalidation = result
            else:
                cursor.execute(
                    "DELETE FROM memories WHERE id = ? AND session_id = ?",
                    (memory_id, owner["session_id"]),
                )
                self.conn.commit()
                result = self.beam.forget_working(memory_id)
        # Emit after _deferred_commits finalizes, and defer past a
        # caller-owned transaction. A missing/unauthorized episodic row must
        # not publish a successful invalidation.
        if emit_invalidation:
            self._emit_after_commit("MEMORY_INVALIDATED", memory_id)
        return result

    def update(self, memory_id: str, content: str = None,
               importance: float = None) -> Optional[bool]:
        """Update an existing memory in legacy table and BEAM."""
        policy = None
        if content is not None:
            from mnemosyne.core.filters import admit_memory_write, current_write_policy

            policy = current_write_policy()
            if not admit_memory_write(content, policy=policy)[0]:
                return None

        cursor = self.conn.cursor()

        updates = []
        params = []

        if content is not None:
            updates.append("content = ?")
            params.append(content)

        if importance is not None:
            updates.append("importance = ?")
            params.append(importance)

        if not updates:
            return False

        # A caller-owned transaction can roll back after this method returns,
        # but the wrapper cannot defer MEMORY_UPDATED until that outer commit.
        # Fail before either mirror is touched when streaming makes the update
        # observable. Without streaming, the existing savepoint path remains
        # available to callers and batch adapters.
        if self._stream is not None and self.conn.in_transaction:
            raise MemoryTransactionStateError(
                "Mnemosyne.update(): streaming is active while a caller-owned"
                " transaction is open; commit before updating."
            )

        with _deferred_commits(self.conn):
            # Authorize from the authoritative BEAM working row. Global rows
            # may be updated cross-session; session-scoped rows remain private.
            owner = cursor.execute(
                """
                SELECT session_id FROM working_memory
                WHERE id = ? AND (session_id = ? OR scope = 'global')
                """,
                (memory_id, self.session_id),
            ).fetchone()
            if owner is None:
                # Preserve owner-only updates for old legacy-only rows without
                # letting their fallback authorize a foreign working-memory row.
                params.extend([memory_id, self.session_id])
                legacy_where = "id = ? AND session_id = ?"
            else:
                # The legacy mirror has no scope; update it by the BEAM row's
                # owning session after BEAM has authorized the operation.
                params.extend([memory_id, owner["session_id"]])
                legacy_where = "id = ? AND session_id = ?"

            cursor.execute(
                f"UPDATE memories SET {', '.join(updates)} WHERE {legacy_where}",
                params,
            )
            legacy_updated = cursor.rowcount > 0
            self.conn.commit()
            beam_updated = self.beam.update_working(
                memory_id,
                content=content,
                importance=importance,
                _write_policy=policy,
            )
            updated = legacy_updated or beam_updated

        if not updated:
            return False
        self._emit_wrapper("MEMORY_UPDATED", memory_id, content=content, importance=importance)
        return True

    def invalidate(self, memory_id: str, replacement_id: str = None) -> bool:
        """Mark a memory as expired or superseded. Delegates to BEAM."""
        result = self.beam.invalidate(memory_id, replacement_id=replacement_id)
        if result:
            self._emit_wrapper("MEMORY_INVALIDATED", memory_id, replacement_id=replacement_id)
        return result

    # ------------------------------------------------------------------
    # BEAM-specific public methods
    # ------------------------------------------------------------------
    def sleep(self, dry_run: bool = False, force: bool = False) -> Dict:
        """Run consolidation sleep cycle for the current session."""
        return self.beam.sleep(dry_run=dry_run, force=force)

    def sleep_all_sessions(self, dry_run: bool = False, force: bool = False) -> Dict:
        """Run consolidation sleep cycle across all sessions with eligible old working memories."""
        return self.beam.sleep_all_sessions(dry_run=dry_run, force=force)

    def reindex_vectors(self, *, batch_size: int = 64, dry_run: bool = False, progress=None) -> Dict:
        """Rebuild all vector representations from source text with the active model.

        Run after changing the embedding model (and dimension). Synchronous and
        blocking — run offline. See ``mnemosyne.core.beam.reindex_vectors``.
        """
        from mnemosyne.core.beam import reindex_vectors as _reindex
        return _reindex(self.beam.conn, batch_size=batch_size, dry_run=dry_run, progress=progress)

    def reclaim_orphans(self, dry_run: bool = False,
                        stale_after_seconds: int = 3600,
                        limit: int = 1000) -> Dict:
        """Clear stale sleep claims that have no episodic summary."""
        return self.beam.reclaim_orphans(
            dry_run=dry_run,
            stale_after_seconds=stale_after_seconds,
            limit=limit,
        )

    def scratchpad_write(self, content: str) -> Optional[str]:
        """Write to scratchpad."""
        return self.beam.scratchpad_write(content)

    def scratchpad_read(self) -> List[Dict]:
        """Read scratchpad entries."""
        return self.beam.scratchpad_read()

    def scratchpad_clear(self):
        """Clear scratchpad."""
        self.beam.scratchpad_clear()

    def consolidation_log(self, limit: int = 10) -> List[Dict]:
        """Get consolidation history."""
        return self.beam.get_consolidation_log(limit=limit)

    def export_to_file(
        self, output_path: str, include_sync_events: bool = False
    ) -> Dict:
        """
        Export supported Mnemosyne data to a portable JSON file. The additive
        completeness manifest discloses omitted persisted surfaces and fields,
        so a successful file write never implies a lossless database backup.

        Schema version 1.3 adds the always-present ``canonical_facts`` section.
        1.2 (post-sync) adds an optional ``sync_events`` section. Previous
        versions (1.0, 1.1, 1.2) are still importable; ``sync_events`` presence
        is keyed off the section itself on import, not the version number.
        """
        from mnemosyne.core.triples import TripleStore
        from mnemosyne.core.annotations import AnnotationStore
        from mnemosyne.core.canonical import CanonicalStore
        import json as _json

        # Build export metadata with device_id when available
        meta: Dict[str, Any] = {
            "version": "1.3",
            "export_date": datetime.now().isoformat(),
            "source_db": str(self.db_path),
        }

        # Try to include the device_id from sync_meta for traceability
        try:
            cursor = self.conn.cursor()
            cursor.execute(
                "SELECT value FROM sync_meta WHERE key = 'device_id'"
            )
            row = cursor.fetchone()
            if row and row[0]:
                meta["device_id"] = row[0]
        except Exception:
            pass

        export: Dict[str, Any] = {
            "mnemosyne_export": meta,
        }

        # BEAM data
        beam_data = self.beam.export_to_dict()
        export["working_memory"] = beam_data.get("working_memory", [])
        export["episodic_memory"] = beam_data.get("episodic_memory", [])
        export["episodic_embeddings"] = beam_data.get("episodic_embeddings", [])
        export["scratchpad"] = beam_data.get("scratchpad", [])
        export["consolidation_log"] = beam_data.get("consolidation_log", [])

        # Legacy memories
        cursor = self.conn.cursor()
        cursor.execute("""
            SELECT id, content, source, timestamp, session_id, importance,
                   metadata_json, created_at
            FROM memories
            ORDER BY session_id, timestamp
        """)
        export["legacy_memories"] = [dict(row) for row in cursor.fetchall()]

        # Legacy embeddings
        cursor.execute("""
            SELECT memory_id, embedding_json, model, created_at
            FROM memory_embeddings
            ORDER BY memory_id
        """)
        export["legacy_embeddings"] = [dict(row) for row in cursor.fetchall()]

        # Triples (current-truth temporal facts; post-E6 scope)
        triples = TripleStore(db_path=self.db_path)
        export["triples"] = triples.export_all()

        # Annotations (post-E6: multi-valued mentions, facts, occurred_on,
        # has_source). Pre-E6 backups won't have this key — the import path
        # handles that gracefully.
        annotations = AnnotationStore(db_path=self.db_path)
        export["annotations"] = annotations.export_all()

        # Canonical facts: owner-scoped single-source-of-truth identity, with
        # history. These are AUTHORED (not derived), so omitting them made a
        # JSON restore silently lossy. CanonicalStore already exposes
        # export_all/import_all (same contract as triples/annotations); they
        # were simply never wired into the file export.
        canonical = CanonicalStore(db_path=self.db_path)
        export["canonical_facts"] = canonical.export_all()

        # Sync events (optional, schema 1.2)
        if include_sync_events:
            try:
                cursor.execute("""
                    SELECT event_id, memory_id, operation, timestamp,
                           device_id, payload, parent_event_ids,
                           importance, expiry, event_hash, synced_at
                    FROM memory_events
                    ORDER BY timestamp ASC
                """)
                export["sync_events"] = [dict(row) for row in cursor.fetchall()]
            except Exception:
                # memory_events table may not exist if sync was never used
                export["sync_events"] = []

        completeness = _export_completeness(
            self.conn, include_sync_events=include_sync_events
        )
        meta["completeness"] = completeness

        with open(output_path, "w", encoding="utf-8") as f:
            _json.dump(export, f, indent=2, ensure_ascii=False, default=str)

        return {
            "status": "exported",
            "path": output_path,
            "complete": completeness["complete"],
            "omitted_surfaces": completeness["omitted_surfaces"],
            "partial_surfaces": completeness["partial_surfaces"],
            "working_memory_count": len(export["working_memory"]),
            "episodic_memory_count": len(export["episodic_memory"]),
            "scratchpad_count": len(export["scratchpad"]),
            "legacy_memories_count": len(export["legacy_memories"]),
            "triples_count": len(export["triples"]),
            "annotations_count": len(export["annotations"]),
            "canonical_facts_count": len(export["canonical_facts"]),
            "sync_events_count": len(export.get("sync_events", [])),
        }

    @_atomic_import
    def import_from_file(
        self,
        input_path: str,
        force: bool = False,
        dry_run: bool = False,
        _owned_store_connections: Optional[List[Any]] = None,
    ) -> Dict:
        """
        Import Mnemosyne data from a JSON file produced by export_to_file().
        Idempotent by default: skips existing records.
        Set force=True to overwrite. Set dry_run=True to validate and return
        the normal import statistics without changing the active database.
        Returns import statistics.

        Accepts schema versions 1.0 (pre-E6), 1.1 (post-E6), 1.2 (post-sync),
        and 1.3 (canonical_facts).  When an export includes ``sync_events``,
        those events are imported with idempotency based on ``event_hash``.
        Sections absent from older exports are treated as no-ops.
        """
        if dry_run:
            with tempfile.TemporaryDirectory(
                prefix="mnemosyne-import-", dir=str(Path(self.db_path).parent)
            ) as temp_dir:
                clone_path = Path(temp_dir) / "mnemosyne.db"
                clone_connection = sqlite3.connect(str(clone_path))
                try:
                    # SQLite's backup API captures the active WAL state; copying
                    # only the database file would miss uncheckpointed writes.
                    self.conn.backup(clone_connection)
                finally:
                    clone_connection.close()

                # Both core and BEAM use module-level thread-local caches.
                # Constructing the isolated clone replaces their active entries,
                # so preserve the caller's complete current cache state before
                # construction and put it back after clone cleanup.
                from mnemosyne.core import beam as beam_module

                thread_local_states = [
                    (local, dict(vars(local)))
                    for local in (_thread_local, beam_module._thread_local)
                ]
                clone_store_connections = []
                # QueryCache is lazy instance state on BeamMemory rather than
                # part of BEAM's connection cache.  Keep the caller's cache
                # identity so a clone can never close it during cleanup.
                caller_beam_query_cache = getattr(self.beam, "_query_cache", None)
                isolated = None
                try:
                    isolated = Mnemosyne(
                        session_id=self.session_id,
                        db_path=clone_path,
                        bank=self.bank,
                        author_id=self.author_id,
                        author_type=self.author_type,
                        channel_id=self.channel_id,
                    )
                    return isolated.import_from_file(
                        input_path,
                        force=force,
                        _owned_store_connections=clone_store_connections,
                    )
                finally:
                    # Enhanced recall can lazily create a QueryCache on the
                    # isolated BeamMemory.  Its SQLite connection is separate
                    # from beam_module._thread_local.conn, so close it before
                    # the temporary clone directory disappears.  Capture a
                    # thread-local cache too for compatibility with any cache
                    # implementation that stores it there in the future.
                    clone_query_caches = []
                    if isolated is not None:
                        cache = getattr(isolated.beam, "_query_cache", None)
                        if cache is not None and cache is not caller_beam_query_cache:
                            clone_query_caches.append(cache)
                    for local, original_state in thread_local_states:
                        cache = getattr(local, "_query_cache", None)
                        if cache is not None and cache is not original_state.get("_query_cache"):
                            clone_query_caches.append(cache)
                    _close_dry_run_clone(
                        thread_local_states,
                        clone_store_connections,
                        clone_query_caches,
                    )

        from mnemosyne.core.triples import TripleStore
        from mnemosyne.core.annotations import AnnotationStore
        from mnemosyne.core.canonical import CanonicalStore
        import json as _json

        with open(input_path, "r", encoding="utf-8") as f:
            data = _json.load(f)

        if not isinstance(data, dict):
            raise ValueError("Import file must contain a Mnemosyne export object")

        # Validate — accept known schema versions.
        meta = data.get("mnemosyne_export", {})
        version = meta.get("version")
        if version not in ("1.0", "1.1", "1.2", "1.3"):
            raise ValueError(f"Unsupported export version: {version}")

        completeness = meta.get("completeness")
        if isinstance(completeness, dict) and isinstance(completeness.get("complete"), bool):
            restore_complete = completeness["complete"]
            omitted_surfaces = completeness.get("omitted_surfaces", [])
            partial_surfaces = completeness.get("partial_surfaces", [])
            if not isinstance(omitted_surfaces, list):
                omitted_surfaces = []
            if not isinstance(partial_surfaces, list):
                partial_surfaces = []
        else:
            restore_complete = None
            omitted_surfaces = []
            partial_surfaces = []

        stats = {
            "restore_complete": restore_complete,
            "omitted_surfaces": omitted_surfaces,
            "partial_surfaces": partial_surfaces,
            "beam": {},
            "legacy": {},
            "triples": {},
            "annotations": {},
            "canonical": {},
            "sync_events": {},
        }

        # BEAM import
        beam_stats = self.beam.import_from_dict(data, force=force)
        stats["beam"] = beam_stats

        # Legacy memories
        l_stats = {"inserted": 0, "skipped": 0, "overwritten": 0}
        cursor = self.conn.cursor()
        for item in data.get("legacy_memories", []):
            mid = item.get("id")
            cursor.execute("SELECT 1 FROM memories WHERE id = ?", (mid,))
            exists = cursor.fetchone() is not None
            if exists and not force:
                l_stats["skipped"] += 1
                continue
            if exists and force:
                cursor.execute("DELETE FROM memories WHERE id = ?", (mid,))
                l_stats["overwritten"] += 1
            else:
                l_stats["inserted"] += 1
            cursor.execute("""
                INSERT INTO memories (id, content, source, timestamp, session_id,
                                      importance, metadata_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                mid, item.get("content"), item.get("source"), item.get("timestamp"),
                item.get("session_id", "default"), item.get("importance", 0.5),
                item.get("metadata_json", "{}"), item.get("created_at")
            ))
        self.conn.commit()

        # Legacy embeddings
        for item in data.get("legacy_embeddings", []):
            mid = item.get("memory_id")
            cursor.execute("SELECT 1 FROM memory_embeddings WHERE memory_id = ?", (mid,))
            exists = cursor.fetchone() is not None
            if exists and not force:
                continue
            if exists and force:
                cursor.execute("DELETE FROM memory_embeddings WHERE memory_id = ?", (mid,))
            cursor.execute("""
                INSERT INTO memory_embeddings (memory_id, embedding_json, model, created_at)
                VALUES (?, ?, ?, ?)
            """, (mid, item.get("embedding_json"), item.get("model", "bge-small-en-v1.5"), item.get("created_at")))
        self.conn.commit()
        stats["legacy"] = l_stats

        # Triples (current-truth temporal facts)
        triples = TripleStore(db_path=self.db_path, conn=self.conn)
        t_stats = triples.import_all(data.get("triples", []), force=force)
        stats["triples"] = t_stats

        # Annotations (post-E6 schema 1.1; absent from 1.0 backups)
        annotations = AnnotationStore(db_path=self.db_path, conn=self.conn)
        a_stats = annotations.import_all(data.get("annotations", []), force=force)
        stats["annotations"] = a_stats

        # Canonical facts (schema 1.3). Absent from <=1.2 backups -> get([]) is
        # a no-op, so older exports import unchanged. import_all is idempotent
        # and honors force, matching triples/annotations.
        canonical = CanonicalStore(db_path=self.db_path, conn=self.conn)
        c_stats = canonical.import_all(data.get("canonical_facts", []), force=force)
        stats["canonical"] = c_stats

        # Sync events (schema 1.2 — idempotent by event_hash)
        sync_raw = data.get("sync_events")
        if sync_raw:
            se_stats = {"inserted": 0, "skipped": 0, "overwritten": 0}
            # Collect known event_hashes for dedup
            cursor.execute(
                "SELECT event_hash FROM memory_events WHERE event_hash IS NOT NULL"
            )
            known_hashes = {row[0] for row in cursor.fetchall()}
            for item in sync_raw:
                event_hash = item.get("event_hash")
                event_id = item.get("event_id")

                # Deduplicate by event_hash (primary idempotency key)
                if event_hash and event_hash in known_hashes:
                    se_stats["skipped"] += 1
                    continue

                # Check for event_id collision
                cursor.execute(
                    "SELECT 1 FROM memory_events WHERE event_id = ?",
                    (event_id,),
                )
                exists = cursor.fetchone() is not None
                if exists:
                    if force:
                        cursor.execute(
                            "DELETE FROM memory_events WHERE event_id = ?",
                            (event_id,),
                        )
                        se_stats["overwritten"] += 1
                    else:
                        se_stats["skipped"] += 1
                        continue

                se_stats["inserted"] += 1
                cursor.execute(
                    """INSERT OR IGNORE INTO memory_events (
                        event_id, memory_id, operation, timestamp, device_id,
                        payload, parent_event_ids, importance, expiry,
                        event_hash, synced_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        event_id,
                        item.get("memory_id", ""),
                        item.get("operation", ""),
                        item.get("timestamp", ""),
                        item.get("device_id", ""),
                        item.get("payload"),
                        item.get("parent_event_ids", "[]"),
                        item.get("importance", 0.5),
                        item.get("expiry"),
                        event_hash,
                        item.get("synced_at"),
                    ),
                )
                if event_hash:
                    known_hashes.add(event_hash)
            self.conn.commit()
            stats["sync_events"] = se_stats

        return stats


# Global instance for module-level convenience functions
_default_instance = None
_default_bank = "default"
# Instance for the most recent per-call ``bank=`` other than the default.
_per_call_instance = None


def _get_default(bank: str = None):
    """Return the module-level Mnemosyne instance for ``bank``.

    Without ``bank`` this is the default instance, on the bank selected by
    ``set_bank()``. A per-call ``bank`` is served from a second cached
    instance, so it never becomes the default for later calls.
    """
    global _default_instance, _per_call_instance
    default_bank = _default_bank or "default"
    target_bank = bank or default_bank
    if target_bank == default_bank:
        instance = _default_instance
        if instance is None or instance.bank != default_bank:
            instance = _default_instance = Mnemosyne(bank=default_bank)
        return instance
    instance = _per_call_instance
    if instance is None or instance.bank != target_bank:
        instance = _per_call_instance = Mnemosyne(bank=target_bank)
    return instance


def set_bank(bank: str):
    """
    Switch the global default memory bank.
    All subsequent module-level calls (remember, recall, etc.) that do not
    pass ``bank=`` will use this bank.
    """
    global _default_bank, _default_instance, _per_call_instance
    _default_bank = bank
    _default_instance = None  # Force re-creation on next access
    _per_call_instance = None


def get_bank() -> str:
    """Get the current default bank name."""
    return _default_bank or "default"


# Module-level convenience functions
def remember(content: str, source: str = "conversation",
             importance: float = 0.5, metadata: Dict = None,
             scope: str = "session", valid_until: str = None,
             extract_entities: bool = False,
             extract: bool = False, bank: str = None,
             trust_tier: str = None,
             veracity: str = "unknown",
             memory_id: str = None,
             dedupe: bool = True) -> Optional[str]:
    """Store a memory using the global instance"""
    return _get_default(bank).remember(content, source, importance, metadata,
                                       scope=scope, valid_until=valid_until,
                                       extract_entities=extract_entities,
                                       extract=extract, trust_tier=trust_tier,
                                       veracity=veracity, memory_id=memory_id,
                                       dedupe=dedupe)


def recall(query: str, top_k: int = 5, *,
           from_date: Optional[str] = None, to_date: Optional[str] = None,
           source: Optional[str] = None, topic: Optional[str] = None,
           veracity: Optional[str] = None, memory_type: Optional[str] = None,
           temporal_weight: float = 0.0,
           query_time: Optional[Any] = None,
           temporal_halflife: Optional[float] = None,
           vec_weight: float = None,
           fts_weight: float = None,
           importance_weight: float = None,
           explain: bool = False,
           bank: str = None) -> List[Dict]:
    """Search memories using the global instance with temporal filtering and scoring"""
    return _get_default(bank).recall(query, top_k,
                                     from_date=from_date, to_date=to_date,
                                     source=source, topic=topic,
                                     veracity=veracity, memory_type=memory_type,
                                     temporal_weight=temporal_weight,
                                     query_time=query_time,
                                     temporal_halflife=temporal_halflife,
                                     vec_weight=vec_weight,
                                     fts_weight=fts_weight,
                                     importance_weight=importance_weight,
                                     explain=explain)


def get_context(limit: int = 10, bank: str = None) -> List[Dict]:
    """Get session context using the global instance"""
    return _get_default(bank).get_context(limit)


def get_stats(bank: str = None) -> Dict:
    """Get stats using the global instance"""
    return _get_default(bank).get_stats()


def forget(memory_id: str, bank: str = None) -> bool:
    """Delete memory using the global instance"""
    return _get_default(bank).forget(memory_id)


def get(memory_id: str, bank: str = None) -> Optional[Dict]:
    """Retrieve a single memory by its primary key using the global instance.
    Pure read, no side effects.
    Returns None if not found."""
    return _get_default(bank).get(memory_id)


def update(memory_id: str, content: str = None, importance: float = None, bank: str = None) -> Optional[bool]:
    """Update memory using the global instance"""
    return _get_default(bank).update(memory_id, content, importance)


def sleep(dry_run: bool = False, force: bool = False, bank: str = None) -> Dict:
    """Run consolidation sleep cycle for the global instance's current session"""
    return _get_default(bank).sleep(dry_run=dry_run, force=force)


def sleep_all_sessions(dry_run: bool = False, force: bool = False, bank: str = None) -> Dict:
    """Run consolidation sleep cycle across all sessions using the global instance"""
    return _get_default(bank).sleep_all_sessions(dry_run=dry_run, force=force)


def reclaim_orphans(dry_run: bool = False, stale_after_seconds: int = 3600,
                    limit: int = 1000, bank: str = None) -> Dict:
    """Clear stale sleep claims that have no episodic summary using the global instance."""
    return _get_default(bank).reclaim_orphans(
        dry_run=dry_run,
        stale_after_seconds=stale_after_seconds,
        limit=limit,
    )


def scratchpad_write(content: str, bank: str = None) -> Optional[str]:
    """Write to scratchpad using the global instance"""
    return _get_default(bank).scratchpad_write(content)


def scratchpad_read(bank: str = None) -> List[Dict]:
    """Read scratchpad using the global instance"""
    return _get_default(bank).scratchpad_read()


def scratchpad_clear(bank: str = None):
    """Clear scratchpad using the global instance"""
    return _get_default(bank).scratchpad_clear()

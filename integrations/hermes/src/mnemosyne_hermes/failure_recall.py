"""Private-bank recall for the failure-only lookup.

Safe to call off-thread: the search runs on its own BeamMemory (and so its own
thread-local SQLite connection), and the provider's Beam lock is held only to
snapshot and recheck its binding, never to open or query the worker.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_TOP_K = 8
_SURFACE_SESSION = "hermes_shared_surface"
_TIER_TABLES = {"working": "working_memory", "episodic": "episodic_memory"}
# Archival and unreviewed sources are not recovery advice.
_NOISE_SOURCES = frozenset(
    {"history", "conversation_archive", "honcho_message", "sleep_model_refresh_proposal"}
)


def _is_shared_bank(provider: Any, db_path: Any) -> bool:
    configured = getattr(provider, "_shared_surface_path", None)
    default = Path.home() / ".mnemosyne" / "data" / "shared" / "mnemosyne.db"
    bound = Path(db_path).expanduser().resolve()
    return any(bound == Path(path).expanduser().resolve() for path in (configured, default) if path)


def _authors(provider: Any, beam: Any) -> frozenset:
    """Author ids this provider reads or writes as."""
    resolve = getattr(provider, "_resolve_author_identity", None)
    identity = resolve() if callable(resolve) else {}
    return frozenset(filter(None, (identity.get("author_id"), getattr(beam, "author_id", None))))


def _eligible(row: dict, session_id: str, authors: frozenset) -> bool:
    """Second line of defence behind native scoping; never widens it."""
    if not row.get("id") or not row.get("content"):
        return False
    if row.get("session_id") not in (None, session_id) and row.get("scope") != "global":
        return False
    if row.get("shared_surface") or row.get("bank") not in (None, "private"):
        return False
    # Unattributed rows are legacy private writes; any other author is foreign.
    if row.get("author_id") and row["author_id"] not in authors:
        return False
    source = str(row.get("source") or "").strip().lower()
    if source in _NOISE_SOURCES or source.startswith("surface"):
        return False
    if str(row["content"]).lstrip().upper().startswith("[SYSTEM"):
        return False
    return True


def _binding(provider: Any):
    """Return (beam, session_id, db_path, authors) or None. Caller holds the Beam lock."""
    beam = getattr(provider, "_beam", None)
    if beam is None or getattr(provider, "_agent_context", None) in getattr(
        provider, "_skip_contexts", ()
    ):
        return None
    session_id = getattr(beam, "session_id", None)
    db_path = getattr(beam, "db_path", None)
    # A missing value would make BeamMemory fall back to a default bank/session.
    if not session_id or not db_path:
        return None
    if session_id == _SURFACE_SESSION or _is_shared_bank(provider, db_path):
        return None
    return beam, session_id, db_path, _authors(provider, beam)


def _is_capped_copy(projected: Any, content: Any) -> bool:
    """True only for the exact prefix native recall returns for longer content."""
    from mnemosyne.core import beam as beam_module

    cap = beam_module.RECALL_CONTENT_CAP
    return isinstance(content, str) and len(content) > cap and projected == content[:cap]


def _still_valid(worker: Any, stored: dict, session_id: str) -> bool:
    """Whether the exact row get() returned is still current in its own tier.

    No public scoped read exposes valid_until or superseded_by, so this asks the
    table directly, using native recall's validity rule. Every value is bound
    and the row must be unchanged since get(). Read errors propagate.
    """
    table = _TIER_TABLES.get(stored.get("memory_store"))
    if table is None:
        return False
    found = worker.conn.execute(
        f"SELECT 1 FROM {table} "
        "WHERE id = ? AND (session_id = ? OR scope = 'global') "
        "AND session_id IS ? AND scope IS ? AND author_id IS ? AND source IS ? "
        "AND veracity IS ? AND content IS ? AND metadata_json IS ? "
        "AND superseded_by IS NULL "
        "AND (valid_until IS NULL OR julianday(valid_until) > julianday(?))",
        (
            stored["id"],
            session_id,
            stored["session_id"],
            stored["scope"],
            stored["author_id"],
            stored["source"],
            stored["veracity"],
            stored["content"],
            stored["metadata"],
            datetime.now(timezone.utc).isoformat(),
        ),
    ).fetchone()
    return found is not None


def recall_for(provider: Any, query: str) -> list[dict] | None:
    """Search the provider's bound private bank.

    Return [] for no match or any doubt about a row or binding, and None when
    the read itself failed, so the caller may tell the two apart and retry.

    Only rows of the bound session plus that bank's global rows are eligible.
    Shared surface, canonical store and author/channel widening are never
    consulted, and recall counters are not touched. History, raw or operational
    noise and other authors' rows are dropped; surviving rows keep their native
    provenance. Results are discarded if the provider's binding or identity
    changes while the search is running.
    """
    if not isinstance(query, str) or not query.strip():
        return []
    worker = bound = None
    try:
        lock = provider._ensure_beam_access_lock()
        with lock:
            bound = _binding(provider)
            if bound is None:
                return []
            beam, session_id, db_path, authors = bound

        # Opening SQLite may outlast the assist deadline. Never make the next
        # provider callback wait for it, or search a binding lost during open.
        worker = type(beam)(session_id=session_id, db_path=db_path)
        with lock:
            if _binding(provider) != bound:
                return []

        rows = worker.recall(
            query,
            top_k=_TOP_K * 4,  # headroom for rows dropped below
            _cross_session=False,
            _track_recall=False,
        )

        candidates = []
        for row in rows:
            if not _eligible(row, session_id, authors):
                continue
            # Beam's ranked projection omits metadata. Its scoped, read-only
            # get() checks working before episodic, so verify the exact hit.
            if "tier" in row or hasattr(worker, "get"):
                stored = worker.get(row["id"])
                if not stored or not _eligible(stored, session_id, authors):
                    continue
                if row.get("tier") != stored.get("memory_store") or any(
                    stored.get(key) != row[key]
                    and not (key == "content" and _is_capped_copy(row[key], stored.get(key)))
                    for key in ("id", "content", "source", "author_id", "scope", "veracity")
                    if key in row
                ):
                    continue
                # The note may have been invalidated since it was ranked.
                if not _still_valid(worker, stored, session_id):
                    continue
                metadata = stored["metadata"]
                if isinstance(metadata, str):
                    try:
                        metadata = json.loads(metadata)
                    except (ValueError, RecursionError):
                        continue  # one corrupt row must not fail the lookup
                if not isinstance(metadata, dict) or metadata.get("retracted"):
                    continue
                # Deliver and judge the whole note, not recall's capped copy.
                row = {**row, "content": stored["content"], "metadata": metadata}
            candidates.append({**row, "score": float(row.get("score") or 0.0)})
            if len(candidates) == _TOP_K:
                break

        with lock:
            if _binding(provider) != bound:
                return []
        return candidates
    except Exception as exc:
        # Type only: exception text can carry query or memory content.
        logger.debug("failure recall failed: %s", type(exc).__name__)
        return None
    finally:
        # Never close a handle the provider's own Beam is using on this thread.
        if (
            bound is not None
            and worker is not None
            and getattr(worker, "conn", None) is not getattr(bound[0], "conn", None)
        ):
            _release(bound[2])


def _release(db_path: Any) -> None:
    try:
        from mnemosyne.core.connection_release import close_thread_connection

        close_thread_connection(db_path)  # refuses the main thread
    except Exception:
        logger.debug("failure lookup connection release failed")

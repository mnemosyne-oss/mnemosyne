"""Private-bank recall for the failure-only lookup.

Safe to call off-thread: the search runs on its own BeamMemory (and so its own
thread-local SQLite connection), and the provider's Beam lock is held only to
read its binding and open that instance, never during the search.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_TOP_K = 8
_SURFACE_SESSION = "hermes_shared_surface"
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


def recall_for(provider: Any, query: str) -> list[dict]:
    """Search the provider's bound private bank; return [] on any doubt.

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
            worker = type(beam)(session_id=session_id, db_path=db_path)

        rows = worker.recall(
            query,
            top_k=_TOP_K * 4,  # headroom for rows dropped below
            _cross_session=False,
            _track_recall=False,
        )

        with lock:
            if _binding(provider) != bound:
                return []

        return [
            {**row, "score": float(row.get("score") or 0.0)}
            for row in rows
            if _eligible(row, session_id, authors)
        ][:_TOP_K]
    except Exception as exc:
        # Type only: exception text can carry query or memory content.
        logger.debug("failure recall failed: %s", type(exc).__name__)
        return []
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

"""Safe evidence label for a recalled row.

Only the reference hash and a validated calendar date are derived from the row;
every other word is a constant from this module, so ids, paths, user strings and
memory content cannot be echoed.
"""

from __future__ import annotations

import hashlib
import re
from datetime import date

_REF_HEX = 10

_SOURCES = {
    name: label
    for label, names in {
        "conversation": "conversation conversation_archive",
        "user": "user",
        "identity": "identity",
        "preference": "preference persona",
        "decision": "decision",
        "fact": "fact stated fact_recall regex",
        "manual": "surface_manual canonical_tool",
        "summary": "sleep_consolidation sleep_model_refresh",
        "proposal": "sleep_model_refresh_proposal",
        "history": "history",
        "import": (
            "imported file_import cognee_direct cognee_node cognee_edge cognee_api "
            "cognee_triple cognee_import holographic_import honcho_import "
            "honcho_summary honcho_message letta_block letta_message"
        ),
    }.items()
    for name in names.split()
}

# Open-ended families: the suffix may be user text, so only the family is shown.
_PREFIXES = (
    ("canonical:", "canonical"),
    ("hindsight:", "import"),
    ("builtin_memory_", "builtin memory"),
    ("memoria_", "fact"),
)

_VERACITY = frozenset({"stated", "inferred", "tool", "imported", "unknown"})

_DATE = re.compile(r"(\d{4}-\d{2}-\d{2})(?:$|[T ])", re.ASCII)


def _source(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        return "unknown"
    name = value.strip().lower()
    if name in _SOURCES:
        return _SOURCES[name]
    return next((label for prefix, label in _PREFIXES if name.startswith(prefix)), "other")


def _date(row: dict) -> str:
    """First valid calendar date among the row's own time fields, else ""."""
    for key in ("timestamp", "created_at"):
        value = row.get(key)
        match = _DATE.match(value) if isinstance(value, str) else None
        if match:
            try:
                return date.fromisoformat(match[1]).isoformat()
            except ValueError:
                pass
    return ""


def attribution(row: dict) -> str:
    """Return ``[ref … | source: … | date: … | veracity: …]``, or "" without an id.

    The date is left out when the row has none. The reference is a hash of the id,
    so it is stable across processes and can be matched by hashing known ids.
    """
    if not isinstance(row, dict):
        return ""
    memory_id = row.get("id")
    if type(memory_id) not in (str, int) or not str(memory_id).strip():
        return ""
    digest = hashlib.sha256(str(memory_id).encode("utf-8", "surrogatepass")).hexdigest()

    parts = [f"ref {digest[:_REF_HEX]}", f"source: {_source(row.get('source'))}"]
    when = _date(row)
    if when:
        parts.append(f"date: {when}")
    veracity = row.get("veracity")
    veracity = veracity.strip().lower() if isinstance(veracity, str) else ""
    parts.append(f"veracity: {veracity if veracity in _VERACITY else 'unknown'}")
    return f"[{' | '.join(parts)}]"

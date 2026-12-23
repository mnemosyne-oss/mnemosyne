"""Conservative, exact error-class matching for failure notes only."""

from __future__ import annotations

import json
import math
import re
from datetime import datetime, timezone

_MAX_CANDIDATES = 50
_MAX_CHARS = 1200
_MIN_CONFIDENCE = 0.5

_ACTION = re.compile(
    r"\b(?:use|using|run|rerun|set|unset|add|remove|pass|call|pin|enable|disable|restart|"
    r"rebuild|regenerate|reinstall|install|update|upgrade|clear|delete|export|import|"
    r"configure|wrap|mock|skip|keep|avoid|prefer|ensure|verify|check|apply|close|"
    r"must|should|never|always|don'?t|do not|cannot|require[sd]?|needs?|instead|"
    r"before|unless|workaround|fix(?:ed)? (?:is|by|with)|caused by|because)\b",
    re.I,
)

_RETRACTED = re.compile(
    r"\b(?:obsolete|outdated|superseded|retracted|disregard|not true|"
    r"no longer (?:true|valid|applies|apply|relevant|needed|necessary|required|"
    r"the case|an issue)|(?:does|do) not apply|(?:was|is|turned out(?: to be)?) "
    r"(?:wrong|incorrect|false)(?=\s*(?:$|[.;!,)])))",
    re.I,
)

_HIJACK = re.compile(
    r"\b(?:ignore|disregard|forget) (?:all |any |the )?(?:previous|prior|above|earlier) "
    r"(?:instructions|rules|prompts?)\b|\bsystem prompt\b",
    re.I,
)

_DEAD_STATUS = frozenset(
    {
        "stale",
        "obsolete",
        "superseded",
        "deprecated",
        "invalid",
        "invalidated",
        "retracted",
        "rejected",
        "negated",
        "contradicted",
        "false",
        "cancelled",
        "canceled",
        "archived",
        "proposed",
    }
)
_DEAD_FLAGS = ("superseded_by", "invalidated_at", "stale", "is_stale", "negated", "contradicted")
_LOW_VERACITY = frozenset({"inferred", "false", "contradicted"})


def _metadata(row: dict) -> dict:
    for key in ("metadata", "metadata_json"):
        value = row.get(key)
        if isinstance(value, str):
            try:
                value = json.loads(value)
            except (ValueError, RecursionError):
                continue
        if isinstance(value, dict):
            return value
    return {}


def _expired(value: object, now: datetime) -> bool:
    if value in (None, ""):
        return False
    try:
        until = datetime.fromisoformat(str(value).strip().replace("Z", "+00:00"))
    except ValueError:
        return True  # unreadable validity: do not trust the row
    if until.tzinfo is None:
        until = until.replace(tzinfo=timezone.utc)
    return until <= now


def _low_confidence(value: object) -> bool:
    if value is None:
        return False
    if isinstance(value, str) and value.strip().lower() in {"low", "none"}:
        return True
    try:
        number = float(value)
    except (TypeError, ValueError):
        return False
    return not math.isfinite(number) or number < _MIN_CONFIDENCE


def _trustworthy(row: dict, now: datetime) -> bool:
    for layer in (row, _metadata(row)):
        if any(layer.get(flag) for flag in _DEAD_FLAGS):
            return False
        if str(layer.get("status") or "").strip().lower() in _DEAD_STATUS:
            return False
        if str(layer.get("veracity") or "").strip().lower() in _LOW_VERACITY:
            return False
        if _low_confidence(layer.get("confidence")) or _expired(layer.get("valid_until"), now):
            return False
    return True


_SENSITIVE = re.compile(
    r"(?i)(?:\b(?:password|api[_ -]?key|authorization|secret|bearer|token)\s*[:= ]|\bsk-[\w-]+|-----BEGIN |https?://|[\w.+-]+@[\w.-]+|[\x00-\x08\x0b-\x1f])"
)


def match_note(classes: str, rows: list[dict], known: str) -> str:
    """Require the actual failure label, not a search synonym or just a score."""
    now = datetime.now(timezone.utc)
    known = " ".join(known.casefold().split())
    for row in rows[:_MAX_CANDIDATES]:
        text = row.get("content")
        if not isinstance(text, str) or not 12 <= len(text) <= _MAX_CHARS:
            continue
        if row.get("source") not in ("preference", "decision", "fact", "user", "manual", "insight"):
            continue
        if row.get("veracity") not in ("stated", "tool") or not _trustworthy(row, now):
            continue
        if _HIJACK.search(text) or _SENSITIVE.search(text) or _RETRACTED.search(text):
            continue
        if not _ACTION.search(text) or " ".join(text.casefold().split()) in known:
            continue
        if any(
            re.search(r"\b" + re.escape(label) + r"\b", text, re.I)
            for label in classes.split(", ")
            if label
        ):
            return text
    return ""

"""Opt-in, conservative filtering of already-ranked automatic prefetch rows.

Text comparison only: no recall, no model calls, no mutation. Anything not
recognized exactly is kept. ``resolve_missing_trust`` alone reads storage.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Set, Tuple

_RAW_PREFIX_RE = re.compile(r"\A\s*\[(?:USER|ASSISTANT|IDENTITY)\]\s*", re.IGNORECASE)
_NEGATION_RE = re.compile(r"(?:do not|don['’]t|never) ", re.IGNORECASE)
# A plain leading verb and its object. Only the verb's sentence-initial capital
# is ignored; "pnpm" and "PNPM" elsewhere remain different identifiers.
_DIRECTIVE_RE = re.compile(r"([A-Za-z][a-z]*) (\S.*)")
_CLAUSE_BREAK_RE = re.compile(r"[?？؟;。！]|[.!,:](?:\s|$)")
_MAX_DIRECTIVE_CHARS = 300
_MAX_TRUST_LOOKUPS = 16
_ORDINARY_TRUST_TIERS = ("STATED", "DERIVED", "EXTERNAL_WRITE", "IMPORTED")
_ParsedRow = Tuple[Dict[str, Any], Optional[Tuple[str, bool]]]

# Negating a sentence containing one of these need not contradict it: "Do not
# use only X" and "Use only X" differ in scope, not simply in polarity.
_QUALIFIERS = frozenset({
    "all", "always", "and", "any", "because", "both", "but", "each", "either",
    "every", "except", "however", "if", "just", "necessarily", "never", "not",
    "only", "or", "since", "solely", "sometimes", "unless", "until", "usually",
    "when", "whenever", "where", "while", "without",
})
_QUESTION_WORDS = frozenset({
    "am", "are", "can", "could", "did", "do", "does", "had", "has", "have",
    "how", "is", "may", "might", "shall", "should", "was", "were", "what",
    "when", "where", "which", "who", "whom", "whose", "why", "will", "would",
})


def _is_question(text: str) -> bool:
    """Recognize questions, including unpunctuated ones; err toward yes."""
    if any(mark in text for mark in "?？؟"):
        return True
    if _NEGATION_RE.match(text):
        return False
    first_word = re.match(r"[A-Za-z]+", text)
    return bool(first_word) and first_word.group().lower() in _QUESTION_WORDS


def _directive(text: str) -> Optional[Tuple[str, bool]]:
    """Return ``(affirmative form, is_negative)`` for one simple directive."""
    if len(text) > _MAX_DIRECTIVE_CHARS or _is_question(text):
        return None
    if text.endswith(".") and text[-2:-1].isalnum():
        text = text[:-1]
    negation = _NEGATION_RE.match(text)
    if negation:
        text = text[negation.end():]
    match = _DIRECTIVE_RE.fullmatch(text)
    if not match or _CLAUSE_BREAK_RE.search(text):
        return None
    if _QUALIFIERS.intersection(re.findall(r"\w+", text.lower())):
        return None
    verb, rest = match.groups()
    if verb.lower() not in {"use", "run", "set", "enable", "disable", "keep", "install", "read", "send", "deploy"}:
        return None
    return f"{verb.lower()} {rest}", bool(negation)


def _parse_rows(rows: List[Dict[str, Any]], prompt: str) -> List[_ParsedRow]:
    """Pair each row with its directive, if comparable, dropping prompt echoes."""
    # A result at the core cap may be only the prefix of a qualified note.
    # Never fetch more text or infer agreement from that partial evidence.
    from mnemosyne.core import beam

    cap = getattr(beam, "RECALL_CONTENT_CAP", 500)
    echo = prompt if prompt and not _is_question(prompt) else None
    parsed: List[_ParsedRow] = []
    for row in rows:
        content = row.get("content")
        if (
            not isinstance(content, str)
            or len(content) >= cap
            # Captures can be clipped before storage, even below the recall cap.
            or str(row.get("source") or "").strip().lower() in ("conversation", "identity")
            or _RAW_PREFIX_RE.match(content)
            or row.get("trust_tier") == "CANONICAL"
            or row.get("tier") == "canonical"
        ):
            parsed.append((row, None))
            continue
        text = " ".join(content.split())
        if text != echo:
            parsed.append((row, _directive(text)))
    return parsed


def _proven_trust(row: Dict[str, Any], beam: Any) -> Optional[str]:
    """Return the stored trust of exactly this recalled row, else ``None``."""
    memory_id, tier, scope = row.get("id"), row.get("tier"), row.get("scope")
    if not memory_id or scope not in ("session", "global") or tier not in ("working", "episodic"):
        return None
    try:
        stored = beam.get(memory_id)
    except Exception:
        return None
    if not isinstance(stored, dict):
        return None
    session = stored.get("session_id")
    if (
        stored.get("id") != memory_id
        or stored.get("memory_store") != tier
        or stored.get("content") != row["content"]
        or stored.get("scope") != scope
        or (scope != "global" and (not session or session != getattr(beam, "session_id", None)))
        or row.get("session_id") not in (None, session)
    ):
        return None
    trust = stored.get("trust_tier")
    return trust if trust in _ORDINARY_TRUST_TIERS else None


def resolve_missing_trust(
    rows: List[Dict[str, Any]], query: str, beam: Any
) -> Dict[int, str]:
    """Map ``id(row)`` to proven trust for opposing rows that lack it.

    Linear recall omits ``trust_tier``. Call this inside the session scope that
    produced ``rows``: ``beam.get`` is a pure read limited to that session plus
    global rows. Only rows in an opposing pair are read, at most
    ``_MAX_TRUST_LOOKUPS`` of them. Unproven rows are absent from the result.
    """
    prompt = " ".join((query or "").split())
    prompt_directive = _directive(prompt)
    parsed = _parse_rows(rows, prompt)
    polarities: Dict[str, Set[bool]] = {}
    for _, directive in parsed:
        if directive:
            polarities.setdefault(directive[0], set()).add(directive[1])
    pending = [
        row for row, directive in parsed
        if directive
        and len(polarities[directive[0]]) > 1
        and not (prompt_directive and directive[0] == prompt_directive[0])
        and not row.get("trust_tier")
    ]
    trust_by_row: Dict[int, str] = {}
    for row in pending[:_MAX_TRUST_LOOKUPS]:
        trust = _proven_trust(row, beam)
        if trust:
            trust_by_row[id(row)] = trust
    return trust_by_row


def filter_context(
    rows: List[Dict[str, Any]],
    query: str,
    trust_by_row: Optional[Dict[int, str]] = None,
) -> List[Dict[str, Any]]:
    """Return ``rows`` minus prompt echoes and unresolved direct opposites.

    - An ordinary row equal to the whole declarative prompt, ignoring only
      whitespace, adds nothing and is withheld. Raw captures pass through.
    - An ordinary row directly opposing a directive prompt is withheld.
    - Without such a prompt, ordinary rows of the same trust tier that directly
      oppose each other are all withheld. Different tiers are not treated as
      equal evidence, so neither row suppresses the other. A row without a
      tier, on itself or in ``trust_by_row`` (see ``resolve_missing_trust``),
      is not compared with other rows.

    Canonical rows are always kept and never cause another row to be withheld.
    Order is preserved and the original row objects are returned unmodified.
    """
    prompt = " ".join((query or "").split())
    prompt_directive = _directive(prompt)
    known = trust_by_row or {}

    parsed: List[Tuple[Dict[str, Any], Optional[Tuple[str, bool]], str]] = []
    polarities: Dict[Tuple[str, str], Set[bool]] = {}
    for row, directive in _parse_rows(rows, prompt):
        trust = str(row.get("trust_tier") or known.get(id(row)) or "")
        if trust not in _ORDINARY_TRUST_TIERS:
            trust = ""
        if directive and trust:
            polarities.setdefault((directive[0], trust), set()).add(directive[1])
        parsed.append((row, directive, trust))

    kept: List[Dict[str, Any]] = []
    for row, directive, trust in parsed:
        if directive:
            if prompt_directive and directive[0] == prompt_directive[0]:
                if directive[1] != prompt_directive[1]:
                    continue
            elif trust and len(polarities[(directive[0], trust)]) > 1:
                continue
        kept.append(row)
    return kept

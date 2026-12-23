"""Opt-in, conservative filtering of already-ranked automatic prefetch rows.

Pure text comparison: no recall, no model calls, no mutation. Anything not
recognized exactly is kept.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Set, Tuple

_RAW_PREFIX_RE = re.compile(r"\A\s*\[(?:USER|IDENTITY)\]\s*", re.IGNORECASE)
_NEGATION_RE = re.compile(r"(?:do not|don['’]t|never) ", re.IGNORECASE)
# A plain leading verb and its object. Only the verb's sentence-initial capital
# is ignored; "pnpm" and "PNPM" elsewhere remain different identifiers.
_DIRECTIVE_RE = re.compile(r"([A-Za-z][a-z]*) (\S.*)")
_CLAUSE_BREAK_RE = re.compile(r"[?？؟;。！]|[.!,:](?:\s|$)")
_MAX_DIRECTIVE_CHARS = 300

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


def filter_context(rows: List[Dict[str, Any]], query: str) -> List[Dict[str, Any]]:
    """Return ``rows`` minus prompt echoes and unresolved direct opposites.

    - An ordinary row equal to the whole declarative prompt, ignoring only
      whitespace and a raw-capture prefix, adds nothing and is withheld.
    - An ordinary row directly opposing a directive prompt is withheld.
    - Without such a prompt, ordinary rows of the same trust tier that directly
      oppose each other are all withheld. Different tiers are not treated as
      equal evidence, so neither row suppresses the other.

    Canonical rows are always kept and never cause another row to be withheld.
    Order is preserved and the original row objects are returned unmodified.
    """
    # A result at the core cap may be only the prefix of a qualified note.
    # Never fetch more text or infer agreement from that partial evidence.
    from mnemosyne.core import beam

    cap = getattr(beam, "RECALL_CONTENT_CAP", 500)
    prompt = " ".join((query or "").split())
    echo = prompt if prompt and not _is_question(prompt) else None
    prompt_directive = _directive(prompt)

    parsed: List[Tuple[Dict[str, Any], Optional[Tuple[str, bool]], str]] = []
    polarities: Dict[Tuple[str, str], Set[bool]] = {}
    for row in rows:
        content = row.get("content")
        trust = str(row.get("trust_tier") or "STATED")
        if (
            not isinstance(content, str)
            or len(content) >= cap
            or trust == "CANONICAL"
            or row.get("tier") == "canonical"
        ):
            parsed.append((row, None, trust))
            continue
        text = " ".join(_RAW_PREFIX_RE.sub("", content).split())
        if text == echo:
            continue
        directive = _directive(text)
        if directive:
            polarities.setdefault((directive[0], trust), set()).add(directive[1])
        parsed.append((row, directive, trust))

    kept: List[Dict[str, Any]] = []
    for row, directive, trust in parsed:
        if directive:
            if prompt_directive and directive[0] == prompt_directive[0]:
                if directive[1] != prompt_directive[1]:
                    continue
            elif len(polarities[(directive[0], trust)]) > 1:
                continue
        kept.append(row)
    return kept

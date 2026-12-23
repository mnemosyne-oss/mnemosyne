"""Suppress notes this session has already been given, whatever their row ID.

One :class:`Recent` per session, held in memory only. Matching is deliberately
narrow: wording noise (case of plain words, punctuation, articles, politeness,
negation spelling, a moved condition) is ignored, while any other change of
word, value or order counts as new information. A wrong "repeat" loses a note;
a wrong "new" only says it twice.

Pattern informed by Hindsight's repeat check (same words / reworded claim);
the implementation here is original and has no dependency on it.
"""

from __future__ import annotations

import hashlib
import re
import threading
from collections import OrderedDict

_KEPT = 64
_MAX_PARSED = 8000  # longer notes match only verbatim; never truncate them

_FILLER = frozenset({"a", "an", "the", "please", "kindly", "just", "also", "always", "you"})
_CONDITION = frozenset({"before", "after", "when", "if", "while", "unless", "until"})
# Words that say how advice is phrased rather than what it is about. A
# corrective plain-prose note only revises an earlier one when they share a
# word beyond these, so unrelated advice does not reopen old notes.
_GENERIC = frozenset(
    """
    about all also any are as at be because been before but by call can could
    did do does doing for from get gets got had has have having in into is it
    its just make may might must not now of on once only or over retry retries
    retrying run set should so some than that the their then there these they
    this those to try up use used using was were what when where which while
    who will with without would
    """.split()
)
_CORRECTIVE = frozenset(
    "not no cannot instead now correction corrected updated outdated wrong changed longer".split()
)
_PREFIX = re.compile(r"^\s*(?:(?:note|reminder|tip)\s*:|remember\s+(?:to|that)\b)\s*", re.I)
_PLAIN = re.compile(r"[A-Z]?[a-z]+(?:-[a-z]+)*")
_SUBJECT = re.compile(r"([\w.\-]+)=|(--[\w\-]+)")


def _parse(text: str) -> tuple[list[list[str]], str]:
    """Return canonical clauses and the normalised text they came from."""
    text = _PREFIX.sub("", text.replace("\u2019", "'"))
    text = re.sub(r"\bcan't\b", "cannot", text, flags=re.I)
    text = re.sub(r"\bwon't\b", "will not", text, flags=re.I)
    text = re.sub(r"n't\b", " not", text, flags=re.I)
    text = re.sub(r"\bdo not\b|\bnever\b", "not", text, flags=re.I)
    text = re.sub(r"(?<=\w)[ \t]*=[ \t]*(?=\w)", "=", text)
    clauses: list[list[str]] = [[]]
    shouting = text.isupper() and len(text.split()) >= 4
    for raw in text.split():
        token = raw.lstrip("(\"'`[{").rstrip(")\"'`]}.,;:!?") or raw
        lower = token.lower()
        if (
            (shouting and token.isalpha())
            or _PLAIN.fullmatch(token)
            or lower in _FILLER | _CONDITION | _CORRECTIVE
        ):
            token = lower
        if token in _CONDITION and clauses[-1]:
            clauses.append([])
        if token not in _FILLER:
            clauses[-1].append(token)
        if raw.rstrip(")\"'`]}").endswith((".", ",", ";")) and clauses[-1]:
            clauses.append([])
    return [c for c in clauses if c], text


def _signature(row: object):
    """Return (key, words, assigned names) for a row, or None if unusable."""
    content = row.get("content") if isinstance(row, dict) else None
    if not isinstance(content, str) or not content.strip():
        return None
    if len(content) > _MAX_PARSED:
        canonical, words, subjects = content.strip(), frozenset(), frozenset()
    else:
        clauses, text = _parse(content)
        # "X before Y" and "Before Y, X" are one claim. Only a single
        # condition may move: with more, swapping could re-pair them.
        if len(clauses) == 2 and clauses[1][0] in _CONDITION and clauses[0][0] not in _CONDITION:
            clauses.reverse()
        canonical = "\n".join(" ".join(c) for c in clauses) or content.strip()
        words = frozenset(w for c in clauses for t in c for w in re.findall(r"\w+", t.lower()))
        subjects = frozenset((a or b).lower() for a, b in _SUBJECT.findall(text))
    key = hashlib.sha256(canonical.encode("utf-8", "surrogatepass")).digest()
    return key, words, subjects


def _revises(later: tuple, words: frozenset, subjects: frozenset) -> bool:
    """Whether a later note may have changed what an earlier one claimed."""
    other_words, other_subjects = later
    if subjects & other_subjects:
        return True
    shared = words & other_words
    if shared and len(shared) >= 0.5 * len(words | other_words):
        return True
    if not (other_words & _CORRECTIVE):
        return False
    # Identifiers were the original corrective signal; plain prose needs a
    # shared topic word that is not just instruction wording.
    return any("_" in w for w in shared) or bool(shared - _GENERIC - _CORRECTIVE - _CONDITION)


class Recent:
    """Bounded, thread-safe record of the notes recently given in one session."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._seen: OrderedDict[bytes, tuple] = OrderedDict()  # oldest first

    def repeated(self, row: dict) -> bool:
        """True if this claim was given and nothing since may have revised it.

        So going back to an earlier value after a different one is news.
        """
        signature = _signature(row)
        if signature is None:
            return False
        key, words, subjects = signature
        with self._lock:
            if key not in self._seen:
                return False
            for other, later in reversed(self._seen.items()):
                if other == key:
                    return True
                if _revises(later, words, subjects):
                    return False
        return False

    def remember(self, row: dict) -> None:
        """Record a note that was actually given."""
        signature = _signature(row)
        if signature is None:
            return
        key, words, subjects = signature
        with self._lock:
            self._seen[key] = (words, subjects)
            self._seen.move_to_end(key)
            while len(self._seen) > _KEPT:
                self._seen.popitem(last=False)

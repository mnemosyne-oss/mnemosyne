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
# Only extract an explicit subject, not vocabulary from the remedy.
_FOR_TOPIC = re.compile(
    r"^\s*for\s+(?:(?:a|an|the)\s+)?([\w.-]+(?:\s+[\w.-]+){0,5}?)(?=\s*[:,;]|\s+"
    r"(?:use|retry|run|set|check|try|switch|avoid|prefer|keep|enable|disable)\b)",
    re.I,
)
# A closing "for X" names a subject of at most three words. Each repetition is
# bounded and separated by whitespace, which keeps backtracking small.
_TRAILING_TOPIC = re.compile(
    r"\bfor\s+(?:the\s+)?"
    r"((?!for\b)[^\W\d]\w*(?:[.-]\w+)*(?:\s+(?!for\b)[^\W\d]\w*(?:[.-]\w+)*){0,2})"
    r"\s*(?:[.!]+\s*)?$",
    re.I,
)
# Durations such as "for five minutes" or "for an hour" are changed values, and
# phrases such as "for every request" are not clearly subjects.
_NOT_TOPIC_START = frozenset(
    "a an the this that these those every each all any some another next last "
    "one two three four five six seven eight nine ten eleven twelve fifteen "
    "twenty thirty forty fifty sixty ninety hundred few several couple half".split()
)
_NOT_TOPIC_WORD = frozenset(
    "ms millisecond milliseconds sec secs second seconds min mins minute minutes "
    "hr hrs hour hours day days week weeks month months year years moment while "
    "ever now instead only too also again and or but not no to of in on at by "
    "with from as than then when if before after unless until".split()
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


def _topic(text: str) -> str:
    """Return the explicit subject of a note, or "" if none is clear."""
    if match := _FOR_TOPIC.match(text):
        return " ".join(match[1].casefold().split())
    if match := _TRAILING_TOPIC.search(text):
        words = match[1].casefold().split()
        if words[0] not in _NOT_TOPIC_START and _NOT_TOPIC_WORD.isdisjoint(words):
            return " ".join(words)
    return ""


def _signature(row: object):
    """Return (key, words, assigned names, topic), or None if unusable."""
    content = row.get("content") if isinstance(row, dict) else None
    if not isinstance(content, str) or not content.strip():
        return None
    topic = ""
    if len(content) > _MAX_PARSED:
        canonical, words, subjects = content.strip(), frozenset(), frozenset()
    else:
        clauses, text = _parse(content)
        topic = _topic(text)
        # "X before Y" and "Before Y, X" are one claim. Only a single
        # condition may move: with more, swapping could re-pair them.
        if len(clauses) == 2 and clauses[1][0] in _CONDITION and clauses[0][0] not in _CONDITION:
            clauses.reverse()
        canonical = "\n".join(" ".join(c) for c in clauses) or content.strip()
        words = frozenset(w for c in clauses for t in c for w in re.findall(r"\w+", t.lower()))
        subjects = frozenset((a or b).lower() for a, b in _SUBJECT.findall(text))
    key = hashlib.sha256(canonical.encode("utf-8", "surrogatepass")).digest()
    return key, words, subjects, topic


def _revises(later: tuple, words: frozenset, subjects: frozenset, topic: str) -> bool:
    """Whether a later note may have changed what an earlier one claimed."""
    other_words, other_subjects, other_topic = later
    if subjects & other_subjects:
        return True
    if topic and other_topic and topic != other_topic:
        return False
    shared = words & other_words
    if shared and len(shared) >= 0.5 * len(words | other_words):
        return True
    if not (other_words & _CORRECTIVE):
        return False
    return any("_" in w for w in shared) or bool(topic and topic == other_topic)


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
        key, words, subjects, topic = signature
        with self._lock:
            if key not in self._seen:
                return False
            for other, later in reversed(self._seen.items()):
                if other == key:
                    return True
                if _revises(later, words, subjects, topic):
                    return False
        return False

    def remember(self, row: dict) -> None:
        """Record a note that was actually given."""
        signature = _signature(row)
        if signature is None:
            return
        key, words, subjects, topic = signature
        with self._lock:
            self._seen[key] = (words, subjects, topic)
            self._seen.move_to_end(key)
            while len(self._seen) > _KEPT:
                self._seen.popitem(last=False)

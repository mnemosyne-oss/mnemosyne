"""Turn a failed tool call into failure-oriented recall evidence.

The output holds only the already-sanitised summary (see ``failure_events``) and
constants from this module. ``status`` and ``error_type`` are matched, never
copied.
"""

from __future__ import annotations

import re

_MAX_SUMMARY = 300  # keeps the whole step within the watcher's step limit
_MAX_CLASSES = 3
_FAILED_STATUSES = frozenset({"error", "failed"})
_ERROR_FIELD = re.compile(r"(?:^|;)\s*error:\s*([^;]*)", re.IGNORECASE)
_EXIT_FIELD = re.compile(r"(?:^|;)\s*exit:\s*-?0*[1-9]", re.IGNORECASE)

# (class, error-type fragments, search terms). Labels match failure_events's. The
# first matching fragment wins per error type, so specific classes come first.
_CLASSES = (
    ("timeout", ("timeout", "timedout", "deadlineexceeded"), "deadline retry hang"),
    ("permission", ("permission", "accessdenied", "eacces"), "access denied privileges"),
    (
        "authentication",
        ("authentication", "autherror", "unauthori", "forbidden"),
        "credentials login",
    ),
    (
        "missing dependency",
        ("modulenotfound", "importerror", "commandnotfound"),
        "install import environment",
    ),
    ("not found", ("notfound", "enoent"), "missing path"),
    ("connection", ("connection", "network", "econn"), "refused reset endpoint"),
    ("rate limit", ("ratelimit", "toomanyrequests"), "throttle backoff"),
    ("database lock", ("databaselock", "databaseislocked", "deadlock"), "concurrency transaction"),
    ("syntax", ("syntax", "indentation", "parseerror"), "parse invalid"),
    ("type", ("typeerror", "typemismatch"), "mismatch signature"),
    ("assertion", ("assertion", "testfail"), "test regression"),
    ("disk space", ("nospace", "enospc", "diskfull"), "cleanup quota"),
    ("memory exhaustion", ("memoryerror", "outofmemory"), "limit leak"),
    ("merge conflict", ("mergeconflict",), "git rebase resolve"),
    ("invalid input", ("validation", "valueerror", "invalidargument"), "arguments schema"),
)


def _from_type(error_type: object) -> str:
    """Map a host-supplied error type onto a known class, or ``""``."""
    if isinstance(error_type, BaseException):
        error_type = type(error_type)
    if isinstance(error_type, type):
        error_type = error_type.__name__
    if not isinstance(error_type, str):
        return ""
    key = re.sub(r"[^a-z]", "", error_type[:200].lower())
    return next(
        (label for label, fragments, _ in _CLASSES if any(f in key for f in fragments)),
        "",
    )


def failure_step(status: object, error_type: object, summary: str) -> str:
    """Return a search-ready step for a failed call, otherwise ``""``."""
    summary = summary.strip() if isinstance(summary, str) else ""
    field = _ERROR_FIELD.search(summary)
    failed_status = isinstance(status, str) and status.strip().lower() in _FAILED_STATUSES
    if not (failed_status or field or _EXIT_FIELD.search(summary)):
        return ""

    reported = {part.strip().lower() for part in field.group(1).split(",")} if field else set()
    reported.add(_from_type(error_type))
    matched = [(label, terms) for label, _, terms in _CLASSES if label in reported]
    matched = matched[:_MAX_CLASSES]

    parts = [summary[:_MAX_SUMMARY]] if summary else []
    if matched:
        parts.append("failure: " + ", ".join(label for label, _ in matched))
    hints = " ".join(terms for _, terms in matched)
    parts.append(f"{hints} failure cause fix workaround".lstrip())
    return "; ".join(parts)

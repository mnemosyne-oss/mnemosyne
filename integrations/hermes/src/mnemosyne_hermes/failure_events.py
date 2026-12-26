"""Reduce a tool event to safe category evidence for failure recall.

Every word in the output is a constant from this module (plus a small nonzero
exit code). Arguments and results are only matched against those constants, so
paths, commands, URLs, output text and secrets cannot be echoed.
"""

from __future__ import annotations

import json
import re

_SCAN = 4000
_JSON_LIMIT = 200_000
_MAX_TOPICS = 8
# A JSON object spelling none of these (and no \u escape) cannot report failure.
_OUTCOME_MARKERS = (
    '"error"',
    '"success"',
    '"exit_code"',
    '"returncode"',
    "\\u",
    "Traceback (most recent",
)

_ACTIVITY = {
    name: label
    for label, names in {
        "read": "read read_file view_file",
        "edit": "edit edit_file write write_file patch apply_patch",
        "search": "search search_files grep glob",
        "command": "terminal bash shell powershell process run_command",
        "code": "execute_code",
        "web": "web_search web_extract web_fetch browser_navigate",
        "delegate": "delegate_task",
    }.items()
    for name in names.split()
}

_PATH_KEYS = ("path", "file_path", "filepath", "filename", "file")

_TOPICS = frozenset(
    """adapter alert api app archive audit auth backend backup batch benchmark
    billing bootstrap bridge budget build bundle cache calendar canonical
    certificate channel chart checkout cleanup cli client cluster compat
    compiler compose compression config connection consolidation container
    context contract cron dashboard database dedup delivery dependency deploy
    deployment diagnostics dockerfile document download email embedding
    encoding encryption engine episodic event export extraction feature fetch
    filter fixture format frontend gate gateway graph handler health hermes
    history hook hygiene identity import index ingest init input install
    installer integration inventory invoice job kernel latency layout ledger
    license lifecycle limiter loader locale lock logging login loop makefile
    manifest memory merge message metrics middleware migration mnemosyne mock
    model monitor network notification oauth onboarding order ordering output
    package parser patch path payment permission persona pipeline platform
    plugin policy pool prefetch pricing privacy profile prompt provider proxy
    publish queue rank ranking rate recall receiver refresh registry release
    relevance render replay report repository request response restore retention
    retry review rollback route router routing runner runtime sandbox scheduler
    schema scoring search security sender serializer server service session
    settings setup sharing shutdown signal snapshot socket source sqlite
    storage store stream subscription summary sync task telemetry temporal
    template tenant test thread ticket timeout timezone token tool trace
    tracking transaction transform translation trigger type ui update upgrade
    upload user validation vector veracity version view watcher webhook worker
    workflow workspace wrapper""".split()
)

_LANGUAGES = {
    "py": "python",
    "js": "javascript",
    "jsx": "javascript",
    "mjs": "javascript",
    "ts": "typescript",
    "tsx": "typescript",
    "rs": "rust",
    "go": "golang",
    "java": "java",
    "kt": "kotlin",
    "rb": "ruby",
    "php": "php",
    "cs": "csharp",
    "c": "c",
    "h": "c",
    "cpp": "cpp",
    "hpp": "cpp",
    "swift": "swift",
    "sh": "shell",
    "ps1": "powershell",
    "sql": "sql",
    "html": "html",
    "css": "css",
    "md": "markdown",
    "json": "json",
    "yaml": "yaml",
    "yml": "yaml",
    "toml": "toml",
}

_PROGRAMS = {
    name: name
    for name in (
        "pytest git npm pnpm yarn node python pip uv cargo go make docker "
        "kubectl terraform ruff mypy eslint tsc jest vitest gradle mvn sqlite3"
    ).split()
}
_PROGRAMS.update({"python3": "python", "py": "python"})

_ERRORS = tuple(
    (label, re.compile(pattern, re.IGNORECASE))
    for label, pattern in (
        ("timeout", r"timed?[ _-]?out|TimeoutError|deadline exceeded"),
        ("permission", r"permission denied|PermissionError|access is denied|EACCES"),
        ("authentication", r"unauthori[sz]ed|authentication failed|forbidden|\b40[13]\b"),
        (
            "missing dependency",
            r"ModuleNotFoundError|ImportError|cannot find module|command not found",
        ),
        ("not found", r"no such file|FileNotFoundError|ENOENT|\bnot found\b|\b404\b"),
        (
            "connection",
            r"connection (?:refused|reset|error)|ConnectionError|ECONNREFUSED|ECONNRESET",
        ),
        ("rate limit", r"rate[ _-]?limit|too many requests|\b429\b"),
        ("database lock", r"database is locked|deadlock"),
        ("syntax", r"SyntaxError|IndentationError|parse error"),
        ("type", r"TypeError|type mismatch"),
        ("assertion", r"AssertionError|\b\d+ failed\b|tests? failed"),
        ("disk space", r"no space left|ENOSPC"),
        ("memory exhaustion", r"MemoryError|out of memory"),
        ("merge conflict", r"merge conflict|CONFLICT \("),
    )
)


def _clip(value: object) -> str:
    """Head and tail of a string; other objects are never stringified."""
    if not isinstance(value, str):
        return ""
    if len(value) <= 2 * _SCAN:
        return value
    return value[:_SCAN] + "\n" + value[-_SCAN:]


def _path_evidence(args: dict) -> tuple[list[str], str]:
    topics: list[str] = []
    language = ""
    for key in _PATH_KEYS:
        value = args.get(key)
        if not isinstance(value, str) or "://" in value:
            continue
        name = re.split(r"[\\/]", value[-512:])[-1]
        stem, dot, suffix = name.rpartition(".")
        if not dot:
            stem, suffix = name, ""
        language = language or _LANGUAGES.get(suffix.lower(), "")
        # Split snake, kebab, dotted and camel case into plain words.
        for word in re.findall(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+", stem):
            word = word.lower()
            if word not in _TOPICS and word.endswith("s"):
                word = word[:-1]
            if word in _TOPICS and word not in topics:
                topics.append(word)
    return topics[:_MAX_TOPICS], language


def _program(args: dict) -> str:
    command = args.get("command")
    if not isinstance(command, str):
        return ""
    words = command[:256].split()
    if words[1:3] and words[1] == "-m" and _PROGRAMS.get(words[0]) == "python":
        words = words[2:]
    return _PROGRAMS.get(words[0], "") if words else ""


def _outcome(result: object) -> tuple[list[str], int, bool]:
    """Return error categories, nonzero exit code and whether the call failed."""
    if isinstance(result, str) and len(result) <= _JSON_LIMIT and result.lstrip().startswith("{"):
        if not any(marker in result for marker in _OUTCOME_MARKERS):
            return [], 0, False  # same answer as parsing, without building the object
        try:
            result = json.loads(result)
        except (ValueError, RecursionError):
            pass

    code = 0
    failed = False
    text = ""
    if isinstance(result, dict):
        raw = result.get("exit_code", result.get("returncode"))
        if type(raw) is int and raw != 0:
            failed = True
            code = raw if -255 <= raw <= 255 else 0
        error = result.get("error")
        failed = failed or bool(error) or result.get("success") is False
        if failed:
            keys = ("error", "stderr", "output", "message")
            text = "\n".join(_clip(result.get(key)) for key in keys)
    elif isinstance(result, BaseException):
        failed = True
        text = type(result).__name__
    elif isinstance(result, str):
        # Successful file contents often mention errors, so require a marker.
        head = result.lstrip()[:200].lower()
        if head.startswith(("error", "traceback")) or "Traceback (most recent" in _clip(result):
            failed = True
            text = _clip(result)

    errors = [label for label, pattern in _ERRORS if pattern.search(text)][:3]
    return errors, code, failed


def summarize(tool: str, args: dict, result: object) -> str:
    """Summarize one tool event, or return "" when it carries no safe evidence."""
    name = tool.lower() if isinstance(tool, str) else ""
    # Memory tool traffic would feed recall its own output.
    if name.startswith(("mnemosyne", "memory")):
        return ""
    args = args if isinstance(args, dict) else {}
    activity = _ACTIVITY.get(name, "")

    topics, language = _path_evidence(args) if activity else ([], "")
    program = _program(args) if activity == "command" else ""
    errors, code, failed = _outcome(result)

    words = ([program] if program else []) + topics + ([language] if language else [])
    if not words and not failed:
        return ""
    label = activity or "tool"
    parts = [f"{label}: {' '.join(words)}" if words else label]
    if failed:
        parts.append(f"error: {', '.join(errors) or 'unspecified'}")
    if code:
        parts.append(f"exit: {code}")
    return "; ".join(parts)

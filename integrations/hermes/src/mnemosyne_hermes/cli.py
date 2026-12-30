"""CLI commands for Mnemosyne memory provider.

Available via: hermes mnemosyne <subcommand>
"""

from __future__ import annotations

import sys

# File-loaded entry points cannot rely on a parent package guard.
if sys.platform in {"android", "emscripten"} or (
    sys.platform == "linux" and hasattr(sys, "getandroidapilevel")
):
    _platform_label = "android" if sys.platform == "linux" else sys.platform
    raise RuntimeError(
        f"Mnemosyne native Hermes integration is unsupported on {_platform_label}; "
        "no provider or tools were activated."
    )

import argparse
import hashlib
import importlib
import importlib.metadata
import json
import os
import sqlite3
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

_VERACITY_ALLOWED = frozenset({"stated", "inferred", "tool", "imported", "unknown"})
_KNOWN_PAYLOAD_KEYS = frozenset({
    "tool",
    "action",
    "index",
    "content",
    "importance",
    "source",
    "scope",
    "valid_until",
    "extract_entities",
    "extract",
    "metadata",
    "veracity",
    "memory_id",
    "replacement_id",
})

_BANK_HELP = (
    "Mnemosyne bank to operate on. Defaults to the active Hermes profile's bank "
    "when profile_isolation is enabled, otherwise the shared default bank."
)

# Persistent table columns read unconditionally by Mnemosyne's JSON exporter:
# Mnemosyne.export_to_file(), BeamMemory.export_to_dict(), and the TripleStore,
# AnnotationStore, and CanonicalStore export_all() methods. Checking this
# contract through SQLite's read-only URI gives selected banks a fail-closed
# boundary before constructing Beam/Mnemosyne (whose schema setup is intentionally
# write-capable). It deliberately excludes optional sync and vector storage.
_EXPORT_REQUIRED_COLUMNS = {
    "working_memory": frozenset({
        "id", "content", "source", "timestamp", "session_id", "importance",
        "metadata_json", "valid_until", "superseded_by", "scope", "recall_count",
        "last_recalled", "created_at", "veracity", "consolidated_at",
        "consolidation_claimed_at",
    }),
    "episodic_memory": frozenset({
        "id", "content", "source", "timestamp", "session_id", "importance",
        "metadata_json", "summary_of", "valid_until", "superseded_by", "scope",
        "recall_count", "last_recalled", "created_at",
    }),
    "scratchpad": frozenset({"id", "content", "session_id", "created_at", "updated_at"}),
    "consolidation_log": frozenset({
        "id", "session_id", "items_consolidated", "summary_preview", "created_at",
    }),
    "memories": frozenset({
        "id", "content", "source", "timestamp", "session_id", "importance",
        "metadata_json", "created_at",
    }),
    "memory_embeddings": frozenset({"memory_id", "embedding_json", "model", "created_at"}),
    "triples": frozenset({
        "id", "subject", "predicate", "object", "valid_from", "valid_until",
        "source", "confidence", "created_at",
    }),
    "annotations": frozenset({
        "id", "memory_id", "kind", "value", "source", "confidence", "created_at",
    }),
    "canonical_facts": frozenset({
        "id", "owner_id", "category", "name", "body", "source", "confidence",
        "version", "valid_from", "valid_until", "created_at",
    }),
}
_EXPORT_REQUIRED_TABLES = frozenset(_EXPORT_REQUIRED_COLUMNS)
# Distinct from ``None``: ``None`` is the valid shared/default-bank selection.
_BANK_RESOLUTION_FAILED = object()


def _safe_completeness_label(value: object, fallback: str) -> str:
    """Return a bounded terminal-safe manifest label, never raw import text."""
    if not isinstance(value, str):
        return fallback
    label = "".join(
        char for char in value if char.isascii() and (char.isalnum() or char in "_.-")
    )[:80]
    return label or fallback


def _completeness_details(result: object) -> str:
    """Format bounded, terminal-safe portable-export omission details."""
    if not isinstance(result, dict):
        return ""
    details = []
    omitted = result.get("omitted_surfaces", [])
    if isinstance(omitted, list):
        for surface in omitted[:20]:
            if not isinstance(surface, dict):
                continue
            table = _safe_completeness_label(surface.get("table"), "omitted-surface")
            row_count = surface.get("row_count")
            if isinstance(row_count, int) and not isinstance(row_count, bool) and row_count >= 0:
                details.append(f"{table} ({row_count})")
            else:
                details.append(table)
    partial = result.get("partial_surfaces", [])
    if isinstance(partial, list):
        for surface in partial[:20]:
            if not isinstance(surface, dict):
                continue
            section = _safe_completeness_label(surface.get("section"), "partial-surface")
            fields = surface.get("omitted_fields", [])
            field_names = []
            if isinstance(fields, list):
                for field in fields[:20]:
                    if isinstance(field, dict):
                        field_name = _safe_completeness_label(field.get("field"), "field")
                        affected_rows = field.get("affected_rows")
                        if (
                            isinstance(affected_rows, int)
                            and not isinstance(affected_rows, bool)
                            and affected_rows >= 0
                        ):
                            field_names.append(f"{field_name} ({affected_rows})")
                        else:
                            field_names.append(field_name)
            details.append(
                f"{section} missing {', '.join(field_names)}" if field_names else section
            )
    return "; ".join(details)


def _print_completeness_warning(result: object, *, imported: bool) -> None:
    """Print portable export completeness state without echoing unsafe manifest text."""
    if not isinstance(result, dict):
        return
    complete_key = "restore_complete" if imported else "complete"
    complete = result.get(complete_key)
    if complete is False:
        details = _completeness_details(result)
        if imported:
            omitted = result.get("omitted_surfaces", [])
            partial = result.get("partial_surfaces", [])
            omitted_count = len(omitted) if isinstance(omitted, list) else 0
            partial_count = len(partial) if isinstance(partial, list) else 0
            warning = (
                "  WARNING: imported supported data only; source export reported "
                f"{omitted_count} omitted and {partial_count} partial surface(s)"
            )
        else:
            warning = "  WARNING: portable export is partial"
        print(f"{warning}; {details}" if details else warning)
    elif imported and complete is None:
        print("  NOTE: source export predates completeness reporting")


def _export_schema_is_complete_read_only(db_path: Path) -> bool:
    """Check selected export tables and read columns without opening it writable."""
    db_uri = f"{db_path.resolve().as_uri()}?mode=ro"
    conn = sqlite3.connect(db_uri, uri=True)
    try:
        for table, required_columns in _EXPORT_REQUIRED_COLUMNS.items():
            # Table names are from the local fixed contract, not user input.
            columns = {row[1] for row in conn.execute(f'PRAGMA table_info("{table}")')}
            if not required_columns <= columns:
                return False
    finally:
        conn.close()
    return True


def _distribution_version(distribution: str) -> str:
    """Return an installed distribution version without importing package globals."""
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return "unavailable"


def register_cli(subparser):
    """Register CLI subcommands for ``hermes mnemosyne``."""
    mn_cmds = subparser.add_subparsers(
        dest="mnemosyne_cmd",
        description=(
            "With HERMES_HOME set, CLI uses HERMES_HOME/mnemosyne/data before "
            "MNEMOSYNE_DATA_DIR. Without HERMES_HOME, standalone Core resolution applies."
        ),
    )

    stats_cmd = mn_cmds.add_parser("stats", help="Show memory statistics")
    stats_cmd.add_argument("--global", "-g", action="store_true", help="Show global stats across all sessions")
    stats_cmd.add_argument("--bank", type=str, help=_BANK_HELP)

    sleep_cmd = mn_cmds.add_parser("sleep", help="Run consolidation cycle")
    sleep_cmd.add_argument("--all-sessions", action="store_true", help="Consolidate eligible old working memories across all sessions")
    sleep_cmd.add_argument("--dry-run", action="store_true", help="Report what would be consolidated without writing changes")
    sleep_cmd.add_argument("--bank", type=str, help=_BANK_HELP)
    mn_cmds.add_parser("version", help="Show Mnemosyne version")

    inspect_cmd = mn_cmds.add_parser("inspect", help="Search memories")
    inspect_cmd.add_argument("query", nargs="?", default="", help="Search query")
    inspect_cmd.add_argument("--limit", type=int, default=10, help="Max results")
    inspect_cmd.add_argument("--bank", type=str, help=_BANK_HELP)

    mn_cmds.add_parser("clear", help="Clear scratchpad")

    doctor_cmd = mn_cmds.add_parser("doctor", help="Run diagnostics and auto-fix missing dependencies")
    doctor_cmd.add_argument("--dry-run", action="store_true", help="Show what would be fixed without installing")
    doctor_cmd.add_argument("--no-fix", action="store_true", help="Diagnose only, do not fix")
    doctor_cmd.add_argument(
        "--bank", type=str,
        help="Mnemosyne bank to diagnose. Defaults to the active Hermes profile's bank when profile_isolation is enabled, otherwise the shared default bank.",
    )

    export_cmd = mn_cmds.add_parser("export", help="Export all memories to a JSON file")
    export_cmd.add_argument("--output", "-o", type=str, required=True, help="Output JSON file path")
    export_cmd.add_argument("--bank", type=str, help=_BANK_HELP)

    import_cmd = mn_cmds.add_parser("import", help="Import memories from a JSON file or another provider")
    import_cmd.add_argument("--input", "-i", type=str, help="Input JSON file path (for file imports)")
    import_cmd.add_argument("--file", type=str, help="Provider file input, e.g. Hindsight JSON export")
    import_cmd.add_argument("--force", action="store_true", help="Overwrite existing records (file import)")
    import_cmd.add_argument("--from", dest="from_provider", type=str, help="Provider to import from (e.g., 'mem0')")
    import_cmd.add_argument("--api-key", type=str, help="Provider API key (or set env var)")
    import_cmd.add_argument("--user-id", type=str, help="Filter by user ID (provider-specific)")
    import_cmd.add_argument("--agent-id", type=str, help="Filter by agent ID (provider-specific)")
    import_cmd.add_argument("--base-url", type=str, help="Provider base URL (for self-hosted)")
    import_cmd.add_argument("--bank", type=str, help="Provider memory bank, e.g. Hindsight bank")
    import_cmd.add_argument("--dry-run", action="store_true", help="Validate but don't import")
    import_cmd.add_argument("--session-id", type=str, help="Override session for imported memories")
    import_cmd.add_argument("--channel-id", type=str, help="Channel for imported memories")
    import_cmd.add_argument("--list-providers", action="store_true", help="List supported import providers")
    import_cmd.add_argument("--generate-script", action="store_true", help="Generate a migration script for the provider")
    import_cmd.add_argument("--agentic", action="store_true", help="Generate agent migration instructions (prompt to give your AI agent)")
    import_cmd.add_argument("--output-script", type=str, help="Save generated script to file")
    import_cmd.add_argument("--db-path", type=str, help="Holographic memory store path (default: ~/.hermes/memory_store.db)")
    import_cmd.add_argument("--min-trust", type=float, default=0.0, help="Minimum trust score threshold 0.0-1.0 (holographic only)")
    import_cmd.add_argument(
        "--include-assistant",
        action="store_true",
        help="Include assistant turns when importing from ChatGPT (default: user turns + saved memories only)",
    )

    pending_cmd = mn_cmds.add_parser("pending", help="List, apply, or discard pending memory writes")
    pending_cmd.add_argument(
        "--json", dest="pending_json", action="store_true", default=False,
        help="Output pending list as JSON",
    )
    pending_sub = pending_cmd.add_subparsers(dest="pending_action")
    pending_list = pending_sub.add_parser("list", help="List staged pending memory writes")
    pending_list.add_argument(
        "--json", dest="pending_json", action="store_true", default=argparse.SUPPRESS,
        help="Output pending list as JSON",
    )
    pending_apply = pending_sub.add_parser(
        "apply", help="Interactively approve and commit selected pending memory writes",
    )
    pending_apply.add_argument("pending_ids", nargs="*", help="Pending record ID(s) to apply")
    pending_apply.add_argument(
        "--all", dest="apply_all", action="store_true",
        help="Apply all staged Mnemosyne pending memory writes",
    )
    pending_apply.add_argument("--bank", type=str, help=_BANK_HELP)
    pending_discard = pending_sub.add_parser(
        "discard", help="Interactively discard selected pending memory writes",
    )
    pending_discard.add_argument("pending_ids", nargs="*", help="Pending record ID(s) to discard")
    pending_discard.add_argument(
        "--all", dest="discard_all", action="store_true",
        help="Discard all staged Mnemosyne pending memory writes",
    )

    subparser.set_defaults(func=mnemosyne_command)


def _profile_isolation_enabled(hermes_home: str) -> bool:
    """True when ``memory.mnemosyne.profile_isolation`` is set in config.yaml."""
    try:
        import yaml
        with open(os.path.join(hermes_home, "config.yaml")) as f:
            cfg = yaml.safe_load(f) or {}
        val = (cfg.get("memory", {}) or {}).get("mnemosyne", {}).get("profile_isolation", False)
    except Exception:
        return False
    if isinstance(val, str):
        return val.strip().lower() in ("true", "1", "yes", "on")
    return bool(val)


def _get_provider_module():
    """Return the mnemosyne_hermes module, tolerating standalone plugin loads."""
    if __package__:
        return importlib.import_module(__package__)
    return importlib.import_module("mnemosyne_hermes")


def _get_provider_class():
    """Return MnemosyneMemoryProvider, tolerating standalone plugin loads.

    Hermes may load plugin CLI modules directly from a file path using
    ``importlib.util.spec_from_file_location()``. In that context the module
    has no parent package, so relative imports raise ``ImportError``. Fall
    back to the absolute import — which works as long as the package is on
    ``sys.path`` (true for both pip installs and Hermes-managed plugin
    symlinks).
    """
    try:
        from . import MnemosyneMemoryProvider
    except ImportError:
        from mnemosyne_hermes import MnemosyneMemoryProvider
    return MnemosyneMemoryProvider


def _needs_visible_escape(ch: str) -> bool:
    """True for control, format, bidi, non-standard space, and tag characters."""
    cp = ord(ch)
    cat = unicodedata.category(ch)
    if cat in {"Cc", "Cf", "Cs", "Co", "Cn", "Zl", "Zp"}:
        return True
    if cat == "Zs" and ch != " ":
        return True
    return (0xFE00 <= cp <= 0xFE0F) or (0xE0000 <= cp <= 0xE0FFF)


def _escape_codepoint(ch: str) -> str:
    if ch == "\n":
        return "\\n"
    if ch == "\r":
        return "\\r"
    if ch == "\t":
        return "\\t"
    cp = ord(ch)
    if cp <= 0xFF:
        return f"\\x{cp:02x}"
    if cp <= 0xFFFF:
        return f"\\u{cp:04x}"
    return f"\\U{cp:08x}"


def _render_visible_text(value: object) -> str:
    """Render text losslessly with control/format/tag characters visibly escaped."""
    text = "" if value is None else str(value)
    out: list[str] = []
    for ch in text:
        if ch == "\\":
            out.append("\\\\")
        elif _needs_visible_escape(ch):
            out.append(_escape_codepoint(ch))
        else:
            out.append(ch)
    return "".join(out)


def _render_visible_json(value: object) -> str:
    """Render structured values as single-line JSON with invisible chars escaped."""
    dumped = json.dumps(value, ensure_ascii=False, sort_keys=True)
    return "".join(
        _escape_codepoint(ch) if _needs_visible_escape(ch) else ch
        for ch in dumped
    )


def _format_pending_timestamp(raw: object) -> str:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return ""
    try:
        return datetime.fromtimestamp(float(raw), tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ")
    except (OSError, OverflowError, ValueError):
        return ""


def _is_interactive_tty() -> bool:
    """True only when both stdin and stdout are attached to interactive TTYs."""
    return bool(
        sys.stdin is not None
        and sys.stdout is not None
        and hasattr(sys.stdin, "isatty")
        and hasattr(sys.stdout, "isatty")
        and sys.stdin.isatty()
        and sys.stdout.isatty()
    )


def _validate_pending_id(raw_pid: object, pending_dir: Path) -> tuple[str, Path | None, str | None]:
    if not isinstance(raw_pid, str) or not raw_pid.strip():
        return str(raw_pid), None, "invalid: empty"
    pid = raw_pid.strip()
    if not all(c.isalnum() and c.isascii() for c in pid):
        return pid, None, "invalid: non-alphanumeric"
    if len(pid) > 64:
        return pid, None, "invalid: too long"
    candidate = pending_dir / f"{pid}.json"
    if candidate.is_symlink():
        return pid, None, "invalid: symlink"
    resolved_dir = pending_dir.resolve()
    resolved = candidate.resolve()
    if str(resolved.parent) != str(resolved_dir):
        return pid, None, "invalid: path traversal"
    if not resolved.is_file():
        return pid, None, "not found"
    return pid, resolved, None


def _inspect_mnemosyne_pending_file(pid: str, path: Path) -> tuple[dict | None, str | None]:
    try:
        raw_bytes = path.read_bytes()
        sha256 = hashlib.sha256(raw_bytes).hexdigest()
        record = json.loads(raw_bytes.decode("utf-8"))
    except Exception:
        return None, "malformed json"
    if not isinstance(record, dict):
        return None, "malformed record"
    if record.get("id") != pid:
        return None, "id mismatch"
    if record.get("subsystem") != "memory" or record.get("provider") != "mnemosyne":
        return None, "foreign pending record"
    payload = record.get("payload")
    if not isinstance(payload, dict):
        return None, "malformed payload"
    raw_action = str(payload.get("action") or "remember")
    raw_content = payload.get("content")
    has_scope = "scope" in payload and payload.get("scope") is not None
    raw_scope = payload.get("scope") if has_scope else None
    raw_source = payload.get("source", "user")
    has_importance = payload.get("importance") is not None
    raw_importance = (
        payload.get("importance", 0.5)
        if raw_action == "remember"
        else payload.get("importance")
    )
    raw_veracity = payload.get("veracity")
    norm_veracity = str(raw_veracity).strip().lower() if raw_veracity is not None else ""
    effective_veracity = norm_veracity if norm_veracity in _VERACITY_ALLOWED else "unknown"
    raw_valid_until = payload.get("valid_until")
    extract = bool(payload.get("extract", False))
    extract_entities = bool(payload.get("extract_entities", False))
    raw_metadata = payload.get("metadata")
    raw_memory_id = str(payload.get("memory_id") or "").strip()
    raw_replacement_id = payload.get("replacement_id") or None
    raw_bank_scope = str(record.get("bank_scope") or "").strip()
    raw_session_scope = str(record.get("session_scope") or "").strip()
    raw_channel_scope = str(record.get("channel_scope") or "").strip()
    extra_payload = {
        k: v
        for k, v in payload.items()
        if k not in _KNOWN_PAYLOAD_KEYS and v is not None
    }
    raw_author_id = str(record.get("author_id") or "")
    raw_author_type = str(record.get("author_type") or "")
    raw_storage_path = str(record.get("storage_path") or "")
    created_at = record.get("created_at")
    summary_source = raw_content if raw_content is not None else record.get("summary")
    return {
        "id": pid,
        "sha256": sha256,
        "tool": _render_visible_text(record.get("tool") or payload.get("tool") or "mnemosyne_remember"),
        "raw_action": raw_action,
        "action": _render_visible_text(raw_action),
        "has_scope": has_scope,
        "raw_scope": raw_scope,
        "scope": _render_visible_text(raw_scope) if has_scope else "",
        "raw_source": raw_source,
        "source": _render_visible_text(raw_source),
        "has_importance": has_importance,
        "raw_importance": raw_importance,
        "importance": raw_importance,
        "raw_veracity": raw_veracity,
        "veracity": effective_veracity,
        "raw_valid_until": raw_valid_until,
        "valid_until": _render_visible_text(raw_valid_until) if raw_valid_until is not None else None,
        "extract": extract,
        "extract_entities": extract_entities,
        "raw_metadata": raw_metadata,
        "metadata": raw_metadata,
        "raw_content": raw_content,
        "content": _render_visible_text(raw_content) if raw_content is not None else None,
        "session_scope": _render_visible_text(raw_session_scope),
        "channel_scope": _render_visible_text(raw_channel_scope),
        "bank_scope": _render_visible_text(raw_bank_scope),
        "raw_bank_scope": raw_bank_scope,
        "author_id": _render_visible_text(raw_author_id),
        "author_type": _render_visible_text(raw_author_type),
        "storage_path": _render_visible_text(raw_storage_path),
        "raw_session_scope": raw_session_scope,
        "memory_id": _render_visible_text(raw_memory_id),
        "replacement_id": _render_visible_text(raw_replacement_id) if raw_replacement_id is not None else "",
        "raw_payload": payload,
        "extra_payload": extra_payload,
        "created_at": created_at if isinstance(created_at, (int, float)) and not isinstance(created_at, bool) else None,
        "summary": _render_visible_text(summary_source if summary_source is not None else ""),
        "path": path,
    }, None


def _scan_pending_directory(pending_dir: Path) -> tuple[list[dict], int]:
    """List valid Mnemosyne pending records without modifying files or DBs."""
    if not pending_dir.is_dir():
        return [], 0
    items: list[dict] = []
    malformed_count = 0
    for entry in sorted(pending_dir.glob("*.json")):
        if entry.name.startswith("."):
            continue
        pid = entry.stem
        _, resolved, err = _validate_pending_id(pid, pending_dir)
        if err is not None or resolved is None:
            malformed_count += 1
            continue
        item, inspect_err = _inspect_mnemosyne_pending_file(pid, resolved)
        if inspect_err == "foreign pending record":
            continue
        if inspect_err is not None or item is None:
            malformed_count += 1
            continue
        items.append(item)
    items.sort(key=lambda row: (row["created_at"] if row["created_at"] is not None else float("inf"), row["id"]))
    return items, malformed_count


def _format_pending_line(
    item: dict,
    *,
    effective_bank: str | None = None,
    default_scope: str = "session",
) -> str:
    if effective_bank is not None:
        if item["bank_scope"] and item["raw_bank_scope"] != effective_bank:
            bank_display = f"{_render_visible_text(effective_bank)} (recorded={item['bank_scope']})"
        else:
            bank_display = _render_visible_text(effective_bank)
    else:
        bank_display = item["bank_scope"] or "<unrecorded>"
    header_parts = [f"[{item['id']}]"]
    ts = _format_pending_timestamp(item.get("created_at"))
    if ts:
        header_parts.append(ts)
    header_parts.append(item["action"])
    header_parts.append(f"tool={item['tool']}")
    header_parts.append(f"bank={bank_display}")
    header_parts.append(f"session={item['session_scope'] or '<active>'}")
    if item["channel_scope"]:
        header_parts.append(f"channel={item['channel_scope']}")
    if item["author_id"] or item["author_type"]:
        kind = f" ({item['author_type']})" if item["author_type"] else ""
        header_parts.append(f"author={item['author_id'] or '<none>'}{kind}")
    lines = ["  " + " ".join(header_parts)]
    if item["storage_path"]:
        lines.append(f"    staged_database={item['storage_path']}")

    raw_action = item["raw_action"]
    if raw_action == "remember":
        scope_display = item["scope"] if item["has_scope"] else _render_visible_text(default_scope)
        raw_veracity = item["raw_veracity"]
        norm_veracity = str(raw_veracity).strip().lower() if raw_veracity is not None else ""
        if raw_veracity is None or not norm_veracity or norm_veracity in _VERACITY_ALLOWED:
            veracity_display = item["veracity"]
        else:
            veracity_display = f"{item['veracity']} (raw={_render_visible_text(raw_veracity)})"
        valid_until_display = item["valid_until"] if item["valid_until"] is not None else "none"
        importance_display = _render_visible_text(item["raw_importance"])
        lines.append(
            f"    scope={scope_display} source={item['source']} "
            f"importance={importance_display} veracity={veracity_display} "
            f"valid_until={valid_until_display} extract={item['extract']} "
            f"extract_entities={item['extract_entities']}"
        )
        metadata_display = (
            "none"
            if item["raw_metadata"] is None
            else _render_visible_json(item["raw_metadata"])
        )
        lines.append(f"    metadata: {metadata_display}")
        lines.append(f"    content: {_render_visible_text(item['raw_content'] or '')}")
    elif raw_action == "update":
        importance_display = (
            _render_visible_text(item["raw_importance"])
            if item["raw_importance"] is not None
            else "<unchanged>"
        )
        lines.append(f"    target={item['memory_id']} importance={importance_display}")
        content_display = (
            "<unchanged>"
            if item["raw_content"] is None
            else _render_visible_text(item["raw_content"])
        )
        lines.append(f"    content: {content_display}")
    elif raw_action == "forget":
        lines.append(f"    target={item['memory_id']}")
    elif raw_action == "invalidate":
        replacement_display = item["replacement_id"] or "none"
        lines.append(f"    target={item['memory_id']} replacement={replacement_display}")
    else:
        lines.append(f"    payload: {_render_visible_json(item['raw_payload'])}")

    if item["extra_payload"]:
        lines.append(f"    extra: {_render_visible_json(item['extra_payload'])}")
    return "\n".join(lines)


def _needs_stored_session(item: dict, default_scope: str) -> bool:
    """True when replaying without the staging session would do the wrong thing."""
    if item["raw_session_scope"]:
        return False
    if item["raw_action"] in ("forget", "invalidate"):
        return True
    if item["raw_action"] != "remember":
        return False
    # Mirror replay, which keeps an explicit null instead of the default.
    return item["raw_payload"].get("scope", default_scope) != "global"


def _parse_pending_ids(raw_ids: object) -> list[str]:
    values: list[str] = []
    if isinstance(raw_ids, str):
        raw_list = [raw_ids]
    elif isinstance(raw_ids, (list, tuple)):
        raw_list = list(raw_ids)
    else:
        return []
    seen: set[str] = set()
    for entry in raw_list:
        for part in str(entry).split(","):
            pid = part.strip()
            if not pid or pid in seen:
                continue
            seen.add(pid)
            values.append(pid)
    return values


def _pending_json_item(item: dict) -> dict:
    return {
        "id": item["id"],
        "sha256": item["sha256"],
        "tool": item["tool"],
        "action": item["action"],
        "scope": item["scope"],
        "source": item["source"],
        "importance": item["importance"],
        "veracity": item["veracity"],
        "raw_veracity": item["raw_veracity"],
        "valid_until": item["valid_until"],
        "extract": item["extract"],
        "extract_entities": item["extract_entities"],
        "metadata": item["metadata"],
        "content": item["content"],
        "summary": item["summary"],
        "session_scope": item["session_scope"],
        "channel_scope": item["channel_scope"],
        "bank_scope": item["bank_scope"],
        "author_id": item["author_id"],
        "author_type": item["author_type"],
        "storage_path": item["storage_path"],
        "memory_id": item["memory_id"],
        "replacement_id": item["replacement_id"],
        "created_at": item["created_at"],
    }


def _pending_init_hermes_home(pending_home: Path) -> str:
    env_home = os.environ.get("HERMES_HOME", "").strip()
    if env_home:
        return str(Path(env_home).expanduser())
    if "hermes_constants" in sys.modules:
        return str(pending_home.expanduser())
    try:
        import hermes_constants  # noqa: F401
        return str(pending_home.expanduser())
    except ModuleNotFoundError as exc:
        if exc.name == "hermes_constants":
            return ""
        raise


def _resolve_preview_default_scope(init_hermes_home: str) -> str:
    configured = None
    try:
        from mnemosyne.hermes_config import read_hermes_config_key

        configured = read_hermes_config_key(init_hermes_home or None, "default_scope")
    except Exception:
        configured = None
    if configured is None:
        try:
            from mnemosyne.core.config import get_config

            configured = get_config().get("default_scope")
        except Exception:
            configured = None
    if isinstance(configured, str):
        norm = configured.strip().lower()
        if norm in ("session", "global"):
            return norm
    return "session"


def _legacy_bank_target_is_ambiguous(pending_home: Path) -> bool:
    """True if a legacy pending record without ``bank_scope`` has an ambiguous bank."""
    cfg_path = pending_home / "config.yaml"
    if cfg_path.is_symlink() and not cfg_path.exists():
        return True
    if cfg_path.exists():
        try:
            text = cfg_path.read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            return True
        try:
            import yaml
        except ImportError:
            try:
                from mnemosyne.hermes_config import read_config_key_without_yaml

                iso = read_config_key_without_yaml(str(cfg_path), "profile_isolation")
            except Exception:
                return True
            if isinstance(iso, str):
                if iso.strip().lower() in ("true", "1", "yes", "on"):
                    return True
            elif bool(iso):
                return True
        else:
            try:
                cfg = yaml.safe_load(text)
            except Exception:
                return True
            if cfg is not None and not isinstance(cfg, dict):
                return True
            memory = (cfg or {}).get("memory")
            if memory is not None and not isinstance(memory, dict):
                return True
            mnemosyne_cfg = (memory or {}).get("mnemosyne")
            if mnemosyne_cfg is not None and not isinstance(mnemosyne_cfg, dict):
                return True
            iso = (mnemosyne_cfg or {}).get("profile_isolation", False)
            if isinstance(iso, str):
                if iso.strip().lower() in ("true", "1", "yes", "on"):
                    return True
            elif bool(iso):
                return True

    candidate_banks_dirs = [pending_home / "mnemosyne" / "data" / "banks"]
    env_data_dir = os.environ.get("MNEMOSYNE_DATA_DIR", "").strip()
    if env_data_dir:
        candidate_banks_dirs.append(Path(env_data_dir).expanduser() / "banks")
    for banks_dir in candidate_banks_dirs:
        try:
            if banks_dir.is_dir() and any(entry.is_dir() for entry in banks_dir.iterdir()):
                return True
        except OSError:
            return True
    return False


def _handle_pending_cli(args) -> int:
    provider_mod = _get_provider_module()
    pending_home = provider_mod._resolve_pending_hermes_home()
    pending_dir = pending_home / "pending" / "memory"
    action = getattr(args, "pending_action", None) or "list"
    init_hermes_home = _pending_init_hermes_home(pending_home)
    default_scope = _resolve_preview_default_scope(init_hermes_home)

    if action == "list":
        items, malformed_count = _scan_pending_directory(pending_dir)
        if bool(getattr(args, "pending_json", False)):
            print(json.dumps({
                "pending": [_pending_json_item(item) for item in items],
                "count": len(items),
                "malformed_count": malformed_count,
            }, indent=2))
            return 0
        if not items:
            print("No pending Mnemosyne memory writes.")
        else:
            print(f"Pending Mnemosyne memory writes ({len(items)}):")
            for item in items:
                print(_format_pending_line(item, default_scope=default_scope))
        if malformed_count > 0:
            print(f"Note: {malformed_count} malformed pending file(s) skipped.")
        return 0

    if action not in ("apply", "discard"):
        print("Usage: hermes mnemosyne pending {list|apply|discard}")
        return 1

    use_all = bool(getattr(args, "apply_all" if action == "apply" else "discard_all", False))
    requested_ids = _parse_pending_ids(getattr(args, "pending_ids", None))
    if use_all and requested_ids:
        print(f"Usage: hermes mnemosyne pending {action} (<id>... | --all)")
        return 1
    if not use_all and not requested_ids:
        print(f"Usage: hermes mnemosyne pending {action} (<id>... | --all)")
        return 1

    explicit_bank_target: str | None = None
    explicit_bank = getattr(args, "bank", None) if action == "apply" else None
    sanitize = provider_mod.MnemosyneMemoryProvider._sanitize_bank_name
    if action == "apply" and explicit_bank is not None and str(explicit_bank).strip():
        sanitized = sanitize(explicit_bank)
        if sanitized == "default" and str(explicit_bank).strip().lower() != "default":
            print("Bank resolution failed")
            return 1
        explicit_bank_target = sanitized

    if provider_mod._in_active_tool_call():
        print("Error: pending memory writes cannot be approved or discarded from inside an active agent turn.")
        return 1
    if not _is_interactive_tty():
        print("Error: approving or discarding pending memory writes requires an interactive terminal.")
        return 1

    candidate_items: list[dict] = []
    preflight_failed: list[dict] = []
    malformed_all_count = 0
    if use_all:
        candidate_items, malformed_all_count = _scan_pending_directory(pending_dir)
        if not candidate_items:
            if malformed_all_count > 0:
                print(
                    f"No valid pending Mnemosyne memory writes to {action}; "
                    f"{malformed_all_count} malformed pending file(s) skipped."
                )
                return 1
            print(f"No pending Mnemosyne memory writes to {action}.")
            return 0
    else:
        for raw_pid in requested_ids:
            pid, resolved, err = _validate_pending_id(raw_pid, pending_dir)
            if err is not None or resolved is None:
                preflight_failed.append({"id": _render_visible_text(pid), "error": err or "invalid"})
                continue
            item, inspect_err = _inspect_mnemosyne_pending_file(pid, resolved)
            if inspect_err is not None or item is None:
                preflight_failed.append({"id": pid, "error": inspect_err or "invalid"})
                continue
            candidate_items.append(item)

    valid_items: list[dict] = []
    if action == "apply":
        ambiguous_legacy: bool | None = None
        for item in candidate_items:
            if _needs_stored_session(item, default_scope):
                preflight_failed.append({
                    "id": item["id"],
                    "error": (
                        "no stored session, so it cannot be applied from the CLI. "
                        "It stays pending: check it, discard it, and repeat the "
                        "write in the intended session"
                    ),
                })
                continue
            if explicit_bank_target is not None:
                item["target_bank"] = explicit_bank_target
                valid_items.append(item)
            elif item["raw_bank_scope"] == "default":
                item["target_bank"] = "default"
                valid_items.append(item)
            elif item["raw_bank_scope"]:
                sanitized_recorded = sanitize(item["raw_bank_scope"])
                if sanitized_recorded != item["raw_bank_scope"] or sanitized_recorded == "default":
                    preflight_failed.append({
                        "id": item["id"],
                        "error": "invalid bank_scope in pending record; pass --bank <bank> explicitly",
                    })
                else:
                    item["target_bank"] = item["raw_bank_scope"]
                    valid_items.append(item)
            else:
                if ambiguous_legacy is None:
                    ambiguous_legacy = _legacy_bank_target_is_ambiguous(pending_home)
                if ambiguous_legacy:
                    preflight_failed.append({
                        "id": item["id"],
                        "error": "ambiguous target bank for legacy pending record; pass --bank <bank> explicitly",
                    })
                else:
                    item["target_bank"] = "default"
                    valid_items.append(item)
    else:
        valid_items = candidate_items

    if not valid_items:
        for failure in preflight_failed:
            print(f"Failed: {_render_visible_text(failure['id'])}: {_render_visible_text(failure['error'])}")
        return 1

    for failure in preflight_failed:
        print(f"Skipping {_render_visible_text(failure['id'])}: {_render_visible_text(failure['error'])}")
    if malformed_all_count > 0:
        print(f"Note: {malformed_all_count} malformed pending file(s) skipped.")
    verb = "Apply" if action == "apply" else "Discard"
    print(f"{verb} the following pending Mnemosyne memory write(s):")
    for item in valid_items:
        print(
            _format_pending_line(
                item,
                effective_bank=item.get("target_bank") if action == "apply" else None,
                default_scope=default_scope,
            )
        )
    prompt = (
        f"Apply {len(valid_items)} pending memory write(s)? [y/N]: "
        if action == "apply"
        else f"Discard {len(valid_items)} pending memory write(s)? This cannot be undone. [y/N]: "
    )
    try:
        confirm = input(prompt)
    except (EOFError, KeyboardInterrupt):
        print("Cancelled.")
        return 1
    if confirm.strip().lower() not in ("y", "yes"):
        print("Cancelled.")
        return 1

    if action == "discard":
        discarded = 0
        failed = list(preflight_failed)
        cleanup_failed: list[dict] = []
        for item in valid_items:
            pid = item["id"]
            record_path = item["path"]
            try:
                claim_path = provider_mod._claim_pending_record(record_path)
            except provider_mod.PendingClaimError as claim_exc:
                failed.append({"id": pid, "error": f"pending record not claimable: {claim_exc}"})
                continue
            if claim_path is None:
                failed.append({"id": pid, "error": "pending record already claimed"})
                continue
            try:
                raw_bytes = claim_path.read_bytes()
                if hashlib.sha256(raw_bytes).hexdigest() != item["sha256"]:
                    failed.append({"id": pid, "error": "pending record modified after preview"})
                    provider_mod._restore_pending_claim(claim_path, record_path)
                    continue
                record = json.loads(raw_bytes.decode("utf-8"))
                if record.get("id") != pid:
                    failed.append({"id": pid, "error": "id mismatch"})
                    provider_mod._restore_pending_claim(claim_path, record_path)
                    continue
                if record.get("subsystem") != "memory" or record.get("provider") != "mnemosyne":
                    failed.append({"id": pid, "error": "foreign pending record"})
                    provider_mod._restore_pending_claim(claim_path, record_path)
                    continue
                cleanup_error = provider_mod._cleanup_committed_pending_claim(claim_path)
                if cleanup_error is not None:
                    if claim_path.exists():
                        try:
                            provider_mod._restore_pending_claim(claim_path, record_path)
                        except FileExistsError as restore_exc:
                            cleanup_error = (
                                f"{cleanup_error}; pending claim retained as "
                                f"{claim_path.name}: {restore_exc}"
                            )
                        except Exception as restore_exc:
                            try:
                                if not record_path.exists():
                                    claim_path.rename(record_path)
                                else:
                                    raise restore_exc
                            except Exception as rename_exc:
                                cleanup_error = (
                                    f"{cleanup_error}; pending claim retained as "
                                    f"{claim_path.name}: {rename_exc}"
                                )
                    cleanup_failed.append({"id": pid, "error": cleanup_error})
                else:
                    discarded += 1
            except BaseException as exc:
                if not isinstance(exc, Exception):
                    provider_mod._release_interrupted_claim(
                        claim_path, record_path, False
                    )
                    raise
                if claim_path.exists():
                    try:
                        provider_mod._restore_pending_claim(claim_path, record_path)
                    except Exception as restore_exc:
                        exc = RuntimeError(f"{exc}; pending claim retained as {claim_path.name}: {restore_exc}")
                failed.append({"id": pid, "error": str(exc)})
        print(f"Discarded {discarded} pending memory write(s).")
        for failure in failed:
            print(f"Failed: {_render_visible_text(failure['id'])}: {_render_visible_text(failure['error'])}")
        for failure in cleanup_failed:
            print(f"Cleanup failed: {_render_visible_text(failure['id'])}: {_render_visible_text(failure['error'])}")
        return 0 if not failed and not cleanup_failed else 1

    expected_digests = {item["id"]: item["sha256"] for item in valid_items}
    groups: dict[str, list[str]] = {}
    for item in valid_items:
        groups.setdefault(item["target_bank"], []).append(item["id"])

    applied: list[dict] = []
    failed = list(preflight_failed)
    cleanup_failed: list[dict] = []
    from mnemosyne.core.filters import write_policy_operation

    for target_bank, group_pids in groups.items():
        provider = provider_mod.MnemosyneMemoryProvider()
        init_kwargs: dict = {
            "hermes_home": init_hermes_home,
            "agent_context": "primary",
            "skip_contexts": [],
            "read_only_contexts": [],
        }
        if target_bank == "default":
            init_kwargs["profile_isolation"] = False
        else:
            init_kwargs["profile_isolation"] = True
            init_kwargs["bank"] = target_bank
        try:
            provider.initialize("cli_pending", **init_kwargs)
            if provider._beam is None:
                reason = provider._init_error_reason()
                for pid in group_pids:
                    failed.append({"id": pid, "error": reason})
                continue
            with write_policy_operation(provider._resolve_effective_write_policy()):
                raw_result = provider._replay_pending_records(
                    group_pids,
                    source_tool="hermes_cli_pending",
                    _approval_token=provider_mod._HUMAN_CLI_APPROVAL_TOKEN,
                    pending_dir=pending_dir,
                    expected_digests=expected_digests,
                    allow_retarget=explicit_bank_target is not None,
                )
            result = json.loads(raw_result)
            applied.extend(result.get("applied") or [])
            failed.extend(result.get("failed") or [])
            cleanup_failed.extend(result.get("cleanup_failed") or [])
        except Exception as exc:
            err_text = f"{type(exc).__name__}: {exc}"
            for pid in group_pids:
                failed.append({"id": pid, "error": err_text})
        finally:
            provider.shutdown()

    print(f"Applied {len(applied)} pending memory write(s).")
    for entry in applied:
        entry_id = _render_visible_text(entry.get("id"))
        entry_action = _render_visible_text(entry.get("action"))
        entry_mid = _render_visible_text(entry.get("memory_id"))
        print(f"  [{entry_id}] {entry_action} -> {entry_mid}")
    for failure in failed:
        print(f"Failed: {_render_visible_text(failure.get('id'))}: {_render_visible_text(failure.get('error'))}")
    for failure in cleanup_failed:
        print(f"Cleanup failed: {_render_visible_text(failure.get('id'))}: {_render_visible_text(failure.get('error'))}")
    return 0 if not failed and not cleanup_failed else 1


def _resolve_cli_bank(args, cmd):
    """Resolve which Mnemosyne bank the CLI beam should bind to.

    Under ``profile_isolation`` the provider writes to a per-profile bank
    (``<data_dir>/banks/<profile>/mnemosyne.db``), but the CLI historically
    always bound to the default/legacy bank — so ``stats`` and friends reported
    empty state even when the profile bank held data. Resolve the same bank the
    provider would, so the CLI operates on what the agent actually wrote.

    Precedence:
      1. explicit ``--bank`` (ignored for ``import``, whose ``--bank`` names the
         *source* provider bank, not the Mnemosyne target)
      2. the active Hermes profile bank, when ``profile_isolation`` is enabled
         (mirrors the provider's HERMES_HOME-basename fallback)
      3. ``None`` -> default/legacy bank (unchanged behavior)

    Never raises: resolution failures use a private sentinel so named exports
    can fail closed rather than silently selecting the default bank.
    """
    try:
        MnemosyneMemoryProvider = _get_provider_class()
        sanitize = MnemosyneMemoryProvider._sanitize_bank_name

        if cmd != "import":
            explicit = getattr(args, "bank", None)
            if explicit:
                bank = sanitize(explicit)
                if (
                    cmd == "export"
                    and bank == "default"
                    and str(explicit).strip().lower() != "default"
                ):
                    return _BANK_RESOLUTION_FAILED
                if bank == "default":
                    return "default" if cmd == "export" else None
                return bank

        hermes_home = os.environ.get("HERMES_HOME", "")
        if not hermes_home or not _profile_isolation_enabled(hermes_home):
            return None
        basename = Path(hermes_home).name
        if not basename or basename.lower() in (".hermes", "hermes", "default", ""):
            return None
        bank = sanitize(basename)
        return bank if bank != "default" else None
    except Exception:
        return _BANK_RESOLUTION_FAILED if cmd == "export" else None


def _cli_data_dir() -> Path | None:
    """Select the provider's profile root without changing global environment."""
    home = os.environ.get("HERMES_HOME")
    return Path(home).expanduser().resolve() / "mnemosyne" / "data" if home else None


def _cli_db_path(data_dir: Path | None, bank: str | None) -> Path | None:
    if data_dir is None:
        return None
    return (
        data_dir / "banks" / bank / "mnemosyne.db"
        if bank and bank != "default" else data_dir / "mnemosyne.db"
    )


def _run_cli_diagnostics(bank: str | None, db_path: Path | None, data_dir: Path | None):
    """Preserve profile selection with Core versions predating explicit paths.

    Older Core accepts only ``bank``. Its environment resolver can be pinned in
    a separate process, not in this potentially multiplexed Hermes process.
    """
    from mnemosyne.diagnose import run_diagnostics
    import inspect
    if db_path is None or "db_path" in inspect.signature(run_diagnostics).parameters:
        return run_diagnostics(bank=bank, db_path=db_path) if db_path else run_diagnostics(bank=bank)

    import subprocess
    env = dict(os.environ, MNEMOSYNE_DATA_DIR=str(data_dir))
    script = (
        "import json, sys; from mnemosyne.diagnose import run_diagnostics; "
        "print(json.dumps(run_diagnostics(bank=sys.argv[1] or None)))"
    )
    try:
        child = subprocess.run(
            [sys.executable, "-c", script, bank or ""], env=env,
            capture_output=True, text=True, timeout=120, check=True,
        )
    except subprocess.CalledProcessError:
        # Exception strings include the entire command and may include child output.
        raise RuntimeError("legacy diagnostic subprocess exited unsuccessfully") from None
    except subprocess.TimeoutExpired:
        raise RuntimeError("legacy diagnostic subprocess timed out") from None
    try:
        result = json.loads(child.stdout)
        if not isinstance(result, dict):
            raise ValueError("not a diagnostic object")
        return result
    except (ValueError, TypeError):
        raise RuntimeError("legacy diagnostic subprocess returned invalid JSON") from None


def mnemosyne_command(args):
    """Dispatch ``hermes mnemosyne <subcommand>``."""
    cmd = getattr(args, "mnemosyne_cmd", None)
    if not cmd:
        print("Usage: hermes mnemosyne {stats|sleep|version|inspect|clear|doctor|export|import|pending}")
        return 1

    if cmd == "version":
        print(f"Mnemosyne {_distribution_version('mnemosyne-memory')}")
        print(f"Mnemosyne Hermes {_distribution_version('mnemosyne-hermes')}")
        return 0

    if cmd == "pending":
        return _handle_pending_cli(args)

    bank = _resolve_cli_bank(args, cmd)
    if cmd == "export" and bank is _BANK_RESOLUTION_FAILED:
        print("Bank resolution failed")
        return 1

    data_dir = _cli_data_dir()
    db_path = _cli_db_path(data_dir, bank)

    # Reject unknown named banks BEFORE touching the filesystem. Mnemosyne(bank=)
    # would otherwise lazily create an empty bank directory + DB on first access
    # (e.g. via the beam below), defeating the guard and silently writing junk.
    # Use the side-effect-free existence check so we do NOT create the parent
    # `banks/` directory either (BankManager.__init__ eagerly mkdirs it).
    # Both explicit `--bank` and profile-derived implicit banks are covered:
    # a missing implicit profile bank must also fail closed rather than let
    # `Mnemosyne(bank=...)` materialize an empty bank mid-diagnostic.
    if cmd == "doctor" and bank:
        try:
            from mnemosyne.core.banks import bank_exists_read_only
            exists = (
                bank_exists_read_only(bank, data_dir=data_dir)
                if data_dir is not None else bank_exists_read_only(bank)
            )
            if not exists:
                print(f"Bank not found: {bank}")
                return 1
        except ValueError:
            # Raised by _validate_bank_name for malformed bank names.
            print(f"Bank not found: {bank}")
            return 1
        except Exception as e:
            # Import, permission, or probe runtime failures must surface as a
            # clean error, never escape as a raw traceback.
            print(f"Bank validation failed: {e}")
            return 1

    if cmd == "export" and bank:
        try:
            from mnemosyne.core.banks import get_bank_db_path_read_only
            selected = (
                get_bank_db_path_read_only(bank, data_dir=data_dir)
                if data_dir is not None else get_bank_db_path_read_only(bank)
            )
            if not selected.is_file():
                print(f"Bank not found: {bank}")
                return 1
            if not _export_schema_is_complete_read_only(selected):
                print(f"Bank schema incomplete: {bank}")
                return 1
        except (FileNotFoundError, ValueError):
            # Named exports require an existing bank database before the beam
            # or output path can be initialized.
            print(f"Bank not found: {bank}")
            return 1
        except Exception:
            print("Bank validation failed")
            return 1

    # Register Hermes host LLM only after export validation. A rejected named
    # export must not alter host-level runtime state before it exits fail-closed.
    # Use a try/except fallback chain: the relative import works when loaded
    # as part of the mnemosyne_hermes package; the absolute import is needed
    # when this module is loaded standalone via importlib discovery.
    try:
        try:
            from .hermes_llm_adapter import register_hermes_host_llm
        except ImportError:
            from mnemosyne_hermes.hermes_llm_adapter import register_hermes_host_llm
        register_hermes_host_llm()
    except Exception:
        pass

    try:
        if bank:
            # Bank-aware beam (Mnemosyne routes the bank to its own SQLite DB),
            # mirroring how the provider builds its beam under profile_isolation.
            from mnemosyne.core.memory import Mnemosyne
            beam = Mnemosyne(session_id="hermes_default", bank=bank, db_path=db_path).beam
        else:
            from mnemosyne.core.beam import BeamMemory
            beam = BeamMemory(session_id="hermes_default", db_path=db_path)
    except Exception as e:
        print(f"Error: Mnemosyne not available: {e}")
        return 1

    if cmd == "stats":
        if getattr(args, "global", False):
            working = beam.get_global_working_stats()
        else:
            working = beam.get_working_stats()
        episodic = beam.get_episodic_stats()
        memoria = beam.get_memoria_stats()
        print(json.dumps({"working": working, "episodic": episodic, "memoria": memoria}, indent=2))

    elif cmd == "sleep":
        dry_run = bool(getattr(args, "dry_run", False))
        if getattr(args, "all_sessions", False):
            result = beam.sleep_all_sessions(dry_run=dry_run)
        else:
            result = beam.sleep(dry_run=dry_run)
        print(json.dumps(result, indent=2))

    elif cmd == "inspect":
        query = getattr(args, "query", "") or ""
        limit = getattr(args, "limit", 10)
        if not query:
            query = input("Search query: ")
        results = beam.recall(query, top_k=limit)
        print(f"Results for '{query}': {len(results)}")
        for i, r in enumerate(results, 1):
            content = r.get("content", "")[:120]
            imp = r.get("importance", 0.0)
            print(f"  {i}. [{imp:.2f}] {content}")

    elif cmd == "clear":
        confirm = input("Clear scratchpad? This cannot be undone. [y/N]: ")
        if confirm.lower() in ("y", "yes"):
            beam.scratchpad_clear()
            print("Scratchpad cleared.")
        else:
            print("Cancelled.")

    elif cmd == "doctor":
        dry_run = bool(getattr(args, "dry_run", False))
        no_fix = bool(getattr(args, "no_fix", False))
        # Unknown-bank guard now runs before the beam is built (see top of
        # mnemosyne_command), so bank is guaranteed to exist here.
        try:
            from mnemosyne.diagnose import auto_fix
            result = _run_cli_diagnostics(bank, db_path, data_dir)
            resolved_bank = bank or "default"
            print("\nMnemosyne Diagnostics")
            print("=" * 40)
            print(f"  resolved_bank: {resolved_bank}")
            if result.get("resolved_db"):
                print(f"  resolved_db: {result.get('resolved_db')}")
            print(f"  Checks passed: {result.get('checks_passed', 0)}/{result.get('checks_total', 0)}")
            if result.get("key_findings"):
                print("\n  Key findings:")
                for finding in result["key_findings"]:
                    print(f"    - {finding}")
            else:
                print("\n  No issues detected.")

            if not no_fix:
                print("\n--- Auto-fix ---")
                fix_result = auto_fix(result.get("entries", []), dry_run=dry_run)
                if fix_result["fixed"]:
                    for item in fix_result["fixed"]:
                        print(f"  ✅ {item}")
                if fix_result["failed"]:
                    for item in fix_result["failed"]:
                        print(f"  ❌ {item['label']}: {item['error']}")
                if not fix_result["fixed"] and not fix_result["failed"]:
                    print("  Nothing to fix - all dependencies are healthy.")
            print(f"\nFull log: {result.get('log_path', 'unknown')}")
        except Exception as e:
            print(f"Diagnostic failed: {e}")
            return 1

    elif cmd == "export":
        output_path = getattr(args, "output", None)
        if not output_path:
            print("Usage: hermes mnemosyne export --output <path>")
            return 1
        try:
            from mnemosyne.core.memory import Mnemosyne
            mem = Mnemosyne(session_id="hermes_default", bank=bank, db_path=db_path)
            result = mem.export_to_file(output_path)
            print(f"Exported {result['working_memory_count']} working, {result['episodic_memory_count']} episodic, {result['legacy_memories_count']} legacy, {result['triples_count']} triples to {output_path}")
            _print_completeness_warning(result, imported=False)
        except Exception as e:
            print(f"Export failed: {e}")
            return 1

    elif cmd == "import":
        # --list-providers
        if getattr(args, "list_providers", False):
            from mnemosyne.core.importers import PROVIDERS
            print("Supported import providers:")
            for name, info in PROVIDERS.items():
                print(f"  {name}: {info['description']}")
                print(f"         docs: {info['docs']}")
                print(f"         env key: {info['env_key']}")
                print(f"         pip: {info['pypi_package']}")
            return 0

        # --agentic: generate instructions for user's AI agent
        generate_script_flag = getattr(args, "generate_script", False)
        agentic_flag = getattr(args, "agentic", False)
        from_provider = getattr(args, "from_provider", None)
        output_script = getattr(args, "output_script", None)

        if agentic_flag and from_provider:
            from mnemosyne.core.importers.agentic import generate_agent_instructions
            instructions = generate_agent_instructions(from_provider)
            if output_script:
                Path(output_script).write_text(instructions)
                print(f"Agent instructions saved to {output_script}")
            else:
                print(instructions)
            return 0

        if generate_script_flag and from_provider:
            from mnemosyne.core.importers.agentic import generate_migration_script
            api_key = getattr(args, "api_key", None)
            user_id = getattr(args, "user_id", None)
            script = generate_migration_script(
                from_provider,
                api_key=api_key or "",
                user_id=user_id or "",
            )
            if output_script:
                Path(output_script).write_text(script)
                print(f"Migration script saved to {output_script}")
            else:
                print(script)
            return 0

        cross_provider = from_provider
        input_path = getattr(args, "input", None)
        dry_run = getattr(args, "dry_run", False)
        session_id = getattr(args, "session_id", None)
        channel_id = getattr(args, "channel_id", None)

        try:
            from mnemosyne.core.memory import Mnemosyne
            mem = Mnemosyne(session_id=session_id or "import_session",
                            channel_id=channel_id, bank=bank, db_path=db_path)
        except Exception as e:
            print(f"Error: Mnemosyne not available: {e}")
            return 1

        # Cross-provider import
        if cross_provider:
            api_key = getattr(args, "api_key", None)
            user_id = getattr(args, "user_id", None)
            agent_id = getattr(args, "agent_id", None)
            base_url = getattr(args, "base_url", None)

            def _print_import_result(result):
                print("\nImport complete:")
                print(f"  Total found: {result.total}")
                print(f"  Imported:    {result.imported}")
                print(f"  Skipped:     {result.skipped}")
                print(f"  Failed:      {result.failed}")
                if result.errors:
                    print("  Errors:")
                    for err in result.errors[:10]:
                        print(f"    - {err}")
                    if len(result.errors) > 10:
                        print(f"    ... and {len(result.errors) - 10} more")

            if cross_provider == "hindsight":
                file_path = getattr(args, "file", None) or input_path
                bank = getattr(args, "bank", None) or "hermes"
                if not file_path and not base_url:
                    print("Error: Hindsight import requires --file/--input or --base-url.")
                    return 1

                print("Importing from hindsight...")
                if dry_run:
                    print("  (dry-run mode: no memories will be written)")

                try:
                    from mnemosyne.core.importers import import_from_provider
                    import_kwargs = {
                        "file_path": file_path,
                        "base_url": base_url,
                        "bank": bank,
                        "dry_run": dry_run,
                        "session_id": session_id,
                        "channel_id": channel_id,
                    }
                    result = import_from_provider(
                        "hindsight", mem,
                        **import_kwargs,
                    )
                    _print_import_result(result)
                    return 0 if result.failed == 0 else 1
                except ValueError as e:
                    print(f"Error: {e}")
                    return 1
                except Exception as e:
                    print(f"Import failed: {e}")
                    return 1

            if cross_provider == "holographic":
                db_path = getattr(args, "db_path", None)
                min_trust = getattr(args, "min_trust", 0.0)

                print("Importing from holographic memory...")
                if dry_run:
                    print("  (dry-run mode: no memories will be written)")

                try:
                    from mnemosyne.core.importers import import_from_provider
                    import_kwargs = {
                        "db_path": db_path,
                        "min_trust": min_trust,
                        "dry_run": dry_run,
                        "session_id": session_id,
                        "channel_id": channel_id,
                    }
                    result = import_from_provider(
                        "holographic", mem,
                        **import_kwargs,
                    )
                    _print_import_result(result)
                    return 0 if result.failed == 0 else 1
                except ValueError as e:
                    print(f"Error: {e}")
                    return 1
                except Exception as e:
                    print(f"Import failed: {e}")
                    return 1

            if cross_provider == "chatgpt":
                file_path = getattr(args, "file", None) or input_path
                include_assistant = getattr(args, "include_assistant", False)
                if not file_path:
                    print("Error: ChatGPT import requires --file/--input pointing to a .zip export, directory, or conversations.json.")
                    return 1

                print("Importing from ChatGPT export...")
                if dry_run:
                    print("  (dry-run mode: no memories will be written)")

                try:
                    from mnemosyne.core.importers import import_from_provider
                    result = import_from_provider(
                        "chatgpt", mem,
                        file_path=file_path,
                        include_assistant=include_assistant,
                        dry_run=dry_run,
                        session_id=session_id,
                        channel_id=channel_id,
                    )
                    _print_import_result(result)
                    ok = result.failed == 0 and (result.imported > 0 or result.skipped > 0 or not result.errors)
                    return 0 if ok else 1
                except ValueError as e:
                    print(f"Error: {e}")
                    return 1
                except Exception as e:
                    print(f"Import failed: {e}")
                    return 1

            # Try env var fallback
            import os
            if not api_key:
                info = __import__("mnemosyne.core.importers", fromlist=["PROVIDERS"]).PROVIDERS
                pk = info.get(cross_provider, {}).get("env_key", "")
                if pk:
                    api_key = os.environ.get(pk)
            if not api_key:
                print(f"Error: --api-key required for {cross_provider} import. "
                      f"Or set the {cross_provider.upper()}_API_KEY env var.")
                return 1

            print(f"Importing from {cross_provider}...")
            if dry_run:
                print("  (dry-run mode: no memories will be written)")

            try:
                from mnemosyne.core.importers import import_from_provider
                result = import_from_provider(
                    cross_provider, mem,
                    api_key=api_key,
                    user_id=user_id,
                    agent_id=agent_id,
                    base_url=base_url,
                    dry_run=dry_run,
                    session_id=session_id,
                    channel_id=channel_id,
                )
                _print_import_result(result)
                return 0 if result.failed == 0 else 1
            except ValueError as e:
                print(f"Error: {e}")
                return 1
            except Exception as e:
                print(f"Import failed: {e}")
                return 1

        # File import
        force = getattr(args, "force", False)
        if not input_path:
            print("Usage: hermes mnemosyne import --input <path> [--force] [--dry-run]")
            print("       hermes mnemosyne import --from <provider> --api-key <key> [--dry-run]")
            print("       hermes mnemosyne import --list-providers")
            return 1
        try:
            stats = mem.import_from_file(input_path, force=force, dry_run=dry_run)
            beam_stats = stats.get("beam", {})
            legacy_stats = stats.get("legacy", {})
            triples_stats = stats.get("triples", {})
            print("Import complete:")
            print(f"  Working: +{beam_stats.get('working_memory', {}).get('inserted', 0)}")
            print(f"  Episodic: +{beam_stats.get('episodic_memory', {}).get('inserted', 0)}")
            print(f"  Legacy: +{legacy_stats.get('inserted', 0)}")
            print(f"  Triples: +{triples_stats.get('inserted', 0)}")
            _print_completeness_warning(stats, imported=True)
            if force:
                print(
                    "  (force mode: overwrites would be applied)"
                    if dry_run
                    else "  (force mode: overwrites applied)"
                )
            if dry_run:
                print("  (dry-run mode: no memories were written)")
        except Exception as e:
            print(f"Import failed: {e}")
            return 1

    return 0

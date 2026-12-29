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
import importlib
import importlib.metadata
import json
import os
import re
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

_BANK_HELP = (
    "Mnemosyne bank to operate on. Defaults to the active Hermes profile's bank "
    "when profile_isolation is enabled, otherwise the shared default bank."
)
_ANSI_ESCAPE_RE = re.compile(
    r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\)|[@-Z\\-_])"
)


def _guard_selected_site_packages_python_compatibility(selected_site_packages: Path) -> None:
    """Reject a selected virtualenv that targets another Python minor version."""
    selected_site_packages = selected_site_packages.resolve()
    # Standard POSIX layouts put pyvenv.cfg three levels above site-packages
    # (/venv/lib/pythonX/site-packages); Windows needs only two. Do not let
    # this early bootstrap probe inspect arbitrary filesystem ancestors.
    for candidate in (selected_site_packages, *selected_site_packages.parents[:3]):
        config_path = candidate / "pyvenv.cfg"
        if not config_path.exists():
            continue
        selected_version: tuple[int, int] | None = None
        try:
            config_text = config_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            config_text = ""
        for line in config_text.splitlines():
            name, separator, value = line.partition("=")
            if separator and name.strip().lower() in {"version_info", "version"}:
                match = re.search(r"(?<!\d)(\d+)\.(\d+)(?!\d)", value)
                if match:
                    selected_version = (int(match.group(1)), int(match.group(2)))
                    break
        runtime_version = sys.version_info[:2]
        if selected_version is None or selected_version != runtime_version:
            selected_text = (
                f"{selected_version[0]}.{selected_version[1]}"
                if selected_version is not None
                else "unknown"
            )
            raise RuntimeError(
                "Mnemosyne runtime Python compatibility error: "
                f"runtime Python {runtime_version[0]}.{runtime_version[1]}; "
                f"selected Mnemosyne environment Python {selected_text}. "
                "Recreate the Mnemosyne environment using Hermes' Python, "
                "then reinstall mnemosyne-hermes."
            )
        return


_mnemosyne_root = Path(__file__).resolve().parent.parent
# Standalone source-checkout CLI discovery uses the repository root here.
# Guard only the direct virtualenv site-packages target selected by the issue
# path, not arbitrary source-root ancestors.
if _mnemosyne_root.name == "site-packages":
    _guard_selected_site_packages_python_compatibility(_mnemosyne_root)
if str(_mnemosyne_root) not in sys.path:
    sys.path.insert(0, str(_mnemosyne_root))


def _distribution_version(distribution: str) -> str:
    """Return an installed distribution version without importing package globals."""
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return "unavailable"


def register_cli(subparser):
    """Register CLI subcommands for ``hermes mnemosyne``."""
    mn_cmds = subparser.add_subparsers(dest="mnemosyne_cmd")

    stats_cmd = mn_cmds.add_parser("stats", help="Show memory statistics")
    stats_cmd.add_argument("--global", "-g", action="store_true", help="Show global stats across all sessions")

    sleep_cmd = mn_cmds.add_parser("sleep", help="Run consolidation cycle")
    sleep_cmd.add_argument("--all-sessions", action="store_true", help="Consolidate eligible old working memories across all sessions")
    sleep_cmd.add_argument("--dry-run", action="store_true", help="Report what would be consolidated without writing changes")
    mn_cmds.add_parser("version", help="Show Mnemosyne version")

    inspect_cmd = mn_cmds.add_parser("inspect", help="Search memories")
    inspect_cmd.add_argument("query", nargs="?", default="", help="Search query")
    inspect_cmd.add_argument("--limit", type=int, default=10, help="Max results")

    mn_cmds.add_parser("clear", help="Clear scratchpad")

    doctor_cmd = mn_cmds.add_parser("doctor", help="Run diagnostics and auto-fix missing dependencies")
    doctor_cmd.add_argument("--dry-run", action="store_true", help="Show what would be fixed without installing")
    doctor_cmd.add_argument("--no-fix", action="store_true", help="Diagnose only, do not fix")

    export_cmd = mn_cmds.add_parser("export", help="Export all memories to a JSON file")
    export_cmd.add_argument("--output", "-o", type=str, required=True, help="Output JSON file path")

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


def _get_provider_module():
    """Return the hermes_memory_provider module, tolerating standalone plugin loads."""
    if __package__:
        return importlib.import_module(__package__)
    return importlib.import_module("hermes_memory_provider")


def _sanitize_terminal_text(value: object, *, max_len: int = 120) -> str:
    """Strip ANSI escapes and control/bidi characters from staged display text."""
    text = _ANSI_ESCAPE_RE.sub("", str(value or ""))
    text = text.replace("\r", " ").replace("\n", " ").replace("\t", " ")
    text = "".join(ch for ch in text if unicodedata.category(ch) not in {"Cc", "Cf"})
    text = " ".join(text.split())
    if max_len > 3 and len(text) > max_len:
        return text[: max_len - 3] + "..."
    return text[:max_len]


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
        record = json.loads(path.read_text(encoding="utf-8"))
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
    raw_summary = payload.get("content")
    if raw_summary is None:
        raw_summary = record.get("summary")
    raw_bank_scope = str(record.get("bank_scope") or "").strip()
    created_at = record.get("created_at")
    return {
        "id": pid,
        "tool": _sanitize_terminal_text(record.get("tool") or payload.get("tool") or "mnemosyne_remember", max_len=64),
        "action": _sanitize_terminal_text(payload.get("action") or "remember", max_len=32),
        "scope": _sanitize_terminal_text(payload.get("scope") or "", max_len=32),
        "session_scope": _sanitize_terminal_text(record.get("session_scope") or "", max_len=80),
        "channel_scope": _sanitize_terminal_text(record.get("channel_scope") or "", max_len=80),
        "bank_scope": _sanitize_terminal_text(raw_bank_scope, max_len=64),
        "raw_bank_scope": raw_bank_scope,
        "memory_id": _sanitize_terminal_text(payload.get("memory_id") or "", max_len=80),
        "replacement_id": _sanitize_terminal_text(payload.get("replacement_id") or "", max_len=80),
        "created_at": created_at if isinstance(created_at, (int, float)) and not isinstance(created_at, bool) else None,
        "summary": _sanitize_terminal_text(raw_summary, max_len=120),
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


def _format_pending_line(item: dict) -> str:
    parts = [f"[{item['id']}]"]
    ts = _format_pending_timestamp(item.get("created_at"))
    if ts:
        parts.append(ts)
    parts.append(item["action"])
    if item["scope"]:
        parts.append(f"scope={item['scope']}")
    if item["memory_id"]:
        parts.append(f"target={item['memory_id']}")
    if item["replacement_id"]:
        parts.append(f"replacement={item['replacement_id']}")
    if item["bank_scope"]:
        parts.append(f"bank={item['bank_scope']}")
    if item["session_scope"]:
        parts.append(f"session={item['session_scope']}")
    line = "  " + " ".join(parts)
    if item["summary"]:
        line += f": {item['summary']}"
    return line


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
        "tool": item["tool"],
        "action": item["action"],
        "scope": item["scope"],
        "session_scope": item["session_scope"],
        "channel_scope": item["channel_scope"],
        "bank_scope": item["bank_scope"],
        "memory_id": item["memory_id"],
        "replacement_id": item["replacement_id"],
        "created_at": item["created_at"],
        "summary": item["summary"],
    }


def _pending_init_hermes_home(pending_home: Path) -> str:
    env_home = os.environ.get("HERMES_HOME", "")
    if env_home:
        return env_home
    if "hermes_constants" in sys.modules:
        return str(pending_home)
    try:
        import hermes_constants  # noqa: F401
        return str(pending_home)
    except ModuleNotFoundError as exc:
        if exc.name == "hermes_constants":
            return ""
        raise


def _handle_pending_cli(args) -> int:
    provider_mod = _get_provider_module()
    pending_home = provider_mod._resolve_pending_hermes_home()
    pending_dir = pending_home / "pending" / "memory"
    action = getattr(args, "pending_action", None) or "list"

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
                print(_format_pending_line(item))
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

    valid_items: list[dict] = []
    preflight_failed: list[dict] = []
    if use_all:
        valid_items, _malformed = _scan_pending_directory(pending_dir)
        if not valid_items:
            print(f"No pending Mnemosyne memory writes to {action}.")
            return 0
    else:
        for raw_pid in requested_ids:
            pid, resolved, err = _validate_pending_id(raw_pid, pending_dir)
            if err is not None or resolved is None:
                preflight_failed.append({"id": _sanitize_terminal_text(pid, max_len=64), "error": err or "invalid"})
                continue
            item, inspect_err = _inspect_mnemosyne_pending_file(pid, resolved)
            if inspect_err is not None or item is None:
                preflight_failed.append({"id": pid, "error": inspect_err or "invalid"})
                continue
            valid_items.append(item)
        if not valid_items:
            for failure in preflight_failed:
                print(f"Failed: {failure['id']}: {failure['error']}")
            return 1

    for failure in preflight_failed:
        print(f"Skipping {failure['id']}: {failure['error']}")
    verb = "Apply" if action == "apply" else "Discard"
    print(f"{verb} the following pending Mnemosyne memory write(s):")
    for item in valid_items:
        print(_format_pending_line(item))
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
                record = json.loads(claim_path.read_text(encoding="utf-8"))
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
                    cleanup_failed.append({"id": pid, "error": cleanup_error})
                else:
                    discarded += 1
            except Exception as exc:
                if claim_path.exists():
                    try:
                        provider_mod._restore_pending_claim(claim_path, record_path)
                    except Exception as restore_exc:
                        exc = RuntimeError(f"{exc}; pending claim retained as {claim_path.name}: {restore_exc}")
                failed.append({"id": pid, "error": str(exc)})
        print(f"Discarded {discarded} pending memory write(s).")
        for failure in failed:
            print(f"Failed: {failure['id']}: {_sanitize_terminal_text(failure['error'], max_len=200)}")
        for failure in cleanup_failed:
            print(f"Cleanup failed: {failure['id']}: {_sanitize_terminal_text(failure['error'], max_len=200)}")
        return 0 if not failed and not cleanup_failed else 1

    init_hermes_home = _pending_init_hermes_home(pending_home)
    groups: dict[str | None, list[str]] = {}
    for item in valid_items:
        if explicit_bank_target is not None:
            target_bank = explicit_bank_target
        else:
            raw_bank = item["raw_bank_scope"]
            target_bank = raw_bank if raw_bank and sanitize(raw_bank) == raw_bank and raw_bank != "default" else None
        groups.setdefault(target_bank, []).append(item["id"])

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
        elif target_bank is not None:
            init_kwargs["profile_isolation"] = True
            init_kwargs["agent_identity"] = target_bank
        provider.initialize("cli_pending", **init_kwargs)
        try:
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
                )
            result = json.loads(raw_result)
            applied.extend(result.get("applied") or [])
            failed.extend(result.get("failed") or [])
            cleanup_failed.extend(result.get("cleanup_failed") or [])
        finally:
            provider.shutdown()

    print(f"Applied {len(applied)} pending memory write(s).")
    for entry in applied:
        entry_id = _sanitize_terminal_text(entry.get("id"), max_len=64)
        entry_action = _sanitize_terminal_text(entry.get("action"), max_len=32)
        entry_mid = _sanitize_terminal_text(entry.get("memory_id"), max_len=80)
        print(f"  [{entry_id}] {entry_action} -> {entry_mid}")
    for failure in failed:
        print(f"Failed: {_sanitize_terminal_text(failure.get('id'), max_len=64)}: {_sanitize_terminal_text(failure.get('error'), max_len=200)}")
    for failure in cleanup_failed:
        print(f"Cleanup failed: {_sanitize_terminal_text(failure.get('id'), max_len=64)}: {_sanitize_terminal_text(failure.get('error'), max_len=200)}")
    return 0 if not failed and not cleanup_failed else 1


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

    # Register Hermes host LLM backend so sleep uses Hermes' provider.
    # Use a try/except fallback chain: the relative import works when loaded
    # as part of the hermes_memory_provider package; the absolute import is
    # needed when this module is loaded standalone (e.g. Hermes user-plugin
    # discovery via importlib.util.spec_from_file_location, which does not
    # set up the parent package — breaking relative imports silently).
    try:
        try:
            from .hermes_llm_adapter import register_hermes_host_llm
        except ImportError:
            from hermes_memory_provider.hermes_llm_adapter import register_hermes_host_llm
        register_hermes_host_llm()
    except Exception:
        pass

    try:
        from mnemosyne.core.beam import BeamMemory
        beam = BeamMemory(session_id="hermes_default")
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
        try:
            from mnemosyne.diagnose import run_diagnostics, auto_fix
            result = run_diagnostics()
            print("\nMnemosyne Diagnostics")
            print("=" * 40)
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
            mem = Mnemosyne(session_id="hermes_default")
            result = mem.export_to_file(output_path)
            print(f"Exported {result['working_memory_count']} working, {result['episodic_memory_count']} episodic, {result['legacy_memories_count']} legacy, {result['triples_count']} triples to {output_path}")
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
                            channel_id=channel_id)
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

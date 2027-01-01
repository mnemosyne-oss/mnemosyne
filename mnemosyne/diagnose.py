"""
Mnemosyne Diagnostics
=====================
PII-safe debug logging for troubleshooting installation and runtime issues.

Logs to $HERMES_HOME/mnemosyne/logs/diagnose_YYYY-MM-DD_HHMMSS.jsonl,
or ~/.hermes/mnemosyne/logs when HERMES_HOME is unset.
Never includes memory content, user queries, or API keys.

Supports --fix mode: auto-installs missing dependencies.
"""

import importlib.metadata  # noqa: F401  (monkeypatched by tests; runtime_diagnostics calls .version)
import json
import os
import sqlite3
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from mnemosyne.runtime_diagnostics import (
    collect_runtime_diagnostics,
    resolve_python_executable,
)

def _default_log_dir() -> Path:
    """Resolve diagnostics beside the active Hermes home."""
    hermes_home = os.environ.get("HERMES_HOME")
    base = Path(hermes_home).expanduser() if hermes_home else Path.home() / ".hermes"
    return base / "mnemosyne" / "logs"


LOG_DIR = _default_log_dir()

# Map of missing dependency checks to pip install commands
FIX_MAP = {
    "fastembed": {
        "check": lambda e: e["check"] == "fastembed" and e["status"] == "MISSING",
        "install": ["pip", "install", "mnemosyne-memory[embeddings]"],
        "label": "fastembed (embeddings engine)",
    },
    "sqlite_vec": {
        "check": lambda e: e["check"] == "sqlite_vec" and e["status"] == "MISSING",
        "install": ["pip", "install", "sqlite-vec"],
        "label": "sqlite-vec (vector search)",
    },
    "numpy": {
        "check": lambda e: e["check"] == "numpy" and e["status"] == "MISSING",
        "install": ["pip", "install", "numpy"],
        "label": "numpy",
    },
    "huggingface_hub": {
        "check": lambda e: e["check"] == "huggingface_hub" and e["status"] == "MISSING",
        "install": ["pip", "install", "huggingface_hub"],
        "label": "huggingface_hub",
    },
}


def _ensure_log_dir():
    LOG_DIR.mkdir(parents=True, exist_ok=True)


def _log_path() -> Path:
    _ensure_log_dir()
    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    return LOG_DIR / f"diagnose_{ts}.jsonl"


def _safe_env(name: str) -> str:
    """Return env var presence indicator, never the value."""
    val = os.environ.get(name, "")
    return "set" if val else "unset"


def _memory_orphan_diagnostics(conn) -> dict[str, int]:
    """Return read-only memory reference integrity diagnostics."""
    foreign_keys_enabled = conn.execute("PRAGMA foreign_keys").fetchone()[0]
    tables = {
        row[0]
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()
    }
    live_id_tables = [
        table
        for table in ("working_memory", "memories", "episodic_memory")
        if table in tables
    ]
    live_ids = set()
    for table in live_id_tables:
        live_ids.update(
            row[0]
            for row in conn.execute(f"SELECT id FROM {table} WHERE id IS NOT NULL")
        )

    diagnostics = {
        "gists_total": 0,
        "gists_with_memory_id": 0,
        "gists_orphan_memory_id": 0,
        "memory_embeddings_total": 0,
        "memory_embeddings_orphan_memory_id": 0,
        "orphan_memory_id_overlap": 0,
    }

    orphan_gist_ids = set()
    if "gists" in tables:
        diagnostics["gists_total"] = int(
            conn.execute("SELECT COUNT(*) FROM gists").fetchone()[0]
        )
        gist_memory_ids = [
            row[0]
            for row in conn.execute(
                "SELECT memory_id FROM gists WHERE memory_id IS NOT NULL"
            )
        ]
        diagnostics["gists_with_memory_id"] = len(gist_memory_ids)
        orphan_gist_ids = {mid for mid in gist_memory_ids if mid not in live_ids}
        diagnostics["gists_orphan_memory_id"] = sum(
            1 for mid in gist_memory_ids if mid in orphan_gist_ids
        )

    orphan_embedding_ids = set()
    if "memory_embeddings" in tables:
        diagnostics["memory_embeddings_total"] = int(
            conn.execute("SELECT COUNT(*) FROM memory_embeddings").fetchone()[0]
        )
        embedding_memory_ids = [
            row[0]
            for row in conn.execute(
                "SELECT memory_id FROM memory_embeddings WHERE memory_id IS NOT NULL"
            )
        ]
        orphan_embedding_ids = {mid for mid in embedding_memory_ids if mid not in live_ids}
        diagnostics["memory_embeddings_orphan_memory_id"] = sum(
            1 for mid in embedding_memory_ids if mid in orphan_embedding_ids
        )

    diagnostics["orphan_memory_id_overlap"] = len(
        orphan_gist_ids.intersection(orphan_embedding_ids)
    )
    diagnostics["foreign_keys_enabled"] = int(foreign_keys_enabled)
    return diagnostics




def _sqlite_integrity_diagnostics(conn) -> dict[str, str]:
    """Return PII-safe SQLite integrity diagnostics."""
    try:
        rows = conn.execute("PRAGMA quick_check").fetchall()
        result = "; ".join(str(row[0]) for row in rows) if rows else "unknown"
    except Exception as exc:
        return {"quick_check": "ERROR", "detail": str(exc)[:200]}
    return {"quick_check": result, "detail": ""}


def _read_only_bank_stats(conn: sqlite3.Connection, db_path: Path) -> dict:
    """Count the surfaces shown by diagnose without initializing a bank."""
    from mnemosyne.core.beam import _episodic_vector_stats

    tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    legacy_total = sessions = working_total = episodic_total = vectors = 0
    vec_type = "none"
    if "memories" in tables:
        legacy_total, sessions = conn.execute(
            "SELECT COUNT(*), COUNT(DISTINCT session_id) FROM memories"
        ).fetchone()
    if "working_memory" in tables:
        working_total = conn.execute("SELECT COUNT(*) FROM working_memory").fetchone()[0]
    if "episodic_memory" in tables:
        episodic_total = conn.execute("SELECT COUNT(*) FROM episodic_memory").fetchone()[0]
        vectors, vec_type = _episodic_vector_stats(conn)
    return {
        "database": str(db_path),
        "total_memories": legacy_total,
        "total_sessions": sessions,
        "beam": {
            "working_memory": {"total": working_total},
            "episodic_memory": {"total": episodic_total, "vectors": vectors, "vec_type": vec_type},
        },
    }


def run_diagnostics(
    *,
    repair_vec_working: bool = False,
    dry_run: bool = False,
    bank: str | None = None,
    python_executable: str | None = None,
    db_path: Path | None = None,
    scope: str = "cli_interpreter",
) -> dict:
    """
    Run full diagnostic scan and write PII-safe log.
    Returns summary dict for display.

    Args:
        repair_vec_working: If true, idempotently backfill missing rows in the
            dedicated working-memory sqlite-vec table from memory_embeddings.
        dry_run: Inspect the existing bank without initializing or writing it.
            With repair_vec_working, report what would be repaired.
        bank: Optional named bank to diagnose. When provided, diagnostics run
            against the bank's own SQLite DB (data/banks/<bank>/mnemosyne.db).
            When None, the default/profile-root DB is used.
        python_executable: Optional explicit interpreter used for runtime checks.
        db_path: Optional database path selected by a host CLI. When supplied,
            it takes precedence over ambient data-dir overrides.
        scope: Role of this interpreter when checks run locally. Explicit
            python_executable checks remain target_interpreter regardless.
    """
    log_path = _log_path()
    if python_executable is not None:
        python_executable = os.path.expanduser(python_executable)
    entries: list[dict] = []
    resolved_bank: str | None = None
    resolved_db: str | None = None

    def log(category: str, check: str, status: str, detail: str = ""):
        entry = {
            "ts": datetime.now().isoformat(),
            "category": category,
            "check": check,
            "status": status,
            "detail": detail
        }
        entries.append(entry)
        return entry

    # --- Pure runtime/dependency/capability checks (no provider construction) ---
    if python_executable is None:
        runtime = collect_runtime_diagnostics(scope=scope)
        runtime_scope = scope
        runtime_executable = Path(sys.executable).name
    else:
        runtime = collect_runtime_diagnostics(python_executable)
        runtime_scope = runtime.get("scope", "target_interpreter")
        runtime_executable = runtime.get("executable", Path(python_executable).name)
    for check in runtime["checks"]:
        entry = log(check["category"], check["check"], check["status"], check["detail"])
        entry["scope"] = runtime_scope
    if not any(check["check"] == "checks_scope" for check in runtime["checks"]):
        log("env", "checks_scope", "OK", runtime_scope)["scope"] = runtime_scope
    log("env", "checks_executable", "OK", runtime_executable)["scope"] = runtime_scope

    # --- Database state ---
    inspection_conn = None
    try:
        if dry_run:
            from mnemosyne.core.banks import get_bank_db_path_read_only
            from mnemosyne.core.memory import _default_data_dir
            from mnemosyne.doctor import _load_optional_sqlite_vec, open_readonly_doctor_db

            target = (
                Path(db_path).expanduser()
                if db_path is not None
                else get_bank_db_path_read_only(bank or "default", data_dir=_default_data_dir())
            )
            inspection_conn = open_readonly_doctor_db(target)
            _load_optional_sqlite_vec(inspection_conn)
            conn = inspection_conn
            stats = _read_only_bank_stats(conn, target)
        else:
            from mnemosyne.core.memory import Mnemosyne

            if db_path is not None:
                mem = Mnemosyne(session_id="hermes_default", bank=bank, db_path=db_path)
            elif bank:
                mem = Mnemosyne(session_id="hermes_default", bank=bank)
            else:
                mem = Mnemosyne()
            conn = mem.beam.conn
            stats = mem.get_stats()

        # PII-safe: counts and config only, never content
        log("db", "legacy_total", str(stats.get("total_memories", 0)))
        log("db", "total_sessions", str(stats.get("total_sessions", 0)))

        beam = stats.get("beam", {})
        wm = beam.get("working_memory", {})
        ep = beam.get("episodic_memory", {})

        log("db", "working_total", str(wm.get("total", 0)))
        log("db", "episodic_total", str(ep.get("total", 0)))
        log("db", "episodic_vectors", str(ep.get("vectors", 0)))
        log("db", "episodic_vec_type", ep.get("vec_type", "none"))
        log("db", "db_path", stats.get("database", "unknown"))

        if bank:
            log("db", "resolved_bank", bank)
            log("db", "resolved_db", stats.get("database", "unknown"))
            resolved_bank = bank
            resolved_db = stats.get("database", "unknown")
        else:
            resolved_bank = "default"
            resolved_db = stats.get("database", "unknown")

        try:
            integrity = _sqlite_integrity_diagnostics(conn)
            quick_check = integrity["quick_check"]
            log(
                "db",
                "sqlite_quick_check",
                "OK" if quick_check == "ok" else quick_check,
                integrity.get("detail", ""),
            )
        except Exception as exc:
            log("db", "sqlite_quick_check", "ERROR", str(exc))

        try:
            orphan_diag = _memory_orphan_diagnostics(conn)
            log("db", "foreign_keys_enabled", "YES" if orphan_diag["foreign_keys_enabled"] else "NO")
            log("db", "gists_total", str(orphan_diag["gists_total"]))
            log("db", "gists_with_memory_id", str(orphan_diag["gists_with_memory_id"]))
            log("db", "gists_orphan_memory_id", str(orphan_diag["gists_orphan_memory_id"]))
            log("db", "memory_embeddings_total", str(orphan_diag["memory_embeddings_total"]))
            log("db", "memory_embeddings_orphan_memory_id", str(orphan_diag["memory_embeddings_orphan_memory_id"]))
            log("db", "orphan_memory_id_overlap", str(orphan_diag["orphan_memory_id_overlap"]))
        except Exception as exc:
            log("db", "memory_orphan_diagnostics", "ERROR", str(exc))

        try:
            from mnemosyne.core.hygiene import noise_summary as _noise_summary
            db_path_str = stats.get("database")
            if not db_path_str or db_path_str == "unknown":
                log("db", "hygiene_noise_summary", "SKIPPED", "database path unavailable")
            else:
                hygiene = _noise_summary(Path(db_path_str), limit=200, conn=inspection_conn)
                log("db", "hygiene_noise_scanned", str(hygiene.get("total_scanned", 0)))
                log("db", "hygiene_noise_candidates", str(hygiene.get("total_candidates", 0)))
                log("db", "hygiene_noise_ratio", str(hygiene.get("candidate_ratio", 0.0)))
                log("db", "hygiene_noise_with_secrets", str(hygiene.get("with_secrets", 0)))
        except Exception as exc:
            log("db", "hygiene_noise_summary", "ERROR", str(exc))

        try:
            from mnemosyne.core.beam import repair_vec_working as _repair_vec_working, vec_working_coverage
            if repair_vec_working:
                vec_working = _repair_vec_working(conn, dry_run=dry_run)
                after = vec_working.get("after", {})
                log("db", "vec_working_repair_status", vec_working.get("status", "unknown"))
                log("db", "vec_working_repair_inserted", str(vec_working.get("inserted", 0)))
            else:
                after = vec_working_coverage(conn)
                vec_working = None
            log("db", "vec_working_status", after.get("status", "unknown"))
            log("db", "vec_working_available", "YES" if after.get("vec_working_available") else "NO")
            log("db", "vec_working_rows", str(after.get("vec_working_rows", 0)))
            log("db", "vec_working_missing", str(after.get("missing_vec_working_rows", 0)))
            log("db", "vec_working_orphans", str(after.get("orphan_vec_working_rows", 0)))
            log("db", "working_embedding_rows", str(after.get("working_embedding_rows", 0)))
            without_embedding = after.get("working_memory_without_embedding")
            log(
                "db", "working_memory_without_embedding",
                str(without_embedding) if without_embedding is not None else "UNKNOWN",
            )
        except Exception as exc:
            if repair_vec_working:
                log("db", "vec_working_repair_status", "ERROR", str(exc))
            else:
                log("db", "vec_working_coverage", "ERROR", str(exc))
    except Exception as e:
        log("db", "stats", "ERROR", str(e))
    finally:
        if inspection_conn is not None:
            inspection_conn.close()

    # --- Environment variables (presence only, never values) ---
    env_vars = [
        "MNEMOSYNE_DATA_DIR",
        "MNEMOSYNE_LLM_ENABLED",
        "MNEMOSYNE_LLM_BASE_URL",
        "MNEMOSYNE_VEC_TYPE",
        "MNEMOSYNE_WM_MAX_ITEMS",
        "HERMES_HOME",
    ]
    for var in env_vars:
        log("env", var, _safe_env(var))

    # --- Write log file ---
    with open(log_path, "w", encoding="utf-8") as f:
        for entry in entries:
            f.write(json.dumps(entry) + "\n")

    # --- Build summary ---
    non_failure_statuses = ("OK", "YES", "set", "OPTIONAL")
    summary = {
        "log_path": str(log_path),
        "checks_total": len(entries),
        "checks_passed": sum(1 for e in entries if e["status"] in non_failure_statuses),
        "checks_failed": sum(
            1 for e in entries if str(e["status"]).upper() in ("MISSING", "NO", "ERROR")
        ),
        "key_findings": [],
        "fixable": [],
        "entries": entries,
        "resolved_bank": resolved_bank,
        "resolved_db": resolved_db,
        "runtime_scope": runtime_scope,
        "runtime_executable": runtime_executable,
    }

    # Auto-detect common problems
    embed_ok = any(e["check"] == "embeddings_available" and e["status"] == "YES" for e in entries)
    vec_ok = any(e["check"] == "sqlite_vec_available" and e["status"] == "YES" for e in entries)
    ep_vec = next((e for e in entries if e["check"] == "episodic_vectors"), None)
    ep_vec_type = next((e for e in entries if e["check"] == "episodic_vec_type"), None)
    vec_working_status = next((e for e in entries if e["check"] == "vec_working_status"), None)
    vec_working_missing = next((e for e in entries if e["check"] == "vec_working_missing"), None)
    vec_working_rows = next((e for e in entries if e["check"] == "vec_working_rows"), None)
    working_embedding_rows = next((e for e in entries if e["check"] == "working_embedding_rows"), None)
    without_embedding = next((e for e in entries if e["check"] == "working_memory_without_embedding"), None)
    vec_working_repair_status = next((e for e in entries if e["check"] == "vec_working_repair_status"), None)
    vec_working_repair_inserted = next((e for e in entries if e["check"] == "vec_working_repair_inserted"), None)
    sqlite_quick_check = next((e for e in entries if e["check"] == "sqlite_quick_check"), None)
    hygiene_noise_candidates = next((e for e in entries if e["check"] == "hygiene_noise_candidates"), None)
    hygiene_noise_scanned = next((e for e in entries if e["check"] == "hygiene_noise_scanned"), None)
    hygiene_noise_with_secrets = next((e for e in entries if e["check"] == "hygiene_noise_with_secrets"), None)

    if sqlite_quick_check and sqlite_quick_check["status"] != "OK":
        summary["key_findings"].append(
            f"SQLite quick_check reported: {sqlite_quick_check['status']}"
        )
    if hygiene_noise_candidates and hygiene_noise_scanned:
        candidates = int(hygiene_noise_candidates["status"])
        scanned = int(hygiene_noise_scanned["status"])
        if scanned:
            summary["key_findings"].append(
                f"Hygiene noise summary: {candidates} candidates across {scanned} scanned rows (read-only sample)"
            )
            if hygiene_noise_with_secrets and int(hygiene_noise_with_secrets["status"]) > 0:
                summary["key_findings"].append(
                    f"Hygiene scan flagged {hygiene_noise_with_secrets['status']} rows with possible secrets - review before sharing/export"
                )

    if runtime.get("unavailable"):
        summary["key_findings"].append(
            f"Could not run diagnostics in the selected Python ({runtime_executable}); dependency status is unknown."
        )
    else:
        if not embed_ok:
            install_command = (
                "the selected Python -m pip install mnemosyne-memory[embeddings]"
                if python_executable is not None
                else "pip install mnemosyne-memory[embeddings]"
            )
            summary["key_findings"].append(f"fastembed not available - install with: {install_command}")
            summary["fixable"].append("fastembed")
        if not vec_ok:
            install_command = (
                "the selected Python -m pip install sqlite-vec"
                if python_executable is not None
                else "pip install sqlite-vec"
            )
            summary["key_findings"].append(f"sqlite-vec not available - install with: {install_command}")
            summary["fixable"].append("sqlite_vec")
        if embed_ok and vec_ok and ep_vec and ep_vec["status"] == "0":
            summary["key_findings"].append(
                "Both fastembed and sqlite-vec are available but episodic vectors=0 - "
                "memories may not have been consolidated yet. Use the mnemosyne_sleep "
                "tool or call BeamMemory.sleep()."
            )
        if embed_ok and vec_ok and ep_vec and int(ep_vec["status"]) > 0:
            vtype = ep_vec_type["status"] if ep_vec_type else "unknown"
            msg = f"Semantic search is active with {ep_vec['status']} vectors in episodic memory (backend: {vtype})"
            if vtype in ("binary", "json"):
                # vec_episodes (the sqlite-vec ANN table) is absent -- usually
                # because this Python's sqlite3 can't load the sqlite-vec
                # extension. Recall still works via the binary/JSON fallback;
                # the ANN index only matters at much larger scale.
                msg += " - the sqlite-vec ANN index is not in use (extension not loadable); the fallback is fine at small/medium scale"
            summary["key_findings"].append(msg)

    if vec_working_repair_status:
        inserted = vec_working_repair_inserted["status"] if vec_working_repair_inserted else "0"
        action = "would insert" if dry_run else "inserted"
        summary["key_findings"].append(
            f"vec_working repair {vec_working_repair_status['status']}: {action} {inserted} rows"
        )
    if vec_working_status:
        missing = int(vec_working_missing["status"]) if vec_working_missing else 0
        rows = vec_working_rows["status"] if vec_working_rows else "0"
        fallback_rows = working_embedding_rows["status"] if working_embedding_rows else "0"
        if (
            vec_working_status["status"] == "complete"
            and without_embedding
            and without_embedding["status"] == "0"
        ):
            summary["key_findings"].append(
                f"Working-memory sqlite-vec coverage complete: vec_working rows={rows}, fallback embeddings={fallback_rows}"
            )
        elif vec_working_status["status"] == "complete":
            summary["key_findings"].append(
                f"Working-memory sqlite-vec indexed stored embeddings: vec_working rows={rows}, fallback embeddings={fallback_rows}"
            )
        elif missing > 0:
            summary["key_findings"].append(
                f"vec_working is missing {missing} backfillable working-memory vectors - run: mnemosyne diagnose --repair-vec-working"
            )
        elif vec_working_status["status"] == "fallback_only":
            summary["key_findings"].append(
                "Working-memory vector recall is using memory_embeddings fallback; sqlite-vec vec_working is unavailable"
            )
    if (
        without_embedding
        and without_embedding["status"].isdigit()
        and int(without_embedding["status"]) > 0
    ):
        summary["key_findings"].append(
            f"{without_embedding['status']} working-memory rows have no stored embedding; vec_working repair copies existing embeddings only"
        )

    return summary


def auto_fix(
    entries: list[dict] | None = None,
    dry_run: bool = False,
    python_executable: str | None = None,
) -> dict:
    """
    Auto-install missing dependencies detected by diagnostics.

    Args:
        entries: Optional list of diagnostic entries. If None, runs diagnostics first.
        dry_run: If True, report what would be fixed without installing.
        python_executable: Optional interpreter for diagnostics and pip installs.
            Successful installs are rechecked in its isolated runtime before
            being reported as fixed. An unavailable target is not repaired.

    Returns:
        Dict with 'fixed', 'failed', 'skipped' lists and 'ran' bool.
    """
    if entries is None:
        if python_executable is None:
            summary = run_diagnostics()
        else:
            summary = run_diagnostics(python_executable=python_executable)
        entries = summary.get("entries", [])

    result = {"fixed": [], "failed": [], "skipped": [], "ran": True}

    if any(
        entry.get("check") == "target_interpreter" and entry.get("status") == "ERROR"
        for entry in entries
    ):
        result["failed"].append(
            {
                "label": "target Python",
                "error": "diagnostics could not run in the selected interpreter",
            }
        )
        return result

    for fix_key, fix_info in FIX_MAP.items():
        # Check if this dependency is MISSING
        is_missing = any(fix_info["check"](e) for e in entries)
        if not is_missing:
            continue

        label = fix_info["label"]
        cmd = fix_info["install"]
        if python_executable is not None:
            python_executable = resolve_python_executable(python_executable)
            cmd = [python_executable, "-m", "pip", *cmd[1:]]

        if dry_run:
            shown_cmd = cmd
            if python_executable is not None:
                shown_cmd = [Path(python_executable).name, *cmd[1:]]
            result["fixed"].append(f"WOULD install: {label} ({' '.join(shown_cmd)})")
            continue

        print(f"🔧 Installing {label}...")
        try:
            subprocess.run(cmd, check=True, capture_output=True, text=True, errors="replace", timeout=600)
            if python_executable is None:
                importlib.invalidate_caches()
            verified_runtime = collect_runtime_diagnostics(python_executable)
            verified_checks = [
                entry
                for entry in verified_runtime["checks"]
                if entry.get("check") == fix_key
            ]
            if verified_runtime.get("unavailable") or not any(
                entry.get("status") == "OK" for entry in verified_checks
            ):
                scope = (
                    "the selected interpreter"
                    if python_executable is not None
                    else "the CLI interpreter (pip on PATH may use a different environment)"
                )
                result["failed"].append(
                    {
                        "label": label,
                        "error": f"pip exited successfully, but the dependency was not verified in {scope}",
                    }
                )
                print(f"   ❌ Could not verify {label} in {scope} after installation")
                continue
            result["fixed"].append(label)
            print(f"   ✅ {label} installed")
        except subprocess.CalledProcessError:
            error = "pip installation failed"
            result["failed"].append({"label": label, "error": error})
            print(f"   ❌ {label}: {error}")
        except subprocess.TimeoutExpired:
            result["failed"].append({"label": label, "error": "pip install timed out after 600 seconds"})
            print(f"   ❌ Timed out installing {label}")
        except FileNotFoundError:
            error = "selected Python not found" if python_executable is not None else "pip not found in PATH"
            result["failed"].append({"label": label, "error": error})
            print(f"   ❌ {error}")

    return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Mnemosyne diagnostics")
    parser.add_argument("--fix", action="store_true", help="Auto-install missing dependencies")
    parser.add_argument("--dry-run", action="store_true", help="Show what would be fixed/repaired without writing")
    parser.add_argument("--repair-vec-working", action="store_true", help="Backfill missing vec_working rows from memory_embeddings")
    parser.add_argument("--bank", type=str, default=None, help="Mnemosyme bank to diagnose (default: profile-root DB)")
    parser.add_argument("--python", dest="python_executable", help="Run runtime checks with this Python interpreter")
    args = parser.parse_args()

    result = run_diagnostics(
        repair_vec_working=args.repair_vec_working,
        dry_run=args.dry_run,
        bank=args.bank,
        python_executable=args.python_executable,
    )
    print(json.dumps(result, indent=2))

    if args.fix or (args.dry_run and not args.repair_vec_working):
        fix_result = auto_fix(
            result.get("entries", []),
            dry_run=args.dry_run,
            python_executable=args.python_executable,
        )
        print("\n--- Auto-fix ---")
        print(json.dumps(fix_result, indent=2))

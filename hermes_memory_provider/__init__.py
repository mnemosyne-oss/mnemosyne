"""Legacy Mnemosyne Memory Provider for Hermes.

The direct source-checkout symlink installation is deprecated. For supported
Hermes setup, use the standalone ``mnemosyne-hermes`` package and the canonical
guide at ``../docs/hermes-integration.md`` (relative to this module's directory).

This legacy package is retained for existing imports. This documentation change
does not alter runtime behavior, exports or tool schemas. Future removal and
compatibility boundaries are tracked in #655; no removal date or future shim is
promised here.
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

from contextlib import contextmanager
import contextvars
import hashlib
import json
import logging
import os
import re
import threading
import weakref
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple
from datetime import datetime, timedelta, timezone

# Ensure mnemosyne core is importable from this directory
# MUST be before any `from mnemosyne.*` imports

import uuid

# Write-approval gate: when memory.write_approval is enabled or cannot be read,
# writes are staged to pending/memory/<id>.json instead of committed directly.
# apply_pending() replays approved records through the BEAM write path.
_APPROVAL_ON_VALUES = frozenset({"on", "true", "yes", "1", "approve", "enabled"})
_APPROVAL_OFF_VALUES = frozenset({"", "off", "false", "no", "0", "disabled"})
_warned_approval_values: Set[str] = set()


def _is_approval_on(raw) -> bool:
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, str):
        value = raw.strip().lower()
        if value in _APPROVAL_ON_VALUES:
            return True
        if value in _APPROVAL_OFF_VALUES:
            return False
    elif raw is None:
        return False
    # A container is named by type only: a mis-indented config.yaml can nest keys.
    if isinstance(raw, (str, int, float)):
        shown = repr(raw[:32] if isinstance(raw, str) else raw)
    else:
        shown = f"of type {type(raw).__name__}"
    # Once per value: this runs on every write.
    if shown not in _warned_approval_values:
        _warned_approval_values.add(shown)
        logger.warning(
            "Unrecognised memory.write_approval value %s; treating it as off.",
            shown,
        )
    return False


def _write_approval_enabled() -> bool:
    """Check if memory.write_approval is enabled in Hermes config."""
    try:
        from hermes_cli.config import load_config, cfg_get
        cfg = load_config()
        raw = cfg_get(cfg, "memory", "write_approval", default=False)
        return _is_approval_on(raw)
    except Exception:
        return False


def _write_author(args: Optional[Dict[str, Any]], identity_kwargs: Dict[str, Any]) -> tuple[Optional[str], Optional[str]]:
    """Resolve the per-write author stamp for Hermes provider write paths.

    Resolution order: explicit tool arg > provider-resolved identity
    (#923: ``agent_identity`` > ``MNEMOSYNE_AUTHOR_*`` env) > None. The
    explicit pair is atomic: once either tool arg is supplied, the other
    field is never borrowed from the provider/env identity, so halves of two
    identities cannot mix. The provider never sets ``beam.author_id`` from
    this: recall/prefetch stays session-scoped (setting it would trigger the
    ``(1=1)`` session/channel bypass in ``beam.recall``). The stamp is
    instead passed per-write via ``remember(..., author_id=...)`` so rows
    carry the author while the beam read identity stays unset.
    """
    args = args or {}
    explicit_id = args.get("author_id")
    explicit_type = args.get("author_type")
    if explicit_id or explicit_type:
        return (explicit_id or None, explicit_type or None)
    return (
        identity_kwargs.get("author_id"),
        identity_kwargs.get("author_type"),
    )


def _author_stamp_kwargs(fn: Any, author_id: Optional[str], author_type: Optional[str]) -> Optional[Dict[str, str]]:
    """Return author kwargs for *fn*, or None when the Core cannot accept them."""
    kwargs: Dict[str, str] = {}
    if author_id is not None:
        kwargs["author_id"] = author_id
    if author_type is not None:
        kwargs["author_type"] = author_type
    if not kwargs:
        return {}
    if not _callable_accepts_keyword_params(fn, ("author_id", "author_type")):
        return None
    return kwargs


def _caller_author_requested(args: Optional[Dict[str, Any]]) -> bool:
    args = args or {}
    return bool(args.get("author_id") or args.get("author_type"))


def _implicit_author_kwargs(fn: Any, identity_kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """Return implicit identity kwargs for *fn*, omitting unsupported stamps."""
    return _author_stamp_kwargs(
        fn, identity_kwargs.get("author_id"), identity_kwargs.get("author_type")
    ) or {}


def _author_stamp_core_upgrade_required(operation: str) -> Dict[str, Any]:
    return {
        "status": "error",
        "error": "author_stamp_core_upgrade_required",
        "message": (
            f"This mnemosyne-memory Core does not accept author stamps on "
            f"{operation} writes (lacks author_id/author_type); explicit "
            "author_id/author_type would be dropped. Upgrade mnemosyne-memory, "
            "or omit author stamps."
        ),
    }


def _replay_approval_state() -> str:
    """Read the host's approval setting once: "off", "on" or "unknown".

    A host without ``hermes_cli`` has no approval setting at all. Anything else
    that stops the setting from being read, including a damaged config.yaml the
    host would silently replace with defaults, counts as unknown.
    """
    try:
        try:
            from hermes_cli.config import load_config, cfg_get
        except ModuleNotFoundError as exc:
            if exc.name == "hermes_cli":
                return "off"
            raise
        # The value decided on comes from this read, so a failure elsewhere
        # cannot leave an enabled setting looking readable and unused.
        raw = cfg_get(load_config(), "memory", "write_approval", default=False)
        if _is_approval_on(raw):
            return "on"
        from hermes_constants import get_hermes_home
        path = Path(get_hermes_home()) / "config.yaml"
        try:
            text = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return "unknown" if path.is_symlink() else "off"
        import yaml
        # The C loader where present, as the host uses: this now runs on every write.
        data = yaml.load(text, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
        if data is None:
            return "off"
        if not isinstance(data, dict):
            return "unknown"
        # The host may have answered with defaults while the file was unreadable.
        memory = data.get("memory")
        if memory is None:
            return "off"
        if not isinstance(memory, dict):
            return "unknown"
        return "on" if _is_approval_on(memory.get("write_approval")) else "off"
    except Exception as exc:
        # The type only: parser messages quote the file, which can hold keys.
        logger.warning(
            "Cannot read memory.write_approval (%s); writes are staged and "
            "agent replay is denied.",
            type(exc).__name__,
        )
        return "unknown"


def _write_approval_state() -> str:
    """"off", "on" or "unknown". Staging and agent replay both act on this."""
    return "on" if _write_approval_enabled() else _replay_approval_state()


def _staged_notice(approval: str, approval_on_message: str) -> dict[str, str]:
    """Why a write was staged, worded for what the host's setting actually says."""
    if approval == "on":
        return {"message": approval_on_message}
    return {
        "reason": "write_approval_unreadable",
        "message": (
            "Not saved yet. Writes are being staged because memory.write_approval "
            "cannot be read, and they cannot be applied from inside the agent while "
            "that lasts. Tell the user this one is pending, not saved, and to check "
            "the Hermes config.yaml."
        ),
    }


def _agent_pending_replay_error() -> Optional[str]:
    """Deny agent replay before touching pending records (#944).

    No host-authenticated human replay capability exists on this tool path.
    Approval-OFF replay retains its existing compatibility behavior. A setting
    that cannot be read denies replay, since it may have been enabled.
    """
    state = _write_approval_state()
    if state == "off":
        return None
    reason = (
        "while memory.write_approval is enabled"
        if state == "on"
        else "because memory.write_approval cannot be read"
    )
    return json.dumps({
        "status": "approval_required",
        "error": "agent_pending_replay_disabled",
        "message": (
            "Pending writes require trusted human approval. Agent-side replay "
            f"is disabled {reason}; pending records are unchanged."
        ),
    })


_HUMAN_CLI_APPROVAL_TOKEN = object()
_active_tool_call_depth: contextvars.ContextVar[int] = contextvars.ContextVar(
    "_mnemosyne_active_tool_call_depth", default=0
)


def _in_active_tool_call() -> bool:
    """True while the current execution context is inside ``handle_tool_call``."""
    return _active_tool_call_depth.get() > 0


def _resolve_pending_hermes_home() -> Path:
    """Resolve the Hermes home backing ``pending/memory/`` records."""
    try:
        from hermes_constants import get_hermes_home
    except ModuleNotFoundError as exc:
        if exc.name == "hermes_constants":
            return Path(os.environ.get("HERMES_HOME") or "~/.hermes").expanduser()
        raise
    return Path(get_hermes_home()).expanduser()


def _stage_pending_write(payload: Dict[str, Any],
                         session_scope: Optional[str] = None,
                         channel_scope: Optional[str] = None,
                         bank_scope: Optional[str] = None,
                         author: Optional[Dict[str, str]] = None,
                         storage_path: Optional[str] = None) -> str:
    """Stage a write to the pending store and return the record ID.

    ``session_scope`` / ``channel_scope`` record the Hermes scope the write
    originated from. Replay runs in whatever session is active when the
    approval arrives, so the originating scope has to be captured here or an
    approval after a session switch lands the write in the wrong session (#936
    review). The channel is recorded for the same reason: it is the other half
    of a Beam write's attribution and of the recall filters that read it back.
    ``bank_scope`` records a non-default profile-isolated bank so CLI approval
    replays into that bank.
    """
    pending_dir = _resolve_pending_hermes_home() / "pending" / "memory"
    pending_dir.mkdir(parents=True, exist_ok=True)
    record = {
        "id": "",
        "subsystem": "memory",
        "provider": "mnemosyne",
        "tool": payload.get("tool", "mnemosyne_remember"),
        "payload": payload,
        # Non-content actions (update/forget/invalidate) may stage
        # content=None; keep the summary None-safe.
        "summary": str(payload.get("content") or "")[:200],
        "created_at": time.time(),
    }
    if session_scope:
        # Top-level (not inside payload) so it is provenance about the staged
        # record rather than an argument to replay.
        record["session_scope"] = session_scope
    if channel_scope:
        # Same reasoning; recorded separately because a Beam write's channel is
        # NOT always its session (explicit channel_id) and recall filters on it.
        record["channel_scope"] = channel_scope
    if bank_scope:
        record["bank_scope"] = bank_scope
    if author:
        # Identity of the writer at staging time, not of the approver (#1616).
        record.update(author)
    if storage_path:
        # Database the write was meant for; replay refuses another one (#1614).
        record["storage_path"] = storage_path
    for _ in range(10):
        pid = uuid.uuid4().hex[:8]
        record["id"] = pid
        record_path = pending_dir / f"{pid}.json"
        try:
            with record_path.open("x") as handle:
                json.dump(record, handle, indent=2)
        except FileExistsError:
            continue
        except Exception:
            # Cleanup is safe here because exclusive creation succeeded.
            record_path.unlink(missing_ok=True)
            raise
        return pid
    raise RuntimeError("could not allocate a unique pending record id")


def _rollback_staged_writes(pending_ids: List[str]) -> None:
    """Remove records created by a batch whose later staging step failed."""
    pending_dir = _resolve_pending_hermes_home() / "pending" / "memory"
    for pending_id in pending_ids:
        (pending_dir / f"{pending_id}.json").unlink(missing_ok=True)


class PendingClaimError(OSError):
    """A pending record existed but could not be claimed into private state.

    Distinct from "the record is gone" (which is a benign race, reported by
    returning None). The caller MUST NOT report this as "already claimed": the
    record is still there and still pending, and the real reason is an OS-level
    failure that an operator can act on.
    """


def _claim_pending_record(record_path: Path) -> Optional[Path]:
    """Atomically move a pending record into a private claim state.

    Returns None only when the record is absent (a benign race with another
    claimer). Raises PendingClaimError when the record exists but the rename
    fails for another reason — permission, full filesystem, cross-device link.

    The call site runs outside the per-record try/except, so a propagating
    OSError aborted the replay of every REMAINING pending record. Raising a
    dedicated subclass lets the caller catch it, report the true cause, and
    continue with the next record.
    """
    claim_path = record_path.with_name(
        f".{record_path.name}.{uuid.uuid4().hex}.claim"
    )
    try:
        record_path.rename(claim_path)
    except FileNotFoundError:
        return None
    except OSError as exc:
        # Includes PermissionError, ENOSPC, EXDEV, EISDIR, EBUSY. The pending
        # record is left untouched and still replayable.
        logger.warning(
            "Could not claim pending record %s (%s). Leaving it pending.",
            record_path.name,
            exc,
        )
        raise PendingClaimError(str(exc)) from exc
    except BaseException:
        # Ctrl+C right after the rename, before the caller holds the claim.
        _release_interrupted_claim(claim_path, record_path, False)
        raise
    return claim_path


def _restore_pending_claim(claim_path: Path, record_path: Path) -> None:
    """Restore a failed claim without overwriting a newer pending record."""
    os.link(claim_path, record_path)
    try:
        claim_path.unlink()
    except Exception:
        record_path.unlink(missing_ok=True)
        raise


def _release_interrupted_claim(
    claim_path: Path, record_path: Path, committed: bool
) -> None:
    """Leave no hidden claim behind when Ctrl+C or an exit stops a replay."""
    if not claim_path.exists():
        return
    try:
        if committed:
            claim_path.unlink()
        else:
            _restore_pending_claim(claim_path, record_path)
    except Exception as exc:
        logger.warning("Pending claim retained as %s (%s).", claim_path.name, exc)


def _cleanup_committed_pending_claim(claim_path: Path) -> Optional[str]:
    """Remove a committed claim, retaining it for recovery on failure."""
    try:
        claim_path.unlink(missing_ok=True)
    except Exception as exc:
        return str(exc)
    return None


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
# Legacy source-checkout providers use the repository root here. Only a
# provider resolved directly from a virtualenv site-packages directory selects
# an external runtime whose Python version must be checked.
if _mnemosyne_root.name == "site-packages":
    _guard_selected_site_packages_python_compatibility(_mnemosyne_root)
if str(_mnemosyne_root) not in sys.path:
    sys.path.insert(0, str(_mnemosyne_root))

from mnemosyne.core.episodic_graph import GraphEdge
from mnemosyne.core.beam import WORKING_MEMORY_TTL_HOURS
from mnemosyne.batch_tool import (
    BatchValidationError,
    apply_beam_batch,
    batch_validation_error_payload,
    dry_run_batch as dry_run_batch,
    validate_batch_operations,
)
from mnemosyne.hermes_config import read_hermes_config_key
from mnemosyne.integrations.hermes_persona_prompt import HermesPersonaPromptMixin

from mnemosyne.core.prefetch import (  # noqa: F401
    _BUILTIN_PROFILES,
    _PREFETCH_DEDUP_STOPWORDS,
    _PREFETCH_DISTILLED_SOURCES,
    _PREFETCH_EXCLUDED_PREFIXES,
    _PREFETCH_FRAGMENT_STOPWORDS,
    _PREFETCH_MIN_FRAGMENT_CHARS,
    _PREFETCH_MODEL_SLOT_STOPWORDS,
    _PREFETCH_OVERFETCH,
    _PREFETCH_RAW_PREFIXES,
    _PREFETCH_RAW_SOURCES,
    _PREFETCH_TOKEN_RE,
    _PREFETCH_TOP_K,
    _coerce_source_output,
    _dedup_blocks,
    _format_prefetch_content,
    _is_low_quality_prefetch,
    _norm_prefetch_line,
    _prefetch_adjusted_score,
    _prefetch_content_char_limit,
    _prefetch_is_raw,
    _prefetch_model_slot_tokens,
    _prefetch_source_quality,
    _prefetch_tokens,
    _prefetch_topic_signal,
    _resolve_profile,
    _semantic_dedup_prefetch,
    _strip_prefetch_prefix,
    PrefetchProfile,
    identity_rows,
    register_profile,
    render_bank_source,
    render_identity,
    render_model_slots,
)

logger = logging.getLogger(__name__)

_LABEL_RECALL_FILTERS: tuple[str, ...] = ("veracity", "memory_type")


def _callable_accepts_keyword_params(fn: Any, required_params: tuple[str, ...]) -> bool:
    """Return True if *fn* accepts every named keyword parameter (or **kwargs)."""
    if not callable(fn):
        return False
    import inspect

    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return True
    accepted = {
        name
        for name, p in params.items()
        if p.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        )
    }
    return all(name in accepted for name in required_params)


def _beam_supports_label_recall_filters(beam: Any, label_filters: Any) -> bool:
    """Return True when *beam* enforces veracity/memory_type across all recall paths.

    Core 4.0.0..4.2.5 accepted ``veracity`` and ``memory_type`` on ``recall()``
    but bypassed them on episodic fact-annotation matches, linear FTS pre-limit
    pools, and opt-in ``fact_recall()``. Those Core fixes shipped alongside
    ``BeamMemory.fact_recall(..., veracity=..., memory_type=...)``, so checking
    both ``recall`` and ``fact_recall`` signatures lets the provider fail closed
    against older Core releases while keeping the ``>=4.0.0`` floor.
    """
    required = tuple(label_filters)
    if not required:
        return True
    if beam is None or isinstance(beam, type):
        return False
    try:
        recall_fn = getattr(beam, "recall", None)
    except Exception:
        return False
    if not _callable_accepts_keyword_params(recall_fn, required):
        return False
    try:
        fact_recall = getattr(beam, "fact_recall", None)
    except Exception:
        return False
    if fact_recall is not None:
        return _callable_accepts_keyword_params(fact_recall, required)
    beam_module = getattr(type(beam), "__module__", "")
    if isinstance(beam_module, str) and (
        beam_module == "mnemosyne" or beam_module.startswith("mnemosyne.")
    ):
        return False
    return True


def _label_recall_filter_upgrade_error(label_filters: tuple[str, ...]) -> str:
    if len(label_filters) == 1:
        subject = f"filter '{label_filters[0]}' requires"
        pronoun = "it"
    else:
        names = ", ".join(f"'{name}'" for name in label_filters)
        subject = f"filters {names} require"
        pronoun = "them"
    return (
        f"mnemosyne_recall {subject} a newer mnemosyne-memory Core release "
        f"that enforces {pronoun} across episodic fact matches; upgrade mnemosyne-memory."
    )


def _log_sleep_outcome(
    hook: str, started: float, result: Any = None, *, error: Optional[Exception] = None
) -> None:
    """Report a background sleep outcome without logging result or exception text."""
    elapsed_ms = (time.perf_counter() - started) * 1000
    if error is not None:
        logger.warning(
            "Mnemosyne %s worker finished: outcome=failed elapsed_ms=%.0f error_type=%s",
            hook, elapsed_ms, type(error).__name__,
        )
        return

    if not isinstance(result, dict):
        result = {}
    outcome = result.get("status")
    # Core's no-op response can omit both counts.
    default_count = 0 if outcome == "no_op" else None
    items = result.get("items_consolidated", default_count)
    summaries = result.get("summaries_created", default_count)
    if (
        outcome not in ("consolidated", "no_op")
        or type(items) is not int
        or type(summaries) is not int
        or min(items, summaries) < 0
    ):
        logger.info("Mnemosyne %s worker finished: outcome=unknown elapsed_ms=%.0f", hook, elapsed_ms)
        return

    logger.info(
        "Mnemosyne %s worker finished: outcome=%s elapsed_ms=%.0f "
        "items_consolidated=%d summaries_created=%d",
        hook, outcome, elapsed_ms, items, summaries,
    )


# Fail-loud contract for the silent-degradation defect measured in production
# (2026-10-13): when fastembed is missing, every embedding write is skipped by
# the `if available():` guard and nothing logs, so a gateway can run for weeks
# with dense/semantic recall off; when only sqlite_vec is missing, writes still
# happen and native vector indexing is unavailable; a semantic fallback may remain.
# The provider announces
# the degraded state once per process at startup, attributing the cause to the
# actual capability that is unavailable. Never raises and never changes recall
# behaviour.
_EMBEDDING_ENGINE_UNAVAILABLE_LOGGED = False
_EMBEDDING_ENGINE_UNAVAILABLE_LOCK = threading.Lock()


def _announce_embedding_engine_unavailable() -> None:
    """Warn once per process when the embedding engine is unavailable."""
    global _EMBEDDING_ENGINE_UNAVAILABLE_LOGGED
    # Older supported Core releases may not expose configuration diagnostics.
    try:
        from mnemosyne.core import embeddings as _startup_embeddings
        announce = getattr(_startup_embeddings, "announce_runtime_configuration", None)
        if callable(announce):
            announce()
    except Exception:
        pass  # Diagnostic-only: never consume or suppress the warning below.
    with _EMBEDDING_ENGINE_UNAVAILABLE_LOCK:
        if _EMBEDDING_ENGINE_UNAVAILABLE_LOGGED:
            return
        # Reserve before the (slow) capability detection so a concurrent call
        # can neither re-run it nor emit a second warning. Released again below
        # if there is nothing to announce.
        _EMBEDDING_ENGINE_UNAVAILABLE_LOGGED = True
    try:
        from mnemosyne.core import beam as _beam
        from mnemosyne.core import embeddings as _embeddings

        if _embeddings._is_disabled():
            logger.warning(
                "Mnemosyne: embedding engine disabled by configuration or an opt-out "
                "environment variable "
                "(MNEMOSYNE_NO_EMBEDDINGS / MNEMOSYNE_SKIP_EMBEDDINGS / "
                "MNEMOSYNE_EMBEDDINGS_OFF); embedding generation is disabled; "
                "non-vector recall remains available."
            )
            return

        problems = []
        hints = []
        generation_available = _embeddings.available()
        if not generation_available:
            if _embeddings._is_api_model(_embeddings._DEFAULT_MODEL):
                # Current Core checks NumPy separately from local FastEmbed.
                # Older supported Core may not expose that optional probe.
                ensure_numpy = getattr(_embeddings, "_ensure_api_numpy", None)
                if callable(ensure_numpy) and not ensure_numpy():
                    problems.append("NumPy is unavailable for the embedding API backend")
                    hints.append("install or repair NumPy in the runtime interpreter")
                else:
                    problems.append(
                        "the configured embedding API backend has no usable "
                        "credentials"
                    )
                    hints.append(
                        "set MNEMOSYNE_EMBEDDING_API_KEY or OPENAI_API_KEY, or "
                        "point MNEMOSYNE_EMBEDDING_API_URL at a keyless endpoint"
                    )
            else:
                problems.append("missing fastembed (local embedding generation unavailable)")
        if not _beam._SQLITE_VEC_AVAILABLE:
            problems.append("missing sqlite_vec (native vector index unavailable)")
        if not problems:
            with _EMBEDDING_ENGINE_UNAVAILABLE_LOCK:
                _EMBEDDING_ENGINE_UNAVAILABLE_LOGGED = False
            return
        if any("fastembed" in p or "sqlite_vec" in p for p in problems):
            hints.append(
                "make the embeddings extra importable in "
                "the runtime interpreter that runs this provider"
            )
        consequence = (
            "semantic fallback may remain available via stored vectors and NumPy"
            if generation_available
            else "embedding generation is unavailable; non-vector recall remains available"
        )
        logger.warning(
            "Mnemosyne: embedding engine unavailable (%s); %s. Hint: %s.",
            " and ".join(problems),
            consequence,
            "; ".join(hints),
        )
    except Exception:
        # Announcement only: never block provider startup on diagnostics.
        with _EMBEDDING_ENGINE_UNAVAILABLE_LOCK:
            _EMBEDDING_ENGINE_UNAVAILABLE_LOGGED = False
        return

# ---------------------------------------------------------------------------
# C13: provider-active flag for memory-context double-injection prevention.
# ---------------------------------------------------------------------------
# When Hermes loads BOTH the MemoryProvider (canonical surface) AND the
# legacy hermes_plugin (composed by the provider's register() at line ~828,
# or independently discovered when a plugin.yaml is found), TWO pre-turn
# memory-injection paths fire on every LLM call:
#   1. MnemosyneMemoryProvider.prefetch() renders a `## Mnemosyne Context`
#      block.
#   2. hermes_plugin._on_pre_llm_call() renders a `MNEMOSYNE CONTEXT /
#      MNEMOSYNE RECALL` block.
# Both run their own beam.recall() and write to the system prompt, doubling
# the per-turn token cost and confusing the agent with duplicated context.
#
# Fix: when at least one MemoryProvider instance is the active surface (its
# initialize() ran successfully in a non-skip context), the plugin's
# _on_pre_llm_call() defers via the ``_provider_active`` flag below. The
# flag is the boolean view of an instance refcount so:
#   - Multiple provider instances coexisting in one process all keep the
#     flag True until ALL of them shut down (codex review #3 -- a single
#     bool can't represent multi-instance lifecycle).
#   - Skip-context re-init of an already-active instance DEACTIVATES it
#     (codex review #2 -- otherwise a primary->subagent re-init silences
#     the plugin for the subagent session, breaking legacy plugin behavior
#     for skip contexts).
#   - Init FAILURE keeps the flag at whatever it was -- if init fails,
#     this instance never activated, so the plugin path remains available
#     as the legacy fallback (codex review #1 -- without C27 merged here,
#     the provider's system_prompt_block returns "" on init failure;
#     suppressing the plugin too would leave a failed install completely
#     invisible).
_provider_active: bool = False
_active_provider_count: int = 0

# Host-backend ownership is deliberately separate from _provider_active: only
# a primary provider whose Beam initialization succeeded owns a contribution.
# Skip contexts still register the backend for mnemosyne_sleep, but neither
# acquire nor release this ownership lease. _host_llm_lock serializes every
# lease transition with the register/unregister call it guards.
_host_llm_owner_count: int = 0
_host_llm_skipped_users = weakref.WeakSet()
_host_llm_cleanup_pending = False
_host_llm_lock = threading.Lock()

# ---------------------------------------------------------------------------
# Lazy imports — fail gracefully if mnemosyne core is missing
# ---------------------------------------------------------------------------

def _get_beam_class():
    from mnemosyne.core.beam import BeamMemory
    return BeamMemory


# Kept in step with mnemosyne_hermes: each standalone provider ships alone.
_CORE_CONNECTION_FIELDS = ("conn", "db_path")


def _core_connection_states() -> list:
    """This thread's connection-cache dicts of the core modules already imported.

    Read from ``sys.modules`` so the lookup never imports
    ``mnemosyne.core.memory``, whose import-time ``init_db()`` opens a handle.
    """
    states = []
    for name in ("mnemosyne.core.beam", "mnemosyne.core.memory"):
        cache = getattr(sys.modules.get(name), "_thread_local", None)
        if cache is not None and all(vars(cache) is not seen for seen in states):
            states.append(vars(cache))
    return states


@contextmanager
def _private_core_connection():
    """Build a live provider's core objects on a SQLite handle of their own (#1582).

    Core caches one handle per thread and path and gives it to every instance
    built there, so two providers initialized on one thread for one database
    shared a connection behind separate provider locks: one provider's
    annotation read or commit could run inside the other's open remember
    transaction. Only ``conn`` and ``db_path`` are detached for the block, so
    the wrapper, its Beam and their stores open one fresh handle together, and
    are then restored exactly, present or absent. Saved handles and their
    transactions are never touched.

    On failure, a handle left in a detached cache was created by the block and
    has no owner: it is rolled back and closed, even when a retained traceback
    still references the half-built instance. A handle held by a cache that
    appeared during the block (a first import of ``mnemosyne.core.memory``) is
    that module's own and is left alone.
    """
    states = _core_connection_states()
    saved = [
        (state, {field: state[field] for field in _CORE_CONNECTION_FIELDS if field in state})
        for state in states
    ]
    try:
        for state in states:
            for field in _CORE_CONNECTION_FIELDS:
                state.pop(field, None)
        yield
    except BaseException:
        kept = [fields.get("conn") for _, fields in saved]
        kept += [s.get("conn") for s in _core_connection_states() if all(s is not d for d in states)]
        created = []
        for state in states:
            conn = state.get("conn")
            if conn is not None and all(conn is not other for other in kept + created):
                created.append(conn)
        for conn in created:
            for release in (conn.rollback, conn.close):
                try:
                    release()
                except Exception:  # close() still ends the transaction
                    logger.debug("failed-init connection release failed", exc_info=True)
        raise
    finally:
        for state, fields in saved:
            for field in _CORE_CONNECTION_FIELDS:
                state.pop(field, None)
            state.update(fields)


def _forget_with_episodic_fallback(beam: Any, memory_id: str) -> bool:
    """Forget from working memory, then episodic memory when supported."""
    ok = beam.forget_working(memory_id)
    if not ok:
        # Older core releases do not expose the episodic forget method.
        forget_episodic = getattr(beam, "forget_episodic", None)
        if forget_episodic is not None:
            ok = forget_episodic(memory_id)
    return bool(ok)


def _get_triple_module():
    from mnemosyne.core.triples import add_triple, query_triples
    return add_triple, query_triples


def _sync_turn_user_limit() -> int:
    """Return the per-turn user content truncation limit.

    ``0`` means no truncation. Defaults to 500 characters for backward
    compatibility. Set ``MNEMOSYNE_SYNC_TURN_USER_LIMIT`` to override.
    """
    raw = os.environ.get("MNEMOSYNE_SYNC_TURN_USER_LIMIT", "500").strip()
    try:
        return max(0, int(raw))
    except ValueError:
        logger.warning(
            "Invalid MNEMOSYNE_SYNC_TURN_USER_LIMIT=%r; using default 500",
            raw,
        )
        return 500


def _sync_turn_assistant_limit() -> int:
    """Return the per-turn assistant content truncation limit.

    ``0`` means no truncation. Defaults to 800 characters for backward
    compatibility. Set ``MNEMOSYNE_SYNC_TURN_ASSISTANT_LIMIT`` to override.
    """
    raw = os.environ.get("MNEMOSYNE_SYNC_TURN_ASSISTANT_LIMIT", "800").strip()
    try:
        return max(0, int(raw))
    except ValueError:
        logger.warning(
            "Invalid MNEMOSYNE_SYNC_TURN_ASSISTANT_LIMIT=%r; using default 800",
            raw,
        )
        return 800


# Interrupted-note boundary: the note bracket plus its "The interrupted request was:]" cut point
_HERMES_INTERRUPTED_BOUNDARY = re.compile(r"^\[System\s+note:\s+(?:Your|The)\s+previous\s+turn\s+was\s+interrupted[^\]]*?The\s+interrupted\s+request\s+was:\]\s*", re.IGNORECASE)

# Authentic Hermes machine notice and strippable prefix patterns
_HERMES_AUTHENTIC_SYSTEM_NOTES: Tuple[re.Pattern, ...] = (
    re.compile(r"^\[System\s+note:\s+(?:Your|The)\s+previous\s+turn\s+was\s+interrupted[^\]]*\]\s*", re.IGNORECASE),
    re.compile(r"^\[System\s+note:\s+(?:The\s+)?user\s+switched\s+models[^\]]*\]\s*", re.IGNORECASE),
    re.compile(r"^\[System\s+note:\s+(?:(?:The\s+)?(?:user's\s+)?(?:previous\s+(?:gateway\s+)?session|session\s+was\s+automatically\s+reset)|(?:The\s+)?previous\s+gateway\s+session|gateway\s+(?:session\s+)?(?:restart|was\s+restarted)|A\s+new\s+message\s+has\s+arrived)[^\]]*\]\s*", re.IGNORECASE),
    re.compile(r"^\[System\s+note:\s+(?:You\s+are\s+working\s+in\s+an\s+isolated\s+git\s+worktree|The\s+user\s+(?:invoked\s+/browser|has\s+disconnected\s+the\s+browser))[^\]]*\]\s*", re.IGNORECASE),
    re.compile(r"^\[System\s+note:\s+The\s+following\s+is\s+recalled\s+memory\s+context[^\]]*\]\s*", re.IGNORECASE),
    re.compile(r"^\[System\s+note:\s+This\s+is\s+the\s+user's\s+very\s+first\s+message\s+ever[^\]]*\]\s*", re.IGNORECASE),
    re.compile(r"^\[System\s+note:\s+This\s+\w+\s+had\s+an\s+earlier\s+Hermes\s+session[^\]]*\]\s*", re.IGNORECASE),
)

# The scheduler quotes tokens such as "[SILENT]" inside the header, so one level
# of bracket pairs is part of the header, not its end.
_HERMES_CRON_HEADER_PATTERN: re.Pattern = re.compile(
    r"^\[IMPORTANT:\s+You\s+are\s+running\s+as\s+a\s+scheduled\s+cron\s+job\b[^\[\]]*(?:\[[^\[\]]*\][^\[\]]*)*\]\s*",
    re.IGNORECASE,
)
_HERMES_CRON_REPLY_PATTERN: re.Pattern = re.compile(
    r"^\[Replying\s+to:\s+\"Cronjob\s+Response:[^\"]*\"\s*\]\s*",
    re.IGNORECASE,
)
_HERMES_MCP_RELOAD_PATTERN: re.Pattern = re.compile(
    r"^\[IMPORTANT:\s+MCP\s+servers\s+have\s+been\s+reloaded\b[^\]]*\]\s*",
    re.IGNORECASE,
)
_HERMES_WATCH_STATUS_PATTERN: re.Pattern = re.compile(
    r"^\[IMPORTANT:\s+(?:Watch\s+pattern\s+for\s+process\s+[\w.-]+\s+disabled|Watch-pattern\s+overflow:|Watch-pattern\s+notifications\s+resumed\.)[^\]]*\]\s*",
    re.IGNORECASE,
)
_HERMES_MULTI_PROCESS_PATTERN: re.Pattern = re.compile(
    r"^\[IMPORTANT:\s+\d+\s+background\s+processes?\s+completed\b.*?\]\s*$",
    re.IGNORECASE | re.DOTALL,
)
_HERMES_SKILL_PRELOADED_PATTERN: re.Pattern = re.compile(
    r'^\[IMPORTANT:\s+The\s+user\s+launched\s+this\s+(?:CLI\s+)?session\s+with\s+the\s+(?:"[^"\r\n\]]+"|\'[^\'\r\n\]]+\')\s+skill\s+preloaded(?:\.[^\]?\r\n]*|\s*)\]\s*',
    re.IGNORECASE,
)

_HERMES_AUTHENTIC_MACHINE_PATTERNS: Tuple[re.Pattern, ...] = (
    *_HERMES_AUTHENTIC_SYSTEM_NOTES,
    _HERMES_CRON_HEADER_PATTERN,
    _HERMES_CRON_REPLY_PATTERN,
    _HERMES_MCP_RELOAD_PATTERN,
    _HERMES_WATCH_STATUS_PATTERN,
    _HERMES_MULTI_PROCESS_PATTERN,
    _HERMES_SKILL_PRELOADED_PATTERN,
)



def _is_conversational_inquiry(text: str) -> bool:
    """Best-effort check if text has the shape of a conversational inquiry."""
    t = text.strip()
    if "?" in t:
        return True
    lower = t.lower()
    if re.search(r"\b(explain|what does|what is|meaning of)\b", lower):
        return True
    inquiry_starters = (
        "what", "why", "how", "when", "where", "who", "which",
        "can you", "could you", "please", "explain", "tell me",
        "check", "is this", "is there", "show me", "did you",
        "do we", "should we", "would you",
    )
    for starter in inquiry_starters:
        if lower.startswith(starter) or f" {starter} " in lower:
            return True
    return False


def _sanitize_hermes_machine_envelope_core(user_content: str) -> Optional[str]:
    """Best-effort text-only sanitization of Hermes machine-generated envelopes.

    Filters synthetic execution notices (background processes, cron preambles,
    delegation completions, compaction handoffs, preloaded CLI skills) from
    autosave in sync_turn().
    Filtering is explicitly best-effort rather than an origin guarantee;
    ambiguous input and genuine human questions quoting notice terms are
    preserved conservatively.

    Returns:
        - None if user_content is purely a machine-generated notice (autosave should be skipped).
        - Cleaned human prompt string if user_content contained machine notice envelopes followed
          by a genuine user prompt (e.g. process notification or interrupted prompt preceding human input).
        - Unmodified user_content if it is genuine user input or ambiguous mixed input.
    """
    text = (user_content or "").strip()
    if not text:
        return ""

    # Interrupted prompt: cut only at the note's own boundary, never inside later human text.
    m = _HERMES_INTERRUPTED_BOUNDARY.match(text)
    if m:
        tail = text[m.end():].strip()
        if tail:
            return _sanitize_hermes_machine_envelope(tail)

    # 1. Strippable envelope prefixes in mixed turns (cron preamble, cron reply, authentic system notes, MCP reload)
    changed = True
    while changed:
        changed = False
        m = _HERMES_CRON_HEADER_PATTERN.match(text)
        if m:
            text = text[m.end():].strip()
            changed = True
            continue
        m = _HERMES_CRON_REPLY_PATTERN.match(text)
        if m:
            text = text[m.end():].strip()
            changed = True
            continue
        m = _HERMES_MCP_RELOAD_PATTERN.match(text)
        if m:
            text = text[m.end():].strip()
            changed = True
            continue
        m = _HERMES_WATCH_STATUS_PATTERN.match(text)
        if m:
            text = text[m.end():].strip()
            changed = True
            continue
        for pat in _HERMES_AUTHENTIC_SYSTEM_NOTES:
            m = pat.match(text)
            if m:
                text = text[m.end():].strip()
                changed = True
                break

    if not text:
        return None

    # 2. Context compaction & summary handoffs
    if re.match(r"^\[CONTEXT\s+COMPACTION\b", text, re.IGNORECASE):
        # A genuine user question inquiring about context compaction
        if "?" in text and "Earlier turns were compacted" not in text:
            return text
        for end_marker in (
            "--- END OF CONTEXT SUMMARY — respond to the message below, not the summary above ---",
            "--- END OF CONTEXT SUMMARY",
        ):
            if end_marker in text:
                tail = text.split(end_marker, 1)[1].strip()
                return _sanitize_hermes_machine_envelope(tail) if tail else None
        return None

    if re.match(r"^\[CONTEXT\s+SUMMARY\]\s*:", text, re.IGNORECASE):
        after_prefix = text[text.find(":") + 1:].strip()
        if _is_conversational_inquiry(after_prefix) and "\n\n" not in after_prefix and len(after_prefix) < 200:
            return text
        if "\n\n" in after_prefix:
            tail = after_prefix.split("\n\n", 1)[1].strip()
            if tail:
                return _sanitize_hermes_machine_envelope(tail)
        return None

    if re.match(r"^\[PRIOR\s+CONTEXT\b", text, re.IGNORECASE):
        if "?" in text and "for reference only; not a new message" not in text:
            return text
        for end_marker in (
            "--- END OF CONTEXT SUMMARY — respond to the message below, not the summary above ---",
            "--- END OF CONTEXT SUMMARY",
            "[END OF PRIOR CONTEXT — COMPACTION SUMMARY BELOW]",
        ):
            if end_marker in text:
                tail = text.split(end_marker, 1)[1].strip()
                if "--- END OF CONTEXT SUMMARY" in tail:
                    tail = tail.split("--- END OF CONTEXT SUMMARY", 1)[1].removeprefix(" — respond to the message below, not the summary above ---").strip()
                return _sanitize_hermes_machine_envelope(tail) if tail else None
        if "\n\n" in text:
            tail = text.split("\n\n", 1)[1].strip()
            if tail:
                return _sanitize_hermes_machine_envelope(tail)
        return None

    if re.match(r"^\[Your\s+active\s+task\s+list\s+was\s+preserved\b", text, re.IGNORECASE):
        if "?" in text and "across context compression" not in text:
            return text
        if "\n\n" in text:
            tail = text.split("\n\n", 1)[1].strip()
            if tail:
                return _sanitize_hermes_machine_envelope(tail)
        return None

    if re.match(r"^\[Planning\s+state\s+preserved\b", text, re.IGNORECASE):
        if "?" in text:
            return text
        if "\n\n" in text:
            tail = text.split("\n\n", 1)[1].strip()
            if tail:
                return _sanitize_hermes_machine_envelope(tail)
        return None

    # 3. Async delegation notices
    is_deleg = (
        re.match(r"^\[ASYNC\s+(?:DELEGATION\s+)?(?:BATCH\s+)?(?:COMPLETE|TASK\s+FAILED)\b", text, re.IGNORECASE)
        or re.match(r"^\[IMPORTANT:\s+\d+\s+background\s+subagent\s+delegations\s+completed\b", text, re.IGNORECASE)
        or re.match(r"^\s*A\s+background\s+(?:fan-out\s+of\s+\d+\s+subagent\(s\)|subagent)\s+you\s+dispatched\s+earlier\s+has\s+finished\.", text, re.IGNORECASE)
    )
    if is_deleg:
        # Check authentic delegation prose notice with prompt
        m_prose = re.match(r"^\s*A\s+background\s+(?:fan-out\s+of\s+\d+\s+subagent\(s\)|subagent)\s+you\s+dispatched\s+earlier\s+has\s+finished\.(?:\s+You\s+may\s+have\s+moved\s+on\.)?\s*", text, re.IGNORECASE)
        if m_prose:
            tail = text[m_prose.end():].strip()
            if tail:
                return _sanitize_hermes_machine_envelope(tail)
            return None
        if "[System note:" in text:
            tail = "[System note:" + text.split("[System note:")[-1]
            return _sanitize_hermes_machine_envelope(tail)
        # Authentic delegation notice without trailing prompt
        if ("dispatched earlier has finished" in text or "Dispatched:" in text or "Original goal:" in text or "Role:" in text or "--- RESULT ---" in text or "--- ERROR ---" in text or "Treat these results as one completion batch" in text or text.endswith("]")):
            return None
        return text

    # 4. Background process completion / watch notification
    is_proc = re.match(r"^\[IMPORTANT:\s+Background\s+process\s+[\w.-]+\s+(?:completed|exited|terminated|matched|failed|marked)\b", text, re.IGNORECASE)
    if is_proc:
        # Authentic process notice with Command and Output
        if "Command:" in text and ("Output:" in text or "Matched output:" in text):
            if text.endswith("]"):
                return None
            idx = text.rfind("]\n")
            if idx != -1:
                tail = text[idx + 1:].strip()
                # ponytail: a payload-shaped tail is machine output, never a human prompt
                if tail and not tail.startswith(("Command:", "Output:", "Matched output:")):
                    return _sanitize_hermes_machine_envelope(tail)
            return None
        # Short mock/test notice, e.g. "[IMPORTANT: Background process job completed]\nPlease summarize..."
        if "]\n" in text:
            idx = text.find("]\n")
            tail = text[idx + 1:].strip()
            if tail:
                return _sanitize_hermes_machine_envelope(tail)
        if text.endswith("]"):
            if "?" in text:
                return text
            return None
        return text

    if _HERMES_MULTI_PROCESS_PATTERN.match(text):
        return None

    # 5. Preloaded CLI skill envelope (banner + full skill body without an explicit end delimiter)
    if _HERMES_SKILL_PRELOADED_PATTERN.match(text):
        return None

    return text

# ponytail: single guard over every `return None` branch: a notice-shaped input the
# sanitizer would drop is kept when its header/rest is an explicit inquiry and carries no
# machine payload (Output/Command/RESULT). Narrow by design; ambiguous input stays conservative.
_HERMES_PAYLOAD_MARKERS = ("Output:", "Matched output:", "Command:", "--- RESULT ---", "--- ERROR ---")


def _is_human_inquiry_envelope(text: str) -> bool:
    m = re.match(r"^\[([^\]]*)\]\s*(.*)$", text, re.DOTALL)
    if not m or any(p in text for p in _HERMES_PAYLOAD_MARKERS):
        return False
    # ponytail: task list snapshot items are machine output, not human inquiry
    if re.match(r"^\s*-\s*\[[ xX]\]", m.group(2)):
        return False
    # ponytail: text inside a recognized authentic machine notice must never override rejection
    if any(pat.match(text) for pat in _HERMES_AUTHENTIC_MACHINE_PATTERNS):
        return False
    header, rest = m.group(1), m.group(2).strip()
    if rest and any(pat.match(rest) for pat in _HERMES_AUTHENTIC_MACHINE_PATTERNS):
        return False
    return _is_conversational_inquiry(header) or (bool(rest) and _is_conversational_inquiry(rest))


def _sanitize_hermes_machine_envelope(user_content: str) -> Optional[str]:
    """Wrapper: keep explicit human inquiries that the core pass would drop."""
    text = (user_content or "").strip()
    result = _sanitize_hermes_machine_envelope_core(text)
    if result is None and text and _is_human_inquiry_envelope(text):
        return text
    return result


def _sanitize_prefetch_query(query: str) -> str:
    """Use core's shared sanitizer lazily to preserve diagnostic CLI imports."""
    from mnemosyne.core.query_sanitize import sanitize_prefetch_query

    return sanitize_prefetch_query(query)


# Tool schemas
# ---------------------------------------------------------------------------

REMEMBER_SCHEMA = {
    "name": "mnemosyne_remember",
    "description": (
        "Store a durable memory in Mnemosyne. Use for bulk durable facts, preferences, "
        "identity, insights, or context that should persist across sessions. Small standing "
        "rules and context anchors may stay in the always-injected memory tier instead. Higher importance "
        "(0.0-1.0) surfaces the memory more often. Use scope='global' for user-level "
        "facts; scope='session' for conversation-specific context. Use valid_until "
        "(ISO date YYYY-MM-DD) for time-bound facts. Use extract_entities=True to "
        "extract named entities for fuzzy recall (e.g. 'Abdias' and 'Abdias J.' will match). "
        "Use extract=True to also pull subject-predicate-object fact triples via LLM "
        "for fact-aware recall. Use veracity to tag confidence: 'stated' for direct "
        "user assertions, 'tool' for deterministic tool output, 'inferred' for derived "
        "guesses; 'unknown' (default) gets no recall boost."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "content": {"type": "string", "description": "The memory content to store."},
            "importance": {"type": "number", "description": "Importance 0.0-1.0. Default 0.5.", "default": 0.5},
            "source": {"type": "string", "description": "Source tag: preference, fact, insight, identity, task, etc.", "default": "user"},
            "scope": {"type": "string", "description": "'session' (default) or 'global'.", "default": "session"},
            "valid_until": {"type": "string", "description": "Optional expiry date YYYY-MM-DD.", "default": ""},
            "extract_entities": {"type": "boolean", "description": "Extract named entities for fuzzy recall. Default False.", "default": False},
            "extract": {"type": "boolean", "description": "Extract subject-predicate-object fact triples via LLM for fact-aware recall. Default False.", "default": False},
            "metadata": {"type": "object", "description": "Optional dict of additional fields (source_doc, tags, page, etc.). Default empty.", "default": {}},
            "veracity": {"type": "string", "description": "Confidence label: 'stated' | 'inferred' | 'tool' | 'imported' | 'unknown'. Default 'unknown'.", "default": "unknown"},
            "author_id": {"type": "string", "description": "Per-write author stamp. Overrides MNEMOSYNE_AUTHOR_ID for this row; the beam's read identity is never modified."},
            "author_type": {"type": "string", "description": "Per-write author type stamp. Overrides MNEMOSYNE_AUTHOR_TYPE for this row."},
        },
        "required": ["content"],
    },
}

RECALL_SCHEMA = {
    "name": "mnemosyne_recall",
    "description": (
        "Search Mnemosyne for relevant memories. Uses hybrid ranking: by default "
        "50% vector similarity + 30% FTS5 text rank + 20% importance + optional "
        "temporal boost. Tune the per-query weights via vec_weight, fts_weight, "
        "importance_weight (omit or pass null to resolve config.yaml, then environment variables, "
        "then built-in defaults). Optional write-date, source, veracity, and memory_type filters "
        "narrow ordinary memories; structured MEMORIA supplements remain eligible alongside "
        "filtered rows. Returns ranked results."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Natural language query."},
            "limit": {"type": "integer", "description": "Max results. Default 5.", "default": 5},
            "temporal_weight": {
                "type": "number",
                "description": "How much to boost recent memories (0.0 = ignore time, 0.2 = mild recency bias, 0.5 = strong recency bias). Default 0.0.",
                "default": 0.0,
            },
            "query_time": {
                "type": "string",
                "description": "ISO timestamp to treat as 'now' for temporal scoring. Default is current time.",
                "default": "",
            },
            "temporal_halflife": {
                "type": "number",
                "description": "Hours until temporal boost decays by half. Default 24. Lower = faster decay.",
                "default": 24,
            },
            "vec_weight": {
                "type": ["number", "null"],
                "description": "Vector similarity weight in hybrid scoring. Omit (or pass null) to resolve config.yaml, then MNEMOSYNE_VEC_WEIGHT, then built-in default 0.5.",
            },
            "fts_weight": {
                "type": ["number", "null"],
                "description": "Full-text search weight in hybrid scoring. Omit (or pass null) to resolve config.yaml, then MNEMOSYNE_FTS_WEIGHT, then built-in default 0.3.",
            },
            "importance_weight": {
                "type": ["number", "null"],
                "description": "Importance score weight in hybrid scoring. Omit (or pass null) to resolve config.yaml, then MNEMOSYNE_IMPORTANCE_WEIGHT, then built-in default 0.2.",
            },
            "explain": {
                "type": "boolean",
                "description": "If true, return a structured per-query recall explain trace. Default false.",
                "default": False,
            },
            "from_date": {
                "type": "string",
                "description": "Optional YYYY-MM-DD lower bound (inclusive) on when the memory was WRITTEN (its timestamp), not on the date its content talks about.",
            },
            "to_date": {
                "type": "string",
                "description": "Optional YYYY-MM-DD upper bound (inclusive) on when the memory was WRITTEN (its timestamp).",
            },
            "source": {
                "type": "string",
                "description": "Optional exact match on the source tag given at write time, i.e. WHY it was stored (e.g. decision, preference, insight, fact, task). Not the content type.",
            },
            "veracity": {
                "type": "string",
                "description": "Optional exact match on the confidence label recorded at write time: 'stated' | 'inferred' | 'tool' | 'imported' | 'unknown'. Applies to ordinary memories; structured MEMORIA supplements remain eligible.",
            },
            "memory_type": {
                "type": "string",
                "description": "Optional exact match on WHAT the content is classified as (e.g. fact, preference, decision, commitment, goal, event, instruction, relationship, context, learning, observation, error, artifact, unknown). Distinct from source (why it was stored). Applies to ordinary memories; structured MEMORIA supplements remain eligible.",
            },
        },
        "required": ["query"],
    },
}

SHARED_REMEMBER_SCHEMA = {
    "name": "mnemosyne_shared_remember",
    "description": (
        "Store compact cross-agent surface memory in a dedicated shared Mnemosyne DB. "
        "Use only for stable user/system/workflow metadata or general preferences. "
        "Normal mnemosyne_remember writes stay private."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "content": {"type": "string", "description": "Surface memory content to store."},
            "kind": {"type": "string", "description": "meta | preference | correction | identity", "default": "meta"},
            "importance": {"type": "number", "description": "Importance 0.0-1.0. Default 0.8.", "default": 0.8},
            "veracity": {"type": "string", "description": "stated | inferred | tool | imported | unknown", "default": "unknown"},
            "metadata": {"type": "object", "description": "Optional metadata object.", "default": {}},
            "author_id": {"type": "string", "description": "Per-write author stamp. Overrides MNEMOSYNE_AUTHOR_ID for this row; the beam's read identity is never modified."},
            "author_type": {"type": "string", "description": "Per-write author type stamp. Overrides MNEMOSYNE_AUTHOR_TYPE for this row."},
        },
        "required": ["content"],
    },
}

SHARED_RECALL_SCHEMA = {
    "name": "mnemosyne_shared_recall",
    "description": "Search only the shared Mnemosyne surface DB.",
    "parameters": {
        "type": "object",
        "properties": {
            "query": {"type": "string"},
            "limit": {"type": "integer", "default": 5},
        },
        "required": ["query"],
    },
}

SHARED_FORGET_SCHEMA = {
    "name": "mnemosyne_shared_forget",
    "description": "Delete one working shared-surface memory by exact ID.",
    "parameters": {
        "type": "object",
        "properties": {"memory_id": {"type": "string"}},
        "required": ["memory_id"],
    },
}

SHARED_STATS_SCHEMA = {
    "name": "mnemosyne_shared_stats",
    "description": "Return shared surface DB path and counts.",
    "parameters": {"type": "object", "properties": {}},
}

SLEEP_SCHEMA = {
    "name": "mnemosyne_sleep",
    "description": (
        "Run the Mnemosyne consolidation cycle. Compresses old working memories "
        "into episodic summaries. Call after long sessions or when memory feels stale. "
        "Set all_sessions=true to consolidate eligible old working memories across inactive sessions."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "all_sessions": {
                "type": "boolean",
                "description": "If true, consolidate eligible old working memories across all sessions instead of only the current session.",
                "default": False,
            },
            "dry_run": {
                "type": "boolean",
                "description": "If true, report what would be consolidated without writing changes.",
                "default": False,
            },
            "force": {
                "type": "boolean",
                "description": "If true, skip the age threshold and consolidate all non-consolidated working memories immediately.",
                "default": False,
            },
        },
    },
}

CROSS_SESSION_RESOLVE_SCHEMA = {
    "name": "mnemosyne_resolve_conflicts",
    "description": (
        "Resolve factual contradictions among global-scope memories across "
        "sessions. Marks the stale (older) copy superseded so recall and "
        "prefetch stop presenting the outdated and current versions together, "
        "while preserving history. Requires MNEMOSYNE_CROSS_SESSION_CONFLICT_RESOLUTION=1."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "dry_run": {
                "type": "boolean",
                "description": "If true, preview resolution without superseding memories or emitting an apply audit. LLM evaluation may still write cost records.",
                "default": False,
            },
            "llm_eval": {
                "type": "boolean",
                "description": (
                    "Only meaningful with dry_run=true: run LLM verification on "
                    "flagged pairs without superseding memories. Can incur costs "
                    "and write cost records; reserves one reflection call and "
                    "obeys cron/budget guards. Overrides the LLM detection flag "
                    "for preview, not the cross-session gate. Default false "
                    "keeps the dry run deterministic (no LLM calls or reservation)."
                ),
                "default": False,
            },
        },
    },
}

STATS_SCHEMA = {
    "name": "mnemosyne_stats",
    "description": "Return Mnemosyne memory statistics: working count, episodic count, BEAM tiers.",
    "parameters": {
        "type": "object",
        "properties": {}
    }
}

INVALIDATE_SCHEMA = {
    "name": "mnemosyne_invalidate",
    "description": (
        "Mark a memory as expired or superseded. Provide memory_id from recall results. "
        "Optionally provide replacement_id to chain old to new."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "memory_id": {"type": "string", "description": "ID of memory to invalidate."},
            "replacement_id": {"type": "string", "description": "Optional new memory that replaces this one.", "default": ""},
            "bank": {"type": "string", "enum": ["private", "surface"], "description": "Which store holds the memory: 'private' (this profile's own memory) or 'surface' (the shared cross-agent surface DB). Default 'private'; ids beginning with 'sf_' auto-route to surface.", "default": "private"},
        },
        "required": ["memory_id"],
    },
}

VALIDATE_SCHEMA = {
    "name": "mnemosyne_validate",
    "description": (
        "Attest, update, or invalidate a memory the caller did not necessarily author. "
        "Supports collaborative ownership: any agent can validate any memory in either "
        "the private bank or the shared surface. The original author is preserved; "
        "validator + validated_at are updated to record the most recent attester. "
        "A 3-entry ring buffer keeps lightweight history. "
        "Actions: 'attest' (confirm correctness), 'update' (replace content), "
        "'invalidate' (mark superseded), 'delete' (remove)."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "memory_id": {"type": "string", "description": "ID of memory to validate."},
            "action": {
                "type": "string",
                "enum": ["attest", "update", "invalidate", "delete"],
                "description": "What kind of validation to record.",
            },
            "validator": {
                "type": "string",
                "description": "Agent identifier performing the validation. Defaults to the caller's agent_identity if not set.",
                "default": "",
            },
            "new_content": {
                "type": "string",
                "description": "New content (only used with action='update').",
                "default": "",
            },
            "note": {
                "type": "string",
                "description": "Optional reason or evidence for this validation.",
                "default": "",
            },
            "store": {
                "type": "string",
                "enum": ["private", "surface"],
                "description": "Which store holds the memory: 'private' (this profile's own memory) or 'surface' (the shared cross-agent surface). Default 'private'.",
                "default": "private",
            },
            "bank": {
                "type": "string",
                "enum": ["private", "surface"],
                "description": "Deprecated alias for 'store'. Accepted until 5.0; pass 'store' instead.",
            },
        },
        "required": ["memory_id", "action"],
    },
}

REMEMBER_MEDIA_SCHEMA = {
    "name": "mnemosyne_remember_media",
    "description": (
        "Remember a piece of media: an image, audio clip, video or document. It is "
        "registered by reference and, when media understanding is enabled, turned into "
        "located text memories (captions, timed transcript lines, timed video shots, "
        "document passages by page) that mnemosyne_recall finds like any other memory. "
        "Pass an https:// URL, a data: URI, a blob:// reference, or an absolute local "
        "path inside MNEMOSYNE_MEDIA_ALLOWED_PATHS. Status 'unavailable' is a success: "
        "the media was registered but nothing described it (no model configured, or "
        "understanding is off)."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "ref": {
                "type": "string",
                "description": "https:// URL, data: URI, blob://sha256/... reference, or an absolute local path inside MNEMOSYNE_MEDIA_ALLOWED_PATHS.",
            },
            "modality": {
                "type": "string",
                "enum": ["image", "video", "audio", "document"],
                "description": "Override the modality inferred from the extension or mime type.",
            },
            "mime": {"type": "string", "description": "Media type, e.g. image/png. Optional."},
            "title": {"type": "string", "description": "Short human title for the media. Optional."},
            "hint": {
                "type": "string",
                "description": (
                    "Guidance for the describer. For the OpenAI-compatible image adapter, "
                    "a non-empty hint replaces the entire prompt; it is not appended. "
                    "The caller must include instructions for the expected JSON response "
                    "(summary and moments). An empty or omitted hint uses the configured "
                    "or default prompt template."
                ),
            },
            "max_moments": {
                "type": "integer",
                "minimum": 1,
                "maximum": 100,
                "description": "Cap on memories created from this media. Default from MNEMOSYNE_MODALITY_MAX_MOMENTS.",
            },
            "importance": {"type": "number", "minimum": 0, "maximum": 1, "default": 0.5},
            "scope": {"type": "string", "enum": ["session", "global"], "description": "Defaults to the configured scope."},
        },
        "required": ["ref"],
    },
}


GET_SCHEMA = {
    "name": "mnemosyne_get",
    "description": (
        "Retrieve a single memory by its primary key. Pure read, no side effects. "
        "No semantic search. Returns the exact memory with the given ID or None. "
        "Use this when you already know the memory ID from a previous recall response."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "memory_id": {"type": "string", "description": "The memory ID to retrieve."},
        },
        "required": ["memory_id"],
    },
}

TRIPLE_ADD_SCHEMA = {
    "name": "mnemosyne_triple_add",
    "description": (
        "Add a temporal fact triple (subject, predicate, object) to the knowledge graph. "
        "Example: ('user', 'prefers', 'neovim'). Use for structured relationships. "
        "By default a new triple supersedes any prior fact with the same subject+predicate; "
        "set supersede=false for multi-valued facts that should coexist "
        "(e.g. ('user','speaks','English') and ('user','speaks','Spanish'))."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "subject": {"type": "string"},
            "predicate": {"type": "string"},
            "object": {"type": "string"},
            "valid_from": {"type": "string", "description": "ISO date YYYY-MM-DD", "default": ""},
            "valid_until": {"type": "string", "description": "Optional ISO expiry date YYYY-MM-DD.", "default": ""},
            "source": {"type": "string", "description": "Provenance label.", "default": ""},
            "confidence": {"type": "number", "description": "0.0-1.0 (default 1.0).", "default": 1.0},
            "supersede": {"type": "boolean", "description": "If false, do not close prior same subject+predicate triples (multi-valued).", "default": True},
        },
        "required": ["subject", "predicate", "object"],
    },
}

TRIPLE_END_SCHEMA = {
    "name": "mnemosyne_triple_end",
    "description": (
        "Expire a fact in the knowledge graph WITHOUT replacing it (e.g. a relationship "
        "that simply ended). Closes all open triples for subject+predicate, or only the one "
        "matching object when given. Use mnemosyne_triple_add instead when a new value replaces the old."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "subject": {"type": "string"},
            "predicate": {"type": "string"},
            "object": {"type": "string", "description": "Optional: end only this exact triple; omit to end all open subject+predicate triples.", "default": ""},
            "valid_until": {"type": "string", "description": "ISO date YYYY-MM-DD the fact ended (default: today).", "default": ""},
        },
        "required": ["subject", "predicate"],
    },
}

TRIPLE_QUERY_SCHEMA = {
    "name": "mnemosyne_triple_query",
    "description": (
        "Query the temporal knowledge graph for facts matching subject/predicate/object patterns. "
        "Subject match is case-insensitive. Pass as_of to query facts valid on a past date."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "subject": {"type": "string", "default": ""},
            "predicate": {"type": "string", "default": ""},
            "object": {"type": "string", "default": ""},
            "as_of": {"type": "string", "description": "ISO date YYYY-MM-DD; query facts valid as of this date (default: today).", "default": ""},
        },
    },
}

REMEMBER_CANONICAL_SCHEMA = {
    "name": "mnemosyne_remember_canonical",
    "description": (
        "Store a CANONICAL (single-source-of-truth) self-fact for the current "
        "profile. Each (category, name) slot holds exactly one current value: "
        "restating the same body is a no-op, and a new body supersedes the old "
        "one (kept as history). Use for stable identity cards — name, voice, "
        "stable preferences, relationships — that must not contradict themselves "
        "over time. Scoped privately to this profile. For relational facts use "
        "mnemosyne_triple_add; for episodic recall use mnemosyne_remember."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "category": {"type": "string", "description": "Slot group, e.g. 'identity', 'voice', 'preference'"},
            "name": {"type": "string", "description": "Slot key within the category, e.g. 'name', 'pronouns'"},
            "body": {"type": "string", "description": "The authoritative free-text value for this slot"},
            "source": {"type": "string", "description": "Optional provenance label", "default": ""},
            "confidence": {"type": "number", "description": "Optional 0..1 confidence", "default": 1.0},
        },
        "required": ["category", "name", "body"],
    },
}

RECALL_CANONICAL_SCHEMA = {
    "name": "mnemosyne_recall_canonical",
    "description": (
        "Read CANONICAL self-facts for the current profile. With category+name: "
        "return the single authoritative value for that slot. With category "
        "only: list that category's slots. With query: substring-search the "
        "profile's canonical values. With nothing: list all canonical slots. "
        "Set include_history=true to also return superseded versions of a slot."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "category": {"type": "string", "default": ""},
            "name": {"type": "string", "default": ""},
            "query": {"type": "string", "description": "Substring search across the profile's canonical values", "default": ""},
            "include_history": {"type": "boolean", "description": "Include superseded versions (requires category+name)", "default": False},
            "limit": {"type": "integer", "description": "Max results for query/list modes", "default": 10},
        },
    },
}

FORGET_CANONICAL_SCHEMA = {
    "name": "mnemosyne_forget_canonical",
    "description": (
        "Retire a CANONICAL self-fact slot for the current profile. "
        "Stamps valid_until on the current row, preserving it as history. "
        "Returns whether a current row was retired. Nothing is deleted. "
        "Use this to remove a canonical fact (e.g. a stale preference or identity)."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "category": {"type": "string", "description": "Slot group, e.g. 'identity', 'voice', 'preference'"},
            "name": {"type": "string", "description": "Slot key within the category, e.g. 'name', 'pronouns'"},
        },
        "required": ["category", "name"],
    },
}

APPLY_PENDING_SCHEMA = {
    "name": "mnemosyne_apply_pending",
    "description": (
        "Commit staged pending memory writes to Mnemosyne. "
        "Available only when memory.write_approval is disabled. "
        "When approval is enabled, agent-side replay is rejected and pending "
        "records remain unchanged. This tool is not a trusted human approval path."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "pending_ids": {
                "type": "array",
                "items": {"type": "string"},
                "description": "List of pending record IDs to commit (e.g., ['a1b2c3d4']). From the staged response.",
            },
        },
        "required": ["pending_ids"],
    },
}

MODEL_CARD_SCHEMA = {
    "name": "mnemosyne_model_card",
    "description": (
        "Render current canonical slots as a compact deterministic model card. "
        "Use this for Hindsight-style user, workflow, project, or agent mental-model "
        "summaries when the facts already live in canonical storage. This does not "
        "call an LLM or create a new memory; it is a view over current canonical facts."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "category": {"type": "string", "description": "Canonical category to render, e.g. 'model:user' or 'identity'"},
            "title": {"type": "string", "description": "Optional display title", "default": ""},
            "names": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Optional ordered subset of slot names to include",
                "default": [],
            },
        },
        "required": ["category"],
    },
}

MODEL_REFRESH_SCHEMA = {
    "name": "mnemosyne_model_refresh",
    "description": (
        "Inspect sleep-time LLM-inferred canonical model update outcomes. "
        "Normal behavior is automated during sleep: validated candidates are "
        "auto-applied or auto-rejected by policy. This tool is diagnostic only."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["list"], "default": "list"},
            "status": {"type": "string", "description": "pending, applied, rejected, or all", "default": "all"},
            "limit": {"type": "integer", "description": "Max proposals to list", "default": 20},
        },
    },
}

SCRATCHPAD_WRITE_SCHEMA = {
    "name": "mnemosyne_scratchpad_write",
    "description": "Write a temporary note to the Mnemosyne scratchpad.",
    "parameters": {
        "type": "object",
        "properties": {
            "content": {"type": "string", "description": "Content to write"},
        },
        "required": ["content"],
    },
}

SCRATCHPAD_READ_SCHEMA = {
    "name": "mnemosyne_scratchpad_read",
    "description": "Read the Mnemosyne scratchpad entries.",
    "parameters": {"type": "object", "properties": {}},
}

SCRATCHPAD_CLEAR_SCHEMA = {
    "name": "mnemosyne_scratchpad_clear",
    "description": "Clear all entries from the Mnemosyne scratchpad.",
    "parameters": {"type": "object", "properties": {}},
}

EXPORT_SCHEMA = {
    "name": "mnemosyne_export",
    "description": "Export all Mnemosyne memories to a JSON file for backup or migration.",
    "parameters": {
        "type": "object",
        "properties": {
            "output_path": {
                "type": "string",
                "description": "File path to write the export JSON (e.g., /tmp/mnemosyne_backup.json)",
            },
        },
        "required": ["output_path"],
    },
}

UPDATE_SCHEMA = {
    "name": "mnemosyne_update",
    "description": "Update the content or importance of an existing memory by ID.",
    "parameters": {
        "type": "object",
        "properties": {
            "memory_id": {"type": "string", "description": "ID of the memory to update"},
            "content": {"type": "string", "description": "New content for the memory (optional)"},
            "importance": {"type": "number", "description": "New importance from 0.0 to 1.0 (optional)"},
        },
        "required": ["memory_id"],
    },
}

FORGET_SCHEMA = {
    "name": "mnemosyne_forget",
    "description": "Permanently delete a memory by ID.",
    "parameters": {
        "type": "object",
        "properties": {
            "memory_id": {"type": "string", "description": "ID of the memory to delete"},
        },
        "required": ["memory_id"],
    },
}

BATCH_SCHEMA = {
    "name": "mnemosyne_batch",
    "description": (
        "Apply multiple Mnemosyne memory mutations atomically in one tool call. "
        "Supported v1 actions: remember, update, forget, invalidate. "
        "dry_run checks current target eligibility without mutations; not_found hides missing/invisible targets. "
        "It is a snapshot, not ordered simulation or a promise of later apply success. "
        "All operations are validated before mutation; on failure the whole batch rolls back. "
        "Destructive actions require exact memory IDs. Recall/search/canonical/persona/shared-surface operations are not included in v1."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "operations": {
                "type": "array",
                "maxItems": 50,
                "description": "Ordered mutation operations to apply atomically.",
                "items": {
                    "type": "object",
                    "properties": {
                        "action": {"type": "string", "enum": ["remember", "update", "forget", "invalidate"]},
                        "content": {"type": "string"},
                        "memory_id": {"type": "string"},
                        "importance": {"type": "number"},
                        "source": {"type": "string"},
                        "scope": {"type": "string"},
                        "valid_until": {"type": "string"},
                        "metadata": {"type": "object"},
                        "extract_entities": {"type": "boolean"},
                        "extract": {"type": "boolean"},
                        "veracity": {"type": "string"},
                        "author_id": {"type": "string"},
                        "author_type": {"type": "string"},
                        "replacement_id": {"type": "string"},
                    },
                    "required": ["action"],
                },
            },
            "dry_run": {"type": "boolean", "default": False},
            "bank": {"type": "string"},
            "author_id": {"type": "string"},
            "author_type": {"type": "string"},
            "channel_id": {"type": "string"},
        },
        "required": ["operations"],
    },
}

IMPORT_SCHEMA = {
    "name": "mnemosyne_import",
    "description": "Import Mnemosyne memories from a JSON file or another memory provider (Hindsight, Mem0). Idempotent by default.",
    "parameters": {
        "type": "object",
        "properties": {
            "input_path": {
                "type": "string",
                "description": "File path to read the export JSON from (for file imports)",
            },
            "provider": {
                "type": "string",
                "description": "Provider to import from: 'hindsight', 'mem0'. Requires api_key.",
            },
            "api_key": {
                "type": "string",
                "description": "API key for the source provider (can also be set via env var)",
            },
            "user_id": {
                "type": "string",
                "description": "Filter imported memories by user ID (provider-specific)",
            },
            "agent_id": {
                "type": "string",
                "description": "Filter imported memories by agent ID (provider-specific)",
            },
            "base_url": {
                "type": "string",
                "description": "Base URL for self-hosted provider instances",
            },
            "dry_run": {
                "type": "boolean",
                "description": "If true, validate and transform but don't write any memories",
                "default": False,
            },
            "channel_id": {
                "type": "string",
                "description": "Channel to assign imported memories to",
            },
            "force": {
                "type": "boolean",
                "description": "If true, overwrite existing records instead of skipping",
                "default": False,
            },
        },
    },
}

DIAGNOSE_SCHEMA = {
    "name": "mnemosyne_diagnose",
    "description": "Run PII-safe diagnostics on Mnemosyne installation. Checks dependencies, database state, vector search readiness, and optional vec_working migration coverage. Never includes memory content or API keys.",
    "parameters": {
        "type": "object",
        "properties": {
            "repair_vec_working": {
                "type": "boolean",
                "description": "If true, idempotently backfill missing vec_working rows from memory_embeddings.",
                "default": False,
            },
            "dry_run": {
                "type": "boolean",
                "description": "If true with repair_vec_working, report what would be repaired without writing.",
                "default": False,
            },
        },
    },
}

# These schemas intentionally expose operational surfaces rather than new
# memory-writing behavior: diagnostics lets operators observe recall health,
# while task_progress stores a curated current-state pointer in canonical facts.
# Keeping both as explicit tools prevents silent prompt injection or background
# transcript autosave from becoming the source of truth for task continuity.
RECALL_DIAGNOSTICS_SCHEMA = {
    "name": "mnemosyne_recall_diagnostics",
    "description": (
        "Return recall path diagnostics: per-tier hit counts, fallback rates, "
        "and total call counts. Use to monitor recall health — high fallback "
        "rates indicate weak-signal recall paths dominating. Pass reset=true "
        "to clear counters and start a fresh measurement window."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "reset": {
                "type": "boolean",
                "description": "If true, reset all counters after snapshotting. Default false.",
                "default": False,
            },
        },
    },
}

TASK_PROGRESS_SCHEMA = {
    "name": "mnemosyne_task_progress",
    "description": (
        "Track and recall cross-session task progression. Uses canonical "
        "memory slots with category 'task:progress' to store where you left "
        "off on a specific task. Set a task's current state with "
        "action='set', query the latest state with action='get', list all "
        "tracked tasks with action='list'. This solves the 'where did we "
        "leave off?' problem across sessions — session_search finds old "
        "transcripts, but this gives you the curated current state."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "description": "set | get | list | clear",
                "default": "get",
            },
            "task": {
                "type": "string",
                "description": "Task identifier (e.g. 'pdas-q08', 'mnemo-impl', 'qudomec-deploy'). Required for set/get/clear.",
                "default": "",
            },
            "state": {
                "type": "string",
                "description": "Current task state description. Required for set.",
                "default": "",
            },
            "metadata": {
                "type": "object",
                "description": "Optional metadata (status, next_step, blockers, etc.).",
                "default": {},
            },
        },
        "required": ["action"],
    },
}

GRAPH_QUERY_SCHEMA = {
    "name": "mnemosyne_graph_query",
    "description": "Traverse the memory graph to find memories related to a seed memory. Uses multi-hop BFS through graph_edges with optional edge_type and min_weight filtering.",
    "parameters": {
        "type": "object",
        "properties": {
            "seed_memory_id": {
                "type": "string",
                "description": "Memory ID to start traversal from",
            },
            "max_hops": {
                "type": "integer",
                "description": "Maximum traversal depth (default: 2)",
                "default": 2,
            },
            "edge_type": {
                "type": "string",
                "description": "Filter by edge type (empty = all types, e.g. 'ctx', 'rel', 'syn', 'references', 'caused', 'supersedes')",
                "default": "",
            },
            "min_weight": {
                "type": "number",
                "description": "Minimum edge weight threshold (0.0 to 1.0, default: 0.0 = no filter)",
                "default": 0.0,
            },
        },
        "required": ["seed_memory_id"],
    },
}

GRAPH_LINK_SCHEMA = {
    "name": "mnemosyne_graph_link",
    "description": "Declare a semantic edge between two memories in the graph. Use this to explicitly link related memories so graph traversal finds them.",
    "parameters": {
        "type": "object",
        "properties": {
            "source_id": {
                "type": "string",
                "description": "Source memory ID",
            },
            "target_id": {
                "type": "string",
                "description": "Target memory ID",
            },
            "relationship": {
                "type": "string",
                "description": "Relationship label (e.g. 'references', 'caused', 'supersedes', 'related_to')",
            },
            "weight": {
                "type": "number",
                "description": "Edge weight from 0.0 to 1.0 (default: 0.5)",
                "default": 0.5,
            },
        },
        "required": ["source_id", "target_id", "relationship"],
    },
}

try:
    from hermes_memory_provider.sync_adapter import ALL_SYNC_TOOL_SCHEMAS
except Exception:  # pragma: no cover - sync extras are optional at import time
    ALL_SYNC_TOOL_SCHEMAS = []

try:
    from hermes_memory_provider.persona_tools import (
        PERSONA_PROMOTE_SCHEMA,
        PERSONA_DEMOTE_SCHEMA,
        PERSONA_LIST_SCHEMA,
        PERSONA_REINFORCE_SCHEMA,
    )
    ALL_PERSONA_TOOL_SCHEMAS = [
        PERSONA_PROMOTE_SCHEMA,
        PERSONA_DEMOTE_SCHEMA,
        PERSONA_LIST_SCHEMA,
        PERSONA_REINFORCE_SCHEMA,
    ]
except Exception:  # pragma: no cover - persona extras are optional at import time
    ALL_PERSONA_TOOL_SCHEMAS = []

ALL_TOOL_SCHEMAS = [
    REMEMBER_SCHEMA, RECALL_SCHEMA, SHARED_REMEMBER_SCHEMA, SHARED_RECALL_SCHEMA,
    SHARED_FORGET_SCHEMA, SHARED_STATS_SCHEMA, SLEEP_SCHEMA, CROSS_SESSION_RESOLVE_SCHEMA, STATS_SCHEMA,
    INVALIDATE_SCHEMA, VALIDATE_SCHEMA, GET_SCHEMA, TRIPLE_ADD_SCHEMA, TRIPLE_QUERY_SCHEMA,
    TRIPLE_END_SCHEMA,
    REMEMBER_CANONICAL_SCHEMA, RECALL_CANONICAL_SCHEMA, FORGET_CANONICAL_SCHEMA, APPLY_PENDING_SCHEMA, MODEL_CARD_SCHEMA,
    MODEL_REFRESH_SCHEMA, SCRATCHPAD_WRITE_SCHEMA, SCRATCHPAD_READ_SCHEMA, SCRATCHPAD_CLEAR_SCHEMA,
    EXPORT_SCHEMA, UPDATE_SCHEMA, FORGET_SCHEMA, BATCH_SCHEMA, IMPORT_SCHEMA, DIAGNOSE_SCHEMA,
    RECALL_DIAGNOSTICS_SCHEMA, TASK_PROGRESS_SCHEMA,
    GRAPH_QUERY_SCHEMA, GRAPH_LINK_SCHEMA,
    *ALL_SYNC_TOOL_SCHEMAS,
    *ALL_PERSONA_TOOL_SCHEMAS,
    REMEMBER_MEDIA_SCHEMA,
]


# ---------------------------------------------------------------------------
# MemoryProvider implementation
# ---------------------------------------------------------------------------

try:
    from agent.memory_provider import MemoryProvider
except ImportError:
    # Graceful fallback if ABC not available (shouldn't happen in practice)
    MemoryProvider = object  # type: ignore


def _parse_env_float(key: str, default: float) -> float:
    """Read a float env var, falling back to default on missing or invalid value."""
    val = os.environ.get(key)
    if val is None:
        return default
    try:
        return float(val)
    except (ValueError, TypeError):
        return default


def _coerce_bool(value: Any, default: bool) -> bool:
    """Coerce config/env values to bool while preserving a safe default."""
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    raw = str(value).strip().lower()
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    return default


def _parse_env_bool(key: str, default: bool) -> bool:
    """Read a boolean env var, falling back to default on missing/invalid values."""
    return _coerce_bool(os.environ.get(key), default)


def _coerce_optional_int(value: Any, default: Optional[int]) -> Optional[int]:
    """Coerce config/env values to a non-negative int; negative means unlimited."""
    if value is None:
        return default
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return parsed if parsed >= 0 else None


def _parse_env_optional_int(key: str, default: Optional[int]) -> Optional[int]:
    """Read a non-negative int env var; negative values disable the cap."""
    return _coerce_optional_int(os.environ.get(key), default)


def _ambient_hermes_home() -> str:
    """The Hermes home in effect now, for a Beam initialized without one.

    Core would otherwise resolve it when a consolidation worker starts, which
    may be after the host switched to another profile.
    """
    try:
        from hermes_constants import get_hermes_home

        home = get_hermes_home()
    except Exception:
        home = None
    return str(home or os.environ.get("HERMES_HOME") or Path.home() / ".hermes")


class MnemosyneMemoryProvider(HermesPersonaPromptMixin, MemoryProvider):
    """Mnemosyne native memory — local SQLite with vector + FTS5 hybrid search."""

    # How long on_session_end will wait for sleep/consolidation to finish before
    # giving up and letting the daemon thread continue in the background. Tests
    # may shorten this to keep the suite fast. Override via MNEMOSYNE_SESSION_END_TIMEOUT.
    SESSION_END_SLEEP_TIMEOUT_SECONDS = _parse_env_float("MNEMOSYNE_SESSION_END_TIMEOUT", 15)

    # Auto-sleep thread join timeout. Re-read from env once at class level so
    # it's not re-parsed on every _maybe_auto_sleep call.
    _AUTO_SLEEP_TIMEOUT_SECONDS = _parse_env_float("MNEMOSYNE_AUTO_SLEEP_TIMEOUT", 5)

    _SYNC_TURN_SLOW_THRESHOLD_SECONDS = _parse_env_float("MNEMOSYNE_SYNC_TURN_SLOW_THRESHOLD", 5)

    _VALID_SYNC_ROLES: frozenset = frozenset({"user", "assistant"})
    _WRITE_POLICY_TOOL_NAMES: frozenset = frozenset({
        "mnemosyne_apply_pending",
        "mnemosyne_batch",
        "mnemosyne_forget",
        "mnemosyne_forget_canonical",
        "mnemosyne_graph_link",
        "mnemosyne_import",
        "mnemosyne_invalidate",
        "mnemosyne_model_refresh",
        "mnemosyne_remember",
        "mnemosyne_remember_canonical",
        "mnemosyne_scratchpad_clear",
        "mnemosyne_scratchpad_write",
        "mnemosyne_shared_forget",
        "mnemosyne_shared_remember",
        "mnemosyne_sleep",
        "mnemosyne_sync_pull",
        "mnemosyne_task_progress",
        "mnemosyne_triple_add",
        "mnemosyne_triple_end",
        "mnemosyne_update",
        "mnemosyne_validate",
        "mnemosyne_remember_media",
    })

    def __init__(self):
        # Keep the wrapper alive whenever the provider adopts its BeamMemory.
        # Mnemosyne owns the thread-local connections, so allowing this local
        # wrapper to be garbage-collected would close the provider's beam.
        self._memory: Optional[Any] = None
        self._beam: Optional[Any] = None
        self._surface_beam: Optional[Any] = None
        self._sync_adapter: Optional[Any] = None
        # Coordinates only the shared-surface Beam and adapters that retain it.
        # Adapter construction stays outside this lock; publication validates
        # the generation so provider reinitialization can win without caching a
        # stale adapter.
        self._surface_adapter_lock = threading.RLock()
        self._surface_generation = 0
        self._shared_surface_bank = "surface"
        self._shared_surface_path: Optional[Path] = None
        # When true, mnemosyne_recall merges shared-surface results into the
        # private bank's recall response. Each result is tagged with `bank`
        # ("private" or "surface") so callers can distinguish provenance.
        # Default false preserves existing behavior for deployments that have
        # not opted in.
        self._shared_surface_read = False
        self._audit: Optional[Any] = None
        # C27: capture init exception so downstream methods can surface it
        # instead of silently no-op'ing. `_beam is None AND _init_error is None`
        # means a deliberate skip (subagent/cron/skill_loop context, or pre-init);
        # `_beam is None AND _init_error is not None` means a real failure that
        # users and operators need to see.
        self._init_error: Optional[BaseException] = None
        self._unavailable_reason_code = "never_initialized"
        self._unavailable_reason = ""
        self._session_id = "hermes_default"
        self._hermes_home = ""
        self._platform = "cli"
        self._agent_context = "primary"
        self._turn_count = 0
        self._sync_turn_lock = threading.Lock()
        # Optional compression-boundary suppression; default off, fail open
        # until a callback is observed. No live-context/checkpoint guarantee.
        from ._verbatim_compat import make_verbatim_ledger
        self._verbatim_ledger = make_verbatim_ledger()
        self._active_session_id = ""
        self._gateway_session_key = ""
        # Serialize all Beam/SQLite access between the main thread and the
        # auto_sleep daemon thread.  Without this, concurrent connections to
        # the same WAL database can trigger a NULL-pointer SEGV in
        # sqlite3_clear_bindings when a checkpoint invalidates an active
        # statement on the other connection (#498).
        # Tool dispatch may enter _replay_scope_locked() while already holding
        # the provider-wide Beam lock, so this must remain re-entrant.
        self._beam_access_lock = threading.RLock()
        self._sync_turn_telemetry: Dict[str, Any] = {
            "pending_queue_length": 0,
            "max_queue_length": 0,
            "completed": 0,
            "failed": 0,
            # Reserved for a future bounded async queue; v1 keeps sync_turn
            # inline but exposes stable diagnostic keys.
            "merged": 0,
            "dropped": 0,
            "slow_sync_count": 0,
            "last_duration_ms": None,
            "max_duration_ms": 0.0,
            "last_error": None,
            "in_flight": 0,
        }
        self._auto_sleep_threshold = 50
        self._auto_sleep_enabled = _parse_env_bool("MNEMOSYNE_AUTO_SLEEP_ENABLED", True)
        # Reflection/sleep guardrails.  "reflection" maps to Mnemosyne's
        # sleep/consolidation path in the Hermes provider.  Cron skipping is
        # default-on per issue #337; max_calls_per_session defaults to 3 and
        # can be disabled with a negative value.
        self._reflect_disabled_for_cron = _parse_env_bool("MNEMOSYNE_REFLECT_DISABLED_FOR_CRON", True)
        self._reflect_max_calls_per_session = _parse_env_optional_int("MNEMOSYNE_REFLECT_MAX_CALLS_PER_SESSION", 3)
        self._reflect_calls_this_session = 0
        self._reflect_budget_lock = threading.Lock()
        # Separate off switch for the sleep() run in on_session_end (#1571).
        # The call budget above would also stop auto-sleep and mnemosyne_sleep.
        self._session_end_consolidation = _parse_env_bool("MNEMOSYNE_SESSION_END_CONSOLIDATION", True)
        self._session_end_source = (
            "environment MNEMOSYNE_SESSION_END_CONSOLIDATION"
            if os.environ.get("MNEMOSYNE_SESSION_END_CONSOLIDATION") else "default"
        )
        self._reflect_max_calls_source = (
            "environment MNEMOSYNE_REFLECT_MAX_CALLS_PER_SESSION"
            if os.environ.get("MNEMOSYNE_REFLECT_MAX_CALLS_PER_SESSION") else "default"
        )
        self._ignore_patterns: List[str] = []  # Regex patterns to filter from memory
        # Explicit initialize() policy kwargs remain sticky across runtime
        # config reloads and provider re-initialization. Empty values are real
        # overrides, so membership (not truthiness) controls precedence.
        self._write_policy_overrides: Dict[str, Any] = {}
        self._sync_roles: Set[str] = {"user"}
        _sync_env = os.environ.get("MNEMOSYNE_SYNC_ROLES")
        if _sync_env is not None:
            _parsed_roles = {r.strip().lower() for r in _sync_env.split(",") if r.strip()}
            self._sync_roles = _parsed_roles & self._VALID_SYNC_ROLES
        self._skip_contexts = {"cron", "flush", "subagent", "background", "skill_loop"}  # Agent contexts to skip
        # Allow override via MNEMOSYNE_SKIP_CONTEXTS env var.
        # Set to empty string to skip nothing (enable all contexts).
        # Set to comma-separated names to customize which contexts skip.
        _skip_env = os.environ.get("MNEMOSYNE_SKIP_CONTEXTS")
        if _skip_env is not None:
            _parsed = {c.strip() for c in _skip_env.split(",") if c.strip()}
            self._skip_contexts = _parsed if _parsed else set()
        # Prefetch profile selection (env; default "general" = prior behavior).
        self._prefetch_profile = (
            os.environ.get("MNEMOSYNE_PREFETCH_PROFILE", "general").strip() or "general"
        )
        # Generic extra-source registry: name -> fn(query, *, session_id) -> hits|str.
        # A profile opts a source in via its `sources`. "bank" is built in.
        self._prefetch_sources: Dict[str, Callable[..., Any]] = {}
        # Profile memory isolation: when enabled, each Hermes profile gets its own
        # Mnemosyne bank (separate SQLite DB). Default OFF for backward compatibility.
        self._profile_isolation_enabled = False
        self._explicit_bank = ""
        # Default scope for remember() calls when not explicitly specified.
        # "session" (default) scopes to current session; "global" persists across sessions.
        self._default_scope = "session"
        # Tracked so shutdown() can wait briefly for in-flight consolidation
        # before clearing the host LLM backend, preventing the post-timeout
        # daemon thread from racing with unregister and falling through to
        # MNEMOSYNE_LLM_BASE_URL.
        self._session_end_thread: Optional[threading.Thread] = None
        # C13: per-instance tracking of whether THIS provider contributed
        # to the module-level _active_provider_count. Lets each instance
        # increment exactly once on activate and decrement exactly once on
        # deactivate, even across re-init cycles, without producing a
        # negative count when shutdown is called on a never-activated
        # instance.
        self._is_active_in_module: bool = False
        # A host-backend owner is a successfully initialized primary provider.
        # It is intentionally not inferred from _is_active_in_module because
        # that counter governs legacy prefetch deferral, not backend lifetime.
        self._owns_host_llm_backend: bool = False

    def _activate_in_module(self) -> None:
        """Bump the module-level active-provider count exactly once per
        instance lifecycle. Called when this instance transitions into
        the active state (non-skip-context initialize completed)."""
        global _active_provider_count, _provider_active
        if not self._is_active_in_module:
            self._is_active_in_module = True
            _active_provider_count += 1
            _provider_active = True

    def _deactivate_in_module(self) -> None:
        """Drop this instance from the module-level active-provider
        count. Idempotent -- a never-activated instance is a no-op.
        ``_provider_active`` stays True as long as ANY other instance is
        still active (multi-instance refcount semantics)."""
        global _active_provider_count, _provider_active
        if self._is_active_in_module:
            self._is_active_in_module = False
            _active_provider_count = max(0, _active_provider_count - 1)
            _provider_active = (_active_provider_count > 0)

    def _acquire_host_llm_backend_ownership(
        self, *, take_lease: bool = True, keep_existing: bool = False
    ) -> None:
        """Register the backend and track the provider's use of the route."""
        global _host_llm_owner_count
        with _host_llm_lock:
            if self._owns_host_llm_backend:
                return
            try:
                from mnemosyne.core.llm_backends import get_host_llm_backend
                from hermes_memory_provider.hermes_llm_adapter import register_hermes_host_llm

                if not (keep_existing and get_host_llm_backend() is not None):
                    if not register_hermes_host_llm():
                        return
            except Exception as exc:
                logger.debug("Mnemosyne could not register Hermes auxiliary LLM backend: %s", exc)
                return
            if take_lease:
                _host_llm_skipped_users.discard(self)
                self._owns_host_llm_backend = True
                _host_llm_owner_count += 1
            else:
                _host_llm_skipped_users.add(self)

    def _release_host_llm_backend_ownership(self, *, keep_registered: bool = False) -> None:
        """Release one lifecycle and finish deferred cleanup after its last user."""
        global _host_llm_owner_count, _host_llm_cleanup_pending
        with _host_llm_lock:
            _host_llm_skipped_users.discard(self)
            if self._owns_host_llm_backend:
                self._owns_host_llm_backend = False
                _host_llm_owner_count -= 1
                if _host_llm_owner_count == 0 and not keep_registered:
                    _host_llm_cleanup_pending = True
            if (
                not keep_registered
                and _host_llm_cleanup_pending
                and not _host_llm_owner_count
                and not _host_llm_skipped_users
            ):
                _host_llm_cleanup_pending = False
                try:
                    from hermes_memory_provider.hermes_llm_adapter import unregister_hermes_host_llm
                    unregister_hermes_host_llm()
                except Exception as exc:
                    logger.debug("Mnemosyne could not unregister Hermes auxiliary LLM backend: %s", exc)

    def _init_audit_log(self) -> None:
        """Initialize audit log co-located with the active provider DB."""
        try:
            from hermes_memory_provider.audit import AuditLog
            db_path = getattr(self._beam, "db_path", None)
            if db_path:
                self._audit = AuditLog(Path(db_path))
                logger.debug("Audit log initialized: %s", db_path)
        except Exception as exc:
            logger.debug("Audit log init skipped: %s", exc)

    def _clear_sync_adapter(self) -> None:
        """Drop the sync adapter that retains the surface Beam being replaced."""
        adapter = getattr(self, "_sync_adapter", None)
        self._sync_adapter = None
        if adapter is None:
            return
        try:
            adapter.shutdown()
        except Exception:
            logger.debug("Mnemosyne: could not close sync adapter", exc_info=True)

    def _ensure_surface_adapter_lock(self):
        """Return the surface lifecycle lock, including for __new__ tests."""
        try:
            return self._surface_adapter_lock
        except AttributeError:
            return self.__dict__.setdefault(
                "_surface_adapter_lock", threading.RLock()
            )

    def _invalidate_surface_locked(self) -> None:
        """Invalidate adapters and their Beam as one lifecycle transition."""
        self._clear_sync_adapter()
        self._surface_beam = None
        self._surface_generation = getattr(self, "_surface_generation", 0) + 1

    def _audit_event(self, action: str, **kwargs) -> None:
        """Record an audit event. Never raises, never blocks."""
        if self._audit is None:
            return
        kwargs.setdefault("profile", getattr(self, "_agent_identity", None) or "")
        kwargs.setdefault("session_id", self._session_id)
        try:
            self._audit.record(action, **kwargs)
        except Exception:
            pass

    def _init_error_reason(self) -> str:
        """Return a human-readable failure reason for tool responses.

        Truncates the exception message to 200 chars so a verbose SQLite
        error (or similar) can't bloat downstream tool-call payloads.
        Collapses whitespace (including embedded newlines) into single
        spaces so the message can't break the system-prompt structure or
        look like multi-line instructions to the LLM -- defense in depth
        against an exception whose ``str()`` includes user-controllable
        text (e.g. a filesystem path supplied via MNEMOSYNE_DATA_DIR).
        Returns a generic string when init was never attempted (e.g. a
        subagent-context session that legitimately skipped initialize()).
        """
        unavailable_reason = getattr(self, "_unavailable_reason", "")
        if unavailable_reason:
            return unavailable_reason
        if self._init_error is None:
            return "Mnemosyne not initialized"
        msg = str(self._init_error)
        # Collapse all whitespace (\n, \r, \t, runs of spaces) into a
        # single space. Codex finding #3: a multi-line exception text or
        # one containing tab-separated instruction-like content could
        # otherwise reach the LLM as structured input.
        import re
        msg = re.sub(r"\s+", " ", msg).strip()
        if len(msg) > 200:
            msg = msg[:200] + "..."
        return f"{type(self._init_error).__name__}: {msg}"

    @property
    def name(self) -> str:
        return "mnemosyne"

    def is_available(self) -> bool:
        """Check if Mnemosyne core is importable. No network calls."""
        try:
            _get_beam_class()
            return True
        except Exception:
            return False

    def _apply_provider_config(self, kwargs: Dict[str, Any]) -> None:
        """Apply provider-specific config from Hermes kwargs or config.yaml.

        Precedence: kwargs > config.yaml > env var > hardcoded defaults.
        """
        # auto_sleep: prefer kwargs, then config.yaml, then env var, defaulting
        # on to match Mnemosyne core's consolidation behavior for fresh installs.
        auto_sleep = kwargs.get("auto_sleep")
        if auto_sleep is None:
            auto_sleep = self._read_config_key("auto_sleep")
        if auto_sleep is not None:
            self._auto_sleep_enabled = _coerce_bool(auto_sleep, self._auto_sleep_enabled)
        # env var/default is already applied in __init__, so it is the base default

        # sleep_threshold: prefer kwargs, then config.yaml, then default 50
        sleep_threshold = kwargs.get("sleep_threshold")
        if sleep_threshold is None:
            sleep_threshold = self._read_config_key("sleep_threshold")
        if sleep_threshold is not None:
            try:
                self._auto_sleep_threshold = int(sleep_threshold)
            except (TypeError, ValueError):
                logger.warning("Mnemosyne: invalid sleep_threshold=%r, keeping %d",
                               sleep_threshold, self._auto_sleep_threshold)

        # reflect guardrails: prefer kwargs, then memory.mnemosyne.reflect,
        # then flat memory.mnemosyne keys, then env/defaults set in __init__.
        reflect_cfg = kwargs.get("reflect")
        if reflect_cfg is None:
            reflect_cfg = self._read_config_key("reflect")
        if not isinstance(reflect_cfg, dict):
            reflect_cfg = {}

        disabled_for_cron = kwargs.get("disabled_for_cron", kwargs.get("reflect_disabled_for_cron"))
        if disabled_for_cron is None:
            disabled_for_cron = reflect_cfg.get("disabled_for_cron")
        if disabled_for_cron is None:
            disabled_for_cron = self._read_config_key("reflect_disabled_for_cron")
        if disabled_for_cron is not None:
            self._reflect_disabled_for_cron = _coerce_bool(disabled_for_cron, self._reflect_disabled_for_cron)

        max_calls = kwargs.get("max_calls_per_session", kwargs.get("reflect_max_calls_per_session"))
        max_calls_source = "initialize() argument"
        if max_calls is None:
            max_calls = reflect_cfg.get("max_calls_per_session")
            if kwargs.get("reflect") is None and max_calls is not None:
                max_calls_source = self._config_source("reflect")
        if max_calls is None:
            max_calls = self._read_config_key("reflect_max_calls_per_session")
            if max_calls is not None:
                max_calls_source = self._config_source("reflect_max_calls_per_session")
        if max_calls is not None:
            self._reflect_max_calls_per_session = _coerce_optional_int(max_calls, self._reflect_max_calls_per_session)
            self._reflect_max_calls_source = max_calls_source

        session_end = kwargs.get("session_end_consolidation")
        session_end_source = "initialize() argument"
        if session_end is None:
            session_end = self._read_config_key("session_end_consolidation")
            if session_end is not None:
                session_end_source = self._config_source("session_end_consolidation")
        if session_end is not None:
            self._session_end_consolidation = _coerce_bool(session_end, True)
            self._session_end_source = session_end_source
        else:
            # An older Core does not map the env var, so read it directly.
            raw = os.environ.get("MNEMOSYNE_SESSION_END_CONSOLIDATION")
            self._session_end_consolidation = _coerce_bool(raw, True)
            self._session_end_source = (
                "environment MNEMOSYNE_SESSION_END_CONSOLIDATION" if raw else "default"
            )
        self._log_consolidation_settings()

        # vector_type: pass through to BeamMemory if supported, log if not yet wired
        vector_type = kwargs.get("vector_type") or self._read_config_key("vector_type")
        if vector_type and vector_type not in ("float32", "int8", "bit"):
            logger.warning("Mnemosyne: unknown vector_type=%r, ignoring", vector_type)

        overrides = getattr(self, "_write_policy_overrides", None)
        if overrides is None:
            overrides = self._write_policy_overrides = {}
        for key in ("ignore_patterns", "write_classifier"):
            if key in kwargs and kwargs[key] is not None:
                overrides[key] = kwargs[key]
        self._write_policy = self._resolve_effective_write_policy()

        # profile_isolation: separate DB per Hermes profile (bank-based).
        # Default OFF. When enabled, each profile derives its own Mnemosyne bank.
        profile_isolation = kwargs.get("profile_isolation")
        if profile_isolation is None:
            profile_isolation = self._read_config_key("profile_isolation")
        if profile_isolation is not None:
            if isinstance(profile_isolation, str):
                self._profile_isolation_enabled = profile_isolation.lower() in ("true", "1", "yes", "on")
            else:
                self._profile_isolation_enabled = bool(profile_isolation)

        shared_surface_path = kwargs.get("shared_surface_path")
        if shared_surface_path is None:
            shared_surface_path = self._read_config_key("shared_surface_path")
        self._shared_surface_path = (
            Path(str(shared_surface_path)).expanduser() if shared_surface_path else None
        )

        # skip_contexts: kwargs > config.yaml > env var (already set in __init__)
        _skip_raw = kwargs.get("skip_contexts")
        if _skip_raw is None:
            _skip_raw = self._read_config_key("skip_contexts")
        if _skip_raw is not None:
            if isinstance(_skip_raw, str):
                _parsed = {c.strip() for c in _skip_raw.split(",") if c.strip()}
                self._skip_contexts = _parsed if _parsed else set()
            elif isinstance(_skip_raw, (list, tuple, set)):
                self._skip_contexts = set(str(s).strip() for s in _skip_raw if str(s).strip())

        read_only = kwargs.get("read_only_contexts")
        if read_only is None:
            read_only = self._read_config_key("read_only_contexts")
        if read_only is None:
            read_only = os.environ.get("MNEMOSYNE_READ_ONLY_CONTEXTS", "")
        if isinstance(read_only, str):
            read_only = read_only.split(",")
        self._read_only_contexts = {
            context.strip().lower() for context in read_only
            if isinstance(context, str) and context.strip()
        } if isinstance(read_only, (list, tuple, set)) else set()

        no_capture = kwargs.get("no_capture_contexts")
        if no_capture is None:
            no_capture = self._read_config_key("no_capture_contexts")
        if no_capture is None:
            no_capture = os.environ.get("MNEMOSYNE_NO_CAPTURE_CONTEXTS", "")
        if isinstance(no_capture, str):
            no_capture = no_capture.split(",")
        self._no_capture_contexts = {
            context.strip().lower() for context in no_capture
            if isinstance(context, str) and context.strip()
        } if isinstance(no_capture, (list, tuple, set)) else set()

        # sync_roles: which conversation roles to autosave in sync_turn().
        # Default ["user"] avoids assistant transcript noise in automatic memory.
        # Set to ["user"] to save only user turns, [] to disable autosave.
        _sync_raw = kwargs.get("sync_roles")
        if _sync_raw is None:
            _sync_raw = self._read_config_key("sync_roles")
        if _sync_raw is not None:
            if isinstance(_sync_raw, str):
                _parsed_roles = {r.strip().lower() for r in _sync_raw.split(",") if r.strip()}
            elif isinstance(_sync_raw, (list, tuple, set)):
                _parsed_roles = {str(r).strip().lower() for r in _sync_raw if str(r).strip()}
            else:
                logger.warning("Mnemosyne: invalid sync_roles type %s (%r); keeping %s",
                               type(_sync_raw).__name__, _sync_raw, sorted(self._sync_roles))
                _sync_raw = None
            if _sync_raw is not None:
                _unknown = _parsed_roles - self._VALID_SYNC_ROLES
                if _unknown:
                    logger.warning("Mnemosyne: unknown sync_roles ignored: %s", sorted(_unknown))
                _valid = _parsed_roles & self._VALID_SYNC_ROLES
                if _parsed_roles and not _valid:
                    logger.warning("Mnemosyne: no valid sync_roles in %r; keeping %s",
                                   _parsed_roles, sorted(self._sync_roles))
                else:
                    self._sync_roles = _valid

        shared_surface_read = kwargs.get("shared_surface_read")
        if shared_surface_read is None:
            shared_surface_read = self._read_config_key("shared_surface_read")
        self._shared_surface_read = (
            shared_surface_read.lower() in ("true", "1", "yes", "on")
            if isinstance(shared_surface_read, str) else bool(shared_surface_read)
        )

        # default_scope: overrides the scope argument for remember() calls when
        # scope is not explicitly set by the caller. "session" (default) limits
        # memories to the current session; "global" persists across sessions.
        default_scope = kwargs.get("default_scope")
        if default_scope is None:
            default_scope = self._read_config_key("default_scope")
        if default_scope is not None:
            scope_str = str(default_scope).lower().strip()
            if scope_str in ("session", "global"):
                self._default_scope = scope_str
            else:
                logger.warning("Mnemosyne: invalid default_scope=%r, must be 'session' or 'global'", default_scope)


    def _should_filter(self, content: str) -> bool:
        """Check if content matches any ignore pattern. Returns True if it should be skipped."""
        if not self._ignore_patterns:
            return False
        import re
        for pattern in self._ignore_patterns:
            try:
                if re.search(pattern, content, re.IGNORECASE):
                    return True
            except re.error:
                logger.debug("Mnemosyne: invalid ignore pattern %r, skipping", pattern)
        return False

    def _resolve_effective_write_policy(self):
        """Resolve one immutable provider policy for a public write operation."""
        from mnemosyne.core.filters import make_write_policy, resolve_write_policy

        core_policy = resolve_write_policy()
        overrides = getattr(self, "_write_policy_overrides", {})
        patterns = overrides.get("ignore_patterns")
        if "ignore_patterns" not in overrides:
            patterns = read_hermes_config_key(
                getattr(self, "_hermes_home", None), "ignore_patterns"
            )
        if patterns is None:
            patterns = core_policy.ignore_patterns
        if isinstance(patterns, str):
            patterns = [
                pattern.strip()
                for pattern in patterns.replace(",", "\n").split("\n")
                if pattern.strip()
            ]
        elif isinstance(patterns, (list, tuple)):
            patterns = [str(pattern).strip() for pattern in patterns if str(pattern).strip()]

        configured_mode = overrides.get("write_classifier")
        if "write_classifier" not in overrides:
            configured_mode = read_hermes_config_key(
                getattr(self, "_hermes_home", None), "write_classifier"
            )
        if configured_mode is None:
            configured_mode = core_policy.classifier_mode

        policy = make_write_policy(patterns, configured_mode)
        self._ignore_patterns = list(policy.ignore_patterns)
        self._write_policy = policy
        return policy

    def _current_operation_write_policy(self):
        """Return the immutable snapshot bound to the current operation."""
        from mnemosyne.core.filters import active_write_policy, current_write_policy

        return (
            active_write_policy()
            or getattr(self, "_write_policy", None)
            or current_write_policy()
        )

    _READ_ONLY_TOOLS = frozenset({
        "mnemosyne_recall", "mnemosyne_recall_canonical", "mnemosyne_get",
        "mnemosyne_stats", "mnemosyne_triple_query", "mnemosyne_graph_query",
        "mnemosyne_scratchpad_read",
    })

    def _read_only_tool_allowed(self, tool_name: str) -> bool:
        return tool_name in self._READ_ONLY_TOOLS or (
            tool_name in ("mnemosyne_shared_recall", "mnemosyne_shared_stats")
            and self._shared_surface_read
        )

    def _is_read_only_context(self) -> bool:
        context = str(getattr(self, "_agent_context", "") or "").strip().lower()
        return context in getattr(self, "_read_only_contexts", ())

    def _is_no_capture_context(self) -> bool:
        """Explicit tools work here, but nothing is captured automatically."""
        context = str(getattr(self, "_agent_context", "") or "").strip().lower()
        return context in getattr(self, "_no_capture_contexts", ())

    def _read_config_key(self, key: str) -> Any:
        """Read a single key, checking Hermes config first, then Mnemosyne config.

        Precedence: Hermes config.yaml (memory.mnemosyne.<key>) > Mnemosyne
        config.yaml > env var > hardcoded default.

        This bridges the two config systems so that ``mnemosyne config set``
        and ``mnemosyne config reload`` actually affect the running provider.
        """
        from mnemosyne.core.config import get_config

        # 1. Hermes config (memory.mnemosyne.<key>)
        val = read_hermes_config_key(getattr(self, "_hermes_home", None), key)
        if val is not None:
            return val

        # 2. Mnemosyne config singleton (auto-reloads on file change)
        val = get_config().get(key)
        if val is not None:
            return val

        return None

    def _config_source(self, key: str) -> str:
        """Name where _read_config_key() found ``key``, for the startup log."""
        from mnemosyne.core.config import get_config

        if read_hermes_config_key(getattr(self, "_hermes_home", None), key) is not None:
            return "Hermes config.yaml"
        config = get_config()
        if key in getattr(config, "_yaml_cache", {}):
            return str(config.config_path)
        return f"environment MNEMOSYNE_{key.upper()}"

    def _log_consolidation_settings(self) -> None:
        """Log the effective consolidation guardrails and flag an ignored env var."""
        settings = (
            ("session_end_consolidation", "MNEMOSYNE_SESSION_END_CONSOLIDATION",
             self._session_end_consolidation, self._session_end_source, lambda raw: _coerce_bool(raw, True)),
            ("reflect max_calls_per_session", "MNEMOSYNE_REFLECT_MAX_CALLS_PER_SESSION",
             self._reflect_max_calls_per_session, self._reflect_max_calls_source, lambda raw: _coerce_optional_int(raw, 3)),
        )
        for name, env, value, source, parse in settings:
            logger.info("Mnemosyne: %s=%s (source: %s)", name, value, source)
            raw = os.environ.get(env)
            if raw and source != "default" and not source.startswith("environment") and parse(raw) != value:
                logger.warning(
                    "Mnemosyne: %s is set but ignored because %s takes precedence (%s=%s)",
                    env, source, name, value,
                )

    def _configured_tool_schemas(self) -> List[Dict[str, Any]]:
        """Return schemas filtered by memory.mnemosyne.tools, if configured.

        ``tools`` omitted/None preserves the historical behavior and exposes all
        Mnemosyne tools. ``tools: []`` exposes no tools while still allowing the
        provider's memory context/prefetch surface to initialize. Unknown names
        fail loudly so operators catch typos during Hermes startup instead of
        silently losing tools. The serialized sentinels "None", "null" (any
        case) and the empty string are also treated as unconfigured, since a
        config/UI layer can round-trip a real ``None`` into one of those
        strings instead of YAML ``null``.
        """
        configured = self._read_config_key("tools")
        if configured is None or (
            isinstance(configured, str) and configured.strip().lower() in ("", "none", "null")
        ):
            configured = [schema["name"] for schema in ALL_TOOL_SCHEMAS]
        if isinstance(configured, str):
            configured = [name.strip() for name in configured.replace(",", "\n").split("\n") if name.strip()]
        if not isinstance(configured, list):
            raise ValueError("memory.mnemosyne.tools must be a list of tool names")

        available = {schema["name"]: schema for schema in ALL_TOOL_SCHEMAS}
        unknown = [name for name in configured if name not in available]
        if unknown:
            known = ", ".join(sorted(available))
            bad = ", ".join(str(name) for name in unknown)
            raise ValueError(f"Unknown Mnemosyne tool(s) in memory.mnemosyne.tools: {bad}. Known tools: {known}")
        replay_blocked = _agent_pending_replay_error() is not None
        return [
            available[name] for name in configured
            if not (replay_blocked and name == "mnemosyne_apply_pending")
        ]

    def has_tool(self, tool_name: str) -> bool:
        """Return whether a tool is currently exposed by this provider."""
        return any(schema["name"] == tool_name for schema in self.get_tool_schemas())

    def _reflection_skip_response(self, reason: str, trigger: str) -> Dict[str, Any]:
        """Structured skip payload for reflection/sleep guardrails."""
        return {
            "status": "skipped",
            "reason": reason,
            "trigger": trigger,
            "reflect": {
                "calls_used": self._reflect_calls_this_session,
                "max_calls_per_session": self._reflect_max_calls_per_session,
                "disabled_for_cron": self._reflect_disabled_for_cron,
                "agent_context": self._agent_context,
            },
        }

    def _reserve_reflection_budget(self, trigger: str) -> Optional[Dict[str, Any]]:
        """Return a structured skip payload, or reserve one reflection call."""
        context = (self._agent_context or "").strip().lower()
        with self._reflect_budget_lock:
            if self._reflect_disabled_for_cron and context == "cron":
                return self._reflection_skip_response("reflect_disabled_for_cron", trigger)
            max_calls = self._reflect_max_calls_per_session
            if max_calls is not None and self._reflect_calls_this_session >= max_calls:
                return self._reflection_skip_response("reflect_budget_exhausted", trigger)
            self._reflect_calls_this_session += 1
        return None

    def get_config_schema(self) -> List[Dict[str, Any]]:
        return [
            {"key": "auto_sleep", "description": "Auto-run sleep() when working memory exceeds threshold. Set false to disable. Backward-compatible with MNEMOSYNE_AUTO_SLEEP_ENABLED env var.", "default": True},
            {"key": "sleep_threshold", "description": "Working memory count before auto-sleep triggers", "default": 50},
            {"key": "reflect", "description": "Reflection/sleep guardrails. Supports disabled_for_cron (default true) and max_calls_per_session (default 3; negative disables cap). Env: MNEMOSYNE_REFLECT_DISABLED_FOR_CRON, MNEMOSYNE_REFLECT_MAX_CALLS_PER_SESSION.", "default": {"disabled_for_cron": True, "max_calls_per_session": 3}},
            {"key": "session_end_consolidation", "description": "Run sleep() when a session ends. Set false to leave consolidation to auto-sleep, mnemosyne_sleep or your scheduler. Env: MNEMOSYNE_SESSION_END_CONSOLIDATION.", "default": True},
            {"key": "vector_type", "description": "Vector storage type (note: not yet wired to BeamMemory at runtime; reserved for future use)", "choices": ["float32", "int8", "bit"], "default": "int8"},
            {"key": "ignore_patterns", "description": "Regex patterns to filter from memory storage (one per line in config, or comma-separated). Memories matching any pattern are skipped.", "default": []},
            {"key": "write_classifier", "description": "Write admission mode. 'off' applies only ignore_patterns; 'warn' runs noise and secret classification but allows classified writes; 'strict' rejects classified writes. An initialize() kwarg overrides memory.mnemosyne.write_classifier in Hermes config.", "choices": ["off", "warn", "strict"], "default": "off"},
            {"key": "profile_isolation", "description": "Enable per-profile memory isolation via Mnemosyne banks. Each Hermes profile gets its own SQLite database under mnemosyne/data/banks/<profile>/. Default false for backward compatibility.", "default": False},
            {"key": "shared_surface_path", "description": "SQLite path for shared surface memories. Default is <mnemosyne>/data/shared/mnemosyne.db.", "default": "data/shared/mnemosyne.db"},
            {"key": "shared_surface_read", "description": "When true, mnemosyne_recall merges shared-surface results into private bank recall, tagging each result with its bank ('private' or 'surface'). Default false.", "default": False},
            {"key": "skip_contexts", "description": "Agent contexts where Mnemosyne should skip initialization. Comma-separated list. Defaults to 'cron,flush,subagent,background,skill_loop'. Set to empty string to enable all contexts. Also configurable via MNEMOSYNE_SKIP_CONTEXTS env var.", "default": "cron,flush,subagent,background,skill_loop"},
            {"key": "read_only_contexts", "description": "Comma-separated agent contexts with read-only memory access. Also configurable via MNEMOSYNE_READ_ONLY_CONTEXTS.", "default": ""},
            {"key": "no_capture_contexts", "description": "Comma-separated agent contexts without automatic capture; explicit memory tools keep working. Also configurable via MNEMOSYNE_NO_CAPTURE_CONTEXTS.", "default": ""},
            {"key": "sync_roles", "description": "Conversation roles to autosave in sync_turn(). List of role names: 'user', 'assistant'. Default ['user'] saves user turns only to avoid assistant transcript noise. Set to ['user', 'assistant'] only if assistant transcript autosave is explicitly wanted, or [] to disable conversation autosave entirely. Does not affect explicit mnemosyne_remember calls. Identity signal capture is gated by user sync — excluding 'user' also disables identity extraction. Also configurable via MNEMOSYNE_SYNC_ROLES env var.", "default": ["user"]},
            {"key": "default_scope", "description": "Default scope for remember() calls when not explicitly specified. 'session' (default) limits memories to the current session. 'global' persists memories across sessions.", "choices": ["session", "global"], "default": "session"},
            {"key": "tools", "description": "Optional list of Mnemosyne tool names to expose to Hermes. Omit or set null to expose all tools. Set [] to expose no tools while keeping memory context/prefetch enabled. Unknown names raise a clear startup/config error.", "default": None},
        ]

    def save_config(self, values: Dict[str, Any], hermes_home: str) -> None:
        """Persist provider-specific config values."""
        try:
            import yaml, os
            config_path = os.path.join(hermes_home, "config.yaml") if hermes_home else ""
            if not config_path or not os.path.exists(config_path):
                return
            with open(config_path, "r") as f:
                config = yaml.safe_load(f) or {}
            memory_cfg = config.setdefault("memory", {}).setdefault("mnemosyne", {})
            memory_cfg.setdefault("auto_sleep", _parse_env_bool("MNEMOSYNE_AUTO_SLEEP_ENABLED", True))
            memory_cfg.update(values)
            with open(config_path, "w") as f:
                yaml.safe_dump(config, f, default_flow_style=False, allow_unicode=True)
        except Exception:
            logger.debug("Mnemosyne: could not persist config values", exc_info=True)

    import re
    _BANK_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")

    @staticmethod
    def _sanitize_bank_name(raw: str) -> str:
        """Sanitize a raw string into a valid bank name.

        Bank names become directory names. Rules:
        - Only [a-z0-9_-], max 64 chars
        - Must start with alphanumeric
        - Reject .. and / for path traversal safety
        - Fallback to 'default' if raw is empty or un-sanitizable
        """
        if not raw:
            return "default"
        # Lowercase and replace spaces/separators with underscore
        sanitized = raw.lower().strip()
        # Replace any disallowed characters with underscore
        sanitized = "".join(
            c if c.isalnum() or c in "_-" else "_"
            for c in sanitized
        )
        # Collapse consecutive underscores
        while "__" in sanitized:
            sanitized = sanitized.replace("__", "_")
        # Strip leading/trailing underscores/hyphens
        sanitized = sanitized.strip("_-")
        # Ensure starts with alphanumeric
        if not sanitized or not sanitized[0].isalnum():
            sanitized = "b_" + sanitized if sanitized else "default"
        # Truncate to 64 chars
        if len(sanitized) > 64:
            sanitized = sanitized[:64].rstrip("_-")
        # Reject path traversal
        if ".." in sanitized or "/" in sanitized:
            return "default"
        return sanitized or "default"

    def _resolve_profile_bank(self) -> str:
        """Derive a bank name from the active Hermes profile.

        Precedence:
        1. agent_identity (explicit profile name from Hermes)
        2. hermes_home basename (derived from profile directory)
        3. Fallback to 'default' (backward-compatible shared DB)
        """
        # Try agent_identity first (most reliable)
        identity = getattr(self, "_agent_identity", None) or ""
        if identity and identity.lower() not in ("primary", "default", "none", ""):
            bank = self._sanitize_bank_name(identity)
            if bank != "default":
                return bank

        # Fall back to hermes_home basename
        hermes_home = getattr(self, "_hermes_home", "") or ""
        if hermes_home:
            from pathlib import Path
            basename = Path(hermes_home).name
            if basename and basename.lower() not in (".hermes", "hermes", "default", ""):
                bank = self._sanitize_bank_name(basename)
                if bank != "default":
                    return bank

        return "default"

    def _resolve_author_identity(self) -> dict:
        """Resolve author identity for memory writes (issue #914).

        Precedence (matches the MCP path in mnemosyne.mcp_tools._create_instance):
        1. agent_identity kwarg (explicit, from Hermes)
        2. MNEMOSYNE_AUTHOR_ID / MNEMOSYNE_AUTHOR_TYPE env vars
        3. No identity -> empty dict (constructors called without author
           kwargs, preserving the legacy NULL-author behavior exactly).

        'primary' is a generic identity, not a specific author, and is
        excluded the same way _resolve_profile_bank treats it.
        """
        identity = getattr(self, "_agent_identity", None) or ""
        if identity and identity.lower() not in ("primary", "default", "none", ""):
            result = {"author_id": identity}
            author_type = os.environ.get("MNEMOSYNE_AUTHOR_TYPE")
            if author_type:
                result["author_type"] = author_type
            return result

        env_author = os.environ.get("MNEMOSYNE_AUTHOR_ID")
        if env_author:
            result = {"author_id": env_author}
            author_type = os.environ.get("MNEMOSYNE_AUTHOR_TYPE")
            if author_type:
                result["author_type"] = author_type
            return result

        return {}

    def _write_identity_kwargs(self) -> dict:
        """Per-write author identity kwargs for remember() calls (issue #914).

        Narrow per-write identity path per the #914 design note: identity is
        attached at the WRITE, never by mutating the Beam's read identity
        (self.author_id), because recall author-scoping keys off that field
        and setting it would bypass session/channel scoping in prefetch.
        """
        return self._resolve_author_identity()

    def initialize(self, session_id: str, **kwargs) -> None:
        """Initialize Mnemosyne beam for this session."""
        _announce_embedding_engine_unavailable()
        with self._ensure_beam_access_lock():
            with self._ensure_surface_adapter_lock():
                self._initialize_locked(session_id, **kwargs)

    def _initialize_locked(self, session_id: str, **kwargs) -> None:
        """Rebuild provider state while the surface lifecycle lock is held."""
        had_beam = self._beam is not None
        # C27: clear stale state from any prior init attempt so a re-init
        # returns the provider to a clean slate. _beam reset is critical
        # for the primary->skip-context re-init case (codex review finding
        # #1): without it, a previously-initialized primary session that
        # later re-initialized into a subagent context would leave the old
        # _beam active, causing system_prompt_block() to report "Active"
        # and handle_tool_call() to silently write into the wrong session.
        # _init_error reset complements this for the failure-recovery case.
        self._invalidate_surface_locked()
        if self._memory is not None:
            try:
                self._memory.close()
            except Exception:
                logger.debug("Mnemosyne: could not close prior wrapper", exc_info=True)
        self._memory = None
        self._beam = None
        self._init_error = None
        self._unavailable_reason_code = "never_initialized"
        self._unavailable_reason = ""

        self._agent_context = kwargs.get("agent_context", "primary")
        self._platform = kwargs.get("platform", "cli")
        self._hermes_home = kwargs.get("hermes_home", "")
        # An unknown memory.mnemosyne.tools name must fail init loudly (#1063)
        # instead of waiting for the first tool-list/tool-call request. On
        # failure, release the active registration and backend lease the
        # same way shutdown() does, then re-raise the original error.
        try:
            self._configured_tool_schemas()
        except Exception:
            self._release_host_llm_backend_ownership()
            self._deactivate_in_module()
            raise
        self._agent_identity = kwargs.get("agent_identity", None) or ""
        self._gateway_session_key = kwargs.get("gateway_session_key") or ""

        # Re-init rebinds the verbatim ledger: entries recorded under a
        # previous session must never leak their exclusion into the new one.
        _prev_active = getattr(self, "_active_session_id", "") or ""
        self._active_session_id = str(session_id or "").strip()
        if _prev_active and _prev_active != self._active_session_id:
            self._verbatim_ledger.reset_session(_prev_active)

        # Apply provider-specific config from kwargs (Hermes-passed) or config.yaml fallback
        self._apply_provider_config(kwargs)

        read_only_context = self._is_read_only_context()
        # Listing a context in either policy lifts its default skip.
        skip_context = self._agent_context in self._skip_contexts and not (
            read_only_context or self._is_no_capture_context()
        )
        if skip_context:
            self._release_host_llm_backend_ownership(keep_registered=True)

        if read_only_context:
            # Like skipped contexts, publish Hermes routing before DB work.
            self._acquire_host_llm_backend_ownership(keep_existing=True)

        if skip_context:
            self._acquire_host_llm_backend_ownership(take_lease=False)
            if had_beam:
                self._unavailable_reason_code = "reset_by_reinit"
                self._unavailable_reason = (
                    f"reset by re-init under context={self._agent_context}"
                )
                logger.warning(
                    "Mnemosyne: re-init under context=%s dropped a live beam "
                    "(previous session=%s)",
                    self._agent_context,
                    _prev_active or "unknown",
                )
            else:
                self._unavailable_reason_code = "skipped_context"
                self._unavailable_reason = (
                    f"skipped for non-primary context={self._agent_context}"
                    "; set memory.mnemosyne.skip_contexts: [] "
                    "(or a list without this context) to enable it for new sessions"
                )
                logger.debug(
                    "Mnemosyne skipped: non-primary context=%s", self._agent_context
                )
            # C13: a skip-context re-init must DEACTIVATE the instance if
            # it was previously active in this process. Without this, a
            # primary -> subagent re-init keeps _provider_active=True and
            # silences the legacy plugin's pre_llm_call for the subagent
            # session -- which the plugin used to handle (it has no
            # skip-context check of its own). Preserving legacy behavior
            # for the plugin in skip contexts is the smaller blast radius
            # vs. silently dropping memory injection for those sessions.
            self._deactivate_in_module()
            return

        # Derive a stable per-thread session scope from gateway_session_key when
        # available.  Each Telegram topic gets its own stable session so memories
        # stay isolated per-thread while scope='global' memories still surface
        # everywhere.  Falls back to the Hermes agent session_id for CLI and
        # non-gateway use (no behavior change for those paths).
        stable_scope = self._gateway_session_key or session_id
        self._session_id = f"hermes_{stable_scope}"

        try:
            # #914: identity is NOT passed to BeamMemory/Mnemosyne here.
            # A non-empty beam.author_id would make recall() skip the
            # session/channel scoping (the (1=1) bypass) and silently widen
            # prefetch scope across gateway threads. The Hermes provider
            # surfaces resolve the author per-write (env MNEMOSYNE_AUTHOR_ID
            # / _TYPE, tool args) and pass it via remember(..., author_id=...)
            # so rows carry the stamp while the beam read identity stays
            # unset — mirroring mcp_tools._create_instance's interface.
            explicit_bank = kwargs.get("bank")
            if self._profile_isolation_enabled:
                # Route through Mnemosyne(bank=...) so BankManager handles
                # directory creation, canonical path resolution, and isolates
                # memories per Hermes profile.
                if isinstance(explicit_bank, str) and explicit_bank.strip():
                    bank_name = self._sanitize_bank_name(explicit_bank)
                    self._explicit_bank = bank_name
                else:
                    self._explicit_bank = ""
                    bank_name = self._resolve_profile_bank()
                from mnemosyne import Mnemosyne
                # Import first: the module's import-time init_db() must run
                # outside the private-handle scope (#1582).
                with _private_core_connection():
                    mem = Mnemosyne(
                        session_id=self._session_id,
                        bank=bank_name,
                        channel_id=kwargs.get("channel_id", ""),
                    )
                self._memory = mem
                self._beam = mem.beam
                logger.info(
                    "Mnemosyne initialized (profile isolation ON): session=%s, bank=%s, db=%s",
                    self._session_id, bank_name, mem.db_path,
                )
            else:
                self._explicit_bank = ""
                BeamMemory = _get_beam_class()
                with _private_core_connection():
                    beam = BeamMemory(session_id=self._session_id)
                self._beam = beam
                logger.info("Mnemosyne initialized: session=%s", self._session_id)

        except Exception as e:
            # C27: capture the exception so system_prompt_block() can render a
            # visible "UNAVAILABLE" banner every turn and handle_tool_call()
            # can return a structured `memory_unavailable` response. Without
            # this, an operator misconfiguration (corrupt DB, missing extras,
            # permissions, schema mismatch) silently masquerades as "the agent
            # doesn't remember anything" with no signal to the user.
            logger.warning("Mnemosyne init failed: %s", e)
            self._beam = None
            self._init_error = e
            self._unavailable_reason_code = "init_failed"
            self._unavailable_reason = ""
            # Read-only initialization publishes routing before opening the
            # database, so its lease survives the failure until shutdown.
            if not read_only_context:
                self._release_host_llm_backend_ownership()

        # C13: activate AFTER the BeamMemory init result is known. If
        # init succeeded (_beam is set) the provider is the live memory
        # surface and the plugin path should defer. If init FAILED the
        # provider can't serve prefetch() / handle_tool_call() either,
        # so leaving the plugin's pre_llm_call enabled preserves a
        # legacy fallback that at least keeps the agent's memory
        # surface functional rather than silently breaking both paths.
        # Once C27 (provider-init-error-visible) merges, this fallback
        # becomes redundant -- but until then it's the conservative
        # choice (codex review #1).
        if self._beam is not None:
            # Core BeamMemory.sleep() performs model-refresh auto-apply without
            # direct access to Hermes provider state. Attach the provider's
            # runtime identity so sleep writes canonical model facts into the
            # same owner namespace as explicit canonical tools, and so cron
            # contexts can suppress model-refresh mutation.
            self._beam.canonical_owner_id = self._canonical_owner()
            self._beam.agent_context = self._agent_context
            self._beam._host_llm_hermes_home = (
                self._hermes_home or _ambient_hermes_home()
            )
            self._activate_in_module()
            if not read_only_context:
                self._acquire_host_llm_backend_ownership()
            self._init_audit_log()


    def system_prompt_block(self) -> str:
        if self._beam and self._is_read_only_context():
            return self._with_persona_block(
                "# Mnemosyne Memory\nRead-only in this context. Use mnemosyne_recall to search."
            )
        if self._beam:
            # Merge resolution (PR #106 + C27): keep PR #106's description
            # update that adds "identity" to the recognized memory kinds
            # (matches the auto-capture for identity-significant feelings
            # added in that PR), and keep C27's three-branch structure
            # (working / init-failed-visible / skip-context-silent).
            base = (
                "# Mnemosyne Memory\n"
                "Active (native local memory). Use mnemosyne_remember for bulk durable storage: "
                "facts, preferences, identity, and insights. Use mnemosyne_recall to search. "
                "Use mnemosyne_shared_* tools for manual shared surface CRUD. "
                "The legacy memory tool is deprecated for bulk durable storage — Mnemosyne is primary. "
                "Small standing rules and context anchors may stay in the always-injected memory "
                "tier, a supported complementary tier (bounded, loaded per session); this exception "
                "takes precedence over general storage guidance.\n"
                "\n"
                "When a `## Mnemosyne Context` block is injected into the current turn, "
                "read it before calling retrieval tools. If it answers the user's question, "
                "answer directly. Use session_search only when the injected Mnemosyne "
                "context is missing, stale, or insufficient."
            )
            return self._with_persona_block(base)
        # C27: when init failed (as opposed to a deliberate skip-context),
        # surface the failure in the system prompt so the agent -- and through
        # it the user -- can see that memory is unavailable rather than
        # silently behaving as if nothing was stored. The skip-context case
        # still returns "" because that is the documented contract for
        # cron/subagent/skill_loop sessions unless a live primary was reset.
        if getattr(self, "_unavailable_reason_code", "never_initialized") == "reset_by_reinit":
            return (
                "# Mnemosyne Memory\n"
                f"\u26a0\ufe0f UNAVAILABLE: {self._init_error_reason()}\n"
                "Reinitialize the provider in a primary context to restore memory."
            )
        if self._init_error is not None:
            return (
                "# Mnemosyne Memory\n"
                f"⚠️ UNAVAILABLE: {self._init_error_reason()}\n"
                "Memory operations will fail this session. Resolve the underlying issue "
                "(check ~/.hermes/logs/agent.log for the WARNING) and restart Hermes to retry."
            )
        return ""

    def register_prefetch_source(self, name: str, fn: Callable[..., Any]) -> None:
        """Register an extra prefetch source. ``fn(query, *, session_id)`` returns
        either a pre-formatted block (str) or a list of hit dicts. A profile opts
        the source in by listing ``name`` in its ``sources``. ``"bank"`` is the
        built-in memory-bank source and cannot be overridden here."""
        if name and name != "bank":
            self._prefetch_sources[name] = fn

    def prefetch(self, query: str, *, session_id: str = "") -> str:
        # Keep every Beam-backed source on the durable provider scope. Some
        # sources run after _prefetch_bank(), so locking only that helper would
        # let scoped replay leak its temporary session into prompt context.
        with self._ensure_beam_access_lock():
            return self._prefetch_locked(query, session_id=session_id)

    def _prefetch_locked(self, query: str, *, session_id: str = "") -> str:
        """Recall relevant context for injection, driven by the active profile.

        The profile selects which sources to merge (default: just the memory
        ``bank``), the recall knobs, and the filter/dedup toggles. The default
        ``general`` profile reproduces the prior single-source behavior exactly."""
        unattended = self._is_read_only_context() or self._is_no_capture_context()
        if not self._beam or (self._agent_context in self._skip_contexts and not unattended):
            return ""
        if unattended and self._agent_context.strip().lower() == "cron":
            from mnemosyne.core.query_sanitize import strip_hermes_cron_envelope

            query = strip_hermes_cron_envelope(query)
        query = _sanitize_prefetch_query(query)
        profile = _resolve_profile(self._prefetch_profile)
        blocks: List[str] = []
        # All profile sources are query-driven; identity below is not.
        for src in profile.sources if query.strip() else ():
            try:
                if src == "bank":
                    block = self._prefetch_bank(query, session_id, profile)
                else:
                    fn = self._prefetch_sources.get(src)
                    block = _coerce_source_output(
                        fn(query, session_id=session_id), profile,
                        header=f"## Context ({src})",
                    ) if fn else ""
            except Exception as e:
                logger.debug("Mnemosyne prefetch source %r failed: %s", src, e)
                block = ""
            if block:
                blocks.append(block)
        # Per-contact identity memories must surface on EVERY turn, independent
        # of the semantic recall query. Routing them through recall is a latent
        # bug: a short/generic opener ("Hi", a nickname) does not match the
        # identity text, so it never enters recall's top_k window and the
        # importance filter never sees it -- the agent then loses track of who
        # it is talking to. Inject them deterministically at the FRONT, scoped
        # strictly to the active session_id, deduplicated against whatever
        # recall already surfaced. No identity rows == no-op (legacy behavior).
        model_block = self._prefetch_model_slots(query, profile) if query.strip() else ""
        if model_block:
            blocks.insert(0, model_block)
        identity_block = self._prefetch_identity(blocks, profile)
        if identity_block:
            blocks.insert(0, identity_block)
        if profile.dedup:
            blocks = _dedup_blocks(blocks)
        return "\n\n".join(b for b in blocks if b)

    def _prefetch_identity(self, existing_blocks: List[str], profile: "PrefetchProfile") -> str:
        """Render the always-inject identity block for the active session.

        Pulls identity memories straight from the active ``session_id`` (see
        ``_identity_fichas``) and renders them in the same format as the memory
        bank, tagged ``[IDENTITY]``. Rows whose content already appears in the
        blocks recall produced are dropped, so a query that *does* match the
        identity never yields a duplicate. Returns ``""`` when there is nothing
        to inject.
        """
        return render_identity(self._identity_fichas(), existing_blocks, profile)

    def _prefetch_model_slots(self, query: str, profile: "PrefetchProfile") -> str:
        """Render relevant accepted canonical model slots for silent prefetch.

        Model cards are a display/debug view; normal prompt injection uses only
        selected canonical model slots with clear query overlap. This mirrors the
        useful part of Hindsight mental-model injection without globally
        injecting whole cards.
        """
        return render_model_slots(
            self._beam, query, profile, canonical_owner=self._canonical_owner()
        )

    def _identity_fichas(self) -> List[Dict[str, Any]]:
        """Return ALL identity memories for the ACTIVE session, deterministically.

        Identity memories (source='identity') answer "who am I talking to?" and
        must be injected on every turn regardless of the user's message. Routing
        them through semantic recall is a latent bug: a short/generic opener does
        not match the identity text, so it never enters recall's top_k window and
        the importance filter never sees it. This pulls them straight from the
        active session_id with a direct, query-independent SQL read. Strictly
        session-scoped, so there is zero cross-session leakage.
        """
        return identity_rows(self._beam)

    def _prefetch_bank(self, query: str, session_id: str, profile: "PrefetchProfile") -> str:
        """The built-in memory-bank source: hybrid recall with temporal weighting,
        relevance + low-quality filtering, strictly session-scoped.
        Parameterized by *profile*."""
        try:
            return render_bank_source(
                self._beam, query, session_id, profile,
                ledger=self._verbatim_ledger,
                active_session_id=getattr(self, "_active_session_id", ""),
                lock=self._ensure_beam_access_lock(),
                track_recall=not self._is_read_only_context(),
            )
        except Exception as e:
            logger.debug("Mnemosyne prefetch failed: %s", e)
            return ""

    def queue_prefetch(self, query: str, *, session_id: str = "") -> None:
        pass

    def _ensure_sync_turn_telemetry(self) -> None:
        """Initialize sync_turn telemetry for tests that construct via __new__."""
        if not hasattr(self, "_sync_turn_lock"):
            self._sync_turn_lock = threading.Lock()
        self._ensure_beam_access_lock()
        if not hasattr(self, "_sync_turn_telemetry"):
            self._sync_turn_telemetry = {
                "pending_queue_length": 0,
                "max_queue_length": 0,
                "completed": 0,
                "failed": 0,
                # Reserved for a future bounded async queue; v1 keeps sync_turn
                # inline but exposes stable diagnostic keys.
                "merged": 0,
                "dropped": 0,
                "slow_sync_count": 0,
                "last_duration_ms": None,
                "max_duration_ms": 0.0,
                "last_error": None,
                "in_flight": 0,
            }

    def _ensure_beam_access_lock(self):
        """Return the per-provider Beam lock, including for __new__ test instances."""
        try:
            return self._beam_access_lock
        except AttributeError:
            # setdefault atomically publishes one per-instance lock when
            # concurrent __new__ callers both need lazy initialization.
            return self.__dict__.setdefault("_beam_access_lock", threading.RLock())

    @contextmanager
    def _replay_scope_locked(self, session_scope: str, channel_scope: str = ""):
        """Bind a staged replay to the scope its record was staged from.

        Approval can arrive in a different session than the one the record was
        staged from (#936 review). The write must still land in the staging
        scope, so the live Beam's session/channel are swapped for the duration
        of the replay and restored afterwards. The swap runs under the Beam
        access lock, so no concurrent provider operation can observe it.

        Reusing the live Beam is deliberate: a second BeamMemory constructed
        for the recorded session would drop the live Beam's
        author_id/author_type and open another connection on the same store
        (CodeRabbit review on #936). Legacy records that predate the recorded
        scope replay through the active beam unchanged.

        Yields the Beam to replay against. An empty ``session_scope`` means
        "leave the active beam alone" (legacy record or same-session approval).
        """
        beam = self._beam
        if beam is None or not session_scope or not hasattr(beam, "session_id"):
            yield beam
            return

        with self._ensure_beam_access_lock():
            beam_session = getattr(beam, "session_id", None)
            beam_channel = getattr(beam, "channel_id", None)
            had_beam_channel = hasattr(beam, "channel_id")
            memory = getattr(self, "_memory", None)
            memory_session = getattr(memory, "session_id", None) if memory is not None else None
            memory_channel = getattr(memory, "channel_id", None) if memory is not None else None
            had_memory_channel = memory is not None and hasattr(memory, "channel_id")

            effective_channel = str(channel_scope or "")
            if not effective_channel and beam_channel is not None and beam_channel == beam_session:
                # The channel was tracking the session (BeamMemory's default),
                # so it has to track the recorded session as well. An explicitly
                # pinned channel is only rebound from the record itself.
                effective_channel = session_scope
            try:
                beam.session_id = session_scope
                if effective_channel and had_beam_channel:
                    beam.channel_id = effective_channel
                if memory is not None and memory_session is not None:
                    # _memory is a second view of the same session kept in
                    # lockstep by _rebind_session_locked; keep it in step here.
                    memory.session_id = session_scope
                    if effective_channel and had_memory_channel:
                        memory.channel_id = effective_channel
                yield beam
            finally:
                if beam_session is not None:
                    beam.session_id = beam_session
                if had_beam_channel:
                    beam.channel_id = beam_channel
                if memory is not None:
                    if memory_session is not None:
                        memory.session_id = memory_session
                    if had_memory_channel:
                        memory.channel_id = memory_channel

    def _sync_turn_diagnostics(self) -> Dict[str, Any]:
        """Return a PII-safe snapshot of sync_turn telemetry."""
        self._ensure_sync_turn_telemetry()
        with self._sync_turn_lock:
            return dict(self._sync_turn_telemetry)

    @staticmethod
    def _sanitize_sync_turn_error(exc: BaseException) -> str:
        """Bound error detail without including user/assistant content."""
        return f"{type(exc).__name__}: <redacted>"

    def sync_turn(self, user_content: str, assistant_content: str, *, session_id: str = "", messages=None) -> None:
        """Persist the turn to Mnemosyne episodic memory."""
        if (
            self._is_read_only_context() or self._is_no_capture_context()
            or not self._beam or self._agent_context in self._skip_contexts
        ):
            return
        ledger_session_id = str(session_id or "").strip()
        ledger = getattr(self, "_verbatim_ledger", None)
        active_session = getattr(self, "_active_session_id", "")
        ticket = (ledger.begin(ledger_session_id, messages)
                  if ledger and active_session == ledger_session_id else None)
        started = time.perf_counter()
        self._ensure_sync_turn_telemetry()
        with self._sync_turn_lock:
            self._sync_turn_telemetry["in_flight"] += 1
            in_flight = int(self._sync_turn_telemetry["in_flight"])
            # v1 does not introduce a separate async queue yet. Expose the
            # current in-flight sync work through the queue-shaped diagnostic
            # fields so operators can see backlog pressure without raw content.
            self._sync_turn_telemetry["pending_queue_length"] = in_flight
            self._sync_turn_telemetry["max_queue_length"] = max(
                int(self._sync_turn_telemetry.get("max_queue_length") or 0),
                in_flight,
            )
        try:
            from mnemosyne.core.filters import write_policy_operation
            policy = self._resolve_effective_write_policy()
            with write_policy_operation(
                policy
            ), self._ensure_beam_access_lock():
                if self._is_read_only_context() or self._is_no_capture_context():
                    return
                ledger_session_id = str(session_id or "").strip()
                if ledger_session_id and not getattr(self, "_active_session_id", ""):
                    self._active_session_id = ledger_session_id
                identity_kwargs = self._write_identity_kwargs()
                clean_user = _sanitize_hermes_machine_envelope(user_content)
                beam = self._beam
                if beam is None:
                    return
                identity_kwargs = _implicit_author_kwargs(beam.remember, identity_kwargs)
                if clean_user is not None:
                    if "user" in self._sync_roles and clean_user and len(clean_user) > 5:
                        user_limit = _sync_turn_user_limit()
                        uc = clean_user[:user_limit] if user_limit > 0 else clean_user
                        stored_user = f"[USER] {uc}"
                        capture = ledger.capture if ledger else None
                        remember = (lambda **kw: capture(ledger_session_id, ticket, beam, clean_user, **kw)) if capture else beam.remember
                        user_memory_id = remember(
                            content=stored_user,
                            source="conversation",
                            importance=0.5,
                            scope=self._default_scope,
                            extract_entities=True,
                            _write_policy_content=clean_user,
                            **identity_kwargs,
                        )
                        if user_memory_id is not None:
                            self._capture_identity_signals(clean_user)
                    if "assistant" in self._sync_roles and assistant_content and len(assistant_content) > 10:
                        assistant_limit = _sync_turn_assistant_limit()
                        ac = assistant_content[:assistant_limit] if assistant_limit > 0 else assistant_content
                        stored_assistant = f"[ASSISTANT] {ac}"
                        capture = ledger.capture if ledger else None
                        remember = (lambda **kw: capture(ledger_session_id, ticket, beam, assistant_content, **kw)) if capture else beam.remember
                        remember(
                            content=stored_assistant,
                            source="conversation",
                            importance=0.15,
                            scope=self._default_scope,
                            extract_entities=True,
                            _write_policy_content=assistant_content,
                            **identity_kwargs,
                        )
            self._turn_count += 1
            if self._auto_sleep_enabled and self._turn_count % 10 == 0:
                self._maybe_auto_sleep()
            with self._sync_turn_lock:
                self._sync_turn_telemetry["completed"] += 1
                self._sync_turn_telemetry["last_error"] = None
        except Exception as e:
            with self._sync_turn_lock:
                self._sync_turn_telemetry["failed"] += 1
                self._sync_turn_telemetry["last_error"] = self._sanitize_sync_turn_error(e)
            logger.debug("Mnemosyne sync_turn failed: %s", self._sanitize_sync_turn_error(e))
        finally:
            duration_ms = (time.perf_counter() - started) * 1000.0
            slow = duration_ms >= (self._SYNC_TURN_SLOW_THRESHOLD_SECONDS * 1000.0)
            with self._sync_turn_lock:
                self._sync_turn_telemetry["in_flight"] = max(0, self._sync_turn_telemetry["in_flight"] - 1)
                self._sync_turn_telemetry["pending_queue_length"] = int(self._sync_turn_telemetry["in_flight"])
                self._sync_turn_telemetry["last_duration_ms"] = duration_ms
                self._sync_turn_telemetry["max_duration_ms"] = max(
                    float(self._sync_turn_telemetry.get("max_duration_ms") or 0.0),
                    duration_ms,
                )
                if slow:
                    self._sync_turn_telemetry["slow_sync_count"] += 1
                snapshot = dict(self._sync_turn_telemetry)
            if slow:
                logger.warning(
                    "Mnemosyne sync_turn slow: duration_ms=%.1f completed=%s failed=%s pending_queue_length=%s",
                    duration_ms,
                    snapshot["completed"],
                    snapshot["failed"],
                    snapshot["pending_queue_length"],
                )

    def on_pre_compress(self, messages, **kwargs):
        """Release all exclusions before ANY compression attempt.

        Best-effort v1 bookkeeping, not issue #872 durable checkpoints or v2.
        A no-op, retained tail or failure deliberately permits extra echo.
        """
        del kwargs
        ledger = getattr(self, "_verbatim_ledger", None)
        session_key = getattr(self, "_active_session_id", "") or ""
        if ledger is not None:
            ledger.release(session_key, messages)

    def on_session_switch(
        self,
        new_session_id: str,
        *,
        parent_session_id: str = "",
        reset: bool = False,
        rewound: bool = False,
        **kwargs: Any,
    ) -> None:
        """Track session rotation for the verbatim ledger.

        Reset/rewound drops the session's context: clear the ledger for
        both the previous and the new session key so stale verbatim entries
        never suppress recall after the host rewinds.
        """
        del parent_session_id
        ledger = getattr(self, "_verbatim_ledger", None)
        previous = getattr(self, "_active_session_id", "") or ""
        self._active_session_id = str(new_session_id or "").strip()
        if self._active_session_id:
            callback_gateway_key = kwargs.get("gateway_session_key") or ""
            if callback_gateway_key:
                self._gateway_session_key = callback_gateway_key
            stable_scope = (
                callback_gateway_key
                or self._gateway_session_key
                or self._active_session_id
            )
            provider_session_id = f"hermes_{stable_scope}"
            with self._ensure_beam_access_lock():
                previous_session_id = self._session_id
                beam = self._beam
                if beam is not None:
                    beam.session_id = provider_session_id
                    if getattr(beam, "channel_id", None) == previous_session_id:
                        beam.channel_id = provider_session_id
                memory = getattr(self, "_memory", None)
                if memory is not None:
                    memory.session_id = provider_session_id
                    if getattr(memory, "channel_id", None) == previous_session_id:
                        memory.channel_id = provider_session_id
                self._session_id = provider_session_id
        if ledger is None or not ledger.enabled:
            return
        if reset or rewound:
            if previous:
                ledger.reset_session(previous)
            if self._active_session_id:
                ledger.reset_session(self._active_session_id)

    # Identity-significant expressions the user may voice about themselves or
    # their relationship to their work. When a match is found, the memory is
    # saved with source="identity" and higher importance so it survives
    # consolidation and remains recallable across sessions.
    _IDENTITY_SIGNALS: List[str] = [
        "feeling like",
        "imposter",
        "impostor",
        "barely know",
        "don't know my own",
        "don't even know how",
        "want them to feel",
        "i'm proud",
        "i feel like a",
        "i don't know how to",
    ]

    def _capture_identity_signals(self, user_content: str) -> None:
        if os.environ.get("MNEMOSYNE_DISABLE_IDENTITY_CAPTURE", "").strip().lower() in (
            "1", "true", "yes", "on",
        ):
            return
        content_lower = user_content.lower()
        for signal in self._IDENTITY_SIGNALS:
            if re.search(r'\b' + re.escape(signal) + r'\b', content_lower):
                # Save identity memory through normal write admission using the
                # active operation's policy snapshot so ignore_patterns and
                # write_classifier still govern raw user turns (#1452).
                from mnemosyne.core.filters import admit_memory_write

                policy = self._current_operation_write_policy()
                stored_identity = f"[IDENTITY] {user_content[:400]}"
                if not admit_memory_write(stored_identity, policy=policy)[0]:
                    return
                self._beam.remember(
                    content=stored_identity,
                    source="identity",
                    importance=0.85,
                    scope="global",
                    veracity="stated",
                    **_implicit_author_kwargs(
                        self._beam.remember, self._write_identity_kwargs()
                    ),
                    _write_policy=policy,
                    _write_policy_content=user_content,
                )
                break  # One identity memory per turn

    def _auto_sleep_snapshot_locked(self):
        """Return one immutable auto-sleep snapshot while Beam is locked."""
        if self._is_read_only_context():
            return None
        beam = self._beam
        if beam is None:
            return None
        stats = beam.get_working_stats()
        working = stats.get("total", 0)
        if working <= self._auto_sleep_threshold:
            return None

        cutoff = (
            datetime.now(timezone.utc).replace(tzinfo=None)
            - timedelta(hours=WORKING_MEMORY_TTL_HOURS // 2)
        ).strftime("%Y-%m-%d %H:%M:%S")
        eligible = beam._count_unconsolidated_before(cutoff)
        if eligible == 0:
            return None

        skip = self._reserve_reflection_budget("auto_sleep")
        if skip is not None:
            logger.info("Mnemosyne auto-sleep skipped: %s", json.dumps(skip))
            return None
        sleep_args = {
            "session_id": beam.session_id,
            "db_path": beam.db_path,
            "author_id": beam.author_id,
            "author_type": beam.author_type,
            "channel_id": beam.channel_id,
        }
        return working, eligible, sleep_args

    def _maybe_auto_sleep(self) -> None:
        try:
            with self._ensure_beam_access_lock():
                snapshot = self._auto_sleep_snapshot_locked()
                hermes_home = getattr(self._beam, "_host_llm_hermes_home", None)
            if snapshot is not None:
                working, eligible, sleep_args = snapshot
                logger.info("Mnemosyne auto-sleep: working=%d, eligible=%d > threshold=%d", working, eligible, self._auto_sleep_threshold)
                # Use session-scoped sleep to avoid timeout on large databases.
                # Create a SEPARATE BeamMemory instance for the daemon thread
                # so it gets its own SQLite connection via _thread_local.
                # Reusing self._beam.conn from a daemon thread races with the
                # main thread's sync_turn() writes, causing episodic INSERT
                # failures (commit rolled back by concurrent main-thread writes).
                beam_lock = self._ensure_beam_access_lock()
                def _sleep_isolated():
                    started = time.perf_counter()
                    try:
                        with beam_lock:
                            if self._is_read_only_context():
                                return
                            BeamClass = _get_beam_class()
                            sleep_beam = BeamClass(**sleep_args)
                            sleep_beam._host_llm_hermes_home = hermes_home
                            result = sleep_beam.sleep()
                    except Exception as inner:
                        _log_sleep_outcome("auto-sleep", started, error=inner)
                    else:
                        _log_sleep_outcome("auto-sleep", started, result)
                sleep_thread = threading.Thread(target=_sleep_isolated, daemon=True)
                sleep_thread.start()
                sleep_thread.join(timeout=self._AUTO_SLEEP_TIMEOUT_SECONDS)
                if sleep_thread.is_alive():
                    logger.warning("Mnemosyne auto-sleep timed out after %.0fs — consolidation deferred", self._AUTO_SLEEP_TIMEOUT_SECONDS)
        except Exception:
            pass

    def get_tool_schemas(self) -> List[Dict[str, Any]]:
        """Return configured tool schemas; independent of Beam initialization state."""
        schemas = self._configured_tool_schemas()
        if self._is_read_only_context():
            return [schema for schema in schemas if self._read_only_tool_allowed(schema["name"])]
        return schemas

    def _staged_storage_path(self) -> Optional[str]:
        """Return the database a staged write is meant for."""
        db_path = getattr(getattr(self, "_beam", None), "db_path", None)
        return str(Path(db_path).resolve()) if db_path else None

    def _staged_bank_scope(self) -> str:
        """Return the staging target bank name ('default' when non-isolated)."""
        if not getattr(self, "_profile_isolation_enabled", False):
            return "default"
        explicit = getattr(self, "_explicit_bank", "")
        if explicit:
            return explicit
        bank = self._resolve_profile_bank()
        return bank if bank else "default"

    def handle_tool_call(self, tool_name: str, args: Dict[str, Any], **kwargs) -> str:
        if tool_name == "mnemosyne_apply_pending":
            denial = _agent_pending_replay_error()
            if denial is not None:
                return denial
        depth_token = _active_tool_call_depth.set(_active_tool_call_depth.get() + 1)
        try:
            # Keep the live Beam stable for the entire operation. In particular,
            # callbacks must not observe the temporary scope used by pending replay.
            with self._ensure_beam_access_lock():
                return self._handle_tool_call_locked(tool_name, args, **kwargs)
        finally:
            _active_tool_call_depth.reset(depth_token)

    def _handle_tool_call_locked(self, tool_name: str, args: Dict[str, Any], **kwargs) -> str:
        """Dispatch one tool while the provider-wide Beam lock is held."""
        if self._is_read_only_context() and not self._read_only_tool_allowed(tool_name):
            return json.dumps({"error": "Mnemosyne is read-only in this context."})
        if tool_name == "mnemosyne_batch" and bool(args.get("dry_run", False)):
            try:
                if not self.has_tool(tool_name):
                    return json.dumps({"error": f"Unknown Mnemosyne tool: {tool_name}"})
            except ValueError as exc:
                return json.dumps({"error": str(exc)})
            return self._handle_batch(args)
        from mnemosyne.core.filters import write_policy_operation

        # Keep the private Beam/session stable for the operation, but hold the
        # surface-adapter publication lock only while policy and provider state
        # are captured. Long-running handlers must not prevent adapter
        # invalidation/publication.
        with self._ensure_surface_adapter_lock():
            policy_context = (
                write_policy_operation(self._resolve_effective_write_policy())
                if tool_name in self._WRITE_POLICY_TOOL_NAMES
                else nullcontext()
            )
        with policy_context:
            return self._dispatch_tool_call(tool_name, args, **kwargs)

    def _dispatch_tool_call(self, tool_name: str, args: Dict[str, Any], **kwargs) -> str:
        try:
            if not self.has_tool(tool_name):
                return json.dumps({"error": f"Unknown Mnemosyne tool: {tool_name}"})
        except ValueError as exc:
            return json.dumps({"error": str(exc)})
        if tool_name == "mnemosyne_sleep" and self._reflect_disabled_for_cron and (self._agent_context or "").strip().lower() == "cron":
            return json.dumps(self._reflection_skip_response("reflect_disabled_for_cron", "tool"))
        if not self._beam:
            # C27: structured response carries the actual failure reason
            # instead of a generic "not initialized" string. Status field
            # is parseable by tool consumers; `reason` is human-readable for
            # the agent to relay to the user. The `error` field is kept
            # alongside `status` so callers using the prior "if 'error' in
            # payload" pattern (codex review finding #4) don't silently
            # misclassify unavailable as success.
            reason = self._init_error_reason()
            return json.dumps({
                "status": "memory_unavailable",
                "tool": tool_name,
                "reason": reason,
                "reason_code": getattr(self, "_unavailable_reason_code", "never_initialized"),
                "error": f"Mnemosyne unavailable: {reason}",
            })
        try:
            if tool_name == "mnemosyne_remember":
                return self._handle_remember(args)
            elif tool_name == "mnemosyne_batch":
                return self._handle_batch(args)
            elif tool_name == "mnemosyne_recall":
                return self._handle_recall(args)
            elif tool_name == "mnemosyne_shared_remember":
                return self._handle_shared_remember(args)
            elif tool_name == "mnemosyne_shared_recall":
                return self._handle_shared_recall(args)
            elif tool_name == "mnemosyne_shared_forget":
                return self._handle_shared_forget(args)
            elif tool_name == "mnemosyne_shared_stats":
                return self._handle_shared_stats(args)
            elif tool_name == "mnemosyne_sleep":
                return self._handle_sleep(args)
            elif tool_name == "mnemosyne_resolve_conflicts":
                return self._handle_resolve_conflicts(args)
            elif tool_name == "mnemosyne_stats":
                return self._handle_stats(args)
            elif tool_name == "mnemosyne_invalidate":
                return self._handle_invalidate(args)
            elif tool_name == "mnemosyne_validate":
                return self._handle_validate(args)
            elif tool_name == "mnemosyne_get":
                return self._handle_get(args)
            elif tool_name == "mnemosyne_remember_media":
                return self._handle_remember_media(args)
            elif tool_name == "mnemosyne_triple_add":
                return self._handle_triple_add(args)
            elif tool_name == "mnemosyne_triple_end":
                return self._handle_triple_end(args)
            elif tool_name == "mnemosyne_triple_query":
                return self._handle_triple_query(args)
            elif tool_name == "mnemosyne_remember_canonical":
                return self._handle_remember_canonical(args)
            elif tool_name == "mnemosyne_recall_canonical":
                return self._handle_recall_canonical(args)
            elif tool_name == "mnemosyne_forget_canonical":
                return self._handle_forget_canonical(args)
            elif tool_name == "mnemosyne_apply_pending":
                return self._handle_apply_pending(args)
            elif tool_name == "mnemosyne_model_card":
                return self._handle_model_card(args)
            elif tool_name == "mnemosyne_model_refresh":
                return self._handle_model_refresh(args)
            elif tool_name == "mnemosyne_scratchpad_write":
                return self._handle_scratchpad_write(args)
            elif tool_name == "mnemosyne_scratchpad_read":
                return self._handle_scratchpad_read(args)
            elif tool_name == "mnemosyne_scratchpad_clear":
                return self._handle_scratchpad_clear(args)
            elif tool_name == "mnemosyne_export":
                return self._handle_export(args)
            elif tool_name == "mnemosyne_update":
                return self._handle_update(args)
            elif tool_name == "mnemosyne_forget":
                return self._handle_forget(args)
            elif tool_name == "mnemosyne_import":
                return self._handle_import(args)
            elif tool_name == "mnemosyne_diagnose":
                return self._handle_diagnose(args)
            elif tool_name == "mnemosyne_recall_diagnostics":
                return self._handle_recall_diagnostics(args)
            elif tool_name == "mnemosyne_task_progress":
                return self._handle_task_progress(args)
            elif tool_name == "mnemosyne_graph_query":
                return self._handle_graph_query(args)
            elif tool_name == "mnemosyne_graph_link":
                return self._handle_graph_link(args)
            elif tool_name.startswith("mnemosyne_sync_"):
                return self._handle_sync_tool(tool_name, args)
            elif tool_name.startswith("mnemosyne_persona_"):
                return self._handle_persona_tool(tool_name, args)
            else:
                return json.dumps({"error": f"Unknown Mnemosyne tool: {tool_name}"})
        except Exception as e:
            logger.error("Mnemosyne tool %s failed: %s", tool_name, e)
            return json.dumps({"error": f"Mnemosyne tool '{tool_name}' failed: {e}"})

    def _handle_sync_tool(self, tool_name: str, args: Dict[str, Any]) -> str:
        try:
            from hermes_memory_provider.sync_adapter import SyncAdapter

            while True:
                with self._ensure_surface_adapter_lock():
                    adapter = getattr(self, "_sync_adapter", None)
                    if adapter is not None:
                        return adapter.handle_tool_call(tool_name, args)
                    self._ensure_surface_beam_locked()
                    surface_beam = self._surface_beam
                    generation = getattr(self, "_surface_generation", 0)

                candidate = SyncAdapter(surface_beam, {})
                with self._ensure_surface_adapter_lock():
                    if (
                        generation != getattr(self, "_surface_generation", 0)
                        or self._surface_beam is not surface_beam
                    ):
                        candidate.shutdown()
                        continue
                    adapter = getattr(self, "_sync_adapter", None)
                    if adapter is None:
                        adapter = candidate
                        self._sync_adapter = adapter
                    else:
                        candidate.shutdown()
                    return adapter.handle_tool_call(tool_name, args)
        except Exception as exc:
            return json.dumps({
                "status": "error",
                "error": f"Sync adapter unavailable: {exc}",
            })

    def _handle_persona_tool(self, tool_name: str, args: Dict[str, Any]) -> str:
        try:
            adapter = getattr(self, "_persona_adapter", None)
            if adapter is None:
                from hermes_memory_provider.persona_adapter import PersonaAdapter
                adapter = PersonaAdapter(self._beam, {})
                self._persona_adapter = adapter
            return adapter.handle_tool_call(tool_name, args)
        except Exception as exc:
            return json.dumps({
                "status": "error",
                "error": f"Persona adapter unavailable: {exc}",
            })

    def _handle_remember(self, args: Dict[str, Any]) -> str:
        # Import at call-site so the provider module loads even when
        # the optional veracity_consolidation chain isn't on path
        # (BeamMemory ships a fallback). At call-time the import is
        # always satisfied because BeamMemory is already constructed.
        from mnemosyne.core.veracity_consolidation import clamp_veracity

        content = args.get("content", "")
        importance = float(args.get("importance", 0.5))
        source = args.get("source", "user")
        scope = args.get("scope", self._default_scope)
        valid_until = args.get("valid_until", None) or None
        extract_entities = bool(args.get("extract_entities", False))
        extract = bool(args.get("extract", False))
        metadata = args.get("metadata") or None
        veracity = clamp_veracity(
            args.get("veracity"), context="mnemosyne_remember"
        )
        # #914 (PR A): explicit tool args win over the provider-resolved
        # identity (agent_identity > MNEMOSYNE_AUTHOR_* env); the beam
        # read identity is never modified.
        author_id, author_type = _write_author(args, self._write_identity_kwargs())
        if not content:
            return json.dumps({"error": "content is required"})
        author_kwargs = _author_stamp_kwargs(
            self._beam.remember, author_id, author_type
        )
        if author_kwargs is None:
            if _caller_author_requested(args):
                return json.dumps(_author_stamp_core_upgrade_required("remember"))
            author_kwargs = {}
            author_id = author_type = None

        # Write-approval gate: stage unless the setting is readably off.
        approval = _write_approval_state()
        if approval != "off":
            from mnemosyne.core.filters import admit_memory_write

            policy = self._current_operation_write_policy()
            if not admit_memory_write(content, policy=policy)[0]:
                return json.dumps({"status": "filtered"})
            pid = _stage_pending_write({
                "tool": "mnemosyne_remember",
                "content": content,
                "importance": importance,
                "source": source,
                "scope": scope,
                "valid_until": valid_until,
                "extract_entities": extract_entities,
                "extract": extract,
                "metadata": metadata,
                "veracity": veracity,
                **({"author_id": author_id} if author_id is not None else {}),
                **({"author_type": author_type} if author_type is not None else {}),
            }, session_scope=self._session_id,
               channel_scope=str(getattr(self._beam, "channel_id", "") or ""),
               bank_scope=self._staged_bank_scope(),
               author={
                   key: value
                   for key, value in (
                       ("author_id", author_id),
                       ("author_type", author_type),
                   )
                   if value
               },
               storage_path=self._staged_storage_path())
            return json.dumps({
                "status": "staged",
                "pending_id": pid,
                "content_preview": content[:100],
                **_staged_notice(approval, "Not saved yet. This write is staged. It waits for human approval and cannot be applied from inside the agent. Tell the user it is pending, not saved."),
            })

        memory_id = self._beam.remember(
            content=content,
            importance=importance,
            source=source,
            scope=scope,
            valid_until=valid_until,
            extract_entities=extract_entities,
            extract=extract,
            metadata=metadata,
            veracity=veracity,
            _write_policy=self._current_operation_write_policy(),
            **author_kwargs,
        )
        if memory_id is None:
            return json.dumps({"status": "filtered"})
        self._audit_event(
            "remember", memory_id=memory_id, bank="private",
            scope=scope, source_tool="mnemosyne_remember",
        )
        return json.dumps({
            "status": "stored",
            "memory_id": memory_id,
            "content_preview": content[:100],
            "extract_entities": extract_entities,
            "extract": extract,
            "metadata": metadata,
            "veracity": veracity,
        })

    def _handle_batch(self, args: Dict[str, Any]) -> str:
        try:
            normalized = validate_batch_operations(args.get("operations"))
        except BatchValidationError as exc:
            return json.dumps(batch_validation_error_payload(exc))

        if bool(args.get("dry_run", False)):
            beam = self._beam
            if beam is None:
                return json.dumps({
                    "status": "error", "error": "preview_unavailable",
                    "validation": "target_eligibility_snapshot",
                    "reason_code": getattr(self, "_unavailable_reason_code", "never_initialized"),
                })
            # Older cores may still support apply without target-aware preview.
            try:
                from mnemosyne.batch_tool import BatchPreviewTarget, snapshot_preview_batch
            except ImportError:
                return json.dumps({"status": "error", "error": "preview_unavailable",
                                   "validation": "target_eligibility_snapshot"})
            target = BatchPreviewTarget(getattr(beam, "conn", None), getattr(beam, "session_id", None))
            return json.dumps(snapshot_preview_batch(normalized, target=target))

        # #914 (PR A): resolve the batch-level author once (tool args >
        # provider identity > env); per-operation payload author_id/author_type
        # still wins per op inside apply_beam_batch.
        batch_author_id, batch_author_type = _write_author(args, self._write_identity_kwargs())
        supports_author = _callable_accepts_keyword_params(
            apply_beam_batch, ("author_id", "author_type")
        )
        explicit_author = _caller_author_requested(args) or any(
            op["payload"].get("author_id") or op["payload"].get("author_type")
            for op in normalized
        )
        if explicit_author and not supports_author:
            return json.dumps(_author_stamp_core_upgrade_required("batch"))
        batch_author = _author_stamp_kwargs(
            apply_beam_batch, batch_author_id, batch_author_type
        ) or {}
        if not supports_author:
            batch_author_id = batch_author_type = None

        # Write-approval gate: stage each operation individually.
        # PR #926 finding 4: preserve the COMPLETE normalized payload so
        # approval replay can dispatch by action. update needs memory_id,
        # invalidate needs replacement_id; dropping them here would replay
        # every op as a content-based remember at apply time.
        approval = _write_approval_state()
        if approval != "off":
            from mnemosyne.core.filters import admit_memory_write

            policy = self._current_operation_write_policy()
            admitted = [
                admit_memory_write(
                    op["payload"]["content"], policy=policy
                )[0]
                for op in normalized
                if op.get("action") in {"remember", "update"}
                and op["payload"].get("content") is not None
            ]
            if not all(admitted):
                results = [
                    {
                        "index": op["index"],
                        "action": op["action"],
                        "status": "filtered",
                    }
                    for op in normalized
                ]
                return json.dumps({
                    "status": "filtered",
                    "staged": [],
                    "pending_ids": [],
                    "staged_actions": [],
                    "staged_count": 0,
                    "count": 0,
                    "filtered_count": len(results),
                    "results": results,
                    "message": "0 writes staged and nothing saved. All writes were filtered.",
                })
            staged = []
            staged_actions = []
            results = []
            for op in normalized:
                # #926 (CodeRabbit F1): validate_batch_operations() wraps each
                # op as {"index", "action", "payload": dict(op)} — every field
                # must be read from payload, not the top-level op, or the
                # staged record carries content='' and _handle_apply_pending
                # deletes it without writing (data loss). Pre-existing bug in
                # this dict from the write_approval gate lineage, fixed here.
                payload = op["payload"]
                action = op.get("action", "")
                explicit_author_id = payload.get("author_id")
                explicit_author_type = payload.get("author_type")
                if explicit_author_id or explicit_author_type:
                    op_author_id = explicit_author_id or None
                    op_author_type = explicit_author_type or None
                else:
                    op_author_id, op_author_type = batch_author_id, batch_author_type
                if action == "remember":
                    stage_content = payload.get("content", "")
                    stage_importance = payload.get("importance", 0.5)
                else:
                    stage_content = payload.get("content")
                    stage_importance = payload.get("importance")
                try:
                    pid = _stage_pending_write({
                        "tool": "mnemosyne_batch",
                        "action": action,
                        "index": op.get("index"),
                        "content": stage_content,
                        "importance": stage_importance,
                        "source": payload.get("source", "user"),
                        "scope": payload.get(
                            "scope", getattr(self, "_default_scope", "session")
                        ),
                        "valid_until": payload.get("valid_until"),
                        "extract_entities": payload.get("extract_entities", False),
                        "extract": payload.get("extract", False),
                        "metadata": payload.get("metadata"),
                        "veracity": payload.get("veracity"),
                        "memory_id": payload.get("memory_id"),
                        "replacement_id": payload.get("replacement_id"),
                        **({"author_id": op_author_id} if op_author_id is not None else {}),
                        **({"author_type": op_author_type} if op_author_type is not None else {}),
                    }, session_scope=str(getattr(self, "_session_id", "") or ""),
                       channel_scope=str(
                           getattr(getattr(self, "_beam", None), "channel_id", "") or ""
                       ),
                       bank_scope=self._staged_bank_scope(),
                       author=(
                           {
                               key: value
                               for key, value in (
                                   ("author_id", op_author_id),
                                   ("author_type", op_author_type),
                               )
                               if value
                           }
                           if action == "remember" else None
                       ),
                       storage_path=self._staged_storage_path())
                except Exception:
                    _rollback_staged_writes(staged)
                    raise
                staged.append(pid)
                staged_actions.append({"action": action, "pending_id": pid})
                results.append({
                    "index": op["index"], "action": action,
                    "status": "staged", "pending_id": pid,
                })
            return json.dumps({
                "status": "staged" if staged else "filtered",
                "staged": staged,
                "pending_ids": staged,
                "staged_actions": staged_actions,
                "staged_count": len(staged),
                "count": len(staged),
                "filtered_count": len(results) - len(staged),
                "results": results,
                **_staged_notice(approval, f"Not saved yet. {len(staged)} writes are staged. They wait for human approval and cannot be applied from inside the agent. Tell the user they are pending, not saved."),
            })

        return json.dumps(apply_beam_batch(
            self._beam,
            normalized,
            default_scope=self._default_scope,
            remember_source_default="user",
            remember_source_tool="mnemosyne_batch",
            audit_event=self._audit_event,
            extract_defaults_global=False,
            write_policy=self._current_operation_write_policy(),
            **batch_author,
        ))

    def _handle_recall(self, args: Dict[str, Any]) -> str:
        query = args.get("query", "")
        # Tool queries carry the same gateway speaker stamps as prefetch
        # (an agent forwarding a stamped message body); sanitize so
        # recall does not score rows on speaker-name tokens.
        query = _sanitize_prefetch_query(query)
        top_k = int(args.get("limit", 5))
        temporal_weight = float(args.get("temporal_weight", 0.0))
        query_time = args.get("query_time") or None
        temporal_halflife_hours = float(args.get("temporal_halflife", 24))
        explain = bool(args.get("explain", False))
        if not query.strip():
            return json.dumps({"error": "query is required"})

        # Forward configurable scoring weights ONLY when the caller actually
        # supplied them. beam.recall treats None as "fall back to env var or
        # default" via _normalize_weights; passing 0.0 / 0.5 / etc. when the
        # caller didn't ask for tuning would override that resolution and
        # break MNEMOSYNE_*_WEIGHT env-var deployments. See issue #45.
        recall_kwargs: Dict[str, Any] = {
            "top_k": top_k,
            "temporal_weight": temporal_weight,
            "query_time": query_time,
            "temporal_halflife": temporal_halflife_hours,
            "explain": explain,
        }
        for weight_key in ("vec_weight", "fts_weight", "importance_weight"):
            if weight_key in args:
                recall_kwargs[weight_key] = args[weight_key]
        # Apply the same non-blank filters to both banks before ranking.
        filter_kwargs = {}
        for filter_key in ("from_date", "to_date", "source", "veracity", "memory_type"):
            value = args.get(filter_key)
            if isinstance(value, str) and value.strip():
                filter_kwargs[filter_key] = value if filter_key == "source" else value.strip()

        label_filters = tuple(
            key for key in _LABEL_RECALL_FILTERS if key in filter_kwargs
        )
        if label_filters:
            if not _beam_supports_label_recall_filters(self._beam, label_filters):
                return json.dumps({
                    "error": _label_recall_filter_upgrade_error(label_filters),
                })
            if (
                self._shared_surface_read
                and self._surface_beam is not None
                and not _beam_supports_label_recall_filters(
                    self._surface_beam, label_filters
                )
            ):
                return json.dumps({
                    "error": _label_recall_filter_upgrade_error(label_filters),
                })

        tracking = {"_track_recall": False} if self._is_read_only_context() else {}
        recall_kwargs.update(tracking)
        recall_payload = self._beam.recall(query, **recall_kwargs, **filter_kwargs)
        explain_payload = None
        if explain:
            explain_payload = recall_payload.get("explain", {})
            results = recall_payload.get("results", [])
        else:
            results = recall_payload

        # Tag private results with their bank so callers can distinguish from
        # shared-surface entries when surface read is enabled.
        for r in results:
            r.setdefault("bank", "private")

        # Optionally merge shared-surface results. Each surface result keeps
        # its own score (computed by the surface beam) and is tagged
        # bank="surface" / shared_surface=True. We merge the two ranked lists
        # by score (when present) and truncate to top_k overall.
        if self._shared_surface_read:
            try:
                self._ensure_surface_beam()
            except Exception as exc:
                logger.warning("Mnemosyne shared surface read failed: %s", exc)
            if self._surface_beam is not None:
                if label_filters and not _beam_supports_label_recall_filters(
                    self._surface_beam, label_filters
                ):
                    return json.dumps({
                        "error": _label_recall_filter_upgrade_error(label_filters),
                    })
                try:
                    surface_results = self._surface_beam.recall(
                        query, top_k=top_k, **filter_kwargs, **tracking
                    )
                    for r in surface_results:
                        r["shared_surface"] = True
                        r["bank"] = self._shared_surface_bank
                    combined = list(results) + list(surface_results)
                    combined.sort(key=lambda x: x.get("score") or 0.0, reverse=True)
                    results = combined[:top_k]
                    if explain_payload is not None:
                        explain_payload.setdefault("provider", {})["shared_surface_untraced"] = len(surface_results)
                except Exception as exc:
                    logger.warning("Mnemosyne shared surface recall failed: %s", exc)

        response = {
            "query": query,
            "count": len(results),
            "temporal_weight": temporal_weight,
            "shared_surface_read": self._shared_surface_read,
            "results": results,
        }
        if explain_payload is not None:
            response["explain"] = explain_payload
        return json.dumps(response)

    @staticmethod
    def _surface_hash(content: str) -> str:
        import hashlib
        normalized = " ".join(str(content).lower().split())
        return hashlib.sha256(f"surface:v1:{normalized}".encode("utf-8")).hexdigest()[:24]

    @staticmethod
    def _surface_label(content: str, kind: str) -> str:
        prefixes = ("surface meta:", "surface preference:", "surface correction:", "surface identity:", "surface fact:")
        if content.lower().startswith(prefixes):
            return content
        label = {
            "meta": "Surface meta",
            "preference": "Surface preference",
            "correction": "Surface correction",
            "identity": "Surface identity",
        }.get(kind, "Surface meta")
        return f"{label}: {content}"

    def _ensure_surface_beam(self) -> None:
        with self._ensure_surface_adapter_lock():
            self._ensure_surface_beam_locked()

    def _ensure_surface_beam_locked(self) -> None:
        if self._surface_beam is not None:
            return
        BeamMemory = _get_beam_class()
        shared_path = self._shared_surface_path or (_mnemosyne_root / "data" / "shared" / "mnemosyne.db")
        shared_path.parent.mkdir(parents=True, exist_ok=True)
        self._shared_surface_path = shared_path
        # #914: surface rows are stamped per-write via remember(..., author_id=...)
        # in _handle_shared_remember; the beam itself stays author-less so
        # shared-surface recall remains unscoped.
        with _private_core_connection():
            surface_beam = BeamMemory(session_id="hermes_shared_surface", db_path=shared_path)
        self._surface_beam = surface_beam
        logger.info("Mnemosyne shared surface initialized: db=%s", shared_path)

    def _require_surface_beam(self) -> Optional[str]:
        try:
            self._ensure_surface_beam()
        except Exception as exc:
            logger.warning("Mnemosyne shared surface init failed: %s", exc)
        if self._surface_beam is None:
            return "shared surface DB is not initialized"
        return None

    def _handle_shared_remember(self, args: Dict[str, Any]) -> str:
        from mnemosyne.core.veracity_consolidation import clamp_veracity
        err = self._require_surface_beam()
        if err:
            return json.dumps({"error": err})
        content = (args.get("content") or "").strip()
        if not content:
            return json.dumps({"error": "content is required"})
        if content.startswith("[USER]") or content.startswith("[ASSISTANT]"):
            return json.dumps({"error": "raw conversation content is not allowed in shared memory"})
        kind = (args.get("kind") or "meta").strip().lower()
        if kind not in {"meta", "preference", "correction", "identity"}:
            return json.dumps({"error": "kind must be one of: meta, preference, correction, identity"})
        importance = max(0.0, min(float(args.get("importance", 0.8)), 1.0))
        metadata = args.get("metadata") or {}
        if not isinstance(metadata, dict):
            return json.dumps({"error": "metadata must be an object"})
        veracity = clamp_veracity(args.get("veracity"), context="mnemosyne_shared_remember")
        # #914 (PR A): explicit tool args win over the provider identity;
        # surface rows are stamped per-write, the beam stays author-less.
        author_id, author_type = _write_author(args, self._write_identity_kwargs())
        author_kwargs = _author_stamp_kwargs(
            self._surface_beam.remember, author_id, author_type
        )
        if author_kwargs is None:
            if _caller_author_requested(args):
                return json.dumps(_author_stamp_core_upgrade_required("shared_remember"))
            author_kwargs = {}
        surface_content = self._surface_label(content, kind)
        stable_id = "sf_" + self._surface_hash(surface_content)
        meta = dict(metadata)
        meta.update({"shared_memory": True, "surface_kind": kind, "write_path": "manual_tool", "source_profile_session": self._session_id})
        existing_id = self._surface_beam._find_duplicate(surface_content)
        memory_id = self._surface_beam.remember(
            content=surface_content,
            source="surface_manual",
            importance=importance,
            metadata=meta,
            scope="global",
            memory_id=stable_id,
            veracity=veracity,
            _write_policy=self._current_operation_write_policy(),
            _write_policy_content=content,
            **author_kwargs,
        )
        if memory_id is None:
            return json.dumps({"status": "filtered"})
        self._audit_event(
            "shared_remember", memory_id=memory_id, bank="surface",
            scope="global", source_tool="mnemosyne_shared_remember",
            metadata={"kind": kind, "existing": bool(existing_id)},
        )
        return json.dumps({
            "status": "existing_shared" if existing_id else "stored_shared",
            "memory_id": memory_id,
            "content_preview": surface_content[:120],
            "shared_db": str(self._shared_surface_path or ""),
            "kind": kind,
            "veracity": veracity,
        })

    def _handle_shared_recall(self, args: Dict[str, Any]) -> str:
        err = self._require_surface_beam()
        if err:
            return json.dumps({"error": err})
        query = args.get("query", "")
        if not query:
            return json.dumps({"error": "query is required"})
        top_k = int(args.get("limit", 5))
        results = []
        tracking = {"_track_recall": False} if self._is_read_only_context() else {}
        for r in self._surface_beam.recall(query, top_k=top_k, **tracking):
            r = dict(r)
            r["shared_surface"] = True
            r["bank"] = self._shared_surface_bank
            results.append(r)
        return json.dumps({"query": query, "count": len(results), "shared_db": str(self._shared_surface_path or ""), "results": results})

    def _handle_shared_forget(self, args: Dict[str, Any]) -> str:
        err = self._require_surface_beam()
        if err:
            return json.dumps({"error": err})
        memory_id = (args.get("memory_id") or "").strip()
        if not memory_id:
            return json.dumps({"error": "memory_id is required"})
        ok = self._surface_beam.forget_working(memory_id)
        if ok:
            self._audit_event(
                "shared_forget", memory_id=memory_id, bank="surface",
                source_tool="mnemosyne_shared_forget",
            )
        return json.dumps({"status": "deleted" if ok else "not_found", "memory_id": memory_id, "shared_db": str(self._shared_surface_path or "")})

    def _handle_shared_stats(self, args: Dict[str, Any]) -> str:
        err = self._require_surface_beam()
        if err:
            return json.dumps({"error": err})
        return json.dumps({"provider": "mnemosyne_shared", "shared_db": str(self._shared_surface_path or ""), "working": self._surface_beam.get_working_stats(), "episodic": self._surface_beam.get_episodic_stats()})

    def _handle_sleep(self, args: Dict[str, Any]) -> str:
        skip = self._reserve_reflection_budget("tool")
        if skip is not None:
            return json.dumps(skip)
        dry_run = bool(args.get("dry_run", False))
        force = bool(args.get("force", False))
        all_sessions = bool(args.get("all_sessions", False))
        if all_sessions and hasattr(self._beam, "sleep_all_sessions"):
            result = self._beam.sleep_all_sessions(dry_run=dry_run, force=force)
        else:
            result = self._beam.sleep(dry_run=dry_run, force=force)
        working = self._beam.get_working_stats()
        episodic = self._beam.get_episodic_stats()
        if not dry_run:
            self._audit_event(
                "sleep", bank="private", source_tool="mnemosyne_sleep",
                metadata={"all_sessions": all_sessions, "status": result.get("status")},
            )
        return json.dumps({"status": result.get("status", "consolidated"), "result": result, "working": working, "episodic": episodic})

    def _handle_resolve_conflicts(self, args: Dict[str, Any]) -> str:
        """Invoke the opt-in cross-session conflict resolver.

        `dry_run=True` previews without superseding memories or apply audits.
        Explicit `llm_eval=True` can call the LLM and write cost records even
        when the LLM detection flag is off. Apply and evaluated preview reserve
        one reflection call before core execution, without refunds."""
        dry_run = bool(args.get("dry_run", False))
        llm_eval = bool(args.get("llm_eval", False))
        if not hasattr(self._beam, "resolve_cross_session_conflicts"):
            return json.dumps({
                "status": "unavailable",
                "message": "resolve_cross_session_conflicts is not available on this beam",
            })
        # Apply can issue one LLM validation request per flagged pair when
        # MNEMOSYNE_LLM_CONFLICT_DETECTION is on; reserve the reflection budget
        # like _handle_sleep does for the same class of work. Dry runs are
        # deterministic and make no LLM calls unless llm_eval is requested.
        if not dry_run or llm_eval:
            skip = self._reserve_reflection_budget("tool")
            if skip is not None:
                return json.dumps(skip)
        result = self._beam.resolve_cross_session_conflicts(
            dry_run=dry_run,
            llm_eval=llm_eval,
        )
        if not dry_run and int(result.get("invalidated", 0)):
            try:
                self._audit_event(
                    "resolve_conflicts",
                    bank="private",
                    source_tool="mnemosyne_resolve_conflicts",
                    metadata={
                        "pairs_flagged": int(result.get("pairs_flagged", 0)),
                        "conflicts_resolved": int(result.get("conflicts_resolved", 0)),
                        "invalidated": int(result.get("invalidated", 0)),
                    },
                )
            except Exception:
                pass
        return json.dumps(result)

    def _handle_stats(self, args: Dict[str, Any]) -> str:
        working = self._beam.get_working_stats()
        episodic = self._beam.get_episodic_stats()
        memoria = self._beam.get_memoria_stats()
        return json.dumps({"provider": "mnemosyne", "session_id": self._session_id, "working": working, "episodic": episodic, "memoria": memoria})

    def _invalidate_target_active(self, beam: Any, memory_id: str) -> bool:
        """True when `memory_id` is still an ACTIVE row for this beam.

        BeamMemory.invalidate() refuses to touch a row that is superseded or
        expired, while BeamMemory.get() happily returns such rows too — so a
        failed invalidation can only blame the replacement when the target
        itself still passes core's visibility predicate. Mirrors exactly that
        predicate. When the query cannot run, only a get() row that POSITIVELY
        declares both status fields unset counts as active: the real
        BeamMemory.get() shape omits superseded_by/valid_until entirely, and
        absent fields mean UNKNOWN, not active. An unknown state fails closed
        (memory_not_found) rather than blaming a healthy replacement.
        """
        try:
            now = datetime.now(timezone.utc).isoformat()
            cursor = beam.conn.cursor()
            for table in ("working_memory", "episodic_memory"):
                cursor.execute(
                    f"SELECT 1 FROM {table} "
                    "WHERE id = ? AND (session_id = ? OR scope = 'global') "
                    "AND superseded_by IS NULL "
                    "AND (valid_until IS NULL OR julianday(valid_until) > julianday(?)) LIMIT 1",
                    (memory_id, getattr(beam, "session_id", None), now),
                )
                if cursor.fetchone() is not None:
                    return True
            return False
        except Exception:
            # Degraded path — see the contract above: activity is only
            # claimed when the row declares it, never inferred from absent
            # fields (review on #1113, third round).
            try:
                row = beam.get(memory_id)
            except Exception:
                return False
            if row is None:
                return False
            if "superseded_by" not in row or "valid_until" not in row:
                return False
            return not row["superseded_by"] and not row["valid_until"]

    def _handle_invalidate(self, args: Dict[str, Any]) -> str:
        memory_id = args.get("memory_id", "")
        replacement_id = args.get("replacement_id", None) or None
        bank = str(args.get("bank", "") or "").strip().lower() or None
        if not memory_id:
            return json.dumps({"error": "memory_id is required"})
        if bank not in (None, "private", "surface"):
            return json.dumps({"error": f"unknown bank: {bank}"})
        if replacement_id == memory_id:
            # A row can never supersede itself; core rejects this before any
            # visibility lookup. Say so here so the reporting below stays
            # truthful about ids that were actually looked up.
            return json.dumps({"error": "replacement_id must differ from memory_id"})
        # Surface routing: an explicit bank= surface wins; otherwise the id
        # namespace decides. Every shared-surface row carries the generation-
        # pinned "sf_" prefix minted by _handle_shared_remember; private ids are
        # bare hex. Without this branch the private beam answered
        # memory_not_found for every sf_ id, so a replacement-bearing
        # invalidation could never land on the surface (#1050 work-order (a)).
        if bank is None:
            bank = "surface" if memory_id.startswith("sf_") else "private"
        if bank == "surface":
            err = self._require_surface_beam()
            if err:
                return json.dumps({"error": err})
            target_beam = self._surface_beam
        else:
            if not self._beam:
                return json.dumps({"error": "private beam not initialized"})
            target_beam = self._beam
        ok = target_beam.invalidate(
            memory_id, replacement_id=replacement_id if replacement_id else None
        )
        self._audit_event(
            "invalidate", memory_id=memory_id, bank=bank,
            source_tool="mnemosyne_invalidate",
            metadata={"replacement_id": replacement_id, "invalidated": ok} if replacement_id else {"invalidated": ok},
        )
        if not ok:
            if replacement_id and self._invalidate_target_active(target_beam, memory_id):
                # The target is still an ACTIVE row in this bank, so the only
                # remaining reason the invalidation can fail is that the
                # replacement id is not an active row there. Tell the caller
                # which id to correct. (A bare get() cannot decide this: it
                # also returns superseded and expired rows, which would let
                # an inactive target wrongly blame a healthy replacement.)
                return json.dumps({
                    "status": "replacement_not_found",
                    "memory_id": memory_id,
                    "replacement_id": replacement_id,
                    "bank": bank,
                })
            return json.dumps({"status": "memory_not_found", "memory_id": memory_id, "bank": bank})
        return json.dumps({"status": "invalidated", "memory_id": memory_id, "bank": bank})

    def _handle_validate(self, args: Dict[str, Any]) -> str:
        """Collaborative attestation: any agent can attest, update, invalidate,
        or delete any memory in either bank. Original author_id is preserved.
        validator/validated_at/validation_count on the live row capture the
        most recent attester. memory_validations table holds last 3 entries
        (trim trigger maintains the ring buffer).
        """
        memory_id = args.get("memory_id", "")
        action = args.get("action", "")
        store = args.get("store")
        deprecated_alias = False
        if store is None:
            # Pre-4.0 callers carried the selector in ``bank``. Honour it, say so.
            store = args.get("bank", "private")
            deprecated_alias = "bank" in args
        bank = store
        validator = args.get("validator") or self._agent_identity or "unknown"
        new_content = args.get("new_content", "")
        note = args.get("note", "")

        if not memory_id:
            return json.dumps({"error": "memory_id is required"})
        if action not in ("attest", "update", "invalidate", "delete"):
            return json.dumps({"error": f"unknown action: {action}"})
        if store not in ("private", "surface"):
            return json.dumps({"error": f"unknown store: {store}"})
        if action == "update" and not new_content:
            return json.dumps({"error": "new_content is required for action='update'"})
        from mnemosyne.core.filters import admit_memory_write

        policy = self._current_operation_write_policy()
        persisted_inputs = (
            validator,
            new_content if action == "update" else None,
            note,
        )
        if any(value and not admit_memory_write(value, policy=policy)[0]
               for value in persisted_inputs):
            return json.dumps({
                "status": "filtered",
                "memory_id": memory_id,
                "store": store,
                "bank": bank,
            })

        # Pick the right beam (private vs surface)
        if store == "surface":
            err = self._require_surface_beam()
            if err:
                return json.dumps({"error": err})
            target_beam = self._surface_beam
        else:
            if not self._beam:
                return json.dumps({"error": "private beam not initialized"})
            target_beam = self._beam

        conn = target_beam.conn

        # Verify the memory exists in this bank
        existing = conn.execute(
            "SELECT id, author_id, content FROM working_memory WHERE id = ?",
            (memory_id,),
        ).fetchone()
        if not existing:
            return json.dumps({
                "error": "memory_not_found",
                "memory_id": memory_id,
                "store": store,
                "bank": bank,
            })

        if action == "delete":
            # Align the destructive path with BeamMemory.forget_working: a caller
            # may only delete a memory its own session can see, honouring the
            # configured cross-session setting. Resolved before the cascade so a
            # foreign private id is memory_not_found rather than a partially
            # applied delete (#930).
            from mnemosyne.core.beam import (
                _cross_session_enabled,
                _session_scope_filter,
                _session_scope_params,
            )
            cross_session = _cross_session_enabled()
            scope_sql = _session_scope_filter(cross_session=cross_session)
            scope_params = _session_scope_params(
                target_beam.session_id, cross_session=cross_session
            )
            visible = conn.execute(
                f"SELECT 1 FROM working_memory WHERE id = ? AND {scope_sql}",
                (memory_id, *scope_params),
            ).fetchone()
            if visible is None:
                return json.dumps({
                    "error": "memory_not_found",
                    "memory_id": memory_id,
                    "store": store,
                "bank": bank,
                })

        author_id = existing[1]
        prev_content = existing[2]

        # Apply the action atomically
        try:
            # Roll the whole cascade back on any failure, including the
            # validation-log insert below. Without the guard the deletes stayed
            # pending on this long-lived connection after a failed call, and a
            # later unrelated commit made them permanent (#904).
            from mnemosyne.core.beam import _guarded_transaction, _wm_vec_available
            with _guarded_transaction(conn):
                if action == "delete":
                    # Cascade the memory's support rows before the parent row, so a
                    # delete cannot leave orphaned annotations, embeddings, vector
                    # rows or gists behind (#904).
                    conn.execute("DELETE FROM memory_embeddings WHERE memory_id = ?", (memory_id,))
                    conn.execute("DELETE FROM annotations WHERE memory_id = ?", (memory_id,))
                    row = conn.execute(
                        "SELECT rowid FROM working_memory WHERE id = ?", (memory_id,)
                    ).fetchone()
                    if row is not None and _wm_vec_available(conn):
                        conn.execute("DELETE FROM vec_working WHERE rowid = ?", (row[0],))
                    gists_table = conn.execute(
                        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'gists'"
                    ).fetchone()
                    if gists_table is not None:
                        conn.execute("DELETE FROM gists WHERE memory_id = ?", (memory_id,))
                    conn.execute("DELETE FROM working_memory WHERE id = ?", (memory_id,))
                    if not target_beam._memory_has_surviving_parent(conn, memory_id):
                        target_beam._delete_memory_validation_history(conn, memory_id)
                elif action == "update":
                    conn.execute(
                        "UPDATE working_memory SET content = ?, validator = ?, "
                        "validated_at = CURRENT_TIMESTAMP, "
                        "validation_count = COALESCE(validation_count, 0) + 1 "
                        "WHERE id = ?",
                        (new_content, validator, memory_id),
                    )
                elif action == "invalidate":
                    conn.execute(
                        "UPDATE working_memory SET valid_until = CURRENT_TIMESTAMP, "
                        "validator = ?, validated_at = CURRENT_TIMESTAMP, "
                        "validation_count = COALESCE(validation_count, 0) + 1 "
                        "WHERE id = ?",
                        (validator, memory_id),
                    )
                else:  # attest
                    conn.execute(
                        "UPDATE working_memory SET validator = ?, "
                        "validated_at = CURRENT_TIMESTAMP, "
                        "validation_count = COALESCE(validation_count, 0) + 1 "
                        "WHERE id = ?",
                        (validator, memory_id),
                    )

                # Append to ring buffer (trigger trims to last 3 per memory_id)
                conn.execute(
                    "INSERT INTO memory_validations "
                    "(memory_id, validator, action, new_content, note) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (memory_id, validator, action,
                     new_content if action == "update" else None,
                     note or None),
                )
        except Exception as exc:
            # The guard above has already rolled the mutation back; log before
            # failing soft so a schema or database fault in the cascade leaves a
            # Hermes-side trace rather than only a JSON error string.
            logger.exception("Mnemosyne: validate %s failed for %s", action, memory_id)
            return json.dumps({
                "error": "validation_failed",
                "reason": str(exc),
                "memory_id": memory_id,
            })

        # Audit log if available
        try:
            if hasattr(self, "_audit_event"):
                self._audit_event(
                    action=f"validate_{action}",
                    memory_id=memory_id,
                    bank=bank,
                    source_tool="mnemosyne_validate",
                )
        except Exception:
            logger.debug("Mnemosyne audit event failed for validate", exc_info=True)

        result = {
            "status": f"validation_{action}",
            "memory_id": memory_id,
            "store": store,
                "bank": bank,
            "validator": validator,
            "author_id": author_id,
            "previous_content": prev_content[:200] if prev_content else None,
        }
        if deprecated_alias:
            result["deprecated"] = (
                "bank='private'|'surface' is a deprecated alias for store; "
                "pass store=... instead. The alias is removed in 5.0."
            )
        return json.dumps(result)

    def _handle_remember_media(self, args: Dict[str, Any]) -> str:
        """Register media and, if understanding is enabled, describe it.

        Guards shared with MCP live in ``mnemosyne.core.media_tool``: local
        paths only inside MNEMOSYNE_MEDIA_ALLOWED_PATHS, no internal URLs,
        bounded inline payloads. The provider's bank is fixed per profile, so
        no tenant ``bank`` argument is accepted.
        """
        from mnemosyne.core.media_tool import remember_media_tool

        if not self._beam:
            return json.dumps({"status": "error", "error": "private beam not initialized"})
        return json.dumps(
            remember_media_tool(self._beam, args, default_scope=self._default_scope),
            default=str,
        )

    def _handle_get(self, args: Dict[str, Any]) -> str:
        memory_id = args.get("memory_id", "")
        if not memory_id:
            return json.dumps({"error": "memory_id is required"})
        result = self._beam.get(memory_id)
        if result is None:
            return json.dumps({"status": "not_found", "memory_id": memory_id})
        return json.dumps({"status": "ok", "memory": result})

    def _handle_triple_add(self, args: Dict[str, Any]) -> str:
        subject = args.get("subject", "")
        predicate = args.get("predicate", "")
        obj = args.get("object", "")
        valid_from = args.get("valid_from", None) or None
        if not all([subject, predicate, obj]):
            return json.dumps({"error": "subject, predicate, and object are required"})
        from mnemosyne.core.filters import admit_memory_write
        policy = self._current_operation_write_policy()
        if any(
            not admit_memory_write(value, policy=policy)[0]
            for value in (subject, predicate, obj)
        ):
            return json.dumps({"status": "filtered"})
        valid_until = args.get("valid_until", None) or None
        source = args.get("source", "") or "inferred"
        confidence = args.get("confidence", 1.0)
        supersede = args.get("supersede", True)
        add_triple, _ = _get_triple_module()
        triple_id = add_triple(subject, predicate, obj, valid_from=valid_from,
                               valid_until=valid_until, source=source,
                               confidence=confidence, supersede=supersede,
                               db_path=self._beam.db_path)
        return json.dumps({"status": "stored", "triple_id": triple_id})

    def _handle_triple_end(self, args: Dict[str, Any]) -> str:
        subject = args.get("subject", "")
        predicate = args.get("predicate", "")
        if not all([subject, predicate]):
            return json.dumps({"error": "subject and predicate are required"})
        obj = args.get("object", "") or None
        valid_until = args.get("valid_until", None) or None
        from mnemosyne.core.triples import end_triple
        n = end_triple(subject, predicate, object=obj, valid_until=valid_until,
                       db_path=self._beam.db_path)
        return json.dumps({"status": "ended", "count": n})

    def _handle_triple_query(self, args: Dict[str, Any]) -> str:
        subject = args.get("subject", "") or None
        predicate = args.get("predicate", "") or None
        obj = args.get("object", "") or None
        as_of = args.get("as_of", "") or None
        _, query_triples = _get_triple_module()
        results = query_triples(subject=subject, predicate=predicate, object=obj,
                                as_of=as_of, db_path=self._beam.db_path)
        return json.dumps({"count": len(results), "results": results})

    def _canonical_owner(self) -> str:
        """Owner id for canonical reads/writes: the active profile identity.

        Derived internally and never taken from tool args, so a profile cannot
        read or write another profile's canonical bank — owner isolation is
        enforced by construction. Falls back to "default" when no profile
        identity is set (single-profile / non-persona deployments)."""
        return (getattr(self, "_agent_identity", None) or "").strip() or "default"

    def _handle_remember_canonical(self, args: Dict[str, Any]) -> str:
        category = (args.get("category") or "").strip()
        name = (args.get("name") or "").strip()
        body = (args.get("body") or "").strip()
        if not category or not name:
            return json.dumps({"error": "category and name are required"})
        if not body:
            return json.dumps({"error": "body is required"})
        source = args.get("source") or "canonical_tool"
        try:
            confidence = float(args.get("confidence", 1.0))
        except (TypeError, ValueError):
            confidence = 1.0
        owner_id = self._canonical_owner()
        row = self._beam.canonical.remember(
            owner_id, category, name, body,
            source=source, confidence=confidence,
        )
        if row is None:
            return json.dumps({"status": "filtered", "store": "canonical"})
        status = row.pop("status", "stored")
        self._audit_event(
            "remember_canonical", bank="canonical",
            source_tool="mnemosyne_remember_canonical",
            metadata={"category": category, "name": name, "status": status,
                      "version": row.get("version")},
        )
        return json.dumps({
            "status": status,
            "owner_id": owner_id,
            "category": category,
            "name": name,
            "version": row.get("version"),
            "body_preview": body[:120],
        })

    def _handle_recall_canonical(self, args: Dict[str, Any]) -> str:
        category = (args.get("category") or "").strip()
        name = (args.get("name") or "").strip()
        query = (args.get("query") or "").strip()
        include_history = bool(args.get("include_history", False))
        try:
            limit = int(args.get("limit", 10))
        except (TypeError, ValueError):
            limit = 10
        owner_id = self._canonical_owner()
        store = self._beam.canonical

        # Free-text search mode.
        if query:
            results = store.search(owner_id, query, limit=limit)
            return json.dumps({"mode": "search", "owner_id": owner_id,
                               "query": query, "count": len(results),
                               "results": results})
        # Exact slot read (optionally with history).
        if category and name:
            if include_history:
                results = store.history(owner_id, category, name)
                return json.dumps({"mode": "history", "owner_id": owner_id,
                                   "category": category, "name": name,
                                   "count": len(results), "results": results})
            row = store.recall(owner_id, category, name)
            return json.dumps({"mode": "recall", "owner_id": owner_id,
                               "category": category, "name": name,
                               "found": row is not None, "result": row})
        # List mode (whole bank, or one category).
        results = store.list(owner_id, category=category or None)
        return json.dumps({"mode": "list", "owner_id": owner_id,
                           "category": category or None,
                           "count": len(results), "results": results})

    def _handle_forget_canonical(self, args: Dict[str, Any]) -> str:
        category = (args.get("category") or "").strip()
        name = (args.get("name") or "").strip()
        if not category or not name:
            return json.dumps({"error": "category and name are required"})
        owner_id = self._canonical_owner()
        store = getattr(self._beam, "canonical", None)
        if store is None:
            from mnemosyne.core.canonical import CanonicalStore
            store = CanonicalStore(db_path=self._beam.db_path, conn=self._beam.conn)
            self._beam.canonical = store
        retired = store.forget(owner_id, category, name)
        return json.dumps({"retired": retired, "owner_id": owner_id,
                           "category": category, "name": name})

    def _handle_model_card(self, args: Dict[str, Any]) -> str:
        category = (args.get("category") or "").strip()
        if not category:
            return json.dumps({"error": "category is required"})
        title = (args.get("title") or "").strip() or None
        raw_names = args.get("names") or []
        if isinstance(raw_names, str):
            names = [n.strip() for n in raw_names.split(",") if n.strip()]
        else:
            names = [str(n).strip() for n in raw_names if str(n).strip()]
        owner_id = self._canonical_owner()
        store = getattr(self._beam, "canonical", None)
        if store is None:
            from mnemosyne.core.canonical import CanonicalStore
            store = CanonicalStore(db_path=self._beam.db_path, conn=self._beam.conn)
            self._beam.canonical = store
        card = store.model_card(owner_id, category, title=title, names=names or None)
        return json.dumps(card)

    def _handle_apply_pending(self, args: Dict[str, Any]) -> str:
        """Replay staged pending mutations through the BEAM write path.

        Agent replay is disabled while write approval is enabled. With
        approval off, existing records replay without re-staging.
        """
        denial = _agent_pending_replay_error()
        if denial is not None:
            return denial
        pending_ids = (args or {}).get("pending_ids") or []
        return self._replay_pending_records(
            pending_ids,
            source_tool="mnemosyne_apply_pending",
        )

    def _replay_pending_records(
        self,
        pending_ids: Any,
        *,
        source_tool: str = "mnemosyne_apply_pending",
        _approval_token: object = None,
        pending_dir: Optional[Path] = None,
        expected_digests: Optional[Dict[str, str]] = None,
        allow_retarget: bool = False,
    ) -> str:
        """Replay staged pending mutations through the BEAM write path."""
        if _approval_token is not _HUMAN_CLI_APPROVAL_TOKEN or _in_active_tool_call():
            denial = _agent_pending_replay_error()
            if denial is not None:
                return denial
            if _in_active_tool_call() and _approval_token is _HUMAN_CLI_APPROVAL_TOKEN:
                return json.dumps({
                    "status": "approval_required",
                    "error": "agent_pending_replay_disabled",
                    "message": (
                        "Pending writes cannot be approved from inside an active "
                        "agent tool call."
                    ),
                })
        from mnemosyne.core.veracity_consolidation import clamp_veracity

        policy = self._current_operation_write_policy()

        if isinstance(pending_ids, str):
            pending_ids = [pid.strip() for pid in pending_ids.split(",") if pid.strip()]

        if pending_dir is None:
            pending_dir = _resolve_pending_hermes_home() / "pending" / "memory"
        pending_dir = pending_dir.resolve()
        applied = []
        failed = []
        cleanup_failed = []

        for pid in pending_ids:
            # Validate pid is a safe identifier: no path traversal
            if not isinstance(pid, str) or not pid.strip():
                failed.append({"id": str(pid), "error": "invalid: empty"})
                continue
            pid = pid.strip()
            if not all(c.isalnum() and c.isascii() for c in pid):
                failed.append({"id": pid, "error": "invalid: non-alphanumeric"})
                continue
            if len(pid) > 64:
                failed.append({"id": pid, "error": "invalid: too long"})
                continue
            record_path = (pending_dir / f"{pid}.json").resolve()
            if str(record_path.parent) != str(pending_dir):
                failed.append({"id": pid, "error": "invalid: path traversal"})
                continue
            if not record_path.is_file():
                failed.append({"id": pid, "error": "pending record not found"})
                continue

            try:
                claim_path = _claim_pending_record(record_path)
            except PendingClaimError as claim_exc:
                # A claim that failed for an OS reason is NOT "already claimed":
                # the record is still pending and the cause is actionable.
                # Continue so one unclaimable record cannot abort the batch.
                failed.append({
                    "id": pid,
                    "error": f"pending record not claimable: {claim_exc}",
                })
                continue
            if claim_path is None:
                failed.append({"id": pid, "error": "pending record already claimed"})
                continue

            committed = False
            try:
                raw_bytes = claim_path.read_bytes()
                if expected_digests is not None:
                    expected_digest = expected_digests.get(pid)
                    actual_digest = hashlib.sha256(raw_bytes).hexdigest()
                    if not expected_digest or actual_digest != expected_digest:
                        failed.append({
                            "id": pid,
                            "error": "pending record modified after preview",
                        })
                        _restore_pending_claim(claim_path, record_path)
                        continue
                record = json.loads(raw_bytes.decode("utf-8"))
                if record.get("id") != pid:
                    failed.append({"id": pid, "error": "id mismatch"})
                    _restore_pending_claim(claim_path, record_path)
                    continue
                if (
                    record.get("subsystem") != "memory"
                    or record.get("provider") != "mnemosyne"
                ):
                    failed.append({
                        "id": pid,
                        "error": "foreign pending record",
                    })
                    _restore_pending_claim(claim_path, record_path)
                    continue
                payload = record.get("payload", {})

                # Session binding (#936 review): a staged record belongs to the
                # session it was staged from. Replay runs in whatever session is
                # active when the approval arrives, so writing through the active
                # beam would land the record in the wrong session after a switch.
                #
                # Replay is therefore bound to the RECORDED session, which is what
                # makes an approval arriving from another session write to the
                # right place rather than fail. A differing arrival session is
                # reported in the result (not silently absorbed) so the caller can
                # see the switch; legacy records staged before `session_scope`
                # existed fall back to the active beam.
                recorded_scope = str(record.get("session_scope") or "").strip()
                recorded_channel = str(record.get("channel_scope") or "").strip()
                current_scope = str(getattr(self, "_session_id", "") or "").strip()
                current_channel = str(getattr(self._beam, "channel_id", "") or "").strip()
                session_redirected = bool(
                    recorded_scope and current_scope and recorded_scope != current_scope
                )
                # The channel is its own axis (an explicit channel_id survives a
                # session switch), so the recorded binding is restored when
                # EITHER half differs -- not only when the session does. The
                # session redirect is what gets *reported*; a channel-only
                # difference is a silent correction of the write's attribution.
                needs_rebind = bool(recorded_scope) and (
                    session_redirected
                    or (bool(recorded_channel) and recorded_channel != current_channel)
                )
                # The live beam is reused either way (see _replay_scope_locked);
                # a second BeamMemory would drop the live beam's author identity
                # and open another connection on the same store for no benefit.
                replay_scope = recorded_scope if needs_rebind else ""
                replay_channel = recorded_channel if needs_rebind else ""

                # PR #926 finding 4: dispatch each staged record by the
                # action captured at stage time, mirroring apply_beam_batch/
                # _apply_one. 'update' targets the existing memory (no new
                # record), 'forget'/'invalidate' are content-less operations
                # and must not fall into the remember path, and
                # replacement_id chaining is preserved. The pending record
                # is removed ONLY after a successful replay so no approved
                # operation is silently lost on failure.
                action = payload.get("action") or "remember"

                # The whole replay of this record runs with the beam bound to
                # the recorded scope, under the Beam access lock.
                with self._replay_scope_locked(
                    replay_scope, replay_channel
                ) as replay_beam:
                    if replay_beam is None:
                        failed.append({"id": pid, "error": "memory unavailable"})
                        _restore_pending_claim(claim_path, record_path)
                        continue

                    staged_db = str(record.get("storage_path") or "")
                    if (
                        staged_db
                        and not allow_retarget
                        and Path(staged_db).resolve()
                        != Path(replay_beam.db_path).resolve()
                    ):
                        failed.append({
                            "id": pid,
                            "error": (
                                f"staged for a different database: {staged_db} "
                                f"(this replay would write to {replay_beam.db_path}). "
                                "Nothing was written. Point HERMES_HOME or "
                                "MNEMOSYNE_DATA_DIR at the staged database, or pass "
                                "--bank to the pending CLI to choose a target."
                            ),
                        })
                        _restore_pending_claim(claim_path, record_path)
                        continue

                    if action == "remember":
                        content = payload.get("content", "")
                        if not content:
                            failed.append({"id": pid, "error": "empty content"})
                            _restore_pending_claim(claim_path, record_path)
                            continue
                        # An author stamp recorded at stage time overrides the
                        # live beam identity for this replay. The live beam
                        # identity applies only when the staged record has no
                        # stamp.
                        memory_id = replay_beam.remember(
                            content=content,
                            importance=float(payload.get("importance", 0.5)),
                            source=payload.get("source", "user"),
                            scope=payload.get("scope", self._default_scope),
                            valid_until=payload.get("valid_until"),
                            extract_entities=bool(payload.get("extract_entities", False)),
                            extract=bool(payload.get("extract", False)),
                            metadata=payload.get("metadata"),
                            veracity=clamp_veracity(
                                payload.get("veracity"), context="mnemosyne_apply_pending"
                            ),
                            _write_policy=policy,
                            **{
                                key: str(record[key])
                                for key in ("author_id", "author_type")
                                if record.get(key)
                            },
                        )
                        committed = memory_id is not None
                        if memory_id is None:
                            failed.append({"id": pid, "error": "filtered"})
                            _restore_pending_claim(claim_path, record_path)
                            continue
                        self._audit_event(
                            "remember", memory_id=memory_id, bank="private",
                            scope=payload.get("scope", self._default_scope),
                            source_tool=source_tool,
                            session_id=recorded_scope or current_scope,
                        )
                        cleanup_error = _cleanup_committed_pending_claim(claim_path)
                        if cleanup_error is not None:
                            cleanup_failed.append({"id": pid, "error": cleanup_error})
                        _entry = {"id": pid, "action": action, "memory_id": memory_id}
                        if session_redirected:
                            _entry["session_redirected_from"] = current_scope
                            _entry["session_replayed_into"] = recorded_scope
                        applied.append(_entry)
                        continue

                    memory_id = str(payload.get("memory_id") or "").strip()
                    if not memory_id:
                        failed.append({
                            "id": pid,
                            "error": f"memory_id is required for action {action}",
                        })
                        _restore_pending_claim(claim_path, record_path)
                        continue

                    replacement_id = payload.get("replacement_id") or None
                    if action == "update":
                        ok = replay_beam.update_working(
                            memory_id,
                            content=payload.get("content"),
                            importance=(
                                float(payload["importance"])
                                if payload.get("importance") is not None
                                else None
                            ),
                            _write_policy=policy,
                        )
                    elif action == "forget":
                        ok = _forget_with_episodic_fallback(
                            replay_beam, memory_id
                        )
                    elif action == "invalidate":
                        ok = replay_beam.invalidate(
                            memory_id,
                            replacement_id=replacement_id,
                        )
                    else:
                        failed.append({"id": pid, "error": f"unknown action: {action}"})
                        _restore_pending_claim(claim_path, record_path)
                        continue

                    committed = bool(ok)
                    if not ok:
                        failed.append({
                            "id": pid, "action": action,
                            "memory_id": memory_id, "error": "memory_not_found",
                        })
                        # Missing forget targets and already-absent invalidation
                        # targets are terminal/idempotent. A failed update, or an
                        # invalidation whose live target cannot yet use the requested
                        # replacement, remains pending for retry.
                        terminal = not recorded_scope and (
                            action == "forget" or (
                            action == "invalidate"
                            and replay_beam.get(memory_id) is None
                            )
                        )
                        if terminal:
                            cleanup_error = _cleanup_committed_pending_claim(claim_path)
                            if cleanup_error is not None:
                                cleanup_failed.append({"id": pid, "error": cleanup_error})
                        else:
                            _restore_pending_claim(claim_path, record_path)
                        continue
                    # Audit parity with the direct handlers (#936 review): an
                    # approved destructive mutation is audited exactly like the
                    # same call made with the approval gate off. Session-scoped
                    # audit rows name the RECORDED scope the mutation actually
                    # landed in, not the approving session it was replayed from
                    # (CodeRabbit review 5241469678); legacy records with no
                    # recorded scope fall back to the current session.
                    if action == "update":
                        self._audit_event(
                            "update", memory_id=memory_id, bank="private",
                            source_tool=source_tool,
                            session_id=recorded_scope or current_scope,
                        )
                    elif action == "forget":
                        self._audit_event(
                            "forget", memory_id=memory_id, bank="private",
                            source_tool=source_tool,
                            session_id=recorded_scope or current_scope,
                        )
                    elif action == "invalidate":
                        self._audit_event(
                            "invalidate", memory_id=memory_id, bank="private",
                            source_tool=source_tool,
                            session_id=recorded_scope or current_scope,
                            metadata=(
                                {"replacement_id": replacement_id, "invalidated": True}
                                if replacement_id
                                else {"invalidated": True}
                            ),
                        )
                    cleanup_error = _cleanup_committed_pending_claim(claim_path)
                    if cleanup_error is not None:
                        cleanup_failed.append({"id": pid, "error": cleanup_error})
                    _entry = {"id": pid, "action": action, "memory_id": memory_id}
                    if session_redirected:
                        _entry["session_redirected_from"] = current_scope
                        _entry["session_replayed_into"] = recorded_scope
                    applied.append(_entry)

            except BaseException as exc:
                if not isinstance(exc, Exception):
                    # KeyboardInterrupt / SystemExit (#1614).
                    _release_interrupted_claim(claim_path, record_path, committed)
                    raise
                if claim_path.exists():
                    try:
                        _restore_pending_claim(claim_path, record_path)
                    except Exception as restore_exc:
                        exc = RuntimeError(
                            f"{exc}; pending claim retained as {claim_path.name}: "
                            f"{restore_exc}"
                        )
                failed.append({"id": pid, "error": str(exc)})

        _redirected = [a for a in applied if a.get("session_redirected_from")]
        return json.dumps({
            "applied": applied,
            "failed": failed,
            "applied_count": len(applied),
            "failed_count": len(failed),
            "cleanup_failed": cleanup_failed,
            "cleanup_failed_count": len(cleanup_failed),
            # Additive: approvals replayed from a different session than
            # the one they were staged in. The write still lands in the
            # staging session; this field makes the switch visible to the
            # caller rather than silently absorbed (#936 review).
            "session_redirected_count": len(_redirected),
        })

    def _handle_model_refresh(self, args: Dict[str, Any]) -> str:
        action = (args.get("action") or "list").strip().lower()
        if action != "list":
            return json.dumps({"error": "mnemosyne_model_refresh is diagnostic-only; sleep applies or rejects proposals automatically"})
        from mnemosyne.core import model_refresh
        try:
            limit = int(args.get("limit", 20))
        except (TypeError, ValueError):
            limit = 20
        status = (args.get("status") or "all").strip().lower()
        proposals = model_refresh.list_model_refresh_proposals(
            self._beam, status=status, limit=limit,
        )
        return json.dumps({
            "status": "ok",
            "mode": "diagnostic",
            "filter": status,
            "count": len(proposals),
            "proposals": proposals,
        })

    def _handle_recall_diagnostics(self, args: Dict[str, Any]) -> str:
        """Return recall path diagnostics (fallback rates, tier hit counts).

        Gated behind MNEMOSYNE_RECALL_DIAGNOSTICS=1 so operators must opt in
        to expose the tool. When the flag is unset the tool returns a
        concise 'disabled' message instead of the snapshot. This prevents
        accidental information disclosure and keeps the tool surface clean
        for operators who have not enabled recall instrumentation.
        """
        import os as _os
        if _os.environ.get("MNEMOSYNE_RECALL_DIAGNOSTICS", "0") != "1":
            return json.dumps({
                "status": "disabled",
                "message": (
                    "Recall diagnostics are not enabled. Set "
                    "MNEMOSYNE_RECALL_DIAGNOSTICS=1 to expose recall "
                    "path counters."
                ),
            })

        from mnemosyne.core.recall_diagnostics import get_recall_diagnostics, reset_recall_diagnostics
        snapshot = get_recall_diagnostics()
        do_reset = bool(args.get("reset", False))
        if do_reset:
            reset_recall_diagnostics()
        return json.dumps({
            "diagnostics": snapshot,
            "reset": do_reset,
        }, indent=2, default=str)

    def _handle_task_progress(self, args: Dict[str, Any]) -> str:
        """Track and recall cross-session task progression.

        This is intentionally stored as canonical state instead of another
        ordinary memory row. Recent transcript recall can find evidence of
        past work, but it cannot reliably answer "what is the current state?"
        after retries, crashes, or superseded attempts. A task:progress slot
        gives agents one owner-scoped current value per task, while the normal
        recall/session-search paths remain available for the historical trail.
        """
        action = args.get("action", "get").strip().lower()
        task = args.get("task", "").strip()
        state = args.get("state", "").strip()
        metadata = args.get("metadata", {}) or {}

        owner_id = self._canonical_owner()
        store = getattr(self._beam, "canonical", None)
        if store is None:
            from mnemosyne.core.canonical import CanonicalStore
            store = CanonicalStore(db_path=self._beam.db_path, conn=self._beam.conn)
            self._beam.canonical = store

        if action == "set":
            if not task:
                return json.dumps({"error": "task is required for set"})
            if not state:
                return json.dumps({"error": "state is required for set"})
            body = state
            if metadata:
                body += "\n" + json.dumps(metadata, default=str)
            row = store.remember(
                owner_id=owner_id,
                category="task:progress",
                name=task,
                body=body,
            )
            if row is None:
                return json.dumps({"status": "filtered", "store": "canonical"})
            self._audit_event(
                "task_progress_set",
                bank="private",
                source_tool="mnemosyne_task_progress",
                metadata={"task": task},
            )
            return json.dumps({"status": "set", "owner_id": owner_id, "task": task, "state": state})

        elif action == "get":
            if not task:
                return json.dumps({"error": "task is required for get"})
            result = store.recall(owner_id, "task:progress", task)
            if result is None:
                return json.dumps({"status": "not_found", "task": task})
            return json.dumps({
                "status": "found",
                "task": task,
                "owner_id": owner_id,
                "state": result.get("body", ""),
                "valid_from": result.get("valid_from"),
                "created_at": result.get("created_at"),
            }, default=str)

        elif action == "list":
            all_facts = store.list(owner_id)
            tasks = [
                {
                    "task": f.get("name", ""),
                    "state": (f.get("body") or "")[:200],
                    "valid_from": f.get("valid_from"),
                    "created_at": f.get("created_at"),
                }
                for f in all_facts
                if f.get("category") == "task:progress"
            ]
            return json.dumps({"tasks": tasks, "count": len(tasks)}, default=str)

        elif action == "clear":
            if not task:
                return json.dumps({"error": "task is required for clear"})
            store.forget(owner_id, "task:progress", task)
            return json.dumps({"status": "cleared", "task": task})

        else:
            return json.dumps({"error": f"Unknown action: {action}. Use set/get/list/clear."})

    def _handle_scratchpad_write(self, args: Dict[str, Any]) -> str:
        content = args.get("content", "").strip()
        if not content:
            return json.dumps({"error": "Content is required"})
        pad_id = self._beam.scratchpad_write(content)
        if pad_id is None:
            return json.dumps({"status": "filtered", "store": "scratchpad"})
        return json.dumps({"status": "written", "id": pad_id})

    def _handle_scratchpad_read(self, args: Dict[str, Any]) -> str:
        entries = self._beam.scratchpad_read()
        return json.dumps({"entries_count": len(entries), "entries": entries})

    def _handle_scratchpad_clear(self, args: Dict[str, Any]) -> str:
        self._beam.scratchpad_clear()
        return json.dumps({"status": "cleared"})

    def _handle_export(self, args: Dict[str, Any]) -> str:
        output_path = args.get("output_path", "").strip()
        if not output_path:
            return json.dumps({"error": "output_path is required"})
        from mnemosyne.core.memory import Mnemosyne
        mem = Mnemosyne(session_id=self._session_id, db_path=self._beam.db_path)
        result = mem.export_to_file(output_path)
        return json.dumps(result)

    def _handle_update(self, args: Dict[str, Any]) -> str:
        memory_id = args.get("memory_id", "").strip()
        if not memory_id:
            return json.dumps({"error": "memory_id is required"})
        content = args.get("content")
        importance = args.get("importance")
        ok = self._beam.update_working(
            memory_id,
            content=content,
            importance=importance,
            _write_policy=self._current_operation_write_policy(),
        )
        if ok is None:
            return json.dumps({"status": "filtered", "memory_id": memory_id})
        if ok:
            self._audit_event(
                "update", memory_id=memory_id, bank="private",
                source_tool="mnemosyne_update",
            )
        return json.dumps({
            "status": "updated" if ok else "not_found",
            "memory_id": memory_id,
        })

    def _handle_forget(self, args: Dict[str, Any]) -> str:
        memory_id = args.get("memory_id", "").strip()
        if not memory_id:
            return json.dumps({"error": "memory_id is required"})
        ok = _forget_with_episodic_fallback(self._beam, memory_id)
        if ok:
            self._audit_event(
                "forget", memory_id=memory_id, bank="private",
                source_tool="mnemosyne_forget",
            )
        return json.dumps({
            "status": "deleted" if ok else "not_found",
            "memory_id": memory_id,
        })

    def _handle_import(self, args: Dict[str, Any]) -> str:
        provider = (args.get("provider") or "").strip().lower()
        input_path = args.get("input_path", "").strip()
        dry_run = bool(args.get("dry_run", False))
        force = bool(args.get("force", False))

        from mnemosyne.core.memory import Mnemosyne
        mem = Mnemosyne(session_id=self._session_id, db_path=self._beam.db_path)

        if provider:
            api_key = args.get("api_key", "").strip()
            user_id = args.get("user_id", "").strip() or None
            agent_id = args.get("agent_id", "").strip() or None
            base_url = args.get("base_url", "").strip() or None
            channel_id = args.get("channel_id")

            if not api_key:
                import os
                env_key = f"{provider.upper()}_API_KEY"
                api_key = os.environ.get(env_key, "")
            if not api_key:
                return json.dumps({
                    "error": f"api_key required for {provider} import. "
                             f"Set {provider.upper()}_API_KEY env var or pass api_key parameter.",
                })

            from mnemosyne.core.importers import import_from_provider
            result = import_from_provider(
                provider, mem,
                api_key=api_key,
                user_id=user_id,
                agent_id=agent_id,
                base_url=base_url,
                dry_run=dry_run,
                channel_id=channel_id,
            )
            return json.dumps(result.to_dict())

        if not input_path:
            return json.dumps({
                "error": "Either input_path (for file import) or provider "
                         "(for cross-provider import) is required",
            })
        stats = mem.import_from_file(input_path, force=force, dry_run=dry_run)
        if not dry_run:
            self._audit_event(
                "import", bank="private", source_tool="mnemosyne_import",
                metadata={"input_path": input_path, "force": force, "stats": stats},
            )
        return json.dumps({"status": "dry_run" if dry_run else "imported", "stats": stats, "dry_run": dry_run})

    def _handle_diagnose(self, args: Dict[str, Any]) -> str:
        from mnemosyne.diagnose import run_diagnostics
        import inspect

        # Feature detection keeps old Core signatures usable; a legacy result
        # must not claim to have measured the gateway's role explicitly.
        try:
            scoped = "scope" in inspect.signature(run_diagnostics).parameters
        except (TypeError, ValueError):
            scoped = False

        def collect(**kwargs):
            if scoped:
                return run_diagnostics(scope="provider_runtime", **kwargs)
            result = run_diagnostics(**kwargs)
            result["runtime_scope"] = "unscoped"
            # Old Core owns its log: do not rewrite a file it returned. Make
            # that legacy log's unverified role provenance explicit instead.
            result["runtime_log_scope"] = "legacy_unverified"
            for entry in result.get("entries", []):
                if not isinstance(entry, dict):
                    continue
                if entry.get("check") == "checks_scope":
                    entry["detail"] = "unscoped"
                    entry["scope"] = "unscoped"
                elif "scope" in entry:
                    entry["scope"] = "unscoped"
            return result
        repair_requested = bool(args.get("repair_vec_working", False))
        dry_run = bool(args.get("dry_run", False))
        diagnostic_kwargs: Dict[str, Any] = {
            "repair_vec_working": repair_requested,
            "dry_run": dry_run,
        }
        if self._profile_isolation_enabled and self._beam is not None:
            diagnostic_kwargs["bank"] = self._resolve_profile_bank()
        if self._beam is None:
            return json.dumps(collect(**diagnostic_kwargs), indent=2, default=str)

        # The active provider bank shares its SQLite database with auto_sleep's
        # separate Beam connection. Keep every active-bank diagnostic access in
        # one critical section so checkpointing cannot invalidate statements in
        # the other connection (#498).
        with self._ensure_beam_access_lock():
            active_db = None
            try:
                active_db = getattr(self._beam, "db_path", None)
            except Exception:
                active_db = None

            # Base diagnostics inspect the existing bank. The active-bank
            # repair owns a separate connection below.
            base_kwargs = diagnostic_kwargs
            if active_db:
                base_kwargs = dict(diagnostic_kwargs, repair_vec_working=False, dry_run=True)
            result = collect(**base_kwargs)
            result["sync_turn"] = self._sync_turn_diagnostics()

            if active_db:
                result["active_provider_db_path"] = str(active_db)
                result["profile_isolation_enabled"] = bool(self._profile_isolation_enabled)
                result.setdefault("key_findings", []).append(
                    f"Active Hermes Mnemosyne provider DB: {active_db}"
                )
                try:
                    import sqlite3
                    from mnemosyne.diagnose import _memory_orphan_diagnostics
                    db_uri = Path(active_db).expanduser().absolute().as_uri()
                    con = sqlite3.connect(f"{db_uri}?mode=ro", uri=True)
                    try:
                        cur = con.cursor()
                        result["active_provider_counts"] = {
                            "working_memory": cur.execute("SELECT COUNT(*) FROM working_memory").fetchone()[0],
                            "episodic_memory": cur.execute("SELECT COUNT(*) FROM episodic_memory").fetchone()[0],
                            "facts": cur.execute("SELECT COUNT(*) FROM facts").fetchone()[0],
                        }
                        result["active_provider_orphan_diagnostics"] = _memory_orphan_diagnostics(con)
                    finally:
                        con.close()
                    try:
                        from mnemosyne.core.beam import repair_vec_working as _repair_vec_working, vec_working_coverage
                        if repair_requested:
                            # Opening the existing file preserves its journal mode.
                            mode = "ro" if dry_run else "rw"
                            repair_conn = sqlite3.connect(f"{db_uri}?mode={mode}", uri=True)
                            repair_conn.row_factory = sqlite3.Row
                            try:
                                try:
                                    from mnemosyne.core.sqlite_config import (
                                        configure_busy_timeout,
                                    )
                                    configure_busy_timeout(repair_conn)
                                except Exception:
                                    pass
                                # Main's CJK FTS writers (#1471) call the
                                # cjk_bigram UDF from table triggers, so every
                                # connection that can write must register it,
                                # same as the core thread-local opener.
                                try:
                                    from mnemosyne.core.beam import (
                                        _register_cjk_bigram,
                                    )
                                    _register_cjk_bigram(repair_conn)
                                except Exception:
                                    pass
                                try:
                                    import sqlite_vec
                                    repair_conn.enable_load_extension(True)
                                    sqlite_vec.load(repair_conn)
                                except Exception:
                                    logger.warning(
                                        "diagnose: sqlite-vec load failed on the "
                                        "dedicated repair connection; vec_working "
                                        "repair reports unavailable instead of "
                                        "touching the provider connection"
                                    )
                                result["active_provider_vec_working_repair"] = _repair_vec_working(
                                    repair_conn, dry_run=dry_run
                                )
                                result["active_provider_vec_working"] = result[
                                    "active_provider_vec_working_repair"
                                ].get("after", {})
                            finally:
                                try:
                                    repair_conn.rollback()
                                except Exception:
                                    pass
                                repair_conn.close()
                        else:
                            # Read-only coverage on the provider connection:
                            # no transaction can be left open behind.
                            result["active_provider_vec_working"] = vec_working_coverage(self._beam.conn)
                    except Exception as exc:
                        result["active_provider_vec_working_error"] = str(exc)
                except Exception as exc:
                    result["active_provider_counts_error"] = str(exc)

            return json.dumps(result, indent=2, default=str)

    def _handle_graph_query(self, args: Dict[str, Any]) -> str:
        seed_id = args.get("seed_memory_id", "").strip()
        if not seed_id:
            return json.dumps({"error": "seed_memory_id is required"})
        depth = int(args.get("max_hops", 2))
        if depth < 1:
            return json.dumps({"error": "max_hops must be greater than 0"})
        edge_type = args.get("edge_type", "") or ""
        min_weight = float(args.get("min_weight", 0.0))
        if not (0.0 <= min_weight <= 1.0):
            return json.dumps({"error": "min_weight must be between 0.0 and 1.0"})
        if self._beam.episodic_graph is None:
            return json.dumps({"error": "Episodic graph not available"})
        related = self._beam.episodic_graph.find_related_memories(
            seed_id, depth=depth, edge_type=edge_type, min_weight=min_weight
        )
        return json.dumps({
            "seed_memory_id": seed_id,
            "max_hops": depth,
            "edge_type": edge_type or "all",
            "min_weight": min_weight,
            "count": len(related),
            "results": related,
        })

    def _handle_graph_link(self, args: Dict[str, Any]) -> str:
        source_id = args.get("source_id", "").strip()
        target_id = args.get("target_id", "").strip()
        relationship = args.get("relationship", "").strip()
        weight = float(args.get("weight", 0.5))
        if not (0.0 <= weight <= 1.0):
            return json.dumps({"error": "weight must be between 0.0 and 1.0"})
        if not all([source_id, target_id, relationship]):
            return json.dumps({
                "error": "source_id, target_id, and relationship are required",
            })
        if self._beam.episodic_graph is None:
            return json.dumps({"error": "Episodic graph not available"})
        from mnemosyne.core.filters import admit_memory_write

        if not admit_memory_write(
            relationship,
            write_kind="public",
            policy=self._current_operation_write_policy(),
        )[0]:
            return json.dumps({"status": "filtered"})
        edge = GraphEdge(
            source=source_id,
            target=target_id,
            edge_type=relationship,
            weight=weight,
            timestamp=datetime.now().isoformat(),
        )
        self._beam.episodic_graph.add_edge(edge)
        return json.dumps({
            "status": "linked",
            "source": source_id,
            "target": target_id,
            "relationship": relationship,
            "weight": weight,
        })

    def on_turn_start(self, turn_number: int, message: str, **kwargs) -> None:
        self._turn_count = turn_number

    def on_session_end(self, messages: List[Dict[str, Any]]) -> None:
        if self._is_read_only_context() or self._is_no_capture_context():
            return
        # Bound the consolidation call so a slow LLM (e.g., a Hermes-routed
        # network call) cannot block Hermes shutdown indefinitely. Mirrors
        # the daemon-thread pattern already used by _maybe_auto_sleep above:
        # the thread keeps running in the background if it overruns, but the
        # main shutdown path is freed after the join timeout.
        try:
            logger.info("Mnemosyne session end — running consolidation")
            timeout = self.SESSION_END_SLEEP_TIMEOUT_SECONDS
            with self._ensure_beam_access_lock():
                if self._is_read_only_context() or self._is_no_capture_context():
                    return
                if not self._session_end_consolidation:
                    logger.info("Mnemosyne session-end sleep skipped: %s", json.dumps(
                        self._reflection_skip_response("session_end_consolidation_disabled", "session_end")))
                    return
                skip = self._reserve_reflection_budget("session_end")
                if skip is not None:
                    logger.info("Mnemosyne session-end sleep skipped: %s", json.dumps(skip))
                    return
                beam = self._beam
                if beam is None:
                    return
                sleep_args = {
                    "session_id": beam.session_id,
                    "db_path": beam.db_path,
                    "author_id": beam.author_id,
                    "author_type": beam.author_type,
                    "channel_id": beam.channel_id,
                }
                hermes_home = getattr(beam, "_host_llm_hermes_home", None)
                beam_lock = self._ensure_beam_access_lock()

            def _sleep_with_logging():
                # Create a SEPARATE BeamMemory so the thread gets its own
                # SQLite connection via _thread_local, avoiding races with
                # the main thread's writes.
                started = time.perf_counter()
                try:
                    with beam_lock:
                        BeamClass = _get_beam_class()
                        sleep_beam = BeamClass(**sleep_args)
                        sleep_beam._host_llm_hermes_home = hermes_home
                        result = sleep_beam.sleep()
                except Exception as inner:
                    _log_sleep_outcome("session-end", started, error=inner)
                else:
                    _log_sleep_outcome("session-end", started, result)

            sleep_thread = threading.Thread(target=_sleep_with_logging, daemon=True)
            self._session_end_thread = sleep_thread
            sleep_thread.start()
            sleep_thread.join(timeout=timeout)
            if sleep_thread.is_alive():
                logger.warning(
                    "Mnemosyne session-end sleep timed out after %ss — consolidation deferred",
                    timeout,
                )
        except Exception as e:
            logger.debug("Mnemosyne session-end sleep failed: %s", e)

    def on_memory_write(self, action: str, target: str, content: str) -> None:
        if self._is_read_only_context() or self._is_no_capture_context():
            return
        if action not in ("add", "replace"):
            return
        try:
            from mnemosyne.core.filters import write_policy_operation
            policy = self._resolve_effective_write_policy()

            with write_policy_operation(
                policy
            ), self._ensure_beam_access_lock():
                if self._is_read_only_context() or self._is_no_capture_context():
                    return
                beam = self._beam
                if beam is None:
                    return
                scope = "global" if target == "user" else "session"
                beam.remember(
                    content=content,
                    source=f"builtin_memory_{target}",
                    importance=0.7 if target == "user" else 0.5,
                    scope=scope,
                    _write_policy=self._current_operation_write_policy(),
                    **_implicit_author_kwargs(
                        beam.remember, self._write_identity_kwargs()
                    ),
                )
        except Exception as e:
            logger.debug("Mnemosyne mirror write failed: %s", type(e).__name__)

    # How long shutdown() will wait for an in-flight session_end consolidation
    # to finish before clearing the host backend. Bounded so shutdown is never
    # held up indefinitely; just long enough to close the race window where
    # the daemon thread's post-join host call could see a None backend and
    # fall through to MNEMOSYNE_LLM_BASE_URL (violating the host-skips-remote
    # contract). Tests may shorten this to keep the suite fast. Override via
    # MNEMOSYNE_SHUTDOWN_DRAIN_TIMEOUT.
    SHUTDOWN_DRAIN_TIMEOUT_SECONDS = _parse_env_float("MNEMOSYNE_SHUTDOWN_DRAIN_TIMEOUT", 2)

    def shutdown(self) -> None:
        # If session_end's daemon thread is still consolidating when shutdown
        # arrives, briefly wait for it. Otherwise clearing the host backend
        # next would race with the in-flight summarize/extract call and a
        # post-timeout "host attempted" decision could degrade to remote URL
        # despite A3.
        thread = self._session_end_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=self.SHUTDOWN_DRAIN_TIMEOUT_SECONDS)
            if thread.is_alive():
                logger.debug(
                    "Mnemosyne shutdown: session-end thread still running after %ss; "
                    "proceeding (daemon thread will be reaped on process exit)",
                    self.SHUTDOWN_DRAIN_TIMEOUT_SECONDS,
                )
        drain_timed_out = thread is not None and thread.is_alive()
        self._session_end_thread = None

        # The last lease schedules cleanup. A live skipped peer may still
        # need the route, in which case its shutdown completes cleanup.
        self._release_host_llm_backend_ownership()
        # The consolidation worker owns this lock while sleeping. After the
        # bounded drain expires, reacquiring it here would turn the timeout into
        # an unbounded shutdown wait. The worker uses its own Beam/connection, so
        # preserve the base shutdown behavior in that one timeout case.
        beam_context = nullcontext() if drain_timed_out else self._ensure_beam_access_lock()
        with beam_context:
            with self._ensure_surface_adapter_lock():
                self._invalidate_surface_locked()
            if self._memory is not None:
                try:
                    self._memory.close()
                except Exception:
                    logger.debug("Mnemosyne: could not close wrapper", exc_info=True)
            self._memory = None
            self._beam = None

        # C13: decrement this instance's contribution to the module-level
        # active-provider count. ``_provider_active`` stays True if other
        # provider instances are still active in the process (codex
        # review #3 -- a single shared bool can't represent multi-
        # instance lifecycle).
        self._deactivate_in_module()


# ---------------------------------------------------------------------------
# Plugin registration (used when loaded via plugins.memory discovery)
# ---------------------------------------------------------------------------

def register_memory_provider(ctx):
    """Called by Hermes memory provider discovery system."""
    provider = MnemosyneMemoryProvider()
    ctx.register_memory_provider(provider)


# ---------------------------------------------------------------------------
# Plugin registration (used when loaded via Hermes plugin system)
# ---------------------------------------------------------------------------

def register(ctx):
    """Called by Hermes plugin loader to register CLI commands and tools."""
    from .cli import register_cli, mnemosyne_command
    ctx.register_cli_command(
        name="mnemosyne",
        help="Manage Mnemosyne local memory",
        description="Inspect, consolidate, and manage Mnemosyne native memory.",
        setup_fn=register_cli,
        handler_fn=mnemosyne_command,
    )

    # NOTE: the legacy `hermes_plugin` sibling used to be registered here as
    # well. It was deleted in 0ee4d80 ("Removed dead code: hermes_plugin/
    # (pre-MemoryProvider era)") because everything it provided now lives in
    # this module behind the MemoryProvider contract, but this call site was
    # left behind. On any install where the module is absent — which is every
    # install built from this tree — the import below raised ModuleNotFoundError
    # and logged "hermes_plugin registration failed (hooks may be missing) ...
    # This is NOT graceful degradation", on every provider load. The message is
    # wrong on both counts: nothing is missing, and the load is fine.

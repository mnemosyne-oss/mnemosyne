"""Mnemosyne Memory Provider for Hermes Agent.

Install:
    pip install mnemosyne-hermes

Then set in ~/.hermes/config.yaml:
    memory:
      provider: mnemosyne

This gives Mnemosyne first-class MemoryProvider integration (system prompt
injection, pre-turn prefetch, post-turn sync, tool dispatch) while remaining
a standalone pip-installable plugin discovered through Hermes plugin system.

Based on mnemosyne-memory core library. Zero cloud. Zero latency.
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

from contextlib import contextmanager, nullcontext
import hashlib
import importlib
import json
import logging
import math
import os
import re
import threading
import weakref
import contextvars
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import uuid


# Write-approval gate: when memory.write_approval is enabled or cannot be read,
# writes are staged to pending/memory/<id>.json instead of committed directly.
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
    try:
        from hermes_cli.config import load_config, cfg_get
        cfg = load_config()
        raw = cfg_get(cfg, "memory", "write_approval", default=False)
        return _is_approval_on(raw)
    except Exception:
        return False


def _write_author(args: Optional[dict], identity_kwargs: dict) -> tuple[Optional[str], Optional[str]]:
    """Resolve the per-write author stamp for Hermes provider write paths.

    Resolution order mirrors ``mnemosyne.mcp_tools._create_instance``:
    explicit tool arg > provider-resolved identity (``agent_identity`` >
    ``MNEMOSYNE_AUTHOR_*`` env) > None. The explicit pair is atomic: once
    either tool arg is supplied, the other field is never borrowed from the
    provider/env identity, so halves of two identities cannot mix. The
    provider never sets ``beam.author_id`` from this: recall/prefetch stays
    session-scoped (setting it would trigger the ``(1=1)`` session/channel
    bypass in ``beam.recall``). The stamp is instead passed per-write via
    ``remember(..., author_id=...)`` so rows carry the author while the
    beam read identity stays unset.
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


def _caller_author_requested(args: Optional[dict]) -> bool:
    args = args or {}
    return bool(args.get("author_id") or args.get("author_type"))


def _implicit_author_kwargs(fn: Any, identity_kwargs: dict) -> dict:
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
    originated from. ``on_session_switch`` durably rebinds the Beam, and replay
    runs in whatever session is active when the approval arrives, so the
    originating scope must be captured here or an approval after a switch lands
    the write in the wrong session (#936 review). ``bank_scope`` records a
    non-default profile-isolated bank so CLI approval replays into that bank.
    """
    pending_dir = _resolve_pending_hermes_home() / "pending" / "memory"
    pending_dir.mkdir(parents=True, exist_ok=True)
    record = {
        "id": "", "subsystem": "memory", "provider": "mnemosyne",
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
        # Same reasoning; a Beam write's channel is not always its session.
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


from datetime import datetime, timedelta, timezone

# Mnemosyne core is installed via the declared package dependency,
# but keep imports lazy so installer/status CLI commands still work in broken
# or partially-installed environments.
try:
    from .tools import ALL_TOOL_SCHEMAS
except Exception as _tool_schema_import_exc:  # pragma: no cover - broken install diagnostic path
    logging.getLogger(__name__).warning(
        "Mnemosyne Hermes tool schemas unavailable (%s); no tools will be exposed until the install is repaired.",
        _tool_schema_import_exc,
    )
    ALL_TOOL_SCHEMAS = []

_batch_tool = None
_BATCH_EXPORTS = (
    "BatchValidationError",
    "validate_batch_operations",
    "batch_validation_error_payload",
    "dry_run_batch",
    "apply_beam_batch",
)


def _fallback_batch_tool():
    class BatchValidationError(ValueError):
        """Fallback validation error used when mnemosyne.batch_tool is unavailable."""

    def validate_batch_operations(_operations):
        raise BatchValidationError("mnemosyne_batch is unavailable; upgrade mnemosyne-memory")

    def batch_validation_error_payload(_exc: Exception) -> Dict[str, Any]:
        return {
            "status": "error",
            "error": "batch_validation_failed",
            "failed_index": None,
            "action": None,
        }

    def dry_run_batch(_operations):
        return {"status": "error", "error": "mnemosyne_batch is unavailable; upgrade mnemosyne-memory"}

    def apply_beam_batch(*_args, **_kwargs):
        return {
            "status": "error",
            "error": "batch_failed",
            "failed_index": None,
            "action": None,
        }

    return (
        BatchValidationError,
        validate_batch_operations,
        batch_validation_error_payload,
        dry_run_batch,
        apply_beam_batch,
    )


def _bind_batch_tool(values):
    global _batch_tool
    _batch_tool = values
    globals().update(zip(_BATCH_EXPORTS, values))
    return values


def _disable_batch_tools(exc: BaseException):
    logging.getLogger(__name__).warning(
        "mnemosyne_batch helpers unavailable (%s); batch tool calls will return an error until mnemosyne-memory is upgraded.",
        exc,
    )
    return _bind_batch_tool(_fallback_batch_tool())


def _load_batch_tool():
    """Import batch helpers on first use, not when the plugin module loads.

    ``mnemosyne.batch_tool`` imports the beam. Doing that at module scope makes
    every Hermes process that loads this plugin pay for that stack before any
    batch tool is called. Callers that read the names as module attributes go
    through ``__getattr__``.
    """
    if _batch_tool is not None:
        return _batch_tool
    try:
        from mnemosyne.batch_tool import (
            BatchValidationError,
            apply_beam_batch,
            batch_validation_error_payload,
            dry_run_batch,
            validate_batch_operations,
        )
    except Exception as exc:  # pragma: no cover - broken install diagnostic path
        return _disable_batch_tools(exc)
    return _bind_batch_tool((
        BatchValidationError,
        validate_batch_operations,
        batch_validation_error_payload,
        dry_run_batch,
        apply_beam_batch,
    ))


def __getattr__(name):
    if name in _BATCH_EXPORTS:
        return dict(zip(_BATCH_EXPORTS, _load_batch_tool()))[name]
    # A package __getattr__ runs before implicit submodule import. Delegate
    # so mnemosyne_hermes.cli still loads; only a missing submodule is an
    # attribute error.
    fullname = f"{__name__}.{name}"
    try:
        return importlib.import_module(fullname)
    except ModuleNotFoundError as exc:
        if exc.name != fullname:
            raise
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc

try:
    from mnemosyne.hermes_config import read_hermes_config_key
except Exception as _hermes_config_import_exc:  # pragma: no cover - broken install diagnostic path
    logging.getLogger(__name__).warning(
        "Hermes config helper unavailable (%s); memory.mnemosyne config keys will use defaults until mnemosyne-memory is upgraded.",
        _hermes_config_import_exc,
    )

    def read_hermes_config_key(_hermes_home: Optional[str], _key: str) -> Any:
        return None

try:
    from mnemosyne.integrations.hermes_persona_prompt import HermesPersonaPromptMixin
except Exception as _persona_import_exc:  # pragma: no cover - graceful import for installer/status diagnostics
    logging.getLogger(__name__).warning(
        "L3 persona prompt mixin unavailable (%s); persona injection disabled. "
        "Upgrade mnemosyne-memory to restore it.",
        _persona_import_exc,
    )

    class HermesPersonaPromptMixin:
        """Fallback used only when mnemosyne core is missing or too old."""

        PERSONA_ENABLED = False
        PERSONA_FILE = Path.home() / ".hermes" / "memory" / "persona.md"
        PERSONA_TOKEN_CAP = 1500

        def _persona_hermes_home(self) -> Optional[Path]:
            return None

        def _persona_block(self) -> str:
            return ""

        def _with_persona_block(self, base: str) -> str:
            return base

__version__ = "0.7.8"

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
    both ``recall`` and ``fact_recall`` signatures lets standalone Hermes fail
    closed against older Core releases while keeping the ``>=4.0.0`` floor.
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
# C13: provider-active flag for multi-instance tracking.
# ---------------------------------------------------------------------------
# _provider_active tracks whether at least one MemoryProvider instance is
# active. Uses a refcount so multiple providers can coexist without one's
# shutdown falsely deactivating another.
# ---------------------------------------------------------------------------
_provider_active: bool = False
_active_provider_count: int = 0
_provider_lock = threading.Lock()
def _release_thread_connection(db_path=None) -> None:
    """Release this worker thread's cached SQLite handle (mnemosyne#1163).

    Valid only for a worker that created its own memory instance, finished with
    it, and will never use it again. The local variable may still reference the
    instance graph when this runs -- the call sits in ``finally`` -- so the
    precondition is no further use, not no remaining reference. The provider's
    per-session beams are retained on purpose and must never be released here.
    The core helper refuses the main thread.
    """
    try:
        # Import the side-effect-free release module, never
        # ``mnemosyne.core.memory``: importing that module runs ``init_db()``,
        # which opens a default-database connection and republishes it into
        # ``beam``'s thread-local cache, displacing the handle this worker just
        # used before cleanup can select it. Cores without the module (the
        # released b5) fail soft here as before.
        from mnemosyne.core.connection_release import close_thread_connection

        close_thread_connection(db_path)
    except Exception:  # never let cleanup break a sleep cycle
        logger.debug("thread connection release failed", exc_info=True)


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


# Host-backend ownership is deliberately separate from _provider_active: only
# a primary provider whose Beam initialization succeeded owns a contribution.
# Skip contexts still register the backend for mnemosyne_sleep, but neither
# acquire nor release this ownership lease.
_host_llm_owner_count: int = 0
_host_llm_skipped_users = weakref.WeakSet()
_host_llm_cleanup_pending = False

# ---------------------------------------------------------------------------
# Lazy imports — fail gracefully if mnemosyne core is missing
# ---------------------------------------------------------------------------

def _get_beam_class():
    from mnemosyne.core.beam import BeamMemory
    return BeamMemory


def _forget_with_episodic_fallback(beam: Any, memory_id: str) -> bool:
    """Forget from working memory, then episodic memory when supported."""
    ok = beam.forget_working(memory_id)
    if not ok:
        # Older core releases do not expose the episodic forget method.
        forget_episodic = getattr(beam, "forget_episodic", None)
        if forget_episodic is not None:
            ok = forget_episodic(memory_id)
    return bool(ok)


def _get_working_memory_ttl_hours() -> int:
    from mnemosyne.core.beam import WORKING_MEMORY_TTL_HOURS
    return WORKING_MEMORY_TTL_HOURS


def _get_graph_edge_class():
    from mnemosyne.core.episodic_graph import GraphEdge
    return GraphEdge


def _get_triple_module():
    from mnemosyne.core.triples import add_triple, query_triples
    return add_triple, query_triples


def _prefetch_content_char_limit() -> int:
    """Return the per-memory prefetch content limit.

    ``0`` means no truncation. This is the default because the old hardcoded
    200-character cap often removed the actual fact from LLM-authored memories.
    Operators that need tighter prompt budgets can set
    ``MNEMOSYNE_PREFETCH_CONTENT_CHARS`` to a positive integer.
    """
    raw = os.environ.get("MNEMOSYNE_PREFETCH_CONTENT_CHARS", "0").strip()
    try:
        return max(0, int(raw))
    except ValueError:
        logger.warning(
            "Invalid MNEMOSYNE_PREFETCH_CONTENT_CHARS=%r; disabling prefetch truncation",
            raw,
        )
        return 0


def _format_prefetch_content(content: str, limit: int) -> str:
    """Format recalled memory content for prompt injection.

    When a positive limit is configured, truncate on a word boundary instead of
    splitting mid-token. Without a positive limit, return the complete content.
    """
    if limit <= 0 or len(content) <= limit:
        return content

    cut = content[:limit].rstrip()
    # Prefer a word boundary when one exists reasonably close to the limit.
    boundary = cut.rfind(" ")
    if boundary >= max(1, limit // 2):
        cut = cut[:boundary].rstrip()
    return f"{cut}..."


# Minimum spacing between lazy re-attempts of a transiently-failed init
# (see _maybe_retry_init). One minute keeps retry cost negligible while
# recovering within a turn or two of a lock storm passing.
_INIT_RETRY_INTERVAL_S = 60.0

_PREFETCH_TOP_K = 5
_PREFETCH_MIN_FRAGMENT_CHARS = 8
_PREFETCH_FRAGMENT_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "be", "but", "by", "do", "for", "go",
    "hi", "how", "i", "if", "in", "is", "it", "me", "my", "no", "of", "ok",
    "on", "or", "so", "the", "to", "u", "we", "what", "why", "yes", "you",
})
_PREFETCH_RAW_PREFIXES = ("[USER]", "[ASSISTANT]", "[IDENTITY]")
_PREFETCH_EXCLUDED_PREFIXES = ("[ASSISTANT]",)
_PREFETCH_RAW_SOURCES = {"conversation"}
_PREFETCH_DISTILLED_SOURCES = {
    "preference", "correction", "fact", "identity", "insight", "sleep_consolidation",
}
_PREFETCH_TOKEN_RE = re.compile(r"[^\W_][\w./:-]*", re.IGNORECASE | re.UNICODE)
_PREFETCH_DEDUP_STOPWORDS = _PREFETCH_FRAGMENT_STOPWORDS | frozenset({
    "about", "after", "before", "because", "could", "from", "have", "into",
    "like", "more", "need", "needs", "than", "them", "they", "want", "wants",
    "when", "where", "which", "while", "would", "yourself",
})


def _parse_bounded_int_env(key: str, default: int, minimum: int) -> int:
    raw = os.environ.get(key, "").strip()
    if not raw:
        return default
    try:
        return max(minimum, int(raw))
    except ValueError:
        logger.warning("Invalid %s=%r; using %s", key, raw, default)
        return default


def _parse_unit_float_env(key: str, default: float) -> float:
    raw = os.environ.get(key, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
        if not math.isfinite(value):
            raise ValueError("value must be finite")
        return min(1.0, max(0.0, value))
    except ValueError:
        logger.warning("Invalid %s=%r; using %s", key, raw, default)
        return default


def _prefetch_min_distinctive_tokens() -> int:
    return _parse_bounded_int_env("MNEMOSYNE_PREFETCH_MIN_DISTINCTIVE_TOKENS", 2, 1)


def _prefetch_min_query_coverage() -> float:
    return _parse_unit_float_env("MNEMOSYNE_PREFETCH_MIN_QUERY_COVERAGE", 0.30)


def _prefetch_canonical_rare_token_max_frequency() -> int:
    return _parse_bounded_int_env("MNEMOSYNE_PREFETCH_CANONICAL_RARE_TOKEN_MAX_FREQUENCY", 1, 0)


def _parse_token_set_env(key: str, default: Set[str]) -> Set[str]:
    """Read a comma/space-separated token set from env.

    Empty/unset means use ``default``. This keeps relevance tuning generic for
    upstream users while allowing deployments to mark local owner/assistant
    names as non-topical via configuration.
    """
    raw = os.environ.get(key, "").strip()
    if not raw:
        return set(default)
    tokens: Set[str] = set()
    for token in re.split(r"[,\s]+", raw.lower()):
        token = token.strip(".,;!?()[]{}\"'“”’‘")
        if len(token) > 2:
            tokens.add(token)
    return tokens or set(default)


# Generic schema/system labels do not, by themselves, prove a memory is
# relevant to a turn. This fixed set governs ordinary working/episodic
# automatic prefetch; canonical-specific deployment tuning must not alter that
# established path.
_PREFETCH_LEXICAL_GENERIC_TOKENS = {
    "user", "owner", "assistant", "agent", "system", "profile", "identity", "default",
    "preference", "preferences", "recommendation", "recommendations",
}

# Canonical automatic prefetch starts from the same conservative defaults, but
# deployments can replace this list with
# MNEMOSYNE_PREFETCH_CANONICAL_GENERIC_TOKENS or extend the effective list with
# MNEMOSYNE_PREFETCH_CANONICAL_EXTRA_GENERIC_TOKENS.
# German function words are not topical evidence for automatic canonical
# injection (#1263). Keep this bounded vocabulary separate from tokenization
# and explicit recall. Frequency alone cannot identify function words: common
# domain terms such as "Vaultwarden Passwort" must remain useful in small banks.
_PREFETCH_CANONICAL_GENERIC_TOKEN_DEFAULTS = _PREFETCH_LEXICAL_GENERIC_TOKENS | {
    "aber", "alle", "als", "auch", "auf", "aus", "bei", "dass", "das",
    "dem", "den", "der", "des", "die", "dies", "diese", "diesem", "diesen",
    "dieser", "dieses", "doch", "ein", "eine", "einem", "einen", "einer",
    "eines", "für", "fuer", "ich", "ist", "kein", "keine", "kann", "mit",
    "mich", "muss", "müssen", "nach", "neue", "neuem", "neuen", "neuer",
    "neues", "nicht", "noch", "nur", "oder", "sich", "sind", "soll", "und",
    "vom", "von", "vor", "was", "wenn", "werden", "wie", "wird", "zum", "zur",
} | {
    # English closed-class words (#1263 follow-up, #1137 short-checkpoint
    # control). Tokens of two characters or fewer and the shared prefetch
    # stopwords (``the``, ``and``, ``from``, ``would`` ...) never reach this
    # set because tokenization drops them. Words that are also common nouns,
    # names or dates in personal banks (``will``, ``may``, ``well``,
    # ``done``, ``mine``, ``don``) and spatial prepositions that carry topic
    # (``over``, ``off``, ``out``) are deliberately absent. Contraction stems
    # are the left-hand side that tokenization leaves behind for ``isn't``,
    # ``didn't`` and similar forms.
    "all", "also", "any", "been", "being", "both", "can", "cannot", "did",
    "does", "doing", "each", "either", "else", "even", "ever", "every",
    "few", "had", "has", "having", "her", "here", "hers", "herself", "him",
    "himself", "his", "its", "itself", "just", "let", "many", "might",
    "most", "much", "must", "myself", "neither", "nor", "not", "now",
    "only", "other", "others", "our", "ours", "ourselves", "own", "quite",
    "rather", "really", "same", "she", "should", "some", "such", "that",
    "their", "theirs", "themselves", "then", "there", "these", "this",
    "those", "though", "too", "very", "was", "were", "whether", "who",
    "whom", "whose", "with", "within", "without", "yet", "your", "yours",
    "yourselves", "yeah", "okay", "maybe", "please",
    "doesn", "didn", "isn", "aren", "wasn", "weren", "hasn", "haven",
    "hadn", "couldn", "shouldn", "wouldn",
}

# Explicit recall keeps the pre-hardening default generic-token contract while
# continuing to honor the established canonical replacement variable. The new
# preference/recommendation defaults and additive tuning remain limited to
# silent automatic context injection.
_CANONICAL_RECALL_GENERIC_TOKENS = {
    "user", "owner", "assistant", "agent", "system", "profile", "identity", "default",
}


def _prefetch_canonical_generic_tokens() -> Set[str]:
    configured = _parse_token_set_env(
        "MNEMOSYNE_PREFETCH_CANONICAL_GENERIC_TOKENS",
        _PREFETCH_CANONICAL_GENERIC_TOKEN_DEFAULTS,
    )
    extras = _parse_token_set_env(
        "MNEMOSYNE_PREFETCH_CANONICAL_EXTRA_GENERIC_TOKENS",
        set(),
    )
    return configured | extras


def _canonical_recall_generic_tokens() -> Set[str]:
    """Return the historical configured token set for explicit canonical recall."""
    return _parse_token_set_env(
        "MNEMOSYNE_PREFETCH_CANONICAL_GENERIC_TOKENS",
        _CANONICAL_RECALL_GENERIC_TOKENS,
    )


def _is_low_quality_prefetch(content: str) -> bool:
    c = (content or "").strip()
    if not c:
        return True
    if len(c.split()) <= 1 and (
        len(c) <= _PREFETCH_MIN_FRAGMENT_CHARS or c.lower() in _PREFETCH_FRAGMENT_STOPWORDS
    ):
        return True
    return False


def _strip_prefetch_prefix(content: str) -> str:
    c = (content or "").strip()
    upper = c.upper()
    for prefix in _PREFETCH_RAW_PREFIXES:
        if upper.startswith(prefix):
            return c[len(prefix):].strip()
    return c


def _is_prefetch_cjk_char(char: str) -> bool:
    """Match the CJK ranges supported by the core lexical recall path."""
    return (
        "\u4e00" <= char <= "\u9fff"
        or "\u3040" <= char <= "\u30ff"
        or "\uac00" <= char <= "\ud7af"
    )


def _is_canonical_han_char(char: str) -> bool:
    """Return whether ``char`` can be repeated by the ideographic iteration mark."""
    return "\u4e00" <= char <= "\u9fff"


def _prefetch_tokens(content: str) -> Set[str]:
    c = _strip_prefetch_prefix(content).lower()
    # Core recall scores spaceless CJK text by character overlap. Preserve that
    # evidence in the stricter automatic-prefetch gate instead of discarding an
    # already-relevant result merely because the adapter's word regex is ASCII.
    tokens: Set[str] = {char for char in c if _is_prefetch_cjk_char(char)}
    for token in _PREFETCH_TOKEN_RE.findall(c):
        # Keep internal URL/path separators, but trim sentence punctuation so
        # canonical facts ending in "branding." still match query token
        # "branding". This is a relevance fix, not fuzzy matching.
        token = token.strip(".,;!?()[]{}\"'“”’‘")
        if len(token) <= 2 or token in _PREFETCH_DEDUP_STOPWORDS:
            continue
        tokens.add(token)
    return tokens


def _canonical_match_tokens(content: str, *, cjk_ngram_size: int = 2) -> Set[str]:
    """Tokenize canonical matching without treating CJK characters as words.

    Ordinary prefetch deliberately uses CJK character overlap to retain broad
    recall compatibility. Canonical rows are high-trust and merged ahead of
    ordinary results, so that broad evidence is unsafe here: unrelated prose
    often shares two characters. Overlapping bigrams retain spaceless CJK
    terms while making accidental overlap materially less likely.
    """
    c = _strip_prefetch_prefix(content).lower()
    tokens: Set[str] = set()
    cjk_run: List[str] = []

    def flush_cjk_run() -> None:
        if not cjk_run:
            return
        run = "".join(cjk_run)
        if len(run) >= cjk_ngram_size:
            tokens.update(
                run[index:index + cjk_ngram_size]
                for index in range(len(run) - cjk_ngram_size + 1)
            )
        cjk_run.clear()

    non_cjk: List[str] = []
    for char in c:
        if _is_prefetch_cjk_char(char) or char == "\u3005":
            cjk_run.append(char)
            non_cjk.append(" ")
        else:
            flush_cjk_run()
            non_cjk.append(char)
    flush_cjk_run()

    for token in _PREFETCH_TOKEN_RE.findall("".join(non_cjk)):
        token = token.strip(".,;!?()[]{}\"'“”’‘")
        if len(token) <= 2 or token in _PREFETCH_DEDUP_STOPWORDS:
            continue
        tokens.add(token)
    return tokens


def _canonical_cjk_ngram_size(query: str) -> int:
    """Preserve exact one-character CJK lookups without weakening normal queries."""
    stripped = _strip_prefetch_prefix(query).strip()
    cjk_chars = [char for char in stripped if _is_prefetch_cjk_char(char)]
    non_cjk_tokens = _PREFETCH_TOKEN_RE.findall(
        "".join(" " if _is_prefetch_cjk_char(char) else char for char in stripped)
    )
    return 1 if len(cjk_chars) == 1 and not non_cjk_tokens else 2


def _canonical_iteration_runs(
    content: str,
) -> List[tuple[Set[str], Set[str], Set[str]]]:
    """Return normalized CJK-run bigrams and iteration-mark anchor bigrams.

    U+3005 repeats only an immediately preceding Han character in the same run.
    Chained marks repeat the resolved Han character; punctuation, whitespace,
    kana, Hangul, and a mark at the start of a run do not supply an antecedent.
    The anchor set contains the bigrams on either side of each expanded mark,
    including a following non-Han CJK character that distinguishes the run.
    """
    runs: List[tuple[Set[str], Set[str], Set[str]]] = []
    run: List[str] = []
    raw_run: List[str] = []
    expanded_indexes: Set[int] = set()
    repeatable_han: Optional[str] = None

    def flush_run() -> None:
        nonlocal repeatable_han
        if len(run) >= 2:
            raw_tokens = {
                "".join(raw_run[index:index + 2])
                for index in range(len(raw_run) - 1)
            }
            tokens = {"".join(run[index:index + 2]) for index in range(len(run) - 1)}
            anchors = {
                "".join(run[index:index + 2])
                for expanded_index in expanded_indexes
                for index in (expanded_index - 1, expanded_index)
                if 0 <= index < len(run) - 1
            }
            runs.append((raw_tokens, tokens, anchors))
        run.clear()
        raw_run.clear()
        expanded_indexes.clear()
        repeatable_han = None

    for char in _strip_prefetch_prefix(content).lower():
        if _is_canonical_han_char(char):
            raw_run.append(char)
            run.append(char)
            repeatable_han = char
        elif char == "\u3005":
            raw_run.append(char)
            if repeatable_han is not None:
                run.append(repeatable_han)
                expanded_indexes.add(len(run) - 1)
            else:
                run.append(char)
        elif _is_prefetch_cjk_char(char):
            raw_run.append(char)
            run.append(char)
            repeatable_han = None
        else:
            flush_run()
    flush_run()
    return runs


def _canonical_explicit_match_tokens(content: str, *, cjk_ngram_size: int) -> Set[str]:
    """Add iteration-normalized evidence only for explicit canonical recall."""
    tokens = _canonical_match_tokens(content, cjk_ngram_size=cjk_ngram_size)
    for _raw_tokens, run_tokens, _anchors in _canonical_iteration_runs(content):
        tokens.update(run_tokens)
    return tokens


def _canonical_iteration_recall_match(query: str, body: str) -> bool:
    """Require all local iteration-mark evidence to match within one CJK run.

    Guards both canonical paths since #1023: explicit recall and automatic
    prefetch. The name still says "recall" because that is where it landed in
    #1022; the predicate itself never looked at the caller.
    """
    # Every rejection below needs an iteration mark on one side. Skip the
    # character scan otherwise: it would re-read the query for each row.
    if "\u3005" not in (query or "") and "\u3005" not in (body or ""):
        return True
    query_runs = _canonical_iteration_runs(query)
    body_runs = _canonical_iteration_runs(body)
    query_anchors = [anchors for _raw_tokens, _tokens, anchors in query_runs if anchors]
    if query_anchors:
        return all(
            any(anchors <= body_tokens for _raw_tokens, body_tokens, _body_anchors in body_runs)
            for anchors in query_anchors
        )

    query_raw_tokens = (
        set().union(*(_raw_tokens for _raw_tokens, _tokens, _anchors in query_runs))
        if query_runs else set()
    )
    matching_body_runs = [
        (raw_tokens, anchors)
        for raw_tokens, _tokens, anchors in body_runs
        if raw_tokens & query_raw_tokens
    ]
    if "\u3005" in _strip_prefetch_prefix(query) and matching_body_runs and all(
        anchors for _raw_tokens, anchors in matching_body_runs
    ):
        # A leading or boundary-separated mark has no Han antecedent. Do not
        # let its raw ``々X`` bigram impersonate a valid in-run expansion.
        return False

    query_tokens = (
        set().union(*(tokens for _raw_tokens, tokens, _anchors in query_runs))
        if query_runs else set()
    )
    relevant_body_anchors = [
        anchors
        for _raw_tokens, _tokens, anchors in body_runs
        if anchors and anchors & query_tokens
    ]
    if not relevant_body_anchors:
        return True
    return any(
        any(
            anchors <= query_run_tokens
            for _raw_tokens, query_run_tokens, _query_anchors in query_runs
        )
        for anchors in relevant_body_anchors
    )


# Separators do not add topical evidence, so a body may wrap its one unit in them.
# Covers the ASCII, ideographic and fullwidth/halfwidth punctuation the tokenizer
# drops anyway; letters and digits stay evidence, which is what keeps this list
# from turning into a "anything non-CJK" rule.
_CANONICAL_BODY_SEPARATORS = (
    " \t\r\n\u3000.,;:!?()[]{}<>\"'“”’‘、。，．；：！？（）「」『』【】・…—–~～|/\\*+_-"
    "／｡｢｣､･＼［］｛｝〈〉《》"
)


def _canonical_whole_body_unit(
    body: str, query_tokens: Set[str], *, cjk_ngram_size: int
) -> bool:
    """True when a canonical body is exactly one CJK bigram that the query contains.

    A short topical fact such as ``部署`` is answerable from a query like
    ``什么时候部署？``, but the surrounding context keeps the query's coverage of
    that fact low, so the ordinary evidence rules reject it (#1025).

    The test is on the raw body, not on the token set: tokenization returns a set,
    so ``部署 部署`` would otherwise collapse to one entry, and
    ``cjk_ngram_size == 2`` is also true for ordinary non-CJK queries, so a bare
    ``deploy`` body would qualify too. Requiring exactly one CJK bigram, with only
    separators around it, keeps the bypass inside the single-unit case that #1025
    describes; a long unrelated fact cannot claim it, so the #971 suppression of
    unrelated slots is untouched.
    """
    if cjk_ngram_size != 2:
        return False
    normalized = "".join(
        char for char in _strip_prefetch_prefix(str(body)).lower()
        if char not in _CANONICAL_BODY_SEPARATORS
    )
    if len(normalized) != cjk_ngram_size or not all(
        _is_prefetch_cjk_char(char) for char in normalized
    ):
        return False
    return normalized in query_tokens


def _canonical_rank_key(
    row: Dict[str, Any],
    *,
    prefetch: bool = False,
) -> tuple[Any, ...]:
    """Deterministic ranking key for canonical recall and prefetch candidates.

    Orders by lexical/provider relevance signals first (descending). On exact
    score ties, applies a deliberate compactness tie-break (shorter body first;
    this prefers compact facts over multi-KB cards on equal evidence without
    claiming length establishes semantic relevance), followed by a deterministic
    content-based final key for equal-length ties so results do not depend on
    store iteration order or ``(category, name)`` ordering.
    """
    score = float(row.get("score") or 0.0)
    keyword_score = float(row.get("keyword_score") or 0.0)
    content = str(row.get("content") or "")
    compactness = len(content)
    if prefetch:
        return (
            not bool(row.get("_prefetch_canonical_priority")),
            -_prefetch_adjusted_score(row),
            -score,
            -keyword_score,
            compactness,
            content,
        )
    return (
        -score,
        -keyword_score,
        compactness,
        content,
    )


def _canonical_recall_rows(store: Any, owner_id: str, query: str, *, limit: int = 3) -> List[Dict[str, Any]]:
    """Return canonical facts using the established explicit-recall contract."""
    cjk_ngram_size = _canonical_cjk_ngram_size(query)
    query_tokens = _canonical_explicit_match_tokens(query, cjk_ngram_size=cjk_ngram_size)
    if not query_tokens:
        return []
    try:
        rows = store.list(owner_id)
    except Exception:
        return []
    generic_tokens = _canonical_recall_generic_tokens()
    candidates: List[Dict[str, Any]] = []
    for row in rows:
        body = str(row.get("body") or "").strip()
        if not body:
            continue
        row_tokens = _canonical_explicit_match_tokens(body, cjk_ngram_size=cjk_ngram_size)
        overlap = query_tokens & row_tokens
        distinctive_overlap = overlap - generic_tokens
        if not distinctive_overlap:
            continue
        if not _canonical_iteration_recall_match(query, body):
            continue
        coverage = len(overlap) / max(len(query_tokens), 1)
        distinctive_coverage = len(distinctive_overlap) / max(len(query_tokens - generic_tokens), 1)
        whole_body_unit = _canonical_whole_body_unit(
            body, query_tokens, cjk_ngram_size=cjk_ngram_size
        )
        if len(distinctive_overlap) < 2 and not whole_body_unit and max(coverage, distinctive_coverage) < 0.30:
            continue
        score = min(1.0, 0.72 + coverage * 0.24 + min(len(overlap), 3) * 0.03)
        candidates.append({
            "content": body,
            "source": f"canonical:{row.get('category') or 'fact'}",
            "timestamp": row.get("valid_from") or row.get("created_at") or "",
            "importance": 0.95,
            "score": score,
            "keyword_score": max(0.35, coverage),
            "fact_match": True,
            "trust_tier": "CANONICAL",
            "tier": "canonical",
            "canonical_category": row.get("category"),
            "canonical_name": row.get("name"),
            "canonical_owner": row.get("owner_id"),
        })
    candidates.sort(key=_canonical_rank_key)
    return candidates[:limit]


def _p1b_home_key(home: Any = None) -> str:
    """Home key for call-time binding resolution (P1b, 2026-09-20 incident)."""
    try:
        from hermes_constants import get_hermes_home, hermes_home_key
        return hermes_home_key(home or get_hermes_home())
    except Exception:
        return "default"


def _p1b_current_key() -> Optional[str]:
    """Raw per-turn home key, or None when this call is out-of-turn.

    Unlike _p1b_home_key this never defaults: None means the caller has no
    turn scope (cron, teardown, worker threads) and resolves to the ambient
    binding; a key means this turn belongs to a specific home, whose binding
    must exist or the call fails closed (review on #1050, point 1).
    """
    try:
        from hermes_constants import get_hermes_home, hermes_home_key
        home = get_hermes_home()
    except Exception:
        return None
    return None if home is None else hermes_home_key(home)


def _p1b_active_profile() -> Optional[str]:
    """Active Hermes profile for this turn, or None when the host cannot say.

    Hermes multiplexes several profiles through one provider instance. Under
    profile isolation those profiles can share a home while using separate
    banks, so the home key alone cannot identify a binding (#1188).
    """
    try:
        from hermes_cli.profiles import get_active_profile_name
        name = (get_active_profile_name() or "").strip()
        return name or None
    except Exception:
        return None


def _p1b_binding_key(home_key: str, profile: Optional[str], isolated: bool) -> str:
    """Compose a binding key from the home and, when isolating, the profile."""
    if not isolated or not profile:
        return home_key
    return f"{home_key}\x1f{profile}"


_EMPTY_BINDING: Dict[str, Any] = {
    "beam": None, "agent_identity": "", "session_id": None,
}


def _canonical_prefetch_rows(store: Any, owner_id: str, query: str, *, limit: int = 3) -> List[Dict[str, Any]]:
    """Return canonical facts relevant enough for automatic memory-context injection.

    Match current slots for ``owner_id`` using distinctive body tokens,
    excluding the configured generic terms. Single-token admission additionally
    requires rarity and query coverage, except for a matching whole-body unit.
    Multi-token admission follows the configured overlap minimum.

    Apply priority and deduplication before returning at most ``limit`` rows,
    ranking within each group by the provider's adjusted score, which blends
    owner-local IDF-weighted query coverage with source quality. The private
    priority flag uses unweighted distinctive coverage: only rows meeting the configured
    coverage floor precede ordinary memories in provider prefetch. Weaker
    admitted rows compete by adjusted score. No LLM, embedding lookup, or other
    owner's corpus is used here.
    """
    cjk_ngram_size = _canonical_cjk_ngram_size(query)
    query_tokens = _canonical_match_tokens(query, cjk_ngram_size=cjk_ngram_size)
    if not query_tokens:
        return []
    try:
        rows = store.list(owner_id)
    except Exception:
        return []
    generic_tokens = _prefetch_canonical_generic_tokens()
    query_distinctive = query_tokens - generic_tokens
    if not query_distinctive:
        return []
    tokenized_rows: List[tuple[Dict[str, Any], str, Set[str]]] = []
    token_document_frequency: Dict[str, int] = {}
    for row in rows:
        body = str(row.get("body") or "").strip()
        if not body:
            continue
        # Score canonical relevance from the fact body itself. Category/name
        # labels such as "identity" or "profile" are schema metadata; counting
        # them as topical evidence made generic identity slots inject into
        # unrelated professional-identity questions.
        row_tokens = _canonical_match_tokens(body, cjk_ngram_size=cjk_ngram_size)
        tokenized_rows.append((row, body, row_tokens))
        for token in row_tokens - generic_tokens:
            token_document_frequency[token] = token_document_frequency.get(token, 0) + 1

    # Rank by distinctive evidence, not a count of shared function words.
    # IDF downweights repeated domain vocabulary without making it ineligible;
    # a frequency blacklist would erase useful terms in focused small banks.
    query_weights = {
        token: math.log((len(tokenized_rows) + 1) / (token_document_frequency.get(token, 0) + 1)) + 1.0
        for token in query_distinctive
    }
    query_weight = math.fsum(query_weights.values())

    # A single lexical overlap is useful only when the token is genuinely rare
    # across the owner's canonical surface. Otherwise broad words such as
    # "approval", "family", or a local owner's name can inject several
    # unrelated high-trust facts and crowd out precise episodic recall.
    rare_document_frequency = _prefetch_canonical_rare_token_max_frequency()
    minimum_overlap = _prefetch_min_distinctive_tokens()
    minimum_coverage = _prefetch_min_query_coverage()
    candidates: List[Dict[str, Any]] = []
    for row, body, row_tokens in tokenized_rows:
        overlap = query_tokens & row_tokens
        distinctive_overlap = overlap - generic_tokens
        if not distinctive_overlap:
            continue
        # #1023: the same run-local iteration-mark predicate that guards explicit
        # recall. Without it a query such as `佐々野` could still inject the
        # unrelated sibling `佐々木` here, which is the worse of the two paths
        # because prefetch content is written into the prompt unasked.
        if not _canonical_iteration_recall_match(query, body):
            continue
        # One distinctive token can be enough for canonical slots such as
        # profile URLs; broad queries need a little more coverage. Generic
        # owner/system words do not count toward the minimum overlap.
        distinctive_coverage = len(distinctive_overlap) / max(len(query_tokens - generic_tokens), 1)
        whole_body_unit = _canonical_whole_body_unit(
            body, query_tokens, cjk_ngram_size=cjk_ngram_size
        )
        if len(distinctive_overlap) == 1:
            only_token = next(iter(distinctive_overlap))
            # A whole-body unit answers the query by itself, so the coverage bar
            # does not apply; the rarity guard still does, because this path is
            # injected into every prompt.
            if (
                distinctive_coverage < minimum_coverage
                and not whole_body_unit
            ) or token_document_frequency.get(only_token, 0) > rare_document_frequency:
                continue
        elif len(distinctive_overlap) < minimum_overlap:
            continue
        evidence_coverage = math.fsum(query_weights[token] for token in distinctive_overlap) / query_weight
        score = min(1.0, 0.72 + evidence_coverage * 0.24)
        candidates.append({
            "content": body,
            "source": f"canonical:{row.get('category') or 'fact'}",
            "timestamp": row.get("valid_from") or row.get("created_at") or "",
            "importance": 0.95,
            "score": score,
            "keyword_score": max(0.35, evidence_coverage),
            "fact_match": True,
            "trust_tier": "CANONICAL",
            "tier": "canonical",
            "canonical_category": row.get("category"),
            "canonical_name": row.get("name"),
            "canonical_owner": row.get("owner_id"),
            "_prefetch_overlap_count": len(distinctive_overlap),
            "_prefetch_canonical_priority": distinctive_coverage >= minimum_coverage,
        })
    # When one fact has materially stronger lexical evidence, do not let
    # weaker one-token candidates ride alongside it merely because their lone
    # token happens to be unique in a small canonical collection.
    if any(int(r.get("_prefetch_overlap_count") or 0) >= minimum_overlap for r in candidates):
        candidates = [
            r for r in candidates
            if int(r.get("_prefetch_overlap_count") or 0) >= minimum_overlap
        ]
    # Apply the same priority boundary before limiting as the provider does
    # before merging; otherwise stronger-priority rows can never reach it.
    candidates.sort(key=lambda r: _canonical_rank_key(r, prefetch=True))
    for candidate in candidates:
        candidate.pop("_prefetch_overlap_count", None)
    # Near duplicates must not consume the candidate budget before provider
    # dedup can expose a lower-ranked but distinct fact.
    return _semantic_dedup_prefetch(candidates, limit=limit)


def _prefetch_is_polyphonic(row: Dict[str, Any]) -> bool:
    """True when a recall result came from the polyphonic engine.

    The polyphonic engine ranks via RRF and carries `voice_scores` (keys
    vector/graph/fact/temporal) instead of the linear per-signal
    keyword/fts/dense fields. Such rows are already relevance-ranked by the
    engine, so prefetch must not drop them merely for lacking the linear
    signal fields.
    """
    vs = row.get("voice_scores")
    if not isinstance(vs, dict) or not vs:
        return False
    return bool(set(vs) & {"vector", "graph", "fact", "temporal"})


def _prefetch_topic_signal(row: Dict[str, Any]) -> float:
    signal = max(
        float(row.get("keyword_score") or 0.0),
        float(row.get("fts_score") or 0.0),
        float(row.get("dense_score") or 0.0),
    )
    if _prefetch_is_polyphonic(row):
        # Polyphonic results are ranked by the engine (RRF over its voices)
        # and expose only `voice_scores` provenance -- not fabricated per-signal
        # scores. Use the strongest voice contribution as an honest relevance
        # proxy so these rows can be ranked without inventing fts/dense values.
        signal = max(float(v) for v in (row.get("voice_scores") or {}).values())
    if row.get("fact_match") or row.get("entity_match"):
        signal = max(signal, 0.20)
    return signal


def _prefetch_source_quality(row: Dict[str, Any]) -> float:
    content = (row.get("content") or "").strip()
    upper = content.upper()
    source = str(row.get("source") or "").lower()
    if upper.startswith(_PREFETCH_EXCLUDED_PREFIXES):
        return 0.0
    quality = 1.0
    if source in _PREFETCH_DISTILLED_SOURCES:
        quality *= 1.12
    if source in _PREFETCH_RAW_SOURCES:
        quality *= 0.72
    if upper.startswith("[USER]"):
        quality *= 0.68
    elif upper.startswith("[IDENTITY]"):
        quality *= 0.80
    elif source.startswith("memoria_source"):
        quality *= 0.90
    return quality


def _prefetch_is_raw(row: Dict[str, Any]) -> bool:
    content = (row.get("content") or "").strip().upper()
    source = str(row.get("source") or "").lower()
    return source in _PREFETCH_RAW_SOURCES or content.startswith("[USER]") or content.startswith("[IDENTITY]")


def _prefetch_adjusted_score(row: Dict[str, Any]) -> float:
    score = float(row.get("score") or 0.0)
    signal = _prefetch_topic_signal(row)
    importance = min(max(float(row.get("importance") or 0.0), 0.0), 1.0)
    return (score * 0.65 + signal * 0.35 + importance * 0.05) * _prefetch_source_quality(row)


def _prefetch_has_distinctive_lexical_evidence(query: str, content: str) -> bool:
    """Require multiple shared topical terms with meaningful query coverage."""
    generic_tokens = _PREFETCH_LEXICAL_GENERIC_TOKENS
    query_tokens = _prefetch_tokens(query) - generic_tokens
    overlap = query_tokens & _prefetch_tokens(content)
    return (
        len(overlap) >= _prefetch_min_distinctive_tokens()
        and (len(overlap) / max(len(query_tokens), 1)) >= _prefetch_min_query_coverage()
    )


def _sanitize_prefetch_query(query: str) -> str:
    """Use core's shared sanitizer lazily to preserve diagnostic CLI imports."""
    from mnemosyne.core.query_sanitize import sanitize_prefetch_query

    return sanitize_prefetch_query(query)


def _has_prefetch_sentence_separator(content: str) -> bool:
    """Recognize a bounded separator before a final question, not sentence grammar."""
    for index, mark in enumerate(content[:-1]):
        if mark not in {".", "。", "！"}:
            continue
        before = content[:index].strip()
        if not before:
            continue
        if mark == ".":
            if not content[index + 1].isspace():
                continue
            # Common titles before a name do not establish a prior sentence.
            if before.rsplit(maxsplit=1)[-1].lower() in {"dr", "mr", "mrs", "ms", "prof"}:
                continue
        if content[index + 1:].strip():
            return True
    return False

def _semantic_dedup_prefetch(
    rows: List[Dict[str, Any]], threshold: float = 0.72, *, preserve_canonical_extensions: bool = False,
    limit: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Keep the first nonduplicate rows in their supplied ranking order.

    Drop empty token sets and rows whose token Jaccard similarity reaches
    ``threshold`` against an earlier row, or whose smaller token set is at
    least 86% contained in the larger set. Automatic prefetch opts into
    ``preserve_canonical_extensions``:
    after a kept canonical row or an ordinary question, containment covers the
    incoming ordinary row instead, so a longer fact can retain its answer,
    including a fact followed by a separate question.
    Jaccard still removes near duplicates. The default retains explicit-recall
    and ordinary-to-ordinary containment behavior. Input rows are not modified.

    A positive ``limit`` stops scanning once that many distinct rows are kept;
    zero returns no rows. ``None`` scans all rows, and negative limits retain
    the historical slice behavior after a full scan.
    """
    if limit == 0:
        return []
    kept: List[Dict[str, Any]] = []
    kept_tokens: List[Set[str]] = []
    for row in rows:
        tokens = _prefetch_tokens(row.get("content", ""))
        if not tokens:
            continue
        duplicate = False
        for kept_row, existing in zip(kept, kept_tokens):
            overlap = len(tokens & existing)
            if not overlap:
                continue
            jaccard = overlap / max(len(tokens | existing), 1)
            containment = overlap / max(min(len(tokens), len(existing)), 1)
            if (
                preserve_canonical_extensions
                and row.get("trust_tier") != "CANONICAL"
                and (
                    kept_row.get("trust_tier") == "CANONICAL"
                    or (
                        _strip_prefetch_prefix(kept_row.get("content", "")).endswith(("?", "？", "؟"))
                        and (
                            not _strip_prefetch_prefix(row.get("content", "")).endswith(("?", "？", "؟"))
                            or _has_prefetch_sentence_separator(_strip_prefetch_prefix(row.get("content", "")))
                        )
                    )
                )
            ):
                # A canonical fact or earlier question does not make a longer
                # ordinary answer redundant. Require coverage of the incoming
                # row; exact/near duplicates and shorter subsets still drop.
                containment = overlap / max(len(tokens), 1)
            if jaccard >= threshold or containment >= 0.86:
                duplicate = True
                break
        if duplicate:
            continue
        kept.append(row)
        kept_tokens.append(tokens)
        if limit is not None and limit > 0 and len(kept) >= limit:
            break
    return kept if limit is None else kept[:limit]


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


class ToolConfigValidationError(ValueError):
    """Raised only by _configured_tool_schemas() for a bad memory.mnemosyne.tools config.

    A dedicated subclass so _maybe_retry_init() can catch this one failure by
    provenance instead of every ValueError that initialize() might raise (#1091).
    """


def _redact_replacement_quotes(conn, memory_id: str) -> None:
    """Clear conflict rows under other memories that quote ``memory_id``.

    Mirrors Core's cleanup for a Core that lacks it. Notes are parsed here
    because one malformed note would make SQL ``json_extract`` abort the delete.
    """
    rows = conn.execute(
        "SELECT validation_id, note FROM memory_validations "
        "WHERE validator = 'llm_conflict' "
        "AND new_content IS NOT NULL AND new_content <> '' "
        "AND note LIKE '%\"replacement_id\"%'"
    ).fetchall()
    for validation_id, raw_note in rows:
        try:
            note = json.loads(raw_note)
        except (TypeError, ValueError, RecursionError):
            continue
        if isinstance(note, dict) and note.get("replacement_id") == memory_id:
            conn.execute(
                "UPDATE memory_validations SET new_content = NULL "
                "WHERE validation_id = ?",
                (validation_id,),
            )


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

    _VALID_SYNC_ROLES: frozenset = frozenset({"user", "assistant"})
    _INVALID_SYNC_ROLES_WARNING = (
        "Mnemosyne: invalid sync_roles configuration; expected a comma-separated "
        "string or a list, tuple, or set containing valid roles (user, assistant). "
        "Conversation autosave remains disabled."
    )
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

    # How long on_session_end will wait for sleep/consolidation to finish before
    # giving up and letting the daemon thread continue in the background. Tests
    # may shorten this to keep the suite fast. Override via MNEMOSYNE_SESSION_END_TIMEOUT.
    SESSION_END_SLEEP_TIMEOUT_SECONDS = _parse_env_float("MNEMOSYNE_SESSION_END_TIMEOUT", 15)

    # Auto-sleep thread join timeout. Re-read from env once at class level so
    # it's not re-parsed on every _maybe_auto_sleep call.
    _AUTO_SLEEP_TIMEOUT_SECONDS = _parse_env_float("MNEMOSYNE_AUTO_SLEEP_TIMEOUT", 5)

    _SYNC_TURN_SLOW_THRESHOLD_SECONDS = _parse_env_float("MNEMOSYNE_SYNC_TURN_SLOW_THRESHOLD", 5)

    def __init__(self):
        # P1b (2026-09-20 incident): ambient attributes replaced by a home-keyed
        # bindings dict resolved AT CALL TIME from the turn's scope, with the
        # last-initialized binding as out-of-turn fallback (cron/teardown keep
        # legacy behavior exactly). _beam/_agent_identity/_session_id are
        # properties over these slots; see _binding_slot below. The dict must
        # exist before any property write in this constructor.
        self._bindings: Dict[str, Dict[str, Any]] = {
            "default": {"beam": None, "agent_identity": "", "session_id": "hermes_default"},
        }
        self._ambient_key = "default"
        # Per-home profile_isolation flags so mixed-isolation homes sharing one
        # provider compute consistent binding keys across interleaved turns.
        self._home_profile_isolation: Dict[str, bool] = {}
        # Raw home string of the home currently being initialized, or None.
        # Routes binding writes to the home under construction even when no
        # turn scope exists; cleared in the finally of initialize so
        # it can never outlive the init that set it.
        self.__dict__["_init_home"] = None
        self.__dict__["_init_home_key"] = None
        self.__dict__["_init_profile"] = None
        self.__dict__["_init_binding_key"] = None
        self.__dict__["_init_profile_isolation"] = None
        self.__dict__["_init_state_var"] = contextvars.ContextVar(
            "_mnemosyne_hermes_init_state", default=None
        )
        self.__dict__["_profile_isolation_enabled_default"] = False
        self._explicit_bank = ""
        # Seed property-backed slots on the ambient binding without resolving
        # turn-scoped HERMES_HOME — __init__ runs before initialize() exists.
        _ambient = self._bindings[self._ambient_key]
        _ambient["beam"] = None
        _ambient["memory"] = None
        self._surface_bindings: Dict[str, Dict[str, Any]] = {}
        self._shared_surface_bank = "surface"
        # When true, mnemosyne_recall merges shared-surface results into the
        # private bank's recall response. Each result is tagged with `bank`
        # ("private" or "surface") so callers can distinguish provenance.
        # Default false preserves existing behavior for deployments that have
        # not opted in.
        self._audit: Optional[Any] = None
        # C27: capture init exception so downstream methods can surface it
        # instead of silently no-op'ing. `_beam is None AND _init_error is None`
        # means a deliberate skip (subagent/cron/skill_loop context, or pre-init);
        # `_beam is None AND _init_error is not None` means a real failure that
        # users and operators need to see.
        self._init_error: Optional[BaseException] = None
        self._unavailable_reason_code = "never_initialized"
        self._unavailable_reason = ""
        # Lazy re-init after a TRANSIENT init failure (a SQLite lock held at
        # the exact moment this session initialized). Holds the (session_id,
        # kwargs) of the failed initialize() call plus the earliest monotonic
        # time to try again; None means nothing to retry.
        self._retry_init_args: Optional[tuple] = None
        self._retry_init_at: float = 0.0
        self._hermes_home = ""
        self._platform = "cli"
        self._turn_count = 0
        self._sync_turn_lock = threading.Lock()
        # Optional compression-boundary suppression; default off, fail open
        # until a callback is observed. No live-context/checkpoint guarantee.
        from ._verbatim_compat import make_verbatim_ledger
        self._verbatim_ledger = make_verbatim_ledger()
        self._active_session_id = ""
        # Serialize Beam/SQLite access with the auto_sleep daemon. Separate
        # connections to the same WAL database must not run Beam work together.
        # Tool dispatch holds this lock while handlers run. Some handlers
        # (sleep and diagnose) reuse helpers that acquire the same lock, so it
        # must be re-entrant while still excluding switches and other workers.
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
        # Reflection/sleep guardrails. "Reflection" maps to Mnemosyne's
        # sleep/consolidation path in the Hermes provider. Cron skipping is
        # default-on per issue #337; max_calls_per_session defaults to 3 and
        # can be disabled with a negative value.
        self._reflect_disabled_for_cron = _parse_env_bool("MNEMOSYNE_REFLECT_DISABLED_FOR_CRON", True)
        self._reflect_max_calls_per_session = _parse_env_optional_int("MNEMOSYNE_REFLECT_MAX_CALLS_PER_SESSION", 3)
        self._reflect_calls_this_session = 0
        # Separate off switch for the sleep() run in on_session_end (#1571).
        # The call budget above would also stop auto-sleep and mnemosyne_sleep.
        # initialize() stores each home's value in its own binding.
        self._session_end_default = _parse_env_bool("MNEMOSYNE_SESSION_END_CONSOLIDATION", True)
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
        self._skip_contexts = {"cron", "flush", "subagent", "background", "skill_loop"}  # Agent contexts to skip
        # Allow override via MNEMOSYNE_SKIP_CONTEXTS env var.
        # Set to empty string to skip nothing (enable all contexts).
        # Set to comma-separated names to customize which contexts skip.
        _skip_env = os.environ.get("MNEMOSYNE_SKIP_CONTEXTS")
        if _skip_env is not None:
            _parsed = {c.strip() for c in _skip_env.split(",") if c.strip()}
            self._skip_contexts = _parsed if _parsed else set()
        # Profile memory isolation: when enabled, each Hermes profile gets its own
        # Mnemosyne bank (separate SQLite DB). Default OFF for backward compatibility.
        self.__dict__["_profile_isolation_enabled_default"] = False
        # Coordinates only the shared-surface Beam and adapters that retain it.
        # Construction is optimistic; publication validates this generation.
        self._surface_adapter_lock = threading.RLock()
        self._surface_generation = 0
        self._gateway_session_key = ""
        self._channel_id_explicit = False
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
        global _active_provider_count, _provider_active, _provider_lock
        with _provider_lock:
            if not self._is_active_in_module:
                self._is_active_in_module = True
                _active_provider_count += 1
                _provider_active = True

    def _deactivate_in_module(self) -> None:
        """Drop this instance from the module-level active-provider
        count. Idempotent -- a never-activated instance is a no-op.
        ``_provider_active`` stays True as long as ANY other instance is
        still active (multi-instance refcount semantics)."""
        global _active_provider_count, _provider_active, _provider_lock
        with _provider_lock:
            if self._is_active_in_module:
                self._is_active_in_module = False
                _active_provider_count = max(0, _active_provider_count - 1)
                _provider_active = (_active_provider_count > 0)

    def _acquire_host_llm_backend_ownership(
        self, *, take_lease: bool = True, keep_existing: bool = False
    ) -> None:
        """Register the backend and track the provider's use of the route."""
        global _host_llm_owner_count
        with _provider_lock:
            if self._owns_host_llm_backend:
                return
            try:
                from mnemosyne.core.llm_backends import get_host_llm_backend
                from .hermes_llm_adapter import register_hermes_host_llm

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
        with _provider_lock:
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
                    from .hermes_llm_adapter import unregister_hermes_host_llm
                    unregister_hermes_host_llm()
                except Exception as exc:
                    logger.debug("Mnemosyne could not unregister Hermes auxiliary LLM backend: %s", exc)

    def _release_host_llm_lease_if_idle(self, *, keep_registered: bool = False) -> None:
        """A reinitialization can leave other bindings that still use the route.

        A read-only binding keeps it even when its database open failed.
        """
        if any(
            slot.get("beam") is not None
            or self._slot_is_read_only(slot)
            for slot in self._bindings.values()
        ):
            return
        self._release_host_llm_backend_ownership(keep_registered=keep_registered)

    def _init_audit_log(self) -> None:
        """Initialize audit log co-located with the active provider DB."""
        try:
            from .audit import AuditLog
            db_path = getattr(self._beam, "db_path", None)
            if db_path:
                self._audit = AuditLog(Path(db_path))
                logger.debug("Audit log initialized: %s", db_path)
        except Exception as exc:
            logger.debug("Audit log init skipped: %s", exc)

    def _clear_provider_adapters(self) -> None:
        """Drop adapters that retain a Beam being replaced or closed."""
        global _sync_adapter

        adapters = [
            (name, slot.pop(name, None))
            for slot in getattr(self, "_surface_bindings", {}).values()
            for name in ("sync_adapter", "persona_adapter")
        ]
        if globals().get("_provider") is self:
            adapters.append(("_sync_adapter", globals().get("_sync_adapter")))
            _sync_adapter = None

        seen: Set[int] = set()
        for attr_name, adapter in adapters:
            if adapter is None or id(adapter) in seen:
                continue
            seen.add(id(adapter))
            shutdown = getattr(adapter, "shutdown", None)
            if callable(shutdown):
                try:
                    shutdown()
                except Exception:
                    logger.debug(
                        "Mnemosyne: could not close provider adapter %s",
                        attr_name,
                        exc_info=True,
                    )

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
        self._clear_provider_adapters()
        self.__dict__.setdefault("_surface_bindings", {}).clear()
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

    @staticmethod
    def _is_transient_init_error(exc: BaseException) -> bool:
        # The two SQLite signatures observed taking down live sessions
        # (2026-07-09 and 2026-07-19 lock storms). Both clear on their own
        # once the holding writer finishes, so a later retry can succeed.
        msg = str(exc).lower()
        return "database is locked" in msg or "disk i/o error" in msg

    def _maybe_retry_init(self) -> None:
        # Re-attempt a transiently-failed init from the per-turn surfaces.
        # Observed live 2026-07-19: a ~2-minute lock storm at session start
        # left an agent memory-less for hours while the DB was healthy again
        # minutes later; a restart was the only recovery path.
        with self._ensure_beam_access_lock():
            if self._beam is not None or self._retry_init_args is None:
                return
            if time.monotonic() < self._retry_init_at:
                return
            turn_key = self._current_binding_key()
            if (
                turn_key is not None
                and self.__dict__.setdefault("_bindings", {}).get(turn_key) is None
            ):
                # An in-turn call from an uninitialized home must not consume
                # another home's stashed retry: that would initialize the
                # ambient home and hand its beam to this turn (#1050 review).
                return
            session_id, kwargs = self._retry_init_args
            logger.info(
                "Mnemosyne retrying init after transient failure: %s", self._init_error
            )
            # Keep initialization serialized with on_session_switch(). This
            # prevents a retry that already selected session A from publishing
            # A after a concurrent switch to session B.
            try:
                self.initialize(session_id, **kwargs)
            except ToolConfigValidationError as e:
                # An automatic retry must not let a validation failure (#1063)
                # escape into the per-turn caller; report it like a direct
                # init failure instead. Any OTHER ValueError raised during
                # initialize() is not this provider's to swallow (#1091) and
                # propagates to the caller like a direct initialize() would.
                logger.warning("Mnemosyne retry init failed validation: %s", e)
                self._init_error = e
                self._unavailable_reason_code = "init_failed"
                self._unavailable_reason = ""

    def _ensure_initialized_for_tools(self) -> None:
        """Initialize on first tool use when PluginManager never called initialize().

        Hermes can bind plugin tools to a provider that never received
        MemoryManager.initialize(). Those calls then fail with
        ``Mnemosyne not initialized`` even though the CLI and prefetch
        path work. Skip-contexts stay skipped; real init errors stay visible.
        """
        if self._beam is not None:
            return
        if (self._agent_context or "").strip() in self._skip_contexts and not (
            self._is_read_only_context() or self._is_no_capture_context()
        ):
            if (
                self._init_error is None
                and self._unavailable_reason_code == "never_initialized"
            ):
                self._unavailable_reason_code = "skipped_context"
                self._unavailable_reason = (
                    f"skipped for non-primary context={self._agent_context}"
                    "; set memory.mnemosyne.skip_contexts: [] "
                    "(or a list without this context) to enable it for new sessions"
                )
                logger.debug(
                    "Mnemosyne skipped: non-primary context=%s", self._agent_context
                )
            return
        if self._init_error is not None:
            return
        turn_key = self._current_binding_key()
        if (
            turn_key is not None
            and self.__dict__.setdefault("_bindings", {}).get(turn_key) is None
        ):
            # Lazy init binds to _hermes_home/env — the LAST initialized
            # home — not this turn's home. For an in-turn call from an
            # uninitialized home that would be a misbind; fail closed
            # instead (the tool call answers memory_unavailable).
            # (#1050 review, point 1.)
            return
        self.initialize(
            self._session_id or "hermes_default",
            agent_context=self._agent_context or "primary",
            platform=self._platform or "cli",
            hermes_home=self._hermes_home or os.environ.get("HERMES_HOME", ""),
            agent_identity=getattr(self, "_agent_identity", "") or "",
        )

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

    @classmethod
    def _parse_sync_roles(cls, raw: Any) -> tuple[set[str], bool]:
        """Return allowed roles and whether a nonempty value is invalid."""
        if isinstance(raw, str):
            parsed = {role.strip().lower() for role in raw.split(",") if role.strip()}
            explicitly_empty = raw == ""
        elif isinstance(raw, (list, tuple, set)):
            parsed = {str(role).strip().lower() for role in raw if str(role).strip()}
            explicitly_empty = len(raw) == 0
        else:
            parsed = set()
            explicitly_empty = False

        roles = parsed & cls._VALID_SYNC_ROLES
        return roles, not roles and not explicitly_empty

    def _apply_provider_config(self, kwargs: Dict[str, Any]) -> None:
        """Apply provider-specific config from Hermes kwargs or config.yaml.

        Precedence: kwargs > config.yaml > env var > hardcoded defaults.
        """
        # auto_sleep: prefer kwargs, then config.yaml, then env var, defaulting
        # on to match Mnemosyne core's consolidation behavior for fresh installs.
        # Both key spellings are honored: the Hermes ``auto_sleep`` key and the
        # core ``auto_sleep_enabled`` key (set via ``mnemosyne config set``),
        # so operators can disable auto-sleep through the documented core
        # config surface (issue #771).
        auto_sleep = kwargs.get("auto_sleep")
        if auto_sleep is None:
            auto_sleep = self._read_config_key("auto_sleep")
        if auto_sleep is None:
            auto_sleep = self._read_config_key("auto_sleep_enabled")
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
        self._profile_isolation_enabled = self._resolve_profile_isolation(kwargs)

        shared_surface_path = kwargs.get("shared_surface_path")
        if shared_surface_path is None:
            shared_surface_path = self._read_config_key("shared_surface_path")
        self._shared_surface_path = (
            Path(str(shared_surface_path)).expanduser() if shared_surface_path else None
        )

        # sync_roles: controls which turn roles are autosaved. User-only
        # autosave configurations avoid assistant transcript noise in automatic
        # memory-context injection.
        _sync_raw = kwargs.get("sync_roles")
        if _sync_raw is None:
            _sync_raw = self._read_config_key("sync_roles")
        if _sync_raw is None:
            _sync_raw = os.environ.get("MNEMOSYNE_SYNC_ROLES", "user")
        self._sync_roles, invalid_sync_roles = self._parse_sync_roles(_sync_raw)
        if invalid_sync_roles:
            logger.warning(self._INVALID_SYNC_ROLES_WARNING)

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

    # Keep scheduler parsing local so the published Core floor still works.
    _CRON_ENVELOPE = re.compile(
        r"\A\[IMPORTANT: You are running as a scheduled cron job\.[^\r\n]*\]\r?\n\r?\n"
        r"(?:\[CURRENT RUN TIME:[^\r\n]*\]\r?\n\r?\n)?"
    )

    _READ_ONLY_TOOLS = frozenset({
        "mnemosyne_recall", "mnemosyne_recall_canonical", "mnemosyne_get",
        "mnemosyne_stats", "mnemosyne_triple_query", "mnemosyne_graph_query",
        "mnemosyne_scratchpad_read",
    })

    def _resolve_read_only_contexts(self, configured=None, *, hermes_home=None) -> frozenset[str]:
        if configured is None:
            configured = self._read_config_key("read_only_contexts", hermes_home=hermes_home)
        if configured is None:
            configured = os.environ.get("MNEMOSYNE_READ_ONLY_CONTEXTS", "")
        if isinstance(configured, str):
            configured = configured.split(",")
        if not isinstance(configured, (list, tuple, set)):
            return frozenset()
        return frozenset(
            context.strip().lower() for context in configured
            if isinstance(context, str) and context.strip()
        )

    def _resolve_no_capture_contexts(self, configured=None) -> frozenset[str]:
        if configured is None:
            configured = self._read_config_key("no_capture_contexts")
        if configured is None:
            configured = os.environ.get("MNEMOSYNE_NO_CAPTURE_CONTEXTS", "")
        if isinstance(configured, str):
            configured = configured.split(",")
        if not isinstance(configured, (list, tuple, set)):
            return frozenset()
        return frozenset(
            context.strip().lower() for context in configured
            if isinstance(context, str) and context.strip()
        )

    def _is_no_capture_context(self) -> bool:
        """Explicit tools work here, but nothing is captured automatically."""
        slot = self._binding_slot()
        context = str(slot.get("agent_context", "primary") or "").strip().lower()
        return context in slot.get("no_capture_contexts", ())

    def _read_only_tool_allowed(self, tool_name: str) -> bool:
        return tool_name in self._READ_ONLY_TOOLS or (
            tool_name in ("mnemosyne_shared_recall", "mnemosyne_shared_stats")
            and self._shared_surface_read
        )

    @staticmethod
    def _slot_is_read_only(slot: Dict[str, Any], contexts=None) -> bool:
        if contexts is None:
            contexts = slot.get("read_only_contexts", ())
        return str(slot.get("agent_context", "primary") or "").strip().lower() in contexts

    def _is_read_only_context(self) -> bool:
        return self._slot_is_read_only(self._binding_slot())

    def _record_binding_target(self, db_path: Optional[Path]) -> None:
        """Note which database the initializing binding targets, and when.

        Recorded before the open, so a binding whose open fails still counts.
        """
        if db_path is None:
            return
        self._binding_generation = getattr(self, "_binding_generation", 0) + 1
        slot = self._write_slot()
        slot["db_path"] = Path(db_path).expanduser().resolve()
        slot["generation"] = self._binding_generation

    def _latest_binding(self, home_key: str, db_path: Any) -> Optional[Dict[str, Any]]:
        """The most recently initialized binding of *home_key* on *db_path*."""
        if db_path is None:
            return None
        target = Path(db_path).expanduser().resolve()
        matches = [
            slot
            for slot in list(self.__dict__.get("_bindings", {}).values())
            if slot.get("db_path") == target
            and slot.get("hermes_home")
            and _p1b_home_key(slot["hermes_home"]) == home_key
        ]
        return max(matches, key=lambda slot: slot["generation"], default=None)

    def _read_only_recall_kwargs(self) -> Dict[str, bool]:
        """Keep read-only recall from writing recall credit or query provenance.

        Released Core 4.x still logs an untracked recall, so opt out of both.
        """
        if self._is_read_only_context():
            return {"_track_recall": False, "_skip_provenance": True}
        return {}

    def _read_config_key(self, key: str, *, hermes_home: Optional[str] = None) -> Any:
        """Read a single key, checking Hermes config first, then Mnemosyne config.

        Precedence: Hermes config.yaml (memory.mnemosyne.<key>) > Mnemosyne
        config.yaml > env var > hardcoded default.

        The Mnemosyne fallback bridges the two config systems so that
        ``mnemosyne config set`` actually affects the running provider
        (issue #771).
        """
        from mnemosyne.core.config import get_config

        # 1. Hermes config (memory.mnemosyne.<key>)
        val = read_hermes_config_key(hermes_home or getattr(self, "_hermes_home", None), key)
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
             # The initializing home's value, not the current turn's.
             self._write_slot().get("session_end_consolidation", self._session_end_default),
             self._session_end_source, lambda raw: _coerce_bool(raw, True)),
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

    def _configured_tool_schemas(self, *, hermes_home: Optional[str] = None) -> List[Dict[str, Any]]:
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
        active_home = hermes_home or self._binding_slot().get("hermes_home") or _p1b_current_key()
        configured = self._read_config_key("tools", hermes_home=active_home)
        if configured is None or (
            isinstance(configured, str) and configured.strip().lower() in ("", "none", "null")
        ):
            configured = [schema["name"] for schema in ALL_TOOL_SCHEMAS]
        if isinstance(configured, str):
            configured = [name.strip() for name in configured.replace(",", "\n").split("\n") if name.strip()]
        if not isinstance(configured, list):
            raise ToolConfigValidationError("memory.mnemosyne.tools must be a list of tool names")

        available = {schema["name"]: schema for schema in ALL_TOOL_SCHEMAS}
        unknown = [name for name in configured if name not in available]
        if unknown:
            known = ", ".join(sorted(available))
            bad = ", ".join(str(name) for name in unknown)
            raise ToolConfigValidationError(f"Unknown Mnemosyne tool(s) in memory.mnemosyne.tools: {bad}. Known tools: {known}")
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
        with self._ensure_beam_access_lock():
            return self._reserve_reflection_budget_locked(trigger, context)

    def _reserve_reflection_budget_locked(self, trigger: str, context: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """Reserve one reflection call while the Beam access lock is held."""
        context = context or (self._agent_context or "").strip().lower()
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
            {"key": "sync_roles", "description": "Conversation roles autosaved by sync_turn(). Accepts a comma-separated string or a list, tuple, or set containing 'user' and/or 'assistant'; stringified YAML/JSON lists are not parsed. Default ['user'] saves user turns only. Empty strings/containers silently disable conversation autosave; non-empty values with no valid roles disable it and log one warning. Unknown roles are dropped silently when at least one valid role remains. Precedence: initialize() kwarg > Hermes memory.mnemosyne config > Mnemosyne config > MNEMOSYNE_SYNC_ROLES env var > default. Does not affect explicit mnemosyne_remember calls. Excluding 'user' also disables identity extraction.", "default": ["user"]},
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

    def get_status_config(self, provider_config: Any) -> Dict[str, Any]:
        """Return a bounded, secret-free view of configured provider options.

        Hermes calls this from ``hermes memory status`` before the provider is
        initialized.  Keep it strictly read-only: do not open the database or
        config file, and tolerate malformed user-owned YAML without raising.
        Unknown keys are intentionally omitted so future credentials cannot be
        echoed merely because they live under ``memory.mnemosyne``.
        """
        try:
            if not isinstance(provider_config, dict):
                return {}

            status: Dict[str, Any] = {}
            for key in ("auto_sleep", "profile_isolation", "shared_surface_read"):
                value = provider_config.get(key)
                if isinstance(value, bool):
                    status[key] = value

            threshold = provider_config.get("sleep_threshold")
            if (
                isinstance(threshold, int)
                and not isinstance(threshold, bool)
                and -1_000_000 <= threshold <= 1_000_000
            ):
                status["sleep_threshold"] = threshold

            vector_type = provider_config.get("vector_type")
            if vector_type in {"float32", "int8", "bit"}:
                status["vector_type"] = vector_type

            default_scope = provider_config.get("default_scope")
            if default_scope in {"session", "global"}:
                status["default_scope"] = default_scope

            reflect = provider_config.get("reflect")
            if isinstance(reflect, dict):
                safe_reflect: Dict[str, Any] = {}
                disabled_for_cron = reflect.get("disabled_for_cron")
                if isinstance(disabled_for_cron, bool):
                    safe_reflect["disabled_for_cron"] = disabled_for_cron
                max_calls = reflect.get("max_calls_per_session")
                if (
                    isinstance(max_calls, int)
                    and not isinstance(max_calls, bool)
                    and -1_000_000 <= max_calls <= 1_000_000
                ):
                    safe_reflect["max_calls_per_session"] = max_calls
                if safe_reflect:
                    status["reflect"] = safe_reflect

            patterns = provider_config.get("ignore_patterns")
            if isinstance(patterns, (str, list, tuple, set)):
                raw_patterns = (
                    patterns.replace(",", "\n").splitlines()
                    if isinstance(patterns, str)
                    else patterns
                )
                parsed_patterns = {
                    str(value).strip()
                    for value in raw_patterns
                    if str(value).strip()
                }
                status["ignore_patterns"] = f"{len(parsed_patterns)} configured"

            skip_contexts = provider_config.get("skip_contexts")
            if isinstance(skip_contexts, (str, list, tuple, set)):
                allowed_contexts = {
                    "background", "cron", "flush", "primary", "skill_loop", "subagent"
                }
                raw_contexts = (
                    skip_contexts.split(",")
                    if isinstance(skip_contexts, str)
                    else skip_contexts
                )
                contexts = []
                for value in raw_contexts:
                    normalized = str(value).strip()
                    if normalized in allowed_contexts and normalized not in contexts:
                        contexts.append(normalized)
                    if len(contexts) >= 32:
                        break
                status["skip_contexts"] = ",".join(contexts)

            sync_roles = provider_config.get("sync_roles")
            if isinstance(sync_roles, (str, list, tuple, set)):
                raw_roles = (
                    sync_roles.split(",")
                    if isinstance(sync_roles, str)
                    else sync_roles
                )
                roles = []
                for value in raw_roles:
                    normalized = str(value).strip().lower()
                    if normalized in {"assistant", "user"} and normalized not in roles:
                        roles.append(normalized)
                    if len(roles) >= 2:
                        break
                status["sync_roles"] = roles

            if "tools" in provider_config:
                tools = provider_config.get("tools")
                if tools is None:
                    status["tools"] = "all"
                elif isinstance(tools, list):
                    canonical_names = {
                        schema.get("name")
                        for schema in ALL_TOOL_SCHEMAS
                        if isinstance(schema, dict) and isinstance(schema.get("name"), str)
                    }
                    safe_tools = []
                    seen_tools = set()
                    for value in tools[:256]:
                        if value in canonical_names and value not in seen_tools:
                            safe_tools.append(value)
                            seen_tools.add(value)
                    status["tools"] = safe_tools

            shared_surface_path = provider_config.get("shared_surface_path")
            if (
                isinstance(shared_surface_path, str)
                and len(shared_surface_path) <= 512
                and all(char.isprintable() for char in shared_surface_path)
            ):
                status["shared_surface_path"] = shared_surface_path

            return status
        except Exception:
            logger.debug("Mnemosyne: could not format status config", exc_info=True)
            return {}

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
        hermes_home = (
            self._get_init_field("home")
            or self._binding_slot().get("hermes_home")
            or getattr(self, "_hermes_home", "")
            or ""
        )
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
        excluded the same way _resolve_profile_bank treats it. Kept in strict
        parity with hermes_memory_provider.MnemosyneMemoryProvider.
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
        Kept in strict parity with hermes_memory_provider.
        """
        return self._resolve_author_identity()
    def _get_init_state(self) -> Optional[Dict[str, Any]]:
        var = self.__dict__.get("_init_state_var")
        return var.get() if var is not None else None

    def _get_init_field(self, field: str) -> Any:
        state = self._get_init_state()
        if state is not None and field in state:
            return state[field]
        return self.__dict__.get(f"_init_{field}")

    def _is_home_profile_isolated(self, home_key: str) -> bool:
        """Return the recorded profile_isolation setting for *home_key*."""
        home_map = self.__dict__.get("_home_profile_isolation")
        if isinstance(home_map, dict) and home_key in home_map:
            return bool(home_map[home_key])
        return bool(self.__dict__.get("_profile_isolation_enabled_default", False))

    @property
    def _profile_isolation_enabled(self) -> bool:
        init_iso = self._get_init_field("profile_isolation")
        if init_iso is not None:
            return bool(init_iso)
        slot = self._binding_slot()
        if "profile_isolation_enabled" in slot:
            return bool(slot["profile_isolation_enabled"])
        home_key = _p1b_current_key()
        if home_key is not None:
            return self._is_home_profile_isolated(home_key)
        return bool(self.__dict__.get("_profile_isolation_enabled_default", False))

    @_profile_isolation_enabled.setter
    def _profile_isolation_enabled(self, value: bool) -> None:
        flag = bool(value)
        self.__dict__["_profile_isolation_enabled_default"] = flag
        init_home_key = self._get_init_field("home_key")
        if init_home_key is not None:
            init_state = self._get_init_state()
            if init_state is not None:
                init_state["profile_isolation"] = flag
            else:
                self.__dict__["_init_profile_isolation"] = flag
            self.__dict__.setdefault("_home_profile_isolation", {})[init_home_key] = flag
            init_key = self._get_init_field("binding_key")
            bindings = self.__dict__.get("_bindings")
            if isinstance(bindings, dict) and init_key is not None and init_key in bindings:
                bindings[init_key]["profile_isolation_enabled"] = flag
            return
        bindings = self.__dict__.setdefault("_bindings", {})
        home_key = _p1b_current_key()
        if home_key is None:
            ambient = self.__dict__.setdefault("_ambient_key", "default")
            bindings.setdefault(
                ambient,
                {"beam": None, "agent_identity": "", "session_id": "hermes_default"},
            )["profile_isolation_enabled"] = flag
        else:
            home_map = self.__dict__.get("_home_profile_isolation")
            if isinstance(home_map, dict) and home_key in home_map:
                home_map[home_key] = flag
            turn_key = self._current_binding_key()
            if turn_key is not None and turn_key in bindings:
                bindings[turn_key]["profile_isolation_enabled"] = flag

    def _resolve_profile_isolation(
        self,
        kwargs: Dict[str, Any],
        *,
        hermes_home: Optional[str] = None,
        home_key: Optional[str] = None,
    ) -> bool:
        """Resolve the isolation flag from kwargs, config, or the home/default value."""
        value = kwargs.get("profile_isolation")
        if value is None:
            active_home = (
                hermes_home
                if hermes_home is not None
                else (
                    self._get_init_field("home")
                    or self._binding_slot().get("hermes_home")
                    or getattr(self, "_hermes_home", None)
                )
            )
            value = self._read_config_key("profile_isolation", hermes_home=active_home or None)
        if value is None:
            if home_key is None:
                init_home_key = self._get_init_field("home_key")
                if init_home_key is not None:
                    home_key = init_home_key
                else:
                    slot_home = self._binding_slot().get("hermes_home")
                    home_key = _p1b_home_key(slot_home) if slot_home else _p1b_current_key()
            if home_key is not None:
                return self._is_home_profile_isolated(home_key)
            return bool(self.__dict__.get("_profile_isolation_enabled_default", False))
        if isinstance(value, str):
            return value.lower() in ("true", "1", "yes", "on")
        return bool(value)

    # ---- P1b call-time binding properties (2026-09-20 multiplex incident) ----
    def _current_binding_key(self) -> Optional[str]:
        """Composite binding key for this turn, or None when out of turn."""
        home_key = _p1b_current_key()
        if home_key is None:
            return None
        return _p1b_binding_key(
            home_key,
            _p1b_active_profile(),
            self._is_home_profile_isolated(home_key),
        )

    def _resolve_read_slot(self) -> Dict[str, Any]:
        bindings = self.__dict__.setdefault("_bindings", {})
        init_key = self._get_init_field("binding_key")
        if init_key is not None:
            return bindings.setdefault(
                init_key,
                {"beam": None, "agent_identity": "", "session_id": "hermes_default"},
            )
        ambient = self.__dict__.setdefault("_ambient_key", "default")
        turn_key = self._current_binding_key()
        if turn_key is None:
            # Out-of-turn (cron/teardown/workers): the ambient binding answers.
            return bindings.setdefault(
                ambient, {"beam": None, "agent_identity": "", "session_id": "hermes_default"}
            )
        slot = bindings.get(turn_key)
        if slot is not None:
            return slot
        # In-turn for a home that never initialized: read as empty, never as
        # another home's binding. The empty slot makes every entry point take
        # its existing beam-is-None path (memory_unavailable tool responses,
        # empty prefetch) instead of misrouting or raising inside read-only
        # helpers like _audit_event, which document that they never raise.
        return dict(_EMPTY_BINDING)

    def _binding_slot(self) -> Dict[str, Any]:
        return self._resolve_read_slot()

    def _write_slot(self) -> Dict[str, Any]:
        bindings = self.__dict__.setdefault("_bindings", {})
        init_key = self._get_init_field("binding_key")
        if init_key is not None:
            key = init_key
        else:
            init_home_key = self._get_init_field("home_key")
            init_home = self._get_init_field("home")
            if init_home_key is not None or init_home is not None:
                # An active initialize() is authoritative for its own home, turn
                # scope or not; ambient mirroring in _initialize_locked keeps the
                # paired reads on this same slot (review on #1050, point 2).
                home_key = init_home_key if init_home_key is not None else _p1b_home_key(init_home)
                key = _p1b_binding_key(
                    home_key,
                    self._get_init_field("profile"),
                    self._is_home_profile_isolated(home_key),
                )
            else:
                ambient = self.__dict__.setdefault("_ambient_key", "default")
                turn_key = self._current_binding_key()
                if turn_key is None:
                    key = ambient
                elif turn_key in bindings:
                    key = turn_key
                else:
                    # Fail closed: a write from an uninitialized in-turn home
                    # must never land in another home's store (#1050 review,
                    # point 1). Raise instead — handle_tool_call converts this
                    # to a loud structured error.
                    raise RuntimeError(
                        f"Mnemosyne: no binding for the current home {turn_key!r}; "
                        "refusing to write through another home's binding. This "
                        "session's provider was never initialized for this home."
                    )
        return bindings.setdefault(key, {"beam": None, "agent_identity": "", "session_id": "hermes_default"})

    @property
    def _beam(self):
        return self._binding_slot()["beam"]

    @_beam.setter
    def _beam(self, value):
        self._write_slot()["beam"] = value

    @property
    def _memory(self):
        return self._binding_slot().get("memory")

    @_memory.setter
    def _memory(self, value):
        self._write_slot()["memory"] = value

    @property
    def _session_end_consolidation(self) -> bool:
        return self._binding_slot().get("session_end_consolidation", self._session_end_default)

    @_session_end_consolidation.setter
    def _session_end_consolidation(self, value):
        self._write_slot()["session_end_consolidation"] = value

    def _surface_slot(self) -> Dict[str, Any]:
        # Standalone tools may use these resources before a private binding exists.
        key = self._current_binding_key() or self.__dict__.get("_ambient_key", "default")
        return self.__dict__.setdefault("_surface_bindings", {}).setdefault(key, {})

    @property
    def _surface_beam(self):
        return self._surface_slot().get("beam")

    @_surface_beam.setter
    def _surface_beam(self, value):
        self._surface_slot()["beam"] = value

    @property
    def _shared_surface_path(self):
        return self._binding_slot().get("shared_surface_path") or self._surface_slot().get("path")

    @_shared_surface_path.setter
    def _shared_surface_path(self, value):
        self._write_slot()["shared_surface_path"] = value

    @property
    def _shared_surface_read(self):
        return self._binding_slot().get("shared_surface_read", False)

    @_shared_surface_read.setter
    def _shared_surface_read(self, value):
        self._write_slot()["shared_surface_read"] = value

    @property
    def _provider_sync_adapter(self):
        return self._surface_slot().get("sync_adapter")

    @_provider_sync_adapter.setter
    def _provider_sync_adapter(self, adapter):
        self._surface_slot()["sync_adapter"] = adapter

    @property
    def _provider_persona_adapter(self):
        return self._surface_slot().get("persona_adapter")

    @_provider_persona_adapter.setter
    def _provider_persona_adapter(self, adapter):
        self._surface_slot()["persona_adapter"] = adapter

    @property
    def _agent_context(self):
        return self._binding_slot().get("agent_context", "primary")

    @_agent_context.setter
    def _agent_context(self, value):
        self._write_slot()["agent_context"] = value

    @property
    def _agent_identity(self):
        return self._binding_slot()["agent_identity"]

    @_agent_identity.setter
    def _agent_identity(self, value):
        self._write_slot()["agent_identity"] = value

    @property
    def _session_id(self):
        return self._binding_slot()["session_id"]

    @_session_id.setter
    def _session_id(self, value):
        self._write_slot()["session_id"] = value

    def _persona_hermes_home(self):
        slot = self._binding_slot()
        if "hermes_home" in slot:
            return slot["hermes_home"] or None
        parent = getattr(super(), "_persona_hermes_home", None)
        return parent() if callable(parent) else (getattr(self, "_hermes_home", None) or None)

    def initialize(self, session_id: str, **kwargs) -> None:
        """Initialize Mnemosyne beam for this session."""
        _announce_embedding_engine_unavailable()
        with self._ensure_beam_access_lock():
            with self._ensure_surface_adapter_lock():
                previous_ambient = self.__dict__.get("_ambient_key", "default")
                init_var = self.__dict__.setdefault(
                    "_init_state_var",
                    contextvars.ContextVar("_mnemosyne_hermes_init_state", default=None),
                )
                init_state: Dict[str, Any] = {}
                init_token = init_var.set(init_state)
                try:
                    self._initialize_locked(session_id, **kwargs)
                except BaseException:
                    # A failure propagating out of _initialize_locked may have
                    # already mirrored the target home into the ambient key.
                    # An empty target slot must not black out the home that
                    # was serving before this attempt (#1050 CR round).
                    self._restore_ambient_if_dead(previous_ambient)
                    raise
                else:
                    # Deliberate skip contexts (subagent/cron re-inits) keep
                    # the empty target ambient ON PURPOSE: restoring the
                    # previous home's live beam here would make
                    # system_prompt_block() report "Active" for a session
                    # that just decided to stay silent (C13/C27 contract).
                    if getattr(self, "_unavailable_reason_code", "") not in (
                        "skipped_context",
                        "reset_by_reinit",
                    ):
                        self._restore_ambient_if_dead(previous_ambient)
                finally:
                    # The init routing key is scoped to this init only: an
                    # A→B→A session switch must never keep steering writes
                    # into B's slot after B finished initializing
                    # (#1050 review point 2, `_init_key` residue probe).
                    init_state.clear()
                    init_var.reset(init_token)
                    self.__dict__["_init_home"] = None
                    self.__dict__["_init_home_key"] = None
                    self.__dict__["_init_profile"] = None
                    self.__dict__["_init_binding_key"] = None
                    self.__dict__["_init_profile_isolation"] = None

    def _restore_ambient_if_dead(self, previous_ambient: str) -> None:
        """Give the out-of-turn reads back to the previous ambient home.

        Only when the current ambient slot holds no Beam AND no transient
        retry is pending for the failed home: that retry stashes the exact
        init args and relies on the per-turn surfaces finding the ambient
        slot empty (``_beam is None``) to fire — stealing ambient away
        would silently disarm it. A hard (non-transient) failure has no
        recovery path, so leaving ambient stranded on the dead home would
        black out a healthy home's cron/teardown service instead.
        """
        if self.__dict__.get("_retry_init_args") is not None:
            return
        key = self.__dict__.get("_ambient_key", "default")
        if key == previous_ambient:
            return
        slot = self.__dict__.get("_bindings", {}).get(key)
        if slot is not None and (
            slot.get("beam") is not None
            or self._slot_is_read_only(slot)
        ):
            # A failed read-only init must not enable an ambient adapter fallback.
            return
        self.__dict__["_ambient_key"] = previous_ambient

    def _initialize_locked(self, session_id: str, **kwargs) -> None:
        """Rebuild provider state while the Beam access lock is held."""
        had_beam = self._beam is not None
        _prev_active = getattr(self, "_active_session_id", "") or ""
        # C27: clear stale state from any prior init attempt so a re-init
        # returns the provider to a clean slate. _beam reset is critical
        # for the primary->skip-context re-init case (codex review finding
        # #1): without it, a previously-initialized primary session that
        # later re-initialized into a subagent context would leave the old
        # _beam active, causing system_prompt_block() to report "Active"
        # and handle_tool_call() to silently write into the wrong session.
        # _init_error reset complements this for the failure-recovery case.
        self._invalidate_surface_locked()
        if self._audit is not None:
            try:
                self._audit.close()
            except Exception:
                logger.debug("Mnemosyne: could not close prior audit log", exc_info=True)
        self._audit = None
        # Route every binding write below to THIS agent's home slot (kwargs are
        # per-agent correct even when construction runs outside turn scope).
        init_home = kwargs.get("hermes_home") or None
        init_home_key = _p1b_home_key(init_home)
        # Only the host's own profile getter can key both init and call time;
        # an agent_identity hint without that getter would make the keys diverge.
        init_profile = _p1b_active_profile()
        init_state = self._get_init_state()
        if init_state is not None:
            init_state["home"] = init_home
            init_state["home_key"] = init_home_key
            init_state["profile"] = init_profile
        else:
            self.__dict__["_init_home"] = init_home
            self.__dict__["_init_home_key"] = init_home_key
            self.__dict__["_init_profile"] = init_profile
        self._hermes_home = kwargs.get("hermes_home", "")
        # Resolve isolation before the first slot write: the active profile is
        # part of the binding key for same-home multiplexing (#1188). Record
        # per-home isolation so another home's init never invalidates this
        # home's binding key on subsequent turns.
        init_isolated = self._resolve_profile_isolation(
            kwargs, hermes_home=self._hermes_home, home_key=init_home_key
        )
        if init_state is not None:
            init_state["profile_isolation"] = init_isolated
        else:
            self.__dict__["_init_profile_isolation"] = init_isolated
        self.__dict__.setdefault("_home_profile_isolation", {})[init_home_key] = init_isolated
        init_key = _p1b_binding_key(
            init_home_key,
            init_profile,
            init_isolated,
        )
        # Align reads with these writes from the first line: mirror the home
        # under construction into the ambient key so paired getters resolve to
        # the same slot the setters target (instead of inheriting the previous
        # home's identity mid-init, #1050 review point 2). On failure the
        # half-built slot reads as beam=None, which every entry point already
        # handles — no silent reroute either way.
        if init_state is not None:
            init_state["binding_key"] = init_key
        else:
            self.__dict__["_init_binding_key"] = init_key
        self.__dict__["_ambient_key"] = init_key
        slot = self._write_slot()
        prior_mem = slot.pop("memory", None)
        if prior_mem is not None:
            try:
                prior_mem.close()
            except Exception:
                logger.debug("Mnemosyne: could not close prior wrapper", exc_info=True)
        slot["hermes_home"] = self._hermes_home
        slot["profile_isolation_enabled"] = init_isolated
        slot["profile"] = init_profile
        slot.pop("db_path", None)
        self._beam = None
        self._init_error = None
        self._unavailable_reason_code = "never_initialized"
        self._unavailable_reason = ""
        # A fresh initialize() supersedes any pending transient-failure retry;
        # the except path below re-stashes if THIS attempt also fails.
        self._retry_init_args = None

        agent_context = kwargs.get("agent_context", "primary")
        self._agent_context = agent_context
        read_only_contexts = self._resolve_read_only_contexts(kwargs.get("read_only_contexts"))
        self._write_slot()["read_only_contexts"] = read_only_contexts
        # The active turn may belong to another home, so decide from these values.
        read_only_context = agent_context.strip().lower() in read_only_contexts
        no_capture_contexts = self._resolve_no_capture_contexts(kwargs.get("no_capture_contexts"))
        self._write_slot()["no_capture_contexts"] = no_capture_contexts
        no_capture_context = agent_context.strip().lower() in no_capture_contexts

        # Re-init rebinds the verbatim ledger: entries recorded under a
        # previous session must never leak their exclusion into the new one.
        self._active_session_id = str(session_id or "").strip()
        if _prev_active and _prev_active != self._active_session_id:
            self._verbatim_ledger.reset_session(_prev_active)
        self._platform = kwargs.get("platform", "cli")
        # An unknown memory.mnemosyne.tools name must fail init loudly (#1063)
        # instead of waiting for the first tool-list/tool-call request. On
        # failure, release the active registration and backend lease the
        # same way shutdown() does, then re-raise the original error.
        try:
            self._configured_tool_schemas(hermes_home=self._hermes_home or None)
        except Exception:
            if not read_only_context:
                self._release_host_llm_lease_if_idle()
            self._deactivate_in_module()
            raise
        self._agent_identity = (
            kwargs.get("agent_identity", None) or init_profile or ""
        )
        self._gateway_session_key = kwargs.get("gateway_session_key") or ""
        self._channel_id_explicit = bool(kwargs.get("channel_id"))

        # Apply provider-specific config from kwargs (Hermes-passed) or config.yaml fallback
        self._apply_provider_config(kwargs)

        # Listing a context in either policy lifts its default skip.
        skip_context = agent_context in self._skip_contexts and not (
            read_only_context or no_capture_context
        )
        if skip_context:
            self._release_host_llm_lease_if_idle(keep_registered=True)

        if read_only_context:
            # Like skipped contexts, publish Hermes routing before DB work.
            self._acquire_host_llm_backend_ownership(keep_existing=True)

        if skip_context:
            self._acquire_host_llm_backend_ownership(take_lease=False)
            if had_beam:
                self._unavailable_reason_code = "reset_by_reinit"
                self._unavailable_reason = (
                    f"reset by re-init under context={agent_context}"
                )
                logger.warning(
                    "Mnemosyne: re-init under context=%s dropped a live beam "
                    "(previous session=%s)",
                    agent_context,
                    _prev_active or "unknown",
                )
            else:
                self._unavailable_reason_code = "skipped_context"
                self._unavailable_reason = (
                    f"skipped for non-primary context={agent_context}"
                    "; set memory.mnemosyne.skip_contexts: [] "
                    "(or a list without this context) to enable it for new sessions"
                )
                logger.debug(
                    "Mnemosyne skipped: non-primary context=%s", agent_context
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
                # A supplied Hermes home is the authoritative profile binding.
                # Pass the concrete database path so BankManager cannot resolve
                # the private store from process-global HERMES_HOME or
                # MNEMOSYNE_DATA_DIR in a multiplexed Gateway process.
                if isinstance(explicit_bank, str) and explicit_bank.strip():
                    bank_name = self._sanitize_bank_name(explicit_bank)
                    self._explicit_bank = bank_name
                else:
                    self._explicit_bank = ""
                    bank_name = self._resolve_profile_bank()
                private_db_path = None
                if self._hermes_home:
                    private_data_dir = (
                        Path(self._hermes_home).expanduser().resolve()
                        / "mnemosyne"
                        / "data"
                    )
                    private_db_path = (
                        private_data_dir / "mnemosyne.db"
                        if bank_name == "default"
                        else private_data_dir / "banks" / bank_name / "mnemosyne.db"
                    )
                self._record_binding_target(private_db_path)
                from mnemosyne.core.memory import Mnemosyne
                # Import first: the module's import-time init_db() must run
                # outside the private-handle scope (#1582).
                with _private_core_connection():
                    mem = Mnemosyne(
                        session_id=self._session_id,
                        db_path=private_db_path,
                        bank=bank_name,
                        channel_id=kwargs.get("channel_id", ""),
                    )
                self._memory = mem
                self._beam = mem.beam
                self._ambient_key = init_key
                logger.info(
                    "Mnemosyne initialized (profile isolation ON): session=%s, bank=%s, db=%s",
                    self._session_id, bank_name, mem.db_path,
                )
            else:
                self._explicit_bank = ""
                BeamMemory = _get_beam_class()
                db_path = (
                    Path(self._hermes_home) / "mnemosyne" / "data" / "mnemosyne.db"
                    if self._hermes_home
                    else None
                )
                self._record_binding_target(db_path)
                beam_kwargs = {"session_id": self._session_id, "db_path": db_path}
                if kwargs.get("channel_id"):
                    beam_kwargs["channel_id"] = kwargs["channel_id"]
                with _private_core_connection():
                    beam = BeamMemory(**beam_kwargs)
                self._beam = beam
                self._ambient_key = init_key
                logger.info(
                    "Mnemosyne initialized: session=%s, db=%s",
                    self._session_id, db_path or "default",
                )

            # Initialization writes to its own slot even during another home's turn.
            initialized_beam = self._write_slot()["beam"]
            if initialized_beam is not None:
                initialized_beam._host_llm_hermes_home = (
                    init_home or _ambient_hermes_home()
                )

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
                self._release_host_llm_lease_if_idle()
            # A transient SQLite failure (writer holding the lock at the exact
            # moment this session initialized) must not disable memory for the
            # session's whole lifetime. Stash the init args so the per-turn
            # surfaces can re-attempt via _maybe_retry_init() once the
            # contention passes. Non-transient failures (corrupt DB, missing
            # extras, permissions, schema mismatch) keep the fail-once C27
            # behavior: retrying those every minute would just spam the log.
            if self._is_transient_init_error(e):
                self._retry_init_args = (session_id, dict(kwargs))
                self._retry_init_at = time.monotonic() + _INIT_RETRY_INTERVAL_S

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
            self._beam.agent_context = agent_context
            self._activate_in_module()
            if not read_only_context:
                self._acquire_host_llm_backend_ownership()
            self._init_audit_log()

    def system_prompt_block(self) -> str:
        self._maybe_retry_init()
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
                "Active native local memory. Mnemosyne is primary; the legacy memory tool is deprecated for bulk durable storage. "
                "Small standing rules and context anchors may stay in the always-injected memory "
                "tier, a supported complementary tier (bounded, loaded per session); this exception "
                "takes precedence over general storage guidance.\n"
                "Use mnemosyne_recall for durable facts/preferences before asking the user to repeat old context.\n"
                "Before writing durable memory, choose the narrowest layer: "
                "mnemosyne_remember for ordinary facts/preferences/insights; "
                "mnemosyne_remember_canonical for stable single-source-of-truth identity/profile slots; "
                "mnemosyne_triple_add for explicit subject-predicate-object or temporal relationships; "
                "mnemosyne_graph_link/query for relationships between existing memories; "
                "mnemosyne_validate/invalidate/update/forget for provenance, corrections, stale facts, and cleanup; "
                "mnemosyne_scratchpad_* for temporary working notes; "
                "mnemosyne_shared_* only for compact cross-agent stable metadata, never raw conversation.\n"
                "Prefer compact, declarative, non-imperative memories. Do not save one-off task progress.\n"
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
                f"⚠️ UNAVAILABLE: {self._init_error_reason()}\n"
                "Reinitialize the provider in a primary context to restore memory."
            )
        if self._init_error is not None:
            hint = (
                "Init failed on transient database contention and will be retried "
                "automatically; memory may recover later this session."
                if self._retry_init_args is not None
                else "Memory operations will fail this session. Resolve the underlying "
                "issue (check ~/.hermes/logs/agent.log for the WARNING) and restart "
                "Hermes to retry."
            )
            return (
                "# Mnemosyne Memory\n"
                f"⚠️ UNAVAILABLE: {self._init_error_reason()}\n"
                f"{hint}"
            )
        return ""

    def prefetch(self, query: str, *, session_id: str = "") -> str:
        """Recall relevant context via Mnemosyne hybrid search with temporal weighting.

        Gate ordinary memories by distinctive lexical evidence and signal
        quality. Merge owner-scoped canonical candidates, prioritizing only
        those meeting the configured distinctive query-coverage floor, then
        rank by adjusted score within each priority group. Deduplicate while
        retaining ordinary extensions of canonical facts and render up to five
        memories with canonical provenance.

        Ordinary recall retains session scoping: author identity is never
        injected into that read path (see CWE-200 note below). Return an empty
        string when no eligible context exists or the lifecycle read fails.
        """
        self._maybe_retry_init()
        unattended = self._is_read_only_context() or self._is_no_capture_context()
        if not self._beam or (self._agent_context in self._skip_contexts and not unattended):
            return ""
        try:
            if unattended and self._agent_context.strip().lower() == "cron":
                query = self._CRON_ENVELOPE.sub("", query, count=1)
            query = _sanitize_prefetch_query(query)
            if not query.strip():
                return ""
            with self._beam_session_scope(session_id) as beam:
                if beam is None:
                    return ""
                recall_kwargs: Dict[str, Any] = dict(
                    query=query,
                    top_k=max(_PREFETCH_TOP_K * 2, 16),
                    temporal_weight=0.2,
                    temporal_halflife=48,
                )
                # CWE-200 (#914 follow-up): author identity is NEVER injected
                # into the automatic prefetch recall path. A non-empty
                # author_id makes beam.recall() replace session/channel
                # filtering with (1=1), silently widening prefetch scope
                # across gateway threads and leaking memories across
                # sessions. Author identity is applied exclusively as a
                # per-write stamp at the store site; the beam read
                # identity stays unset so recall keeps session scoping.
                # Revocable provider-owned capture proofs; explicit tools do
                # not pass this optimization to recall.
                _ledger_key = str(session_id or "").strip() or getattr(
                    self, "_active_session_id", ""
                ) or ""
                if _ledger_key and self._verbatim_ledger.enabled:
                    _echo_snapshot = self._verbatim_ledger.snapshot_for(_ledger_key)
                    if _echo_snapshot:
                        recall_kwargs["exclude_captures"] = _echo_snapshot
                recall_kwargs.update(self._read_only_recall_kwargs())
                results = beam.recall(**recall_kwargs)
                snapshot = recall_kwargs.get("exclude_captures")
                if snapshot is not None and not snapshot.generation.valid:
                    recall_kwargs.pop("exclude_captures", None)
                    results = beam.recall(**recall_kwargs)

                canonical_rows: List[Dict[str, Any]] = []
                try:
                    store = getattr(beam, "canonical", None)
                    if store is None:
                        from mnemosyne.core.canonical import CanonicalStore
                        store = CanonicalStore(db_path=beam.db_path, conn=beam.conn)
                        beam.canonical = store
                    canonical_rows = _canonical_prefetch_rows(store, self._canonical_owner(), query)
                except Exception:
                    canonical_rows = []

            if not results and not canonical_rows:
                return ""
            # Filter out low-relevance results to prevent context pollution.
            # Importance alone is not enough for silent injection: a memory must
            # also have a real topical signal. Raw transcript rows need a
            # stronger topical signal than distilled facts/preferences.
            filtered = []
            for r in results:
                if _is_low_quality_prefetch(r.get("content", "")):
                    continue
                if _prefetch_source_quality(r) <= 0:
                    continue
                # Silent context injection is deliberately more conservative
                # than explicit recall. One broad shared word (for example
                # "coffee", "light", or "preference") is not enough evidence
                # to inject a high-importance but unrelated memory. Explicit
                # mnemosyne_recall remains available for semantic exploration.
                if not _prefetch_has_distinctive_lexical_evidence(query, r.get("content", "")):
                    continue
                # Polyphonic results are already relevance-ranked by the engine
                # (RRF over vector/graph/fact/temporal voices) and expose only
                # `voice_scores` provenance, not the linear per-signal fields.
                # They pass the lexical gate above, so do not drop them for the
                # absent keyword/fts/dense signal or the linear 0.20 score floor.
                if not _prefetch_is_polyphonic(r):
                    signal = _prefetch_topic_signal(r)
                    score = float(r.get("score") or 0.0)
                    importance = float(r.get("importance") or 0.0)
                    required_signal = 0.18 if _prefetch_is_raw(r) else 0.08
                    if signal < required_signal:
                        continue
                    if score < 0.20 and importance < 0.65:
                        continue
                filtered.append(r)

            if canonical_rows:
                filtered.extend(canonical_rows)
            # Prioritize sufficiently covered canonical facts, preserving their
            # provenance through dedup. Weak admitted facts compete by score.
            filtered.sort(
                key=lambda row: (row.get("_prefetch_canonical_priority", False), _prefetch_adjusted_score(row)),
                reverse=True,
            )
            filtered = _semantic_dedup_prefetch(filtered, preserve_canonical_extensions=True)[:_PREFETCH_TOP_K]
            if not filtered:
                return ""
            lines = ["## Mnemosyne Context"]
            content_limit = _prefetch_content_char_limit()
            for r in filtered:
                content = _format_prefetch_content(
                    r.get("content", ""),
                    content_limit,
                )
                content = " ".join(content.split())
                ts = r.get("timestamp", "")[:16] if r.get("timestamp") else ""
                imp = r.get("importance", 0.0)
                trust = r.get("trust_tier")
                trust_tag = (
                    f" [{trust}]"
                    if trust in ("DERIVED", "EXTERNAL_WRITE", "IMPORTED", "CANONICAL")
                    else ""
                )
                source = str(r.get("source") or "").strip()
                source_tag = f", source {source}" if source and source != "conversation" else ""
                prov = ""
                if trust == "CANONICAL":
                    # Self-attesting inject (2026-09-20 incident): canonical lines
                    # must name whose fact they are and WHICH HOME the read came
                    # from — contamination is otherwise undetectable by the victim.
                    _home = str(getattr(self._beam, "db_path", "") or "?")
                    prov = f" [owner={r.get('canonical_owner') or '?'} home={_home}]"
                lines.append(f"  [{ts}] (importance {imp:.2f}{source_tag}){trust_tag}{prov} {content}")
            return "\n".join(lines)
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

        Approval can arrive after ``on_session_switch()`` durably rebound the
        Beam, so a write staged in session A could otherwise be committed under
        session B (#936 review). The live Beam's session/channel are swapped for
        the duration of the replay and restored afterwards, under the Beam
        access lock, so no concurrent provider operation can observe the swap.

        The recorded scope is applied verbatim: it was already effective when
        the record was staged, so it must NOT be passed back through
        ``_beam_session_scope``/``_provider_session_id``, which would normalize
        it a second time (``hermes_hermes_...``) or displace it with the current
        gateway key.

        Yields the Beam to replay against. An empty ``session_scope`` means
        "leave the active beam alone" (legacy record, or same-session approval).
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
            if (
                not effective_channel
                and not getattr(self, "_channel_id_explicit", False)
                and beam_channel is not None
            ):
                # The channel was tracking the session (BeamMemory's default),
                # so it has to track the recorded session as well. An explicitly
                # pinned channel is only rebound from the record itself.
                effective_channel = session_scope
            try:
                beam.session_id = session_scope
                if effective_channel and had_beam_channel:
                    beam.channel_id = effective_channel
                if memory is not None and memory_session is not None:
                    # _memory is a second view of the same session; keep it in
                    # step for the duration of the replay.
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

    def _provider_session_id(self, session_id: str) -> str:
        """Normalize a Hermes session ID without displacing gateway scope."""
        stable_scope = getattr(self, "_gateway_session_key", "") or str(
            session_id or ""
        ).strip()
        return f"hermes_{stable_scope}"

    def _rebind_session_locked(self, session_id: str) -> tuple[str, str]:
        """Persist a normalized session while the Beam access lock is held."""
        previous_session_id = self._session_id
        provider_session_id = self._provider_session_id(session_id)
        beam = self._beam
        if beam is not None:
            beam.session_id = provider_session_id
            if not self._channel_id_explicit:
                beam.channel_id = provider_session_id

        memory = getattr(self, "_memory", None)
        if memory is not None:
            memory.session_id = provider_session_id
            if not self._channel_id_explicit:
                memory.channel_id = provider_session_id

        self._session_id = provider_session_id
        return previous_session_id, provider_session_id

    @contextmanager
    def _beam_session_scope(self, session_id: str):
        """Scope one Beam operation without replacing durable switch state."""
        requested_session_id = str(session_id or "").strip()
        with self._ensure_beam_access_lock():
            beam = self._beam
            if beam is None:
                yield None
                return

            if not requested_session_id:
                yield beam
                return

            had_session_id = hasattr(beam, "session_id")
            had_channel_id = hasattr(beam, "channel_id")
            previous_session_id = getattr(beam, "session_id", None)
            previous_channel_id = getattr(beam, "channel_id", None)
            beam.session_id = self._provider_session_id(requested_session_id)
            channel_id_explicit = getattr(self, "_channel_id_explicit", False)
            if not channel_id_explicit:
                beam.channel_id = beam.session_id
            try:
                yield beam
            finally:
                if had_session_id:
                    beam.session_id = previous_session_id
                else:
                    del beam.session_id
                if not channel_id_explicit:
                    if had_channel_id:
                        beam.channel_id = previous_channel_id
                    else:
                        del beam.channel_id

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
        self._maybe_retry_init()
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
        should_auto_sleep = False
        auto_sleep_session_id = ""
        try:
            from mnemosyne.core.filters import write_policy_operation
            policy = self._resolve_effective_write_policy()
            with write_policy_operation(
                policy
            ), self._beam_session_scope(session_id) as beam:
                if beam is None or self._is_read_only_context() or self._is_no_capture_context():
                    return
                beam_session_id = getattr(beam, "session_id", None)
                durable_session_id = getattr(
                    self, "_session_id", beam_session_id
                )
                durable_operation = beam_session_id == durable_session_id
                ledger_session_id = str(session_id or "").strip()
                if ledger_session_id and not getattr(self, "_active_session_id", ""):
                    self._active_session_id = ledger_session_id
                identity_kwargs = self._write_identity_kwargs()
                identity_kwargs = _implicit_author_kwargs(beam.remember, identity_kwargs)
                clean_user = _sanitize_hermes_machine_envelope(user_content)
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
                        # Check for identity-significant signals in user content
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
                if durable_operation:
                    self._turn_count += 1
                    should_auto_sleep = (
                        self._auto_sleep_enabled and self._turn_count % 10 == 0
                    )
                    if should_auto_sleep:
                        auto_sleep_session_id = beam.session_id
            if should_auto_sleep:
                self._maybe_auto_sleep(
                    expected_session_id=auto_sleep_session_id,
                )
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

    def _auto_sleep_snapshot_locked(self, expected_session_id: str = ""):
        """Return one immutable auto-sleep snapshot while Beam is locked."""
        if self._is_read_only_context():
            return None
        beam_ref = self._beam
        if beam_ref is None:
            return None
        if expected_session_id and beam_ref.session_id != expected_session_id:
            return None
        stats = beam_ref.get_working_stats()
        working = stats.get("total", 0)
        if working <= self._auto_sleep_threshold:
            return None

        # Avoid spinning up a full sleep pass when no old unconsolidated rows
        # remain. This read belongs to the same session snapshot as the stats.
        cutoff = (
            datetime.now(timezone.utc).replace(tzinfo=None)
            - timedelta(hours=_get_working_memory_ttl_hours() // 2)
        ).strftime("%Y-%m-%d %H:%M:%S")
        eligible = beam_ref._count_unconsolidated_before(cutoff)
        if eligible == 0:
            return None

        skip = self._reserve_reflection_budget_locked("auto_sleep")
        if skip is not None:
            logger.info("Mnemosyne auto-sleep skipped: %s", json.dumps(skip))
            return None
        sleep_args = {
            "session_id": beam_ref.session_id,
            "db_path": beam_ref.db_path,
            "author_id": beam_ref.author_id,
            "author_type": beam_ref.author_type,
            "channel_id": beam_ref.channel_id,
        }
        canonical_owner_id = getattr(beam_ref, "canonical_owner_id", "default")
        agent_context = getattr(
            beam_ref,
            "agent_context",
            getattr(self, "_agent_context", "primary"),
        )
        return (
            working,
            eligible,
            sleep_args,
            canonical_owner_id,
            agent_context,
        )

    def _maybe_auto_sleep(self, *, expected_session_id: str = "") -> None:
        try:
            with self._ensure_beam_access_lock():
                origin_slot = self._binding_slot()
                origin_home = origin_slot.get("hermes_home")
                origin_home_key = (
                    _p1b_home_key(origin_home) if origin_home else _p1b_current_key()
                )
                origin_profile = _p1b_active_profile() or origin_slot.get("profile")
                origin_isolated = bool(origin_slot.get("profile_isolation_enabled", False))
                snapshot = self._auto_sleep_snapshot_locked(expected_session_id)
                hermes_home = getattr(self._beam, "_host_llm_hermes_home", None)
            if snapshot is not None:
                (
                    working,
                    eligible,
                    sleep_args,
                    canonical_owner_id,
                    agent_context,
                ) = snapshot

                logger.info("Mnemosyne auto-sleep: working=%d, eligible=%d > threshold=%d", working, eligible, self._auto_sleep_threshold)
                # The daemon must own a separate BeamMemory/SQLite connection.
                # The source Beam selects the compatible sleep operation, but is
                # never used from the worker thread (see root provider #498).
                beam_lock = self._ensure_beam_access_lock()

                def _sleep_isolated():
                    started = time.perf_counter()
                    try:
                        with beam_lock:
                            if self._slot_is_read_only(origin_slot):
                                return
                            if origin_home_key is not None:
                                current_isolated = self._is_home_profile_isolated(origin_home_key)
                                if current_isolated and not origin_profile and not origin_isolated:
                                    return
                                current_origin_key = _p1b_binding_key(
                                    origin_home_key,
                                    origin_profile,
                                    current_isolated,
                                )
                                current_origin_slot = self.__dict__.get("_bindings", {}).get(
                                    current_origin_key
                                )
                                if current_origin_slot is not None and self._slot_is_read_only(
                                    current_origin_slot
                                ):
                                    return
                                # An isolated binding built without a profile name
                                # is not overwritten when the same home comes back
                                # under one, so look for that successor as well.
                                # The newest init of that database decides.
                                if not origin_profile:
                                    latest = self._latest_binding(
                                        origin_home_key, sleep_args.get("db_path")
                                    )
                                    if latest is not None and self._slot_is_read_only(latest):
                                        return
                            BeamClass = _get_beam_class()
                            sleep_beam = BeamClass(
                                **sleep_args,
                            )
                            sleep_beam.canonical_owner_id = canonical_owner_id
                            sleep_beam.agent_context = agent_context
                            sleep_beam._host_llm_hermes_home = hermes_home
                            # Session-scoped only (#771): the worker beam is
                            # bound to the triggering session_id above, so
                            # sleep() consolidates just that session. Selecting
                            # sleep_all_sessions() by capability (hasattr)
                            # would sweep every session in a shared-surface DB,
                            # collapsing a replica's entire mcp_{bank} backlog
                            # into a gist on one write (issue #771).
                            result = sleep_beam.sleep()
                    except Exception as inner:
                        _log_sleep_outcome("auto-sleep", started, error=inner)
                    else:
                        _log_sleep_outcome("auto-sleep", started, result)
                    finally:
                        _release_thread_connection(sleep_args.get("db_path"))

                # P1b: run the worker in the caller's copied context (in-turn spawn)
                # so out-of-turn ambient fallback never misbinds capture writes.
                # The target stays a zero-argument callable: host code and the
                # parity contract both fake Thread with target() invocations.
                _sleep_ctx = contextvars.copy_context()

                def _sleep_worker():
                    _sleep_ctx.run(_sleep_isolated)

                sleep_thread = threading.Thread(target=_sleep_worker, daemon=True)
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
            if self._is_read_only_context() and not self._read_only_tool_allowed(tool_name):
                return json.dumps({"error": "Mnemosyne is read-only in this context."})
            try:
                if not self.has_tool(tool_name):
                    return json.dumps({"error": f"Unknown Mnemosyne tool: {tool_name}"})
            except ValueError as exc:
                return json.dumps({"error": str(exc)})
            if tool_name == "mnemosyne_batch" and bool(args.get("dry_run", False)):
                # A preview may inspect an active Beam, never initialize or retry one.
                with self._ensure_beam_access_lock():
                    if self._is_read_only_context():
                        return json.dumps({"error": "Mnemosyne is read-only in this context."})
                    if not self.has_tool(tool_name):
                        return json.dumps({"error": f"Unknown Mnemosyne tool: {tool_name}"})
                    return self._handle_batch(args)
            if tool_name == "mnemosyne_sleep" and self._reflect_disabled_for_cron and (self._agent_context or "").strip().lower() == "cron":
                return json.dumps(self._reflection_skip_response("reflect_disabled_for_cron", "tool"))
            try:
                from mnemosyne.core.filters import write_policy_operation

                # Keep the private Beam/session stable for the operation, but hold
                # the surface-adapter publication lock only while lazy initialization
                # and policy capture observe one lifecycle generation. Long-running
                # handlers must not prevent adapter invalidation/publication.
                with self._ensure_beam_access_lock():
                    with self._ensure_surface_adapter_lock():
                        self._maybe_retry_init()
                        self._ensure_initialized_for_tools()
                        if self._is_read_only_context() and not self._read_only_tool_allowed(tool_name):
                            return json.dumps({"error": "Mnemosyne is read-only in this context."})
                        if not self.has_tool(tool_name):
                            return json.dumps({"error": f"Unknown Mnemosyne tool: {tool_name}"})
                        policy_context = (
                            write_policy_operation(self._resolve_effective_write_policy())
                            if tool_name in self._WRITE_POLICY_TOOL_NAMES
                            else nullcontext()
                        )
                    with policy_context:
                        # Fail-closed canonical WRITE guard (2026-09-20 incident, #1177): a
                        # session may restamp self-facts only through an instance
                        # bound to its own profile. Reads are intentionally not
                        # gated; mismatch here means a keying regression and must
                        # surface as a loud error, never a silent reroute.
                        if (
                            tool_name in ("mnemosyne_remember_canonical", "mnemosyne_forget_canonical")
                            or (
                                tool_name == "mnemosyne_task_progress"
                                and str((args or {}).get("action") or "get").strip().lower() in ("set", "clear")
                            )
                        ):
                            _guard_err = self._canonical_write_guard(tool_name)
                            if _guard_err is not None:
                                return _guard_err
                        # Tools use the durable session selected by on_session_switch().
                        # Hold the same session lock for the complete dispatch so a write,
                        # recall, or sleep cannot be re-attributed mid-operation.
                        with self._beam_session_scope("") as beam:
                            if beam is None:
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
                                    "reason_code": getattr(
                                        self, "_unavailable_reason_code", "never_initialized"
                                    ),
                                    "error": f"Mnemosyne unavailable: {reason}",
                                })
                            return self._dispatch_tool_call_locked(tool_name, args)
            except Exception as e:
                logger.error("Mnemosyne tool %s failed: %s", tool_name, e)
                return json.dumps({"error": f"Mnemosyne tool '{tool_name}' failed: {e}"})
        finally:
            _active_tool_call_depth.reset(depth_token)

    def _dispatch_tool_call_locked(self, tool_name: str, args: Dict[str, Any]) -> str:
        """Dispatch one tool while the durable Beam session lock is held."""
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
        elif tool_name == "mnemosyne_triple_query":
            return self._handle_triple_query(args)
        elif tool_name == "mnemosyne_triple_end":
            return self._handle_triple_end(args)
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

    def _adapter_context_is_read_only(self) -> bool:
        slot = self._binding_slot()
        contexts = slot.get("read_only_contexts")
        if contexts is None:
            # Standalone adapters can run before private Beam initialization.
            contexts = self._resolve_read_only_contexts(hermes_home=_p1b_current_key())
        return self._slot_is_read_only(slot, contexts)

    def _handle_sync_tool(self, tool_name: str, args: Dict[str, Any]) -> str:
        try:
            from mnemosyne_hermes.sync_adapter import SyncAdapter

            while True:
                with self._ensure_surface_adapter_lock():
                    if self._adapter_context_is_read_only():
                        return json.dumps({"error": "Mnemosyne is read-only in this context."})
                    adapter = getattr(self, "_provider_sync_adapter", None)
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
                    if self._adapter_context_is_read_only():
                        candidate.shutdown()
                        return json.dumps({"error": "Mnemosyne is read-only in this context."})
                    adapter = getattr(self, "_provider_sync_adapter", None)
                    if adapter is None:
                        adapter = candidate
                        self._provider_sync_adapter = adapter
                    else:
                        candidate.shutdown()
                    return adapter.handle_tool_call(tool_name, args)
        except Exception as exc:
            return json.dumps({"status": "error", "error": f"Sync adapter unavailable: {exc}"})

    def _handle_standalone_persona_tool(self, tool_name: str, args: Dict[str, Any]) -> str:
        with self._ensure_beam_access_lock():
            if self._adapter_context_is_read_only():
                return json.dumps({"error": "Mnemosyne is read-only in this context."})
            return self._handle_persona_tool(tool_name, args)

    def _handle_persona_tool(self, tool_name: str, args: Dict[str, Any]) -> str:
        try:
            adapter = self._provider_persona_adapter
            if adapter is None:
                from mnemosyne_hermes.persona_adapter import PersonaAdapter
                adapter = PersonaAdapter(self._beam, {})
                self._provider_persona_adapter = adapter
            return adapter.handle_tool_call(tool_name, args)
        except Exception as exc:
            return json.dumps({"status": "error", "error": f"Persona adapter unavailable: {exc}"})

    def _handle_remember(self, args: Dict[str, Any]) -> str:
        # Import at call-site so the provider module loads even when
        # the optional veracity_consolidation chain isn't on path
        # (BeamMemory ships a fallback). At call-time the import is
        # always satisfied because BeamMemory is already constructed.
        from mnemosyne.core.veracity_consolidation import clamp_veracity

        content = args.get("content", "")
        importance = float(args.get("importance", 0.5))
        source = args.get("source", "user")
        extract = bool(args.get("extract", False))
        extract_entities = bool(args.get("extract_entities", False))
        # Use the configured default scope unless the caller explicitly passes
        # a scope. This matches the root Hermes provider and keeps
        # mnemosyne_remember / mnemosyne_batch scope behavior in parity.
        scope = args.get("scope", self._default_scope)
        valid_until = args.get("valid_until", None) or None
        metadata = args.get("metadata") or None
        # Trust-boundary clamp — see VERACITY_ALLOWED in
        # mnemosyne/core/veracity_consolidation.py for the canonical set.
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
                "content": content, "importance": importance,
                "source": source, "scope": scope,
                "valid_until": valid_until,
                "extract_entities": extract_entities,
                "extract": extract, "metadata": metadata,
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
                "status": "staged", "pending_id": pid,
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
        (
            BatchValidationError,
            validate_batch_operations,
            batch_validation_error_payload,
            dry_run_batch,
            apply_beam_batch,
        ) = _load_batch_tool()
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

        # Write-approval gate: stage each operation to pending when enabled.
        # validate_batch_operations() normalizes each op to
        # {index, action, payload}, so per-op fields live under op["payload"].
        # PR #926 finding 4: preserve the COMPLETE normalized payload
        # (memory_id, replacement_id, action-specific fields) so approval
        # replay can dispatch by action instead of re-remembering.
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
                action = op.get("action")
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
                "status": "staged" if staged else "filtered", "staged": staged,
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

        tracking = self._read_only_recall_kwargs()
        recall_kwargs.update(tracking)
        recall_payload = self._beam.recall(query, **recall_kwargs, **filter_kwargs)
        explain_payload = None
        if explain:
            explain_payload = recall_payload.get("explain", {})
            results = recall_payload.get("results", [])
        else:
            results = recall_payload

        # Canonical enrichment has category labels and validity dates. A
        # filtered recall uses write-time tags and timestamps from Beam.
        canonical_rows = []
        if not filter_kwargs:
            try:
                store = getattr(self._beam, "canonical", None)
                if store is None:
                    from mnemosyne.core.canonical import CanonicalStore
                    store = CanonicalStore(db_path=self._beam.db_path, conn=self._beam.conn)
                    self._beam.canonical = store
                canonical_rows = _canonical_recall_rows(store, self._canonical_owner(), query, limit=max(2, min(top_k, 5)))
            except Exception:
                canonical_rows = []
        if canonical_rows:
            results = list(results) + canonical_rows
            results.sort(key=lambda x: x.get("score") or 0.0, reverse=True)
            results = _semantic_dedup_prefetch(results)[:top_k]
            if explain_payload is not None:
                explain_payload.setdefault("provider", {})["canonical_untraced"] = len(canonical_rows)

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
        shared_path = self._shared_surface_path or (Path.home() / ".mnemosyne" / "data" / "shared" / "mnemosyne.db")
        shared_path.parent.mkdir(parents=True, exist_ok=True)
        # #914: surface rows are stamped per-write via remember(..., author_id=...)
        # in _handle_shared_remember; the beam itself stays author-less so
        # shared-surface recall remains unscoped.
        with _private_core_connection():
            surface_beam = BeamMemory(session_id="hermes_shared_surface", db_path=shared_path)
        self._surface_beam = surface_beam
        self._surface_slot()["path"] = shared_path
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
        try:
            from hermes_cli.profiles import get_active_profile_name
            from hermes_constants import get_hermes_home
            _wp = (get_active_profile_name() or "")
            _wh = str(get_hermes_home())
        except Exception:
            _wp, _wh = "", ""
        meta.update({"shared_memory": True, "surface_kind": kind, "write_path": "manual_tool",
                     "source_profile_session": self._session_id,
                     "writer_profile": _wp, "writer_home": _wh})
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
        tracking = self._read_only_recall_kwargs()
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
                        # The plugin releases on its own, and Core before #1556
                        # has no purge helper: do the same cleanup here.
                        purge = getattr(target_beam, "_delete_memory_validation_history", None)
                        if purge is not None:
                            purge(conn, memory_id)
                        else:
                            conn.execute(
                                "DELETE FROM memory_validations WHERE memory_id = ?",
                                (memory_id,),
                            )
                            _redact_replacement_quotes(conn, memory_id)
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

    def _canonical_write_guard(self, tool_name: str) -> Optional[str]:
        """Structured error when this turn's profile does not own the bound
        canonical identity, or the turn's profile cannot be resolved at all;
        None when the write may proceed."""
        try:
            from hermes_cli.profiles import get_active_profile_name
            turn = (get_active_profile_name() or "").strip()
        except Exception:
            turn = ""
        bound = (self._canonical_owner() or "").strip()
        if not turn:
            # Fail-closed (2026-09-20 incident): the guard's whole purpose is
            # proving this turn owns the bound profile. An unresolvable turn
            # profile proves nothing, so the canonical write is refused;
            # reads stay ungated.
            return json.dumps({
                "status": "canonical_profile_unavailable",
                "error": "canonical_profile_unavailable",
                "tool": tool_name,
                "hint": "active Hermes profile could not be resolved — do not "
                        "retry from an unbound context; report to the room.",
            })
        if turn and bound and turn != bound:
            return json.dumps({
                "status": "canonical_owner_mismatch",
                "error": "canonical_owner_mismatch",
                "tool": tool_name,
                "bound_owner": bound,
                "active_profile": turn,
                "hint": "provider instance bound to another profile — per-home "
                        "keying regression; do not retry, report to the room.",
            })
        return None

    def _canonical_owner(self) -> str:
        """Owner id for canonical reads/writes: the active Hermes profile.

        This is derived from provider state, never from tool arguments, so one
        profile cannot ask the canonical tool to read or write another profile's
        single-source-of-truth facts. The default profile maps to "default".
        """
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
        store = getattr(self._beam, "canonical", None)
        if store is None:
            from mnemosyne.core.canonical import CanonicalStore
            store = CanonicalStore(db_path=self._beam.db_path, conn=self._beam.conn)
            self._beam.canonical = store
        try:
            from hermes_cli.profiles import get_active_profile_name
            from hermes_constants import get_hermes_home
            _wid, _whome = (get_active_profile_name() or ""), str(get_hermes_home())
        except Exception:
            _wid, _whome = "", ""
        row = store.remember(
            owner_id, category, name, body,
            source=source, confidence=confidence,
            writer_id=_wid, writer_home=_whome,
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
        store = getattr(self._beam, "canonical", None)
        if store is None:
            from mnemosyne.core.canonical import CanonicalStore
            store = CanonicalStore(db_path=self._beam.db_path, conn=self._beam.conn)
            self._beam.canonical = store

        if query:
            results = store.search(owner_id, query, limit=limit)
            return json.dumps({"mode": "search", "owner_id": owner_id,
                               "query": query, "count": len(results),
                               "results": results})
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

    def _handle_apply_pending(self, args: Dict[str, Any]) -> str:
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
        applied, failed, cleanup_failed = [], [], []
        for pid in pending_ids:
            # Validate pid is a safe identifier: hex chars only, no path traversal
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
            # Resolve and verify containment
            rp = (pending_dir / f"{pid}.json").resolve()
            if str(rp.parent) != str(pending_dir):
                failed.append({"id": pid, "error": "invalid: path traversal"})
                continue
            if not rp.is_file():
                failed.append({"id": pid, "error": "not found"})
                continue

            try:
                claim_path = _claim_pending_record(rp)
            except PendingClaimError as claim_exc:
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
                        _restore_pending_claim(claim_path, rp)
                        continue
                record = json.loads(raw_bytes.decode("utf-8"))
                # Verify the record's own id matches the filename
                if record.get("id") != pid:
                    failed.append({"id": pid, "error": "id mismatch"})
                    _restore_pending_claim(claim_path, rp)
                    continue
                if (
                    record.get("subsystem") != "memory"
                    or record.get("provider") != "mnemosyne"
                ):
                    failed.append({
                        "id": pid,
                        "error": "foreign pending record",
                    })
                    _restore_pending_claim(claim_path, rp)
                    continue
                p = record.get("payload", {})
                # Scope binding (#936 review): the record belongs to the session
                # it was staged from. on_session_switch() durably rebinds the
                # Beam, so without this an approval arriving after a switch
                # would mutate/store under the NEW session. Replay is bound to
                # the recorded scope; a differing arrival scope is reported, not
                # silently absorbed. Legacy records (no recorded scope) replay
                # through the active beam.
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
                replay_scope = recorded_scope if needs_rebind else ""
                replay_channel = recorded_channel if needs_rebind else ""

                # PR #926 finding 4: dispatch each approved record by the
                # action captured at stage time, mirroring apply_beam_batch/
                # _apply_one. update targets the existing memory (no new
                # record); forget/invalidate are content-less operations and
                # must not become empty-content records; replacement_id
                # chaining is preserved. The pending record is removed ONLY
                # after a successful replay so no approved op is lost on
                # failure.
                action = p.get("action") or "remember"

                with self._replay_scope_locked(
                    replay_scope, replay_channel
                ) as replay_beam:
                    if replay_beam is None:
                        failed.append({"id": pid, "error": "memory unavailable"})
                        _restore_pending_claim(claim_path, rp)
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
                        _restore_pending_claim(claim_path, rp)
                        continue

                    if action == "remember":
                        c = p.get("content", "")
                        if not c:
                            failed.append({"id": pid, "error": "empty content"})
                            _restore_pending_claim(claim_path, rp)
                            continue
                        # An author stamp recorded at stage time overrides the
                        # live beam identity for this replay. The live beam
                        # identity applies only when the staged record has no
                        # stamp.
                        mid = replay_beam.remember(
                            content=c,
                            importance=float(p.get("importance", 0.5)),
                            source=p.get("source", "user"),
                            scope=p.get("scope", self._default_scope),
                            valid_until=p.get("valid_until"),
                            extract_entities=bool(p.get("extract_entities", False)),
                            extract=bool(p.get("extract", False)),
                            metadata=p.get("metadata"),
                            veracity=clamp_veracity(p.get("veracity"), context="apply_pending"),
                            _write_policy=policy,
                            **{
                                key: str(record[key])
                                for key in ("author_id", "author_type")
                                if record.get(key)
                            },
                        )
                        committed = mid is not None
                        if mid is None:
                            failed.append({"id": pid, "error": "filtered"})
                            _restore_pending_claim(claim_path, rp)
                            continue
                        self._audit_event(
                            "remember", memory_id=mid, bank="private",
                            scope=p.get("scope", self._default_scope),
                            source_tool=source_tool,
                            session_id=recorded_scope or current_scope,
                        )
                        cleanup_error = _cleanup_committed_pending_claim(claim_path)
                        if cleanup_error is not None:
                            cleanup_failed.append({"id": pid, "error": cleanup_error})
                        entry = {"id": pid, "action": action, "memory_id": mid}
                        if session_redirected:
                            entry["session_redirected_from"] = current_scope
                            entry["session_replayed_into"] = recorded_scope
                        applied.append(entry)
                        continue

                    memory_id = str(p.get("memory_id") or "").strip()
                    if not memory_id:
                        failed.append({
                            "id": pid,
                            "error": f"memory_id is required for action {action}",
                        })
                        _restore_pending_claim(claim_path, rp)
                        continue

                    replacement_id = p.get("replacement_id") or None
                    if action == "update":
                        ok = replay_beam.update_working(
                            memory_id,
                            content=p.get("content"),
                            importance=(
                                float(p["importance"])
                                if p.get("importance") is not None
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
                        _restore_pending_claim(claim_path, rp)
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
                            _restore_pending_claim(claim_path, rp)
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
                    entry = {"id": pid, "action": action, "memory_id": memory_id}
                    if session_redirected:
                        entry["session_redirected_from"] = current_scope
                        entry["session_replayed_into"] = recorded_scope
                    applied.append(entry)
            except BaseException as exc:
                if not isinstance(exc, Exception):
                    # KeyboardInterrupt / SystemExit (#1614).
                    _release_interrupted_claim(claim_path, rp, committed)
                    raise
                if claim_path.exists():
                    try:
                        _restore_pending_claim(claim_path, rp)
                    except Exception as restore_exc:
                        exc = RuntimeError(
                            f"{exc}; pending claim retained as {claim_path.name}: "
                            f"{restore_exc}"
                        )
                failed.append({"id": pid, "error": str(exc)})
        redirected = [a for a in applied if a.get("session_redirected_from")]
        return json.dumps({"applied": applied, "failed": failed,
                           "applied_count": len(applied), "failed_count": len(failed),
                           "cleanup_failed": cleanup_failed,
                           "cleanup_failed_count": len(cleanup_failed),
                           # Additive, mirrors hermes_memory_provider: approvals
                           # replayed from a different session than they were
                           # staged in. The write still lands in the staging
                           # session; this makes the switch visible (#936 review).
                           "session_redirected_count": len(redirected)})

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

        # The active provider bank shares its SQLite database with auto_sleep.
        # Serialize the complete active-bank diagnostic operation (#498).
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
                        result["active_provider_orphan_diagnostics"] = {
                            **_memory_orphan_diagnostics(con),
                            # PRAGMA foreign_keys is connection-local, not DB state.
                            "foreign_keys_connection": "separate_diagnostic_connection",
                        }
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

    def _handle_recall_diagnostics(self, args: Dict[str, Any]) -> str:
        """Return recall path diagnostics (fallback rates, tier hit counts).

        Gated behind MNEMOSYNE_RECALL_DIAGNOSTICS=1 so operators must opt in
        to expose the tool.  When the flag is unset the tool returns a
        concise 'disabled' message instead of the snapshot.  This prevents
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
        ordinary memory row.  Recent transcript recall can find evidence of
        past work, but it cannot reliably answer "what is the current state?"
        after retries, crashes, or superseded attempts.  A task:progress slot
        gives agents one owner-scoped current value per task, while the normal
        recall/session-search paths remain available for the historical trail.
        """
        action = args.get("action", "get").strip().lower()
        task = args.get("task", "").strip()
        state = args.get("state", "").strip()
        metadata = args.get("metadata", {}) or {}

        if action in ("set", "clear"):
            _guard_err = self._canonical_write_guard("mnemosyne_task_progress")
            if _guard_err is not None:
                return _guard_err

        owner_id = self._canonical_owner()
        store = getattr(self._beam, "canonical", None)
        if store is None:
            from mnemosyne.core.canonical import CanonicalStore
            store = CanonicalStore(db_path=self._beam.db_path, conn=self._beam.conn)
            self._beam.canonical = store
        # Same writer-stamp derivation as _handle_remember_canonical: a
        # task:progress row is a canonical write and the attribution lane
        # must be able to answer who set the state (#1050 CR round).
        try:
            from hermes_cli.profiles import get_active_profile_name
            from hermes_constants import get_hermes_home
            _wid, _whome = (get_active_profile_name() or ""), str(get_hermes_home())
        except Exception:
            _wid, _whome = "", ""

        if action == "set":
            if not task:
                return json.dumps({"error": "task is required for set"})
            if not state:
                return json.dumps({"error": "state is required for set"})
            # Build body with optional metadata
            body = state
            if metadata:
                body += "\n" + json.dumps(metadata, default=str)
            row = store.remember(
                owner_id=owner_id,
                category="task:progress",
                name=task,
                body=body,
                # task:progress IS a canonical write — stamp it like every
                # other one (CodeRabbit on 9ae0531: empty writer fields on
                # rows the attribution lane exists to audit).
                writer_id=_wid, writer_home=_whome,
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
            # Use forget to delete the canonical slot
            store.forget(owner_id, "task:progress", task)
            return json.dumps({"status": "cleared", "task": task})

        else:
            return json.dumps({"error": f"Unknown action: {action}. Use set/get/list/clear."})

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
        GraphEdge = _get_graph_edge_class()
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
        with self._ensure_beam_access_lock():
            self._turn_count = turn_number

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
        """Rebind session-scoped state after Hermes rotates the active session."""
        # Capture before deleting: the verbatim-ledger reset below consults
        # both rotation flags.
        ledger_clear = reset or rewound
        del parent_session_id, rewound
        new_session_id = str(new_session_id or "").strip()
        # Ledger handling runs BEFORE the empty-id early return: a
        # reset/rewound with an empty new id still must clear the previous
        # session's verbatim entries (parity with the root provider).
        if ledger_clear:
            _ledger = getattr(self, "_verbatim_ledger", None)
            if _ledger is not None and _ledger.enabled:
                _prev_active = getattr(self, "_active_session_id", "") or ""
                if _prev_active:
                    _ledger.reset_session(_prev_active)
                if new_session_id:
                    _ledger.reset_session(new_session_id)
        self._active_session_id = new_session_id
        if not new_session_id:
            return

        with self._ensure_beam_access_lock():
            callback_gateway_key = kwargs.get("gateway_session_key") or ""
            if callback_gateway_key:
                self._gateway_session_key = callback_gateway_key
            retry_args = getattr(self, "_retry_init_args", None)
            if retry_args is not None:
                _, retry_kwargs = retry_args
                retry_kwargs = dict(retry_kwargs)
                retry_kwargs["gateway_session_key"] = self._gateway_session_key
                self._retry_init_args = (new_session_id, retry_kwargs)
            previous_session_id, provider_session_id = self._rebind_session_locked(
                new_session_id
            )
            if reset:
                self._turn_count = 0
                self._reflect_calls_this_session = 0

        logger.debug(
            "Mnemosyne session switched: %s -> %s%s",
            previous_session_id,
            provider_session_id,
            " (state reset)" if reset else "",
        )

    def on_session_end(self, messages: List[Dict[str, Any]]) -> None:
        if self._is_read_only_context() or self._is_no_capture_context():
            return
        # Bound the consolidation call so a slow LLM (e.g., a Hermes-routed
        # network call) cannot block Hermes shutdown indefinitely. Mirrors
        # the daemon-thread pattern already used by _maybe_auto_sleep above:
        # the thread keeps running in the background if it overruns, but the
        # main shutdown path is freed after the join timeout.
        if not self._beam:
            return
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
                skip = self._reserve_reflection_budget_locked("session_end")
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
                canonical_owner_id = getattr(
                    beam, "canonical_owner_id", "default"
                )
                agent_context = getattr(
                    beam,
                    "agent_context",
                    getattr(self, "_agent_context", "primary"),
                )
                hermes_home = getattr(beam, "_host_llm_hermes_home", None)
                beam_lock = self._ensure_beam_access_lock()

            def _sleep_with_logging():
                started = time.perf_counter()
                try:
                    with beam_lock:
                        BeamClass = _get_beam_class()
                        sleep_beam = BeamClass(**sleep_args)
                        sleep_beam.canonical_owner_id = canonical_owner_id
                        sleep_beam.agent_context = agent_context
                        sleep_beam._host_llm_hermes_home = hermes_home
                        result = sleep_beam.sleep()
                except Exception as inner:
                    _log_sleep_outcome("session-end", started, error=inner)
                else:
                    _log_sleep_outcome("session-end", started, result)
                finally:
                    _release_thread_connection(sleep_args.get("db_path"))

            sleep_thread = threading.Thread(
                target=contextvars.copy_context().run, args=(_sleep_with_logging,), daemon=True)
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
            ), self._beam_session_scope("") as beam:
                if beam is None or self._is_read_only_context() or self._is_no_capture_context():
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
        # Do not reacquire the lock held by an over-time consolidation worker;
        # that would defeat the bounded drain above. The worker owns a separate
        # Beam/connection, so the base shutdown path remains safe here.
        beam_context = nullcontext() if drain_timed_out else self._ensure_beam_access_lock()
        with beam_context:
            with self._ensure_surface_adapter_lock():
                self._invalidate_surface_locked()
            seen_memories: Set[int] = set()
            for slot in self.__dict__.get("_bindings", {}).values():
                mem = slot.pop("memory", None)
                if mem is not None and id(mem) not in seen_memories:
                    seen_memories.add(id(mem))
                    try:
                        mem.close()
                    except Exception:
                        logger.debug("Mnemosyne: could not close wrapper", exc_info=True)
            stray_mem = self.__dict__.pop("_memory", None)
            if stray_mem is not None and id(stray_mem) not in seen_memories:
                try:
                    stray_mem.close()
                except Exception:
                    logger.debug("Mnemosyne: could not close wrapper", exc_info=True)
            if self._audit is not None:
                try:
                    self._audit.close()
                except Exception:
                    logger.debug("Mnemosyne: could not close audit log", exc_info=True)
            self._audit = None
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

_provider: Optional[Any] = None


def _get_or_create_provider() -> MnemosyneMemoryProvider:
    """Return the legacy module-level provider used by direct tool bindings."""
    global _provider
    with _provider_lock:
        if globals().get("_provider") is None:
            _provider = MnemosyneMemoryProvider()
    assert _provider is not None
    return _provider


def register_memory_provider(ctx):
    """Called by Hermes memory provider discovery system.

    If construction fails, prints diagnostic info to stderr so users
    can determine WHY even though Hermes logs the error at DEBUG level.
    """
    import sys as _sys
    try:
        provider = MnemosyneMemoryProvider()
    except Exception as _exc:
        print(
            f"[mnemosyne-hermes] ERROR: MnemosyneMemoryProvider() failed: {_exc}",
            file=_sys.stderr,
        )
        print(
            f"[mnemosyne-hermes]   Python: {_sys.version!r}",
            file=_sys.stderr,
        )
        # Try to detect Hermes' Python for environment mismatch diagnostics
        try:
            from .install import _find_hermes_python, _hermes_python_mismatch
            _hp = _find_hermes_python()
            if _hp and _hermes_python_mismatch(_hp):
                import subprocess as _sp
                _r = _sp.run(
                    [str(_hp), "--version"],
                    capture_output=True, text=True, timeout=5,
                )
                _ver = _r.stdout.strip() or _r.stderr.strip()
                print(
                    f"[mnemosyne-hermes]   Hermes' Python: {_hp} ({_ver})",
                    file=_sys.stderr,
                )
                # Installing into Hermes' Python only helps when construction
                # failed on a missing import. Any other error (a binding
                # refusal, a bad config value) is not fixed by extras (#1178).
                if isinstance(_exc, ImportError):
                    import shlex as _shlex
                    print(
                        f"[mnemosyne-hermes]   FIX: Run: {_shlex.quote(str(_hp))}"
                        " -m pip install -U 'mnemosyne-hermes[all]'",
                        file=_sys.stderr,
                    )
        except Exception:
            pass
        raise
    ctx.register_memory_provider(provider)
    # Keep the first module-level provider stable for callers of the legacy
    # handler helpers, but never reuse it for a new Hermes registration. Each
    # agent build owns its provider identity and Beam lifecycle independently.
    global _provider
    with _provider_lock:
        if globals().get("_provider") is None:
            _provider = provider
    return provider


# ---------------------------------------------------------------------------
# Plugin registration (used when loaded via Hermes plugin system)
# ---------------------------------------------------------------------------

def register(ctx):
    """Called by Hermes plugin loader to register CLI commands and tools."""
    # Register the memory provider first so Hermes discovers it
    provider = register_memory_provider(ctx)

    from .cli import register_cli, mnemosyne_command
    ctx.register_cli_command(
        name="mnemosyne",
        help="Manage Mnemosyne local memory",
        description="Inspect, consolidate, and manage Mnemosyne native memory.",
        setup_fn=register_cli,
        handler_fn=mnemosyne_command,
    )

    # Register the configured tools so the PluginManager surface matches memory
    # provider discovery. The provider resolves HERMES_HOME before initialize().
    # Note: when loaded via memory provider discovery (plugins/memory/),
    # the ctx is a _ProviderCollector whose register_tool() is a no-op --
    # tools are surfaced through get_tool_schemas() via the memory manager
    # instead. This registration covers the standalone PluginManager path.
    from functools import partial

    for _schema in provider.get_tool_schemas():
        _name = _schema["name"]
        if _name.startswith("mnemosyne_sync_"):
            handler = _get_sync_handler(_name, provider=provider)
        elif _name.startswith("mnemosyne_persona_"):
            handler = _get_persona_handler(_name, provider=provider)
        else:
            handler = partial(provider.handle_tool_call, _name)
        ctx.register_tool(
            name=_name,
            toolset="memory",
            schema=_schema,
            handler=handler,
            description=_schema.get("description", ""),
        )


# Lazy-init sync adapter for standalone plugin (v0.2.0)
_sync_adapter: Optional[Any] = None
_SYNC_ADAPTER_MAX_ATTEMPTS = 3

def _get_sync_handler(tool_name: str, provider=None):
    """Return a provider-bound handler, or the legacy module-level binding."""
    if provider is not None:
        from functools import partial
        return partial(provider._handle_sync_tool, tool_name)

    def _handler(args: dict) -> str:
        global _sync_adapter
        try:
            from mnemosyne_hermes.sync_adapter import SyncAdapter as SA

            for _attempt in range(_SYNC_ADAPTER_MAX_ATTEMPTS):
                provider = _provider
                if provider is None:
                    raise RuntimeError("Mnemosyne provider is not initialized")
                with provider._ensure_surface_adapter_lock():
                    if _provider is not provider:
                        continue
                    if _sync_adapter is not None:
                        return _sync_adapter.handle_tool_call(tool_name, args)
                    provider._ensure_surface_beam_locked()
                    surface_beam = provider._surface_beam
                    generation = getattr(provider, "_surface_generation", 0)

                candidate = SA(surface_beam)
                with provider._ensure_surface_adapter_lock():
                    if (
                        _provider is not provider
                        or generation != getattr(provider, "_surface_generation", 0)
                        or provider._surface_beam is not surface_beam
                    ):
                        candidate.shutdown()
                        continue
                    if _sync_adapter is None:
                        _sync_adapter = candidate
                    else:
                        candidate.shutdown()
                    return _sync_adapter.handle_tool_call(tool_name, args)
            raise RuntimeError("Sync adapter surface changed during every construction attempt")
        except Exception:
            return json.dumps({
                "status": "error",
                "error": "Sync adapter unavailable. Install mnemosyne-memory[sync].",
            })
    return _handler


# Lazy-init persona adapter for the L3 persona layer (v3.10.0).
# Shares the active provider's BeamMemory connection when possible.
_persona_adapter: Optional[Any] = None

def _get_persona_handler(tool_name: str, provider=None):
    """Return a provider-bound handler, or the legacy module-level binding."""
    if provider is not None:
        from functools import partial
        return partial(provider._handle_standalone_persona_tool, tool_name)

    def _handler(args: dict) -> str:
        global _persona_adapter
        if _persona_adapter is None:
            try:
                from mnemosyne_hermes.persona_adapter import PersonaAdapter as PA
                # Try to bind to the active provider's beam instance.
                beam = None
                try:
                    if _provider is not None and getattr(_provider, '_beam', None) is not None:
                        beam = _provider._beam
                except Exception:
                    beam = None
                _persona_adapter = PA(beam_instance=beam)
            except Exception as exc:
                return json.dumps({
                    "status": "error",
                    "error": f"Persona adapter unavailable: {exc}",
                })
        return _persona_adapter.handle_tool_call(tool_name, args)
    return _handler

"""
Mnemosyne Dense Retrieval
Supports local fastembed (ONNX) and OpenAI-compatible API embeddings.
Falls back to keyword-only if neither is available.
"""
from __future__ import annotations

import json
import logging
import os
import random
import ssl
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import List, NoReturn, Optional
from functools import lru_cache
from contextlib import contextmanager
from contextvars import ContextVar

from mnemosyne.core.user_agent import application_user_agent


logger = logging.getLogger(__name__)

try:
    import numpy as np
except Exception:
    np = None

# --- fastembed (local ONNX) ---
import warnings

# fastembed >=0.7 switched multilingual-e5-large from CLS -> mean pooling.
# The new behaviour is correct for E5 models; suppress the noise.
warnings.filterwarnings(
    "ignore",
    message=".*multilingual-e5-large.*now uses mean pooling.*",
)

# Do not import fastembed here. It pulls onnxruntime and is only needed when a
# local embedding model is constructed. _ensure_fastembed() binds TextEmbedding.
TextEmbedding = None

# Module-level import guard. While True (during module load) a failed dense-stack
# import does not emit its one-time warning; the warning is deferred to the
# first post-import attempt (e.g. available() / _ensure_fastembed()) so
# import-time alias evaluation does not consume it. Reset to False once alias
# evaluation completes.
_IMPORTING = True

# Dense-stack import state. _DENSE_STACK_IMPORTED remembers a successful import
# so later calls skip re-importing; _DENSE_STACK_WARNED ensures a failing import
# warns at most once (reset on a later success).
_DENSE_STACK_IMPORTED = np is not None and TextEmbedding is not None
_DENSE_STACK_WARNED = False
_DENSE_STACK_RETRY_AT = 0.0
_DENSE_STACK_BROKEN_BACKOFF = 1.0
# Guards concurrent first-time imports so two threads cannot both attempt the
# import (and both emit the warning) when the stack is absent.
_DENSE_STACK_LOCK = threading.Lock()


def _ensure_fastembed() -> bool:
    """Ensure numpy and fastembed.TextEmbedding are importable, binding the
    module globals on success.

    Returns True on success (and remembers it so later calls skip re-importing)
    and False on failure. On failure logs exactly one WARNING naming the failing
    module ('numpy' or 'fastembed') and the reason; repeated failures do not
    re-warn. Broken installed packages back off briefly; missing modules remain
    immediately retryable. A later success resets warning and backoff. Thread-safe.
    """
    global np, TextEmbedding, _DENSE_STACK_IMPORTED, _DENSE_STACK_WARNED
    global _DENSE_STACK_RETRY_AT
    if _DENSE_STACK_IMPORTED and np is not None and TextEmbedding is not None:
        return True
    if _DENSE_STACK_IMPORTED and (np is None or TextEmbedding is None):
        _DENSE_STACK_IMPORTED = False

    with _DENSE_STACK_LOCK:
        # Re-check under the lock: another thread may have imported meanwhile.
        if np is not None and TextEmbedding is not None:
            _DENSE_STACK_IMPORTED = True
            return True
        if time.monotonic() < _DENSE_STACK_RETRY_AT:
            return False

        try:
            import numpy as _np
        except Exception as exc:  # noqa: BLE001
            # Defer cooldown along with the warning during alias evaluation,
            # so the first runtime call can report the broken dependency.
            if not _IMPORTING and not (
                isinstance(exc, ModuleNotFoundError) and exc.name == "numpy"
            ):
                _DENSE_STACK_RETRY_AT = time.monotonic() + _DENSE_STACK_BROKEN_BACKOFF
            if not _DENSE_STACK_WARNED and not _IMPORTING:
                logger.warning("could not import numpy: %s", exc)
                _DENSE_STACK_WARNED = True
            return False
        try:
            from fastembed import TextEmbedding as _TE
        except Exception as exc:  # noqa: BLE001
            # Defer cooldown along with the warning during alias evaluation,
            # so the first runtime call can report the broken dependency.
            if not _IMPORTING and not (
                isinstance(exc, ModuleNotFoundError) and exc.name == "fastembed"
            ):
                _DENSE_STACK_RETRY_AT = time.monotonic() + _DENSE_STACK_BROKEN_BACKOFF
            if not _DENSE_STACK_WARNED and not _IMPORTING:
                logger.warning("could not import fastembed: %s", exc)
                _DENSE_STACK_WARNED = True
            return False

        np = _np
        TextEmbedding = _TE
        _DENSE_STACK_IMPORTED = True
        _DENSE_STACK_WARNED = False
        _DENSE_STACK_RETRY_AT = 0.0
        # First successful bind: drop any cached failure from embed_query().
        # _embed_query_cached memoises its result, so a query that ran before
        # the stack was importable holds a cached None and would keep returning
        # None even though the model can now load.
        _cached = globals().get("_embed_query_cached")
        if _cached is not None:
            try:
                _cached.cache_clear()
            except Exception:  # pragma: no cover - cache_clear is best effort
                pass
        return True


_API_NUMPY_WARNED = False
_API_NUMPY_RETRY_AT = 0.0
_API_NUMPY_ERROR = (
    "API embeddings require NumPy, which is unavailable or could not be imported. "
    "Install or repair it in the interpreter running Mnemosyne: python -m pip install numpy."
)


def _ensure_api_numpy() -> bool:
    """Retry NumPy independently of the optional local FastEmbed backend."""
    global np, _API_NUMPY_WARNED, _API_NUMPY_RETRY_AT
    if np is not None:
        return True
    with _DENSE_STACK_LOCK:
        if np is not None:
            return True
        if time.monotonic() < _API_NUMPY_RETRY_AT:
            return False
        try:
            import numpy as _np
        except Exception as exc:
            if not (isinstance(exc, ModuleNotFoundError) and exc.name == "numpy"):
                _API_NUMPY_RETRY_AT = time.monotonic() + _DENSE_STACK_BROKEN_BACKOFF
            if not _API_NUMPY_WARNED:
                # Import errors may contain private paths; name the dependency,
                # not the arbitrary exception text or the embedding input.
                logger.warning("%s", _API_NUMPY_ERROR)
                _API_NUMPY_WARNED = True
            return False
        np = _np
        _API_NUMPY_WARNED = False
        _API_NUMPY_RETRY_AT = 0.0
        return True


def _is_fastembed_available() -> bool:
    """Check if fastembed is available.

    When the ``np``/``TextEmbedding`` globals are empty (e.g. site-packages is
    absent for the whole process lifetime, as in the gateway venv), re-attempt
    the import via :func:`_ensure_fastembed` instead of trusting import-time
    state. Returns True when both are bound.
    """
    if np is not None and TextEmbedding is not None:
        return True
    return _ensure_fastembed()

# Backward-compatible alias for legacy users who import this constant.
# Frozen legacy alias. Evaluating the probe here would import fastembed at
# module import. New code calls _is_fastembed_available().
_FASTEMBED_AVAILABLE = False
_IMPORTING = False
# Allow CI / scripted environments to redirect the fastembed cache to a
# stable path that can be restored by actions/cache. Defaults to
# <HERMES_HOME>/cache/fastembed, falling back to ~/.hermes/cache/fastembed
# when HERMES_HOME is unset. Respecting HERMES_HOME keeps the cache co-located
# with the rest of Hermes' state (config, db, logs) instead of leaking a
# separate ~/.hermes directory when a user relocates HERMES_HOME (e.g. to
# ~/.config/hermes). Matches the HERMES_HOME handling already used elsewhere
# in the package (see mcp_tools.py).
def _cfg(key, default=None):
    """Read one config value with the documented config > env > default order."""
    try:
        from mnemosyne.core.config import peek as _config_get
        return _config_get(key, default)
    except Exception:
        return default


def _cfg_bool(key, default=False):
    try:
        from mnemosyne.core.config import peek_bool as _config_get_bool
        return _config_get_bool(key, default)
    except Exception:
        return default


def _configured_api_url() -> str:
    """Configured embedding endpoint, empty when none is set."""
    value = _cfg("embedding_api_url")
    if value in (None, ""):
        value = os.environ.get("MNEMOSYNE_EMBEDDING_API_URL", "")
    return str(value or "").strip()


_FASTEMBED_CACHE_DIR = (
    _cfg("fastembed_cache_dir")
    or os.environ.get("MNEMOSYNE_FASTEMBED_CACHE_DIR")
    or os.path.join(
        os.environ.get("HERMES_HOME", os.path.expanduser("~/.hermes")),
        "cache",
        "fastembed",
    )
)

# --- OpenAI-compatible API ---
# Mnemosyne embedding config is independent of general OpenRouter/OpenAI settings.
# Embedding models may use local llama.cpp, OpenAI, Anthropic, or any other provider.
_OPENAI_API_KEY = (
    _cfg("embedding_api_key")
    or os.environ.get("MNEMOSYNE_EMBEDDING_API_KEY")
    or os.environ.get("OPENAI_API_KEY", "")
)
_OPENAI_BASE_URL = _configured_api_url() or "https://openrouter.ai/api/v1"

# --- Model selection ---
# Normalize a blank (empty or whitespace-only) env var to the default. Such
# values are routine in Docker Compose (`- MNEMOSYNE_EMBEDDING_MODEL=${X}` with
# X unset) and .env files; without this, "" would be treated as a model named
# empty-string, which is unknown and would raise at import under the fail-loud
# rule even though the user set nothing meaningful. Uses .strip() to mirror the
# blank handling for MNEMOSYNE_EMBEDDING_DIM in _get_embedding_dim.
_DEFAULT_MODEL_NAME = "BAAI/bge-small-en-v1.5"
_env_model = (os.environ.get("MNEMOSYNE_EMBEDDING_MODEL") or "").strip()
_configured_model = str(_cfg("embedding_model") or "").strip()
# The auto-seeded config carries the default model. Treat that value as the
# absence of an override so a later env var still works; any other configured
# model is an explicit choice and wins.
_DEFAULT_MODEL = (
    _configured_model
    if _configured_model and (
        _configured_model != _DEFAULT_MODEL_NAME or not _env_model
    )
    else (_env_model or _DEFAULT_MODEL_NAME)
)
_embedding_model = None
# Concurrency guards: without _MODEL_INIT_LOCK, N threads hitting the lazy
# init together each build a full TextEmbedding() with its own ORT pool;
# without _EMBED_LOCK, concurrent model.embed() calls park threads inside
# native ORT/tokenizer frames and RSS ratchets. Serialized per process.
_MODEL_INIT_LOCK = threading.Lock()
_EMBED_LOCK = threading.Lock()
# A failed model load is recorded here so every queued caller shares the
# failure for a short cooldown instead of re-running the attempt loop.
_MODEL_INIT_FAILURE = None
_MODEL_INIT_FAILURE_COOLDOWN = 30.0
_API_CALL_COUNT = 0

# (1) Prefix support — read at call time so env changes and test fixtures take effect
# without a module reload. The _PREFIXES_LOGGED guard suppresses log spam.
_PREFIXES_LOGGED = False


def _get_prefix(kind: str) -> str:
    """Model prompt prefixes (e.g. E5 'query: '/'passage: ', EmbeddingGemma retrieval
    prompts). Applied VERBATIM — no trimming, no separator magic — because trailing
    whitespace is part of the trained prompt for several models."""
    var = ("MNEMOSYNE_EMBEDDING_QUERY_PREFIX" if kind == "query"
           else "MNEMOSYNE_EMBEDDING_DOC_PREFIX")
    prefix = os.environ.get(var, "")
    global _PREFIXES_LOGGED
    if prefix and not _PREFIXES_LOGGED:
        import logging
        logging.getLogger(__name__).info(
            "embedding prefixes active: query=%r doc=%r",
            os.environ.get("MNEMOSYNE_EMBEDDING_QUERY_PREFIX", ""),
            os.environ.get("MNEMOSYNE_EMBEDDING_DOC_PREFIX", ""))
        _PREFIXES_LOGGED = True
    return prefix


def _is_disabled() -> bool:
    """True when dense retrieval has been opted out via env var.

    Three equivalent flags (any true value disables embeddings):
    - MNEMOSYNE_NO_EMBEDDINGS: hard off, used in CI and unit tests that
      exercise non-embedding code paths
    - MNEMOSYNE_SKIP_EMBEDDINGS: same intent, shorter alias
    - MNEMOSYNE_EMBEDDINGS_OFF: same intent, longer alias

    Values are trimmed and case-insensitive: 1/true/yes/on are true;
    0/false/no/off, blank and unset are false. Validate every alias before
    combining them, so a true flag cannot hide a malformed one. Other
    nonempty values raise ValueError. The environment aliases are validated
    here; config.yaml flags are read through the resolver.
    """
    disabled = False
    for name in (
        "MNEMOSYNE_NO_EMBEDDINGS",
        "MNEMOSYNE_SKIP_EMBEDDINGS",
        "MNEMOSYNE_EMBEDDINGS_OFF",
    ):
        raw = os.environ.get(name, "").strip().lower()
        if raw in ("1", "true", "yes", "on"):
            disabled = True
        elif raw not in ("", "0", "false", "no", "off"):
            raise ValueError(
                f"{name} must be 1/true/yes/on or 0/false/no/off "
                "(blank or unset also means false)."
            )
    return (
        disabled
        or _cfg_bool("no_embeddings")
        or _cfg_bool("skip_embeddings")
        or _cfg_bool("embeddings_off")
    )


def _is_api_model(model_name: str) -> bool:
    """Check if the model should use the OpenAI-compatible API."""
    if model_name.startswith("openai/") or "text-embedding" in model_name or model_name.startswith("text-embedding"):
        return True
    # Custom endpoint: if the embedding API URL is set to a non-OpenRouter URL,
    # assume the user has their own API server and any model name should route there.
    # The empty default is deliberate here: with no URL configured the model
    # routes locally, unlike _effective_base_url()'s OpenRouter fallback.
    base_url = _configured_api_url()
    if base_url and not _is_openrouter_url(base_url):
        return True
    # Explicit opt-in for non-OpenAI embedding models hosted on OpenRouter
    # (qwen/qwen3-embedding-*, baai/bge-*, jina-embeddings-*, nvidia/*-embed-*, etc.).
    # Distinct from the substring/prefix checks above because the default fastembed
    # model id (BAAI/bge-small-en-v1.5) shares the same vendor-prefix shape as those
    # OpenRouter models — pure name-pattern matching would silently break fastembed
    # users that also have OPENROUTER_API_KEY set for chat. Requiring an explicit
    # env flag keeps local-first behavior the default while giving a clean opt-in
    # for OpenRouter-hosted embedding models.
    if _cfg_bool("embeddings_via_api") or os.environ.get(
        "MNEMOSYNE_EMBEDDINGS_VIA_API", ""
    ).strip().lower() in ("1", "true", "yes", "on"):
        return True
    return False


def _get_embedding_dim(model_name: str) -> int:
    """Return the embedding dimension for a given model.

    Resolution order: an explicit MNEMOSYNE_EMBEDDING_DIM wins (and must be a
    valid integer); otherwise a known model resolves via the table below; an
    unknown model with no explicit dimension raises ValueError rather than
    silently assuming 384 -- a vec0 table is dimensioned at creation, so a wrong
    guess bakes the wrong dimension into a fresh database and corrupts vector
    search. Embeddings-disabled invocations keep the 384 fallback (the dimension
    is unused there).
    """
    dims = {
        # --- English BGE ---
        "BAAI/bge-small-en-v1.5": 384,
        "BAAI/bge-base-en-v1.5": 768,
        "BAAI/bge-large-en-v1.5": 1024,
        # --- Chinese BGE ---
        "BAAI/bge-small-zh-v1.5": 512,
        "BAAI/bge-base-zh-v1.5": 768,
        "BAAI/bge-large-zh-v1.5": 1024,
        # --- Multilingual E5 ---
        "intfloat/multilingual-e5-small": 384,
        "intfloat/multilingual-e5-base": 768,
        "intfloat/multilingual-e5-large": 1024,
        # --- SentenceTransformers multilingual / local fastembed ---
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2": 384,
        "sentence-transformers/all-MiniLM-L6-v2": 384,
        "sentence-transformers/paraphrase-multilingual-mpnet-base-v2": 768,
        # --- Multilingual BGE ---
        "BAAI/bge-m3": 1024,            # M3: multilingual (100+ langs), 1024-dim
        "bge-m3": 1024,                 # Common remote/API alias
        "BAAI/bge-multilingual-gemma2": 3584,
        # --- OpenAI ---
        "openai/text-embedding-3-small": 1536,
        "openai/text-embedding-3-large": 3072,
        "text-embedding-3-small": 1536,
        "text-embedding-3-large": 3072,
        # --- Jina ---
        "jina-embeddings-v4": 2048,
        "jina-embeddings-v5-omni-nano": 768,
        "jina-embeddings-v5-omni-small": 1024,
        # Jina v2 base family (bilingual/monolingual, all 768-dim). Without these
        # entries these popular models silently fall back to 384 below, which
        # mismatches their true 768-dim output and corrupts vector search.
        "jinaai/jina-embeddings-v2-base-es": 768,
        "jinaai/jina-embeddings-v2-base-en": 768,
        "jinaai/jina-embeddings-v2-base-de": 768,
        "jinaai/jina-embeddings-v2-base-zh": 768,
        "jinaai/jina-embeddings-v2-base-code": 768,
    }
    # Explicit config override wins over env and the model table. The
    # auto-seeded 384 is the default, not an explicit override for a model
    # that declares another dimension.
    configured_dim = _cfg("embedding_dim")
    if isinstance(configured_dim, str):
        # A blank value (spaces/tab, routine in Compose and CI matrices) means
        # unset here too, whether it arrived from config.yaml or from the env
        # fallback that peek() applies.
        configured_dim = configured_dim.strip()
    if configured_dim not in (None, ""):
        try:
            value = int(configured_dim)
        except (TypeError, ValueError):
            raise ValueError(
                f"embedding_dim={configured_dim!r} in config.yaml is not a valid integer"
            ) from None
        if value <= 0:
            raise ValueError(
                f"embedding_dim={value} in config.yaml must be a positive integer"
            )
        # The auto-seeded 384 is the default. Ignore it whenever the model is
        # not the default model, so the model table (or an env override) decides.
        if not (value == 384 and model_name != _DEFAULT_MODEL_NAME):
            return value
    # Explicit override wins. An explicit-but-invalid value is a configuration
    # error -- raise rather than silently fall through to a guess. A set-but-
    # empty value (routine in Docker Compose / .env / CI matrices) is normalized
    # to unset so it does not raise for a known model or with embeddings off.
    env_dim = os.environ.get("MNEMOSYNE_EMBEDDING_DIM")
    if env_dim is not None and env_dim.strip():
        try:
            value = int(env_dim)
        except ValueError:
            raise ValueError(
                f"MNEMOSYNE_EMBEDDING_DIM={env_dim!r} is not a valid integer; "
                f"set it to the embedding model's output dimension."
            ) from None
        if value <= 0:
            raise ValueError(
                f"MNEMOSYNE_EMBEDDING_DIM={value} must be a positive integer; "
                f"vector dimensions are >= 1."
            )
        return value
    if model_name in dims:
        return dims[model_name]
    # Unknown model with no explicit dimension. Silently assuming 384 (bge-small's
    # dimension) bakes the wrong dimension into a fresh vec0 table and corrupts
    # every insert/recall when the model's true dimension differs -- the root
    # cause behind the recurring per-model additions to this table. Refuse to
    # guess and point at the override.
    if _is_disabled():
        # Embeddings turned off (CI / opt-out): the dimension is unused, so keep
        # the 384 fallback rather than failing an unused code path.
        return 384
    raise ValueError(
        f"Unknown embedding model {model_name!r}: not in the built-in dimension "
        f"table and MNEMOSYNE_EMBEDDING_DIM is unset. A vec0 table is dimensioned "
        f"at creation, so silently assuming 384 would bake in the wrong dimension "
        f"and corrupt vector search. Set MNEMOSYNE_EMBEDDING_DIM=<N> to the "
        f"model's output dimension (e.g. 1024 for mxbai-embed-large), or add the "
        f"model to the table in _get_embedding_dim()."
    )


def _embedding_threads() -> int:
    """Return the thread count for the onnxruntime embedding model.

    Defaults to os.cpu_count() or 4.  Explicitly passing a thread count
    prevents onnxruntime from calling pthread_setaffinity_np(), which
    fails with EINVAL in unprivileged LXC containers (#453).
    The MNEMOSYNE_EMBEDDING_THREADS env var overrides the default.
    """
    try:
        from_env = os.environ.get("MNEMOSYNE_EMBEDDING_THREADS")
        if from_env is not None:
            return int(from_env)
    except (ValueError, TypeError):
        pass
    return max(int(os.cpu_count() or 4), 1)


def _get_model():
    """Lazy-load the embedding model (local fastembed).

    Honors MNEMOSYNE_NO_EMBEDDINGS / MNEMOSYNE_SKIP_EMBEDDINGS to short-
    circuit the model download. Retries on 429 Too Many Requests from
    Hugging Face with exponential backoff so a single rate-limit hiccup
    does not cascade into test failures.
    """
    global _embedding_model, _MODEL_INIT_FAILURE
    if _is_disabled():
        return None
    if _is_api_model(_DEFAULT_MODEL):
        return "api"  # Sentinel for API mode
    if not _is_fastembed_available():
        return None
    if _embedding_model is None:
        # Double-checked lazy init: one model instance. A failed load is
        # recorded so every queued caller shares the failure for a short
        # cooldown instead of re-running the attempt loop one by one.
        with _MODEL_INIT_LOCK:
            if _embedding_model is not None:
                return _embedding_model
            if _MODEL_INIT_FAILURE is not None:
                failed_at, failure = _MODEL_INIT_FAILURE
                if time.monotonic() - failed_at < _MODEL_INIT_FAILURE_COOLDOWN:
                    raise RuntimeError(
                        f"Embedding model {_DEFAULT_MODEL} failed to load "
                        f"{time.monotonic() - failed_at:.1f}s ago "
                        f"(cooldown active): {failure}"
                    ) from failure
                _MODEL_INIT_FAILURE = None
            os.makedirs(_FASTEMBED_CACHE_DIR, exist_ok=True)
            last_err: Optional[Exception] = None
            for attempt in range(3):
                try:
                    _embedding_model = TextEmbedding(
                        model_name=_DEFAULT_MODEL,
                        cache_dir=_FASTEMBED_CACHE_DIR,
                        threads=_embedding_threads(),
                    )
                    _MODEL_INIT_FAILURE = None
                    return _embedding_model
                except Exception as exc:  # noqa: BLE001
                    last_err = exc
                    if _is_rate_limit_error(exc):
                        time.sleep(min(2 ** attempt, 8))
                        continue
                    break
            _MODEL_INIT_FAILURE = (time.monotonic(), last_err)
            raise RuntimeError(
                f"Failed to load embedding model {_DEFAULT_MODEL}: {last_err}"
            )
    return _embedding_model


def _is_rate_limit_error(exc: BaseException) -> bool:
    """True for transient rate-limit / 429 errors that should be retried.

    Substring matching on "rate" alone is too aggressive — a message like
    "rate limit detection failed" would falsely match. We require either
    the explicit HTTP 429 status, or a phrase that names the rate limit
    pattern in full.
    """
    msg = str(exc).lower()
    if "429" in msg or "too many requests" in msg:
        return True
    if "rate limit" in msg or "rate-limit" in msg:
        return True
    return False


def _safe_api_endpoint(url: str) -> str:
    """Return a credential-free API endpoint suitable for logs."""
    try:
        parsed = urllib.parse.urlsplit(url)
        if not parsed.hostname:
            return "<invalid-url>"
        host = parsed.hostname
        if ":" in host:
            host = f"[{host}]"
        try:
            port = parsed.port
        except ValueError:
            port = None
        authority = f"{host}:{port}" if port is not None else host
        return urllib.parse.urlunsplit((parsed.scheme, authority, parsed.path, "", ""))
    except ValueError:
        return "<invalid-url>"


class EmbeddingPolicyError(ValueError):
    """A configuration/transport-policy refusal (credentialed cleartext
    endpoint, credentialed redirect). Raised OUTSIDE the retry-and-degrade
    machinery. Broad except blocks up the stack (beam et al.) degrade any
    embedding failure to keyword-only recall, so the announcement is bound
    to the single raise funnel (_raise_policy_refusal) instead of relying
    on every raise site remembering it, and on this class staying free of
    construction side effects (subprocess tests and out-of-tree code
    construct it for classification): one ERROR-level log per refusal kind
    per process, making the degraded mode operator-visible instead of
    silent. The security goal (no request sent) is unaffected."""

    def __init__(self, message: str, refusal_key: str = "policy") -> None:
        super().__init__(message)
        self.refusal_key = refusal_key


# The private name shipped in released tags (v0.7.1+); out-of-tree code that
# classified this failure via `except embeddings._EmbeddingPolicyError:`
# would otherwise crash on the attribute lookup at except-evaluation time.
_EmbeddingPolicyError = EmbeddingPolicyError

_ANNOUNCED_POLICY_REFUSALS: set[str] = set()
# A single (refusal_key, message) tuple, or None: one atomic reference
# assignment per writer, so concurrent embed threads can never expose a
# torn key/message pair to the status surfaces.
_LAST_POLICY_REFUSAL = None
_ANNOUNCE_LOCK = threading.RLock()


def _announce_policy_refusal(refusal_key: str, message: str) -> None:
    # Keyed on the refusal KIND, not the message: redirect targets can vary
    # per response, and keying on the full text would both flood the log and
    # grow the set without bound. logger.error alone is the announcement:
    # unconfigured processes still print WARNING+ records to stderr via
    # logging's last-resort handler, so a bare print would only duplicate
    # the text wherever a stderr handler exists, and a sys.stderr=None
    # interpreter would push it to stdout, corrupting an MCP stdio session.
    # Emission is guarded so no logging problem can take down the refusal.
    with _ANNOUNCE_LOCK:
        if refusal_key in _ANNOUNCED_POLICY_REFUSALS:
            return
        _ANNOUNCED_POLICY_REFUSALS.add(refusal_key)
        banner = (
            "Embedding transport policy refusal: vector recall is degraded to "
            f"keyword-only until this is fixed. {message}"
        )
    # The kind is claimed inside the lock, so concurrent refusals still
    # announce exactly once; the emit stays outside so a slow or blocked
    # logging handler cannot serialize embedding threads or status readers.
    # A failed emit releases the claim instead of consuming it: the next
    # refusal of this kind retries the announcement instead of staying
    # silent for the process lifetime.
    try:
        logger.error("%s", banner)
    except Exception:
        with _ANNOUNCE_LOCK:
            _ANNOUNCED_POLICY_REFUSALS.discard(refusal_key)
        return


def _raise_policy_refusal(refusal_key: str, message: str) -> NoReturn:
    """The single raise funnel for transport-policy refusals: records the
    refusal for the status surfaces, announces it once per kind, then raises
    EmbeddingPolicyError."""
    global _LAST_POLICY_REFUSAL
    _LAST_POLICY_REFUSAL = (refusal_key, message)
    _announce_policy_refusal(refusal_key, message)
    raise EmbeddingPolicyError(message, refusal_key=refusal_key)


def _effective_base_url() -> str:
    return _configured_api_url() or "https://openrouter.ai/api/v1"


def _cleartext_refusal_message(base_url: str) -> str:
    return (
        f"Refusing to send embedding credentials over non-HTTPS endpoint "
        f"{_safe_api_endpoint(base_url)}: point MNEMOSYNE_EMBEDDING_API_URL at an https:// "
        "URL, or unset MNEMOSYNE_EMBEDDING_API_KEY / OPENAI_API_KEY to "
        "embed without credentials (for example a local endpoint that "
        "needs no key)."
    )


def _cleartext_refusal_applies(base_url: str) -> bool:
    """The same gate _embed_api enforces, extracted so the status surfaces
    and the live policy cannot drift."""
    return bool(_OPENAI_API_KEY) and not base_url.startswith("https://")


def _static_cleartext_refusal():
    """The refusal derivable from configuration alone, no embed call, so
    processes that never embed (mnemosyne doctor, diagnose) still report
    it instead of claiming full availability."""
    if _is_disabled() or not _is_api_model(_DEFAULT_MODEL):
        return None
    base_url = _effective_base_url()
    if _cleartext_refusal_applies(base_url):
        return _cleartext_refusal_message(base_url)
    return None


def policy_refusal_message():
    """The active transport-policy refusal, None when healthy. The live
    cleartext gate wins, so a mid-process configuration fix stops being
    reported even with a warm query-vector cache; a credentialed-redirect
    refusal has no static signal and reports the last one raised in this
    process (cleared again by a successful API embed), so it is visible to
    the serving process's own status surfaces, not to a fresh doctor.
    With embeddings disabled entirely there is no active embedding route,
    so no refusal is reported. Never raises: a malformed configuration
    flag degrades to no report instead of taking down a status read. Lets
    status surfaces report the degraded mode."""
    try:
        if _is_disabled():
            return None
        static = _static_cleartext_refusal()
        if static is not None:
            return static
        # A redirect refusal has no static signal; report it only while the
        # API path is still the active model route, so an operator who fixed
        # the misconfiguration by switching to the local model (or disabling
        # embeddings) stops seeing it. One snapshot of the tuple: a
        # concurrent validated embed clears it between separate reads.
        last = _LAST_POLICY_REFUSAL
        if last is not None and last[0] == "credentialed-redirect" and _is_api_model(_DEFAULT_MODEL):
            return last[1]
    except Exception:
        return None
    return None


class _CredentialedNoRedirect(urllib.request.HTTPRedirectHandler):
    """Refuse redirects for key-bearing embedding requests.

    urllib forwards the original request headers, Authorization included,
    verbatim to the redirect target (verified against a local 302 hop), so a
    credentialed request must never follow one: the target can be a cleartext
    http:// URL or an unrelated https:// authority, and either leaks the
    credential. Fail loud and let the operator point the env var at the final
    endpoint URL instead."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _raise_policy_refusal(
            "credentialed-redirect",
            f"Refusing to follow redirect to {_safe_api_endpoint(newurl)} for a credentialed "
            "embedding request: urllib would forward Authorization to the "
            "redirect target. Point MNEMOSYNE_EMBEDDING_API_URL at the "
            "final endpoint URL.",
        )


def _env_cap(name: str) -> int:
    """An optional integer cap read at call time; unset, blank, 0, negative or
    invalid (warned) all mean disabled."""
    raw = os.environ.get(name, "").strip()
    if not raw:
        return 0
    try:
        return int(raw)
    except ValueError:
        logger.warning("invalid %s=%r; embedding cap disabled", name, raw)
        return 0


def _embedding_max_chars() -> int:
    """Resolve the optional per-input character cap at call time (default:
    disabled). Applies to both API and local embedding inputs; 0 or negative
    disables the cap."""
    return _env_cap("MNEMOSYNE_EMBEDDING_MAX_CHARS")


def _embedding_max_bytes() -> int:
    """Optional per-input UTF-8 byte cap (MNEMOSYNE_EMBEDDING_MAX_BYTES,
    default disabled). Characters are not a token budget: some scripts
    tokenize to several tokens per character, while UTF-8 bytes bound tokens
    from above for byte-level BPE tokenizers."""
    return _env_cap("MNEMOSYNE_EMBEDDING_MAX_BYTES")


_CAP_SNAPSHOT: ContextVar[Optional[tuple]] = ContextVar("embedding_cap_snapshot", default=None)


def _embedding_caps() -> tuple:
    """Both caps, pinned during an enhanced recall or read from current config."""
    snapshot = _CAP_SNAPSHOT.get()
    if snapshot is not None:
        return snapshot
    return (_embedding_max_chars(), _embedding_max_bytes())


@contextmanager
def _embedding_cap_snapshot():
    """Keep cache identity and embedding inputs on one policy for this call.

    Context-local state keeps overlapping recalls independent; reset on every
    exit so later calls observe configuration changes, including after errors.
    """
    token = _CAP_SNAPSHOT.set(_embedding_caps())
    try:
        yield
    finally:
        _CAP_SNAPSHOT.reset(token)


def _cap_for_api(texts: List[str], caps: Optional[tuple] = None) -> List[str]:
    """Cap each text before an API or local embedding call when MNEMOSYNE_EMBEDDING_MAX_CHARS
    and/or MNEMOSYNE_EMBEDDING_MAX_BYTES is set. Off by default: characters
    are not a token budget, and silent head-truncation can drop retrieval
    content on endpoints that accept the full text. When enabled, every
    truncation is logged."""
    limit, byte_limit = _embedding_caps() if caps is None else caps
    if limit <= 0 and byte_limit <= 0:
        return texts
    capped: List[str] = []
    for text in texts:
        if 0 < limit < len(text):
            logger.warning(
                "embedding input truncated: %d -> %d chars (model=%s, cap=MNEMOSYNE_EMBEDDING_MAX_CHARS)",
                len(text),
                limit,
                _DEFAULT_MODEL,
            )
            text = text[:limit]
        if byte_limit > 0:
            original = text
            # lone surrogates have no UTF-8 form: with the cap enabled they are
            # dropped from every input, below the cap too, so the contract does
            # not depend on whether the cut branch runs
            raw = text.encode("utf-8", "ignore")
            text = raw.decode("utf-8")
            if not raw and original:
                # nothing but lone surrogates: fail loud instead of sending ""
                raise _EmbeddingPolicyError(
                    "an embedding input has no UTF-8-encodable character "
                    "(only lone surrogates) after MNEMOSYNE_EMBEDDING_MAX_BYTES normalization"
                )
            if len(raw) > byte_limit:
                # a cut inside a multi-byte character drops that character, never emits half of it
                text = raw[:byte_limit].decode("utf-8", "ignore")
                logger.warning(
                    "embedding input truncated: %d -> %d bytes (model=%s, cap=MNEMOSYNE_EMBEDDING_MAX_BYTES=%d)",
                    len(raw),
                    len(text.encode("utf-8")),
                    _DEFAULT_MODEL,
                    byte_limit,
                )
                if not text and original:
                    # Fail loud before any request: an input the cap would
                    # reduce to nothing would otherwise be sent as "".
                    raise _EmbeddingPolicyError(
                        f"MNEMOSYNE_EMBEDDING_MAX_BYTES={byte_limit} is smaller than the "
                        f"first character of an embedding input "
                        f"({len(raw.decode('utf-8', 'ignore')[:1].encode('utf-8'))} UTF-8 bytes); "
                        "raise the cap or unset it"
                    )
        capped.append(text)
    return capped


def _is_openrouter_url(base_url: str) -> bool:
    """Whether the embedding endpoint is OpenRouter proper (hostname-based).

    Substring matching misclassifies custom endpoints whose URL merely
    contains ``openrouter.ai`` in the path or query, blocking them from the
    keyless custom-endpoint path. Match the resolved hostname instead.
    Malformed URLs (e.g. ``http://[``) raise ``ValueError`` from
    ``urlsplit``; treat those as non-OpenRouter so the request still reaches
    the API path and fails loud with the redacted ``RuntimeError``.
    """
    try:
        hostname = urllib.parse.urlsplit(base_url).hostname or ""
    except ValueError:
        return False
    return hostname == "openrouter.ai" or hostname.endswith(".openrouter.ai")


def _ensure_api_vectors(result: Optional[np.ndarray], base_url: str, expected: int) -> np.ndarray:
    """Validate that the API embedding result matches the request contract.

    ``embed()`` / ``embed_query()`` must fail loud here: a bare ``None`` is
    indistinguishable from "embeddings unavailable", so callers (e.g.
    ``BeamMemory.remember``) would silently skip vector storage without
    their ``except Exception`` warning ever firing. The result must be a
    rank-two array with exactly ``expected`` non-empty vectors (one per
    requested input), so partial, malformed or rank-invalid responses fail
    here too instead of being silently consumed. The message carries only
    the redacted endpoint and model name -- never the input text or any
    credential.
    """
    if result is None:
        if _is_openrouter_url(base_url) and not _OPENAI_API_KEY:
            hint = (
                "no API key is configured; set MNEMOSYNE_EMBEDDING_API_KEY "
                "or OPENAI_API_KEY"
            )
        else:
            hint = (
                "the endpoint failed or returned no vectors; the warning "
                "logs above give the HTTP/network reason"
            )
        raise RuntimeError(
            f"Embedding API returned no vectors (endpoint={_safe_api_endpoint(base_url)}, "
            f"model={_DEFAULT_MODEL}): {hint}."
        )
    if result.size == 0:
        raise RuntimeError(
            f"Embedding API returned an empty vector result "
            f"(endpoint={_safe_api_endpoint(base_url)}, model={_DEFAULT_MODEL}); "
            f"the endpoint may not support embeddings for the given input."
        )
    if result.ndim != 2:
        raise RuntimeError(
            f"Embedding API returned an unexpected rank-{result.ndim} result "
            f"(endpoint={_safe_api_endpoint(base_url)}, model={_DEFAULT_MODEL}); "
            f"expected a rank-2 array with one vector per input."
        )
    if len(result) != expected:
        raise RuntimeError(
            f"Embedding API returned {len(result)} vector(s) for {expected} input(s) "
            f"(endpoint={_safe_api_endpoint(base_url)}, model={_DEFAULT_MODEL}); "
            f"the endpoint may be returning a partial or misaligned response."
        )
    if not np.isfinite(result).all():
        raise RuntimeError(
            f"Embedding API returned non-finite values (NaN or inf) "
            f"(endpoint={_safe_api_endpoint(base_url)}, model={_DEFAULT_MODEL}); "
            "the result is not a valid embedding vector."
        )
    # A fully validated embed proves the configuration healthy: clear any
    # stale refusal only here, after validation, so a garbage 200 response
    # cannot clear it while recall still degrades.
    global _LAST_POLICY_REFUSAL
    _LAST_POLICY_REFUSAL = None
    return result


def _embed_api(texts: List[str], base_url: Optional[str] = None) -> Optional[np.ndarray]:
    """Embed texts via OpenAI-compatible API (OpenRouter or custom endpoint)."""
    global _API_CALL_COUNT
    # Require API key for OpenRouter; custom endpoints may not need one.
    base_url = base_url or _effective_base_url()
    is_custom = not _is_openrouter_url(base_url)
    if not is_custom and not _OPENAI_API_KEY:
        logger.warning(
            "embedding API: no API key set for OpenRouter endpoint %s, returning None vectors",
            _safe_api_endpoint(base_url),
        )
        return None
    if _cleartext_refusal_applies(base_url):
        # Fail loud before any request: sending Authorization (and the text
        # being embedded) over cleartext http:// leaks both on the wire.
        _raise_policy_refusal(
            "credentialed-cleartext",
            _cleartext_refusal_message(base_url),
        )

    if not _ensure_api_numpy():
        raise RuntimeError(_API_NUMPY_ERROR)

    # Append /embeddings to the path, preserving any query string. A naive
    # string append would push the route into the query value (e.g.
    # "?upstream=openrouter.ai/embeddings") and silently target the wrong
    # endpoint. Malformed URLs keep the old behavior: the request still fails
    # and degrades to None so _ensure_api_vectors raises the redacted error.
    try:
        parsed = urllib.parse.urlsplit(base_url)
        path = parsed.path.rstrip("/") + "/embeddings"
        url = urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, path, parsed.query, ""))
    except ValueError:
        url = f"{base_url.rstrip('/')}/embeddings"
    payload = json.dumps({
        "model": _DEFAULT_MODEL,
        "input": _cap_for_api(texts),
    }).encode()

    headers = {
        "Content-Type": "application/json",
        "HTTP-Referer": "https://mnemosyne.site",
        "X-Title": "Mnemosyne Embedding",
        "User-Agent": application_user_agent(),
    }
    if _OPENAI_API_KEY:
        headers["Authorization"] = f"Bearer {_OPENAI_API_KEY}"

    def retry_delay(attempt: int) -> float:
        return 0.5 * (2 ** attempt) + random.uniform(0, 0.5)

    for attempt in range(3):
        try:
            req = urllib.request.Request(url, data=payload, headers=headers)
            ctx = ssl.create_default_context()
            # Support custom CA bundles (NixOS, enterprise proxies, etc.)
            # SSL_CERT_FILE takes priority, then REQUESTS_CA_BUNDLE.
            cert_file = os.environ.get("SSL_CERT_FILE") or os.environ.get("REQUESTS_CA_BUNDLE")
            if cert_file:
                ctx.load_verify_locations(cert_file)
            if _OPENAI_API_KEY:
                # Credentialed: refuse redirects (Authorization would be
                # forwarded to the target); uncredentialed requests keep
                # the default redirect behavior.
                opener = urllib.request.build_opener(
                    _CredentialedNoRedirect,
                    urllib.request.HTTPSHandler(context=ctx),
                )
                resp_ctx = opener.open(req, timeout=30)
            else:
                resp_ctx = urllib.request.urlopen(req, timeout=30, context=ctx)
            with resp_ctx as resp:
                data = json.loads(resp.read())
            embeddings = [item["embedding"] for item in data["data"]]
            _API_CALL_COUNT += 1
            return np.array(embeddings, dtype=np.float32)
        except EmbeddingPolicyError:
            # Policy refusals (credentialed redirect) propagate; the generic
            # handler below would otherwise degrade them to keyword-only.
            raise
        except urllib.error.HTTPError as exc:
            # Retry rate limits and transient server failures, but surface
            # permanent client/authentication failures to callers as the
            # existing None degradation path.
            if exc.code == 429 or 500 <= exc.code < 600:
                if attempt < 2:
                    time.sleep(retry_delay(attempt))
                    continue
            logger.warning(
                "embedding API request failed: endpoint=%s status=%s",
                _safe_api_endpoint(url),
                exc.code,
            )
            return None
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
            # Network failures are transient often enough to warrant the same
            # bounded retry policy as HTTP 5xx responses.
            if attempt < 2:
                time.sleep(retry_delay(attempt))
                continue
            logger.warning(
                "embedding API request failed: endpoint=%s error=%s",
                _safe_api_endpoint(url),
                type(exc).__name__,
            )
            return None
        except Exception as exc:
            # Preserve compatibility with mocked/custom transports that expose
            # rate-limit failures only through their message text.
            message = str(exc).lower()
            if ("429" in message or "too many requests" in message
                    or "rate limit" in message or "rate-limit" in message):
                if attempt < 2:
                    time.sleep(retry_delay(attempt))
                    continue
            logger.warning(
                "embedding API call failed: endpoint=%s error=%s",
                _safe_api_endpoint(url),
                type(exc).__name__,
            )
            return None

    return None


def available() -> bool:
    """Check if dense retrieval is available."""
    if _is_disabled():
        return False
    if _is_api_model(_DEFAULT_MODEL):
        # Custom endpoints (non-OpenRouter) may not require an API key
        base_url = _configured_api_url()
        if base_url and not _is_openrouter_url(base_url):
            return _ensure_api_numpy()
        return bool(_OPENAI_API_KEY) and _ensure_api_numpy()
    return _is_fastembed_available()


def available_api() -> bool:
    """Check if API-based embeddings are available."""
    return bool(_OPENAI_API_KEY)


# (2) embed_query: apply query prefix verbatim, then delegate to a cached inner
#     function keyed on the PREFIXED text. Keying on prefixed text (rather than raw)
#     prevents stale vectors if the prefix env var changes within a process.
def embed_query(text: str) -> Optional[np.ndarray]:
    """Encode a single query text into a dense vector."""
    # Check outside the cached function: a warm hit must not bypass opt-out.
    if _is_disabled():
        return None
    if not text:
        return None
    # The effective caps are part of the key: embedding calls read MNEMOSYNE_EMBEDDING_MAX_CHARS / _BYTES at call time, so a
    # vector embedded under one cap must not be served after the cap changes (review #1052).
    # The backend is part of the key too: embeddings_via_api or the API URL can change at runtime,
    # and a cached local vector must not be compared against API document vectors.
    api_url = _effective_base_url() if _is_api_model(_DEFAULT_MODEL) else None
    if api_url is None:
        # Direct callers never touch available(), so retry the dense-stack
        # import here. If it still cannot be imported, return WITHOUT consulting
        # (or populating) the cache: memoising a failure is what let a stale
        # None outlive recovery. A successful bind also drops any entry cached
        # by an older revision (see _ensure_fastembed).
        if not _is_fastembed_available():
            return None
    try:
        return _embed_query_cached(_get_prefix("query") + text, _embedding_caps(), api_url)
    except _ConfigChangedDuringQuery:
        return None


class _ConfigChangedDuringQuery(Exception):
    """Raised inside the cached function so lru_cache stores nothing for this call."""


@lru_cache(maxsize=512)
def _embed_query_cached(
    prefixed: str, _caps: tuple = (0, 0), api_url: Optional[str] = None
) -> Optional[np.ndarray]:
    if api_url is not None:
        result = _embed_api([prefixed], api_url)
        _ensure_api_vectors(result, api_url, 1)
        return result[0]

    model = _get_model()
    # The key was chosen for the local backend, but the loader answers for the config as
    # it is now. If that moved to the API or to opt-out in between, this call has no local
    # vector, and caching None would keep serving it after the config moves back. The
    # import-recovery preflight in embed_query handles missing local dependencies;
    # a successful later bind clears old cached failures. Asking _is_disabled()
    # again here would race the same way.
    if model == "api" or (model is None and _is_fastembed_available()):
        raise _ConfigChangedDuringQuery
    if model is None:
        return None
    with _EMBED_LOCK:
        vectors = list(model.embed(_cap_for_api([prefixed], _caps)))
    if not vectors:
        return None
    return vectors[0].astype(np.float32)


# (3) embed: apply DOC prefix to every text. Removed the single-text delegation to
#     embed_query — that path stamped the query prefix onto stored documents.
def embed(texts: List[str]) -> Optional[np.ndarray]:
    """Encode texts (documents) into dense vectors."""
    if _is_disabled():
        return None
    if not texts:
        return None
    doc_prefix = _get_prefix("doc")
    prefixed = [doc_prefix + t for t in texts]

    if _is_api_model(_DEFAULT_MODEL):
        result = _embed_api(prefixed)
        return _ensure_api_vectors(result, _effective_base_url(), len(prefixed))

    model = _get_model()
    if model is None or model == "api":
        return None
    with _EMBED_LOCK:
        vectors = list(model.embed(_cap_for_api(prefixed)))
    return np.stack(vectors).astype(np.float32)


def serialize(vec: np.ndarray) -> str:
    """Serialize embedding to JSON string."""
    return json.dumps(vec.tolist())


# Export dimension for other modules
EMBEDDING_DIM = _get_embedding_dim(_DEFAULT_MODEL)
_DEFAULT_MODEL = _DEFAULT_MODEL  # Re-export for beam.py


# Configuration diagnostics are independent of the unavailable-engine warning.
# Report import-time settings as loaded, not as though a later env edit reloaded them.
_RUNTIME_CONFIGURATION_ANNOUNCED = False
_RUNTIME_CONFIGURATION_LOCK = threading.Lock()
try:
    from mnemosyne.core.config import _default_config_path
    _CONFIG_FILE_PRESENT_AT_IMPORT = _default_config_path().is_file()
    _CONFIG_FILE_AT_IMPORT = (
        "MNEMOSYNE_DATA_DIR/config.yaml" if os.environ.get("MNEMOSYNE_DATA_DIR")
        else "HERMES_HOME/mnemosyne/config.yaml" if os.environ.get("HERMES_HOME")
        else "~/.hermes/mnemosyne/config.yaml"
    )
except Exception:
    _CONFIG_FILE_PRESENT_AT_IMPORT = None
    _CONFIG_FILE_AT_IMPORT = "unknown"


def _safe_api_origin(url: str) -> str:
    """Log only an endpoint's origin, never userinfo, path, query or fragment."""
    try:
        parsed = urllib.parse.urlsplit(url)
        if not parsed.hostname or parsed.scheme not in ("http", "https"):
            return "<invalid-url>"
        host = parsed.hostname
        if ":" in host:
            host = f"[{host}]"
        port = parsed.port
        authority = f"{host}:{port}" if port is not None else host
        return urllib.parse.urlunsplit((parsed.scheme, authority, "", "", ""))
    except ValueError:
        return "<invalid-url>"


def announce_runtime_configuration() -> None:
    """Describe loaded embedding settings once, without testing backend health.

    Model, dimension, credentials and the config-file locator are import-time
    observations. Backend routing and endpoint resolution remain call-time.
    File presence does not identify which individual values were explicitly
    configured or seeded. INFO logging never changes transport or precedence.
    """
    global _RUNTIME_CONFIGURATION_ANNOUNCED
    if not logger.isEnabledFor(logging.INFO):
        return
    with _RUNTIME_CONFIGURATION_LOCK:
        if _RUNTIME_CONFIGURATION_ANNOUNCED:
            return
        _RUNTIME_CONFIGURATION_ANNOUNCED = True
    try:
        backend = "disabled" if _is_disabled() else (
            "api" if _is_api_model(_DEFAULT_MODEL) else "local"
        )
        endpoint = _safe_api_origin(_effective_base_url()) if backend == "api" else "none"
        model = str(_DEFAULT_MODEL).replace("\r", " ").replace("\n", " ")[:192]
        logger.info(
            "Embedding runtime configuration: backend=%s model=%s dimension=%s "
            "endpoint=%s credentials_present=%s "
            "config_file_at_import=%s config_file_present_at_import=%s "
            "model_dim_credentials=import-time endpoint_resolution=call-time; "
            "configuration only, not a backend health check",
            backend, model, EMBEDDING_DIM, endpoint, bool(_OPENAI_API_KEY),
            _CONFIG_FILE_AT_IMPORT, _CONFIG_FILE_PRESENT_AT_IMPORT,
        )
    except Exception:
        with _RUNTIME_CONFIGURATION_LOCK:
            _RUNTIME_CONFIGURATION_ANNOUNCED = False

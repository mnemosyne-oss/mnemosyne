"""
Mnemosyne Local LLM Consolidation
=================================
Lightweight on-device summarization for the sleep/consolidation cycle.
Uses llama-cpp-python (ARM64 + x86_64 native) with ctransformers fallback.
Falls back to aaak encoding if the model is unavailable or inference fails.

Model cache: ~/.hermes/mnemosyne/models/
Default model: openbmb/MiniCPM5-1B-GGUF (Q4_K_M, ~656MB)
"""

import hashlib
import logging
import os
import sys
import threading
import re
from pathlib import Path
from typing import List, Optional, Tuple

from mnemosyne.core.config import peek, peek_bool, peek_yaml_values, resolve_llm_enabled
from mnemosyne.core.user_agent import application_user_agent

# --- Config ------------------------------------------------------------------
# The shipped artifact, in one place: the size notice below has to recognise it
# however it was selected.
_SHIPPED_MODEL = ("openbmb/MiniCPM5-1B-GGUF", "MiniCPM5-1B-Q4_K_M.gguf")
DEFAULT_MODEL_REPO, DEFAULT_MODEL_FILE = _SHIPPED_MODEL
MODEL_CACHE_DIR = Path.home() / ".hermes" / "mnemosyne" / "models"

logger = logging.getLogger(__name__)

LLM_ENABLED = resolve_llm_enabled()
LLM_MAX_TOKENS=int(os.environ.get("MNEMOSYNE_LLM_MAX_TOKENS", "2048") or "2048")
LLM_N_THREADS = int(os.environ.get("MNEMOSYNE_LLM_N_THREADS", "4"))
LLM_N_CTX = int(os.environ.get("MNEMOSYNE_LLM_N_CTX", "2048"))

# Model selection is resolved per call, not captured here, so REPO and FILE set
# after import still apply. See _resolve_model_selection().

# Override the cache location via env. Environment-only and read at import,
# unlike the model selection above. Unset or blank keeps the historical path.
#
# `strip()` decides only whether anything was named; the raw value is what
# becomes the path, because a POSIX directory name may legitimately begin or end
# with whitespace and stripping it would silently select a different one.
_env_cache_dir = os.environ.get("MNEMOSYNE_MODEL_CACHE_DIR", "")
# Provenance, not a derived fact: the user may set the variable to exactly the
# default path, so the value alone cannot say whether it was chosen explicitly.
# The error message below reads differently in each case.
MODEL_CACHE_DIR_FROM_ENV = bool(_env_cache_dir.strip())
if MODEL_CACHE_DIR_FROM_ENV:
    MODEL_CACHE_DIR = Path(_env_cache_dir).expanduser()


def _remote_setting(key: str, env_name: str) -> str:
    raw = peek(key, "")
    # Preserve numeric zero without treating False or empty containers as configured values.
    value = str(raw) if raw == 0 and raw is not False else str(raw or "")
    return value if value.strip() else os.environ.get(env_name, "")


# Remote API config
LLM_BASE_URL = _remote_setting("llm_base_url", "MNEMOSYNE_LLM_BASE_URL").strip().rstrip("/")
LLM_API_KEY = _remote_setting("llm_api_key", "MNEMOSYNE_LLM_API_KEY")
LLM_REMOTE_MODEL = _remote_setting("llm_model", "MNEMOSYNE_LLM_MODEL")

# Optional named provider preset. When MNEMOSYNE_LLM_PROVIDER names a known
# preset (see mnemosyne.core.llm_providers), it fills in the OpenAI-compatible
# base URL and a default model for the selected MNEMOSYNE_LLM_REGION. Explicit
# config.yaml or environment base URL / model values always win.
LLM_PROVIDER = os.environ.get("MNEMOSYNE_LLM_PROVIDER", "").strip()
LLM_REGION = os.environ.get("MNEMOSYNE_LLM_REGION", "").strip()
if LLM_PROVIDER:
    from mnemosyne.core.llm_providers import resolve_provider_defaults

    _preset_base_url, _preset_model = resolve_provider_defaults(LLM_PROVIDER, LLM_REGION)
    if not LLM_BASE_URL and _preset_base_url:
        LLM_BASE_URL = _preset_base_url.rstrip("/")
    if not LLM_REMOTE_MODEL and _preset_model:
        LLM_REMOTE_MODEL = _preset_model

LLM_TIMEOUT = float(os.environ.get("MNEMOSYNE_LLM_TIMEOUT", "60"))

# Retryable errors only: 404/400 (model-not-found), 5xx, connection. Not 401/403/429.
LLM_FALLBACK_MODELS = [
    m.strip() for m in os.environ.get("MNEMOSYNE_LLM_FALLBACK_MODELS", "").split(",")
    if m.strip()
]
LLM_FALLBACK_BASE_URL = os.environ.get("MNEMOSYNE_LLM_FALLBACK_BASE_URL", "").rstrip("/") or LLM_BASE_URL
LLM_FALLBACK_API_KEY = os.environ.get("MNEMOSYNE_LLM_FALLBACK_API_KEY", "") or LLM_API_KEY


# Payload keys the extra body may not set. The merge happens last, so without
# this a typo'd key would silently send different messages or a different model
# than every log line and config value says, and the bug report would be
# unreadable. Provider-specific keys, which is what the escape hatch is for,
# are unaffected.
_EXTRA_BODY_RESERVED = ("messages", "model", "stream")


def _parse_extra_body(var: str) -> dict:
    """Read a JSON object from ``var`` for merging into the request payload.

    Carries keys the OpenAI-compatible shape has no name for (a thinking-mode
    toggle, provider routing), one object per endpoint. Unset, blank, invalid
    JSON or a non-object value all mean nothing is merged; a reserved key
    (``messages``, ``model``, ``stream``) is dropped and the rest of the object
    is kept. The rejected cases say so on stderr, since this runs at import
    before logging is configured.
    """
    raw = os.environ.get(var, "").strip()
    if not raw:
        return {}
    import json
    try:
        data = json.loads(raw)
    except ValueError as exc:
        print(f"[mnemosyne] {var} is not valid JSON, ignored: {exc}", file=sys.stderr)
        return {}
    if not isinstance(data, dict):
        print(f"[mnemosyne] {var} must be a JSON object, ignored", file=sys.stderr)
        return {}
    reserved = [k for k in _EXTRA_BODY_RESERVED if k in data]
    if reserved:
        print(
            f"[mnemosyne] {var} may not set {', '.join(reserved)}, "
            "dropped from the request body",
            file=sys.stderr,
        )
        data = {k: v for k, v in data.items() if k not in _EXTRA_BODY_RESERVED}
    return data


LLM_EXTRA_BODY = _parse_extra_body("MNEMOSYNE_LLM_EXTRA_BODY")
LLM_FALLBACK_EXTRA_BODY = _parse_extra_body("MNEMOSYNE_LLM_FALLBACK_EXTRA_BODY")

# Host LLM adapter (Hermes or another agent). Disabled by default to preserve
# existing standalone behavior. When the host opt-in is enabled and a backend
# is registered via mnemosyne.core.llm_backends.set_host_llm_backend(),
# the host backend is consulted before the existing remote/local chain.
# See docs/hermes-llm-integration.md for the full behavior model.
HOST_LLM_ENABLED = peek_bool("host_llm_enabled", False)
HOST_LLM_PROVIDER = os.environ.get("MNEMOSYNE_HOST_LLM_PROVIDER", "").strip() or None
HOST_LLM_MODEL = os.environ.get("MNEMOSYNE_HOST_LLM_MODEL", "").strip() or None
HOST_LLM_TIMEOUT = float(os.environ.get("MNEMOSYNE_HOST_LLM_TIMEOUT", "15"))  # Configurable via env
# Host context window: local-model-calibrated LLM_N_CTX (2048) is too small for
# Codex/GPT-class aux models; use this larger budget when the host is the path.
HOST_LLM_N_CTX = int(os.environ.get("MNEMOSYNE_HOST_LLM_N_CTX", "32000"))

# Optional consolidation prompt override. Supports {source}, {memories}, and
# {memory_count}; unset keeps the historical built-in prompt.
SLEEP_PROMPT = os.environ.get("MNEMOSYNE_SLEEP_PROMPT", "").strip()

# --- Lazy singleton ----------------------------------------------------------
_llm_instance = None
_llm_backend = None  # "llamacpp", "ctransformers", or None
_llm_available = None  # None = not checked yet


def _ensure_sys_path():
    """Ensure /usr/local/lib/python3.11/site-packages is in sys.path
    so ctransformers is discoverable when Hermes runs in a venv."""
    sp = "/usr/local/lib/python3.11/site-packages"
    if sp not in sys.path and os.path.isdir(sp):
        sys.path.append(sp)


def _resolve_model_selection() -> Tuple[str, str]:
    """Return the (repo id, filename) pair to load, resolved on every call.

    FILE names the artifact and REPO names where to fetch it, and either one
    works alone. A blank value counts as unset, matching the cache-dir override.
    """
    repo = (os.environ.get("MNEMOSYNE_LLM_REPO") or "").strip() or DEFAULT_MODEL_REPO
    filename = (
        (os.environ.get("MNEMOSYNE_LLM_FILE") or "").strip() or DEFAULT_MODEL_FILE
    )
    return repo, _checked_cache_filename(filename)


def _checked_cache_filename(filename: str) -> str:
    """Reject a parent-directory component in the selected filename.

    A ``..`` component climbs out of the repository cache root, so one selection
    could reach another repository's cached file, which is the collision this
    change set out to remove. An absolute path is left alone: naming one exact
    file is an explicit operator choice, and REPO does not apply to it.
    """
    if ".." in Path(filename).parts:
        raise ValueError(
            "MNEMOSYNE_LLM_FILE must not contain a parent-directory component, "
            f"got {filename!r}"
        )
    return filename


def _model_cache_root(repo_id: str) -> Path:
    """Return the cache directory that holds this repository's artifacts.

    The shipped repo keeps the historical flat root so existing caches keep
    working. Any other repo is namespaced by a hash, because a filename alone
    does not identify an artifact: two repos can ship the same name.
    """
    if repo_id == _SHIPPED_MODEL[0]:
        return MODEL_CACHE_DIR
    repo_key = hashlib.sha256(repo_id.encode("utf-8")).hexdigest()
    return MODEL_CACHE_DIR / ".repositories" / repo_key


def _model_cache_path(repo_id: str, filename: str) -> Path:
    """Return the full cache path for one (repo id, filename) pair."""
    return _model_cache_root(repo_id) / filename


def _model_path() -> Optional[Path]:
    """Return path to the cached GGUF model file, or None if it is not there."""
    try:
        repo_id, filename = _resolve_model_selection()
    except ValueError as exc:
        # _load_llm() calls this outside its own try, so degrade here and say why
        # rather than let an invalid selection escape to the caller.
        logger.warning("%s", exc)
        return None
    candidate = _model_cache_path(repo_id, filename)
    return candidate if candidate.exists() else None


def _ensure_model_cache_dir() -> Path:
    """Create the model cache directory, or fail naming it and why.

    An explicitly set ``MNEMOSYNE_MODEL_CACHE_DIR`` is authoritative. Falling
    back to the default on failure would reinstate the very location the user
    moved away from, quietly, which is the substitution this override exists to
    prevent.

    The error is logged as well as raised. ``_load_llm()`` catches every
    exception from the download path and degrades to AAAK, so a raised message
    alone would never reach the user; logging is what makes "fail clearly"
    actually clear.
    """
    if MODEL_CACHE_DIR_FROM_ENV:
        source = f"MNEMOSYNE_MODEL_CACHE_DIR is set to {MODEL_CACHE_DIR}"
        remedy = "Point it at a writable directory, or unset it to use the default."
    else:
        source = f"The model cache directory {MODEL_CACHE_DIR}"
        remedy = "Set MNEMOSYNE_MODEL_CACHE_DIR to relocate it."

    try:
        MODEL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        message = f"{source}, which could not be created ({exc}). {remedy}"
        logger.error("%s", message)
        raise RuntimeError(message) from exc

    # Write *and* search: a directory can be mode 0o200, which passes W_OK while
    # creating anything inside it still fails with PermissionError, because
    # traversing into a directory needs the execute bit.
    if not os.access(MODEL_CACHE_DIR, os.W_OK | os.X_OK):
        message = f"{source}, which is not writable. {remedy}"
        logger.error("%s", message)
        raise RuntimeError(message)

    return MODEL_CACHE_DIR


def _download_model() -> Path:
    """Download the selected GGUF model from HuggingFace if it is not cached."""
    _ensure_model_cache_dir()
    repo_id, filename = _resolve_model_selection()
    local_path = _model_cache_path(repo_id, filename)
    if local_path.exists():
        return local_path

    if Path(filename).is_absolute():
        # Nothing to fetch by name: the Hub needs a relative filename, and the
        # selection already said exactly which file it means. Log first, because
        # _load_llm() swallows this exception, so the record is the only
        # diagnostic the operator ever sees.
        logger.warning(
            "MNEMOSYNE_LLM_FILE=%s is an absolute path that does not exist; "
            "an absolute selection cannot be downloaded by name.",
            filename,
        )
        raise ValueError(
            "MNEMOSYNE_LLM_FILE is an absolute path, so the file must already "
            f"exist; {filename!r} is not there and cannot be downloaded."
        )

    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        raise RuntimeError(
            "huggingface_hub not installed. Run: pip install huggingface-hub"
        )

    # The download root, not the file's parent: hf_hub_download joins the root
    # with the filename, so a nested filename must keep its own separators.
    cache_root = _model_cache_root(repo_id)
    try:
        cache_root.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        logger.warning(
            "Could not create the local model cache directory %s for %s from %s: %s. "
            "Point MNEMOSYNE_MODEL_CACHE_DIR at a writable directory, or fix its "
            "permissions.",
            cache_root,
            filename,
            repo_id,
            exc,
        )
        raise
    size_notice = (
        " (approximately 656 MB)" if (repo_id, filename) == _SHIPPED_MODEL else ""
    )
    logger.warning(
        "Downloading local LLM model %s from %s%s to %s. "
        "The current operation will block until the download completes. "
        "Set MNEMOSYNE_LLM_ENABLED=false for AAAK-only consolidation, "
        "or pre-cache the GGUF to avoid this download.",
        filename,
        repo_id,
        size_notice,
        local_path.parent,
    )
    try:
        downloaded = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            local_dir=str(cache_root),
            local_dir_use_symlinks=False,
        )
    except Exception as exc:
        # _load_llm() swallows this and degrades to AAAK, so the message has to
        # reach the log or a wrong repo/filename stays invisible.
        logger.warning(
            "Could not download local LLM model %s from %s into %s: %s. "
            "Check MNEMOSYNE_LLM_REPO and MNEMOSYNE_LLM_FILE, or pre-cache the "
            "GGUF at that path.",
            filename,
            repo_id,
            local_path.parent,
            exc,
        )
        raise
    return Path(downloaded)


def _load_llm_llamacpp(model_path: Path):
    """Load the GGUF model via llama-cpp-python. Returns Llama instance or None."""
    try:
        from llama_cpp import Llama
    except ImportError:
        return None

    try:
        llm = Llama(
            model_path=str(model_path),
            n_ctx=LLM_N_CTX,
            n_threads=LLM_N_THREADS,
            verbose=False,
        )
        return llm
    except Exception:
        return None


def _load_llm_ctransformers(model_path: Path):
    """Load the GGUF model via ctransformers (x86_64 only). Returns model or None."""
    _ensure_sys_path()

    try:
        from ctransformers import AutoModelForCausalLM
    except ImportError:
        return None

    try:
        return AutoModelForCausalLM.from_pretrained(
            str(model_path),
            model_type="llama",
            max_new_tokens=LLM_MAX_TOKENS,
            threads=LLM_N_THREADS,
            context_length=LLM_N_CTX,
        )
    except Exception:
        return None


def _load_llm():
    """Lazy-load the best available local LLM backend.
    
    Priority: llama-cpp-python > ctransformers (x86_64 fallback).
    Returns the loaded model/LLM instance, or None if no backend works.
    """
    global _llm_instance, _llm_backend, _llm_available

    if _llm_instance is not None:
        return _llm_instance

    if not LLM_ENABLED:
        _llm_available = False
        return None

    # Get or download model file
    model_file = _model_path()
    if model_file is None:
        try:
            model_file = _download_model()
        except Exception:
            _llm_available = False
            return None

    # Try llama-cpp-python first (works on ARM64 + x86_64)
    llm = _load_llm_llamacpp(model_file)
    if llm is not None:
        _llm_instance = llm
        _llm_backend = "llamacpp"
        _llm_available = True
        return _llm_instance

    # Fall back to ctransformers (x86_64 only)
    llm = _load_llm_ctransformers(model_file)
    if llm is not None:
        _llm_instance = llm
        _llm_backend = "ctransformers"
        _llm_available = True
        return _llm_instance

    _llm_available = False
    return None


def _call_local_llm(prompt: str) -> Optional[str]:
    """Run inference on the local LLM using whichever backend is loaded."""
    llm = _load_llm()
    if llm is None:
        return None

    try:
        if _llm_backend == "llamacpp":
            # llama-cpp-python uses chat completion API
            response = llm.create_chat_completion(
                messages=[{"role": "user", "content": prompt}],
                max_tokens=LLM_MAX_TOKENS,
                stop=["</s>", "<|user|>"],
                temperature=0.3,
            )
            choices = response.get("choices", [])
            if choices:
                return choices[0].get("message", {}).get("content", "")
            return None
        else:
            # ctransformers uses direct callable
            return llm(prompt, max_new_tokens=LLM_MAX_TOKENS, stop=["</s>", "<|user|>"])
    except Exception:
        return None


def _memory_lines(memories: List[str]) -> str:
    """Format memories for insertion into consolidation prompts."""
    return "\n".join(f"- {m}" for m in memories if m)


def _format_sleep_prompt(memories: List[str], source: str = "") -> Optional[str]:
    """Render MNEMOSYNE_SLEEP_PROMPT when configured.

    Supported placeholders:
    - {source}: source label passed by sleep() / summarize_memories()
    - {memories}: newline-separated bullet list of source memories
    - {memory_count}: number of non-empty memories in this chunk
    """
    if not SLEEP_PROMPT:
        return None
    non_empty = [m for m in memories if m]
    return SLEEP_PROMPT.format(
        source=source,
        memories=_memory_lines(memories),
        memory_count=len(non_empty),
    )


def _build_prompt(memories: List[str], source: str = "") -> str:
    """Build a consolidation prompt from a list of memory strings.

    Uses a plain-text instruction format (no special model tokens)
    suitable for both local GGUF models and any LLM. For host LLM
    calls, use :func:`_build_host_prompt` instead.
    """
    custom = _format_sleep_prompt(memories, source=source)
    if custom is not None:
        return custom

    header = (
        "Summarize the following memories into 1-3 concise sentences. "
        "Preserve facts, names, preferences, and decisions. Discard fluff."
    )
    if source:
        header += f" Source: {source}."

    prompt = f"/no_think\n{header}\n\n{_memory_lines(memories)}\n\nSummary:"
    return prompt


def _build_host_prompt(memories: List[str], source: str = "") -> str:
    """Plain-text consolidation prompt for host LLMs (no local-model tokens).

    The host adapter wraps this string as the user-message content of a
    Chat Completions call; embedding local-model chat-template tokens here
    would degrade output quality on every modern aux provider.
    """
    custom = _format_sleep_prompt(memories, source=source)
    if custom is not None:
        return custom

    header = (
        "Summarize the following memories into 1-3 concise sentences. "
        "Preserve facts, names, preferences, and decisions. Discard fluff."
    )
    if source:
        header += f" Source: {source}."

    return f"{header}\n\n{_memory_lines(memories)}"


def _host_backend_will_handle_call() -> bool:
    """True iff the host backend will be the chosen path for an LLM call.

    Used to pick the right context budget at chunk time (HOST_LLM_N_CTX vs
    LLM_N_CTX) and to short-circuit llm_available() for Hermes-only users.
    """
    if not LLM_ENABLED or not HOST_LLM_ENABLED:
        return False
    try:
        from mnemosyne.core.llm_backends import get_host_llm_backend
        return get_host_llm_backend() is not None
    except Exception:
        return False


def _try_host_llm(
    prompt: str,
    *,
    max_tokens: int,
    temperature: float,
):
    """Attempt the host LLM backend if enabled and registered.

    Returns ``(attempted, text)``:

    - ``(False, None)`` when host is disabled, MNEMOSYNE_LLM_ENABLED is false,
      or no backend is registered. Caller should proceed with the existing
      remote/local fallback chain.
    - ``(True, text-or-None)`` when the backend was called. The ``attempted``
      flag is the sentinel callers use to honor the precedence rule: when
      host is enabled and was attempted, the existing MNEMOSYNE_LLM_BASE_URL
      path MUST be skipped on failure; fall straight to local GGUF, then None.

    See ``docs/hermes-llm-integration.md`` for the full behavior model.
    """
    if not LLM_ENABLED or not HOST_LLM_ENABLED:
        return (False, None)
    try:
        from mnemosyne.core.llm_backends import call_host_llm, get_host_llm_backend
    except Exception:
        return (False, None)
    if get_host_llm_backend() is None:
        return (False, None)
    raw = call_host_llm(
        prompt,
        max_tokens=max_tokens,
        temperature=temperature,
        timeout=HOST_LLM_TIMEOUT,
        provider=HOST_LLM_PROVIDER,
        model=HOST_LLM_MODEL,
    )
    # NB: do NOT run host output through _clean_output(): that helper exists
    # to scrub local-model prompt-template echoes and bulleted prompt repeats
    # from local-model output. Host LLMs (Codex/GPT-class) don't echo our
    # prompt format, AND extract_facts() relies on `- bullet` lines surviving
    # so _parse_facts() can consume them. Just trim whitespace.
    text = raw.strip() if isinstance(raw, str) and raw.strip() else None
    if text:
        text = _sanitize_reasoning_output(text)
    return (True, text)


class _InvalidReasoningOutput:
    """Private marker for a model response that must never be persisted."""

    def __bool__(self) -> bool:
        return False


_INVALID_REASONING_OUTPUT = _InvalidReasoningOutput()


def _is_invalid_reasoning_output(value: object) -> bool:
    """Return whether *value* is an unsafe, malformed reasoning response."""
    return value is _INVALID_REASONING_OUTPUT


def _sanitize_reasoning_output(text: str):
    """Remove balanced think traces and reject malformed traces fail-closed."""
    if not isinstance(text, str):
        return _INVALID_REASONING_OUTPUT
    tags = list(re.finditer(r"<(/?)think\b[^>]*>", text, flags=re.IGNORECASE))
    depth = 0
    for tag in tags:
        if tag.group(1):
            depth -= 1
            if depth < 0:
                return _INVALID_REASONING_OUTPUT
        else:
            depth += 1
            if depth > 1:
                return _INVALID_REASONING_OUTPUT
    if depth:
        return _INVALID_REASONING_OUTPUT
    return re.sub(
        r"<think\b[^>]*>.*?</think\b[^>]*>", "", text, flags=re.DOTALL | re.IGNORECASE
    ).strip()


def _clean_output(text: str, *, preserve_bullets: bool = False):
    """Clean model output, optionally retaining remote summary bullet content."""
    text = _sanitize_reasoning_output(text)
    if _is_invalid_reasoning_output(text):
        return text
    text = text.replace("<|assistant|>", "").replace("<|user|>", "")
    text = text.replace("</s>", "").strip()
    text = re.sub(r"^(Summarize the following memories.*?[.!?:]\s*)", "", text, flags=re.IGNORECASE | re.DOTALL)
    text = re.sub(r"^(Preserve facts.*?[.!?:]\s*)", "", text, flags=re.IGNORECASE | re.DOTALL)
    text = re.sub(r"^Source:.*?\n", "", text, flags=re.IGNORECASE)
    if not preserve_bullets:
        # Small local models may echo the prompt's memory bullet lines.
        text = re.sub(r"^\s*[-*]\s.*\n", "", text, flags=re.MULTILINE)
    return text.strip()


_CONSOLIDATION_META_RE = re.compile(
    r"^(?:memories:[ \t]*|summary:[ \t]*|memorandum:[ \t]*|"
    r"the following (?:memories|text|notes) are concise and brief[.!?:]\s*|"
    r"here (?:is|are) (?:a |the )?summary[.!?:]\s*|"
    r"the following (?:memories|text|notes)\s*$)",
    re.IGNORECASE,
)
_CONSOLIDATION_ENUM_RE = re.compile(r"^\s*(?:\d{1,2}[.)]|[-*•])\s+")
_CONSOLIDATION_INSTRUCTION = (
    "Distill the following memories into 1-3 concise sentences of plain fact. "
    "Preserve names, numbers, dates, decisions, preferences, and outcomes. "
    "Do not address the reader. Do not describe what you are doing. "
    "Do not restate these instructions. Do not number the sentences. "
    "Output only the distilled fact."
)
_CONSOLIDATION_INSTRUCTION_RE = re.compile(
    r"^" + r"\s+".join(re.escape(word) for word in _CONSOLIDATION_INSTRUCTION.split()) + r"\s*",
    re.IGNORECASE,
)


def _sanitize_consolidation_output(text):
    """Remove recognized consolidation headers while retaining factual sentences.

    In particular, a sentence beginning 'The following memories confirm ...'
    is not a header. Never scan through arbitrary text to its first decimal
    point or punctuation mark. Enumeration is stripped only before a known
    header, leaving factual bullet lists intact.
    """
    if not isinstance(text, str):
        return text
    cleaned = text.strip()
    for _ in range(3):
        before = cleaned
        candidate = _CONSOLIDATION_ENUM_RE.sub("", cleaned, count=1)
        if _CONSOLIDATION_META_RE.match(candidate) or _CONSOLIDATION_INSTRUCTION_RE.match(candidate):
            cleaned = candidate
        match = _CONSOLIDATION_INSTRUCTION_RE.match(cleaned) or _CONSOLIDATION_META_RE.match(cleaned)
        if match:
            cleaned = cleaned[match.end():].lstrip()
        if cleaned == before:
            break
    return cleaned


def _estimate_tokens(text: str) -> int:
    """Rough token count: ~4 chars per token for English, with safety margin."""
    return max(1, len(text) // 4)


def _prompt_token_budget() -> int:
    """Return usable token budget for memory content (reserves overhead + output).

    Picks the larger HOST_LLM_N_CTX when the host backend will handle the
    call; otherwise the local-model-calibrated LLM_N_CTX. This avoids the
    multi-chunk-summary degradation on 128K-context aux providers.

    NOTE: output_reserve is capped at min(LLM_MAX_TOKENS, n_ctx // 4) so
    that LLM_MAX_TOKENS == n_ctx (the default for MiniCPM5-1B with 2048
    context) doesn't leave a negative budget for memory content. See
    BEAM-benchmark root-cause analysis (May 2026). Summarized output fits
    in 128-256 tokens for consolidation; reserving more than 1/4 of the
    context window for output starves the input side.
    """
    overhead = 80
    n_ctx = HOST_LLM_N_CTX if _host_backend_will_handle_call() else LLM_N_CTX
    output_reserve = min(LLM_MAX_TOKENS, max(128, n_ctx // 4))
    safety_margin = int(n_ctx * 0.2)
    return max(64, n_ctx - overhead - output_reserve - safety_margin)


def chunk_memories_by_budget(memories: List[str], source: str = "") -> List[List[str]]:
    """Split memories into chunks that fit within the LLM context window."""
    if not memories:
        return []

    budget = _prompt_token_budget()
    chunks = []
    current_chunk = []
    current_tokens = 0

    header = (
        "Summarize the following memories into 1-3 concise sentences. "
        "Preserve facts, names, preferences, and decisions. Discard fluff."
    )
    if source:
        header += f" Source: {source}."
    header_tokens = _estimate_tokens(header + "\n\n")

    format_overhead = _estimate_tokens("- \n")
    available = budget - header_tokens

    for memory in memories:
        mem_tokens = _estimate_tokens(memory) + format_overhead
        if mem_tokens > budget:
            continue
        if current_tokens + mem_tokens > available and current_chunk:
            chunks.append(current_chunk)
            current_chunk = []
            current_tokens = 0
        current_chunk.append(memory)
        current_tokens += mem_tokens

    if current_chunk:
        chunks.append(current_chunk)

    return chunks


_disabled_warning_logged = False
_disabled_warning_lock = threading.Lock()


def warn_if_disabled_by_config() -> None:
    """Warn once when config.yaml switches off an LLM that is configured (#1157).

    Older releases wrote ``llm_enabled: false`` into config.yaml without being
    asked, so say which setting to change instead of falling back silently. An
    off-switch set in the environment is deliberate and is not reported.
    """
    global _disabled_warning_logged
    if LLM_ENABLED or _disabled_warning_logged:
        return
    true_words = ("1", "true", "yes", "on")
    env_switch = os.environ.get("MNEMOSYNE_LLM_ENABLED", "true").lower()
    yaml_switch = peek_yaml_values().get("llm_enabled")
    if env_switch not in true_words[:3] or yaml_switch is None:
        return
    if str(yaml_switch).strip().lower() in true_words:
        return

    from mnemosyne.core.llm_backends import get_host_llm_backend

    host_opt_in = os.environ.get("MNEMOSYNE_HOST_LLM_ENABLED", "").strip().lower()
    if not (
        LLM_BASE_URL
        or HOST_LLM_ENABLED
        or host_opt_in in true_words
        or get_host_llm_backend() is not None
    ):
        return
    with _disabled_warning_lock:
        if _disabled_warning_logged:
            return
        _disabled_warning_logged = True
    logger.warning(
        "An LLM is configured but config.yaml sets llm_enabled: false, so no LLM "
        "is called. Set llm_enabled: true in config.yaml and restart to use it."
    )


_host_override_warning_logged = False


def warn_if_host_opt_in_overridden() -> None:
    """Warn once when config.yaml cancels the environment's host opt-in (#1157).

    4.0.0 read the opt-in from ``MNEMOSYNE_HOST_LLM_ENABLED`` only. Since 4.2.5
    ``host_llm_enabled`` in config.yaml wins, and a seeded file can say
    ``false``, so host routing would otherwise stop without a word on upgrade.
    """
    global _host_override_warning_logged
    if HOST_LLM_ENABLED or _host_override_warning_logged:
        return
    env_opt_in = os.environ.get("MNEMOSYNE_HOST_LLM_ENABLED", "").strip().lower()
    if env_opt_in not in ("1", "true", "yes", "on"):
        return
    if "host_llm_enabled" not in peek_yaml_values():
        return

    from mnemosyne.core.llm_backends import get_host_llm_backend

    if get_host_llm_backend() is None:
        return
    with _disabled_warning_lock:
        if _host_override_warning_logged:
            return
        _host_override_warning_logged = True
    logger.warning(
        "config.yaml sets host_llm_enabled: false, which overrides "
        "MNEMOSYNE_HOST_LLM_ENABLED=true, so the host LLM is not used. Set "
        "host_llm_enabled: true in config.yaml and restart to use it."
    )


def llm_available() -> bool:
    """Check whether any LLM backend (host, remote, or local) is available.

    Returns True for Hermes-only users (no MNEMOSYNE_LLM_BASE_URL, no local
    GGUF) as long as a host backend is registered and enabled — otherwise
    sleep would skip ``summarize_memories()`` before the host path could run.
    """
    global _llm_available
    # 0. Host backend (if a host is registered and the user opted in).
    if _host_backend_will_handle_call():
        return True
    # 1. Remote API: only consider it when LLM is globally enabled.
    if LLM_ENABLED and LLM_BASE_URL:
        return True
    if _llm_available is not None:
        return _llm_available
    _load_llm()
    return bool(_llm_available)


def _is_retryable_status(status_code: int) -> bool:
    """Return True if an HTTP status is worth retrying against a fallback model.

    404/400: the requested model is missing or unrecognized on this endpoint —
    another model name on the same host may exist. 5xx: transient server-side
    failure. 401/403 are NOT retryable: a bad key won't be fixed by swapping
    model names. 429 IS retryable: on OpenAI-compatible gateways and proxies
    the quota is usually attached to the model, not the endpoint, so a
    sibling model on the same host may still have quota remaining (#1000).
    """
    if status_code in (401, 403):
        return False
    if status_code in (404, 400, 429) or 500 <= status_code < 600:
        return True
    return False


_DIAG_ESCAPES = {"\r": "\\r", "\n": "\\n", "\t": "\\t"}
_DIAG_MAX_LEN = 60


def _diag(value) -> str:
    """Render one field from a remote body for a log line.

    The value is whatever the endpoint sent, so it is neither trusted nor
    bounded. Control characters are escaped, because this ends up in a
    WARNING and a reply that could inject line breaks could forge log lines,
    and the text is truncated, because a long field must not bury the rest
    of the diagnostic.
    """
    out = []
    for ch in str(value).replace("\\", "\\\\"):
        if ch in _DIAG_ESCAPES:
            out.append(_DIAG_ESCAPES[ch])
        elif ch.isprintable():
            out.append(ch)
        else:
            out.append(f"\\x{ord(ch):02x}")
    text = "".join(out)
    if len(text) > _DIAG_MAX_LEN:
        text = text[:_DIAG_MAX_LEN] + "..."
    return text


class EmptyAnswer(Exception):
    """A 2xx reply whose answer text is empty.

    Carries what the body said about why. A thinking model that spends the
    whole ``max_tokens`` budget on reasoning comes back ``finish_reason=length``
    with ``reasoning_content`` set and ``content`` empty.

    The attributes keep the raw values for callers; only the message text is
    escaped and bounded, since that is what reaches a log line.
    """

    def __init__(self, finish_reason=None, reasoning_tokens=None, has_reasoning=False):
        self.finish_reason = finish_reason
        self.reasoning_tokens = reasoning_tokens
        self.has_reasoning = has_reasoning
        shown = _diag(finish_reason) if finish_reason else "n/a"
        parts = [f"finish_reason={shown}"]
        if reasoning_tokens is not None:
            parts.append(f"reasoning_tokens={_diag(reasoning_tokens)}")
        parts.append("reasoning_content present, content empty" if has_reasoning
                     else "content empty")
        super().__init__(", ".join(parts))


def _call_remote_llm_with_model(
    prompt: str,
    model: str,
    temperature: float = 0.3,
    *,
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
    timeout: float = LLM_TIMEOUT,
    extra_body: Optional[dict] = None,
) -> "tuple[Optional[str], Optional[int], Optional[Exception]]":
    """Call an OpenAI-compatible endpoint with a specific model name.

    Returns ``(text, status, exc)``:

    - ``(text, None, None)`` on success (text may be None for an empty body).
    - ``(None, status, exc)`` on HTTP/network failure. ``status`` is the HTTP
      status code when available, else None. ``exc`` is the underlying exception
      (HTTPStatusError, ConnectError, TimeoutException, etc.) or None.
    - ``(None, None, exc)`` for non-HTTP failures (JSON decode, malformed body).
    - ``(None, status, EmptyAnswer)`` for a 2xx whose answer text is empty.

    ``extra_body`` is merged into the payload last, so a provider-specific
    key such as a thinking toggle rides the same request.

    Callers (see ``_call_remote_llm``) use ``status`` to decide whether to
    retry against ``LLM_FALLBACK_MODELS``.
    """
    base_url = (base_url or LLM_BASE_URL).rstrip("/")
    if not base_url:
        return (None, None, RuntimeError("MNEMOSYNE_LLM_BASE_URL is empty"))
    api_key = api_key if api_key is not None else LLM_API_KEY

    import json

    try:
        import httpx
        has_httpx = True
    except ImportError:
        has_httpx = False

    url = f"{base_url}/chat/completions"
    headers = {
        "Content-Type": "application/json",
        "User-Agent": application_user_agent(),
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    payload = {
        "model": model or "local",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": LLM_MAX_TOKENS,
        "temperature": temperature,
        "stop": ["</s>", "<|user|>"],
        "stream": False
    }
    if extra_body:
        payload.update(extra_body)

    try:
        if has_httpx:
            with httpx.Client(timeout=timeout) as client:
                response = client.post(url, json=payload, headers=headers)
                status = response.status_code
                if status >= 400:
                    try:
                        response.raise_for_status()
                    except Exception as exc:
                        return (None, status, exc)
                try:
                    data = response.json()
                except Exception as exc:
                    return (None, status, exc)
        else:
            import urllib.request
            import urllib.error
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode(),
                headers=headers,
                method="POST"
            )
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    status = getattr(resp, "status", 200)
                    data = json.loads(resp.read().decode())
            except urllib.error.HTTPError as exc:
                return (None, exc.code, exc)
            except Exception as exc:
                return (None, None, exc)

        choices = data.get("choices", []) if isinstance(data, dict) else []
        first = choices[0] if choices and isinstance(choices[0], dict) else {}
        message = first.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if content:
            if first.get("finish_reason") == "length":
                return (None, status, RuntimeError("finish_reason=length, content incomplete"))
            return (content, status, None)
        usage = data.get("usage") if isinstance(data, dict) else None
        details = usage.get("completion_tokens_details") if isinstance(usage, dict) else None
        return (None, status, EmptyAnswer(
            finish_reason=first.get("finish_reason"),
            reasoning_tokens=details.get("reasoning_tokens") if isinstance(details, dict) else None,
            has_reasoning=bool(isinstance(message, dict) and message.get("reasoning_content")),
        ))
    except Exception as exc:
        return (None, None, exc)


# Most recent remote-call failure, for the caller's fallback WARNING.
# _call_remote_llm_with_model returns the status and exception, but
# _call_remote_llm returns only text or None, so without this the caller
# could report that summarization failed, never why.
_last_llm_failure: Optional[str] = None


def last_llm_failure() -> Optional[str]:
    """Return the most recent remote-call failure as "model: reason", or None."""
    return _last_llm_failure


def _call_remote_llm(prompt: str, temperature: float = 0.3) -> Optional[str]:
    """Call an OpenAI-compatible remote endpoint for summarization.

    ``temperature`` defaults to 0.3 (paraphrase-safe for consolidation);
    callers that need deterministic output (e.g., fact extraction) can
    pass ``temperature=0.0``.

    Tries the primary ``LLM_REMOTE_MODEL`` first; on a retryable error
    (see ``_is_retryable_status``), iterates ``LLM_FALLBACK_MODELS`` in
    order. Returns the first successful response, or ``None`` if every
    model fails (caller falls through to local GGUF / None).
    """
    global _last_llm_failure
    if not LLM_BASE_URL:
        _last_llm_failure = "remote LLM not configured (MNEMOSYNE_LLM_BASE_URL unset)"
        return None

    primary = LLM_REMOTE_MODEL or "local"
    candidates: List[tuple[str, str, str, dict]] = [
        (primary, LLM_BASE_URL, LLM_API_KEY, LLM_EXTRA_BODY)]
    for fb in LLM_FALLBACK_MODELS:
        if fb and fb != primary:
            candidates.append((fb, LLM_FALLBACK_BASE_URL or LLM_BASE_URL,
                               LLM_FALLBACK_API_KEY or LLM_API_KEY, LLM_FALLBACK_EXTRA_BODY))

    for model, base_url, api_key, extra_body in candidates:
        text, status, exc = _call_remote_llm_with_model(
            prompt, model, temperature, base_url=base_url, api_key=api_key,
            extra_body=extra_body,
        )
        if text:
            return text
        if isinstance(exc, EmptyAnswer):
            _last_llm_failure = f"{model}: HTTP {status} with no usable choices ({exc})"
        elif exc is not None:
            _last_llm_failure = (
                f"{model}: {type(exc).__name__}: {str(exc) or repr(exc)} "
                f"(timeout={LLM_TIMEOUT:g}s)"
            )
        else:
            _last_llm_failure = f"{model}: HTTP {status} with no usable choices"
        if status is None:
            continue
        if not _is_retryable_status(status):
            return None
    return None


def _summarize_memories(
    memories: List[str], source: str = ""
):
    """Summarize a batch of working-memory items into a single episodic string.

    Fallback chain:

    0. Host-provided LLM backend, only if MNEMOSYNE_HOST_LLM_ENABLED=true,
       MNEMOSYNE_LLM_ENABLED=true, AND a backend is registered. When this
       path is attempted but produces no usable text, the existing remote
       URL is **skipped** — falls through to local GGUF, then None. This
       prevents accidentally routing memory content to a stale
       MNEMOSYNE_LLM_BASE_URL the user forgot to clear.
    1. Remote OpenAI-compatible API (if MNEMOSYNE_LLM_BASE_URL is set
       AND MNEMOSYNE_LLM_ENABLED is not false).
    2. llama-cpp-python (ARM64 + x86_64 native).
    3. ctransformers (x86_64 only, legacy).
    4. Return None → caller falls back to AAAK encoding.
    """
    # A failure left by an earlier call must not be reported for this one.
    global _last_llm_failure
    _last_llm_failure = None
    if not memories:
        return None

    # Chunk large memory lists to stay within context window limits.
    # chunk_memories_by_budget() respects LLM_N_CTX and safety margins.
    chunks = chunk_memories_by_budget(memories, source=source)
    if sum(len(chunk) for chunk in chunks) != len(memories):
        return None  # Caller must encode all input, including oversized items.

    def _summarize_chunk(chunk_memories: List[str], chunk_source: str = ""):
        """Summarize a single chunk of memories via the fallback chain."""
        host_prompt = _build_host_prompt(chunk_memories, source=chunk_source)
        prompt = _build_prompt(chunk_memories, source=chunk_source)

        # 0. Host backend.
        attempted, text = _try_host_llm(host_prompt, max_tokens=LLM_MAX_TOKENS, temperature=0.3)
        if attempted:
            if _is_invalid_reasoning_output(text):
                return _INVALID_REASONING_OUTPUT
            if text:
                cleaned = _sanitize_consolidation_output(text)
                if cleaned:
                    return cleaned
            raw = _call_local_llm(prompt)
            if raw:
                cleaned = _clean_output(raw)
                if _is_invalid_reasoning_output(cleaned):
                    return _INVALID_REASONING_OUTPUT
                cleaned = _sanitize_consolidation_output(cleaned)
                if cleaned:
                    return cleaned
            return None

        # 1. Remote API (skip if MNEMOSYNE_FORCE_LOCAL=1 or remote call fails).
        if LLM_ENABLED and LLM_BASE_URL and not os.environ.get("MNEMOSYNE_FORCE_LOCAL", "").lower() in ("1", "true", "yes"):
            raw = _call_remote_llm(prompt)
            if raw:
                cleaned = _clean_output(raw, preserve_bullets=True)
                if _is_invalid_reasoning_output(cleaned):
                    return _INVALID_REASONING_OUTPUT
                cleaned = _sanitize_consolidation_output(cleaned)
                if cleaned:
                    return cleaned

        # 2. Local LLM (llama-cpp-python or ctransformers fallback).
        raw = _call_local_llm(prompt)
        if raw:
            cleaned = _clean_output(raw)
            if _is_invalid_reasoning_output(cleaned):
                return _INVALID_REASONING_OUTPUT
            return _sanitize_consolidation_output(cleaned) or None
        return None

    # Summarize each chunk individually.
    chunk_summaries = []
    for chunk in chunks:
        summary = _summarize_chunk(chunk, chunk_source=source)
        if _is_invalid_reasoning_output(summary):
            return _INVALID_REASONING_OUTPUT
        if not summary:
            return None  # Never publish a subset of the input as a complete summary.
        chunk_summaries.append(summary)

    if not chunk_summaries:
        return None

    # If multiple chunks, do a second-pass summary to consolidate chunk summaries.
    if len(chunk_summaries) > 1:
        final = _summarize_chunk(chunk_summaries, chunk_source=f"{source} [chunked {len(chunks)} parts]")
        if _is_invalid_reasoning_output(final):
            return _INVALID_REASONING_OUTPUT
        return final if final else None

    return chunk_summaries[0]


def summarize_memories(memories: List[str], source: str = "") -> Optional[str]:
    """Public summary API; malformed reasoning degrades to no LLM output."""
    summary = _summarize_memories(memories, source=source)
    return summary if isinstance(summary, str) else None

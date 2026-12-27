"""
Mnemosyne Host LLM Backend Registry
===================================
Pluggable adapter for routing Mnemosyne's LLM-backed memory operations
through a host-provided completion endpoint (e.g., Hermes' authenticated
auxiliary client).

Standalone Mnemosyne ignores this registry. When a host registers a backend
and the user opts in via host_llm_enabled, both consolidation
(summarize_memories) and structured fact extraction (extract_facts) consult
the backend before falling through to the existing remote/local chain.

The interface is intentionally tiny: one method, prompt-shaped, returning
text-or-None. The caller owns the system prompt and content per task; the
backend just routes to whichever provider/model the host has authenticated.
"""

from __future__ import annotations

import logging
import os
import threading
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Protocol

logger = logging.getLogger(__name__)


class LLMBackend(Protocol):
    """A host-provided LLM completion endpoint.

    Implementations route a single prompt string through the host's
    authenticated provider and return the cleaned text, or None on failure.

    The method is named ``complete`` (not ``summarize``) because the same
    backend serves both memory consolidation and structured fact extraction;
    the caller, not the backend, owns the system prompt.
    """

    name: str

    def complete(
        self,
        prompt: str,
        *,
        max_tokens: int,
        temperature: float,
        timeout: float,
        provider: Optional[str] = None,
        model: Optional[str] = None,
    ) -> Optional[str]:
        ...


@dataclass
class CallableLLMBackend:
    """Wrap a callable as an :class:`LLMBackend`. Useful for tests and one-off callers."""

    name: str
    func: Callable[..., Optional[str]]

    def complete(
        self,
        prompt: str,
        *,
        max_tokens: int,
        temperature: float,
        timeout: float,
        provider: Optional[str] = None,
        model: Optional[str] = None,
    ) -> Optional[str]:
        return self.func(
            prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            timeout=timeout,
            provider=provider,
            model=model,
        )


_backend: Optional[LLMBackend] = None
# (hermes_home, Hermes profile value or None, Core value)
_host_llm_opt_in: ContextVar[Optional[tuple[Optional[str], Optional[bool], bool]]] = ContextVar(
    "host_llm_opt_in", default=None,
)


def set_host_llm_backend(backend: Optional[LLMBackend]) -> None:
    """Register (or clear) the process-global host LLM backend.

    Hosts call this from their initialize/shutdown hooks. Pass ``None``
    to unregister.
    """
    global _backend
    _backend = backend
    if backend is not None:
        read_host_llm_settings()


def read_host_llm_settings(hermes_home: Optional[str] = None) -> None:
    """Read the opt-in ahead of time.

    A file that breaks before the first consolidation run then still has a
    last value to keep.
    """
    try:
        _resolve_host_llm_opt_in(hermes_home)
    except Exception:
        logger.debug("Could not read the host LLM setting.", exc_info=True)


def get_host_llm_backend() -> Optional[LLMBackend]:
    """Return the registered host LLM backend, or None."""
    return _backend


def _truthy(value: object) -> bool:
    return str(value).strip().lower() in ("1", "true", "yes", "on")


# What each config.yaml said when it could last be read.
_last_read: dict[Path, dict] = {}
# Reads take turns, so a slow one cannot overwrite what a later one kept.
_last_read_lock = threading.Lock()


def _config_mapping(path: Path) -> dict:
    with _last_read_lock:
        return _read_config_mapping(path)


def _read_config_mapping(path: Path) -> dict:
    """The settings in ``path``, or those last read from it if it is damaged.

    A damaged file must not drop an opt-out, nor send an opted-in host's prompts
    to the remote endpoint instead. A file never read successfully counts as
    saying nothing.
    """
    import yaml

    from mnemosyne.core.config import _flatten_yaml

    try:
        text = path.read_text(encoding="utf-8")
        # An existing file without a byte in it is a save in progress.
        if not text and path in _last_read:
            raise ValueError("file is empty")
        data = yaml.safe_load(text)
        if data is None:
            # Blank lines or "null" where settings were is damage too. Comments
            # are something a person wrote, so they do clear them.
            comments = text.strip() and all(
                not line.strip() or line.lstrip().startswith("#")
                for line in text.splitlines()
            )
            if _last_read.get(path) and not comments:
                raise ValueError("settings are gone")
            data = {}
        if not isinstance(data, dict):
            raise ValueError("not a mapping")
        _flatten_yaml(data)  # A self-referencing mapping recurses forever.
    except (FileNotFoundError, NotADirectoryError):
        data = {}
    except Exception:
        logger.warning("Cannot read %s; keeping what it last said.", path)
        return _last_read.get(path, {})
    _last_read[path] = data
    return data


def _resolve_host_llm_opt_in(hermes_home: Optional[str] = None) -> tuple[Optional[bool], bool]:
    from mnemosyne.core.config import (
        ENV_VAR_MAP,
        _default_config_path,
        _flatten_yaml,
        peek_bool,
    )
    from mnemosyne.hermes_config import read_hermes_config_key

    if not hermes_home:
        try:
            from hermes_constants import get_hermes_home

            home = get_hermes_home()
            hermes_home = str(home) if home else None
        except Exception:
            # Standalone Core or a host without a resolved turn home.
            pass
    try:
        import yaml  # noqa: F401
    except ImportError:
        # Without PyYAML there is no Core file to read, only the profile's.
        value = read_hermes_config_key(hermes_home, "host_llm_enabled")
        profile = None if value is None else _truthy(value)
        return profile, peek_bool("host_llm_enabled")

    home = hermes_home or os.environ.get("HERMES_HOME")
    core_path = _default_config_path(hermes_home)
    core = _config_mapping(core_path)
    settings = _config_mapping(Path(home, "config.yaml")) if home else {}
    for key in ("memory", "mnemosyne"):
        settings = settings.get(key)
        settings = settings if isinstance(settings, dict) else {}
    value = settings.get("host_llm_enabled")
    profile = None if value is None else _truthy(value)

    flat = _flatten_yaml(core)
    if "host_llm_enabled" in flat:
        value = flat["host_llm_enabled"]  # Present but empty still wins.
    else:
        value = os.environ.get(ENV_VAR_MAP["host_llm_enabled"])
    return profile, value is not None and _truthy(value)


def host_llm_enabled(backend: Optional[LLMBackend] = None) -> bool:
    """Use the operation's opt-in, or resolve it at call time outside Beam.

    Pass the ``backend`` you are about to call: a Hermes profile opt-in covers
    only the Hermes adapter. Without it, the registered one is checked.
    """
    snapshot = _host_llm_opt_in.get()
    profile, core = _resolve_host_llm_opt_in() if snapshot is None else snapshot[1:]
    if profile is None:
        return core
    # A Hermes profile may always opt out, but its opt-in only covers the
    # Hermes adapter. Another host's adapter needs the Core setting.
    if backend is None:
        backend = get_host_llm_backend()
    if profile and backend is not None and backend.name != "hermes":
        return core
    return profile


@contextmanager
def beam_host_llm_config(hermes_home: Optional[str] = None):
    """Snapshot opt-in for one Beam operation and its nested calls."""
    snapshot = _host_llm_opt_in.get()
    if snapshot is not None and (not hermes_home or hermes_home == snapshot[0]):
        yield
        return
    token = _host_llm_opt_in.set((hermes_home, *_resolve_host_llm_opt_in(hermes_home)))
    try:
        yield
    finally:
        _host_llm_opt_in.reset(token)


def call_host_llm(
    prompt: str,
    *,
    max_tokens: int,
    temperature: float = 0.3,
    timeout: float = 15.0,
    provider: Optional[str] = None,
    model: Optional[str] = None,
    backend: Optional[LLMBackend] = None,
) -> Optional[str]:
    """Convenience wrapper: call a backend if any, swallow failures.

    Pass ``backend`` to call the adapter that was checked against the opt-in;
    otherwise the currently registered one is used.

    Returns ``None`` when no backend is registered or the backend raises.
    Logging is intentionally minimal here; callers that need provenance
    should log around the call site (and never log the prompt itself).
    """
    if backend is None:
        backend = get_host_llm_backend()
    if backend is None:
        return None
    try:
        return backend.complete(
            prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            timeout=timeout,
            provider=provider,
            model=model,
        )
    except Exception:
        return None

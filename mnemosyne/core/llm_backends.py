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


def get_host_llm_backend() -> Optional[LLMBackend]:
    """Return the registered host LLM backend, or None."""
    return _backend


def _truthy(value: object) -> bool:
    return str(value).strip().lower() in ("1", "true", "yes", "on")


def _config_mapping(path: Path) -> Optional[dict]:
    """The settings in ``path``: empty without a file, None if it cannot be read."""
    import yaml

    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, NotADirectoryError):
        return {}
    except Exception:
        return None
    if data is None:
        return {}
    return data if isinstance(data, dict) else None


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
    if core is None or settings is None:
        # The file may hold an opt-out, so do not let anything else opt in.
        broken = core_path if core is None else Path(home, "config.yaml")
        logger.warning("Host LLM stays off: %s cannot be read.", broken)
        return False, False

    for key in ("memory", "mnemosyne"):
        settings = settings.get(key)
        settings = settings if isinstance(settings, dict) else {}
    value = settings.get("host_llm_enabled")
    profile = None if value is None else _truthy(value)

    value = _flatten_yaml(core).get("host_llm_enabled")
    if value is None:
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

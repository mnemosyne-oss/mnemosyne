"""Shared Hermes persona prompt helpers.

Both Hermes provider surfaces (the root plugin package and the packaged
``mnemosyne_hermes`` integration) use this module so persona prompt injection
stays behaviorally identical.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Union

logger = logging.getLogger(__name__)

PERSONA_ENABLED_ENV = "MNEMOSYNE_PERSONA_ENABLED"
PERSONA_FILE_ENV = "MNEMOSYNE_PERSONA_FILE"
PERSONA_TOKEN_CAP_ENV = "MNEMOSYNE_PERSONA_TOKEN_CAP"
HERMES_HOME_ENV = "HERMES_HOME"
LOCALAPPDATA_ENV = "LOCALAPPDATA"
PERSONA_PROMPT_HEADER = "# L3 Persona (Active Behavioral Rules)"
DEFAULT_PERSONA_TOKEN_CAP = 1500
DEFAULT_PERSONA_RELPATH = Path("memory") / "persona.md"
_IMPORT_DEFAULT_PERSONA_FILE = Path.home() / ".hermes" / DEFAULT_PERSONA_RELPATH
DEFAULT_PERSONA_FILE = _IMPORT_DEFAULT_PERSONA_FILE


def _nonempty_env(key: str) -> Optional[str]:
    value = os.environ.get(key)
    if value is None:
        return None
    stripped = value.strip()
    return stripped or None


def _parse_env_bool(key: str, default: bool) -> bool:
    value = os.environ.get(key)
    if value is None:
        return default
    raw = value.strip().lower()
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    return default


def _parse_env_int(key: str, default: int) -> int:
    value = os.environ.get(key)
    if value is None:
        return default
    try:
        return int(value.strip())
    except (TypeError, ValueError):
        logger.warning("Invalid %s=%r; using default %s", key, value, default)
        return default


def _coerce_nonempty_path(value: Optional[Union[str, Path]]) -> Optional[Path]:
    if value is None:
        return None
    if isinstance(value, Path):
        text = str(value).strip()
        return value.expanduser() if text else None
    text = str(value).strip()
    return Path(text).expanduser() if text else None


def _host_hermes_home() -> Optional[Path]:
    try:
        from hermes_constants import get_hermes_home

        return _coerce_nonempty_path(get_hermes_home())
    except Exception:
        return None


def _default_persona_file() -> Path:
    if DEFAULT_PERSONA_FILE != _IMPORT_DEFAULT_PERSONA_FILE:
        return Path(DEFAULT_PERSONA_FILE).expanduser()
    home_default = Path.home() / ".hermes" / DEFAULT_PERSONA_RELPATH
    if sys.platform == "win32" or os.name == "nt":
        local_app_data = _nonempty_env(LOCALAPPDATA_ENV)
        if local_app_data:
            win_home = Path(local_app_data).expanduser() / "hermes"
            win_persona = win_home / DEFAULT_PERSONA_RELPATH
            if win_persona.exists() or (win_home.is_dir() and not home_default.exists()):
                return win_persona
    return home_default


def _persona_file_from_env(hermes_home: Optional[Union[str, Path]] = None) -> Path:
    """Resolve persona.md using strict precedence.

    Precedence:
      1. Explicit ``MNEMOSYNE_PERSONA_FILE`` environment variable.
      2. Provider's resolved Hermes home (``hermes_home`` argument, then
         ``HERMES_HOME`` env var, then host ``hermes_constants.get_hermes_home()``).
      3. Existing default (Windows ``%LOCALAPPDATA%\\hermes\\memory\\persona.md``
         when present, otherwise ``~/.hermes/memory/persona.md``).
    """
    env_file = _nonempty_env(PERSONA_FILE_ENV)
    if env_file:
        return Path(env_file).expanduser()

    resolved_home = (
        _coerce_nonempty_path(hermes_home)
        or _coerce_nonempty_path(_nonempty_env(HERMES_HOME_ENV))
        or _host_hermes_home()
    )
    if resolved_home is not None:
        return resolved_home / DEFAULT_PERSONA_RELPATH

    return _default_persona_file()


class HermesPersonaPromptMixin:
    """Mixin providing opt-in persona prompt injection for Hermes providers."""

    # L3 persona file injection. Default OFF -- opt in via
    # MNEMOSYNE_PERSONA_ENABLED=true. When OFF, no file IO happens.
    PERSONA_ENABLED = _parse_env_bool(PERSONA_ENABLED_ENV, False)
    PERSONA_FILE = _persona_file_from_env()
    _INITIAL_PERSONA_FILE = PERSONA_FILE
    PERSONA_TOKEN_CAP = _parse_env_int(PERSONA_TOKEN_CAP_ENV, DEFAULT_PERSONA_TOKEN_CAP)
    _persona_cache: Dict[str, Any] = {"mtime": None, "content": None}

    def _persona_hermes_home(self) -> Optional[Union[str, Path]]:
        """Return the provider's configured Hermes home, if any."""
        return _coerce_nonempty_path(getattr(self, "_hermes_home", None))

    def _has_explicit_persona_file_override(self) -> bool:
        if "PERSONA_FILE" in self.__dict__:
            return True
        for cls in type(self).__mro__:
            if cls is HermesPersonaPromptMixin:
                break
            if "PERSONA_FILE" in cls.__dict__:
                return True
        return HermesPersonaPromptMixin.PERSONA_FILE != HermesPersonaPromptMixin._INITIAL_PERSONA_FILE

    def _resolve_persona_file(self) -> Path:
        if self._has_explicit_persona_file_override():
            return Path(self.PERSONA_FILE).expanduser()
        return _persona_file_from_env(hermes_home=self._persona_hermes_home())

    def _persona_block(self) -> str:
        """Read persona.md if feature enabled and file exists. Cached by path and mtime."""
        if not self.PERSONA_ENABLED:
            return ""
        persona_file: Optional[Path] = None
        try:
            persona_file = self._resolve_persona_file()
            if not persona_file.exists():
                self._persona_cache = {"mtime": None, "content": None}
                self._persona_cache_path = None
                return ""
            mtime = persona_file.stat().st_mtime
            if (
                getattr(self, "_persona_cache_path", None) == persona_file
                and self._persona_cache.get("mtime") == mtime
                and self._persona_cache.get("content") is not None
            ):
                return self._persona_cache["content"]
            raw = persona_file.read_text(encoding="utf-8")
            words = raw.split()
            max_words = max(0, int(self.PERSONA_TOKEN_CAP * 0.75))
            if len(words) > max_words:
                truncated = " ".join(words[:max_words])
                last_section = truncated.rfind("\n## ")
                if last_section > 0:
                    truncated = truncated[:last_section]
                raw = truncated + "\n... (truncated, see persona file for full content)"
            self._persona_cache = {"mtime": mtime, "content": raw}
            self._persona_cache_path = persona_file
            return raw
        except Exception as exc:
            self._persona_cache = {"mtime": None, "content": None}
            self._persona_cache_path = None
            logger.warning("persona_block read failed (%s): %s", persona_file, exc)
            return ""

    def _with_persona_block(self, base: str) -> str:
        persona_block = self._persona_block()
        if persona_block:
            return f"{base}\n\n{PERSONA_PROMPT_HEADER}\n{persona_block}"
        return base

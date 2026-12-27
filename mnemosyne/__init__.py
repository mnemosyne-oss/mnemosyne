"""
Mnemosyne - The Zero-Dependency AI Memory System

A native, sub-millisecond memory system for AI agents using SQLite.
No HTTP, no servers, no API keys — just Python and SQLite.

Example:
    >>> from mnemosyne import remember, recall
    >>> remember("User prefers dark mode", importance=0.9)
    >>> results = recall("user preferences")
"""

__version__ = "4.2.5"
__author__ = "Abdias J"
__license__ = "MIT"

import os

os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")

# Lazy imports to allow mnemosyne.install to run without heavy deps
# (e.g. numpy is not yet installed during first-time setup)
_lazy_exports = {
    "Mnemosyne": (".core.memory", "Mnemosyne"),
    "remember": (".core.memory", "remember"),
    "recall": (".core.memory", "recall"),
    "get_context": (".core.memory", "get_context"),
    "get_stats": (".core.memory", "get_stats"),
    "get": (".core.memory", "get"),
    "forget": (".core.memory", "forget"),
    "update": (".core.memory", "update"),
    "close_thread_connection": (".core.connection_release", "close_thread_connection"),
    "reclaim_orphans": (".core.memory", "reclaim_orphans"),
    "SyncEngine": (".core.sync", "SyncEngine"),
    "SyncEvent": (".core.sync", "SyncEvent"),
    "SyncEncryption": (".core.sync", "SyncEncryption"),
    "ConflictResolution": (".core.sync", "ConflictResolution"),
    "run_sync_server": (".core.sync_server", "run_sync_server"),
}


def __getattr__(name: str):
    """Resolve an export on attribute access, including from-import statements.

    Plain package import defers implementation imports. Accessing an export
    such as run_mcp_server resolves its module before the callable is invoked.
    """
    if name in _lazy_exports:
        mod_path, attr_name = _lazy_exports[name]
        mod = __import__(f"mnemosyne{mod_path}", fromlist=[attr_name])
        return getattr(mod, attr_name)
    raise AttributeError(f"module 'mnemosyne' has no attribute '{name}'")


__all__ = list(_lazy_exports.keys())

# Conditionally expose MCP server if mcp package is installed.
# find_spec does not execute the package; `import mcp` here costs seconds.
import importlib.util
import sys

try:
    _mcp_available = (
        sys.modules.get("mcp") is not None or importlib.util.find_spec("mcp") is not None
    )
except ImportError:
    # A host finder can signal that this optional package is unavailable.
    _mcp_available = False

if _mcp_available:
    _lazy_exports["run_mcp_server"] = (".mcp_server", "run_mcp_server")
    __all__.append("run_mcp_server")

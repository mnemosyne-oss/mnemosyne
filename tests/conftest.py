"""
Shared test fixtures for Mnemosyne test suite.

Provides fixtures that handle SQLite thread-local connection cleanup
to prevent "database is locked" and UNIQUE constraint collisions
between tests, and that default-disable the local LLM so tests don't
make real CPU inference calls when a model is available on disk.
"""

import os
import sys

# Scrub deployment env BEFORE any test module imports mnemosyne.core.beam:
# the module-level RECALL_CONTENT_CAP constant resolves at
# first import, so a deployment-exported value baked in during collection
# (alphabetical order controls which file imports first) would otherwise make
# default-behavior tests environment-dependent. Tests that want custom values
# set them explicitly on the resolved module attributes.
os.environ.pop("MNEMOSYNE_RECALL_CONTENT_CAP", None)

import pytest

# File loading keeps this shared harness independent of the repository's
# plugin __init__.py, even when the checkout itself is named "mnemosyne".
import runpy
from pathlib import Path

_isolation = runpy.run_path(str(Path(__file__).with_name("_config_isolation.py")))
pytest_configure = _isolation["pytest_configure"]
_isolated_mnemosyne_config = _isolation["_isolated_mnemosyne_config"]


@pytest.fixture(autouse=True)
def _clear_extraction_cache():
    """Extraction memo is process-global; isolate every test from it.

    The memo in mnemosyne.core.extraction is keyed on content, so one
    test's extraction would otherwise satisfy a later test's identical
    content and the second test would never reach the LLM boundary.
    """
    from mnemosyne.core.extraction import _EXTRACT_CACHE
    _EXTRACT_CACHE.clear()
    yield
    _EXTRACT_CACHE.clear()


class _NoHermesCli:
    """Import finder that answers like a machine without Hermes installed."""

    def find_spec(self, fullname, path=None, target=None):
        if fullname.partition(".")[0] == "hermes_cli":
            raise ModuleNotFoundError("No module named 'hermes_cli'", name="hermes_cli")
        return None


@pytest.fixture(autouse=True)
def _shared_restore_rule_on_windows(monkeypatch):
    """Let the shared restore tests reach the checks they cover on Windows.

    Windows refuses an existing restore target first (#1600).
    test_windows_restore_target.py turns that rule back on and tests it.
    """
    if sys.platform == "win32":
        from mnemosyne.dr import recovery

        monkeypatch.setattr(recovery, "_WINDOWS", False)


@pytest.fixture
def no_host_approval_config(monkeypatch):
    """Hide an installed Hermes, so its config cannot switch write approval on.

    Stubbing ``_write_approval_enabled`` alone is not enough: the replay gate
    also reads the setting through ``_replay_approval_state``.
    """
    for name in [n for n in sys.modules if n.partition(".")[0] == "hermes_cli"]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setattr(sys, "meta_path", [_NoHermesCli(), *sys.meta_path])


def _close_cached_connections():
    """Close and reset thread-local SQLite connection caches in both modules."""
    for mod_path in (
        "mnemosyne.core.beam",
        "mnemosyne.core.memory",
    ):
        try:
            import importlib
            mod = importlib.import_module(mod_path)
            tl = getattr(mod, "_thread_local", None)
            if tl is not None and hasattr(tl, "conn") and tl.conn is not None:
                try:
                    tl.conn.close()
                except Exception:
                    pass
                tl.conn = None
                if hasattr(tl, "db_path"):
                    tl.db_path = None
        except Exception:
            pass

    # Reset the global Mnemosyne default instance to avoid cross-test
    # contamination of the singleton
    try:
        from mnemosyne.core import memory as _mem_mod
        _mem_mod._default_instance = None
        _mem_mod._default_bank = "default"
        _mem_mod._per_call_instance = None
    except Exception:
        pass

    # MnemosyneConfig also caches the config path selected from the environment.
    # A preceding test may initialize it using the ambient data directory while
    # a later provider test swaps MNEMOSYNE_DATA_DIR to a temporary bank.  Keep
    # that path selection test-local just like the database connection caches;
    # otherwise the later provider reads stale skip_contexts configuration.
    try:
        from mnemosyne.core.config import MnemosyneConfig
        MnemosyneConfig.reset_instance()
    except Exception:
        pass

    # Reset hermes_plugin singleton
    try:
        import hermes_plugin
        hermes_plugin._memory_instance = None
        hermes_plugin._current_session_id = None
        hermes_plugin._triple_store = None
    except Exception:
        pass

    # Reset host LLM backend registry to prevent cross-test contamination.
    # The registry is a process-global; a test that forgets to unregister
    # would otherwise bleed into the next.
    try:
        from mnemosyne.core import llm_backends as _llm_backends_mod
        _llm_backends_mod._backend = None
    except Exception:
        pass

    # The root Hermes provider keeps a process-global lease count for that
    # registry (#1119). Many provider tests initialize without shutdown, so a
    # leaked lease would stop a later final owner from clearing the backend.
    _root_provider = sys.modules.get("hermes_memory_provider")
    if _root_provider is not None and hasattr(_root_provider, "_host_llm_owner_count"):
        _root_provider._host_llm_owner_count = 0

    # Same reasoning for the modality registry, which is also a process-global.
    # This reset ships in the PR that introduces the registry: a later one is
    # one bled-through global away from a flaky matrix, and the symptom would be
    # a privacy test passing for the wrong reason.
    try:
        from mnemosyne.core import modality_backends as _modality_mod
        _modality_mod.clear_modality_backends()
    except Exception:
        pass

    # Same reasoning for the content-resolver registry. Note this clears only
    # explicit registrations: the built-in blob resolver survives, so tests
    # that read blobs still work after the reset.
    try:
        from mnemosyne.core import resolvers as _resolvers_mod
        _resolvers_mod.clear_content_resolvers()
    except Exception:
        pass


@pytest.fixture
def _before_connection_reset(_isolated_mnemosyne_config):
    """Overridable hook for setup that must precede connection imports."""


@pytest.fixture(autouse=True)
def _reset_thread_local_connections(_before_connection_reset):
    """
    Auto-use fixture that resets thread-local SQLite connection caches
    before and after every test. This prevents connection leakage between
    tests that use different database paths.

    Both mnemosyne.core.beam and mnemosyne.core.memory maintain their own
    thread-local caches (_thread_local.conn / _thread_local.db_path).
    When tests create instances with different db_paths, the old connection
    is never closed, leading to "database is locked" errors.
    """
    _close_cached_connections()
    yield
    _close_cached_connections()


# ---------------------------------------------------------------------------
# Local-LLM default-disable (test environment hygiene)
# ---------------------------------------------------------------------------
#
# Background: in dev environments that have a GGUF model file on disk plus
# `llama-cpp-python` or `ctransformers` installed (e.g. the Hermes Agent
# venv at ~/.hermes/hermes-agent/venv with tinyllama at
# ~/.hermes/mnemosyne/models/), `mnemosyne.core.local_llm._load_llm()`
# auto-loads the model on first call. Any test that exercises a
# summarization path (`beam.sleep()`, `consolidate_to_episodic`, SHMR, the
# extraction fallback) then runs real CPU inference -- 5-30 seconds per
# call, multiplied by the number of items consolidated. The full suite
# goes from ~20 seconds (CI: no model on disk) to 15+ minutes locally.
#
# This fixture default-disables `_load_llm` and clears its cached state
# at the start of every test, so tests behave like CI by default.
#
# Tests that need to exercise an LLM-enabled code path should explicitly
# opt in by either:
#   - Using the `local_llm_enabled` fixture below, or
#   - Calling `monkeypatch.setattr(local_llm, "_load_llm", lambda: fake)`
#     with their own fake callable.
#
# Both `unittest.mock.patch.object(local_llm, "_load_llm", ...)` (context
# manager) and `monkeypatch.setattr(local_llm, "_load_llm", ...)` applied
# after the autouse fixture override our default-disable -- pytest's
# monkeypatch is function-scoped and later setattrs win.


@pytest.fixture(autouse=True)
def _disable_local_llm_inference(monkeypatch):
    """
    Default-disable the local LLM model loader for every test.

    Concretely, replaces ``mnemosyne.core.local_llm._load_llm`` with a
    function that returns None, and clears the module's cached
    availability flags so previously-set state from another import path
    doesn't leak in.

    Effect on the public API:
      - ``local_llm.llm_available()`` returns False (since path 3 --
        ``_load_llm()`` -- now yields None and ``_llm_available`` stays
        None, so ``bool(None) == False``).
      - ``local_llm._call_local_llm(...)`` returns None (short-circuits
        on ``llm is None``).
      - Sleep / extraction / SHMR code paths that gate on
        ``llm_available()`` take the deterministic non-LLM branch.

    Tests that want a working LLM path should opt in via the
    ``local_llm_enabled`` fixture below, or set their own
    ``_load_llm`` mock.
    """
    try:
        from mnemosyne.core import local_llm
    except Exception:
        # local_llm import failures shouldn't abort the test session.
        yield
        return

    monkeypatch.setattr(local_llm, "_llm_available", None, raising=False)
    monkeypatch.setattr(local_llm, "_llm_instance", None, raising=False)
    monkeypatch.setattr(local_llm, "_llm_backend", None, raising=False)
    monkeypatch.setattr(local_llm, "_load_llm", lambda: None, raising=True)
    yield


@pytest.fixture
def local_llm_enabled(monkeypatch):
    """
    Opt-in fixture for tests that need a working LLM path.

    Installs a deterministic fake LLM via ``_load_llm``: the returned
    object is callable (mimicking the ctransformers callable interface)
    AND has a ``create_chat_completion`` method (mimicking the
    llama-cpp-python interface), so tests don't have to care which
    backend a given code path expects.

    Usage::

        def test_summarization(local_llm_enabled, ...):
            # llm_available() is True here, and any code that calls
            # _call_local_llm gets a fake completion.

    Override the fake response per-test by capturing the fixture and
    setting ``local_llm_enabled.response``:

        def test_x(local_llm_enabled):
            local_llm_enabled.response = "custom output"
            ...
    """
    from mnemosyne.core import local_llm

    class _FakeLLM:
        response = "fake summary"

        # ctransformers-style: instance is callable
        def __call__(self, prompt, *args, **kwargs):
            return self.response

        # llama-cpp-python-style: create_chat_completion
        def create_chat_completion(self, messages, **kwargs):
            return {"choices": [{"message": {"content": self.response}}]}

    fake = _FakeLLM()
    monkeypatch.setattr(local_llm, "_load_llm", lambda: fake, raising=True)
    monkeypatch.setattr(local_llm, "_llm_instance", fake, raising=False)
    monkeypatch.setattr(local_llm, "_llm_available", True, raising=False)
    monkeypatch.setattr(local_llm, "_llm_backend", "llamacpp", raising=False)
    return fake


@pytest.fixture(autouse=True)
def _register_cjk_bigram_for_test_connections(monkeypatch):
    """Register cjk_bigram UDF on raw sqlite3 connections opened during tests.

    BEAM triggers invoke cjk_bigram on episodic and working memory writes.
    Tests frequently create direct sqlite3 connections to seed or manipulate
    test databases; registering the UDF ensures those writes succeed without
    modifying every upstream test file.
    """
    import sqlite3
    from mnemosyne.core.beam import _register_cjk_bigram

    orig_connect = sqlite3.connect

    def _test_connect(*args, **kwargs):
        conn = orig_connect(*args, **kwargs)
        try:
            _register_cjk_bigram(conn)
        except Exception:
            pass
        return conn

    monkeypatch.setattr(sqlite3, "connect", _test_connect)


@pytest.fixture(autouse=True)
def _reset_embedding_init_failure(monkeypatch):
    """Reset the embedding init-failure record around every test.

    _MODEL_INIT_FAILURE is module state: a rate-limit test that records a
    failed load would otherwise make the next tests raise from the 30 s
    cooldown instead of exercising their own paths.
    """
    from mnemosyne.core import embeddings
    monkeypatch.setattr(embeddings, "_MODEL_INIT_FAILURE", None, raising=False)

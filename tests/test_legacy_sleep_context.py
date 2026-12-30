"""The legacy Hermes provider's sleep workers keep the caller's context.

Hermes selects the active profile home in a ``ContextVar``. A plain thread
starts with an empty context, so the auxiliary call inside ``sleep()`` would
resolve another profile's provider.
"""

from __future__ import annotations

import contextvars

import pytest

import hermes_memory_provider
from mnemosyne.core.beam import BeamMemory

PROFILE_HOME = contextvars.ContextVar("profile_home", default="ambient")


@pytest.fixture
def provider(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.delenv("MNEMOSYNE_DATA_DIR", raising=False)
    provider = hermes_memory_provider.MnemosyneMemoryProvider()
    provider.initialize("session", hermes_home=str(tmp_path))
    yield provider
    provider.shutdown()


@pytest.fixture
def seen(monkeypatch):
    homes = []
    monkeypatch.setattr(BeamMemory, "sleep", lambda self, *a, **k: homes.append(PROFILE_HOME.get()) or {})
    token = PROFILE_HOME.set("profile-a")
    yield homes
    PROFILE_HOME.reset(token)


def test_session_end_worker_sees_the_callers_context(provider, seen):
    provider.on_session_end([])

    assert seen == ["profile-a"]


def test_auto_sleep_worker_sees_the_callers_context(provider, seen, monkeypatch):
    sleep_args = {"session_id": provider._beam.session_id, "db_path": provider._beam.db_path}
    monkeypatch.setattr(provider, "_auto_sleep_snapshot_locked", lambda: (1, 1, sleep_args))

    provider._maybe_auto_sleep()

    assert seen == ["profile-a"]

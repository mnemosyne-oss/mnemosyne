"""Failure notes through a host that keeps one hook per plugin. Synthetic data only."""

import gc

import pytest

import mnemosyne_hermes as mh
from mnemosyne_hermes import failure_assist

NOTE = "For connection timeout always retry the network endpoint with exponential backoff."
OTHER = "For connection timeout always lower the synthetic pool size before another attempt."
REQUEST = "Inspect the broken connection"
PRIMARY = {"agent_context": "primary", "platform": "cli"}


class Host:
    """Registering a plugin again replaces the hooks it registered before."""

    def __init__(self):
        self.hooks = {}

    def register_memory_provider(self, provider):
        pass

    def register_hook(self, name, callback):
        self.hooks[name] = callback

    def fail(self, session):
        return self.hooks["transform_tool_result"](
            tool_name="terminal",
            args={},
            result="opaque",
            session_id=session,
            status="error",
            error_type="TimeoutError",
            tool_call_id="synthetic",
        )


@pytest.fixture
def host(monkeypatch, tmp_path):
    from mnemosyne.core import embeddings

    monkeypatch.setattr(embeddings, "available", lambda: False)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("MNEMOSYNE_FAILURE_ASSIST", "1")
    monkeypatch.setattr(failure_assist, "_DEADLINE_SECONDS", 10)
    monkeypatch.setattr(failure_assist, "_live", type(failure_assist._live)())
    monkeypatch.setattr(mh, "_provider", None)
    return Host()


@pytest.fixture
def build(host, tmp_path):
    providers = []

    def make(session, home="home", **init):
        provider = mh.register_memory_provider(host)
        providers.append(provider)
        provider.initialize(session, hermes_home=str(tmp_path / home), **{**PRIMARY, **init})
        assert provider._beam is not None
        return provider

    yield make
    for provider in providers:
        provider.shutdown()


@pytest.fixture(autouse=True)
def ambient_binding(monkeypatch):
    # No per-turn host home here, so each provider answers from its own binding.
    monkeypatch.setattr(mh, "_p1b_current_key", lambda: None)


def _remember(provider, note=NOTE, scope="global"):
    assert provider._beam.remember(
        note, source="preference", scope=scope, importance=0.95, veracity="stated"
    )


def test_last_surviving_hook_serves_every_live_provider(host, build):
    first, second = build("s1"), build("s2")
    _remember(first, NOTE, "session")
    _remember(second, OTHER, "session")
    assert len(host.hooks) == 1
    first.on_turn_start(1, REQUEST)
    second.on_turn_start(1, REQUEST)

    one, two = host.fail("s1"), host.fail("s2")
    assert NOTE in one and OTHER not in one
    assert OTHER in two and NOTE not in two

    # The provider that registered the surviving hook can go away.
    second.shutdown()
    assert host.fail("s2") is None
    first.on_session_switch("s3", reset=True)
    _remember(first, NOTE, "session")
    first.on_turn_start(1, REQUEST)
    assert NOTE in host.fail("s3")


@pytest.mark.parametrize(
    "new_session, switch",
    [
        ("s2", {"reset": True}),  # /new
        ("s0", {}),  # /resume
        ("s1", {"rewound": True}),  # /undo
        ("s2", {"parent_session_id": "s1"}),  # compression
    ],
)
def test_switch_keeps_eligibility_but_not_the_old_turn(host, build, new_session, switch):
    provider = build("s1")
    _remember(provider)
    provider.on_turn_start(1, REQUEST)
    provider.on_session_switch(new_session, **switch)
    assert host.fail("s1") is None and host.fail(new_session) is None
    provider.on_turn_start(2, REQUEST)
    assert NOTE in host.fail(new_session)
    if new_session != "s1":
        assert host.fail("s1") is None


def test_switch_does_not_make_an_ineligible_run_eligible(host, build):
    provider = build("s1", platform="cron")
    _remember(provider)
    provider.on_session_switch("s2", reset=True)
    provider.on_turn_start(1, REQUEST)
    assert host.fail("s2") is None


def test_same_session_under_two_owners_is_refused_until_one_ends(host, build):
    first, second = build("s1", "one"), build("s1", "two")
    _remember(first, NOTE)
    _remember(second, OTHER)
    first.on_turn_start(1, REQUEST)
    second.on_turn_start(1, REQUEST)
    assert host.fail("s1") is None
    second.on_session_switch("s2", reset=True)
    out = host.fail("s1")
    assert NOTE in out and OTHER not in out


def test_stale_or_unknown_turns_are_refused(host, build):
    provider = build("s1")
    _remember(provider)
    provider.on_turn_start(1, REQUEST)
    for session in ("other", "", None):
        assert host.fail(session) is None
    provider._active_session_id = "s2"  # rebound without a new turn
    assert host.fail("s1") is None and host.fail("s2") is None


def test_hook_does_not_keep_an_abandoned_provider_alive(host):
    class Provider:
        _active_session_id = "s1"

        def __init__(self, path):
            self._beam = type("Beam", (), {"session_id": "s1", "db_path": path})()

    provider = Provider("synthetic.db")
    failure_assist.register_hook(host, provider)
    assist = failure_assist.attach(provider)
    assist.arm(PRIMARY)
    assist.start(REQUEST)
    assert len(failure_assist._live) == 1
    del provider, assist
    gc.collect()
    assert len(failure_assist._live) == 0
    assert host.fail("s1") is None


@pytest.mark.parametrize(
    "session, init, labelled",
    [
        ("s1", {}, True),
        ("cron_nightly", {}, False),
        ("s1", {"platform": "cron"}, False),
    ],
)
def test_opting_in_leaves_scheduled_prefetch_as_it_was(build, monkeypatch, session, init, labelled):
    provider = build(session, **init)
    row = {
        "id": "synthetic",
        "content": NOTE,
        "source": "preference",
        "veracity": "stated",
        "score": 0.9,
        "keyword_score": 0.9,
        "importance": 0.9,
    }
    monkeypatch.setattr(provider._beam, "recall", lambda **_: [dict(row)])
    query = "connection timeout network endpoint backoff"
    opted_in = provider.prefetch(query, session_id=session)
    monkeypatch.delenv("MNEMOSYNE_FAILURE_ASSIST")
    baseline = provider.prefetch(query, session_id=session)
    assert NOTE in opted_in and NOTE in baseline
    assert ("[ref " in opted_in) is labelled
    assert (opted_in == baseline) is not labelled

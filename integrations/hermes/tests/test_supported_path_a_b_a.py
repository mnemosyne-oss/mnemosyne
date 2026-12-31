"""Supported-path A→B→A regression (#1050 review, 2026-09-26).

The harness tests in ``test_calltime_bindings.py`` drive the call-time
binding with a recording beam stand-in. This test removes that shortcut and
exercises the SUPPORTED path end to end: the provider is obtained through
``register_memory_provider`` — the #1008 provider-discovery entry the real
gateway uses — while every write lands in a real, file-backed store under
the home that owns the turn.

Scenario (the 2026-09-20 multiplex incident): one process serves homes A and
B. Both initialize; then a turn arrives for A again — WITHOUT re-init — and
writes. Last-initialized-home-wins routing misfiles that write into B's
database while the audit says A. This test must fail against the pre-fix
provider for exactly that reason, and passes when routing resolves the
turn's home at call time.

The only fake is the host itself: ``hermes_constants`` provides the
per-turn home the multiplex host would supply (it is a host module and is
absent under bare pytest). Registration, initialization, dispatch, stores,
and rows are all the real thing.
"""

from __future__ import annotations

import json
import sqlite3
import sys
import types
from contextlib import closing

import pytest

from mnemosyne_hermes import register_memory_provider


# ---------------------------------------------------------------------------
# Fake host: per-turn home, as the multiplex gateway would supply it
# ---------------------------------------------------------------------------

_TURN = {"home": None, "profile": "profile_a"}


def _approval_off(monkeypatch):
    """These tests are not about write approval, and this host has no config to ask."""
    monkeypatch.setitem(register_memory_provider.__globals__, "_write_approval_state", lambda: "off")


@pytest.fixture()
def fake_host(monkeypatch):
    consts = types.ModuleType("hermes_constants")
    consts.get_hermes_home = lambda: _TURN["home"]
    consts.hermes_home_key = lambda home=None: str(home if home is not None else _TURN["home"])
    cli = types.ModuleType("hermes_cli")
    profiles = types.ModuleType("hermes_cli.profiles")
    profiles.get_active_profile_name = lambda: _TURN["profile"]
    cli.profiles = profiles
    monkeypatch.setitem(sys.modules, "hermes_constants", consts)
    monkeypatch.setitem(sys.modules, "hermes_cli", cli)
    monkeypatch.setitem(sys.modules, "hermes_cli.profiles", profiles)
    _approval_off(monkeypatch)
    _TURN["home"] = None
    _TURN["profile"] = "profile_a"
    yield _TURN
    _TURN["home"] = None
    _TURN["profile"] = "profile_a"


class _RegisteringCtx:
    """Records what the supported discovery entry registers, like the host does."""

    def __init__(self):
        self.providers = []

    def register_memory_provider(self, provider):
        self.providers.append(provider)


def _seed_home(tmp_path, name):  # noqa: D401 — layout mirrors what the installer produces
    home = tmp_path / name
    (home / ".hermes").mkdir(parents=True)
    return home


def _store(home):
    """The private store the provider builds for a home (profile banks are
    config-gated and default off — the default path is data/mnemosyne.db)."""
    return home / "mnemosyne" / "data" / "mnemosyne.db"


def _canonical_rows(home):
    db = _store(home)
    if not db.exists():
        return {}
    conn = sqlite3.connect(str(db))
    try:
        return {
            (cat, nm): body
            for cat, nm, body in conn.execute(
                "SELECT category, name, body FROM canonical_facts"
            )
        }
    finally:
        conn.close()


def _write_canonical(provider, name, body):
    resp = json.loads(
        provider.handle_tool_call(
            "mnemosyne_remember_canonical",
            {"category": "regression", "name": name, "body": body},
        )
    )
    assert resp.get("status") in ("created", "unchanged"), resp
    return resp


def test_a_b_a_persona_uses_the_home_recorded_at_initialization(
    tmp_path, fake_host, monkeypatch
):
    homes = {name: _seed_home(tmp_path, f"persona-home-{name}") for name in ("a", "b")}
    for name, home in homes.items():
        persona_file = home / "memory" / "persona.md"
        persona_file.parent.mkdir()
        persona_file.write_text(f"Persona rule for home {name}", encoding="utf-8")
    monkeypatch.delenv("MNEMOSYNE_PERSONA_FILE", raising=False)
    monkeypatch.delenv("HERMES_HOME", raising=False)

    provider = register_memory_provider(_RegisteringCtx())
    provider.PERSONA_ENABLED = True

    for name, home in homes.items():
        fake_host["home"] = str(home)
        fake_host["profile"] = f"profile_{name}"
        provider.initialize(f"sess-{name}", hermes_home=str(home), agent_context="primary")
        assert provider._beam is not None, provider._init_error

    for name in ("a", "b", "a"):
        fake_host["home"] = str(homes[name])
        fake_host["profile"] = f"profile_{name}"
        block = provider.system_prompt_block()
        other = "b" if name == "a" else "a"
        assert f"Persona rule for home {name}" in block
        assert f"Persona rule for home {other}" not in block


@pytest.fixture
def auxiliary_calls(monkeypatch):
    from mnemosyne.core import local_llm

    calls = []

    def complete(**kwargs):
        calls.append(kwargs["task"])
        return {"choices": [{"message": {"content": "The team checks the backup."},
                              "finish_reason": "stop"}]}

    auxiliary = types.ModuleType("agent.auxiliary_client")
    auxiliary.call_llm = complete
    agent = types.ModuleType("agent")
    agent.auxiliary_client = auxiliary
    monkeypatch.setitem(sys.modules, "agent", agent)
    monkeypatch.setitem(sys.modules, "agent.auxiliary_client", auxiliary)
    monkeypatch.setattr(local_llm, "LLM_ENABLED", True)
    monkeypatch.setattr(local_llm, "LLM_BASE_URL", "")
    monkeypatch.setattr(local_llm, "_llm_available", False)
    monkeypatch.setattr(local_llm, "_load_llm", lambda: None)
    return calls


def _set_host_llm_profile(home, enabled):
    (home / "config.yaml").write_text(
        f"memory:\n  mnemosyne:\n    host_llm_enabled: {str(enabled).lower()}\n",
        encoding="utf-8",
    )


def test_initialization_in_another_turn_does_not_change_host_llm_opt_in(
    tmp_path, fake_host, auxiliary_calls,
):
    home_a = _seed_home(tmp_path, "opt-out")
    home_b = _seed_home(tmp_path, "opt-in")
    _set_host_llm_profile(home_a, False)
    _set_host_llm_profile(home_b, True)
    provider = register_memory_provider(_RegisteringCtx())
    fake_host["home"] = str(home_a)
    try:
        provider.initialize("session-a", hermes_home=str(home_a), agent_context="primary")
        beam_a = provider._beam
        assert beam_a is not None, provider._init_error
        # B initializes while the host's read context still belongs to A.
        provider.initialize("session-b", hermes_home=str(home_b), agent_context="primary")
        assert provider._beam is beam_a
        assert beam_a.remember("Atlas will check its blue backup.", source="conversation")
        assert beam_a.sleep(force=True)["llm_used"] == 0
        assert auxiliary_calls == []

        fake_host["home"] = str(home_b)
        beam_b = provider._beam
        assert beam_b is not beam_a
        assert beam_b.remember("Beacon will check its green backup.", source="conversation")
        assert beam_b.sleep(force=True)["llm_used"] == 1
        assert auxiliary_calls
    finally:
        fake_host["home"] = None
        provider.shutdown()


def test_explicit_extraction_uses_the_bound_home_outside_a_turn(
    tmp_path, fake_host, auxiliary_calls, monkeypatch,
):
    home = _seed_home(tmp_path, "bound-opt-out")
    ambient = _seed_home(tmp_path, "ambient-opt-in")
    _set_host_llm_profile(home, False)
    _set_host_llm_profile(ambient, True)
    monkeypatch.setenv("HERMES_HOME", str(ambient))
    provider = register_memory_provider(_RegisteringCtx())
    assert fake_host["home"] is None
    provider.initialize("session-a", hermes_home=str(home), agent_context="primary")
    try:
        assert provider._beam is not None, provider._init_error
        result = json.loads(provider.handle_tool_call("mnemosyne_remember", {
            "content": "Atlas keeps the blue ledger in the north cabinet.", "extract": True,
        }))
        assert result["status"] == "stored", result
        assert auxiliary_calls == []

        _set_host_llm_profile(home, True)
        result = json.loads(provider.handle_tool_call("mnemosyne_remember", {
            "content": "Beacon keeps the green ledger on the top shelf.", "extract": True,
        }))
        assert result["status"] == "stored", result
        assert auxiliary_calls
    finally:
        provider.shutdown()


def test_a_b_a_turns_route_every_write_to_the_turn_home(tmp_path, fake_host):
    home_a = _seed_home(tmp_path, "turn-home-a")
    home_b = _seed_home(tmp_path, "turn-home-b")

    # --- supported registration entry, exactly as provider discovery calls it
    ctx = _RegisteringCtx()
    provider = register_memory_provider(ctx)
    assert ctx.providers == [provider], "provider never reached the host's ctx"

    # --- home A initializes first (turn A)
    fake_host["home"] = str(home_a)
    fake_host["profile"] = "profile_a"
    provider.initialize(
        "sess-a", hermes_home=str(home_a), agent_context="primary",
        agent_identity="profile_a",
    )
    assert provider._beam is not None
    _write_canonical(provider, "a1", "written by the first A turn")

    # --- home B initializes second; under the incident code B wins everything
    fake_host["home"] = str(home_b)
    fake_host["profile"] = "profile_b"
    provider.initialize(
        "sess-b", hermes_home=str(home_b), agent_context="primary",
        agent_identity="profile_b",
    )
    assert provider._beam is not None
    _write_canonical(provider, "b1", "written by the B turn")

    # --- THE A→B→A STEP: a turn arrives for A with no re-init. Pre-fix, this
    # write lands in B's database (last-init-wins ambient slot).
    fake_host["home"] = str(home_a)
    fake_host["profile"] = "profile_a"
    _write_canonical(provider, "a2", "written by the RETURNING A turn")

    rows_a = _canonical_rows(home_a)
    rows_b = _canonical_rows(home_b)

    assert ("regression", "a1") in rows_a, "A lost its first-turn row"
    assert ("regression", "a2") in rows_a, (
        "A→B→A misfile: the returning-A write never reached A's own store "
        "(call-time home routing is broken)"
    )
    assert ("regression", "a2") not in rows_b, (
        "A→B→A misfile: the returning-A write landed in B's database"
    )
    assert ("regression", "b1") in rows_b, "B lost its own row"
    assert ("regression", "b1") not in rows_a, "B's write leaked into A's store"


def test_a_b_a_read_only_policy_follows_the_active_binding(tmp_path, fake_host):
    home_a = _seed_home(tmp_path, "readonly-a")
    home_b = _seed_home(tmp_path, "writable-b")
    provider = register_memory_provider(_RegisteringCtx())
    try:
        fake_host.update(home=str(home_a), profile="profile_a")
        provider.initialize("a", hermes_home=str(home_a), agent_context="cron",
                            read_only_contexts=["cron"])
        beam_a = provider._beam
        assert beam_a is not None
        fact = "The violet otter observatory opens on Thursday."
        assert beam_a.remember(fact, scope="global", importance=0.95)
        before = beam_a.conn.execute(
            "SELECT id, recall_count, last_recalled FROM working_memory ORDER BY id"
        ).fetchall()

        fake_host.update(home=str(home_b), profile="profile_b")
        provider.initialize("b", hermes_home=str(home_b), read_only_contexts=[])
        assert provider.has_tool("mnemosyne_remember")
        _write_canonical(provider, "b", "Writable profile B can store facts.")

        fake_host.update(home=str(home_a), profile="profile_a")
        assert provider._beam is beam_a
        assert not provider.has_tool("mnemosyne_remember")
        write = json.loads(provider.handle_tool_call("mnemosyne_remember", {"content": "Blocked write."}))
        assert "read-only" in write["error"]
        provider.on_memory_write("add", "user", "Blocked mirrored write.")
        query = {"query": "violet otter observatory"}
        recall = json.loads(provider.handle_tool_call("mnemosyne_recall", query))
        assert any(fact in row["content"] for row in recall["results"])
        assert beam_a.conn.execute(
            "SELECT id, recall_count, last_recalled FROM working_memory ORDER BY id"
        ).fetchall() == before
    finally:
        provider.shutdown()


def test_canonical_writes_carry_writer_provenance_at_rest(tmp_path, fake_host):
    home_a = _seed_home(tmp_path, "turn-home-a")
    home_b = _seed_home(tmp_path, "turn-home-b")

    ctx = _RegisteringCtx()
    provider = register_memory_provider(ctx)

    fake_host["home"] = str(home_a)
    fake_host["profile"] = "profile_a"
    provider.initialize(
        "sess-a", hermes_home=str(home_a), agent_context="primary",
        agent_identity="profile_a",
    )
    _write_canonical(provider, "a1", "stamp check A")

    fake_host["home"] = str(home_b)
    fake_host["profile"] = "profile_b"
    provider.initialize(
        "sess-b", hermes_home=str(home_b), agent_context="primary",
        agent_identity="profile_b",
    )
    _write_canonical(provider, "b1", "stamp check B")

    # THE A→B→A STEP, provenance arm (CodeRabbit on 9ae0531): placement of
    # a2 (test above) does not pin its STAMP — a returning-A write could
    # land in A's store wearing B's provenance while both original arms
    # stayed green. Each row is now selected by name, not "latest row".
    fake_host["home"] = str(home_a)
    fake_host["profile"] = "profile_a"
    _write_canonical(provider, "a2", "stamp check returning A")

    expect = {
        home_a: (("a1", "profile_a"), ("a2", "profile_a")),
        home_b: (("b1", "profile_b"),),
    }
    for home, rows in expect.items():
        db = _store(home)
        assert db.exists()
        conn = sqlite3.connect(str(db))
        try:
            cols = {r[1] for r in conn.execute("PRAGMA table_info(canonical_facts)")}
            assert "writer_id" in cols and "writer_home" in cols, (
                "canonical rows carry no writer-provenance columns"
            )
            for name, want_writer in rows:
                row = conn.execute(
                    "SELECT writer_id, writer_home FROM canonical_facts "
                    "WHERE category='regression' AND name=? "
                    "ORDER BY created_at DESC LIMIT 1",
                    (name,),
                ).fetchone()
                assert row is not None, f"{home.name}: {name!r} never landed"
                writer_id, writer_home = row
                assert writer_id == want_writer, (
                    f"{home.name}: row {name!r} written under a {want_writer} "
                    f"turn carries writer_id={writer_id!r} — provenance would "
                    "misattribute the write"
                )
                assert writer_home and str(writer_home) == str(home), (
                    f"{home.name}: writer_home {writer_home!r} does not name "
                    "the writing turn's home"
                )
        finally:
            conn.close()


def test_initialize_reads_and_writes_share_the_new_home_slot(tmp_path, fake_host):
    """#1050 review point 2: mid-init, getters must not read the PREVIOUS
    home's ambient slot while setters target the home under construction.
    Pre-fix, B's bank path inherited A's identity through that skew."""
    home_a = _seed_home(tmp_path, "align-home-a")
    home_b = _seed_home(tmp_path, "align-home-b")

    ctx = _RegisteringCtx()
    provider = register_memory_provider(ctx)

    fake_host["home"] = str(home_a)
    fake_host["profile"] = "profile_a"
    provider.initialize(
        "sess-a", hermes_home=str(home_a), agent_context="primary",
        agent_identity="profile_a",
    )

    # Initialize B WHILE A's turn scope is still current: the exact skew the
    # reviewer probed. Every B binding write must resolve to B's slot.
    fake_host["home"] = str(home_a)
    fake_host["profile"] = "profile_a"
    provider.initialize(
        "sess-b", hermes_home=str(home_b), agent_context="primary",
        agent_identity="profile_b",
    )

    bindings = provider.__dict__["_bindings"]
    b_key = str(home_b)
    assert b_key in bindings, "B's slot was never created — writes went elsewhere"
    assert bindings[b_key]["agent_identity"] == "profile_b", (
        "B's identity landed outside B's slot (read/write skew during init)"
    )
    # Under B's turn, the getter resolves to the very slot the init wrote.
    # Pre-fix this read A's slot entirely: B's bank path inherited A's
    # session/identity through the getter/setter skew.
    fake_host["home"] = str(home_b)
    assert provider._session_id == "hermes_sess-b", (
        "B's reads did not resolve to B's freshly written slot"
    )
    assert bindings[b_key]["session_id"] == "hermes_sess-b"
    # A's slot keeps its own identity untouched by B's init.
    fake_host["home"] = str(home_a)
    assert provider._session_id == "hermes_sess-a"
    # The init routing key must not outlive the init that set it.
    assert provider.__dict__.get("_init_home") is None, (
        "_init_home survived initialization; later writes would be steered "
        "into the last-initialized home's slot"
    )


def test_session_switch_after_later_init_targets_the_turn_home(tmp_path, fake_host):
    """#1050 review point 2 residue probe: after A→B init, an A session
    switch must update A's binding, not the stored B slot."""
    home_a = _seed_home(tmp_path, "switch-home-a")
    home_b = _seed_home(tmp_path, "switch-home-b")

    ctx = _RegisteringCtx()
    provider = register_memory_provider(ctx)

    fake_host["home"] = str(home_a)
    provider.initialize(
        "sess-a", hermes_home=str(home_a), agent_context="primary",
        agent_identity="profile_a",
    )
    fake_host["home"] = str(home_b)
    provider.initialize(
        "sess-b", hermes_home=str(home_b), agent_context="primary",
        agent_identity="profile_b",
    )

    fake_host["home"] = str(home_a)
    provider.on_session_switch("sess-a2")

    bindings = provider.__dict__["_bindings"]
    assert bindings[str(home_a)]["session_id"].endswith("sess-a2"), (
        "the A switch never reached A's slot"
    )
    assert not bindings[str(home_b)]["session_id"].endswith("sess-a2"), (
        "residue steering: the A session switch updated B's stored slot"
    )


@pytest.mark.parametrize("merge_a", [True, False])
def test_shared_recall_uses_active_binding_path_and_merge_setting(tmp_path, fake_host, merge_a):
    provider = register_memory_provider(_RegisteringCtx())
    query = "violet otter observatory"
    facts = {name: f"The violet otter observatory opens on {day}."
             for name, day in (("a", "Monday"), ("b", "Tuesday"))}
    homes = {name: _seed_home(tmp_path, name) for name in facts}

    def activate(name):
        fake_host.update(home=str(homes[name]), profile=f"profile_{name}")

    def call(tool, **args):
        return json.loads(provider.handle_tool_call(tool, args))

    try:
        for name, home in homes.items():
            activate(name)
            provider.initialize(
                name, hermes_home=str(home), shared_surface_path=str(home / "shared.db"),
                shared_surface_read=merge_a if name == "a" else not merge_a,
            )
            result = call("mnemosyne_shared_remember", content=facts[name], importance=0.95)
            assert result.get("status") == "stored_shared", result
            if name == "a":
                provider.initialize(
                    "cron", hermes_home=str(home), agent_context="cron",
                    read_only_contexts=["cron"], shared_surface_path=str(home / "shared.db"),
                    shared_surface_read=merge_a,
                )

        def shared_credit(name):
            with closing(sqlite3.connect(homes[name] / "shared.db")) as connection:
                return connection.execute(
                    "SELECT id, recall_count, last_recalled FROM working_memory ORDER BY id"
                ).fetchall()

        activate("a")
        before_a = shared_credit("a")
        merged = call("mnemosyne_recall", query=query)
        assert merged["shared_surface_read"] is merge_a
        assert [row["content"] for row in merged["results"]] == (
            [f"Surface meta: {facts['a']}"] if merge_a else []
        )
        assert shared_credit("a") == before_a
        explicit = call("mnemosyne_shared_recall", query=query)
        if merge_a:
            assert explicit["shared_db"] == str(homes["a"] / "shared.db")
            assert [row["content"] for row in explicit["results"]] == [f"Surface meta: {facts['a']}"]
        else:
            assert "read-only" in explicit["error"]

        assert shared_credit("a") == before_a
        activate("b")
        before_b = shared_credit("b")
        explicit = call("mnemosyne_shared_recall", query=query)
        assert explicit["shared_db"] == str(homes["b"] / "shared.db")
        assert [row["content"] for row in explicit["results"]] == [f"Surface meta: {facts['b']}"]
        assert shared_credit("b") != before_b
    finally:
        provider.shutdown()

def test_a_b_a_tool_whitelist_follows_cron_binding(tmp_path, fake_host):
    home_a = _seed_home(tmp_path, "allowlist-a")
    home_b = _seed_home(tmp_path, "allowlist-b")
    (home_a / "config.yaml").write_text(
        "memory:\n  mnemosyne:\n    tools: mnemosyne_recall\n", encoding="utf-8"
    )
    provider = register_memory_provider(_RegisteringCtx())
    try:
        fake_host.update(home=str(home_a), profile="profile_a")
        provider.initialize(
            "cron", hermes_home=str(home_a), agent_context="cron", read_only_contexts=["cron"]
        )
        fake_host.update(home=str(home_b), profile="profile_b")
        provider.initialize("primary", hermes_home=str(home_b))
        assert provider.has_tool("mnemosyne_stats")

        fake_host.update(home=str(home_a), profile="profile_a")
        assert [schema["name"] for schema in provider.get_tool_schemas()] == ["mnemosyne_recall"]
        denied = json.loads(provider.handle_tool_call("mnemosyne_stats", {}))
        assert denied["error"] == "Unknown Mnemosyne tool: mnemosyne_stats"
        recall = json.loads(provider.handle_tool_call("mnemosyne_recall", {"query": "otter"}))
        assert "results" in recall
    finally:
        provider.shutdown()


@pytest.mark.parametrize("agent_context", ["primary", "cron"])
def test_failed_binding_keeps_writable_peers_llm_lease(tmp_path, fake_host, monkeypatch, agent_context):
    import mnemosyne_hermes as plugin
    from mnemosyne.core.llm_backends import get_host_llm_backend, set_host_llm_backend

    home_a = _seed_home(tmp_path, "leased-a")
    home_b = _seed_home(tmp_path, "failing-b")
    previous_backend = get_host_llm_backend()
    owners_before = plugin._host_llm_owner_count
    provider = register_memory_provider(_RegisteringCtx())
    try:
        fake_host.update(home=str(home_a), profile="profile_a")
        provider.initialize("primary", hermes_home=str(home_a))
        backend = get_host_llm_backend()
        assert backend is not None
        assert provider._owns_host_llm_backend
        beam_a = provider._beam

        def fail_open(**_kwargs):
            assert get_host_llm_backend() is backend
            raise OSError("Profile database is unavailable")

        monkeypatch.setattr(plugin, "_get_beam_class", lambda: fail_open)
        fake_host.update(home=str(home_b), profile="profile_b")
        provider.initialize(
            "failed-b", hermes_home=str(home_b),
            agent_context=agent_context, read_only_contexts=["cron"],
        )
        assert provider._beam is None
        assert isinstance(provider._init_error, OSError)
        assert provider._owns_host_llm_backend
        assert get_host_llm_backend() is backend

        fake_host.update(home=str(home_a), profile="profile_a")
        assert provider._beam is beam_a
        _write_canonical(provider, "a", "The writable binding is still available.")

        fake_host.update(home=None, profile=None)
        if agent_context == "primary":
            assert provider._beam is beam_a
        else:
            assert provider._beam is None

        provider.shutdown()
        assert not provider._owns_host_llm_backend
        assert plugin._host_llm_owner_count == owners_before
        if owners_before == 0:
            assert get_host_llm_backend() is None
    finally:
        provider.shutdown()
        set_host_llm_backend(previous_backend)


@pytest.mark.parametrize(
    "a_context, b_context, b_read_only",
    [("cron", "subagent", False), ("primary", "cron", True)],
)
def test_initialize_takes_read_only_policy_from_the_new_home(
    tmp_path, fake_host, a_context, b_context, b_read_only
):
    """Home B's skip/open decision must not follow home A's still-active turn."""
    home_a = _seed_home(tmp_path, "policy-home-a")
    home_b = _seed_home(tmp_path, "policy-home-b")
    provider = register_memory_provider(_RegisteringCtx())
    try:
        fake_host["home"] = str(home_a)
        provider.initialize(
            "sess-a", hermes_home=str(home_a), agent_context=a_context,
            read_only_contexts="cron",
        )
        provider.initialize(
            "sess-b", hermes_home=str(home_b), agent_context=b_context,
            read_only_contexts="cron",
        )

        slot = provider.__dict__["_bindings"][str(home_b)]
        assert (slot.get("beam") is not None) is b_read_only
    finally:
        provider.shutdown()


@pytest.mark.parametrize(
    "home_a_isolated, home_b_isolated",
    [(True, False), (False, True)],
)
def test_a_b_a_mixed_profile_isolation_keeps_both_homes_available(
    tmp_path, fake_host, home_a_isolated, home_b_isolated
):
    """Mixed per-home profile_isolation must keep both homes available across turns."""
    home_a = _seed_home(tmp_path, "mixed-iso-a")
    home_b = _seed_home(tmp_path, "mixed-iso-b")
    (home_a / "config.yaml").write_text(
        f"memory:\n  mnemosyne:\n    profile_isolation: {str(home_a_isolated).lower()}\n",
        encoding="utf-8",
    )
    (home_b / "config.yaml").write_text(
        f"memory:\n  mnemosyne:\n    profile_isolation: {str(home_b_isolated).lower()}\n",
        encoding="utf-8",
    )

    provider = register_memory_provider(_RegisteringCtx())
    try:
        fake_host.update(home=str(home_a), profile="profile_a")
        provider.initialize(
            "sess-a",
            hermes_home=str(home_a),
            agent_context="cron",
            agent_identity="profile_a",
            read_only_contexts=["cron"],
            auto_sleep=False,
        )
        beam_a = provider._beam
        memory_a = provider._memory
        assert beam_a is not None
        assert provider._profile_isolation_enabled is home_a_isolated
        assert provider._is_read_only_context() is True
        assert beam_a.remember(
            "Home A amber lighthouse fact.", scope="global", importance=0.95
        )
        before_a = beam_a.conn.execute(
            "SELECT id, recall_count, last_recalled FROM working_memory ORDER BY id"
        ).fetchall()

        # Initialize Home B with opposite profile_isolation via config.yaml (kwarg omitted).
        fake_host.update(home=str(home_b), profile="profile_b")
        provider.initialize(
            "sess-b",
            hermes_home=str(home_b),
            agent_context="primary",
            agent_identity="profile_b",
            read_only_contexts=[],
            auto_sleep=False,
        )
        beam_b = provider._beam
        assert beam_b is not None
        assert beam_b is not beam_a
        assert provider._profile_isolation_enabled is home_b_isolated
        assert provider._is_read_only_context() is False

        # Return to Home A: Beam must stay available and read-only policy intact.
        fake_host.update(home=str(home_a), profile="profile_a")
        assert provider._beam is beam_a
        assert provider._memory is memory_a
        assert provider._profile_isolation_enabled is home_a_isolated
        assert provider._is_read_only_context() is True

        recalled_a = json.loads(
            provider.handle_tool_call("mnemosyne_recall", {"query": "amber lighthouse"})
        )
        assert recalled_a.get("status") != "memory_unavailable", recalled_a
        assert any("amber lighthouse" in row["content"] for row in recalled_a["results"])
        blocked_a = json.loads(
            provider.handle_tool_call("mnemosyne_remember", {"content": "Must be blocked."})
        )
        assert "read-only" in blocked_a["error"]
        assert beam_a.conn.execute(
            "SELECT id, recall_count, last_recalled FROM working_memory ORDER BY id"
        ).fetchall() == before_a

        # Return to Home B: Beam and writable mode must remain intact.
        fake_host.update(home=str(home_b), profile="profile_b")
        assert provider._beam is beam_b
        assert provider._profile_isolation_enabled is home_b_isolated
        assert provider._is_read_only_context() is False
        stored_b = json.loads(
            provider.handle_tool_call(
                "mnemosyne_remember", {"content": "Home B writable memory."}
            )
        )
        assert stored_b["status"] == "stored", stored_b
    finally:
        provider.shutdown()


def test_isolated_init_under_another_homes_turn_selects_new_home_bank(
    tmp_path, fake_host
):
    """Initializing isolated bravo under alpha's turn must select bravo's own bank."""
    alpha = _seed_home(tmp_path, "alpha")
    bravo = _seed_home(tmp_path, "bravo")
    for home in (alpha, bravo):
        (home / "config.yaml").write_text(
            "memory:\n  mnemosyne:\n    profile_isolation: true\n",
            encoding="utf-8",
        )

    provider = register_memory_provider(_RegisteringCtx())
    try:
        fake_host.update(home=str(alpha), profile="default")
        provider.initialize(
            "sess-alpha",
            hermes_home=str(alpha),
            agent_identity="primary",
            auto_sleep=False,
        )
        memory_alpha = provider._memory
        beam_alpha = provider._beam
        assert beam_alpha is not None
        expected_alpha_db = (
            alpha / "mnemosyne" / "data" / "banks" / "alpha" / "mnemosyne.db"
        ).resolve()
        assert beam_alpha.db_path.resolve() == expected_alpha_db

        # Keep alpha's turn active while initializing bravo with generic identity.
        fake_host.update(home=str(alpha), profile="default")
        provider.initialize(
            "sess-bravo",
            hermes_home=str(bravo),
            agent_identity="primary",
            auto_sleep=False,
        )

        # Verify alpha's slot and wrapper remain untouched.
        assert provider._beam is beam_alpha
        assert provider._memory is memory_alpha

        bravo_key = f"{bravo}\x1fdefault"
        slot_bravo = provider.__dict__["_bindings"][bravo_key]
        expected_bravo_db = (
            bravo / "mnemosyne" / "data" / "banks" / "bravo" / "mnemosyne.db"
        ).resolve()
        assert slot_bravo["beam"] is not None
        assert slot_bravo["beam"].db_path.resolve() == expected_bravo_db
    finally:
        provider.shutdown()


@pytest.mark.parametrize("source", ["kwarg", "config_yaml"])
def test_unconfigured_home_inherits_prior_profile_isolation(
    tmp_path, fake_host, source
):
    """A home with no profile_isolation setting inherits the prior default."""
    alpha = _seed_home(tmp_path, "alpha")
    bravo = _seed_home(tmp_path, "bravo")
    charlie = _seed_home(tmp_path, "charlie")

    alpha_kwargs = {}
    if source == "kwarg":
        alpha_kwargs["profile_isolation"] = True
    else:
        (alpha / "config.yaml").write_text(
            "memory:\n  mnemosyne:\n    profile_isolation: true\n",
            encoding="utf-8",
        )
    (charlie / "config.yaml").write_text(
        "memory:\n  mnemosyne:\n    profile_isolation: false\n",
        encoding="utf-8",
    )

    provider = register_memory_provider(_RegisteringCtx())
    try:
        fake_host.update(home=str(alpha), profile="default")
        provider.initialize(
            "sess-alpha",
            hermes_home=str(alpha),
            agent_identity="primary",
            auto_sleep=False,
            **alpha_kwargs,
        )
        beam_alpha = provider._beam
        assert beam_alpha is not None
        expected_alpha_db = (
            alpha / "mnemosyne" / "data" / "banks" / "alpha" / "mnemosyne.db"
        ).resolve()
        assert beam_alpha.db_path.resolve() == expected_alpha_db

        # bravo has no explicit profile_isolation setting and inherits True.
        fake_host.update(home=str(bravo), profile="default")
        provider.initialize(
            "sess-bravo",
            hermes_home=str(bravo),
            agent_identity="primary",
            auto_sleep=False,
        )
        beam_bravo = provider._beam
        assert beam_bravo is not None
        expected_bravo_db = (
            bravo / "mnemosyne" / "data" / "banks" / "bravo" / "mnemosyne.db"
        ).resolve()
        assert beam_bravo.db_path.resolve() == expected_bravo_db

        # charlie explicitly disables profile_isolation and uses its unisolated DB.
        fake_host.update(home=str(charlie), profile="default")
        provider.initialize(
            "sess-charlie",
            hermes_home=str(charlie),
            agent_identity="primary",
            auto_sleep=False,
        )
        beam_charlie = provider._beam
        assert beam_charlie is not None
        expected_charlie_db = (
            charlie / "mnemosyne" / "data" / "mnemosyne.db"
        ).resolve()
        assert beam_charlie.db_path.resolve() == expected_charlie_db

        # Switching back keeps both isolated Beams intact.
        fake_host.update(home=str(alpha), profile="default")
        assert provider._beam is beam_alpha
        assert provider._profile_isolation_enabled is True
        fake_host.update(home=str(bravo), profile="default")
        assert provider._beam is beam_bravo
        assert provider._profile_isolation_enabled is True
    finally:
        provider.shutdown()


def test_concurrent_read_only_init_does_not_hijack_other_threads_turn_binding(
    tmp_path, monkeypatch
):
    """While read-only B initializes on one thread, writable A keeps its own turn slot."""
    import contextvars
    import sys
    import threading
    import types
    from unittest.mock import Mock
    import mnemosyne_hermes as plugin

    home_a = _seed_home(tmp_path, "concurrent-a")
    home_b = _seed_home(tmp_path, "concurrent-b")

    turn_home = contextvars.ContextVar("concurrent_turn_home", default=None)
    turn_profile = contextvars.ContextVar("concurrent_turn_profile", default=None)
    consts = types.ModuleType("hermes_constants")
    consts.get_hermes_home = turn_home.get
    consts.hermes_home_key = lambda home=None: str(
        home if home is not None else turn_home.get()
    )
    cli = types.ModuleType("hermes_cli")
    profiles = types.ModuleType("hermes_cli.profiles")
    profiles.get_active_profile_name = turn_profile.get
    cli.profiles = profiles
    monkeypatch.setitem(sys.modules, "hermes_constants", consts)
    monkeypatch.setitem(sys.modules, "hermes_cli", cli)
    monkeypatch.setitem(sys.modules, "hermes_cli.profiles", profiles)
    _approval_off(monkeypatch)

    provider = register_memory_provider(_RegisteringCtx())
    b_in_init = threading.Event()
    allow_b_finish = threading.Event()
    a_reached_lock = threading.Event()
    thread_errors = []
    real_get_beam = plugin._get_beam_class
    real_ensure_lock = provider._ensure_beam_access_lock
    sleep_beam = Mock()
    sleep_constructor = Mock(return_value=sleep_beam)

    try:
        tok_a_home = turn_home.set(str(home_a))
        tok_a_profile = turn_profile.set("profile_a")
        try:
            provider.initialize(
                "sess-a",
                hermes_home=str(home_a),
                agent_context="primary",
                auto_sleep=False,
            )
            beam_a = provider._beam
            assert beam_a is not None
            expected_db_a = beam_a.db_path
            expected_session_a = beam_a.session_id

            def hooked_get_beam():
                if turn_home.get() == str(home_b):
                    b_in_init.set()
                    assert allow_b_finish.wait(timeout=5)
                    return real_get_beam()
                return sleep_constructor

            monkeypatch.setattr(plugin, "_get_beam_class", hooked_get_beam)

            def init_b():
                th = turn_home.set(str(home_b))
                tp = turn_profile.set("profile_b")
                try:
                    provider.initialize(
                        "cron-b",
                        hermes_home=str(home_b),
                        agent_context="cron",
                        read_only_contexts=["cron"],
                        auto_sleep=False,
                    )
                except BaseException as exc:
                    thread_errors.append(exc)
                finally:
                    turn_profile.reset(tp)
                    turn_home.reset(th)

            thread_b = threading.Thread(target=init_b)
            thread_b.start()
            assert b_in_init.wait(timeout=5)

            # While B is paused mid-initialize(), A's concurrent reads still see A.
            assert provider._is_read_only_context() is False
            assert provider._beam is beam_a
            assert provider.__dict__.get("_init_home") is None
            assert provider.__dict__.get("_init_binding_key") is None

            def hooked_ensure_lock():
                if turn_home.get() == str(home_a):
                    a_reached_lock.set()
                return real_ensure_lock()

            monkeypatch.setattr(provider, "_ensure_beam_access_lock", hooked_ensure_lock)

            def end_a():
                th = turn_home.set(str(home_a))
                tp = turn_profile.set("profile_a")
                try:
                    provider.on_session_end([])
                except BaseException as exc:
                    thread_errors.append(exc)
                finally:
                    turn_profile.reset(tp)
                    turn_home.reset(th)

            thread_a = threading.Thread(target=end_a)
            thread_a.start()
            assert a_reached_lock.wait(timeout=5), (
                "writable home A skipped on_session_end() before acquiring the lock"
            )
            allow_b_finish.set()
            thread_b.join(timeout=5)
            thread_a.join(timeout=5)
            assert not thread_b.is_alive()
            assert not thread_a.is_alive()
            assert not thread_errors, thread_errors

            sleep_constructor.assert_called_once()
            assert sleep_constructor.call_args.kwargs["db_path"] == expected_db_a
            assert sleep_constructor.call_args.kwargs["session_id"] == expected_session_a
            sleep_beam.sleep.assert_called_once_with()
        finally:
            allow_b_finish.set()
            turn_profile.reset(tok_a_profile)
            turn_home.reset(tok_a_home)
    finally:
        provider.shutdown()

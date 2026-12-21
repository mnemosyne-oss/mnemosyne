"""Regression and contract tests for issue #1508: read_only_contexts."""

from __future__ import annotations

import importlib
import json
import sqlite3
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import yaml


EXPECTED_READ_ONLY_TOOLS = frozenset(
    {
        "mnemosyne_get",
        "mnemosyne_graph_query",
        "mnemosyne_model_card",
        "mnemosyne_persona_list",
        "mnemosyne_recall",
        "mnemosyne_recall_canonical",
        "mnemosyne_scratchpad_read",
        "mnemosyne_shared_recall",
        "mnemosyne_shared_stats",
        "mnemosyne_stats",
        "mnemosyne_triple_query",
    }
)


@pytest.fixture(params=["mnemosyne_hermes", "hermes_memory_provider"])
def provider_module(request):
    return importlib.import_module(request.param)


@pytest.fixture
def env_home(tmp_path, monkeypatch):
    home = tmp_path / "hermes"
    data_dir = home / "mnemosyne" / "data"
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("MNEMOSYNE_DATA_DIR", str(data_dir))
    monkeypatch.delenv("MNEMOSYNE_SKIP_CONTEXTS", raising=False)
    monkeypatch.delenv("MNEMOSYNE_READ_ONLY_CONTEXTS", raising=False)
    monkeypatch.setenv("MNEMOSYNE_HOST_LLM_ENABLED", "0")
    monkeypatch.setenv("MNEMOSYNE_NO_EMBEDDINGS", "1")
    monkeypatch.setenv("MNEMOSYNE_LLM_ENABLED", "false")
    from mnemosyne.core.config import MnemosyneConfig
    import mnemosyne.hermes_config as hermes_config

    MnemosyneConfig.reset_instance()
    getattr(hermes_config, "_CONFIG_CACHE", {}).clear()
    return home


@pytest.fixture
def provider(provider_module, env_home):
    inst = provider_module.MnemosyneMemoryProvider()
    yield inst
    inst.shutdown()


def _init(provider, home, *, session_id="sess-1", context="primary", **kwargs):
    provider.initialize(
        session_id,
        hermes_home=str(home),
        profile_isolation=False,
        agent_identity="observatory",
        agent_context=context,
        auto_sleep=False,
        **kwargs,
    )


def _write_hermes_config(home: Path, mnemosyne_cfg: dict) -> None:
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(
        yaml.safe_dump(
            {"memory": {"provider": "mnemosyne", "mnemosyne": mnemosyne_cfg}}
        ),
        encoding="utf-8",
    )


def _assert_read_only_error(
    payload: dict, tool_name: str, expected_context: str = "cron"
) -> None:
    assert payload["status"] == "read_only"
    assert payload["reason_code"] == "read_only_context"
    assert payload["tool"] == tool_name
    assert payload["agent_context"] == expected_context
    assert "read-only in this context" in payload["reason"]
    assert "read-only in this context" in payload["error"]


def _table_counts(db_path: Path) -> dict[str, int]:
    tables = (
        "working_memory",
        "episodic_memory",
        "canonical_facts",
        "triples",
        "graph_edges",
        "scratchpad",
        "memoria_persona",
        "memory_validations",
    )
    conn = sqlite3.connect(str(db_path))
    try:
        existing = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        return {
            table: (
                conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                if table in existing
                else 0
            )
            for table in tables
        }
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# 1. Config registration, defaults, and zero behavior change
# ---------------------------------------------------------------------------


def test_core_config_registers_read_only_contexts_default_empty():
    from mnemosyne.core.config import DEFAULTS, ENV_VAR_MAP

    assert ENV_VAR_MAP["read_only_contexts"] == "MNEMOSYNE_READ_ONLY_CONTEXTS"
    assert DEFAULTS["read_only_contexts"] == ""


def test_provider_config_schema_exposes_read_only_contexts(provider):
    schema = {entry["key"]: entry for entry in provider.get_config_schema()}
    assert "read_only_contexts" in schema
    assert schema["read_only_contexts"]["default"] == ""
    assert "MNEMOSYNE_READ_ONLY_CONTEXTS" in schema["read_only_contexts"]["description"]


def test_default_behavior_unchanged_when_read_only_contexts_empty(provider, env_home):
    assert provider._read_only_contexts == set()
    _init(provider, env_home, session_id="cron-default", context="cron")
    assert provider._beam is None
    payload = json.loads(
        provider.handle_tool_call("mnemosyne_recall", {"query": "telescope"})
    )
    assert payload["status"] == "memory_unavailable"
    assert payload["reason_code"] == "skipped_context"

    _init(provider, env_home, session_id="primary-default", context="primary")
    assert provider._beam is not None
    stored = json.loads(
        provider.handle_tool_call(
            "mnemosyne_remember",
            {
                "content": "Default primary write succeeds.",
                "extract": False,
                "extract_entities": False,
            },
        )
    )
    assert stored["status"] == "stored"


# ---------------------------------------------------------------------------
# 2. All three configuration routes + precedence + normalization
# ---------------------------------------------------------------------------


def test_route_env_var_enables_read_only_cron(provider_module, env_home, monkeypatch):
    monkeypatch.setenv("MNEMOSYNE_READ_ONLY_CONTEXTS", " CRON , SubAgent , ")
    inst = provider_module.MnemosyneMemoryProvider()
    try:
        assert inst._read_only_contexts == {"cron", "subagent"}
        _init(inst, env_home, session_id="cron-env", context="cron")
        assert inst._beam is not None
        assert inst._is_read_only_context() is True
        err = json.loads(
            inst.handle_tool_call("mnemosyne_remember", {"content": "should block"})
        )
        _assert_read_only_error(err, "mnemosyne_remember", "cron")
    finally:
        inst.shutdown()


@pytest.mark.parametrize("configured", [["cron"], "cron, subagent", ["  CRON  "]])
def test_route_hermes_config_yaml_enables_read_only_cron(
    provider, env_home, configured
):
    _write_hermes_config(env_home, {"read_only_contexts": configured})
    _init(provider, env_home, session_id="cron-yaml", context="cron")
    assert provider._beam is not None
    assert provider._is_read_only_context() is True
    err = json.loads(
        provider.handle_tool_call("mnemosyne_remember", {"content": "blocked"})
    )
    _assert_read_only_error(err, "mnemosyne_remember", "cron")


@pytest.mark.parametrize("kwarg_val", [["cron"], ("cron", "cron"), {"CRON"}, "cron"])
def test_route_provider_config_kwarg_enables_read_only_cron(
    provider, env_home, kwarg_val
):
    _init(
        provider,
        env_home,
        session_id="cron-kwarg",
        context="cron",
        read_only_contexts=kwarg_val,
    )
    assert provider._beam is not None
    assert provider._is_read_only_context() is True
    err = json.loads(
        provider.handle_tool_call("mnemosyne_remember", {"content": "blocked"})
    )
    _assert_read_only_error(err, "mnemosyne_remember", "cron")


def test_route_mnemosyne_core_config_yaml_enables_read_only_cron(provider, env_home):
    from mnemosyne.core.config import MnemosyneConfig

    data_dir = env_home / "mnemosyne" / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "config.yaml").write_text(
        "skip_contexts: cron,flush,subagent,background,skill_loop\n"
        "read_only_contexts: cron\n",
        encoding="utf-8",
    )
    MnemosyneConfig.reset_instance()

    _init(provider, env_home, session_id="cron-core-yaml", context="cron")
    assert provider._beam is not None
    assert provider._is_read_only_context() is True
    err = json.loads(
        provider.handle_tool_call("mnemosyne_remember", {"content": "blocked"})
    )
    _assert_read_only_error(err, "mnemosyne_remember", "cron")


def test_precedence_kwargs_over_config_over_env(provider_module, env_home, monkeypatch):
    # Env enables cron -> Hermes config clears to [] -> cron goes back to skipped.
    monkeypatch.setenv("MNEMOSYNE_READ_ONLY_CONTEXTS", "cron")
    _write_hermes_config(env_home, {"read_only_contexts": []})
    inst = provider_module.MnemosyneMemoryProvider()
    try:
        _init(inst, env_home, session_id="cron-p1", context="cron")
        assert inst._beam is None
        payload = json.loads(inst.handle_tool_call("mnemosyne_recall", {"query": "x"}))
        assert payload["status"] == "memory_unavailable"
        assert payload["reason_code"] == "skipped_context"

        # Kwarg overrides Hermes config [] -> cron becomes read-only.
        _init(
            inst,
            env_home,
            session_id="cron-p2",
            context="cron",
            read_only_contexts=["cron"],
        )
        assert inst._beam is not None
        assert inst._is_read_only_context() is True

        # Hermes config enables cron -> kwarg [] clears it -> cron is skipped again.
        _write_hermes_config(env_home, {"read_only_contexts": ["cron"]})
        _init(
            inst,
            env_home,
            session_id="cron-p3",
            context="cron",
            read_only_contexts=[],
        )
        assert inst._beam is None
        payload = json.loads(
            inst.handle_tool_call("mnemosyne_remember", {"content": "x"})
        )
        assert payload["status"] == "memory_unavailable"
        assert payload["reason_code"] == "reset_by_reinit"
    finally:
        inst.shutdown()


def test_standalone_lazy_init_respects_hermes_config_read_only_contexts(env_home):
    from mnemosyne_hermes import MnemosyneMemoryProvider

    _write_hermes_config(env_home, {"read_only_contexts": ["cron"]})
    inst = MnemosyneMemoryProvider()
    try:
        inst._agent_context = "cron"
        inst._hermes_home = str(env_home)
        # Write tool is rejected BEFORE lazy-init creates any DB file.
        err = json.loads(
            inst.handle_tool_call("mnemosyne_remember", {"content": "nope"})
        )
        _assert_read_only_error(err, "mnemosyne_remember", "cron")
        assert inst._beam is None
        assert not list(env_home.rglob("*.db"))

        # Read-only tool lazy-initializes and succeeds.
        stats = json.loads(inst.handle_tool_call("mnemosyne_stats", {}))
        assert stats["provider"] == "mnemosyne"
        assert inst._beam is not None
        assert inst._is_read_only_context() is True
    finally:
        inst.shutdown()


# ---------------------------------------------------------------------------
# 3. Interaction with skip_contexts and non-read-only contexts
# ---------------------------------------------------------------------------


def test_read_only_overrides_default_and_explicit_skip_contexts_without_affecting_others(
    provider, env_home
):
    # Explicit skip_contexts includes both cron and flush; read_only_contexts has cron.
    _init(
        provider,
        env_home,
        session_id="s-cron",
        context="cron",
        skip_contexts=["cron", "flush"],
        read_only_contexts=["cron"],
    )
    assert provider._beam is not None
    assert provider._is_read_only_context() is True

    # flush remains skipped.
    _init(
        provider,
        env_home,
        session_id="s-flush",
        context="flush",
        skip_contexts=["cron", "flush"],
        read_only_contexts=["cron"],
    )
    assert provider._beam is None
    payload = json.loads(provider.handle_tool_call("mnemosyne_stats", {}))
    assert payload["status"] == "memory_unavailable"

    # primary remains full read+write when only cron is read-only.
    _init(
        provider,
        env_home,
        session_id="s-primary",
        context="primary",
        skip_contexts=["cron", "flush"],
        read_only_contexts=["cron"],
    )
    assert provider._beam is not None
    assert provider._is_read_only_context() is False
    stored = json.loads(
        provider.handle_tool_call(
            "mnemosyne_remember",
            {
                "content": "Primary remains writable.",
                "extract": False,
                "extract_entities": False,
            },
        )
    )
    assert stored["status"] == "stored"


def test_primary_can_also_be_placed_in_read_only_contexts(provider, env_home):
    _init(
        provider,
        env_home,
        session_id="s-primary-ro",
        context="primary",
        read_only_contexts=["primary"],
    )
    assert provider._beam is not None
    assert provider._is_read_only_context() is True
    err = json.loads(
        provider.handle_tool_call("mnemosyne_remember", {"content": "blocked"})
    )
    _assert_read_only_error(err, "mnemosyne_remember", "primary")


# ---------------------------------------------------------------------------
# 4. Recall, prefetch, lifecycle hooks, allowlist, fail-closed, DB immutability
# ---------------------------------------------------------------------------


def test_read_only_cron_allows_prefetch_and_all_read_tools_and_blocks_all_writes(
    provider_module, env_home, tmp_path
):
    shared_db = tmp_path / "shared" / "surface.db"

    # Phase 1: Seed real state in a writable primary session.
    writer = provider_module.MnemosyneMemoryProvider()
    try:
        _init(
            writer,
            env_home,
            session_id="shared-session",
            context="primary",
            shared_surface_path=str(shared_db),
            shared_surface_read=True,
        )
        m1 = json.loads(
            writer.handle_tool_call(
                "mnemosyne_remember",
                {
                    "content": "Observatory dome uses brass gears for smooth tracking.",
                    "importance": 0.9,
                    "scope": "global",
                    "extract": False,
                    "extract_entities": False,
                },
            )
        )
        assert m1["status"] == "stored"
        mem_id_1 = m1["memory_id"]

        m2 = json.loads(
            writer.handle_tool_call(
                "mnemosyne_remember",
                {
                    "content": "Backup telescope calibration runs every Tuesday night.",
                    "importance": 0.85,
                    "scope": "global",
                    "extract": False,
                    "extract_entities": False,
                },
            )
        )
        mem_id_2 = m2["memory_id"]

        # Seed canonical, triple, graph edge, scratchpad, shared surface, persona.
        writer._beam.canonical.remember(
            "observatory",
            "project",
            "telescope_optics",
            "Primary mirror diameter is 2.4m.",
        )
        writer.handle_tool_call(
            "mnemosyne_triple_add",
            {"subject": "Observatory", "predicate": "uses", "object": "brass gears"},
        )
        writer.handle_tool_call(
            "mnemosyne_graph_link",
            {
                "source_id": mem_id_1,
                "target_id": mem_id_2,
                "relationship": "related_to",
            },
        )
        writer.handle_tool_call(
            "mnemosyne_scratchpad_write",
            {"content": "Check dome humidity sensor before midnight."},
        )
        shared_res = json.loads(
            writer.handle_tool_call(
                "mnemosyne_shared_remember",
                {
                    "content": "Shared observatory maintenance window is Sunday 02:00 UTC.",
                    "kind": "meta",
                },
            )
        )
        assert shared_res["status"] == "stored_shared"
        shared_id = shared_res["memory_id"]

        persona_res = json.loads(
            writer.handle_tool_call(
                "mnemosyne_persona_promote",
                {"memory_id": mem_id_1, "tier": "permanent", "reason": "core fact"},
            )
        )
        assert persona_res["status"] == "ok"
        persona_id = persona_res["persona_id"]

        primary_db_path = Path(writer._beam.db_path)
    finally:
        writer.shutdown()

    before_primary_counts = _table_counts(primary_db_path)
    before_shared_counts = _table_counts(shared_db)
    assert before_primary_counts["working_memory"] >= 2
    assert before_primary_counts["canonical_facts"] >= 1
    assert before_primary_counts["triples"] >= 1
    assert before_primary_counts["graph_edges"] >= 1
    assert before_primary_counts["scratchpad"] >= 1
    assert before_primary_counts["memoria_persona"] >= 1
    assert before_shared_counts["working_memory"] >= 1

    # Phase 2: Open a read-only cron session against the same database.
    reader = provider_module.MnemosyneMemoryProvider()
    try:
        _init(
            reader,
            env_home,
            session_id="shared-session",
            context="cron",
            read_only_contexts=["cron"],
            reflect_disabled_for_cron=False,  # Ensure read-only itself blocks sleep/session_end
            shared_surface_path=str(shared_db),
            shared_surface_read=True,
        )
        assert reader._beam is not None
        assert reader._audit is None
        assert reader._is_read_only_context() is True

        # System prompt reports active read-only mode (not UNAVAILABLE).
        prompt = reader.system_prompt_block()
        assert "Active" in prompt
        assert "read-only" in prompt.lower()
        assert "UNAVAILABLE" not in prompt

        # Tool schemas and has_tool advertise ONLY the explicit read-only allowlist.
        exposed_names = {s["name"] for s in reader.get_tool_schemas()}
        assert exposed_names == EXPECTED_READ_ONLY_TOOLS
        for name in EXPECTED_READ_ONLY_TOOLS:
            assert reader.has_tool(name) is True
        assert reader.has_tool("mnemosyne_remember") is False
        assert reader.has_tool("mnemosyne_sleep") is False

        # Prefetch recalls existing memories!
        prefetched = reader.prefetch(
            "brass gears observatory dome", session_id="shared-session"
        )
        assert "brass gears" in prefetched

        # Every single allowlisted read-only tool succeeds!
        recall_res = json.loads(
            reader.handle_tool_call("mnemosyne_recall", {"query": "brass gears"})
        )
        assert recall_res["count"] >= 1
        assert any("brass gears" in r["content"] for r in recall_res["results"])

        canon_res = json.loads(
            reader.handle_tool_call(
                "mnemosyne_recall_canonical",
                {"category": "project", "name": "telescope_optics"},
            )
        )
        assert canon_res["found"] is True
        assert "2.4m" in canon_res["result"]["body"]

        get_res = json.loads(
            reader.handle_tool_call("mnemosyne_get", {"memory_id": mem_id_1})
        )
        assert get_res["status"] == "ok"

        stats_res = json.loads(reader.handle_tool_call("mnemosyne_stats", {}))
        assert stats_res["provider"] == "mnemosyne"

        triple_res = json.loads(
            reader.handle_tool_call(
                "mnemosyne_triple_query", {"subject": "Observatory"}
            )
        )
        assert triple_res["count"] >= 1

        graph_res = json.loads(
            reader.handle_tool_call(
                "mnemosyne_graph_query", {"seed_memory_id": mem_id_1}
            )
        )
        assert graph_res["count"] >= 1

        shared_recall = json.loads(
            reader.handle_tool_call(
                "mnemosyne_shared_recall", {"query": "maintenance window"}
            )
        )
        assert shared_recall["count"] >= 1

        shared_stats = json.loads(reader.handle_tool_call("mnemosyne_shared_stats", {}))
        assert shared_stats["provider"] == "mnemosyne_shared"

        scratch_res = json.loads(
            reader.handle_tool_call("mnemosyne_scratchpad_read", {})
        )
        assert scratch_res["entries_count"] >= 1

        card_res = json.loads(
            reader.handle_tool_call("mnemosyne_model_card", {"category": "project"})
        )
        assert "2.4m" in card_res["body"]

        persona_list = json.loads(reader.handle_tool_call("mnemosyne_persona_list", {}))
        assert persona_list["status"] == "ok"
        assert persona_list["count"] >= 1

        # Lifecycle write hooks are all pure no-ops!
        reader.sync_turn(
            "I'm proud of this cron prompt and feeling like an imposter about nothing.",
            "Cron job completed its scheduled status digest successfully.",
            session_id="shared-session",
        )
        assert reader._turn_count == 0
        reader.on_memory_write("add", "user", "Cron should never mirror user memory.")
        reader.on_memory_write(
            "replace", "memory", "Cron should never mirror builtin memory."
        )

        # Spy on sleep to ensure on_session_end and _maybe_auto_sleep never trigger sleep.
        sleep_spy = MagicMock()
        reader._beam.sleep = sleep_spy
        reader.on_session_end([{"role": "user", "content": "cron summary"}])
        assert reader._session_end_thread is None
        reader._maybe_auto_sleep()
        reader._capture_identity_signals("I'm proud of breaking read-only mode")
        sleep_spy.assert_not_called()

        # Every non-allowlisted registered tool is blocked fail-closed with structured read-only error.
        all_registered = {s["name"] for s in provider_module.ALL_TOOL_SCHEMAS}
        blocked_tools = sorted(all_registered - EXPECTED_READ_ONLY_TOOLS)
        assert len(blocked_tools) >= 30

        sample_args = {
            "mnemosyne_remember": {"content": "must not store"},
            "mnemosyne_remember_media": {"source": "/tmp/x.png"},
            "mnemosyne_update": {"memory_id": mem_id_1, "content": "mutated"},
            "mnemosyne_forget": {"memory_id": mem_id_1},
            "mnemosyne_invalidate": {"memory_id": mem_id_1},
            "mnemosyne_validate": {"memory_id": mem_id_1, "action": "attest"},
            "mnemosyne_batch": {
                "dry_run": True,
                "operations": [{"action": "remember", "content": "x"}],
            },
            "mnemosyne_apply_pending": {"pending_ids": ["abc123"]},
            "mnemosyne_import": {"input_path": str(tmp_path / "in.json")},
            "mnemosyne_export": {"output_path": str(tmp_path / "out.json")},
            "mnemosyne_sleep": {"force": True},
            "mnemosyne_resolve_conflicts": {"dry_run": False},
            "mnemosyne_model_refresh": {"action": "list"},
            "mnemosyne_shared_remember": {"content": "must not store shared"},
            "mnemosyne_shared_forget": {"memory_id": shared_id},
            "mnemosyne_remember_canonical": {
                "category": "project",
                "name": "x",
                "body": "y",
            },
            "mnemosyne_forget_canonical": {
                "category": "project",
                "name": "telescope_optics",
            },
            "mnemosyne_task_progress": {"action": "set", "task": "t1", "state": "done"},
            "mnemosyne_triple_add": {"subject": "A", "predicate": "B", "object": "C"},
            "mnemosyne_triple_end": {"subject": "Observatory", "predicate": "uses"},
            "mnemosyne_graph_link": {
                "source_id": mem_id_1,
                "target_id": mem_id_2,
                "relationship": "bad",
            },
            "mnemosyne_scratchpad_write": {"content": "must not write scratchpad"},
            "mnemosyne_scratchpad_clear": {},
            "mnemosyne_persona_promote": {"memory_id": mem_id_2, "tier": "working"},
            "mnemosyne_persona_demote": {"persona_id": persona_id},
            "mnemosyne_persona_reinforce": {"persona_id": persona_id},
            "mnemosyne_sync_push": {},
            "mnemosyne_sync_pull": {},
            "mnemosyne_sync_status": {},
            "mnemosyne_diagnose": {"repair_vec_working": True},
            "mnemosyne_recall_diagnostics": {"reset": True},
        }
        for tool_name in blocked_tools:
            resp = json.loads(
                reader.handle_tool_call(tool_name, sample_args.get(tool_name, {}))
            )
            _assert_read_only_error(resp, tool_name, "cron")

        # Also test mnemosyne_batch with dry_run=False and unknown/future tool names (fail-closed!).
        for extra_tool, extra_args in (
            (
                "mnemosyne_batch",
                {
                    "dry_run": False,
                    "operations": [{"action": "remember", "content": "x"}],
                },
            ),
            ("mnemosyne_future_write_tool", {"content": "future"}),
            ("completely_unknown_tool", {}),
        ):
            resp = json.loads(reader.handle_tool_call(extra_tool, extra_args))
            _assert_read_only_error(resp, extra_tool, "cron")

        # Direct adapter handlers (used by PluginManager registration path) also enforce read-only!
        sync_resp = json.loads(reader._handle_sync_tool("mnemosyne_sync_push", {}))
        _assert_read_only_error(sync_resp, "mnemosyne_sync_push", "cron")
        persona_write_resp = json.loads(
            reader._handle_persona_tool(
                "mnemosyne_persona_promote", {"memory_id": mem_id_2}
            )
        )
        _assert_read_only_error(persona_write_resp, "mnemosyne_persona_promote", "cron")
        persona_read_resp = json.loads(
            reader._handle_persona_tool("mnemosyne_persona_list", {})
        )
        assert persona_read_resp["status"] == "ok"

        # Export file was NOT created.
        assert not (tmp_path / "out.json").exists()
    finally:
        reader.shutdown()

    # Phase 3: Verify ZERO database mutations across every table!
    assert _table_counts(primary_db_path) == before_primary_counts
    assert _table_counts(shared_db) == before_shared_counts


# ---------------------------------------------------------------------------
# 5. Adversarial edge cases
# ---------------------------------------------------------------------------


def test_read_only_intersects_with_tools_whitelist(provider, env_home):
    _write_hermes_config(
        env_home,
        {
            "read_only_contexts": ["cron"],
            "tools": ["mnemosyne_recall", "mnemosyne_remember"],
        },
    )
    _init(provider, env_home, session_id="cron-wl", context="cron")
    assert [s["name"] for s in provider.get_tool_schemas()] == ["mnemosyne_recall"]
    assert provider.has_tool("mnemosyne_recall") is True
    assert provider.has_tool("mnemosyne_remember") is False
    assert provider.has_tool("mnemosyne_stats") is False

    # Write tool blocked with read-only error.
    write_resp = json.loads(
        provider.handle_tool_call("mnemosyne_remember", {"content": "no"})
    )
    _assert_read_only_error(write_resp, "mnemosyne_remember", "cron")

    # Read tool excluded by memory.mnemosyne.tools whitelist stays rejected as unknown.
    disallowed_read = json.loads(provider.handle_tool_call("mnemosyne_stats", {}))
    assert "Unknown Mnemosyne tool" in disallowed_read["error"]


def test_case_whitespace_and_invalid_types_for_read_only_contexts(provider, env_home):
    _init(
        provider,
        env_home,
        session_id="cron-case",
        context="  CRON  ",
        read_only_contexts=[None, "  ", " CrOn "],
    )
    assert provider._beam is not None
    assert provider._read_only_contexts == {"cron"}
    assert provider._is_read_only_context() is True
    err = json.loads(provider.handle_tool_call("mnemosyne_forget", {"memory_id": "x"}))
    _assert_read_only_error(err, "mnemosyne_forget", "cron")

    # Invalid type logs warning and preserves prior read_only_contexts rather than crashing.
    _init(
        provider,
        env_home,
        session_id="cron-invalid",
        context="cron",
        read_only_contexts=12345,
    )
    assert provider._read_only_contexts == {"cron"}
    assert provider._is_read_only_context() is True


def test_uninitialized_object_new_provider_safe_for_read_only_checks(provider_module):
    bare = object.__new__(provider_module.MnemosyneMemoryProvider)
    assert bare._is_read_only_context() is False
    assert bare._is_skipped_context() is False


def test_on_session_end_blocked_for_non_cron_read_only_context(provider, env_home):
    _init(
        provider,
        env_home,
        session_id="subagent-ro",
        context="subagent",
        read_only_contexts=["subagent"],
        reflect_disabled_for_cron=False,
    )
    assert provider._beam is not None
    sleep_spy = MagicMock()
    provider._beam.sleep = sleep_spy
    provider.on_session_end([{"role": "user", "content": "done"}])
    assert provider._session_end_thread is None
    sleep_spy.assert_not_called()


def test_standalone_register_plugin_handlers_enforce_read_only(env_home):
    import mnemosyne_hermes as mh

    registered = {}

    class _FakeCtx:
        def register_memory_provider(self, prov):
            registered["provider"] = prov

        def register_cli_command(self, **kwargs):
            pass

        def register_tool(self, *, name, handler, **kwargs):
            registered[name] = handler

    mh.register(_FakeCtx())
    prov = registered["provider"]
    try:
        _init(
            prov,
            env_home,
            session_id="cron-plugin",
            context="cron",
            read_only_contexts=["cron"],
        )
        for blocked in (
            "mnemosyne_remember",
            "mnemosyne_sync_push",
            "mnemosyne_persona_promote",
        ):
            res = json.loads(registered[blocked]({"content": "x", "memory_id": "m1"}))
            _assert_read_only_error(res, blocked, "cron")
        ok = json.loads(registered["mnemosyne_stats"]({}))
        assert ok["provider"] == "mnemosyne"
    finally:
        prov.shutdown()


def test_reinit_clears_read_only_when_removed_from_config_or_kwargs(provider, env_home):
    _write_hermes_config(env_home, {"read_only_contexts": ["cron"]})
    _init(provider, env_home, session_id="s1", context="cron")
    assert provider._beam is not None
    assert provider._is_read_only_context() is True

    # Removing read_only_contexts from config.yaml reverts cron back to skipped on re-init.
    _write_hermes_config(env_home, {})
    _init(provider, env_home, session_id="s2", context="cron")
    assert provider._beam is None
    assert provider._read_only_contexts == set()

    # Kwarg enables cron read-only; subsequent re-init without kwarg reverts to default skipped.
    _init(
        provider, env_home, session_id="s3", context="cron", read_only_contexts=["cron"]
    )
    assert provider._beam is not None
    assert provider._is_read_only_context() is True
    _init(provider, env_home, session_id="s4", context="cron")
    assert provider._beam is None
    assert provider._read_only_contexts == set()

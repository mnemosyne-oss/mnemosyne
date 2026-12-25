"""Regression and contract tests for issue #1508: read_only_contexts."""

from __future__ import annotations

import importlib
import json
import sqlite3
import sys
import threading
import types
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


def _table_snapshots(db_path: Path) -> dict[str, list[tuple]]:
    """Capture full column-by-column row snapshots across all memory tables."""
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
        snapshots: dict[str, list[tuple]] = {}
        for table in tables:
            if table in existing:
                snapshots[table] = conn.execute(
                    f"SELECT * FROM {table} ORDER BY rowid"
                ).fetchall()
            else:
                snapshots[table] = []
        return snapshots
    finally:
        conn.close()


def _recall_metadata(db_path: Path, table: str = "working_memory") -> dict[str, tuple]:
    conn = sqlite3.connect(str(db_path))
    try:
        return {
            row[0]: (row[1], row[2])
            for row in conn.execute(
                f"SELECT id, recall_count, last_recalled FROM {table} ORDER BY id"
            ).fetchall()
        }
    finally:
        conn.close()


def _provenance_file(db_path: Path) -> Path:
    return Path(f"{db_path}.recall_provenance.jsonl")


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
    provider_module, env_home, tmp_path, monkeypatch
):
    shared_db = tmp_path / "shared" / "surface.db"
    monkeypatch.delenv("MNEMOSYNE_RECALL_PROVENANCE", raising=False)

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
    before_primary_snapshots = _table_snapshots(primary_db_path)
    before_shared_snapshots = _table_snapshots(shared_db)
    assert before_primary_counts["working_memory"] >= 2
    assert before_primary_counts["canonical_facts"] >= 1
    assert before_primary_counts["triples"] >= 1
    assert before_primary_counts["graph_edges"] >= 1
    assert before_primary_counts["scratchpad"] >= 1
    assert before_primary_counts["memoria_persona"] >= 1
    assert before_shared_counts["working_memory"] >= 1
    assert not _provenance_file(primary_db_path).exists()
    assert not _provenance_file(shared_db).exists()

    # Phase 2: Open a read-only cron session against the same database with
    # query provenance logging enabled — read-only calls must emit zero DB
    # row mutations (including recall_count/last_recalled) and zero provenance.
    monkeypatch.setenv("MNEMOSYNE_RECALL_PROVENANCE", "1")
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

        # Also exercise merged shared-surface recall through mnemosyne_recall.
        merged_recall = json.loads(
            reader.handle_tool_call("mnemosyne_recall", {"query": "maintenance window"})
        )
        assert merged_recall["count"] >= 1
        assert any(r.get("shared_surface") for r in merged_recall["results"])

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

    # Phase 3: Verify ZERO database mutations (exact row values, including
    # recall_count and last_recalled) and ZERO recall provenance logs!
    assert _table_counts(primary_db_path) == before_primary_counts
    assert _table_counts(shared_db) == before_shared_counts
    assert _table_snapshots(primary_db_path) == before_primary_snapshots
    assert _table_snapshots(shared_db) == before_shared_snapshots
    assert not _provenance_file(primary_db_path).exists()
    assert not _provenance_file(shared_db).exists()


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


# ---------------------------------------------------------------------------
# 6. Review regression suite: tracking, provenance, home bindings, pre-init
# ---------------------------------------------------------------------------


def test_read_only_suppresses_tracking_and_provenance_while_writable_preserves_them(
    provider_module, env_home, tmp_path, monkeypatch
):
    shared_db = tmp_path / "shared" / "surface.db"
    monkeypatch.delenv("MNEMOSYNE_RECALL_PROVENANCE", raising=False)
    monkeypatch.delenv("MNEMOSYNE_POLYPHONIC_RECALL", raising=False)

    # Seed private + shared memories in a writable primary session.
    writer = provider_module.MnemosyneMemoryProvider()
    try:
        _init(
            writer,
            env_home,
            session_id="tracking-sess",
            context="primary",
            shared_surface_path=str(shared_db),
            shared_surface_read=True,
        )
        m_priv = json.loads(
            writer.handle_tool_call(
                "mnemosyne_remember",
                {
                    "content": "Chronometer quartz crystal resonates at 32768 Hz.",
                    "importance": 0.9,
                    "scope": "global",
                    "extract": False,
                    "extract_entities": False,
                },
            )
        )
        assert m_priv["status"] == "stored"
        priv_id = m_priv["memory_id"]

        m_shared = json.loads(
            writer.handle_tool_call(
                "mnemosyne_shared_remember",
                {
                    "content": "Shared calibration standard is atomic rubidium clock.",
                    "kind": "meta",
                },
            )
        )
        assert m_shared["status"] == "stored_shared"
        shared_id = m_shared["memory_id"]
        primary_db = Path(writer._beam.db_path)
    finally:
        writer.shutdown()

    assert _recall_metadata(primary_db)[priv_id] == (0, None)
    assert _recall_metadata(shared_db)[shared_id] == (0, None)

    monkeypatch.setenv("MNEMOSYNE_RECALL_PROVENANCE", "1")

    # 1. Read-only context (linear + polyphonic): prefetch, private recall,
    # merged shared recall, and explicit shared recall must NOT mutate
    # recall_count/last_recalled and must NOT write provenance files.
    reader = provider_module.MnemosyneMemoryProvider()
    try:
        _init(
            reader,
            env_home,
            session_id="tracking-sess",
            context="cron",
            read_only_contexts=["cron"],
            shared_surface_path=str(shared_db),
            shared_surface_read=True,
        )
        pref = reader.prefetch("Chronometer quartz crystal 32768", session_id="tracking-sess")
        assert "Chronometer" in pref

        priv_res = json.loads(
            reader.handle_tool_call("mnemosyne_recall", {"query": "Chronometer quartz"})
        )
        assert priv_res["count"] >= 1

        merged_res = json.loads(
            reader.handle_tool_call("mnemosyne_recall", {"query": "rubidium clock"})
        )
        assert merged_res["count"] >= 1
        assert any(r.get("shared_surface") for r in merged_res["results"])

        shared_res = json.loads(
            reader.handle_tool_call("mnemosyne_shared_recall", {"query": "rubidium clock"})
        )
        assert shared_res["count"] >= 1

        # Polyphonic read-only recall must also avoid recall_count/last_recalled writes.
        monkeypatch.setenv("MNEMOSYNE_POLYPHONIC_RECALL", "1")
        poly_res = json.loads(
            reader.handle_tool_call("mnemosyne_recall", {"query": "Chronometer quartz"})
        )
        assert poly_res["count"] >= 1
        monkeypatch.delenv("MNEMOSYNE_POLYPHONIC_RECALL", raising=False)
    finally:
        reader.shutdown()

    assert _recall_metadata(primary_db)[priv_id] == (0, None)
    assert _recall_metadata(shared_db)[shared_id] == (0, None)
    assert not _provenance_file(primary_db).exists()
    assert not _provenance_file(shared_db).exists()

    # 2. Writable context: recall tracking and provenance MUST still work.
    writable = provider_module.MnemosyneMemoryProvider()
    try:
        _init(
            writable,
            env_home,
            session_id="tracking-sess",
            context="primary",
            read_only_contexts=["cron"],
            shared_surface_path=str(shared_db),
            shared_surface_read=True,
        )
        pref_w = writable.prefetch("Chronometer quartz crystal 32768", session_id="tracking-sess")
        assert "Chronometer" in pref_w

        priv_w = json.loads(
            writable.handle_tool_call("mnemosyne_recall", {"query": "Chronometer quartz"})
        )
        assert priv_w["count"] >= 1

        shared_w = json.loads(
            writable.handle_tool_call("mnemosyne_shared_recall", {"query": "rubidium clock"})
        )
        assert shared_w["count"] >= 1
    finally:
        writable.shutdown()

    priv_count, priv_last = _recall_metadata(primary_db)[priv_id]
    shared_count, shared_last = _recall_metadata(shared_db)[shared_id]
    assert priv_count >= 2
    assert priv_last is not None
    assert shared_count >= 1
    assert shared_last is not None
    assert _provenance_file(primary_db).exists()
    assert _provenance_file(shared_db).exists()
    primary_prov_before = _provenance_file(primary_db).read_text(encoding="utf-8")
    shared_prov_before = _provenance_file(shared_db).read_text(encoding="utf-8")
    assert "Chronometer" in primary_prov_before
    assert "rubidium" in shared_prov_before

    # 3. A subsequent read-only session must NOT append to existing provenance
    # files or bump already-nonzero recall_count/last_recalled values.
    reader2 = provider_module.MnemosyneMemoryProvider()
    try:
        _init(
            reader2,
            env_home,
            session_id="tracking-sess",
            context="cron",
            read_only_contexts=["cron"],
            shared_surface_path=str(shared_db),
            shared_surface_read=True,
        )
        assert "Chronometer" in reader2.prefetch(
            "Chronometer quartz crystal 32768", session_id="tracking-sess"
        )
        assert json.loads(
            reader2.handle_tool_call("mnemosyne_recall", {"query": "Chronometer quartz"})
        )["count"] >= 1
        assert json.loads(
            reader2.handle_tool_call("mnemosyne_shared_recall", {"query": "rubidium clock"})
        )["count"] >= 1
    finally:
        reader2.shutdown()

    assert _recall_metadata(primary_db)[priv_id] == (priv_count, priv_last)
    assert _recall_metadata(shared_db)[shared_id] == (shared_count, shared_last)
    assert _provenance_file(primary_db).read_text(encoding="utf-8") == primary_prov_before
    assert _provenance_file(shared_db).read_text(encoding="utf-8") == shared_prov_before


def test_render_bank_source_non_tracking_and_skip_provenance(tmp_path, monkeypatch):
    from mnemosyne.core.beam import BeamMemory
    from mnemosyne.core.prefetch import PrefetchProfile, render_bank_source

    monkeypatch.setenv("MNEMOSYNE_NO_EMBEDDINGS", "1")
    monkeypatch.setenv("MNEMOSYNE_RECALL_PROVENANCE", "1")

    db_path = tmp_path / "prefetch.db"
    beam = BeamMemory(session_id="s1", db_path=db_path)
    try:
        mem_id = beam.remember(
            "Barometer calibration uses mercury reference column.",
            source="fact",
            importance=0.9,
            extract=False,
            extract_entities=False,
        )
        profile = PrefetchProfile(name="test-ro")

        block_ro = render_bank_source(
            beam,
            "Barometer calibration mercury",
            "s1",
            profile,
            track_recall=False,
            skip_provenance=True,
        )
        assert "Barometer calibration" in block_ro
        assert _recall_metadata(db_path)[mem_id] == (0, None)
        assert not _provenance_file(db_path).exists()

        block_rw = render_bank_source(
            beam,
            "Barometer calibration mercury",
            "s1",
            profile,
        )
        assert "Barometer calibration" in block_rw
        rc, last = _recall_metadata(db_path)[mem_id]
        assert rc == 1
        assert last is not None
        assert _provenance_file(db_path).exists()
        assert "Barometer" in _provenance_file(db_path).read_text(encoding="utf-8")
    finally:
        beam.conn.close()


def test_pre_init_refresh_tracks_managed_and_clears_on_removal_preserving_kwargs(
    provider_module, env_home
):
    # Case 1: Pre-init discovery loads read_only_contexts: [primary], then operator
    # removes the key before initialize() — primary MUST become writable.
    _write_hermes_config(env_home, {"read_only_contexts": ["primary"]})
    inst = provider_module.MnemosyneMemoryProvider()
    try:
        inst._agent_context = "primary"
        inst._hermes_home = str(env_home)
        pre_tools = {s["name"] for s in inst.get_tool_schemas()}
        assert pre_tools == EXPECTED_READ_ONLY_TOOLS
        assert inst._read_only_contexts == {"primary"}
        assert inst._read_only_contexts_managed == {"primary"}

        # Remove key from config.yaml before initialize().
        _write_hermes_config(env_home, {})
        _init(inst, env_home, session_id="p-clear-1", context="primary")
        assert inst._read_only_contexts == set()
        assert inst._is_read_only_context() is False
        stored = json.loads(
            inst.handle_tool_call(
                "mnemosyne_remember",
                {
                    "content": "Primary write succeeds after config removal.",
                    "extract": False,
                    "extract_entities": False,
                },
            )
        )
        assert stored["status"] == "stored"
    finally:
        inst.shutdown()

    # Case 2: Pre-init discovery loads config, then key is removed BEFORE initialize();
    # a subsequent pre-init refresh clears the managed read-only restriction.
    _write_hermes_config(env_home, {"read_only_contexts": ["primary"]})
    inst2 = provider_module.MnemosyneMemoryProvider()
    try:
        inst2._agent_context = "primary"
        inst2._hermes_home = str(env_home)
        assert inst2.has_tool("mnemosyne_remember") is False
        assert inst2._read_only_contexts == {"primary"}

        _write_hermes_config(env_home, {})
        assert inst2.has_tool("mnemosyne_remember") is True
        assert inst2._read_only_contexts == set()
        assert inst2._read_only_contexts_managed == set()
    finally:
        inst2.shutdown()

    # Case 3: Explicit kwargs overrides are preserved across refreshes even when
    # config.yaml disagrees or has the key removed.
    _write_hermes_config(env_home, {"read_only_contexts": ["cron"]})
    inst3 = provider_module.MnemosyneMemoryProvider()
    try:
        # Explicit [] overrides config ["cron"] -> cron is skipped (beam=None).
        _init(
            inst3,
            env_home,
            session_id="kw-empty",
            context="cron",
            read_only_contexts=[],
        )
        assert inst3._beam is None
        assert inst3._is_read_only_context() is False
        assert inst3.has_tool("mnemosyne_remember") is True

        # Explicit ["primary"] survives config key removal.
        _init(
            inst3,
            env_home,
            session_id="kw-primary",
            context="primary",
            read_only_contexts=["primary"],
        )
        _write_hermes_config(env_home, {})
        assert inst3._is_read_only_context() is True
        assert inst3.has_tool("mnemosyne_remember") is False
        err = json.loads(
            inst3.handle_tool_call("mnemosyne_remember", {"content": "blocked"})
        )
        _assert_read_only_error(err, "mnemosyne_remember", "primary")
    finally:
        inst3.shutdown()


def test_mnemosyne_hermes_home_binding_a_b_a_preserves_read_only_policy(
    tmp_path, monkeypatch
):
    from mnemosyne.core.config import MnemosyneConfig
    import mnemosyne.hermes_config as hermes_config
    from mnemosyne_hermes import register_memory_provider

    monkeypatch.delenv("MNEMOSYNE_SKIP_CONTEXTS", raising=False)
    monkeypatch.delenv("MNEMOSYNE_READ_ONLY_CONTEXTS", raising=False)
    monkeypatch.delenv("MNEMOSYNE_DATA_DIR", raising=False)
    monkeypatch.delenv("HERMES_HOME", raising=False)
    monkeypatch.setenv("MNEMOSYNE_HOST_LLM_ENABLED", "0")
    monkeypatch.setenv("MNEMOSYNE_NO_EMBEDDINGS", "1")
    monkeypatch.setenv("MNEMOSYNE_LLM_ENABLED", "false")
    MnemosyneConfig.reset_instance()
    getattr(hermes_config, "_CONFIG_CACHE", {}).clear()

    turn = {"home": None, "profile": "profile_a"}
    consts = types.ModuleType("hermes_constants")
    consts.get_hermes_home = lambda: turn["home"]
    consts.hermes_home_key = lambda home=None: str(
        home if home is not None else turn["home"]
    )
    cli = types.ModuleType("hermes_cli")
    profiles = types.ModuleType("hermes_cli.profiles")
    profiles.get_active_profile_name = lambda: turn["profile"]
    cli.profiles = profiles
    monkeypatch.setitem(sys.modules, "hermes_constants", consts)
    monkeypatch.setitem(sys.modules, "hermes_cli", cli)
    monkeypatch.setitem(sys.modules, "hermes_cli.profiles", profiles)

    home_a = tmp_path / "home-a"
    home_b = tmp_path / "home-b"
    home_c = tmp_path / "home-c-uninitialized"
    (home_a / ".hermes").mkdir(parents=True)
    (home_b / ".hermes").mkdir(parents=True)

    # Seed one memory in Home A before opening A as read-only.
    class _Ctx:
        def __init__(self):
            self.providers = []

        def register_memory_provider(self, prov):
            self.providers.append(prov)

    seeder = register_memory_provider(_Ctx())
    try:
        turn["home"] = str(home_a)
        turn["profile"] = "profile_a"
        seeder.initialize(
            "sess-a",
            hermes_home=str(home_a),
            agent_context="primary",
            agent_identity="profile_a",
            profile_isolation=False,
            auto_sleep=False,
        )
        seeded = json.loads(
            seeder.handle_tool_call(
                "mnemosyne_remember",
                {
                    "content": "Home A telescope uses sapphire bearings.",
                    "importance": 0.9,
                    "scope": "global",
                    "extract": False,
                    "extract_entities": False,
                },
            )
        )
        assert seeded["status"] == "stored"
        home_a_db = Path(seeder._beam.db_path)
    finally:
        seeder.shutdown()

    before_a_snapshots = _table_snapshots(home_a_db)
    monkeypatch.setenv("MNEMOSYNE_RECALL_PROVENANCE", "1")

    provider = register_memory_provider(_Ctx())
    try:
        # 1. Initialize Home A in primary with read_only_contexts=["primary"].
        turn["home"] = str(home_a)
        turn["profile"] = "profile_a"
        provider.initialize(
            "sess-a",
            hermes_home=str(home_a),
            agent_context="primary",
            agent_identity="profile_a",
            profile_isolation=False,
            auto_sleep=False,
            read_only_contexts=["primary"],
        )
        assert provider._beam is not None
        assert provider._is_read_only_context() is True

        # 2. Initialize Home B in primary with read_only_contexts=[] (writable).
        turn["home"] = str(home_b)
        turn["profile"] = "profile_b"
        provider.initialize(
            "sess-b",
            hermes_home=str(home_b),
            agent_context="primary",
            agent_identity="profile_b",
            profile_isolation=False,
            auto_sleep=False,
            read_only_contexts=[],
        )
        assert provider._beam is not None
        assert provider._is_read_only_context() is False
        home_b_db = Path(provider._beam.db_path)

        # 3. Return to Home A WITHOUT reinitialization — A MUST stay read-only!
        turn["home"] = str(home_a)
        turn["profile"] = "profile_a"
        assert provider._is_read_only_context() is True
        assert provider._read_only_contexts == {"primary"}
        assert {s["name"] for s in provider.get_tool_schemas()} == EXPECTED_READ_ONLY_TOOLS
        assert provider.has_tool("mnemosyne_remember") is False
        assert "read-only" in provider.system_prompt_block().lower()

        for tool_name, tool_args in (
            ("mnemosyne_remember", {"content": "must not write to A"}),
            (
                "mnemosyne_remember_canonical",
                {"category": "regression", "name": "leak", "body": "bad"},
            ),
            ("mnemosyne_sync_push", {}),
            ("mnemosyne_persona_promote", {"memory_id": seeded["memory_id"]}),
        ):
            resp = json.loads(provider.handle_tool_call(tool_name, tool_args))
            _assert_read_only_error(resp, tool_name, "primary")

        # Lifecycle hooks on returning A are no-ops.
        provider.sync_turn(
            "I'm proud of sneaking a turn into Home A.",
            "Assistant response that must not persist.",
            session_id="sess-a",
        )
        provider.on_memory_write("add", "user", "Must not mirror into Home A.")
        sleep_spy = MagicMock()
        provider._beam.sleep = sleep_spy
        provider.on_session_end([{"role": "user", "content": "done"}])
        sleep_spy.assert_not_called()

        # Recall and prefetch on returning A succeed with zero mutation & zero provenance!
        pref_a = provider.prefetch("sapphire bearings telescope", session_id="sess-a")
        assert "sapphire bearings" in pref_a
        rec_a = json.loads(
            provider.handle_tool_call("mnemosyne_recall", {"query": "sapphire bearings"})
        )
        assert rec_a["count"] >= 1
        assert _table_snapshots(home_a_db) == before_a_snapshots
        assert not _provenance_file(home_a_db).exists()

        # 4. Switch back to Home B — B remains writable!
        turn["home"] = str(home_b)
        turn["profile"] = "profile_b"
        assert provider._is_read_only_context() is False
        assert provider.has_tool("mnemosyne_remember") is True
        stored_b = json.loads(
            provider.handle_tool_call(
                "mnemosyne_remember",
                {
                    "content": "Home B observatory uses titanium mounts.",
                    "importance": 0.9,
                    "scope": "global",
                    "extract": False,
                    "extract_entities": False,
                },
            )
        )
        assert stored_b["status"] == "stored"
        rec_b = json.loads(
            provider.handle_tool_call("mnemosyne_recall", {"query": "titanium mounts"})
        )
        assert rec_b["count"] >= 1
        assert _provenance_file(home_b_db).exists()
        assert _table_snapshots(home_a_db) == before_a_snapshots

        # 5. Uninitialized Home C fails closed as memory_unavailable (never inherits A's read-only!).
        turn["home"] = str(home_c)
        turn["profile"] = "profile_c"
        uninit_resp = json.loads(
            provider.handle_tool_call("mnemosyne_remember", {"content": "unknown"})
        )
        assert uninit_resp["status"] == "memory_unavailable"
        assert uninit_resp["reason_code"] == "never_initialized"

        # 6. Cross-context A (cron read-only via config) -> B (primary writable) -> A.
        home_d = tmp_path / "home-d-cron"
        (home_d / ".hermes").mkdir(parents=True)
        _write_hermes_config(home_d, {"read_only_contexts": ["cron"]})
        turn["home"] = str(home_d)
        turn["profile"] = "profile_d"
        provider.initialize(
            "sess-d",
            hermes_home=str(home_d),
            agent_context="cron",
            agent_identity="profile_d",
            profile_isolation=False,
            auto_sleep=False,
        )
        assert provider._beam is not None
        assert provider._is_read_only_context() is True

        # Switch to Home B (primary writable), then back to Home D (cron read-only).
        turn["home"] = str(home_b)
        turn["profile"] = "profile_b"
        assert provider._is_read_only_context() is False

        turn["home"] = str(home_d)
        turn["profile"] = "profile_d"
        assert provider._is_read_only_context() is True
        err_d = json.loads(
            provider.handle_tool_call("mnemosyne_remember", {"content": "blocked"})
        )
        _assert_read_only_error(err_d, "mnemosyne_remember", "cron")

        # 7. Out-of-turn ambient fallback stays read-only after a failed init on another home.
        # Make Home D the live ambient, then trigger a non-transient init failure on Home E.
        import mnemosyne_hermes as mh

        home_e = tmp_path / "home-e-corrupt"
        (home_e / ".hermes").mkdir(parents=True)
        orig_get_beam = mh._get_beam_class

        def _failing_beam_class():
            base = orig_get_beam()

            class _CorruptForE(base):
                def __init__(self, *a, db_path=None, **kw):
                    if db_path is not None and "home-e-corrupt" in str(db_path):
                        raise sqlite3.OperationalError("simulated corrupt store")
                    super().__init__(*a, db_path=db_path, **kw)

            return _CorruptForE

        monkeypatch.setattr(mh, "_get_beam_class", _failing_beam_class)
        turn["home"] = str(home_e)
        turn["profile"] = "profile_e"
        provider.initialize(
            "sess-e",
            hermes_home=str(home_e),
            agent_context="primary",
            agent_identity="profile_e",
            profile_isolation=False,
            auto_sleep=False,
            read_only_contexts=[],
        )
        monkeypatch.setattr(mh, "_get_beam_class", orig_get_beam)
        assert provider._init_error is not None

        # Out-of-turn fallback restores Home D's ambient beam AND preserves D's read-only policy!
        turn["home"] = None
        assert provider._beam is not None
        assert provider._is_read_only_context() is True
        err_ambient = json.loads(
            provider.handle_tool_call("mnemosyne_remember", {"content": "blocked"})
        )
        _assert_read_only_error(err_ambient, "mnemosyne_remember", "cron")
    finally:
        provider.shutdown()


def test_concurrent_reinit_to_read_only_blocks_in_flight_write_under_beam_lock(
    env_home,
):
    from mnemosyne_hermes import MnemosyneMemoryProvider

    inst = MnemosyneMemoryProvider()
    try:
        _init(inst, env_home, session_id="race-1", context="primary")
        db_path = Path(inst._beam.db_path)
        before_counts = _table_counts(db_path)

        # Hold the Beam access lock, let a writable handle_tool_call pass its
        # pre-lock fast-path guard and block waiting for the lock, then switch
        # the provider to read-only before releasing the lock.
        result_holder: dict[str, str] = {}
        orig_ensure_lock = inst._ensure_beam_access_lock
        lock = orig_ensure_lock()
        entering_lock = threading.Event()
        real_lock_ref = [lock]

        class _NotifyingLock:
            def __enter__(self):
                entering_lock.set()
                real_lock_ref[0].acquire()
                return self

            def __exit__(self, exc_type, exc, tb):
                real_lock_ref[0].release()
                return False

        lock.acquire()
        try:
            inst._ensure_beam_access_lock = lambda: _NotifyingLock()
            worker = threading.Thread(
                target=lambda: result_holder.__setitem__(
                    "resp",
                    inst.handle_tool_call(
                        "mnemosyne_remember",
                        {
                            "content": "In-flight write racing with read-only switch.",
                            "extract": False,
                            "extract_entities": False,
                        },
                    ),
                )
            )
            worker.start()
            assert entering_lock.wait(timeout=2.0)
            # Re-initialize to read-only while holding the Beam lock (re-entrant).
            inst._ensure_beam_access_lock = orig_ensure_lock
            _init(
                inst,
                env_home,
                session_id="race-2",
                context="primary",
                read_only_contexts=["primary"],
            )
        finally:
            lock.release()

        worker.join(timeout=5.0)
        assert not worker.is_alive()
        payload = json.loads(result_holder["resp"])
        _assert_read_only_error(payload, "mnemosyne_remember", "primary")
        assert _table_counts(db_path) == before_counts

        # Also verify sync_turn rechecks read-only under the Beam lock.
        _init(inst, env_home, session_id="race-sync-1", context="primary")
        before_sync_counts = _table_counts(db_path)
        sync_entering = threading.Event()

        class _SyncNotifyingLock:
            def __enter__(self):
                sync_entering.set()
                real_lock_ref[0].acquire()
                return self

            def __exit__(self, exc_type, exc, tb):
                real_lock_ref[0].release()
                return False

        lock.acquire()
        try:
            inst._ensure_beam_access_lock = lambda: _SyncNotifyingLock()
            sync_worker = threading.Thread(
                target=lambda: inst.sync_turn(
                    "In-flight user turn racing with read-only reinit.",
                    "In-flight assistant response.",
                    session_id="race-sync-1",
                )
            )
            sync_worker.start()
            assert sync_entering.wait(timeout=2.0)
            inst._ensure_beam_access_lock = orig_ensure_lock
            _init(
                inst,
                env_home,
                session_id="race-sync-2",
                context="primary",
                read_only_contexts=["primary"],
            )
        finally:
            lock.release()

        sync_worker.join(timeout=5.0)
        assert not sync_worker.is_alive()
        assert _table_counts(db_path) == before_sync_counts
    finally:
        inst.shutdown()


def test_env_read_only_contexts_survives_released_core_without_env_var_map(
    provider_module, env_home, monkeypatch
):
    """Released Core 4.0.0-4.2.5 lacks read_only_contexts in ENV_VAR_MAP/DEFAULTS."""
    import mnemosyne.core.config as core_config

    monkeypatch.delitem(core_config.ENV_VAR_MAP, "read_only_contexts", raising=False)
    monkeypatch.delitem(core_config.DEFAULTS, "read_only_contexts", raising=False)
    core_config.MnemosyneConfig.reset_instance()

    # 1. MNEMOSYNE_READ_ONLY_CONTEXTS=primary must survive pre-init refresh AND initialize()
    # even when Core's ENV_VAR_MAP has no read_only_contexts entry (_read_config_key -> None).
    monkeypatch.setenv("MNEMOSYNE_READ_ONLY_CONTEXTS", "primary")
    inst = provider_module.MnemosyneMemoryProvider()
    try:
        inst._agent_context = "primary"
        inst._hermes_home = str(env_home)
        assert inst._read_config_key("read_only_contexts") is None
        assert inst._read_only_contexts == {"primary"}

        # Pre-init refresh must NOT clear the env-sourced read-only restriction.
        assert inst.has_tool("mnemosyne_remember") is False
        assert {s["name"] for s in inst.get_tool_schemas()} == EXPECTED_READ_ONLY_TOOLS
        assert inst._read_only_contexts == {"primary"}

        # initialize() must NOT clear it either.
        _init(inst, env_home, session_id="old-core-env", context="primary")
        assert inst._is_read_only_context() is True
        assert inst._read_only_contexts == {"primary"}
        blocked = json.loads(
            inst.handle_tool_call("mnemosyne_remember", {"content": "must stay blocked"})
        )
        _assert_read_only_error(blocked, "mnemosyne_remember", "primary")

        # Explicit YAML override (read_only_contexts: []) still wins over env var.
        _write_hermes_config(env_home, {"read_only_contexts": []})
        _init(inst, env_home, session_id="old-core-yaml-override", context="primary")
        assert inst._is_read_only_context() is False
        assert inst._read_only_contexts == set()

        # Removing YAML key falls back to env var again.
        _write_hermes_config(env_home, {})
        _init(inst, env_home, session_id="old-core-env-restored", context="primary")
        assert inst._is_read_only_context() is True
        assert inst._read_only_contexts == {"primary"}

        # Explicit kwarg override still wins over env var.
        _init(
            inst,
            env_home,
            session_id="old-core-kwarg-override",
            context="primary",
            read_only_contexts=[],
        )
        assert inst._is_read_only_context() is False

        # Unsetting the env var clears managed read_only_contexts on initialize().
        monkeypatch.delenv("MNEMOSYNE_READ_ONLY_CONTEXTS", raising=False)
        _init(inst, env_home, session_id="old-core-env-unset", context="primary")
        assert inst._is_read_only_context() is False
        assert inst._read_only_contexts == set()
    finally:
        inst.shutdown()

    # 2. Direct mock where _read_config_key returns None: pre-init refresh keeps env var,
    # and unsetting env var clears managed pre-init restriction.
    monkeypatch.setenv("MNEMOSYNE_READ_ONLY_CONTEXTS", "primary")
    inst2 = provider_module.MnemosyneMemoryProvider()
    try:
        inst2._agent_context = "primary"
        inst2._hermes_home = str(env_home)
        monkeypatch.setattr(inst2, "_read_config_key", lambda _k: None)
        assert inst2.has_tool("mnemosyne_remember") is False
        assert inst2._read_only_contexts == {"primary"}

        monkeypatch.delenv("MNEMOSYNE_READ_ONLY_CONTEXTS", raising=False)
        assert inst2.has_tool("mnemosyne_remember") is True
        assert inst2._read_only_contexts == set()
    finally:
        inst2.shutdown()


def test_mnemosyne_hermes_init_reads_target_home_profile_isolation_yaml(
    tmp_path, monkeypatch
):
    """Initializing Home B reads Home B's YAML profile_isolation before _init_binding_key exists."""
    from mnemosyne.core.config import MnemosyneConfig
    import mnemosyne.hermes_config as hermes_config
    from mnemosyne_hermes import _p1b_binding_key, register_memory_provider

    monkeypatch.delenv("MNEMOSYNE_SKIP_CONTEXTS", raising=False)
    monkeypatch.delenv("MNEMOSYNE_READ_ONLY_CONTEXTS", raising=False)
    monkeypatch.delenv("MNEMOSYNE_DATA_DIR", raising=False)
    monkeypatch.delenv("HERMES_HOME", raising=False)
    monkeypatch.setenv("MNEMOSYNE_HOST_LLM_ENABLED", "0")
    monkeypatch.setenv("MNEMOSYNE_NO_EMBEDDINGS", "1")
    monkeypatch.setenv("MNEMOSYNE_LLM_ENABLED", "false")
    MnemosyneConfig.reset_instance()
    getattr(hermes_config, "_CONFIG_CACHE", {}).clear()

    turn = {"home": None, "profile": "profile_a"}
    consts = types.ModuleType("hermes_constants")
    consts.get_hermes_home = lambda: turn["home"]
    consts.hermes_home_key = lambda home=None: str(
        home if home is not None else turn["home"]
    )
    cli = types.ModuleType("hermes_cli")
    profiles = types.ModuleType("hermes_cli.profiles")
    profiles.get_active_profile_name = lambda: turn["profile"]
    cli.profiles = profiles
    monkeypatch.setitem(sys.modules, "hermes_constants", consts)
    monkeypatch.setitem(sys.modules, "hermes_cli", cli)
    monkeypatch.setitem(sys.modules, "hermes_cli.profiles", profiles)

    home_a = tmp_path / "home-a"
    home_b = tmp_path / "home-b"
    home_c = tmp_path / "home-c"
    _write_hermes_config(home_a, {"profile_isolation": False})
    _write_hermes_config(home_b, {"profile_isolation": True})
    _write_hermes_config(
        home_c, {"profile_isolation": True, "read_only_contexts": ["primary"]}
    )

    class _Ctx:
        def register_memory_provider(self, _prov):
            pass

    provider = register_memory_provider(_Ctx())
    try:
        # 1. Initialize Home A with isolation OFF (from YAML, no kwarg).
        turn["home"] = str(home_a)
        turn["profile"] = "profile_a"
        provider.initialize(
            "sess-a",
            hermes_home=str(home_a),
            agent_context="primary",
            agent_identity="profile_a",
            auto_sleep=False,
        )
        assert provider._profile_isolation_enabled is False
        assert str(home_a) in provider._bindings

        # 2. Initialize Home B OUT-OF-TURN with profile_isolation: true in YAML (no kwarg).
        # Before fix, _resolve_profile_isolation() read Home A's config before _init_binding_key
        # was set, creating a non-isolated slot for Home B and causing canonical_owner_mismatch.
        turn["home"] = None
        turn["profile"] = "profile_b"
        provider.initialize(
            "sess-b",
            hermes_home=str(home_b),
            agent_context="primary",
            agent_identity="profile_b",
            auto_sleep=False,
        )
        isolated_b_key = _p1b_binding_key(str(home_b), "profile_b", True)
        assert provider._profile_isolation_enabled is True
        assert isolated_b_key in provider._bindings
        assert str(home_b) not in provider._bindings
        slot_b = provider._bindings[isolated_b_key]
        assert slot_b["beam"] is not None
        assert slot_b["agent_identity"] == "profile_b"
        assert slot_b.get("policy_initialized") is True

        # Canonical write in-turn for Home B must succeed (no canonical_owner_mismatch).
        turn["home"] = str(home_b)
        turn["profile"] = "profile_b"
        canon_resp = json.loads(
            provider.handle_tool_call(
                "mnemosyne_remember_canonical",
                {
                    "category": "identity",
                    "name": "observatory_home_b",
                    "body": "Home B isolated canonical fact.",
                },
            )
        )
        assert canon_resp.get("reason_code") != "canonical_owner_mismatch"
        assert canon_resp.get("status") in ("stored", "created", "updated", "ok")

        # 3. Also test IN-TURN init for Home C when Home A was previously initialized
        # (isolation off -> Home C YAML isolation on + read_only_contexts: [primary]).
        # First re-init Home A so _profile_isolation_enabled is False again.
        turn["home"] = str(home_a)
        turn["profile"] = "profile_a"
        provider.initialize(
            "sess-a-2",
            hermes_home=str(home_a),
            agent_context="primary",
            agent_identity="profile_a",
            auto_sleep=False,
        )
        assert provider._profile_isolation_enabled is False

        turn["home"] = str(home_c)
        turn["profile"] = "profile_c"
        provider.initialize(
            "sess-c",
            hermes_home=str(home_c),
            agent_context="primary",
            agent_identity="profile_c",
            auto_sleep=False,
        )
        isolated_c_key = _p1b_binding_key(str(home_c), "profile_c", True)
        assert provider._profile_isolation_enabled is True
        assert isolated_c_key in provider._bindings
        assert str(home_c) not in provider._bindings
        assert provider._bindings[isolated_c_key]["agent_identity"] == "profile_c"
        assert provider._is_read_only_context() is True
        blocked_c = json.loads(
            provider.handle_tool_call("mnemosyne_remember", {"content": "blocked on C"})
        )
        _assert_read_only_error(blocked_c, "mnemosyne_remember", "primary")
    finally:
        provider.shutdown()


def test_persona_and_sync_direct_handlers_recheck_read_only_under_lock(
    provider_module, env_home, monkeypatch
):
    """Direct persona and sync handlers must synchronize read-only checks with initialize()."""
    mod_name = provider_module.__name__
    inst = provider_module.MnemosyneMemoryProvider()
    try:
        _init(inst, env_home, session_id="lock-persona-1", context="primary")

        persona_calls: list[tuple[str, dict]] = []

        class _FakePersonaAdapter:
            def __init__(self, beam_instance=None, *_args, **_kwargs):
                self.beam = beam_instance

            def handle_tool_call(self, tool_name, args):
                persona_calls.append((tool_name, args))
                return json.dumps({"status": "ok"})

        fake_persona_mod = types.ModuleType(f"{mod_name}.persona_adapter")
        setattr(fake_persona_mod, "PersonaAdapter", _FakePersonaAdapter)
        monkeypatch.setitem(sys.modules, f"{mod_name}.persona_adapter", fake_persona_mod)

        # 1. _handle_persona_tool must acquire _ensure_beam_access_lock() across read-only
        # check, adapter construction, and dispatch.
        orig_beam_lock = inst._ensure_beam_access_lock
        real_beam_lock = orig_beam_lock()
        entering_persona_lock = threading.Event()
        persona_resp: dict[str, str] = {}

        class _NotifyingBeamLock:
            def __enter__(self):
                entering_persona_lock.set()
                real_beam_lock.acquire()
                return self

            def __exit__(self, exc_type, exc, tb):
                real_beam_lock.release()
                return False

        real_beam_lock.acquire()
        try:
            inst._ensure_beam_access_lock = lambda: _NotifyingBeamLock()
            worker = threading.Thread(
                target=lambda: persona_resp.__setitem__(
                    "resp",
                    inst._handle_persona_tool(
                        "mnemosyne_persona_promote", {"memory_id": "m1"}
                    ),
                )
            )
            worker.start()
            assert entering_persona_lock.wait(timeout=2.0), (
                "_handle_persona_tool did not acquire _ensure_beam_access_lock()"
            )
            inst._ensure_beam_access_lock = orig_beam_lock
            _init(
                inst,
                env_home,
                session_id="lock-persona-2",
                context="primary",
                read_only_contexts=["primary"],
            )
        finally:
            real_beam_lock.release()

        worker.join(timeout=5.0)
        assert not worker.is_alive()
        _assert_read_only_error(
            json.loads(persona_resp["resp"]), "mnemosyne_persona_promote", "primary"
        )
        assert persona_calls == []

        # 2. _handle_sync_tool must recheck read-only under _ensure_surface_adapter_lock()
        # before dispatching so a concurrent read-only re-init blocks in-flight writes.
        _init(inst, env_home, session_id="lock-sync-1", context="primary")
        sync_calls: list[tuple[str, dict]] = []

        class _FakeSyncAdapter:
            def __init__(self, beam, *_args, **_kwargs):
                self.beam = beam

            def handle_tool_call(self, tool_name, args):
                sync_calls.append((tool_name, args))
                return json.dumps({"status": "ok"})

            def shutdown(self):
                pass

        fake_sync_mod = types.ModuleType(f"{mod_name}.sync_adapter")
        setattr(fake_sync_mod, "SyncAdapter", _FakeSyncAdapter)
        monkeypatch.setitem(sys.modules, f"{mod_name}.sync_adapter", fake_sync_mod)

        orig_surface_lock = inst._ensure_surface_adapter_lock
        real_surface_lock = orig_surface_lock()
        entering_surface_lock = threading.Event()
        sync_resp: dict[str, str] = {}

        class _NotifyingSurfaceLock:
            def __enter__(self):
                entering_surface_lock.set()
                real_surface_lock.acquire()
                return self

            def __exit__(self, exc_type, exc, tb):
                real_surface_lock.release()
                return False

        real_surface_lock.acquire()
        try:
            inst._ensure_surface_adapter_lock = lambda: _NotifyingSurfaceLock()
            sync_worker = threading.Thread(
                target=lambda: sync_resp.__setitem__(
                    "resp", inst._handle_sync_tool("mnemosyne_sync_push", {})
                )
            )
            sync_worker.start()
            assert entering_surface_lock.wait(timeout=2.0)
            inst._ensure_surface_adapter_lock = orig_surface_lock
            _init(
                inst,
                env_home,
                session_id="lock-sync-2",
                context="primary",
                read_only_contexts=["primary"],
            )
        finally:
            real_surface_lock.release()

        sync_worker.join(timeout=5.0)
        assert not sync_worker.is_alive()
        _assert_read_only_error(
            json.loads(sync_resp["resp"]), "mnemosyne_sync_push", "primary"
        )
        assert sync_calls == []

        # 3. Legacy module-level persona & sync closures in mnemosyne_hermes.
        if mod_name == "mnemosyne_hermes":
            _init(inst, env_home, session_id="lock-legacy-1", context="primary")
            monkeypatch.setattr(provider_module, "_provider", inst)
            monkeypatch.setattr(provider_module, "_persona_adapter", None)
            monkeypatch.setattr(provider_module, "_sync_adapter", None)

            legacy_persona_handler = provider_module._get_persona_handler(
                "mnemosyne_persona_promote"
            )
            entering_legacy_persona = threading.Event()
            legacy_persona_resp: dict[str, str] = {}

            class _NotifyingLegacyBeamLock:
                def __enter__(self):
                    entering_legacy_persona.set()
                    real_beam_lock.acquire()
                    return self

                def __exit__(self, exc_type, exc, tb):
                    real_beam_lock.release()
                    return False

            real_beam_lock.acquire()
            try:
                inst._ensure_beam_access_lock = lambda: _NotifyingLegacyBeamLock()
                lp_worker = threading.Thread(
                    target=lambda: legacy_persona_resp.__setitem__(
                        "resp", legacy_persona_handler({"memory_id": "m2"})
                    )
                )
                lp_worker.start()
                assert entering_legacy_persona.wait(timeout=2.0), (
                    "legacy _get_persona_handler did not acquire _ensure_beam_access_lock()"
                )
                inst._ensure_beam_access_lock = orig_beam_lock
                _init(
                    inst,
                    env_home,
                    session_id="lock-legacy-2",
                    context="primary",
                    read_only_contexts=["primary"],
                )
            finally:
                real_beam_lock.release()

            lp_worker.join(timeout=5.0)
            assert not lp_worker.is_alive()
            _assert_read_only_error(
                json.loads(legacy_persona_resp["resp"]),
                "mnemosyne_persona_promote",
                "primary",
            )
            assert persona_calls == []
            assert provider_module._persona_adapter is None

            # Legacy _get_sync_handler also rechecks read-only under surface adapter lock.
            _init(inst, env_home, session_id="lock-legacy-sync-1", context="primary")
            legacy_sync_handler = provider_module._get_sync_handler("mnemosyne_sync_push")
            entering_legacy_sync = threading.Event()
            legacy_sync_resp: dict[str, str] = {}

            class _NotifyingLegacySurfaceLock:
                def __enter__(self):
                    entering_legacy_sync.set()
                    real_surface_lock.acquire()
                    return self

                def __exit__(self, exc_type, exc, tb):
                    real_surface_lock.release()
                    return False

            real_surface_lock.acquire()
            try:
                inst._ensure_surface_adapter_lock = lambda: _NotifyingLegacySurfaceLock()
                ls_worker = threading.Thread(
                    target=lambda: legacy_sync_resp.__setitem__(
                        "resp", legacy_sync_handler({})
                    )
                )
                ls_worker.start()
                assert entering_legacy_sync.wait(timeout=2.0)
                inst._ensure_surface_adapter_lock = orig_surface_lock
                _init(
                    inst,
                    env_home,
                    session_id="lock-legacy-sync-2",
                    context="primary",
                    read_only_contexts=["primary"],
                )
            finally:
                real_surface_lock.release()

            ls_worker.join(timeout=5.0)
            assert not ls_worker.is_alive()
            _assert_read_only_error(
                json.loads(legacy_sync_resp["resp"]), "mnemosyne_sync_push", "primary"
            )
            assert sync_calls == []
    finally:
        inst.shutdown()


def test_consolidation_workers_abort_if_reinitialized_read_only_before_acquiring_lock(
    provider_module, env_home, monkeypatch
):
    """Scheduled session-end and auto-sleep workers must abort if context flips read-only/skipped."""
    inst = provider_module.MnemosyneMemoryProvider()
    try:
        _init(inst, env_home, session_id="cons-race-1", context="primary")
        stored = json.loads(
            inst.handle_tool_call(
                "mnemosyne_remember",
                {
                    "content": "Consolidation race memory payload.",
                    "importance": 0.8,
                    "scope": "global",
                    "extract": False,
                    "extract_entities": False,
                },
            )
        )
        assert stored["status"] == "stored"
        db_path = Path(inst._beam.db_path)

        # Helper: capture deferred worker thread instead of running it immediately so we
        # deterministically model the window before the worker acquires beam_lock.
        captured_workers: list[tuple] = []

        class _DeferredThread:
            def __init__(self, target=None, args=(), kwargs=None, daemon=None):
                self._target = target
                self._args = args
                self._kwargs = kwargs or {}
                self.daemon = daemon

            def start(self):
                captured_workers.append((self._target, self._args, self._kwargs))

            def join(self, timeout=None):
                pass

            def is_alive(self):
                return False

        # 1. on_session_end scheduled while writable -> re-init read-only before worker runs.
        with monkeypatch.context() as mp:
            mp.setattr(provider_module.threading, "Thread", _DeferredThread)
            inst.on_session_end([{"role": "user", "content": "done"}])
        assert len(captured_workers) == 1

        _init(
            inst,
            env_home,
            session_id="cons-race-ro",
            context="primary",
            read_only_contexts=["primary"],
        )
        before_ro_snapshots = _table_snapshots(db_path)

        sleep_calls: list[dict] = []

        class _SpyBeam:
            def __init__(self, **kwargs):
                sleep_calls.append(kwargs)

            def sleep(self):
                sleep_calls.append({"called_sleep": True})
                return {}

        target, args, kwargs = captured_workers.pop()
        with monkeypatch.context() as mp:
            mp.setattr(provider_module, "_get_beam_class", lambda: _SpyBeam)
            t = threading.Thread(target=target, args=args, kwargs=kwargs)
            t.start()
            t.join(timeout=5.0)
            assert not t.is_alive()
        assert sleep_calls == [], f"session-end worker ran after read-only re-init: {sleep_calls}"
        assert _table_snapshots(db_path) == before_ro_snapshots

        # 2. on_session_end scheduled while writable -> re-init skipped context before worker runs.
        _init(inst, env_home, session_id="cons-race-2", context="primary")
        with monkeypatch.context() as mp:
            mp.setattr(provider_module.threading, "Thread", _DeferredThread)
            inst.on_session_end([{"role": "user", "content": "done"}])
        assert len(captured_workers) == 1

        _init(inst, env_home, session_id="cons-race-skip", context="subagent")
        assert inst._is_skipped_context() is True
        target, args, kwargs = captured_workers.pop()
        with monkeypatch.context() as mp:
            mp.setattr(provider_module, "_get_beam_class", lambda: _SpyBeam)
            t = threading.Thread(target=target, args=args, kwargs=kwargs)
            t.start()
            t.join(timeout=5.0)
            assert not t.is_alive()
        assert sleep_calls == [], f"session-end worker ran after skipped re-init: {sleep_calls}"

        # 3. _maybe_auto_sleep scheduled while writable -> re-init read-only before worker runs.
        _init(inst, env_home, session_id="cons-auto-1", context="primary")
        inst._auto_sleep_threshold = 0
        monkeypatch.setattr(inst._beam, "get_working_stats", lambda: {"total": 10})
        monkeypatch.setattr(inst._beam, "_count_unconsolidated_before", lambda _c: 5)
        with monkeypatch.context() as mp:
            mp.setattr(provider_module.threading, "Thread", _DeferredThread)
            inst._maybe_auto_sleep()
        assert len(captured_workers) == 1

        _init(
            inst,
            env_home,
            session_id="cons-auto-ro",
            context="primary",
            read_only_contexts=["primary"],
        )
        target, args, kwargs = captured_workers.pop()
        with monkeypatch.context() as mp:
            mp.setattr(provider_module, "_get_beam_class", lambda: _SpyBeam)
            t = threading.Thread(target=target, args=args, kwargs=kwargs)
            t.start()
            t.join(timeout=5.0)
            assert not t.is_alive()
        assert sleep_calls == [], f"auto-sleep worker ran after read-only re-init: {sleep_calls}"

        # 4. Multi-home out-of-turn case (mnemosyne_hermes): Home A schedules session-end
        # consolidation while writable, Home A is re-initialized as read-only, then Home B
        # is initialized as writable (moving _ambient_key to Home B) -> Home A's worker
        # must STILL abort instead of writing to Home A!
        if provider_module.__name__ == "mnemosyne_hermes":
            consts = types.ModuleType("hermes_constants")
            consts.get_hermes_home = lambda: None  # out-of-turn
            consts.hermes_home_key = lambda home=None: str(home)
            monkeypatch.setitem(sys.modules, "hermes_constants", consts)

            home_a = env_home.parent / "cons-home-a"
            home_b = env_home.parent / "cons-home-b"
            (home_a / ".hermes").mkdir(parents=True, exist_ok=True)
            (home_b / ".hermes").mkdir(parents=True, exist_ok=True)
            inst._reflect_calls_this_session = 0
            _init(inst, home_a, session_id="cons-a-1", context="primary")
            with monkeypatch.context() as mp:
                mp.setattr(provider_module.threading, "Thread", _DeferredThread)
                inst.on_session_end([{"role": "user", "content": "done"}])
            assert len(captured_workers) == 1

            _init(
                inst,
                home_a,
                session_id="cons-a-ro",
                context="primary",
                read_only_contexts=["primary"],
            )
            _init(
                inst,
                home_b,
                session_id="cons-b-rw",
                context="primary",
                read_only_contexts=[],
            )
            assert str(home_a) in inst._bindings and str(home_b) in inst._bindings
            assert inst.__dict__["_ambient_key"] == str(home_b)
            assert inst._is_read_only_context() is False  # ambient is now writable Home B

            target, args, kwargs = captured_workers.pop()
            with monkeypatch.context() as mp:
                mp.setattr(provider_module, "_get_beam_class", lambda: _SpyBeam)
                t = threading.Thread(target=target, args=args, kwargs=kwargs)
                t.start()
                t.join(timeout=5.0)
                assert not t.is_alive()
            assert sleep_calls == [], (
                f"Home A session-end worker ran after Home A became read-only: {sleep_calls}"
            )
    finally:
        inst.shutdown()


@pytest.mark.parametrize(
    ("home_a_isolated", "home_b_isolated"),
    [
        pytest.param(True, False, id="a-isolated-then-b-non-isolated"),
        pytest.param(False, True, id="a-non-isolated-then-b-isolated"),
    ],
)
def test_mnemosyne_hermes_mixed_home_profile_isolation_preserves_beam_and_read_only_policy(
    tmp_path, monkeypatch, home_a_isolated, home_b_isolated
):
    """Mixed per-home profile_isolation must preserve each home's Beam and read-only policy."""
    from mnemosyne.core.config import MnemosyneConfig
    import mnemosyne.hermes_config as hermes_config
    from mnemosyne_hermes import register_memory_provider

    monkeypatch.delenv("MNEMOSYNE_SKIP_CONTEXTS", raising=False)
    monkeypatch.delenv("MNEMOSYNE_READ_ONLY_CONTEXTS", raising=False)
    monkeypatch.delenv("MNEMOSYNE_DATA_DIR", raising=False)
    monkeypatch.delenv("HERMES_HOME", raising=False)
    monkeypatch.setenv("MNEMOSYNE_HOST_LLM_ENABLED", "0")
    monkeypatch.setenv("MNEMOSYNE_NO_EMBEDDINGS", "1")
    monkeypatch.setenv("MNEMOSYNE_LLM_ENABLED", "false")
    MnemosyneConfig.reset_instance()
    getattr(hermes_config, "_CONFIG_CACHE", {}).clear()

    turn = {"home": None, "profile": "profile_a"}
    consts = types.ModuleType("hermes_constants")
    consts.get_hermes_home = lambda: turn["home"]
    consts.hermes_home_key = lambda home=None: str(
        home if home is not None else turn["home"]
    )
    cli = types.ModuleType("hermes_cli")
    profiles = types.ModuleType("hermes_cli.profiles")
    profiles.get_active_profile_name = lambda: turn["profile"]
    cli.profiles = profiles
    monkeypatch.setitem(sys.modules, "hermes_constants", consts)
    monkeypatch.setitem(sys.modules, "hermes_cli", cli)
    monkeypatch.setitem(sys.modules, "hermes_cli.profiles", profiles)

    home_a = tmp_path / "mixed-home-a"
    home_b = tmp_path / "mixed-home-b"

    # Seed Home A with a real memory while writable so read-only recall can observe it.
    _write_hermes_config(home_a, {"profile_isolation": home_a_isolated})

    class _Ctx:
        def register_memory_provider(self, _prov):
            pass

    seeder = register_memory_provider(_Ctx())
    try:
        turn["home"] = str(home_a)
        turn["profile"] = "profile_a"
        seeder.initialize(
            "seed-a",
            hermes_home=str(home_a),
            agent_context="primary",
            agent_identity="profile_a",
            auto_sleep=False,
        )
        stored_a = json.loads(
            seeder.handle_tool_call(
                "mnemosyne_remember",
                {
                    "content": "Quartz clockwork keeps Home A telescope synchronized.",
                    "importance": 0.9,
                    "scope": "global",
                    "extract": False,
                    "extract_entities": False,
                },
            )
        )
        assert stored_a["status"] == "stored"
        home_a_db = Path(seeder._beam.db_path)
    finally:
        seeder.shutdown()

    before_a_snapshots = _table_snapshots(home_a_db)

    # Configure Home A as read-only primary, Home B as writable primary with opposite isolation.
    _write_hermes_config(
        home_a,
        {"profile_isolation": home_a_isolated, "read_only_contexts": ["primary"]},
    )
    _write_hermes_config(
        home_b,
        {"profile_isolation": home_b_isolated, "read_only_contexts": []},
    )

    provider = register_memory_provider(_Ctx())
    try:
        # Initialize Home A first, then Home B with opposite profile_isolation.
        turn["home"] = str(home_a)
        turn["profile"] = "profile_a"
        provider.initialize(
            "sess-a",
            hermes_home=str(home_a),
            agent_context="primary",
            agent_identity="profile_a",
            auto_sleep=False,
        )
        beam_a = provider._beam
        assert beam_a is not None
        assert provider._is_read_only_context() is True
        assert provider._profile_isolation_enabled is home_a_isolated

        turn["home"] = str(home_b)
        turn["profile"] = "profile_b"
        provider.initialize(
            "sess-b",
            hermes_home=str(home_b),
            agent_context="primary",
            agent_identity="profile_b",
            auto_sleep=False,
        )
        beam_b = provider._beam
        assert beam_b is not None
        assert beam_b is not beam_a
        assert provider._is_read_only_context() is False
        assert provider._profile_isolation_enabled is home_b_isolated

        # Return to Home A: both Beam availability AND read-only policy MUST hold!
        turn["home"] = str(home_a)
        turn["profile"] = "profile_a"
        assert provider._beam is beam_a
        assert provider._profile_isolation_enabled is home_a_isolated
        assert provider._canonical_owner() == "profile_a"
        assert provider._is_read_only_context() is True

        recalled_a = json.loads(
            provider.handle_tool_call("mnemosyne_recall", {"query": "quartz clockwork"})
        )
        assert recalled_a.get("status") != "memory_unavailable", recalled_a
        assert recalled_a["count"] >= 1
        assert any("Quartz clockwork" in r["content"] for r in recalled_a["results"])

        blocked_a = json.loads(
            provider.handle_tool_call("mnemosyne_remember", {"content": "must be read-only"})
        )
        _assert_read_only_error(blocked_a, "mnemosyne_remember", "primary")

        # Return to Home B: Beam and writable mode MUST still work!
        turn["home"] = str(home_b)
        turn["profile"] = "profile_b"
        assert provider._beam is beam_b
        assert provider._profile_isolation_enabled is home_b_isolated
        assert provider._canonical_owner() == "profile_b"
        assert provider._is_read_only_context() is False

        stored_b = json.loads(
            provider.handle_tool_call(
                "mnemosyne_remember",
                {
                    "content": "Home B accepts writable memories independently.",
                    "importance": 0.8,
                    "scope": "global",
                    "extract": False,
                    "extract_entities": False,
                },
            )
        )
        assert stored_b["status"] == "stored"
        home_b_db = Path(beam_b.db_path)
    finally:
        provider.shutdown()

    # Home A's DB must have ZERO mutations; Home B's DB must have its new row.
    assert _table_snapshots(home_a_db) == before_a_snapshots
    assert _table_counts(home_b_db)["working_memory"] >= 1


def test_persona_adapter_rebuilds_when_active_beam_changes_across_homes(
    tmp_path, monkeypatch
):
    """Cached PersonaAdapter must rebuild when active Beam changes (provider + legacy + root)."""
    import mnemosyne_hermes
    import hermes_memory_provider
    from mnemosyne.core.config import MnemosyneConfig
    import mnemosyne.hermes_config as hermes_config

    monkeypatch.delenv("MNEMOSYNE_SKIP_CONTEXTS", raising=False)
    monkeypatch.delenv("MNEMOSYNE_READ_ONLY_CONTEXTS", raising=False)
    monkeypatch.delenv("MNEMOSYNE_DATA_DIR", raising=False)
    monkeypatch.delenv("HERMES_HOME", raising=False)
    monkeypatch.setenv("MNEMOSYNE_HOST_LLM_ENABLED", "0")
    monkeypatch.setenv("MNEMOSYNE_NO_EMBEDDINGS", "1")
    monkeypatch.setenv("MNEMOSYNE_LLM_ENABLED", "false")
    MnemosyneConfig.reset_instance()
    getattr(hermes_config, "_CONFIG_CACHE", {}).clear()

    turn = {"home": None, "profile": "default"}
    consts = types.ModuleType("hermes_constants")
    consts.get_hermes_home = lambda: turn["home"]
    consts.hermes_home_key = lambda home=None: str(
        home if home is not None else turn["home"]
    )
    cli = types.ModuleType("hermes_cli")
    profiles = types.ModuleType("hermes_cli.profiles")
    profiles.get_active_profile_name = lambda: turn["profile"]
    cli.profiles = profiles
    monkeypatch.setitem(sys.modules, "hermes_constants", consts)
    monkeypatch.setitem(sys.modules, "hermes_cli", cli)
    monkeypatch.setitem(sys.modules, "hermes_cli.profiles", profiles)

    home_a = tmp_path / "persona-home-a"
    home_b = tmp_path / "persona-home-b"
    _write_hermes_config(
        home_a, {"profile_isolation": False, "read_only_contexts": ["primary"]}
    )
    _write_hermes_config(
        home_b, {"profile_isolation": False, "read_only_contexts": []}
    )

    def _persona_rows(db_path: Path) -> list[tuple]:
        conn = sqlite3.connect(str(db_path))
        try:
            return conn.execute(
                "SELECT tier, content, source_memory_id, promotion_reason "
                "FROM memoria_persona ORDER BY id"
            ).fetchall()
        finally:
            conn.close()

    def _seed_same_id(beam, mem_id: str, content: str) -> None:
        beam.conn.execute(
            "INSERT OR REPLACE INTO working_memory (id, content, source, scope) "
            "VALUES (?, ?, 'user', 'global')",
            (mem_id, content),
        )
        beam.conn.commit()

    # 1. Provider-bound _handle_persona_tool: A (read-only read) -> B (writable promote) -> A read -> B read
    provider = mnemosyne_hermes.MnemosyneMemoryProvider()
    try:
        turn["home"] = str(home_a)
        provider.initialize(
            "persona-a",
            hermes_home=str(home_a),
            agent_context="primary",
            agent_identity="agent_a",
            auto_sleep=False,
        )
        beam_a = provider._beam
        db_a = Path(beam_a.db_path)
        _seed_same_id(beam_a, "shared-mem-1", "Home A read-only memory")

        turn["home"] = str(home_b)
        provider.initialize(
            "persona-b",
            hermes_home=str(home_b),
            agent_context="primary",
            agent_identity="agent_b",
            auto_sleep=False,
        )
        beam_b = provider._beam
        db_b = Path(beam_b.db_path)
        _seed_same_id(beam_b, "shared-mem-1", "Home B writable memory")
        _seed_same_id(beam_b, "shared-mem-2", "Home B legacy writable memory")
        _seed_same_id(beam_a, "shared-mem-2", "Home A legacy read-only memory")

        # Turn 1: Read-only Home A reads persona_list (populates cached adapter).
        turn["home"] = str(home_a)
        list_a_1 = json.loads(
            provider.handle_tool_call("mnemosyne_persona_list", {})
        )
        assert list_a_1["status"] == "ok"
        assert list_a_1["count"] == 0

        # Turn 2: Writable Home B promotes shared-mem-1 — MUST land in Home B, NOT Home A!
        turn["home"] = str(home_b)
        promote_b = json.loads(
            provider.handle_tool_call(
                "mnemosyne_persona_promote",
                {
                    "memory_id": "shared-mem-1",
                    "tier": "permanent",
                    "reason": "home-b-promote",
                },
            )
        )
        assert promote_b["status"] == "ok", promote_b

        assert _persona_rows(db_a) == [], (
            f"Read-only Home A's memoria_persona was mutated by Home B: {_persona_rows(db_a)}"
        )
        assert _persona_rows(db_b) == [
            ("permanent", "Home B writable memory", "shared-mem-1", "home-b-promote")
        ]

        # Turn 3: Home A reads again -> still 0 rows!
        turn["home"] = str(home_a)
        list_a_2 = json.loads(
            provider.handle_tool_call("mnemosyne_persona_list", {})
        )
        assert list_a_2["status"] == "ok"
        assert list_a_2["count"] == 0

        # Turn 4: Home B reads -> sees its promoted row!
        turn["home"] = str(home_b)
        list_b_2 = json.loads(
            provider.handle_tool_call("mnemosyne_persona_list", {})
        )
        assert list_b_2["status"] == "ok"
        assert list_b_2["count"] == 1
        assert list_b_2["personas"][0]["content"] == "Home B writable memory"

        # 2. Legacy module-level _get_persona_handler closure: A (read) -> B (promote) -> A (read) -> B (read)
        monkeypatch.setattr(mnemosyne_hermes, "_provider", provider)
        monkeypatch.setattr(mnemosyne_hermes, "_persona_adapter", None)
        legacy_list = mnemosyne_hermes._get_persona_handler("mnemosyne_persona_list")
        legacy_promote = mnemosyne_hermes._get_persona_handler(
            "mnemosyne_persona_promote"
        )

        turn["home"] = str(home_a)
        assert json.loads(legacy_list({}))["count"] == 0

        turn["home"] = str(home_b)
        legacy_res = json.loads(
            legacy_promote(
                {
                    "memory_id": "shared-mem-2",
                    "tier": "long_term",
                    "reason": "legacy-b-promote",
                }
            )
        )
        assert legacy_res["status"] == "ok", legacy_res
        assert _persona_rows(db_a) == [], (
            f"Legacy closure mutated read-only Home A: {_persona_rows(db_a)}"
        )
        assert len(_persona_rows(db_b)) == 2
        assert _persona_rows(db_b)[1] == (
            "long_term",
            "Home B legacy writable memory",
            "shared-mem-2",
            "legacy-b-promote",
        )

        turn["home"] = str(home_a)
        assert json.loads(legacy_list({}))["count"] == 0
        turn["home"] = str(home_b)
        assert json.loads(legacy_list({}))["count"] == 2
    finally:
        provider.shutdown()

    # 3. Root hermes_memory_provider: re-init across two DBs must also rebuild _persona_adapter.
    root_dir_1 = tmp_path / "root-db-1"
    root_dir_2 = tmp_path / "root-db-2"
    root_provider = hermes_memory_provider.MnemosyneMemoryProvider()
    try:
        monkeypatch.setenv("MNEMOSYNE_DATA_DIR", str(root_dir_1))
        MnemosyneConfig.reset_instance()
        root_provider.initialize(
            "root-1",
            hermes_home=str(root_dir_1),
            profile_isolation=False,
            agent_context="primary",
            read_only_contexts=["primary"],
            auto_sleep=False,
        )
        root_db_1 = Path(root_provider._beam.db_path)
        _seed_same_id(root_provider._beam, "root-shared-1", "Root DB 1 read-only")
        assert json.loads(
            root_provider.handle_tool_call("mnemosyne_persona_list", {})
        )["count"] == 0

        monkeypatch.setenv("MNEMOSYNE_DATA_DIR", str(root_dir_2))
        MnemosyneConfig.reset_instance()
        root_provider.initialize(
            "root-2",
            hermes_home=str(root_dir_2),
            profile_isolation=False,
            agent_context="primary",
            read_only_contexts=[],
            auto_sleep=False,
        )
        root_db_2 = Path(root_provider._beam.db_path)
        assert root_db_2 != root_db_1
        _seed_same_id(root_provider._beam, "root-shared-1", "Root DB 2 writable")

        root_promote = json.loads(
            root_provider.handle_tool_call(
                "mnemosyne_persona_promote",
                {
                    "memory_id": "root-shared-1",
                    "tier": "working",
                    "reason": "root-db-2",
                },
            )
        )
        assert root_promote["status"] == "ok", root_promote
        assert _persona_rows(root_db_1) == [], (
            f"Root provider mutated old read-only DB 1: {_persona_rows(root_db_1)}"
        )
        assert _persona_rows(root_db_2) == [
            ("working", "Root DB 2 writable", "root-shared-1", "root-db-2")
        ]
    finally:
        root_provider.shutdown()


"""Parity checks for the two Hermes Mnemosyne provider implementations."""

from __future__ import annotations

import base64
import importlib
import importlib.abc
import json
import logging
import math
import os
import sqlite3
import sys
import threading
import types
from datetime import datetime
from pathlib import Path

import pytest
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INTEGRATION_SRC = PROJECT_ROOT / "integrations" / "hermes" / "src"


def _drop_modules(prefix: str) -> None:
    for name in list(sys.modules):
        if name == prefix or name.startswith(f"{prefix}."):
            del sys.modules[name]


def _import_module(package: str, import_root: Path):
    # Swap the whole top-level package, not only a dotted target: importing
    # ``pkg.sub`` imports ``pkg`` and binds ``sub`` as an attribute of it, so a
    # partial restore leaves the saved parent pointing at the temporary module.
    top_level = package.partition(".")[0]
    saved_package_modules = {
        name: module for name, module in sys.modules.items()
        if name == top_level or name.startswith(f"{top_level}.")
    }
    _drop_modules(top_level)
    saved_mnemosyne_modules = {
        name: module for name, module in sys.modules.items()
        if name == "mnemosyne" or name.startswith("mnemosyne.")
    }
    _drop_modules("mnemosyne")
    inserted = [str(import_root)]
    if import_root != PROJECT_ROOT:
        inserted.append(str(PROJECT_ROOT))
    for path in reversed(inserted):
        sys.path.insert(0, path)
    try:
        return importlib.import_module(package)
    finally:
        for path in inserted:
            try:
                sys.path.remove(path)
            except ValueError:
                pass
        for name in list(sys.modules):
            if name == "mnemosyne" or name.startswith("mnemosyne."):
                sys.modules.pop(name, None)
        sys.modules.update(saved_mnemosyne_modules)
        _drop_modules(top_level)
        sys.modules.update(saved_package_modules)


@pytest.fixture(scope="module")
def provider_modules():
    return {
        "hermes_memory_provider": _import_module("hermes_memory_provider", PROJECT_ROOT),
        "mnemosyne_hermes": _import_module("mnemosyne_hermes", INTEGRATION_SRC),
    }


@pytest.fixture(scope="module")
def sync_modules():
    return {
        "hermes_memory_provider": _import_module("hermes_memory_provider.sync_adapter", PROJECT_ROOT),
        "mnemosyne_hermes": _import_module("mnemosyne_hermes.sync_adapter", INTEGRATION_SRC),
    }


def _tool_schemas(module):
    return {schema["name"]: schema for schema in module.ALL_TOOL_SCHEMAS}


def _config_schema(module):
    provider = module.MnemosyneMemoryProvider.__new__(module.MnemosyneMemoryProvider)
    return {entry["key"]: entry for entry in provider.get_config_schema()}


@pytest.mark.parametrize("provider_name", ("hermes_memory_provider", "mnemosyne_hermes"))
def test_cjk_bigram_prefetch_keeps_only_the_relevant_long_note(
    provider_modules, provider_name, tmp_path, monkeypatch,
):
    from mnemosyne.core.beam import BeamMemory

    monkeypatch.setenv("MNEMOSYNE_WM_CJK_BIGRAM", "1")
    monkeypatch.setenv("MNEMOSYNE_NO_EMBEDDINGS", "1")
    query = "定時実行のバッチが前回の処理と重なって二重に動かないようにするには、どんな方法がありますか？"
    relevant = (
        "cronジョブの重複実行対策として、ジョブ開始時にファイルロックを使い排他制御を行う。"
        "ロック取得に失敗した場合は前回の実行が残っているとみなし、そのまま終了してログに警告を出力する。"
        "実行時間が長引くケースに備え、タイムアウトは三十分に設定する。"
        "定義は毎日二時に起動し、同一ホストで複数台が動く場合は対象ホストを限定すること。"
    )
    unrelated = (
        "蘭の栽培では日照と通風を確保し、鉢土の表面が乾いてから水を与える。"
        "春になると植え替えを行い、鉢底の石を入れ替える。温室では新芽が傷つかないように棚の位置や照明を調整する。",
        "博物館の展示室には陶器や木彫の資料が多数並べられ、入口では来場者に案内図を配布する。"
        "展示替えの前には保存状態を確認し、照明の明るさと湿度を記録する。解説文の翻訳は学芸員が確認する。",
    )
    provider = provider_modules[provider_name].MnemosyneMemoryProvider()
    memory = BeamMemory(session_id="cjk-prefetch", db_path=tmp_path / "prefetch.db")
    provider._beam = memory
    try:
        target = memory.remember(relevant, source="fact", scope="session", importance=0.9)
        assert target
        for note in unrelated:
            assert memory.remember(note, source="fact", scope="session", importance=0.9)

        block = provider.prefetch(query)
        assert "ファイルロック" in block
        assert "蘭の栽培" not in block
        assert "博物館の展示室" not in block
        assert provider.prefetch("月面の養蜂場で使う耐火レンガの選定") == ""
    finally:
        provider.shutdown()


@pytest.mark.parametrize("provider_name", ("hermes_memory_provider", "mnemosyne_hermes"))
def test_recall_applies_filters_to_shared_bank(provider_modules, provider_name, tmp_path):
    from mnemosyne.core.beam import BeamMemory

    provider = provider_modules[provider_name].MnemosyneMemoryProvider()
    private = BeamMemory(session_id="private", db_path=tmp_path / "private.db")
    shared = BeamMemory(session_id="shared", db_path=tmp_path / "shared.db")
    provider._beam = private
    provider._shared_surface_read = True
    provider._surface_beam = shared

    matching_private = private.remember(
        "An orchid from Borneo was recorded under a newly revised genus.",
        source=" decision ",
        scope="global",
    )
    matching_shared = shared.remember(
        "The orchid exhibition opens downtown on Tuesday with a brass quartet.",
        source=" decision ",
        scope="global",
    )
    wrong_source = shared.remember(
        "The carpenter carved an orchid into the cedar headboard as a wedding gift.",
        source="decision",
        scope="global",
    )
    too_late = shared.remember(
        "Dried orchid roots form the base of a traditional summer drink.",
        source=" decision ",
        scope="global",
    )
    too_early = shared.remember(
        "Our orchid label shows the location of the inventory binder.",
        source=" decision ",
        scope="global",
    )
    assert all((matching_private, matching_shared, wrong_source, too_late, too_early))
    private.conn.execute(
        "UPDATE working_memory SET timestamp = ? WHERE id = ?",
        ("2026-09-10T12:00:00+00:00", matching_private),
    )
    shared.conn.executemany(
        "UPDATE working_memory SET timestamp = ? WHERE id = ?",
        [
            ("2026-09-10T12:00:00+00:00", matching_shared),
            ("2026-09-10T12:00:00+00:00", wrong_source),
            ("2026-09-12T12:00:00+00:00", too_late),
            ("2026-09-09T12:00:00+00:00", too_early),
        ],
    )
    private.conn.commit()
    shared.conn.commit()

    args = {"query": "orchid", "limit": 10}
    try:
        unfiltered = json.loads(provider.handle_tool_call(
            "mnemosyne_recall", {**args, "from_date": "", "source": " "}
        ))
        assert {row["id"] for row in unfiltered["results"]} == {
            matching_private, matching_shared, wrong_source, too_late, too_early,
        }

        filtered = json.loads(provider.handle_tool_call("mnemosyne_recall", {
            **args,
            "from_date": "2026-09-10",
            "to_date": "2026-09-11",
            "source": " decision ",
            "explain": True,
        }))
        assert {row["id"] for row in filtered["results"]} == {
            matching_private, matching_shared,
        }
        assert filtered["explain"]["provider"]["shared_surface_untraced"] == 1
    finally:
        provider.shutdown()


@pytest.mark.parametrize("effective_filter", [
    {"source": "decision"},
    {"from_date": "2026-09-10"},
    {"to_date": "2026-09-11"},
])
def test_filtered_standalone_recall_skips_canonical_enrichment(
    provider_modules, tmp_path, effective_filter,
):
    from mnemosyne.core.beam import BeamMemory
    from mnemosyne.core.canonical import CanonicalStore

    provider = provider_modules["mnemosyne_hermes"].MnemosyneMemoryProvider()
    memory = BeamMemory(session_id="test", db_path=tmp_path / "memory.db")
    provider._beam = memory
    memory.canonical = CanonicalStore(db_path=memory.db_path, conn=memory.conn)
    saved = memory.canonical.remember(
        "default", "fact", "plant exhibit", "The orchid exhibition welcomes visitors on Thursday."
    )
    assert saved["status"] == "created"
    private_id = memory.remember(
        "The orchid exhibition announced an evening tour with a brass quartet.",
        source="decision",
        scope="global",
    )
    assert private_id
    memory.conn.execute(
        "UPDATE working_memory SET timestamp = ? WHERE id = ?",
        ("2026-09-10T12:00:00+00:00", private_id),
    )
    memory.conn.commit()

    def recall(filters):
        payload = json.loads(provider.handle_tool_call(
            "mnemosyne_recall", {"query": "orchid exhibition", **filters},
        ))
        return payload["results"]

    try:
        assert any(row["tier"] == "canonical" for row in recall({}))
        assert any(row["tier"] == "canonical" for row in recall(
            {"source": " ", "from_date": "", "to_date": "\t"}
        ))
        filtered = recall(effective_filter)
        assert any(row.get("id") == private_id for row in filtered)
        assert all(row["tier"] != "canonical" for row in filtered)
    finally:
        provider.shutdown()


def test_import_module_restores_prior_package_identity():
    """_import_module must not leave an unrelated caller bound to a stale module.

    Regression for #981: a module pre-imported outside this helper kept
    pointing at its own module object both before and after _import_module
    swapped mnemosyne_hermes in and out of sys.modules.
    """
    import mnemosyne_hermes as pre_import
    import mnemosyne_hermes.cli as pre_cli

    before = sys.modules["mnemosyne_hermes"]
    _import_module("mnemosyne_hermes", INTEGRATION_SRC)
    after = sys.modules["mnemosyne_hermes"]

    assert after is before
    assert pre_import is sys.modules["mnemosyne_hermes"]
    assert pre_cli is sys.modules["mnemosyne_hermes.cli"]


def _module_tree(prefix: str) -> dict:
    return {
        name: module for name, module in sys.modules.items()
        if name == prefix or name.startswith(f"{prefix}.")
    }


class _FailImport(importlib.abc.MetaPathFinder):
    def __init__(self, fullname: str):
        self.fullname = fullname

    def find_spec(self, fullname, path=None, target=None):
        if fullname == self.fullname:
            raise ModuleNotFoundError(f"blocked test import: {fullname}")
        return None


@pytest.mark.parametrize("outcome", ["success", "failure"])
@pytest.mark.parametrize("prior", ["pre_imported", "absent"])
@pytest.mark.parametrize(
    ("package", "import_root"),
    [
        ("hermes_memory_provider", PROJECT_ROOT),
        ("hermes_memory_provider.sync_adapter", PROJECT_ROOT),
        ("mnemosyne_hermes", INTEGRATION_SRC),
        ("mnemosyne_hermes.sync_adapter", INTEGRATION_SRC),
    ],
)
def test_import_module_restores_package_tree_and_parent_bindings(package, import_root, prior, outcome):
    """_import_module leaves sys.modules and parent attributes as it found them.

    Importing ``pkg.sub`` binds ``sub`` on the parent package, so restoring
    only the ``sys.modules`` entries left the saved parent's attribute pointing
    at the temporary submodule.
    """
    top_level = package.partition(".")[0]
    outer_tree = _module_tree(top_level)
    outer_mnemosyne = _module_tree("mnemosyne")
    _drop_modules(top_level)
    try:
        if prior == "pre_imported":
            paths = [str(import_root), str(PROJECT_ROOT)]
            sys.path[:0] = paths
            try:
                importlib.import_module(package)
            finally:
                del sys.path[:len(paths)]
        before = _module_tree(top_level)
        before_mnemosyne = _module_tree("mnemosyne")
        parent_bindings = {
            name: getattr(sys.modules[name.rpartition(".")[0]], name.rpartition(".")[2], None)
            for name in before if "." in name
        }

        if outcome == "success":
            fresh = _import_module(package, import_root)
            assert fresh is not before.get(package)
            assert Path(fresh.__file__).is_relative_to(import_root)
        else:
            finder = _FailImport(package)
            sys.meta_path.insert(0, finder)
            try:
                with pytest.raises(ModuleNotFoundError, match="blocked test import"):
                    _import_module(package, import_root)
            finally:
                sys.meta_path.remove(finder)

        after = _module_tree(top_level)
        assert after.keys() == before.keys()
        assert all(after[name] is before[name] for name in before)
        for name, module in parent_bindings.items():
            parent, _, child = name.rpartition(".")
            assert getattr(sys.modules[parent], child, None) is module
            assert module is sys.modules[name]
        assert _module_tree("mnemosyne").keys() == before_mnemosyne.keys()
        assert all(sys.modules[name] is module for name, module in before_mnemosyne.items())
    finally:
        _drop_modules(top_level)
        sys.modules.update(outer_tree)
        _drop_modules("mnemosyne")
        sys.modules.update(outer_mnemosyne)


def _write_mnemosyne_config(hermes_home: Path, tools) -> None:
    if tools is None:
        body = "memory:\n  provider: mnemosyne\n  mnemosyne: {}\n"
    elif isinstance(tools, str):
        # A quoted scalar, e.g. the serialized sentinel "None"/"null" from
        # issue #1021, distinct from the YAML null keyword and from `[]`.
        body = f'memory:\n  provider: mnemosyne\n  mnemosyne:\n    tools: "{tools}"\n'
    elif not tools:
        body = "memory:\n  provider: mnemosyne\n  mnemosyne:\n    tools: []\n"
    else:
        rendered_tools = "\n".join(f"      - {tool}" for tool in tools)
        body = (
            "memory:\n"
            "  provider: mnemosyne\n"
            "  mnemosyne:\n"
            "    tools:\n"
            f"{rendered_tools}\n"
        )
    (hermes_home / "config.yaml").write_text(body)


def _schema_names(provider) -> list[str]:
    return [schema["name"] for schema in provider.get_tool_schemas()]


def _filtered_schemas(module, names: list[str]):
    schemas = _tool_schemas(module)
    return [schemas[name] for name in names]


def test_graph_link_write_admission_provider_parity(
    tmp_path, monkeypatch, provider_modules
):
    monkeypatch.setenv("MNEMOSYNE_DATA_DIR", str(tmp_path / "data"))

    for name, module in provider_modules.items():
        provider = module.MnemosyneMemoryProvider()
        provider.initialize(
            f"graph-link-{name}",
            hermes_home=str(tmp_path / name),
            profile_isolation=False,
            agent_context="primary",
            ignore_patterns=[r"^ISSUE821"],
            write_classifier="strict",
        )
        assert provider._beam is not None
        original_resolve = provider._resolve_effective_write_policy
        resolutions = 0

        def resolve_once():
            nonlocal resolutions
            resolutions += 1
            return original_resolve()

        provider._resolve_effective_write_policy = resolve_once
        rejected_source = f"source-rejected-{name}"
        rejected_target = f"target-rejected-{name}"
        allowed_source = f"ISSUE821 source identifier {name}"
        allowed_target = f"ISSUE821 target identifier {name}"
        try:
            rejected = json.loads(provider.handle_tool_call(
                "mnemosyne_graph_link",
                {
                    "source_id": rejected_source,
                    "target_id": rejected_target,
                    "relationship": "ISSUE821 blocked relationship",
                },
            ))
            assert rejected == {"status": "filtered"}
            assert provider._beam.episodic_graph.find_related_memories(
                rejected_source, depth=1
            ) == []

            allowed = json.loads(provider.handle_tool_call(
                "mnemosyne_graph_link",
                {
                    "source_id": allowed_source,
                    "target_id": allowed_target,
                    "relationship": "references",
                },
            ))
            assert allowed["status"] == "linked"
            assert allowed["source"] == allowed_source
            assert allowed["target"] == allowed_target
            assert allowed["relationship"] == "references"
            related = provider._beam.episodic_graph.find_related_memories(
                allowed_source, depth=1
            )
            assert [row["memory_id"] for row in related] == [allowed_target]
            assert resolutions == 2
        finally:
            provider.shutdown()


PROVIDER_TOOL_NAMES = [
    "mnemosyne_remember", "mnemosyne_recall", "mnemosyne_shared_remember",
    "mnemosyne_shared_recall", "mnemosyne_shared_forget", "mnemosyne_shared_stats",
    "mnemosyne_sleep", "mnemosyne_resolve_conflicts", "mnemosyne_stats", "mnemosyne_invalidate", "mnemosyne_validate",
    "mnemosyne_get", "mnemosyne_triple_add", "mnemosyne_triple_query",
    "mnemosyne_triple_end", "mnemosyne_remember_canonical",
    "mnemosyne_recall_canonical", "mnemosyne_forget_canonical",
    "mnemosyne_apply_pending", "mnemosyne_model_card", "mnemosyne_model_refresh",
    "mnemosyne_scratchpad_write", "mnemosyne_scratchpad_read",
    "mnemosyne_scratchpad_clear", "mnemosyne_export", "mnemosyne_update",
    "mnemosyne_forget", "mnemosyne_batch", "mnemosyne_import", "mnemosyne_diagnose",
    "mnemosyne_recall_diagnostics", "mnemosyne_task_progress",
    "mnemosyne_graph_query", "mnemosyne_graph_link", "mnemosyne_sync_push",
    "mnemosyne_sync_pull", "mnemosyne_sync_status", "mnemosyne_persona_promote",
    "mnemosyne_persona_demote", "mnemosyne_persona_list", "mnemosyne_persona_reinforce",
    "mnemosyne_remember_media",
]


def _provider_for_config(module, hermes_home: Path):
    provider = module.MnemosyneMemoryProvider()
    provider._hermes_home = str(hermes_home)
    return provider


class _FailingBatchBeam:
    conn = None

    def remember(self, **_kwargs):
        raise RuntimeError("/private/provider/path\ncanary")


def test_batch_execution_failure_payload_matches_across_providers(provider_modules):
    payloads = []
    for module in provider_modules.values():
        provider = module.MnemosyneMemoryProvider()
        provider._beam = _FailingBatchBeam()
        payloads.append(json.loads(provider._handle_batch({
            "operations": [{"action": "remember", "content": "x"}],
        })))

    expected = {
        "status": "error",
        "error": "batch_failed",
        "failed_index": 0,
        "action": "remember",
    }
    assert payloads == [expected, expected]
    assert "/private/provider/path" not in json.dumps(payloads)


def test_batch_unknown_action_payload_matches_across_providers(
    tmp_path, provider_modules
):
    canary = "<script>private-action</script>"
    arguments = {
        "operations": [
            {"action": "remember", "content": "must not write"},
            {
                "action": canary,
                "content": "complete unsupported operation",
                "memory_id": "private-id",
                "importance": 0.5,
            },
        ],
    }
    payloads = []
    for name, module in provider_modules.items():
        provider = module.MnemosyneMemoryProvider()
        provider.initialize(
            f"batch-unknown-{name}",
            hermes_home=str(tmp_path / name),
            profile_isolation=False,
            agent_context="primary",
        )
        assert provider._beam is not None
        payloads.append(json.loads(provider.handle_tool_call(
            "mnemosyne_batch", arguments
        )))
        row_count = provider._beam.conn.execute(
            "SELECT COUNT(*) FROM working_memory WHERE content = ?",
            ("must not write",),
        ).fetchone()[0]
        assert row_count == 0
        provider._beam.conn.close()

    expected = {
        "status": "error",
        "error": "batch_validation_failed",
        "failed_index": 1,
        "action": None,
    }
    assert payloads == [expected, expected]
    assert canary not in json.dumps(payloads)


def _json_stable(value):
    return json.loads(json.dumps(value, sort_keys=True))


def test_staged_pending_response_keys_match_across_providers(
    tmp_path, monkeypatch, provider_modules
):
    """A staged mnemosyne_batch response must expose the SAME keys on both surfaces.

    dplush's #936 review (blocking): the legacy surface returned the documented
    ``pending_ids``/``count`` compatibility aliases while the standalone surface
    returned only ``staged``/``staged_actions``/``staged_count``, so a client
    forwarding ``pending_ids`` raised KeyError against one of the two supported
    providers. The assertion is deliberately unconditional — an
    ``if key in resp`` guard is what previously hid the divergence and is
    forbidden here (the keys must exist on BOTH surfaces).
    """
    import types

    stub = types.ModuleType("hermes_constants")
    stub.get_hermes_home = lambda: tmp_path
    monkeypatch.setitem(sys.modules, "hermes_constants", stub)
    monkeypatch.setenv("MNEMOSYNE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("MNEMOSYNE_HOST_LLM_ENABLED", "0")

    responses = {}
    for name, module in provider_modules.items():
        monkeypatch.setattr(module, "_write_approval_enabled", lambda: True)
        provider = module.MnemosyneMemoryProvider()
        provider.initialize(
            f"staged-parity-{name}",
            hermes_home=str(tmp_path / name),
            profile_isolation=False,
            agent_context="primary",
        )
        assert provider._beam is not None
        responses[name] = json.loads(provider._handle_batch({
            "operations": [
                {"action": "remember", "content": "parity staged one"},
                {"action": "forget", "memory_id": "00000000-dead-beef"},
            ],
        }))
        provider._beam.conn.close()

    legacy = responses["hermes_memory_provider"]
    standalone = responses["mnemosyne_hermes"]

    # Unconditional key presence on both surfaces.
    for resp in (legacy, standalone):
        assert "pending_ids" in resp, sorted(resp)
        assert "count" in resp, sorted(resp)
        assert "staged" in resp, sorted(resp)
        assert "staged_actions" in resp, sorted(resp)
        assert "staged_count" in resp, sorted(resp)

    assert set(legacy) == set(standalone)
    assert legacy["staged_count"] == standalone["staged_count"] == 2
    assert legacy["count"] == standalone["count"] == 2
    assert legacy["pending_ids"] == legacy["staged"]
    assert standalone["pending_ids"] == standalone["staged"]
    assert legacy["message"] == standalone["message"]
    assert [e["action"] for e in legacy["staged_actions"]] == \
        [e["action"] for e in standalone["staged_actions"]] == ["remember", "forget"]


def test_session_switch_without_key_preserves_configured_gateway_scope(
    tmp_path, monkeypatch, provider_modules
):
    """A later callback omission must not replace the configured gateway scope."""
    stub = types.ModuleType("hermes_constants")
    setattr(stub, "get_hermes_home", lambda: tmp_path)
    monkeypatch.setitem(sys.modules, "hermes_constants", stub)
    monkeypatch.setenv("MNEMOSYNE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("MNEMOSYNE_HOST_LLM_ENABLED", "0")

    for name, module in provider_modules.items():
        provider = module.MnemosyneMemoryProvider()
        provider.initialize(
            f"initial-{name}",
            hermes_home=str(tmp_path / name),
            gateway_session_key="configured-gateway",
            profile_isolation=False,
            agent_context="primary",
        )
        assert provider._beam is not None

        provider.on_session_switch(f"rotated-{name}")
        provider.on_memory_write("add", "project", f"direct write from {name}")
        direct_scope = provider._beam.conn.execute(
            "SELECT session_id FROM working_memory WHERE content = ?",
            (f"direct write from {name}",),
        ).fetchone()[0]

        monkeypatch.setattr(module, "_write_approval_enabled", lambda: True)
        staged = json.loads(provider.handle_tool_call(
            "mnemosyne_remember",
            {"content": f"staged write from {name}", "scope": "session"},
        ))
        pending_id = staged.get("pending_id") or staged["staged"][0]["pending_id"]
        record = json.loads(
            (tmp_path / "pending" / "memory" / f"{pending_id}.json").read_text()
        )

        assert provider._session_id == "hermes_configured-gateway"
        assert direct_scope == "hermes_configured-gateway"
        assert record["session_scope"] == "hermes_configured-gateway"
        provider._beam.conn.close()


def test_session_switch_callback_can_replace_configured_gateway_scope(
    tmp_path, monkeypatch, provider_modules
):
    """An explicit non-empty callback key remains the durable gateway scope."""
    monkeypatch.setenv("MNEMOSYNE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("MNEMOSYNE_HOST_LLM_ENABLED", "0")

    for name, module in provider_modules.items():
        provider = module.MnemosyneMemoryProvider()
        provider.initialize(
            f"initial-{name}",
            hermes_home=str(tmp_path / name),
            gateway_session_key="configured-gateway",
            profile_isolation=False,
            agent_context="primary",
        )
        assert provider._beam is not None

        provider.on_session_switch(
            f"rotated-{name}", gateway_session_key="replacement-gateway"
        )
        provider.on_session_switch(f"rotated-again-{name}")

        assert provider._gateway_session_key == "replacement-gateway"
        assert provider._session_id == "hermes_replacement-gateway"
        assert provider._beam.session_id == "hermes_replacement-gateway"
        provider._beam.conn.close()


def _builtin_mirror_rows(provider, target):
    return sorted(
        row[0]
        for row in provider._beam.conn.execute(
            "SELECT content FROM working_memory WHERE source = ?",
            (f"builtin_memory_{target}",),
        )
    )


@pytest.mark.parametrize("target", ["memory", "user"])
def test_builtin_memory_remove_and_replace_drop_the_old_mirror(
    tmp_path, monkeypatch, provider_modules, target
):
    """A built-in remove or replace drops the mirror of the entry Hermes deleted."""
    monkeypatch.setenv("MNEMOSYNE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("MNEMOSYNE_HOST_LLM_ENABLED", "0")

    for name, module in provider_modules.items():
        provider = module.MnemosyneMemoryProvider()
        provider.initialize(
            f"mirror-{name}-{target}",
            hermes_home=str(tmp_path / name / target),
            profile_isolation=False,
            agent_context="primary",
        )
        assert provider._beam is not None

        provider.on_memory_write("add", target, "prefers tea over coffee")
        provider.on_memory_write("add", target, "lives in Lisbon")
        assert _builtin_mirror_rows(provider, target) == [
            "lives in Lisbon",
            "prefers tea over coffee",
        ]

        provider.on_memory_write(
            "remove",
            target,
            "",
            metadata={"previous_content": "prefers tea over coffee"},
        )
        assert _builtin_mirror_rows(provider, target) == ["lives in Lisbon"]

        provider.on_memory_write(
            "replace",
            target,
            "lives in Porto",
            metadata={"previous_content": "lives in Lisbon"},
        )
        assert _builtin_mirror_rows(provider, target) == ["lives in Porto"]

        provider.on_memory_write("remove", target, "lives in Porto")
        assert _builtin_mirror_rows(provider, target) == ["lives in Porto"]
        provider._beam.conn.close()


def _mirror_provider(module, tmp_path, monkeypatch, name):
    monkeypatch.setenv("MNEMOSYNE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("MNEMOSYNE_BLOB_DIR", str(tmp_path / "blobs"))
    monkeypatch.setenv("MNEMOSYNE_HOST_LLM_ENABLED", "0")
    provider = module.MnemosyneMemoryProvider()
    provider.initialize(
        f"mirror-{name}",
        hermes_home=str(tmp_path / name),
        profile_isolation=False,
        agent_context="primary",
    )
    assert provider._beam is not None
    return provider


@pytest.mark.parametrize("removed, kept", [("memory", "user"), ("user", "memory")])
def test_builtin_memory_remove_keeps_the_other_targets_mirror_of_identical_text(
    tmp_path, monkeypatch, provider_modules, removed, kept
):
    """The same text under both targets has one mirror per target; removing one keeps the other."""
    for name, module in provider_modules.items():
        provider = _mirror_provider(module, tmp_path, monkeypatch, f"{name}-{removed}")
        provider.on_memory_write("add", "memory", "prefers tea over coffee")
        provider.on_memory_write("add", "user", "prefers tea over coffee")
        assert _builtin_mirror_rows(provider, "memory") == ["prefers tea over coffee"]
        assert _builtin_mirror_rows(provider, "user") == ["prefers tea over coffee"]

        provider.on_memory_write(
            "remove", removed, "", metadata={"previous_content": "prefers tea over coffee"}
        )
        assert _builtin_mirror_rows(provider, removed) == []
        assert _builtin_mirror_rows(provider, kept) == ["prefers tea over coffee"]
        provider._beam.conn.close()


@pytest.mark.parametrize("target", ["memory", "user"])
def test_builtin_memory_remove_and_replace_match_a_sanitized_entry(
    tmp_path, monkeypatch, provider_modules, target
):
    """An entry the content sanitizer stored as a blob stub is found by its original text."""
    entry = "data:text/plain;base64,aGVsbG8gd29ybGQ="
    for name, module in provider_modules.items():
        provider = _mirror_provider(module, tmp_path, monkeypatch, f"{name}-{target}")
        provider.on_memory_write("add", target, entry)
        (stored,) = _builtin_mirror_rows(provider, target)
        assert stored != entry

        provider.on_memory_write(
            "replace", target, "greets the world", metadata={"previous_content": entry}
        )
        assert _builtin_mirror_rows(provider, target) == ["greets the world"]

        provider.on_memory_write("add", target, entry)
        provider.on_memory_write("remove", target, "", metadata={"previous_content": entry})
        assert _builtin_mirror_rows(provider, target) == ["greets the world"]
        provider._beam.conn.close()


@pytest.mark.parametrize("target", ["memory", "user"])
def test_builtin_memory_remove_drops_the_mirror_from_warm_recall(
    tmp_path, monkeypatch, provider_modules, target
):
    """Recall run before a remove does not keep serving the removed entry afterwards."""
    entry = "the staging orchid database listens on port 6543"
    for name, module in provider_modules.items():
        provider = _mirror_provider(module, tmp_path, monkeypatch, f"{name}-{target}")

        def recalled():
            payload = json.loads(provider.handle_tool_call(
                "mnemosyne_recall", {"query": "staging orchid database port"},
            ))
            return [row.get("content") for row in payload["results"]]

        provider.on_memory_write("add", target, entry)
        assert entry in recalled()

        provider.on_memory_write("remove", target, "", metadata={"previous_content": entry})
        assert entry not in recalled()
        provider.shutdown()


def _active_rows_with_content(provider, content):
    return provider._beam.conn.execute(
        "SELECT id, source FROM working_memory WHERE content = ? "
        "AND superseded_by IS NULL "
        "AND (valid_until IS NULL OR julianday(valid_until) > julianday('now')) "
        "ORDER BY source",
        (content,),
    ).fetchall()


@pytest.mark.parametrize("target", ["memory", "user"])
def test_builtin_remove_of_never_added_data_uri_writes_no_blob(
    tmp_path, monkeypatch, provider_modules, target
):
    """A remove lookup must not store a blob for content that was never added."""
    blob_dir = tmp_path / "blobs"

    def blob_files():
        if not blob_dir.exists():
            return set()
        return {str(p.relative_to(blob_dir)) for p in blob_dir.rglob("*") if p.is_file()}

    for name, module in provider_modules.items():
        provider = _mirror_provider(module, tmp_path, monkeypatch, f"{name}-{target}-blob")
        payload = base64.b64encode(f"never added {name} {target}".encode()).decode()
        entry = f"data:text/plain;base64,{payload}"
        before = blob_files()
        provider.on_memory_write(
            "remove", target, "", metadata={"previous_content": entry}
        )
        assert blob_files() == before
        assert _builtin_mirror_rows(provider, target) == []
        provider._beam.conn.close()


@pytest.mark.parametrize("reason", ["data_uri", "size_cap", "high_entropy"])
def test_pure_stored_content_form_matches_sanitizer_without_writing(tmp_path, monkeypatch, reason):
    """The side-effect-free stub helper agrees with sanitize_content but writes nothing."""
    from mnemosyne.core.content_sanitizer import (
        SIZE_BASE64_CHECK,
        SIZE_HARD_CAP,
        sanitize_content,
        stored_content_form,
    )

    blob_dir = tmp_path / "blobs"
    monkeypatch.setenv("MNEMOSYNE_BLOB_DIR", str(blob_dir))
    alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
    entries = {
        "data_uri": "data:text/plain;base64," + base64.b64encode(b"hello world").decode(),
        "size_cap": "x" * (SIZE_HARD_CAP + 1),
        "high_entropy": alphabet * (SIZE_BASE64_CHECK // len(alphabet) + 1),
    }
    entry = entries[reason]
    pure = stored_content_form(entry)
    assert not blob_dir.exists() or not any(p.is_file() for p in blob_dir.rglob("*"))
    sanitized, meta = sanitize_content(entry)
    assert meta["extraction_reason"] == reason
    assert pure == sanitized
    assert meta["blob_ref"] in pure
    assert any(p.is_file() for p in blob_dir.rglob("*"))


@pytest.mark.parametrize("target", ["memory", "user"])
@pytest.mark.parametrize("stale_mode", ["invalidate", "superseded", "expired"])
def test_builtin_readd_after_stale_mirror_creates_active_mirror(
    tmp_path, monkeypatch, provider_modules, target, stale_mode
):
    """Re-adding text whose only mirror is stale must create a new usable mirror."""
    from mnemosyne.core import beam as beam_module

    class InvalidationClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2000, 1, 1, tzinfo=tz)

    text = "prefers tea over coffee"
    for name, module in provider_modules.items():
        provider = _mirror_provider(
            module, tmp_path, monkeypatch, f"{name}-{target}-{stale_mode}"
        )
        provider.on_memory_write("add", target, text)
        (mirror_id,) = provider._beam.conn.execute(
            "SELECT id FROM working_memory WHERE source = ? AND content = ?",
            (f"builtin_memory_{target}", text),
        ).fetchone()
        if stale_mode == "invalidate":
            # Keep the invalidation timestamp safely behind SQLite's clock.
            with monkeypatch.context() as clock:
                clock.setattr(beam_module, "datetime", InvalidationClock)
                assert provider._beam.invalidate(mirror_id)
        elif stale_mode == "superseded":
            provider._beam.conn.execute(
                "UPDATE working_memory SET superseded_by = 'stale-test' WHERE id = ?",
                (mirror_id,),
            )
            provider._beam.conn.commit()
        else:
            provider._beam.conn.execute(
                "UPDATE working_memory SET valid_until = '2000-01-01T00:00:00+00:00' WHERE id = ?",
                (mirror_id,),
            )
            provider._beam.conn.commit()
        assert _active_rows_with_content(provider, text) == []

        provider.on_memory_write("add", target, text)
        active = _active_rows_with_content(provider, text)
        assert len(active) == 1
        assert active[0][1] == f"builtin_memory_{target}"
        assert active[0][0] != mirror_id
        payload = json.loads(provider.handle_tool_call(
            "mnemosyne_recall", {"query": "prefers tea coffee"},
        ))
        assert text in [row.get("content") for row in payload["results"]]
        provider._beam.conn.close()


@pytest.mark.parametrize("first, second", [("memory", "user"), ("user", "memory")])
@pytest.mark.parametrize("removed", ["memory", "user"])
def test_builtin_identical_text_both_write_orders_keep_independent_mirrors(
    tmp_path, monkeypatch, provider_modules, first, second, removed
):
    """Both add orders give one mirror per target; removing either keeps the other."""
    text = "prefers tea over coffee"
    kept = "user" if removed == "memory" else "memory"
    for name, module in provider_modules.items():
        provider = _mirror_provider(
            module, tmp_path, monkeypatch, f"{name}-{first}-{second}-{removed}"
        )
        provider.on_memory_write("add", first, text)
        provider.on_memory_write("add", second, text)
        assert _builtin_mirror_rows(provider, "memory") == [text]
        assert _builtin_mirror_rows(provider, "user") == [text]
        provider.on_memory_write(
            "remove", removed, "", metadata={"previous_content": text}
        )
        assert _builtin_mirror_rows(provider, removed) == []
        assert _builtin_mirror_rows(provider, kept) == [text]
        # Final-owner cleanup: removing the surviving target drops the last mirror.
        provider.on_memory_write(
            "remove", kept, "", metadata={"previous_content": text}
        )
        assert _builtin_mirror_rows(provider, kept) == []
        assert _active_rows_with_content(provider, text) == []
        provider._beam.conn.close()


@pytest.mark.parametrize("target", ["memory", "user"])
@pytest.mark.parametrize("order", ["ordinary_first", "builtin_first"])
def test_ordinary_remember_is_independent_of_builtin_mirror(
    tmp_path, monkeypatch, provider_modules, order, target
):
    """An ordinary mnemosyne_remember row survives the builtin mirror's removal.

    In the ``builtin_first`` order the ordinary remember may merge into the
    existing mirror row (known dedupe boundary), so survival is asserted via
    the ordinary id staying alive and the text remaining recallable, not via
    an exact row count.
    """
    text = "the staging orchid database listens on port 6543"
    for name, module in provider_modules.items():
        provider = _mirror_provider(
            module, tmp_path, monkeypatch, f"{name}-{order}-{target}"
        )

        def ordinary_remember():
            payload = json.loads(provider.handle_tool_call(
                "mnemosyne_remember", {"content": text, "source": "user"},
            ))
            assert payload["status"] == "stored"
            return payload["memory_id"]

        if order == "ordinary_first":
            ordinary_id = ordinary_remember()
            provider.on_memory_write("add", target, text)
        else:
            provider.on_memory_write("add", target, text)
            ordinary_id = ordinary_remember()

        provider.on_memory_write(
            "remove", target, "", metadata={"previous_content": text}
        )
        assert _builtin_mirror_rows(provider, target) == []
        remaining = _active_rows_with_content(provider, text)
        assert ordinary_id in [row[0] for row in remaining]
        payload = json.loads(provider.handle_tool_call(
            "mnemosyne_recall", {"query": "staging orchid database port"},
        ))
        assert text in [row.get("content") for row in payload["results"]]

        # Final-owner cleanup: forgetting the ordinary row leaves nothing active.
        assert provider._beam.forget_working(ordinary_id)
        assert _active_rows_with_content(provider, text) == []
        provider._beam.conn.close()


def _seed_legacy_builtin_mirror(provider, target, text):
    """Reproduce the pre-#1490 mirror write: dedupe left at its default.

    The old on_memory_write called beam.remember without ``dedupe=False``,
    so a second write of the same text folded into the first writer's row
    (overwriting its source) instead of creating its own row.
    """
    provider._beam.remember(
        content=text,
        source=f"builtin_memory_{target}",
        importance=0.7 if target == "user" else 0.5,
        scope="global" if target == "user" else "session",
    )


@pytest.mark.parametrize(
    "scenario,removed",
    [
        ("memory_then_user", "user"),
        ("user_then_memory", "memory"),
        ("ordinary_then_memory_mirror", "memory"),
        ("ordinary_then_user_mirror", "user"),
    ],
)
def test_legacy_shared_mirror_row_survives_builtin_remove_after_upgrade(
    tmp_path, monkeypatch, provider_modules, scenario, removed
):
    """Upgrade regression: a pre-existing shared row keeps its surviving owner.

    Seeded with the old (deduping) mirror behavior there is exactly one
    working row whose source names only the last writer, so ownership by
    the other target / the ordinary write cannot be established from the
    row. Reopening on the new code and removing the last writer's
    built-in entry must not delete that only copy: recall still finds the
    entry via the surviving target or ordinary write.
    """
    import traceback

    text = "the staging orchid database listens on port 6543"
    # subTest-equivalent per provider: collect each provider's failure and
    # assert together at the end, so a failure in the first provider does not
    # stop the second from running (a plain TestCase().subTest outside a
    # TestCase run re-raises on the first failure). RED thus shows both
    # providers failing independently.
    failures: list[str] = []
    for name, module in provider_modules.items():
        try:
            tag = f"{name}-{scenario}-legacy"
            seeded = _mirror_provider(module, tmp_path, monkeypatch, tag)
            if scenario == "memory_then_user":
                _seed_legacy_builtin_mirror(seeded, "memory", text)
                _seed_legacy_builtin_mirror(seeded, "user", text)
            elif scenario == "user_then_memory":
                _seed_legacy_builtin_mirror(seeded, "user", text)
                _seed_legacy_builtin_mirror(seeded, "memory", text)
            else:
                payload = json.loads(seeded.handle_tool_call(
                    "mnemosyne_remember", {"content": text, "source": "user"},
                ))
                assert payload["status"] == "stored"
                _seed_legacy_builtin_mirror(seeded, removed, text)
            rows = seeded._beam.conn.execute(
                "SELECT source FROM working_memory WHERE content = ?", (text,)
            ).fetchall()
            # Old dedupe: one shared row, sourced by the last writer (the target
            # removed below), although the other owner wrote the same text too.
            assert [row[0] for row in rows] == [f"builtin_memory_{removed}"]
            seeded._beam.conn.close()

            provider = _mirror_provider(module, tmp_path, monkeypatch, tag)

            def recalled():
                payload = json.loads(provider.handle_tool_call(
                    "mnemosyne_recall", {"query": "staging orchid database port"},
                ))
                return [row.get("content") for row in payload["results"]]

            assert text in recalled()
            provider.on_memory_write(
                "remove", removed, "", metadata={"previous_content": text}
            )
            assert _active_rows_with_content(provider, text)
            assert text in recalled()
            provider._beam.conn.close()
        except Exception:
            failures.append(f"{name}:\n{traceback.format_exc()}")
    assert not failures, "\n\n".join(failures)


@pytest.mark.parametrize("target", ["memory", "user"])
def test_readded_builtin_mirror_survives_ordinary_delete_after_legacy_remove(
    tmp_path, monkeypatch, provider_modules, target
):
    """remove -> re-add -> ordinary-delete chain on a legacy shared row.

    An ordinary write and a built-in mirror of the same text share one
    unmarked legacy row (old deduping write, source = the built-in target).
    The built-in remove must spare that row, but re-adding the same text to
    the same target must still create the target's own marked mirror: the
    add pre-check must not treat the surviving shared row as a live owned
    mirror. Deleting the ordinary/shared row by id afterwards must leave
    the re-added mirror, so recall still finds the entry.
    """
    import traceback

    text = "the staging orchid database listens on port 6543"
    # subTest-equivalent per provider (see the legacy-remove test above) so
    # RED reports both providers independently.
    failures: list[str] = []
    for name, module in provider_modules.items():
        try:
            tag = f"{name}-{target}-readd-after-legacy-remove"
            seeded = _mirror_provider(module, tmp_path, monkeypatch, tag)
            payload = json.loads(seeded.handle_tool_call(
                "mnemosyne_remember", {"content": text, "source": "user"},
            ))
            assert payload["status"] == "stored"
            _seed_legacy_builtin_mirror(seeded, target, text)
            rows = seeded._beam.conn.execute(
                "SELECT id, source FROM working_memory WHERE content = ?", (text,)
            ).fetchall()
            # Old dedupe folded the built-in write into the ordinary row: one
            # shared, unmarked row whose source names the built-in target.
            assert [(row[1]) for row in rows] == [f"builtin_memory_{target}"]
            (shared_id,) = [row[0] for row in rows]
            seeded._beam.conn.close()

            provider = _mirror_provider(module, tmp_path, monkeypatch, tag)

            def recalled():
                payload = json.loads(provider.handle_tool_call(
                    "mnemosyne_recall", {"query": "staging orchid database port"},
                ))
                return [row.get("content") for row in payload["results"]]

            assert text in recalled()
            provider.on_memory_write(
                "remove", target, "", metadata={"previous_content": text}
            )
            # Unowned legacy row survives the built-in remove.
            assert [tuple(row) for row in _active_rows_with_content(provider, text)] == [
                (shared_id, f"builtin_memory_{target}")
            ]
            # Re-adding the same text to the same target creates its own
            # mirror (twice: still exactly one owned mirror).
            provider.on_memory_write("add", target, text)
            provider.on_memory_write("add", target, text)
            # Deleting the ordinary/shared row by id leaves that mirror.
            assert provider._beam.forget_working(shared_id)
            active = _active_rows_with_content(provider, text)
            assert len(active) == 1
            assert active[0][1] == f"builtin_memory_{target}"
            assert active[0][0] != shared_id
            owner_row = provider._beam.conn.execute(
                "SELECT metadata_json FROM working_memory WHERE id = ?", (active[0][0],)
            ).fetchone()
            assert json.loads(owner_row[0] or "{}").get("_builtin_mirror_owner") == target
            assert text in recalled()
            provider._beam.conn.close()
        except Exception:
            failures.append(f"{name}:\n{traceback.format_exc()}")
    assert not failures, "\n\n".join(failures)


@pytest.mark.parametrize("target", ["memory", "user"])
def test_builtin_add_same_data_uri_twice_creates_single_active_mirror(
    tmp_path, monkeypatch, provider_modules, target
):
    """Re-adding the same data URI (stored as a sanitizer stub) keeps one mirror."""
    entry = "data:text/plain;base64,aGVsbG8gd29ybGQ="
    text = "prefers tea over coffee"
    for name, module in provider_modules.items():
        provider = _mirror_provider(module, tmp_path, monkeypatch, f"{name}-{target}-dup")
        provider.on_memory_write("add", target, entry)
        provider.on_memory_write("add", target, entry)
        (stored,) = _builtin_mirror_rows(provider, target)
        active = _active_rows_with_content(provider, stored)
        assert len(active) == 1
        assert active[0][1] == f"builtin_memory_{target}"

        provider.on_memory_write("add", target, text)
        provider.on_memory_write("add", target, text)
        assert _builtin_mirror_rows(provider, target).count(text) == 1
        assert len(_active_rows_with_content(provider, text)) == 1
        provider._beam.conn.close()


@pytest.mark.parametrize("provider_name", ("hermes_memory_provider", "mnemosyne_hermes"))
@pytest.mark.parametrize("target", ["memory", "user"])
def test_builtin_replace_and_remove_without_stored_content_form(
    tmp_path, monkeypatch, provider_modules, provider_name, target
):
    """An older core without stored_content_form degrades to raw matching only.

    integrations/hermes/pyproject.toml allows mnemosyne-memory>=4.0.0 with no
    upper bound, and on_memory_write swallows exceptions, so a missing symbol
    must not silently drop a replace's new entry or a remove.
    """
    import mnemosyne.core.content_sanitizer as sanitizer_module

    module = provider_modules[provider_name]
    provider = _mirror_provider(
        module, tmp_path, monkeypatch, f"{provider_name}-{target}-oldcore"
    )
    entry = "data:text/plain;base64,aGVsbG8gd29ybGQ="
    provider.on_memory_write("add", target, entry)
    (stored,) = _builtin_mirror_rows(provider, target)
    assert stored != entry

    monkeypatch.delattr(sanitizer_module, "stored_content_form")
    provider.on_memory_write(
        "replace", target, "greets the world", metadata={"previous_content": entry}
    )
    assert "greets the world" in _builtin_mirror_rows(provider, target)

    # Raw-content matching still removes a plain-text mirror without raising.
    provider.on_memory_write(
        "remove", target, "", metadata={"previous_content": "greets the world"}
    )
    assert "greets the world" not in _builtin_mirror_rows(provider, target)
    # Removing by the unmatchable (stubbed) original text must not raise either.
    provider.on_memory_write("remove", target, "", metadata={"previous_content": entry})
    provider._beam.conn.close()


def test_provider_tool_sets_match(provider_modules):
    tool_sets = {name: set(_tool_schemas(module)) for name, module in provider_modules.items()}

    assert tool_sets["hermes_memory_provider"] == tool_sets["mnemosyne_hermes"]
    assert "mnemosyne_sync_push" in tool_sets["hermes_memory_provider"]
    assert "mnemosyne_persona_list" in tool_sets["hermes_memory_provider"]
    assert "mnemosyne_triple_end" in tool_sets["hermes_memory_provider"]


def test_provider_tool_schemas_match(provider_modules):
    root_tools = _tool_schemas(provider_modules["hermes_memory_provider"])
    integration_tools = _tool_schemas(provider_modules["mnemosyne_hermes"])

    assert _json_stable(root_tools) == _json_stable(integration_tools)


def test_persona_schemas_match_canonical(provider_modules):
    """The two shipped persona tool surfaces must equal the canonical schemas.

    The surface-to-surface check above kept both copies in lockstep while they
    drifted together from mnemosyne/tool_schemas.py: the provider copies kept
    promising auto-injection, eviction, and decay after the canonical promote
    description was corrected. Pin every persona schema to the canonical
    definition so a wording fix cannot land in one place again.
    """
    from mnemosyne import tool_schemas as canonical

    canonical_by_name = {
        schema["name"]: schema
        for schema in (
            canonical.PERSONA_PROMOTE_SCHEMA,
            canonical.PERSONA_DEMOTE_SCHEMA,
            canonical.PERSONA_LIST_SCHEMA,
            canonical.PERSONA_REINFORCE_SCHEMA,
        )
    }
    for name, module in provider_modules.items():
        surface = {
            schema["name"]: schema
            for schema in module.ALL_TOOL_SCHEMAS
            if schema["name"] in canonical_by_name
        }
        assert set(surface) == set(canonical_by_name), name
        assert _json_stable(surface) == _json_stable(canonical_by_name), name


def test_provider_config_defaults_match(provider_modules):
    root_config = _config_schema(provider_modules["hermes_memory_provider"])
    integration_config = _config_schema(provider_modules["mnemosyne_hermes"])

    root_sync_roles = root_config["sync_roles"].copy()
    integration_sync_roles = integration_config["sync_roles"].copy()
    sync_roles_description = integration_sync_roles.pop("description")
    root_sync_roles.pop("description")
    root_without_sync_roles = root_config.copy()
    integration_without_sync_roles = integration_config.copy()
    root_without_sync_roles.pop("sync_roles")
    integration_without_sync_roles.pop("sync_roles")

    assert _json_stable(root_without_sync_roles) == _json_stable(integration_without_sync_roles)
    assert _json_stable(root_sync_roles) == _json_stable(integration_sync_roles)
    assert "stringified YAML/JSON lists are not parsed" in sync_roles_description
    assert "no valid roles disable it and log one warning" in sync_roles_description
    assert "initialize() kwarg > Hermes memory.mnemosyne config" in sync_roles_description

    assert root_config["auto_sleep"]["default"] is True
    assert root_config["sync_roles"]["default"] == ["user"]
    assert root_config["default_scope"]["choices"] == ["session", "global"]
    assert root_config["default_scope"]["default"] == "session"
    assert root_config["write_classifier"]["choices"] == ["off", "warn", "strict"]
    assert root_config["write_classifier"]["default"] == "off"
    assert "kwarg overrides" in root_config["write_classifier"]["description"]
    assert root_config["tools"]["default"] is None


def test_auto_sleep_runtime_default_enabled(monkeypatch, provider_modules):
    monkeypatch.delenv("MNEMOSYNE_AUTO_SLEEP_ENABLED", raising=False)

    for module in provider_modules.values():
        provider = module.MnemosyneMemoryProvider()
        assert provider._auto_sleep_enabled is True


@pytest.mark.parametrize("value", ["0", "false", "no", "off"])
def test_auto_sleep_env_can_disable_default(monkeypatch, provider_modules, value):
    monkeypatch.setenv("MNEMOSYNE_AUTO_SLEEP_ENABLED", value)

    for module in provider_modules.values():
        provider = module.MnemosyneMemoryProvider()
        assert provider._auto_sleep_enabled is False


@pytest.mark.parametrize("configured", [False, "false", 0])
def test_auto_sleep_config_can_disable_default(tmp_path, monkeypatch, provider_modules, configured):
    monkeypatch.delenv("MNEMOSYNE_AUTO_SLEEP_ENABLED", raising=False)
    (tmp_path / "config.yaml").write_text(
        yaml.safe_dump({"memory": {"provider": "mnemosyne", "mnemosyne": {"auto_sleep": configured}}})
    )

    for module in provider_modules.values():
        provider = _provider_for_config(module, tmp_path)
        provider._apply_provider_config({})
        assert provider._auto_sleep_enabled is False


@pytest.mark.parametrize(
    ("env_value", "config_value", "kwarg_value", "expected"),
    [
        ("0", False, True, True),
        ("1", True, False, False),
        ("0", False, "true", True),
        ("1", True, "false", False),
    ],
)
def test_auto_sleep_kwargs_have_highest_precedence(
    tmp_path, monkeypatch, provider_modules, env_value, config_value, kwarg_value, expected
):
    monkeypatch.setenv("MNEMOSYNE_AUTO_SLEEP_ENABLED", env_value)
    (tmp_path / "config.yaml").write_text(
        yaml.safe_dump({"memory": {"provider": "mnemosyne", "mnemosyne": {"auto_sleep": config_value}}})
    )

    for module in provider_modules.values():
        provider = _provider_for_config(module, tmp_path)
        provider._apply_provider_config({"auto_sleep": kwarg_value})
        assert provider._auto_sleep_enabled is expected


def test_save_config_persists_auto_sleep_default_when_missing(tmp_path, provider_modules):
    (tmp_path / "config.yaml").write_text(
        "memory:\n"
        "  provider: mnemosyne\n"
        "  mnemosyne:\n"
        "    sleep_threshold: 75\n"
    )

    for name, module in provider_modules.items():
        hermes_home = tmp_path / name
        hermes_home.mkdir()
        (hermes_home / "config.yaml").write_text((tmp_path / "config.yaml").read_text())

        provider = module.MnemosyneMemoryProvider.__new__(module.MnemosyneMemoryProvider)
        provider.save_config({}, str(hermes_home))

        cfg = yaml.safe_load((hermes_home / "config.yaml").read_text())
        mnemosyne_cfg = cfg["memory"]["mnemosyne"]
        assert mnemosyne_cfg["auto_sleep"] is True
        assert mnemosyne_cfg["sleep_threshold"] == 75


def test_save_config_respects_auto_sleep_env_opt_out(tmp_path, monkeypatch, provider_modules):
    monkeypatch.setenv("MNEMOSYNE_AUTO_SLEEP_ENABLED", "0")

    for name, module in provider_modules.items():
        hermes_home = tmp_path / name
        hermes_home.mkdir()
        (hermes_home / "config.yaml").write_text(
            "memory:\n"
            "  provider: mnemosyne\n"
            "  mnemosyne:\n"
            "    sleep_threshold: 75\n"
        )

        provider = module.MnemosyneMemoryProvider.__new__(module.MnemosyneMemoryProvider)
        provider.save_config({}, str(hermes_home))

        cfg = yaml.safe_load((hermes_home / "config.yaml").read_text())
        mnemosyne_cfg = cfg["memory"]["mnemosyne"]
        assert mnemosyne_cfg["auto_sleep"] is False
        assert mnemosyne_cfg["sleep_threshold"] == 75


def test_save_config_preserves_explicit_auto_sleep_false(tmp_path, provider_modules):
    for name, module in provider_modules.items():
        hermes_home = tmp_path / name
        hermes_home.mkdir()
        (hermes_home / "config.yaml").write_text(
            "memory:\n"
            "  provider: mnemosyne\n"
            "  mnemosyne:\n"
            "    auto_sleep: false\n"
        )

        provider = module.MnemosyneMemoryProvider.__new__(module.MnemosyneMemoryProvider)
        provider.save_config({}, str(hermes_home))

        cfg = yaml.safe_load((hermes_home / "config.yaml").read_text())
        assert cfg["memory"]["mnemosyne"]["auto_sleep"] is False


def test_tool_whitelist_omitted_exposes_all_tools(tmp_path, provider_modules):
    _write_mnemosyne_config(tmp_path, None)

    observed = {}
    for name, module in provider_modules.items():
        provider = _provider_for_config(module, tmp_path)
        observed[name] = _schema_names(provider)

    all_tools = list(_tool_schemas(provider_modules["hermes_memory_provider"]))
    assert observed["hermes_memory_provider"] == all_tools
    assert observed["mnemosyne_hermes"] == all_tools


def test_tool_whitelist_uses_hermes_home_before_initialize(tmp_path, monkeypatch, provider_modules):
    allowed = ["mnemosyne_remember", "mnemosyne_recall"]
    _write_mnemosyne_config(tmp_path, allowed)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))

    for module in provider_modules.values():
        provider = module.MnemosyneMemoryProvider()
        assert _schema_names(provider) == allowed
        assert _json_stable(provider.get_tool_schemas()) == _json_stable(
            _filtered_schemas(module, allowed)
        )
        assert provider.has_tool("mnemosyne_remember") is True
        assert provider.has_tool("mnemosyne_forget") is False


@pytest.mark.parametrize("hermes_home", [None, ""])
def test_tool_whitelist_without_home_preserves_full_surface(
    tmp_path, monkeypatch, provider_modules, hermes_home
):
    default_home = tmp_path / "home"
    default_hermes_home = default_home / ".hermes"
    default_hermes_home.mkdir(parents=True)
    _write_mnemosyne_config(default_hermes_home, ["mnemosyne_remember"])
    monkeypatch.setenv("HOME", str(default_home))
    if hermes_home is None:
        monkeypatch.delenv("HERMES_HOME", raising=False)
    else:
        monkeypatch.setenv("HERMES_HOME", hermes_home)

    expected = PROVIDER_TOOL_NAMES
    for module in provider_modules.values():
        assert _schema_names(module.MnemosyneMemoryProvider()) == expected


def test_explicit_hermes_home_overrides_environment(tmp_path, monkeypatch):
    from mnemosyne.hermes_config import read_hermes_config_key

    explicit_home = tmp_path / "explicit"
    env_home = tmp_path / "environment"
    explicit_home.mkdir()
    env_home.mkdir()
    _write_mnemosyne_config(explicit_home, ["mnemosyne_remember"])
    _write_mnemosyne_config(env_home, ["mnemosyne_recall"])
    monkeypatch.setenv("HERMES_HOME", str(env_home))

    assert read_hermes_config_key(str(explicit_home), "tools") == ["mnemosyne_remember"]
    assert read_hermes_config_key(None, "tools") == ["mnemosyne_recall"]
    assert read_hermes_config_key("", "tools") == ["mnemosyne_recall"]


def test_tool_whitelist_null_exposes_all_tools(tmp_path, monkeypatch, provider_modules):
    (tmp_path / "config.yaml").write_text(
        "memory:\n"
        "  provider: mnemosyne\n"
        "  mnemosyne:\n"
        "    tools: null\n"
    )

    monkeypatch.delenv("HERMES_HOME", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "empty-home"))
    expected = PROVIDER_TOOL_NAMES
    for module in provider_modules.values():
        provider = _provider_for_config(module, tmp_path)
        assert _schema_names(provider) == expected
        assert _json_stable(provider.get_tool_schemas()) == _json_stable(
            _filtered_schemas(module, expected)
        )


@pytest.mark.parametrize("null_value", ["null", "Null", "NULL", "~", ""])
def test_tool_whitelist_null_without_yaml_exposes_all_tools(
    tmp_path, monkeypatch, provider_modules, null_value
):
    """The minimal config parser must preserve YAML null as no whitelist."""
    (tmp_path / "config.yaml").write_text(
        "memory:\n"
        "  mnemosyne:\n"
        f"    tools: {null_value}\n"
    )
    monkeypatch.setitem(sys.modules, "yaml", None)

    for module in provider_modules.values():
        provider = _provider_for_config(module, tmp_path)
        assert _schema_names(provider) == PROVIDER_TOOL_NAMES
        assert _json_stable(provider.get_tool_schemas()) == _json_stable(
            _filtered_schemas(module, PROVIDER_TOOL_NAMES)
        )
        assert provider.has_tool("mnemosyne_remember") is True


def test_uninitialized_primary_tool_call_diverges_by_provider(
    tmp_path, monkeypatch, provider_modules
):
    """Intentional divergence: only mnemosyne_hermes lazy-inits on first tool call.

    The previous shared-loop assertion required memory_unavailable from both
    providers. hermes_memory_provider still returns that uninitialized response.
    mnemosyne_hermes lazy-initializes on a primary-context tool call when Hermes
    never called initialize(), so it must not return memory_unavailable.
    """
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("MNEMOSYNE_DATA_DIR", str(tmp_path / "data"))

    root = _provider_for_config(provider_modules["hermes_memory_provider"], tmp_path)
    assert json.loads(
        root.handle_tool_call("mnemosyne_remember", {"content": "x"})
    ) == {
        "status": "memory_unavailable",
        "tool": "mnemosyne_remember",
        "reason": "Mnemosyne not initialized",
        "reason_code": "never_initialized",
        "error": "Mnemosyne unavailable: Mnemosyne not initialized",
    }

    packaged = _provider_for_config(provider_modules["mnemosyne_hermes"], tmp_path)
    try:
        result = json.loads(
            packaged.handle_tool_call("mnemosyne_remember", {"content": "x"})
        )
        assert result.get("status") != "memory_unavailable", result
        assert "not initialized" not in str(result).lower()
        assert result.get("status") == "stored"
        assert result.get("memory_id")
    finally:
        packaged.shutdown()


@pytest.mark.parametrize(
    ("tools", "expected", "unknown"),
    [
        (None, PROVIDER_TOOL_NAMES, False),
        (["mnemosyne_remember", "mnemosyne_recall"], ["mnemosyne_remember", "mnemosyne_recall"], False),
        ([], [], False),
        (["mnemosyne_not_real"], None, True),
        # issue #1021: a serialized "None"/"null" (any case) or empty
        # string must resolve the same as real None, not as an unknown
        # tool name or an empty allowlist.
        ("None", PROVIDER_TOOL_NAMES, False),
        ("null", PROVIDER_TOOL_NAMES, False),
        ("NoNe", PROVIDER_TOOL_NAMES, False),
        ("  nUlL  ", PROVIDER_TOOL_NAMES, False),
        ("", PROVIDER_TOOL_NAMES, False),
    ],
)
def test_tool_whitelist_without_yaml_matches_pyyaml(
    tmp_path, monkeypatch, provider_modules, tools, expected, unknown
):
    """The fallback parser must preserve PyYAML allowlist semantics."""
    _write_mnemosyne_config(tmp_path, tools)

    normal = {}
    for name, module in provider_modules.items():
        provider = _provider_for_config(module, tmp_path)
        if unknown:
            with pytest.raises(ValueError, match="Unknown Mnemosyne tool.*mnemosyne_not_real") as exc_info:
                provider.get_tool_schemas()
            normal[name] = {
                "exception": str(exc_info.value),
                "dispatch": json.loads(
                    provider.handle_tool_call("mnemosyne_remember", {"content": "x"})
                ),
            }
        else:
            assert _schema_names(provider) == expected
            if expected:
                normal[name] = {
                    "schemas": _json_stable(provider.get_tool_schemas()),
                    "has_tool": {tool_name: provider.has_tool(tool_name) for tool_name in expected},
                    "rejected": json.loads(
                        provider.handle_tool_call("mnemosyne_forget", {"memory_id": "x"})
                    ),
                }
            else:
                assert provider.has_tool("mnemosyne_remember") is False
                normal[name] = json.loads(
                    provider.handle_tool_call("mnemosyne_remember", {"content": "x"})
                )

    monkeypatch.setitem(sys.modules, "yaml", None)
    for name, module in provider_modules.items():
        provider = _provider_for_config(module, tmp_path)
        if unknown:
            with pytest.raises(ValueError, match="Unknown Mnemosyne tool.*mnemosyne_not_real") as exc_info:
                provider.get_tool_schemas()
            assert str(exc_info.value) == normal[name]["exception"]
            assert json.loads(
                provider.handle_tool_call("mnemosyne_remember", {"content": "x"})
            ) == normal[name]["dispatch"]
        else:
            assert _schema_names(provider) == expected
            if expected:
                assert _json_stable(provider.get_tool_schemas()) == normal[name]["schemas"]
                assert {tool_name: provider.has_tool(tool_name) for tool_name in expected} == normal[name]["has_tool"]
                assert json.loads(
                    provider.handle_tool_call("mnemosyne_forget", {"memory_id": "x"})
                ) == normal[name]["rejected"]
            else:
                assert provider.has_tool("mnemosyne_remember") is False
                assert json.loads(provider.handle_tool_call("mnemosyne_remember", {"content": "x"})) == normal[name]


def test_tool_whitelist_re_resolves_after_initialize_home_changes(
    tmp_path, monkeypatch, provider_modules
):
    """initialize() must supersede pre-discovery HERMES_HOME tool selection."""
    env_home = tmp_path / "environment"
    initialized_home = tmp_path / "initialized"
    env_home.mkdir()
    initialized_home.mkdir()
    _write_mnemosyne_config(env_home, ["mnemosyne_remember"])
    _write_mnemosyne_config(initialized_home, ["mnemosyne_recall"])
    monkeypatch.setenv("HERMES_HOME", str(env_home))

    for module in provider_modules.values():
        provider = module.MnemosyneMemoryProvider()
        assert _schema_names(provider) == ["mnemosyne_remember"]
        assert provider.has_tool("mnemosyne_remember") is True
        assert provider.has_tool("mnemosyne_recall") is False

        provider.initialize(
            "allowlist-home-change",
            hermes_home=str(initialized_home),
            agent_context="subagent",
        )

        assert _schema_names(provider) == ["mnemosyne_recall"]
        assert provider.has_tool("mnemosyne_remember") is False
        assert provider.has_tool("mnemosyne_recall") is True


def test_tool_whitelist_filters_schemas_before_routing(tmp_path, provider_modules):
    allowed = ["mnemosyne_remember", "mnemosyne_recall", "mnemosyne_sleep"]
    _write_mnemosyne_config(tmp_path, allowed)

    observed = {}
    for name, module in provider_modules.items():
        provider = _provider_for_config(module, tmp_path)
        observed[name] = _schema_names(provider)
        assert provider.has_tool("mnemosyne_remember") is True
        assert provider.has_tool("mnemosyne_forget") is False
        assert provider.has_tool("mnemosyne_batch") is False
        rejected = json.loads(provider.handle_tool_call("mnemosyne_forget", {"memory_id": "x"}))
        assert rejected == {"error": "Unknown Mnemosyne tool: mnemosyne_forget"}
        rejected_batch = json.loads(provider.handle_tool_call("mnemosyne_batch", {"operations": []}))
        assert rejected_batch == {"error": "Unknown Mnemosyne tool: mnemosyne_batch"}

    assert observed["hermes_memory_provider"] == allowed
    assert observed["mnemosyne_hermes"] == allowed
    assert "mnemosyne_forget" not in observed["hermes_memory_provider"]
    # Hermes builds its tool routing map from exposed schemas; filtered-out
    # names must therefore be absent from that registration surface.
    assert "mnemosyne_forget" not in set(observed["mnemosyne_hermes"])


def test_tool_whitelist_empty_list_exposes_no_tools(tmp_path, provider_modules):
    (tmp_path / "config.yaml").write_text(
        "memory:\n"
        "  provider: mnemosyne\n"
        "  mnemosyne:\n"
        "    tools: []\n"
    )

    for module in provider_modules.values():
        provider = _provider_for_config(module, tmp_path)
        assert provider.get_tool_schemas() == []


def test_tool_whitelist_unknown_name_fails_loudly(tmp_path, provider_modules):
    _write_mnemosyne_config(tmp_path, ["mnemosyne_remember", "mnemosyne_not_real"])

    for module in provider_modules.values():
        provider = _provider_for_config(module, tmp_path)
        with pytest.raises(ValueError, match="Unknown Mnemosyne tool.*mnemosyne_not_real"):
            provider.get_tool_schemas()


def test_tool_whitelist_unknown_name_fails_at_initialize(tmp_path, provider_modules):
    """issue #1063: initialize() itself must reject a bad allowlist.

    Before this, an unknown tool name passed construction cleanly and only
    raised once something called get_tool_schemas()/handle_tool_call, i.e. at
    the first tool-list or tool-call request. hermes_home is not known until
    initialize() binds it, so the check has to live there, not in __init__.
    """
    _write_mnemosyne_config(tmp_path, ["mnemosyne_remember", "mnemosyne_not_real"])

    for module in provider_modules.values():
        provider = module.MnemosyneMemoryProvider()
        with pytest.raises(ValueError, match="Unknown Mnemosyne tool.*mnemosyne_not_real"):
            provider.initialize("bad-tools", hermes_home=str(tmp_path), agent_context="primary")
        assert provider._beam is None

        # A skip-context init (subagent/cron/...) binds hermes_home the same
        # way and must fail just as loudly, not only the primary path.
        with pytest.raises(ValueError, match="Unknown Mnemosyne tool.*mnemosyne_not_real"):
            provider.initialize("bad-tools-subagent", hermes_home=str(tmp_path), agent_context="subagent")

    # Config-reload behavior is unchanged: correcting the file and
    # initializing again must succeed and see the fix, not a cached failure.
    _write_mnemosyne_config(tmp_path, ["mnemosyne_remember"])
    for module in provider_modules.values():
        provider = module.MnemosyneMemoryProvider()
        provider.initialize("good-tools", hermes_home=str(tmp_path), agent_context="primary")
        try:
            assert _schema_names(provider) == ["mnemosyne_remember"]
        finally:
            provider.shutdown()


def test_tool_whitelist_unknown_name_on_reinit_releases_active_state(tmp_path, provider_modules):
    """issue #1073 (CodeRabbit): a re-init that fails tool validation must not
    leave a previously active instance registered as module-active, or
    holding the host-LLM backend lease, once its beam has been cleared.

    Asserts the per-instance flags rather than the module-global counters:
    other tests in this file share these same module-scoped provider
    modules and some leave a provider initialized without shutting it
    down, so the global count is not a clean signal here.
    """
    from mnemosyne.core.llm_backends import get_host_llm_backend, set_host_llm_backend

    for module in provider_modules.values():
        _write_mnemosyne_config(tmp_path, ["mnemosyne_remember"])
        provider = module.MnemosyneMemoryProvider()
        try:
            provider.initialize("healthy", hermes_home=str(tmp_path), agent_context="primary")
            assert provider._beam is not None
            assert provider._is_active_in_module is True
            assert get_host_llm_backend() is not None
            assert provider._owns_host_llm_backend is True

            _write_mnemosyne_config(tmp_path, ["mnemosyne_remember", "mnemosyne_not_real"])
            with pytest.raises(ValueError, match="Unknown Mnemosyne tool.*mnemosyne_not_real"):
                provider.initialize("reinit-bad-tools", hermes_home=str(tmp_path), agent_context="primary")

            assert provider._beam is None
            assert provider._is_active_in_module is False
            assert provider._owns_host_llm_backend is False
        finally:
            provider.shutdown()
            set_host_llm_backend(None)


def test_config_reader_tolerates_null_and_non_mapping_levels(tmp_path):
    from mnemosyne.hermes_config import read_hermes_config_key

    cases = [
        "memory:\n",
        "memory: []\n",
        "memory:\n  mnemosyne:\n",
        "memory:\n  mnemosyne: []\n",
        "[]\n",
    ]
    for index, body in enumerate(cases):
        hermes_home = tmp_path / f"case-{index}"
        hermes_home.mkdir()
        (hermes_home / "config.yaml").write_text(body)
        assert read_hermes_config_key(str(hermes_home), "tools") is None


@pytest.mark.parametrize(
    ("env_name", "helper_name", "default", "custom"),
    [
        ("MNEMOSYNE_SYNC_TURN_USER_LIMIT", "_sync_turn_user_limit", 500, 123),
        ("MNEMOSYNE_SYNC_TURN_ASSISTANT_LIMIT", "_sync_turn_assistant_limit", 800, 234),
    ],
)
def test_provider_sync_limit_helpers_match(monkeypatch, provider_modules, env_name, helper_name, default, custom):
    monkeypatch.delenv(env_name, raising=False)
    assert {name: getattr(module, helper_name)() for name, module in provider_modules.items()} == {
        "hermes_memory_provider": default,
        "mnemosyne_hermes": default,
    }

    monkeypatch.setenv(env_name, str(custom))
    assert {name: getattr(module, helper_name)() for name, module in provider_modules.items()} == {
        "hermes_memory_provider": custom,
        "mnemosyne_hermes": custom,
    }

    monkeypatch.setenv(env_name, "-10")
    assert {name: getattr(module, helper_name)() for name, module in provider_modules.items()} == {
        "hermes_memory_provider": 0,
        "mnemosyne_hermes": 0,
    }

    monkeypatch.setenv(env_name, "not-an-int")
    assert {name: getattr(module, helper_name)() for name, module in provider_modules.items()} == {
        "hermes_memory_provider": default,
        "mnemosyne_hermes": default,
    }


class _FakeBeam:
    def __init__(self):
        self.calls = []

    def remember(self, **kwargs):
        self.calls.append(kwargs)
        return "fake-memory-id"


def _new_provider(module, *, scope="session", roles=("user", "assistant")):
    provider = module.MnemosyneMemoryProvider.__new__(module.MnemosyneMemoryProvider)
    provider._beam = _FakeBeam()
    provider._agent_context = ""
    provider._skip_contexts = set()
    provider._sync_roles = set(roles)
    provider._default_scope = scope
    provider._should_filter = lambda _content: False
    provider._capture_identity_signals = lambda _content: None
    provider._turn_count = 0
    provider._auto_sleep_enabled = False
    provider._audit_event = lambda *args, **kwargs: None
    return provider


@pytest.mark.parametrize(
    ("profile_isolation", "has_active_beam", "args", "expected_kwargs"),
    [
        (
            True,
            True,
            {"repair_vec_working": True, "dry_run": True},
            {
                "repair_vec_working": True,
                "dry_run": True,
                "bank": "isolated-profile",
            },
        ),
        (
            True,
            True,
            {},
            {
                "repair_vec_working": False,
                "dry_run": False,
                "bank": "isolated-profile",
            },
        ),
        (False, True, {}, {"repair_vec_working": False, "dry_run": False}),
        (True, False, {}, {"repair_vec_working": False, "dry_run": False}),
    ],
)
def test_provider_diagnose_forwards_options_and_routes_only_active_isolated_bank(
    monkeypatch, provider_modules, profile_isolation, has_active_beam, args, expected_kwargs
):
    """Both shipped providers must preserve diagnose options and active-bank routing."""
    calls = []

    def fake_run_diagnostics(**kwargs):
        calls.append(kwargs)
        return {"checks_total": 0, "key_findings": [], "entries": []}

    monkeypatch.setattr("mnemosyne.diagnose.run_diagnostics", fake_run_diagnostics)

    observed = {}
    for name, module in provider_modules.items():
        provider = module.MnemosyneMemoryProvider.__new__(module.MnemosyneMemoryProvider)
        provider._beam = object() if has_active_beam else None
        provider._profile_isolation_enabled = profile_isolation
        provider._sync_turn_diagnostics = lambda: {}

        def resolve_profile_bank():
            if not (profile_isolation and has_active_beam):
                pytest.fail("inactive or non-isolated diagnostics must not resolve a named bank")
            return "isolated-profile"

        provider._resolve_profile_bank = resolve_profile_bank
        json.loads(provider._handle_diagnose(args))
        observed[name] = calls[-1]

    assert len(calls) == len(provider_modules)
    assert observed == {name: expected_kwargs for name in provider_modules}


class _ObservedLock:
    """A real lock with a deterministic signal when a worker tries to enter it."""

    def __init__(self):
        self._lock = threading.Lock()
        self.waiting = threading.Event()

    def acquire(self, *args, **kwargs):
        self.waiting.set()
        return self._lock.acquire(*args, **kwargs)

    def release(self):
        self._lock.release()

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *args):
        self.release()


class _ObservedRLock(_ObservedLock):
    def __init__(self):
        self._lock = threading.RLock()
        self.waiting = threading.Event()


def test_provider_lazy_beam_lock_initialization_is_thread_safe(monkeypatch, provider_modules):
    """Concurrent __new__ callers publish and receive one lock in both providers."""
    real_lock = threading.Lock

    for module in provider_modules.values():
        module_threading = module.threading
        provider = module.MnemosyneMemoryProvider.__new__(module.MnemosyneMemoryProvider)
        creation_barrier = threading.Barrier(2)
        created = []
        returned = []
        failures = []

        def racing_lock():
            # Each worker has already observed a missing lock before either
            # candidate can be constructed. This makes the old check-then-set
            # implementation reliably install and return separate locks.
            creation_barrier.wait(timeout=1)
            candidate = real_lock()
            created.append(candidate)
            return candidate

        def get_lock():
            try:
                returned.append(provider._ensure_beam_access_lock())
            except BaseException as exc:  # pragma: no cover - asserted below
                failures.append(exc)

        workers = [threading.Thread(target=get_lock) for _ in range(2)]
        # `threading` is a shared stdlib module, so replace only this provider
        # module's binding rather than patching threading.Lock process-wide.
        monkeypatch.setattr(
            module,
            "threading",
            types.SimpleNamespace(RLock=racing_lock),
        )
        try:
            for worker in workers:
                worker.start()
            for worker in workers:
                worker.join(timeout=1)
        finally:
            monkeypatch.setattr(module, "threading", module_threading)

        assert not any(worker.is_alive() for worker in workers)
        assert failures == []
        assert len(created) == 2
        assert len(returned) == 2
        assert returned[0] is returned[1]
        assert provider._beam_access_lock is returned[0]


def test_provider_diagnose_waits_for_held_active_beam_lock(monkeypatch, provider_modules):
    """Both providers serialize active diagnostics with auto-sleep Beam access."""
    started = threading.Event()

    def fake_run_diagnostics(**_kwargs):
        started.set()
        return {"checks_total": 0, "key_findings": [], "entries": []}

    monkeypatch.setattr("mnemosyne.diagnose.run_diagnostics", fake_run_diagnostics)

    for module in provider_modules.values():
        provider = module.MnemosyneMemoryProvider.__new__(module.MnemosyneMemoryProvider)
        provider._beam = type("Beam", (), {"db_path": None})()
        provider._profile_isolation_enabled = False
        provider._sync_turn_diagnostics = lambda: {}
        lock = _ObservedLock()
        provider._beam_access_lock = lock
        lock.acquire()
        lock.waiting.clear()
        result = []
        worker = threading.Thread(target=lambda: result.append(provider._handle_diagnose({})))
        try:
            worker.start()
            assert lock.waiting.wait(timeout=1), "diagnostics did not attempt the active Beam lock"
            assert not started.is_set(), "diagnostics ran while Beam access was held"
        finally:
            lock.release()
            worker.join(timeout=1)
        assert not worker.is_alive(), "diagnostics did not finish after Beam access was released"
        assert started.is_set()
        assert json.loads(result[0])["checks_total"] == 0
        started.clear()


def test_provider_diagnose_reports_isolated_bank_not_populated_default(
    tmp_path, monkeypatch, provider_modules
):
    """Provider diagnostics must report named-bank counts instead of default-bank counts."""
    from mnemosyne import diagnose
    from mnemosyne.core.memory import Mnemosyne

    monkeypatch.setenv("MNEMOSYNE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr(diagnose, "LOG_DIR", tmp_path / "logs")

    default_memory = Mnemosyne(session_id="default-session")
    default_memory.beam.remember("default one", source="test")
    default_memory.beam.remember("default two", source="test")
    isolated_memory = Mnemosyne(session_id="isolated-session", bank="isolated-profile")
    isolated_memory.beam.remember("isolated one", source="test")

    def active_bank_rows():
        """Snapshot the source rows a vec_working repair is allowed to inspect."""
        conn = isolated_memory.beam.conn
        snapshot: dict[str, object] = {}
        for table in ("working_memory", "memory_embeddings", "vec_working"):
            try:
                columns = [row[1] for row in conn.execute(f"PRAGMA table_info({table})")]
                order_column = columns[0]
                snapshot[table] = conn.execute(
                    f"SELECT * FROM {table} ORDER BY {order_column}"
                ).fetchall()
            except Exception as exc:
                snapshot[table] = ("unavailable", type(exc).__name__)
        return snapshot

    def vec_working_output(result):
        return {
            key: result[key]
            for key in (
                "active_provider_vec_working",
                "active_provider_vec_working_error",
                "active_provider_vec_working_repair",
            )
            if key in result
        }

    observed = {}
    for name, module in provider_modules.items():
        provider = module.MnemosyneMemoryProvider.__new__(module.MnemosyneMemoryProvider)
        provider._beam = isolated_memory.beam
        provider._profile_isolation_enabled = True
        provider._resolve_profile_bank = lambda: "isolated-profile"
        provider._sync_turn_diagnostics = lambda: {}

        result = json.loads(provider._handle_diagnose({}))
        entries = {entry["check"]: entry["status"] for entry in result["entries"]}
        source_before_dry_run = active_bank_rows()
        dry_run = json.loads(provider._handle_diagnose({"repair_vec_working": True, "dry_run": True}))
        source_after_dry_run = active_bank_rows()
        assert source_after_dry_run == source_before_dry_run
        observed[name] = {
            "resolved_bank": result["resolved_bank"],
            "working_total": entries["working_total"],
            "db_path": entries["db_path"],
            "vec_working": vec_working_output(result),
            "vec_working_dry_run": vec_working_output(dry_run),
        }

    assert {
        name: {key: observed[name][key] for key in ("resolved_bank", "working_total", "db_path")}
        for name in provider_modules
    } == {
        name: {
            "resolved_bank": "isolated-profile",
            "working_total": "1",
            "db_path": str(isolated_memory.db_path),
        }
        for name in provider_modules
    }
    for result in observed.values():
        assert set(result["vec_working"]) & {
            "active_provider_vec_working",
            "active_provider_vec_working_error",
        }
        assert set(result["vec_working_dry_run"]) & {
            "active_provider_vec_working_repair",
            "active_provider_vec_working_error",
        }
        repair = result["vec_working_dry_run"].get("active_provider_vec_working_repair")
        if repair is not None:
            assert repair["status"] == "dry_run"
            assert repair["inserted"] == 0
            assert repair["after"] == repair["before"]
    assert observed["hermes_memory_provider"]["vec_working"] == observed["mnemosyne_hermes"]["vec_working"]
    assert observed["hermes_memory_provider"]["vec_working_dry_run"] == observed["mnemosyne_hermes"][
        "vec_working_dry_run"
    ]


def test_packaged_provider_auto_sleep_uses_worker_local_beam(monkeypatch, provider_modules):
    """The packaged daemon must never pass its main-thread Beam into sleep."""
    module = provider_modules["mnemosyne_hermes"]
    provider = module.MnemosyneMemoryProvider.__new__(module.MnemosyneMemoryProvider)
    source_calls = []
    worker_beams = []

    class SourceBeam:
        session_id = "session-a"
        db_path = "/tmp/isolated.db"
        author_id = "author-a"
        author_type = "user"
        channel_id = "channel-a"

        def get_working_stats(self):
            return {"total": 2}

        def _count_unconsolidated_before(self, _cutoff):
            return 1

        def sleep_all_sessions(self):
            source_calls.append("sleep_all_sessions")

        def sleep(self):
            source_calls.append("sleep")

    class WorkerBeam:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            worker_beams.append(self)

        def sleep_all_sessions(self):
            source_calls.append(("worker", "sleep_all_sessions"))

        def sleep(self):
            source_calls.append(("worker", "sleep"))

    class InlineThread:
        def __init__(self, *, target, daemon):
            assert daemon is True
            self._target = target

        def start(self):
            self._target()

        def join(self, timeout=None):
            assert timeout == provider._AUTO_SLEEP_TIMEOUT_SECONDS

        def is_alive(self):
            return False

    provider._beam = SourceBeam()
    provider._auto_sleep_threshold = 1
    provider._beam_access_lock = threading.Lock()
    provider._reserve_reflection_budget_locked = lambda _reason: None
    monkeypatch.setattr(module, "_get_beam_class", lambda: WorkerBeam)
    monkeypatch.setattr(module, "threading", types.SimpleNamespace(Thread=InlineThread))

    provider._maybe_auto_sleep()

    assert len(worker_beams) == 1
    assert worker_beams[0] is not provider._beam
    assert worker_beams[0].kwargs == {
        "session_id": "session-a",
        "db_path": "/tmp/isolated.db",
        "author_id": "author-a",
        "author_type": "user",
        "channel_id": "channel-a",
    }
    # Session-scoped only (#771): the worker beam is bound to the triggering
    # session, so it must run sleep() rather than sleep_all_sessions(), which
    # would sweep every session in a shared-surface DB.
    assert source_calls == [("worker", "sleep")]


def test_provider_remember_extract_uses_default_scope(provider_modules):
    observed = {}
    for name, module in provider_modules.items():
        provider = _new_provider(module, scope="session")
        result = json.loads(provider._handle_remember({
            "content": f"extract scope {name}",
            "extract": True,
        }))
        observed[name] = {
            "status": result.get("status"),
            "scope": provider._beam.calls[0]["scope"],
        }

    assert observed["hermes_memory_provider"] == observed["mnemosyne_hermes"]
    assert observed["hermes_memory_provider"] == {"status": "stored", "scope": "session"}


@pytest.mark.parametrize("scope", ["session", "global"])
def test_provider_sync_turn_scope_and_truncation_match(monkeypatch, provider_modules, scope):
    monkeypatch.setenv("MNEMOSYNE_SYNC_TURN_USER_LIMIT", "7")
    monkeypatch.setenv("MNEMOSYNE_SYNC_TURN_ASSISTANT_LIMIT", "9")

    observed = {}
    for name, module in provider_modules.items():
        provider = _new_provider(module, scope=scope)
        provider.sync_turn("user-content", "assistant-content")
        observed[name] = provider._beam.calls

    assert observed["hermes_memory_provider"] == observed["mnemosyne_hermes"]
    assert [call["scope"] for call in observed["hermes_memory_provider"]] == [scope, scope]
    assert [call["content"] for call in observed["hermes_memory_provider"]] == [
        "[USER] user-co",
        "[ASSISTANT] assistant",
    ]


def test_provider_sync_turn_zero_limit_means_untruncated(monkeypatch, provider_modules):
    monkeypatch.setenv("MNEMOSYNE_SYNC_TURN_USER_LIMIT", "0")
    monkeypatch.setenv("MNEMOSYNE_SYNC_TURN_ASSISTANT_LIMIT", "0")

    observed = {}
    for name, module in provider_modules.items():
        provider = _new_provider(module)
        provider.sync_turn("user-content", "assistant-content")
        observed[name] = [call["content"] for call in provider._beam.calls]

    assert observed["hermes_memory_provider"] == observed["mnemosyne_hermes"]
    assert observed["hermes_memory_provider"] == [
        "[USER] user-content",
        "[ASSISTANT] assistant-content",
    ]


def test_sync_adapter_schema_and_lifecycle_surface_match(sync_modules):
    root_sync = sync_modules["hermes_memory_provider"]
    integration_sync = sync_modules["mnemosyne_hermes"]

    assert _json_stable(integration_sync.ALL_SYNC_TOOL_SCHEMAS) == _json_stable(root_sync.ALL_SYNC_TOOL_SCHEMAS)

    for module in sync_modules.values():
        adapter = module.SyncAdapter.__new__(module.SyncAdapter)
        adapter._engine = object()
        assert adapter.start() is True
        assert _json_stable(adapter.tool_schemas) == _json_stable(root_sync.ALL_SYNC_TOOL_SCHEMAS)
        adapter.shutdown()
        assert adapter.tool_schemas == []


class _FakeSyncEngine:
    def __init__(self, beam_instance, encryption=None, **kwargs):
        self.beam_instance = beam_instance
        self.encryption = encryption
        self.kwargs = kwargs
        self.device_id = "fake-device"


class _FakeSyncEncryption:
    def __init__(self, key_source):
        self.key_source = key_source

    @classmethod
    def from_config(cls, key_source=None, **_kwargs):
        return cls(key_source)


class _UnexpectedBeam:
    def __init__(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs


class _FakeSurfaceConnection:
    def execute(self, _sql, _params=()):
        return self

    def fetchone(self):
        return (0, 0)


class _FakeSurfaceBeam:
    session_id = "hermes_shared_surface"
    conn = _FakeSurfaceConnection()


def _install_fake_sync_modules(monkeypatch):
    import types

    fake_sync = types.ModuleType("mnemosyne.core.sync")
    fake_sync.SyncEngine = _FakeSyncEngine
    fake_sync.SyncEncryption = _FakeSyncEncryption
    fake_beam = types.ModuleType("mnemosyne.core.beam")
    fake_beam.BeamMemory = _UnexpectedBeam
    monkeypatch.setitem(sys.modules, "mnemosyne.core.sync", fake_sync)
    monkeypatch.setitem(sys.modules, "mnemosyne.core.beam", fake_beam)


def test_sync_adapter_uses_provider_beam_for_both_surfaces(monkeypatch, sync_modules):
    _install_fake_sync_modules(monkeypatch)

    provider_beam = _FakeSurfaceBeam()
    for module in sync_modules.values():
        adapter = module.SyncAdapter(provider_beam, {})
        assert adapter.is_ready is True
        assert adapter._engine.beam_instance is provider_beam
        assert adapter._engine.kwargs == {
            "surface_only": True,
            "surface_id": "shared-surface-v1",
            "initialize_surface": True,
            "claim_existing_surface": False,
        }


def test_provider_sync_tools_bind_to_shared_surface(
    monkeypatch, provider_modules
):
    for name, module in provider_modules.items():
        private_beam = object()
        surface_beam = object()
        observed = []

        class _Adapter:
            def __init__(self, beam, _config):
                observed.append(beam)

            def handle_tool_call(self, tool_name, args):
                return json.dumps({"tool": tool_name, "args": args})

        fake_sync_module = types.ModuleType(f"{name}.sync_adapter")
        setattr(fake_sync_module, "SyncAdapter", _Adapter)
        monkeypatch.setitem(sys.modules, f"{name}.sync_adapter", fake_sync_module)
        provider = module.MnemosyneMemoryProvider.__new__(
            module.MnemosyneMemoryProvider
        )
        provider._beam = private_beam
        provider._surface_beam = surface_beam
        if name == "hermes_memory_provider":
            provider._sync_adapter = None
        else:
            provider._provider_sync_adapter = None

        result = json.loads(
            provider._handle_sync_tool("mnemosyne_sync_status", {})
        )

        assert result["tool"] == "mnemosyne_sync_status"
        assert observed == [surface_beam]


def test_standalone_sync_handler_binds_provider_shared_surface(
    monkeypatch, provider_modules
):
    module = provider_modules["mnemosyne_hermes"]
    surface_beam = object()
    observed = []

    class _Provider:
        _surface_beam = surface_beam
        _surface_generation = 0
        _surface_adapter_lock = threading.RLock()

        def _ensure_surface_adapter_lock(self):
            return self._surface_adapter_lock

        def _ensure_surface_beam_locked(self):
            return None

    class _Adapter:
        def __init__(self, beam):
            observed.append(beam)

        def handle_tool_call(self, tool_name, args):
            return json.dumps({"tool": tool_name, "args": args})

    fake_sync_module = types.ModuleType("mnemosyne_hermes.sync_adapter")
    setattr(fake_sync_module, "SyncAdapter", _Adapter)
    monkeypatch.setitem(
        sys.modules, "mnemosyne_hermes.sync_adapter", fake_sync_module
    )
    monkeypatch.setattr(module, "_provider", _Provider())
    monkeypatch.setattr(module, "_sync_adapter", None)

    result = json.loads(module._get_sync_handler("mnemosyne_sync_status")({}))

    assert result["tool"] == "mnemosyne_sync_status"
    assert observed == [surface_beam]


def test_reinitialize_rebinds_provider_sync_adapter_to_new_surface(
    monkeypatch, provider_modules
):
    for name, module in provider_modules.items():
        surface_a = object()
        surface_b = object()
        constructed = []
        handled = []
        shutdown = []

        class _Adapter:
            def __init__(self, beam, _config):
                self.beam = beam
                constructed.append(beam)

            def handle_tool_call(self, _tool_name, _args):
                handled.append(self.beam)
                return "ok"

            def shutdown(self):
                shutdown.append(self.beam)

        fake_sync_module = types.ModuleType(f"{name}.sync_adapter")
        setattr(fake_sync_module, "SyncAdapter", _Adapter)
        monkeypatch.setitem(sys.modules, f"{name}.sync_adapter", fake_sync_module)
        provider = module.MnemosyneMemoryProvider()
        provider._surface_beam = surface_a

        assert provider._handle_sync_tool("mnemosyne_sync_status", {}) == "ok"
        provider.initialize("replacement", agent_context="subagent")
        provider._surface_beam = surface_b
        assert provider._handle_sync_tool("mnemosyne_sync_status", {}) == "ok"

        assert constructed == [surface_a, surface_b]
        assert handled == [surface_a, surface_b]
        assert shutdown == [surface_a]

        provider.shutdown()
        assert shutdown == [surface_a, surface_b]
        assert provider._surface_beam is None


def test_reinitialize_rebinds_standalone_sync_handler_to_new_surface(
    monkeypatch, provider_modules
):
    module = provider_modules["mnemosyne_hermes"]
    surface_a = object()
    surface_b = object()
    constructed = []
    handled = []
    shutdown = []

    class _Adapter:
        def __init__(self, beam):
            self.beam = beam
            constructed.append(beam)

        def handle_tool_call(self, _tool_name, _args):
            handled.append(self.beam)
            return "ok"

        def shutdown(self):
            shutdown.append(self.beam)

    fake_sync_module = types.ModuleType("mnemosyne_hermes.sync_adapter")
    setattr(fake_sync_module, "SyncAdapter", _Adapter)
    monkeypatch.setitem(sys.modules, "mnemosyne_hermes.sync_adapter", fake_sync_module)
    provider = module.MnemosyneMemoryProvider()
    monkeypatch.setattr(module, "_provider", provider)
    monkeypatch.setattr(module, "_sync_adapter", None)
    provider._surface_beam = surface_a
    handler = module._get_sync_handler("mnemosyne_sync_status")

    assert handler({}) == "ok"
    provider.initialize("replacement", agent_context="subagent")
    provider._surface_beam = surface_b
    assert handler({}) == "ok"

    assert constructed == [surface_a, surface_b]
    assert handled == [surface_a, surface_b]
    assert shutdown == [surface_a]

    provider.shutdown()
    assert shutdown == [surface_a, surface_b]
    assert module._sync_adapter is None
    assert provider._surface_beam is None


def test_provider_sync_construction_race_retries_current_surface(
    monkeypatch, provider_modules
):
    for name, module in provider_modules.items():
        surface_a = object()
        surface_b = object()
        construction_started = threading.Event()
        release_construction = threading.Event()
        constructed = []
        handled = []
        shutdown = []
        result = []

        class _Adapter:
            def __init__(self, beam, _config):
                self.beam = beam
                constructed.append(beam)
                if beam is surface_a:
                    construction_started.set()
                    assert release_construction.wait(5)

            def handle_tool_call(self, _tool_name, _args):
                handled.append(self.beam)
                return "ok"

            def shutdown(self):
                shutdown.append(self.beam)

        fake_sync_module = types.ModuleType(f"{name}.sync_adapter")
        setattr(fake_sync_module, "SyncAdapter", _Adapter)
        monkeypatch.setitem(sys.modules, f"{name}.sync_adapter", fake_sync_module)
        provider = module.MnemosyneMemoryProvider()
        provider._surface_beam = surface_a

        worker = threading.Thread(
            target=lambda: result.append(
                provider._handle_sync_tool("mnemosyne_sync_status", {})
            )
        )
        worker.start()
        assert construction_started.wait(5)

        provider.initialize("replacement", agent_context="subagent")
        with provider._ensure_surface_adapter_lock():
            provider._surface_beam = surface_b
        release_construction.set()
        worker.join(5)

        assert not worker.is_alive()
        assert result == ["ok"]
        assert constructed == [surface_a, surface_b]
        assert handled == [surface_b]
        assert shutdown == [surface_a]
        cache_name = (
            "_sync_adapter"
            if name == "hermes_memory_provider"
            else "_provider_sync_adapter"
        )
        assert getattr(provider, cache_name).beam is surface_b

        provider.shutdown()
        assert shutdown == [surface_a, surface_b]


def test_public_sync_dispatch_releases_publication_lock_and_retries_generation(
    monkeypatch, provider_modules
):
    """A public dispatch must not publish an adapter for an invalidated surface."""
    for name, module in provider_modules.items():
        surface_a = object()
        surface_b = object()
        construction_started = threading.Event()
        release_construction = threading.Event()
        publication_acquired = threading.Event()
        constructed = []
        handled = []
        shutdown = []
        errors = []
        result = []

        class _Adapter:
            def __init__(self, beam, _config):
                self.beam = beam
                constructed.append(beam)
                if beam is surface_a:
                    construction_started.set()
                    assert release_construction.wait(5)

            def handle_tool_call(self, _tool_name, _args):
                handled.append(self.beam)
                return "ok"

            def shutdown(self):
                shutdown.append(self.beam)

        fake_sync_module = types.ModuleType(f"{name}.sync_adapter")
        setattr(fake_sync_module, "SyncAdapter", _Adapter)
        monkeypatch.setitem(sys.modules, f"{name}.sync_adapter", fake_sync_module)
        provider = module.MnemosyneMemoryProvider()
        provider._beam = types.SimpleNamespace(
            session_id="stable-session", channel_id="stable-session"
        )
        provider._session_id = "stable-session"
        provider._surface_beam = surface_a
        provider.has_tool = lambda _tool_name: True
        if name == "mnemosyne_hermes":
            provider._maybe_retry_init = lambda: None
            provider._ensure_initialized_for_tools = lambda: None

        def dispatch() -> None:
            try:
                result.append(
                    provider.handle_tool_call("mnemosyne_sync_status", {})
                )
            except BaseException as exc:  # pragma: no cover - asserted below
                errors.append(exc)

        def invalidate_surface() -> None:
            try:
                with provider._ensure_surface_adapter_lock():
                    provider._surface_generation += 1
                    provider._surface_beam = surface_b
                    publication_acquired.set()
            except BaseException as exc:  # pragma: no cover - asserted below
                errors.append(exc)

        worker = threading.Thread(target=dispatch)
        lifecycle = threading.Thread(target=invalidate_surface)
        worker.start()
        assert construction_started.wait(5)
        lifecycle.start()
        try:
            assert publication_acquired.wait(2)
        finally:
            release_construction.set()
            worker.join(5)
            lifecycle.join(5)

        assert not worker.is_alive()
        assert not lifecycle.is_alive()
        assert not errors
        assert result == ["ok"]
        assert constructed == [surface_a, surface_b]
        assert handled == [surface_b]
        assert shutdown == [surface_a]
        cache_name = (
            "_sync_adapter"
            if name == "hermes_memory_provider"
            else "_provider_sync_adapter"
        )
        assert getattr(provider, cache_name).beam is surface_b

        provider.shutdown()
        assert shutdown == [surface_a, surface_b]


def test_standalone_sync_construction_race_retries_current_surface(
    monkeypatch, provider_modules
):
    module = provider_modules["mnemosyne_hermes"]
    surface_a = object()
    surface_b = object()
    construction_started = threading.Event()
    release_construction = threading.Event()
    constructed = []
    handled = []
    shutdown = []
    result = []

    class _Adapter:
        def __init__(self, beam):
            self.beam = beam
            constructed.append(beam)
            if beam is surface_a:
                construction_started.set()
                assert release_construction.wait(5)

        def handle_tool_call(self, _tool_name, _args):
            handled.append(self.beam)
            return "ok"

        def shutdown(self):
            shutdown.append(self.beam)

    fake_sync_module = types.ModuleType("mnemosyne_hermes.sync_adapter")
    setattr(fake_sync_module, "SyncAdapter", _Adapter)
    monkeypatch.setitem(sys.modules, "mnemosyne_hermes.sync_adapter", fake_sync_module)
    provider = module.MnemosyneMemoryProvider()
    monkeypatch.setattr(module, "_provider", provider)
    monkeypatch.setattr(module, "_sync_adapter", None)
    provider._surface_beam = surface_a
    handler = module._get_sync_handler("mnemosyne_sync_status")

    worker = threading.Thread(target=lambda: result.append(handler({})))
    worker.start()
    assert construction_started.wait(5)

    provider.initialize("replacement", agent_context="subagent")
    with provider._ensure_surface_adapter_lock():
        provider._surface_beam = surface_b
    release_construction.set()
    worker.join(5)

    assert not worker.is_alive()
    assert result == ["ok"]
    assert constructed == [surface_a, surface_b]
    assert handled == [surface_b]
    assert shutdown == [surface_a]
    assert module._sync_adapter.beam is surface_b

    provider.shutdown()
    assert shutdown == [surface_a, surface_b]
    assert module._sync_adapter is None


@pytest.mark.parametrize("invalidation", ["generation", "provider"])
def test_standalone_sync_construction_retry_exhaustion_is_fail_soft(
    monkeypatch, provider_modules, invalidation
):
    module = provider_modules["mnemosyne_hermes"]
    max_attempts = module._SYNC_ADAPTER_MAX_ATTEMPTS
    construction_started = [threading.Event() for _ in range(max_attempts)]
    release_construction = [threading.Event() for _ in range(max_attempts)]
    constructed = []
    shutdown = []
    result = []

    class _Provider:
        def __init__(self, surface):
            self._surface_beam = surface
            self._surface_generation = 0
            self._surface_adapter_lock = threading.RLock()

        def _ensure_surface_adapter_lock(self):
            return self._surface_adapter_lock

        def _ensure_surface_beam_locked(self):
            return None

    class _Adapter:
        def __init__(self, beam):
            self.beam = beam
            attempt = len(constructed)
            constructed.append(beam)
            if attempt >= max_attempts:
                raise AssertionError("retry limit was exceeded")
            construction_started[attempt].set()
            assert release_construction[attempt].wait(5)

        def handle_tool_call(self, _tool_name, _args):
            raise AssertionError("an invalidated adapter must not handle the call")

        def shutdown(self):
            shutdown.append(self.beam)

    fake_sync_module = types.ModuleType("mnemosyne_hermes.sync_adapter")
    setattr(fake_sync_module, "SyncAdapter", _Adapter)
    monkeypatch.setitem(sys.modules, "mnemosyne_hermes.sync_adapter", fake_sync_module)
    provider = _Provider(object())
    monkeypatch.setattr(module, "_provider", provider)
    monkeypatch.setattr(module, "_sync_adapter", None)
    handler = module._get_sync_handler("mnemosyne_sync_status")

    worker = threading.Thread(target=lambda: result.append(handler({})))
    worker.start()
    for attempt in range(max_attempts):
        assert construction_started[attempt].wait(5)
        current_provider = module._provider
        with current_provider._ensure_surface_adapter_lock():
            if invalidation == "generation":
                current_provider._surface_generation += 1
                current_provider._surface_beam = object()
            else:
                module._provider = _Provider(object())
        release_construction[attempt].set()
    worker.join(5)

    assert not worker.is_alive()
    assert json.loads(result[0]) == {
        "status": "error",
        "error": "Sync adapter unavailable. Install mnemosyne-memory[sync].",
    }
    assert len(constructed) == max_attempts
    assert shutdown == constructed
    assert module._sync_adapter is None


def test_sync_adapter_config_resolution_matches(monkeypatch, sync_modules):
    _install_fake_sync_modules(monkeypatch)
    monkeypatch.delenv("MNEMOSYNE_SYNC_REMOTE", raising=False)
    monkeypatch.setenv("MNEMOSYNE_SYNC_HOST", "sync.example")
    monkeypatch.setenv("MNEMOSYNE_SYNC_PORT", "443")

    observed = {}
    for name, module in sync_modules.items():
        adapter = module.SyncAdapter(
            _FakeSurfaceBeam(), {"encrypt": True, "key": "encoded-key"}
        )
        observed[name] = {
            "remote": adapter.remote,
            "encryption_key_source": adapter._engine.encryption.key_source,
        }

    assert observed["mnemosyne_hermes"] == observed["hermes_memory_provider"]
    assert observed["hermes_memory_provider"] == {
        "remote": "https://sync.example:443",
        "encryption_key_source": "encoded-key",
    }


def test_sync_adapter_key_source_file_preserves_path_case(tmp_path, sync_modules):
    key_file = tmp_path / "MixedCaseSync.key"
    key_file.write_text("file-key")

    observed = {}
    for name, module in sync_modules.items():
        adapter = module.SyncAdapter.__new__(module.SyncAdapter)
        adapter._config = {"key_source": f"FILE:{key_file}"}
        observed[name] = adapter._resolve_key()

    assert observed["mnemosyne_hermes"] == observed["hermes_memory_provider"]
    assert observed["hermes_memory_provider"] == "file-key"


class _ToolEngine:
    device_id = "device-1"

    def __init__(self, *, pull_cursor: str | None = "local-cursor"):
        self.meta = {}
        self.conn = self
        self.pull_cursor = pull_cursor

    def _meta_get(self, key):
        return self.meta.get(key)

    def _meta_set(self, key, value):
        self.meta[key] = value

    def sync_with(self, remote, mode="bidirectional", api_key=None):
        phase = {
            "accepted": 2,
            "duplicates": 1,
            "conflicts": 1,
            "events_fetched": 2,
            "batches": 1,
        }
        if mode == "pull" and self.pull_cursor is not None:
            self._meta_set(
                f"last_pull_cursor_{remote.rstrip('/')}", self.pull_cursor
            )
        return {
            "remote": remote.rstrip("/"),
            "push": phase if mode == "push" else None,
            "pull": phase if mode == "pull" else None,
            "errors": [],
        }

    def execute(self, _sql):
        return self

    def fetchone(self):
        return (3,)


def _adapter_with_tool_engine(
    module,
    *,
    pull_cursor: str | None = "remote-cursor",
):
    adapter = module.SyncAdapter.__new__(module.SyncAdapter)
    adapter._engine = _ToolEngine(pull_cursor=pull_cursor)
    adapter._error = None
    adapter.remote = "https://sync.example"
    adapter.encrypt_enabled = False
    adapter.mode = "bidirectional"
    adapter.auth_token = ""

    return adapter


def test_sync_adapter_tool_results_match(sync_modules):
    observed = {}
    for name, module in sync_modules.items():
        adapter = _adapter_with_tool_engine(module)
        observed[name] = {
            "push": json.loads(adapter.handle_tool_call("mnemosyne_sync_push", {})),
            "pull": json.loads(adapter.handle_tool_call("mnemosyne_sync_pull", {})),
            "status": json.loads(adapter.handle_tool_call("mnemosyne_sync_status", {})),
            "unknown": json.loads(adapter.handle_tool_call("mnemosyne_sync_unknown", {})),
        }

    assert observed["mnemosyne_hermes"] == observed["hermes_memory_provider"]
    assert observed["hermes_memory_provider"]["push"] == {
        "status": "ok",
        "pushed": 2,
        "duplicates": 1,
        "conflicts": 1,
        "next_cursor": "",
    }
    assert observed["hermes_memory_provider"]["pull"] == {
        "status": "ok",
        "pulled": 2,
        "duplicates": 1,
        "conflicts": 1,
        "next_cursor": "remote-cursor",
    }


def test_sync_adapter_push_tolerates_null_next_cursor(sync_modules):
    observed = {}
    for name, module in sync_modules.items():
        adapter = _adapter_with_tool_engine(module, pull_cursor=None)
        observed[name] = json.loads(adapter.handle_tool_call("mnemosyne_sync_push", {}))

    assert observed["mnemosyne_hermes"] == observed["hermes_memory_provider"]
    assert observed["hermes_memory_provider"] == {
        "status": "ok",
        "pushed": 2,
        "duplicates": 1,
        "conflicts": 1,
        "next_cursor": "",
    }



def test_sync_adapter_pull_tolerates_null_next_cursor(sync_modules):
    observed = {}
    for name, module in sync_modules.items():
        adapter = _adapter_with_tool_engine(module, pull_cursor=None)
        observed[name] = json.loads(adapter.handle_tool_call("mnemosyne_sync_pull", {}))

    assert observed["mnemosyne_hermes"] == observed["hermes_memory_provider"]
    assert observed["hermes_memory_provider"] == {
        "status": "ok",
        "pulled": 2,
        "duplicates": 1,
        "conflicts": 1,
        "next_cursor": "",
    }

def _prompt_provider(module):
    provider = module.MnemosyneMemoryProvider.__new__(module.MnemosyneMemoryProvider)
    provider._beam = object()
    provider._init_error = None
    if hasattr(provider, "_persona_cache"):
        provider._persona_cache = {"mtime": None, "content": None}
    return provider


def test_provider_persona_prompt_injection_matches(tmp_path, provider_modules):
    persona_file = tmp_path / "persona.md"
    persona_file.write_text(
        "# Persona\n\n"
        "## privacy\n"
        "- expected persona/privacy rule [importance: 0.90]\n"
    )

    observed = {}
    for name, module in provider_modules.items():
        provider = _prompt_provider(module)
        # Class-level env defaults are read at import time; set the attrs
        # directly so both already-imported provider surfaces see this file.
        provider.PERSONA_ENABLED = True
        provider.PERSONA_FILE = persona_file
        observed[name] = provider.system_prompt_block()

    for block in observed.values():
        assert "# Mnemosyne Memory" in block
        assert "# L3 Persona (Active Behavioral Rules)" in block
        assert "expected persona/privacy rule" in block


@pytest.mark.parametrize("symbol", ["ASCII", "⏳", "🌙"])
def test_provider_persona_prompt_reads_utf8_under_cp1252_default(
    tmp_path, monkeypatch, provider_modules, symbol
):
    persona_file = tmp_path / "persona.md"
    content = f"# Persona\n\n- Night mode {symbol} active.\n"
    persona_file.write_bytes(content.encode("utf-8"))
    original_read_text = Path.read_text
    reads = []

    def cp1252_default(path, *args, **kwargs):
        if path == persona_file:
            reads.append(kwargs.get("encoding"))
        if "encoding" not in kwargs:
            kwargs["encoding"] = "cp1252"
        return original_read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", cp1252_default)
    for module in provider_modules.values():
        provider = _prompt_provider(module)
        provider.PERSONA_ENABLED = True
        provider.PERSONA_FILE = persona_file
        expected = f"# L3 Persona (Active Behavioral Rules)\n{content}"
        assert provider.system_prompt_block().endswith(expected)
        assert provider.system_prompt_block().endswith(expected)
    assert reads == ["utf-8", "utf-8"]


def test_provider_persona_prompt_rejects_malformed_utf8(tmp_path, provider_modules):
    persona_file = tmp_path / "persona.md"
    persona_file.write_bytes(b"# Persona\n\n- invalid \xff\n")

    for module in provider_modules.values():
        provider = _prompt_provider(module)
        provider.PERSONA_ENABLED = True
        provider.PERSONA_FILE = persona_file
        assert "# L3 Persona" not in provider.system_prompt_block()
        assert provider._persona_cache == {"mtime": None, "content": None}


def test_provider_persona_prompt_recovers_after_invalid_replacement(tmp_path, provider_modules):
    persona_file = tmp_path / "persona.md"
    providers = []
    for module in provider_modules.values():
        provider = _prompt_provider(module)
        provider.PERSONA_ENABLED = True
        provider.PERSONA_FILE = persona_file
        providers.append(provider)

    original = "Original persona ⏳"
    restored = "Restored persona 🌙"
    revisions = [
        (original.encode("utf-8"), original),
        (b"Invalid persona \xff", None),
        (restored.encode("utf-8"), restored),
    ]
    for revision, (payload, expected) in enumerate(revisions):
        persona_file.write_bytes(payload)
        mtime = 1_700_000_000 + 2 * revision
        os.utime(persona_file, (mtime, mtime))
        for provider in providers:
            block = provider.system_prompt_block()
            if expected is None:
                assert "# L3 Persona" not in block
                assert original not in block
            else:
                assert block.endswith(f"# L3 Persona (Active Behavioral Rules)\n{expected}")


def test_provider_persona_prompt_silent_when_disabled_or_missing(tmp_path, provider_modules):
    persona_file = tmp_path / "persona.md"
    persona_file.write_text("# Persona\n\n- should stay hidden when disabled\n")
    missing_file = tmp_path / "missing-persona.md"

    for module in provider_modules.values():
        provider = _prompt_provider(module)
        provider.PERSONA_ENABLED = False
        provider.PERSONA_FILE = persona_file
        block = provider.system_prompt_block()
        assert "# L3 Persona" not in block
        assert "should stay hidden when disabled" not in block

        provider = _prompt_provider(module)
        provider.PERSONA_ENABLED = True
        provider.PERSONA_FILE = missing_file
        assert "# L3 Persona" not in provider.system_prompt_block()


def test_provider_persona_negative_token_cap_does_not_slice_from_end(tmp_path, provider_modules):
    persona_file = tmp_path / "persona.md"
    persona_file.write_text("# Persona\n\n## privacy\n- secret tail should not leak\n")

    for module in provider_modules.values():
        provider = _prompt_provider(module)
        provider.PERSONA_ENABLED = True
        provider.PERSONA_FILE = persona_file
        provider.PERSONA_TOKEN_CAP = -10
        block = provider.system_prompt_block()
        assert "secret tail should not leak" not in block
        assert "truncated" in block


@pytest.mark.parametrize("bad_token_cap", ["", "not-an-int"])
def test_provider_persona_token_cap_invalid_env_falls_back(monkeypatch, bad_token_cap):
    monkeypatch.setenv("MNEMOSYNE_PERSONA_TOKEN_CAP", bad_token_cap)

    modules = {
        "hermes_memory_provider": _import_module("hermes_memory_provider", PROJECT_ROOT),
        "mnemosyne_hermes": _import_module("mnemosyne_hermes", INTEGRATION_SRC),
    }

    assert {name: module.MnemosyneMemoryProvider.PERSONA_TOKEN_CAP for name, module in modules.items()} == {
        "hermes_memory_provider": 1500,
        "mnemosyne_hermes": 1500,
    }


def _write_persona(path: Path, body: str, *, mtime: int | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    if mtime is not None:
        os.utime(path, (mtime, mtime))
    return path


def test_provider_persona_path_precedence_matches(tmp_path, monkeypatch, provider_modules):
    fake_home = tmp_path / "user-home"
    default_persona = _write_persona(
        fake_home / ".hermes" / "memory" / "persona.md",
        "# Default persona\n- from user home",
    )
    host_home = tmp_path / "host-hermes"
    _write_persona(host_home / "memory" / "persona.md", "# Host persona\n- from host getter")
    env_home = tmp_path / "env-hermes"
    _write_persona(env_home / "memory" / "persona.md", "# Env home persona\n- from HERMES_HOME")
    provider_home = tmp_path / "provider-hermes"
    _write_persona(provider_home / "memory" / "persona.md", "# Provider persona\n- from provider home")
    explicit_file = _write_persona(tmp_path / "explicit-persona.md", "# Explicit persona\n- from MNEMOSYNE_PERSONA_FILE")

    monkeypatch.setattr(Path, "home", staticmethod(lambda: fake_home))
    monkeypatch.delenv("MNEMOSYNE_PERSONA_FILE", raising=False)
    monkeypatch.delenv("HERMES_HOME", raising=False)
    monkeypatch.delenv("LOCALAPPDATA", raising=False)
    monkeypatch.delitem(sys.modules, "hermes_constants", raising=False)

    # 1. Existing default ~/.hermes/memory/persona.md
    for module in provider_modules.values():
        provider = _prompt_provider(module)
        provider.PERSONA_ENABLED = True
        assert "from user home" in provider.system_prompt_block()
        assert provider._resolve_persona_file() == default_persona

    # 2. Host hermes_constants.get_hermes_home() overrides ~/.hermes
    stub = types.ModuleType("hermes_constants")
    stub.get_hermes_home = lambda: host_home
    monkeypatch.setitem(sys.modules, "hermes_constants", stub)
    for module in provider_modules.values():
        provider = _prompt_provider(module)
        provider.PERSONA_ENABLED = True
        assert "from host getter" in provider.system_prompt_block()

    # 3. HERMES_HOME env overrides host getter and ~/.hermes
    monkeypatch.setenv("HERMES_HOME", str(env_home))
    for module in provider_modules.values():
        provider = _prompt_provider(module)
        provider.PERSONA_ENABLED = True
        assert "from HERMES_HOME" in provider.system_prompt_block()

    # 4. Provider's resolved Hermes home overrides HERMES_HOME
    for module in provider_modules.values():
        provider = _prompt_provider(module)
        provider.PERSONA_ENABLED = True
        provider._hermes_home = str(provider_home)
        assert "from provider home" in provider.system_prompt_block()

    # 5. MNEMOSYNE_PERSONA_FILE overrides provider home and HERMES_HOME
    monkeypatch.setenv("MNEMOSYNE_PERSONA_FILE", str(explicit_file))
    for module in provider_modules.values():
        provider = _prompt_provider(module)
        provider.PERSONA_ENABLED = True
        provider._hermes_home = str(provider_home)
        assert "from MNEMOSYNE_PERSONA_FILE" in provider.system_prompt_block()


@pytest.mark.parametrize("provider_name", ("hermes_memory_provider", "mnemosyne_hermes"))
@pytest.mark.parametrize("override_level", ("instance", "subclass"))
def test_provider_persona_file_attribute_precedes_environment(
    tmp_path, monkeypatch, provider_modules, provider_name, override_level,
):
    provider_class = provider_modules[provider_name].MnemosyneMemoryProvider
    attribute_file = _write_persona(tmp_path / "attribute.md", "Rule from the attribute file")
    environment_file = _write_persona(tmp_path / "environment.md", "Rule from the environment file")
    monkeypatch.setenv("MNEMOSYNE_PERSONA_FILE", str(environment_file))

    if override_level == "subclass":
        class OverrideProvider(provider_class):
            PERSONA_FILE = attribute_file

        provider = OverrideProvider()
    else:
        provider = provider_class()
        provider.PERSONA_FILE = attribute_file
    provider._beam = object()
    provider.PERSONA_ENABLED = True

    prompt = provider.system_prompt_block()

    assert "Rule from the attribute file" in prompt
    assert "Rule from the environment file" not in prompt


def test_provider_persona_missing_override_does_not_leak_default_home(
    tmp_path, monkeypatch, provider_modules
):
    fake_home = tmp_path / "user-home"
    _write_persona(
        fake_home / ".hermes" / "memory" / "persona.md",
        "# Default persona\n- private default rule",
    )
    empty_profile_home = tmp_path / "work-profile"
    empty_profile_home.mkdir()
    missing_explicit = tmp_path / "missing-explicit.md"

    monkeypatch.setattr(Path, "home", staticmethod(lambda: fake_home))
    monkeypatch.delenv("MNEMOSYNE_PERSONA_FILE", raising=False)
    monkeypatch.delenv("HERMES_HOME", raising=False)
    monkeypatch.delitem(sys.modules, "hermes_constants", raising=False)

    # Configured provider home without persona.md must not leak ~/.hermes/memory/persona.md
    for module in provider_modules.values():
        provider = _prompt_provider(module)
        provider.PERSONA_ENABLED = True
        provider._hermes_home = str(empty_profile_home)
        block = provider.system_prompt_block()
        assert "# L3 Persona" not in block
        assert "private default rule" not in block

    # Explicit MNEMOSYNE_PERSONA_FILE pointing at missing file must not fall back
    monkeypatch.setenv("MNEMOSYNE_PERSONA_FILE", str(missing_explicit))
    for module in provider_modules.values():
        provider = _prompt_provider(module)
        provider.PERSONA_ENABLED = True
        block = provider.system_prompt_block()
        assert "# L3 Persona" not in block
        assert "private default rule" not in block


def test_provider_persona_windows_localappdata_fallback(tmp_path, monkeypatch, provider_modules):
    fake_home = tmp_path / "user-home"
    local_app_data = tmp_path / "LocalAppData"
    _write_persona(
        local_app_data / "hermes" / "memory" / "persona.md",
        "# Windows Persona\n- from LocalAppData",
    )

    monkeypatch.setattr(Path, "home", staticmethod(lambda: fake_home))
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv("LOCALAPPDATA", str(local_app_data))
    monkeypatch.delenv("MNEMOSYNE_PERSONA_FILE", raising=False)
    monkeypatch.delenv("HERMES_HOME", raising=False)
    monkeypatch.delitem(sys.modules, "hermes_constants", raising=False)

    for module in provider_modules.values():
        provider = _prompt_provider(module)
        provider.PERSONA_ENABLED = True
        assert "from LocalAppData" in provider.system_prompt_block()


def test_provider_persona_cache_invalidates_when_path_changes_same_mtime(
    tmp_path, monkeypatch, provider_modules
):
    fixed_mtime = 1_700_000_123
    home_a = tmp_path / "home-a"
    home_b = tmp_path / "home-b"
    _write_persona(home_a / "memory" / "persona.md", "# Persona A\n- alpha rule", mtime=fixed_mtime)
    _write_persona(home_b / "memory" / "persona.md", "# Persona B\n- beta rule", mtime=fixed_mtime)

    monkeypatch.delenv("MNEMOSYNE_PERSONA_FILE", raising=False)
    monkeypatch.delenv("HERMES_HOME", raising=False)
    monkeypatch.delitem(sys.modules, "hermes_constants", raising=False)

    for module in provider_modules.values():
        provider = _prompt_provider(module)
        provider.PERSONA_ENABLED = True
        provider._hermes_home = str(home_a)
        assert "alpha rule" in provider.system_prompt_block()

        provider._hermes_home = str(home_b)
        block_b = provider.system_prompt_block()
        assert "beta rule" in block_b
        assert "alpha rule" not in block_b


def test_provider_persona_read_failure_invalidates_cache(tmp_path, caplog, provider_modules):
    persona_file = tmp_path / "persona.md"
    original_mtime = 1_700_000_123

    for module in provider_modules.values():
        caplog.clear()
        provider = _prompt_provider(module)
        provider.PERSONA_ENABLED = True
        provider.PERSONA_FILE = persona_file
        _write_persona(persona_file, "Original persona", mtime=original_mtime)
        assert provider.system_prompt_block().endswith("Original persona")

        persona_file.write_bytes(b"Invalid persona \xff")
        invalid_mtime = original_mtime + 2
        os.utime(persona_file, (invalid_mtime, invalid_mtime))
        with caplog.at_level(logging.WARNING, logger="mnemosyne.integrations.hermes_persona_prompt"):
            assert "# L3 Persona" not in provider.system_prompt_block()
        assert any("persona_block read failed" in rec.getMessage() for rec in caplog.records)

        _write_persona(persona_file, "Restored persona", mtime=original_mtime)
        restored_block = provider.system_prompt_block()
        assert restored_block.endswith("Restored persona")
        assert "Original persona" not in restored_block


def test_packaged_provider_multiplexed_binding_uses_turn_hermes_home_persona(
    tmp_path, monkeypatch, provider_modules
):
    fixed_mtime = 1_700_000_456
    home_a = tmp_path / "home-a"
    home_b = tmp_path / "home-b"
    _write_persona(home_a / "memory" / "persona.md", "# Persona A\n- rule for A", mtime=fixed_mtime)
    _write_persona(home_b / "memory" / "persona.md", "# Persona B\n- rule for B", mtime=fixed_mtime)

    active = {"home": home_a}
    consts = types.ModuleType("hermes_constants")
    consts.get_hermes_home = lambda: active["home"]
    consts.hermes_home_key = lambda home=None: str(home if home is not None else active["home"])
    monkeypatch.setitem(sys.modules, "hermes_constants", consts)
    monkeypatch.delenv("MNEMOSYNE_PERSONA_FILE", raising=False)
    monkeypatch.delenv("HERMES_HOME", raising=False)

    module = provider_modules["mnemosyne_hermes"]
    provider = module.MnemosyneMemoryProvider.__new__(module.MnemosyneMemoryProvider)
    provider._init_error = None
    provider._retry_init_args = None
    provider._persona_cache = {"mtime": None, "content": None}
    provider.PERSONA_ENABLED = True
    provider._hermes_home = str(home_b)
    provider._bindings = {
        str(home_a): {"beam": object(), "agent_identity": "", "session_id": "s-a", "hermes_home": str(home_a)},
        str(home_b): {"beam": object(), "agent_identity": "", "session_id": "s-b", "hermes_home": str(home_b)},
    }
    provider._ambient_key = str(home_b)

    active["home"] = home_a
    block_a = provider.system_prompt_block()
    assert "rule for A" in block_a
    assert "rule for B" not in block_a

    active["home"] = home_b
    block_b = provider.system_prompt_block()
    assert "rule for B" in block_b
    assert "rule for A" not in block_b

    active["home"] = home_a
    block_a_again = provider.system_prompt_block()
    assert "rule for A" in block_a_again
    assert "rule for B" not in block_a_again


def test_packaged_provider_import_survives_missing_core_helpers():
    """Installer/status diagnostics must import even with a broken core install."""

    import importlib.abc

    blocked = {
        "mnemosyne.batch_tool",
        "mnemosyne.hermes_config",
        "mnemosyne.integrations.hermes_persona_prompt",
    }

    class _BlockCoreHelperImports(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if fullname in blocked:
                raise ModuleNotFoundError(f"blocked test import: {fullname}")
            return None

    finder = _BlockCoreHelperImports()
    saved = {name: module for name, module in sys.modules.items() if name in blocked}
    saved_mnemosyne_hermes = {
        name: module for name, module in sys.modules.items()
        if name == "mnemosyne_hermes" or name.startswith("mnemosyne_hermes.")
    }
    for name in blocked:
        sys.modules.pop(name, None)
    _drop_modules("mnemosyne_hermes")
    sys.path.insert(0, str(INTEGRATION_SRC))
    sys.meta_path.insert(0, finder)
    try:
        try:
            module = importlib.import_module("mnemosyne_hermes")
        finally:
            sys.meta_path.remove(finder)
            try:
                sys.path.remove(str(INTEGRATION_SRC))
            except ValueError:
                pass
            for name in blocked:
                sys.modules.pop(name, None)
            sys.modules.update(saved)

        assert module.read_hermes_config_key(None, "tools") is None
        with pytest.raises(module.BatchValidationError):
            module.validate_batch_operations([])
        provider = module.MnemosyneMemoryProvider.__new__(module.MnemosyneMemoryProvider)
        assert provider._with_persona_block("base") == "base"
    finally:
        _drop_modules("mnemosyne_hermes")
        sys.modules.update(saved_mnemosyne_hermes)


def _save_mnemosyne_modules():
    return {
        name: module for name, module in sys.modules.items()
        if name == "mnemosyne" or name.startswith("mnemosyne.")
    }


def _restore_mnemosyne_modules(saved_modules):
    for name in list(sys.modules):
        if name == "mnemosyne" or name.startswith("mnemosyne."):
            sys.modules.pop(name, None)
    sys.modules.update(saved_modules)


def test_provider_persona_tool_dispatch_matches(tmp_path, provider_modules):
    saved_mnemosyne_modules = _save_mnemosyne_modules()
    _drop_modules("mnemosyne")
    sys.path.insert(0, str(PROJECT_ROOT))
    try:
        from mnemosyne.core.beam import BeamMemory

        observed = {}
        for name, module in provider_modules.items():
            db_path = tmp_path / f"{name}.db"
            beam = BeamMemory(session_id=f"persona-{name}", db_path=str(db_path))
            beam.conn.execute(
                "INSERT INTO memoria_persona (tier, topic, content, confidence) "
                "VALUES (?, ?, ?, ?)",
                ("long_term", "test", f"persona rule for {name}", 0.9),
            )
            beam.conn.commit()

            provider = module.MnemosyneMemoryProvider.__new__(module.MnemosyneMemoryProvider)
            provider._beam = beam
            result = json.loads(provider.handle_tool_call("mnemosyne_persona_list", {}))
            observed[name] = {
                "status": result.get("status"),
                "count": result.get("count"),
                "topics": [row.get("topic") for row in result.get("personas", [])],
            }
    finally:
        try:
            sys.path.remove(str(PROJECT_ROOT))
        except ValueError:
            pass
        _restore_mnemosyne_modules(saved_mnemosyne_modules)

    assert observed["hermes_memory_provider"] == observed["mnemosyne_hermes"]
    assert observed["hermes_memory_provider"] == {
        "status": "ok",
        "count": 1,
        "topics": ["test"],
    }


def test_provider_batch_dispatch_matches(tmp_path, provider_modules):
    saved_mnemosyne_modules = _save_mnemosyne_modules()
    _drop_modules("mnemosyne")
    sys.path.insert(0, str(PROJECT_ROOT))
    try:
        from mnemosyne.core.beam import BeamMemory

        observed = {}
        for name, module in provider_modules.items():
            db_path = tmp_path / f"{name}-batch.db"
            beam = BeamMemory(session_id=f"batch-{name}", db_path=str(db_path))
            provider = module.MnemosyneMemoryProvider.__new__(module.MnemosyneMemoryProvider)
            provider._beam = beam
            provider._hermes_home = str(tmp_path)
            provider._default_scope = "session"
            provider._audit_event = lambda *args, **kwargs: None

            result = json.loads(provider.handle_tool_call("mnemosyne_batch", {
                "operations": [
                    {"action": "remember", "content": f"batch parity {name}"},
                ],
            }))
            observed[name] = {
                "status": result.get("status"),
                "operations_count": result.get("operations_count"),
                "result_statuses": [row.get("status") for row in result.get("results", [])],
            }
    finally:
        try:
            sys.path.remove(str(PROJECT_ROOT))
        except ValueError:
            pass
        _restore_mnemosyne_modules(saved_mnemosyne_modules)

    assert observed["hermes_memory_provider"] == observed["mnemosyne_hermes"]
    assert observed["hermes_memory_provider"] == {
        "status": "ok",
        "operations_count": 1,
        "result_statuses": ["stored"],
    }


class _ForgetFallbackBeam:
    def __init__(self, *, episodic_result=True):
        self.calls = []
        self.episodic_result = episodic_result

    def forget_working(self, memory_id):
        self.calls.append(("working", memory_id))
        return False

    def forget_episodic(self, memory_id):
        self.calls.append(("episodic", memory_id))
        return self.episodic_result


class _BeamWithoutEpisodicForget:
    def forget_working(self, memory_id):
        return False


def test_forget_falls_back_to_episodic_in_both_providers(provider_modules):
    for name, module in provider_modules.items():
        provider = module.MnemosyneMemoryProvider.__new__(
            module.MnemosyneMemoryProvider
        )
        provider._beam = _ForgetFallbackBeam()
        provider._audit_event = lambda *args, **kwargs: None

        result = json.loads(provider._handle_forget({"memory_id": "episode"}))

        assert result == {"status": "deleted", "memory_id": "episode"}, name
        assert provider._beam.calls == [
            ("working", "episode"),
            ("episodic", "episode"),
        ], name


def test_forget_returns_not_found_when_both_tiers_miss(provider_modules):
    for name, module in provider_modules.items():
        provider = module.MnemosyneMemoryProvider.__new__(
            module.MnemosyneMemoryProvider
        )
        provider._beam = _ForgetFallbackBeam(episodic_result=False)
        provider._audit_event = lambda *args, **kwargs: None

        result = json.loads(provider._handle_forget({"memory_id": "missing"}))

        assert result == {"status": "not_found", "memory_id": "missing"}, name
        assert provider._beam.calls == [
            ("working", "missing"),
            ("episodic", "missing"),
        ], name


def test_forget_keeps_older_core_compatibility_in_both_providers(provider_modules):
    for name, module in provider_modules.items():
        provider = module.MnemosyneMemoryProvider.__new__(
            module.MnemosyneMemoryProvider
        )
        provider._beam = _BeamWithoutEpisodicForget()
        provider._audit_event = lambda *args, **kwargs: None

        result = json.loads(provider._handle_forget({"memory_id": "episode"}))

        assert result == {"status": "not_found", "memory_id": "episode"}, name


class _ScopeRecordingBeam:
    def __init__(self):
        self.session_id = "active-session"
        self.channel_id = "active-channel"
        self.db_path = "active.db"
        self.author_id = "active-author"
        self.author_type = "human"
        self.calls = []
        # on_memory_write looks up existing built-in mirror rows before it writes.
        self.conn = sqlite3.connect(":memory:", check_same_thread=False)
        self.conn.execute(
            "CREATE TABLE working_memory (id TEXT, content TEXT, source TEXT, session_id TEXT, scope TEXT, "
            "valid_until TEXT, superseded_by TEXT)"
        )

    def get_working_stats(self):
        return {"total": 1}

    def _count_unconsolidated_before(self, _cutoff):
        return 1

    def remember(self, **kwargs):
        self.calls.append(
            (kwargs.get("content"), self.session_id, self.channel_id)
        )
        return "memory-id"


def _replay_lock_provider(module):
    provider = module.MnemosyneMemoryProvider()
    beam = _ScopeRecordingBeam()
    provider._beam = beam
    provider._memory = None
    provider._session_id = beam.session_id
    provider._agent_context = ""
    provider._reflect_disabled_for_cron = False
    provider.has_tool = lambda _name: True
    provider._maybe_retry_init = lambda: None
    provider._ensure_initialized_for_tools = lambda: None
    provider._audit_event = lambda *args, **kwargs: None
    provider._handle_remember = lambda args: json.dumps({
        "memory_id": beam.remember(content=args["content"]),
    })
    return provider, beam


@pytest.mark.parametrize("callback", ["on_memory_write", "handle_tool_call"])
def test_scoped_replay_serializes_root_beam_callbacks(
    provider_modules, callback
):
    """Concurrent callbacks cannot write under the temporary replay scope."""
    for module in provider_modules.values():
        provider, beam = _replay_lock_provider(module)
        beam_lock = _ObservedRLock()
        provider._beam_access_lock = beam_lock
        replay_entered = threading.Event()
        release_replay = threading.Event()
        callback_started = threading.Event()
        failures = []

        def replay():
            try:
                with provider._replay_scope_locked(
                    "staged-session", "staged-channel"
                ):
                    replay_entered.set()
                    assert release_replay.wait(timeout=5)
            except BaseException as exc:  # pragma: no cover - asserted below
                failures.append(exc)

        def invoke_callback():
            try:
                callback_started.set()
                if callback == "on_memory_write":
                    provider.on_memory_write("add", "session", "concurrent")
                else:
                    provider.handle_tool_call(
                        "mnemosyne_remember", {"content": "concurrent"}
                    )
            except BaseException as exc:  # pragma: no cover - asserted below
                failures.append(exc)

        replay_thread = threading.Thread(target=replay)
        callback_thread = threading.Thread(target=invoke_callback)
        replay_thread.start()
        assert replay_entered.wait(timeout=1)
        beam_lock.waiting.clear()
        callback_thread.start()
        assert callback_started.wait(timeout=1)
        assert beam_lock.waiting.wait(timeout=1), (
            f"{callback} did not attempt the Beam lock"
        )

        try:
            assert callback_thread.is_alive(), (
                f"{callback} reached the Beam during scoped replay"
            )
            assert beam.calls == []
        finally:
            release_replay.set()
            replay_thread.join(timeout=2)
            callback_thread.join(timeout=2)

        assert not replay_thread.is_alive()
        assert not callback_thread.is_alive()
        assert failures == []
        assert beam.calls == [
            ("concurrent", "active-session", "active-channel")
        ]


@pytest.mark.parametrize("callback", ["auto_sleep", "session_end"])
def test_scoped_replay_serializes_background_beam_snapshots(
    provider_modules, monkeypatch, callback
):
    """Background workers snapshot the active scope, never the replay scope."""
    for module in provider_modules.values():
        provider, _beam = _replay_lock_provider(module)
        beam_lock = _ObservedRLock()
        provider._beam_access_lock = beam_lock
        provider._auto_sleep_threshold = 0
        provider._AUTO_SLEEP_TIMEOUT_SECONDS = 2
        provider.SESSION_END_SLEEP_TIMEOUT_SECONDS = 2
        provider._reserve_reflection_budget = lambda _reason: None
        provider._reserve_reflection_budget_locked = lambda _reason: None
        worker_args = []
        replay_entered = threading.Event()
        release_replay = threading.Event()
        callback_started = threading.Event()
        failures = []

        class _WorkerBeam:
            def __init__(self, **kwargs):
                worker_args.append(kwargs)

            def sleep(self):
                return None

        monkeypatch.setattr(module, "_get_beam_class", lambda: _WorkerBeam)

        def replay():
            try:
                with provider._replay_scope_locked(
                    "staged-session", "staged-channel"
                ):
                    replay_entered.set()
                    assert release_replay.wait(timeout=5)
            except BaseException as exc:  # pragma: no cover - asserted below
                failures.append(exc)

        def invoke_callback():
            try:
                callback_started.set()
                if callback == "auto_sleep":
                    provider._maybe_auto_sleep()
                else:
                    provider.on_session_end([])
            except BaseException as exc:  # pragma: no cover - asserted below
                failures.append(exc)

        replay_thread = threading.Thread(target=replay)
        callback_thread = threading.Thread(target=invoke_callback)
        replay_thread.start()
        assert replay_entered.wait(timeout=1)
        beam_lock.waiting.clear()
        callback_thread.start()
        assert callback_started.wait(timeout=1)
        assert beam_lock.waiting.wait(timeout=1), (
            f"{callback} did not attempt the Beam lock"
        )

        try:
            assert callback_thread.is_alive(), (
                f"{callback} captured the Beam during scoped replay"
            )
            assert worker_args == []
        finally:
            release_replay.set()
            replay_thread.join(timeout=2)
            callback_thread.join(timeout=2)

        assert not replay_thread.is_alive()
        assert not callback_thread.is_alive()
        assert failures == []
        assert len(worker_args) == 1
        assert worker_args[0] == {
            "session_id": "active-session",
            "channel_id": "active-channel",
            "db_path": "active.db",
            "author_id": "active-author",
            "author_type": "human",
        }


@pytest.mark.parametrize("module_name", ["hermes_memory_provider", "mnemosyne_hermes"])
@pytest.mark.parametrize("hook", ["auto-sleep", "session-end"])
@pytest.mark.parametrize(
    "case",
    [
        "consolidated",
        "no_op",
        "empty_consolidated",
        "missing_counts",
        "negative_count",
        "boolean_items",
        "boolean_summaries",
        "string_items",
        "string_summaries",
        "failed",
        "late",
        "unknown",
    ],
)
def test_background_sleep_logs_terminal_outcome(
    provider_modules, monkeypatch, caplog, module_name, hook, case
):
    module = provider_modules[module_name]
    provider, _beam = _replay_lock_provider(module)
    provider._auto_sleep_threshold = 0
    provider._AUTO_SLEEP_TIMEOUT_SECONDS = 0 if case == "late" else 5
    provider.SESSION_END_SLEEP_TIMEOUT_SECONDS = provider._AUTO_SLEEP_TIMEOUT_SECONDS
    budget_method = (
        "_reserve_reflection_budget_locked"
        if module_name == "mnemosyne_hermes"
        else "_reserve_reflection_budget"
    )
    monkeypatch.setattr(provider, budget_method, lambda _reason: None)
    release = threading.Event()
    threads = []
    thread_class = threading.Thread
    invalid_counts = {
        "boolean_items": {"items_consolidated": True},
        "boolean_summaries": {"summaries_created": True},
        "string_items": {"items_consolidated": "7"},
        "string_summaries": {"summaries_created": "2"},
    }

    class WorkerBeam:
        def __init__(self, **kwargs):
            pass

        def sleep(self):
            if case == "late":
                assert release.wait(timeout=5)
            if case == "failed":
                raise RuntimeError("private worker error")
            if case == "unknown":
                return None
            if case == "no_op":
                return {"status": "no_op", "message": "private result text"}
            if case == "empty_consolidated":
                return {
                    "status": "consolidated",
                    "items_consolidated": 0,
                    "summaries_created": 0,
                    "claims_lost": 1,
                }
            if case == "missing_counts":
                return {"status": "consolidated"}
            if case == "negative_count":
                return {"status": "consolidated", "items_consolidated": 0, "summaries_created": -1}
            return {
                "status": "consolidated",
                "items_consolidated": 7,
                "summaries_created": 2,
                "consolidated_ids": ["private-memory-id"],
                **invalid_counts.get(case, {}),
            }

    def capture_thread(*args, **kwargs):
        thread = thread_class(*args, **kwargs)
        threads.append(thread)
        return thread

    def outcome_records():
        return [
            record for record in caplog.records
            if f"Mnemosyne {hook} worker finished:" in record.getMessage()
        ]

    monkeypatch.setattr(module, "_get_beam_class", lambda: WorkerBeam)
    monkeypatch.setattr(module.threading, "Thread", capture_thread)
    with caplog.at_level("DEBUG", logger=module.__name__):
        try:
            if hook == "auto-sleep":
                provider._maybe_auto_sleep()
            else:
                provider.on_session_end([])
            if case == "late":
                assert "consolidation deferred" in caplog.text
                assert outcome_records() == []
        finally:
            release.set()
            for thread in threads:
                thread.join(timeout=5)

    assert len(threads) == 1
    assert not threads[0].is_alive()
    records = outcome_records()
    assert len(records) == 1
    record = records[0]
    expected_outcome = {
        "late": "consolidated",
        "empty_consolidated": "consolidated",
        "missing_counts": "unknown",
        "negative_count": "unknown",
    }.get(case, case)
    if case in invalid_counts:
        expected_outcome = "unknown"
    message = record.getMessage()
    assert f"outcome={expected_outcome} " in message
    assert record.levelno == (logging.WARNING if case == "failed" else logging.INFO)
    assert " elapsed_ms=" in message
    elapsed_ms = float(message.split(" elapsed_ms=", 1)[1].split()[0])
    assert math.isfinite(elapsed_ms) and elapsed_ms >= 0
    if expected_outcome == "consolidated":
        items, summaries = (0, 0) if case == "empty_consolidated" else (7, 2)
        assert f"items_consolidated={items} summaries_created={summaries}" in message
    if expected_outcome == "no_op":
        assert "items_consolidated=0 summaries_created=0" in message
    if case == "failed":
        assert "error_type=RuntimeError" in message
    assert "private" not in caplog.text


def test_scoped_replay_serializes_complete_root_prefetch(
    provider_modules, monkeypatch
):
    """All root prefetch sources read the active scope after replay restores it."""
    module = provider_modules["hermes_memory_provider"]
    provider, beam = _replay_lock_provider(module)
    beam_lock = _ObservedRLock()
    provider._beam_access_lock = beam_lock
    provider._skip_contexts = set()
    provider._prefetch_profile = "test"
    provider._prefetch_sources = {}
    observed = []
    replay_entered = threading.Event()
    release_replay = threading.Event()
    prefetch_started = threading.Event()
    failures = []

    profile = types.SimpleNamespace(sources=["bank"], dedup=False)
    monkeypatch.setattr(module, "_resolve_profile", lambda _name: profile)
    provider._prefetch_bank = lambda *_args: observed.append(
        ("bank", beam.session_id, beam.channel_id)
    ) or ""
    provider._prefetch_model_slots = lambda *_args: observed.append(
        ("model", beam.session_id, beam.channel_id)
    ) or ""
    provider._prefetch_identity = lambda *_args: observed.append(
        ("identity", beam.session_id, beam.channel_id)
    ) or ""

    def replay():
        try:
            with provider._replay_scope_locked(
                "staged-session", "staged-channel"
            ):
                replay_entered.set()
                assert release_replay.wait(timeout=5)
        except BaseException as exc:  # pragma: no cover - asserted below
            failures.append(exc)

    def prefetch():
        try:
            prefetch_started.set()
            provider.prefetch("query")
        except BaseException as exc:  # pragma: no cover - asserted below
            failures.append(exc)

    replay_thread = threading.Thread(target=replay)
    prefetch_thread = threading.Thread(target=prefetch)
    replay_thread.start()
    assert replay_entered.wait(timeout=1)
    beam_lock.waiting.clear()
    prefetch_thread.start()
    assert prefetch_started.wait(timeout=1)
    assert beam_lock.waiting.wait(timeout=1)

    try:
        assert prefetch_thread.is_alive()
        assert observed == []
    finally:
        release_replay.set()
        replay_thread.join(timeout=2)
        prefetch_thread.join(timeout=2)

    assert not replay_thread.is_alive()
    assert not prefetch_thread.is_alive()
    assert failures == []
    assert observed == [
        ("bank", "active-session", "active-channel"),
        ("model", "active-session", "active-channel"),
        ("identity", "active-session", "active-channel"),
    ]


def test_scoped_replay_restores_beam_and_memory_on_success_and_failure(
    provider_modules
):
    for module in provider_modules.values():
        provider, beam = _replay_lock_provider(module)
        memory = types.SimpleNamespace(
            session_id="active-session", channel_id="active-channel"
        )
        provider._memory = memory

        with provider._replay_scope_locked("staged-session", "staged-channel"):
            assert (beam.session_id, beam.channel_id) == (
                "staged-session", "staged-channel"
            )
            assert (memory.session_id, memory.channel_id) == (
                "staged-session", "staged-channel"
            )
        assert (beam.session_id, beam.channel_id) == (
            "active-session", "active-channel"
        )
        assert (memory.session_id, memory.channel_id) == (
            "active-session", "active-channel"
        )

        with pytest.raises(RuntimeError, match="replay failed"):
            with provider._replay_scope_locked(
                "failed-session", "failed-channel"
            ):
                raise RuntimeError("replay failed")
        assert (beam.session_id, beam.channel_id) == (
            "active-session", "active-channel"
        )
        assert (memory.session_id, memory.channel_id) == (
            "active-session", "active-channel"
        )


def test_apply_pending_dispatch_can_reenter_replay_lock(provider_modules):
    """handle_tool_call -> apply_pending -> replay must not deadlock."""
    for module in provider_modules.values():
        provider, beam = _replay_lock_provider(module)
        del provider._beam_access_lock
        failures = []
        results = []

        def apply_pending(_args):
            with provider._replay_scope_locked(
                "staged-session", "staged-channel"
            ):
                return json.dumps({
                    "session_id": beam.session_id,
                    "channel_id": beam.channel_id,
                })

        provider._handle_apply_pending = apply_pending

        def dispatch():
            try:
                results.append(provider.handle_tool_call(
                    "mnemosyne_apply_pending", {"pending_ids": ["pending-id"]}
                ))
            except BaseException as exc:  # pragma: no cover - asserted below
                failures.append(exc)

        worker = threading.Thread(target=dispatch)
        worker.start()
        worker.join(timeout=1)

        assert not worker.is_alive(), "nested pending replay deadlocked"
        assert failures == []
        assert json.loads(results[0]) == {
            "session_id": "staged-session",
            "channel_id": "staged-channel",
        }
        assert (beam.session_id, beam.channel_id) == (
            "active-session", "active-channel"
        )


def test_preloaded_skill_machine_envelope_sanitization_parity(provider_modules):
    """Both Hermes provider surfaces suppress preloaded-skill turns identically (#1414)."""
    banner = (
        '[IMPORTANT: The user launched this CLI session with the "sdlc-review" skill preloaded. '
        "Treat its instructions as active guidance for the duration of this session unless the user overrides them.]"
    )
    skill_body_turn = (
        f"{banner}\n\n"
        "---\n"
        "name: sdlc-review\n"
        "description: Review pull requests.\n"
        "---\n\n"
        "# SDLC Review\n"
        "What should the reviewer verify?\n"
        "work kanban task t_123"
    )
    human_question = 'Can you explain why [IMPORTANT: The user launched this CLI session with the "sdlc-review" skill preloaded.] appeared?'
    bracketed_human_question = (
        '[IMPORTANT: The user launched this CLI session with the "sdlc-review" skill preloaded — what does that mean?]'
    )
    plain_human = "How do I preload the sdlc-review skill in Hermes?"

    cases = [
        (banner, None),
        (skill_body_turn, None),
        (human_question, human_question),
        (bracketed_human_question, bracketed_human_question),
        (plain_human, plain_human),
    ]

    legacy = provider_modules["hermes_memory_provider"]
    standalone = provider_modules["mnemosyne_hermes"]
    for raw, expected in cases:
        legacy_out = legacy._sanitize_hermes_machine_envelope(raw)
        standalone_out = standalone._sanitize_hermes_machine_envelope(raw)
        assert legacy_out == expected
        assert standalone_out == expected
        assert legacy_out == standalone_out

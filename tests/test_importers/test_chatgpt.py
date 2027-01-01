"""Tests for the ChatGPT data export importer (issue #1602)."""

import json
import sqlite3
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

import mnemosyne.core.beam as beam_module
import mnemosyne.core.importers.chatgpt as chatgpt_module
from mnemosyne.core.importers import (
    PROVIDERS,
    get_provider_info,
    import_from_provider,
    list_providers,
)
from mnemosyne.core.importers.base import ImporterResult
from mnemosyne.core.importers.chatgpt import (
    ChatGPTImporter,
    _reconstruct_active_branch,
    import_from_chatgpt,
)

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "chatgpt_export.json"
SAME_CONTENT_FIXTURE_PATH = (
    Path(__file__).parent / "fixtures" / "chatgpt_same_content_different_messages.json"
)
NUMBERED_FIXTURE_DIR = Path(__file__).parent / "fixtures" / "chatgpt_numbered_export"


def _make_zip_export(tmp_path: Path, saved_memories=None, nested: bool = False) -> Path:
    zip_path = tmp_path / "chatgpt-export.zip"
    prefix = "export_dir/" if nested else ""
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.write(FIXTURE_PATH, arcname=f"{prefix}conversations.json")
        if saved_memories is not None:
            zf.writestr(
                f"{prefix}memories.json",
                json.dumps(saved_memories),
            )
    return zip_path


def _make_numbered_export(
    tmp_path: Path, as_zip: bool, with_saved_memories: bool
) -> Path:
    fixture_files = sorted(NUMBERED_FIXTURE_DIR.glob("conversations*.json"))
    if as_zip:
        zip_path = tmp_path / "numbered-chatgpt-export.zip"
        with zipfile.ZipFile(zip_path, "w") as zf:
            for fixture in fixture_files:
                zf.write(fixture, arcname=f"export_dir/{fixture.name}")
            if with_saved_memories:
                memory_fixture = NUMBERED_FIXTURE_DIR / "saved_memories.json"
                zf.write(
                    memory_fixture,
                    arcname=f"export_dir/{memory_fixture.name}",
                )
        return zip_path

    export_dir = tmp_path / "numbered-chatgpt-export"
    export_dir.mkdir()
    for fixture in fixture_files:
        (export_dir / fixture.name).write_bytes(fixture.read_bytes())
    if with_saved_memories:
        memory_fixture = NUMBERED_FIXTURE_DIR / "saved_memories.json"
        (export_dir / memory_fixture.name).write_bytes(memory_fixture.read_bytes())
    return export_dir


def _write_single_message_export(tmp_path: Path, content: str, name: str) -> Path:
    export_path = tmp_path / name
    export_path.write_text(
        json.dumps(
            [
                {
                    "id": "conversation-fingerprint",
                    "current_node": "message-node",
                    "mapping": {
                        "message-node": {
                            "id": "message-node",
                            "parent": None,
                            "message": {
                                "id": "message-fingerprint",
                                "author": {"role": "user"},
                                "create_time": 1700003001.0,
                                "content": {
                                    "content_type": "text",
                                    "parts": [content],
                                },
                            },
                        }
                    },
                }
            ]
        ),
        encoding="utf-8",
    )
    return export_path


def _write_message_list_export(
    tmp_path: Path,
    contents: list[str],
    name: str,
) -> Path:
    conversations = []
    for index, content in enumerate(contents):
        conversations.append(
            {
                "id": f"capacity-conversation-{index}",
                "current_node": f"capacity-node-{index}",
                "mapping": {
                    f"capacity-node-{index}": {
                        "id": f"capacity-node-{index}",
                        "parent": None,
                        "message": {
                            "id": f"capacity-message-{index}",
                            "author": {"role": "user"},
                            "create_time": 1700004000.0 + index,
                            "content": {
                                "content_type": "text",
                                "parts": [content],
                            },
                        },
                    }
                },
            }
        )
    export_path = tmp_path / name
    export_path.write_text(json.dumps(conversations), encoding="utf-8")
    return export_path


def _set_working_memory_limit(monkeypatch, limit: int) -> None:
    monkeypatch.setattr(beam_module, "WORKING_MEMORY_MAX_ITEMS", limit)
    monkeypatch.setattr(chatgpt_module, "WORKING_MEMORY_MAX_ITEMS", limit)


def _fake_import_target(remember_results):
    return SimpleNamespace(
        session_id="chatgpt_import",
        conn=object(),
        beam=SimpleNamespace(
            get_working_stats=Mock(
                return_value={"unconsolidated": 0, "pinned_unconsolidated": 0}
            )
        ),
        get=Mock(return_value=None),
        remember=Mock(side_effect=remember_results),
    )


class TestChatGPTActiveBranch:
    """Active-branch reconstruction ignores edit and regenerate branches."""

    def test_edit_and_regenerate_branches_excluded(self):
        importer = ChatGPTImporter(
            file_path=str(FIXTURE_PATH),
            include_assistant=True,
        )
        memories = importer.transform(importer.extract())
        contents = [m["content"] for m in memories]

        # Active branch turns are present in tree order
        assert "Remember that I prefer pytest over unittest." in contents
        assert "Got it, I will suggest pytest examples." in contents
        assert "Show me a minimal pytest fixture for tmp_path." in contents
        assert "ACTIVE REGEN: Use the built-in tmp_path fixture directly." in contents

        # Abandoned edit and regenerate branches are excluded
        assert not any("ABANDONED EDIT" in c for c in contents)
        assert not any("ABANDONED REGEN" in c for c in contents)

        # Verify chronological tree order within conv-branches-001
        conv1_contents = [
            m["content"]
            for m in memories
            if m["metadata"].get("conversation_id") == "conv-branches-001"
        ]
        assert conv1_contents == [
            "Remember that I prefer pytest over unittest.",
            "Got it, I will suggest pytest examples.",
            "Show me a minimal pytest fixture for tmp_path.",
            "ACTIVE REGEN: Use the built-in tmp_path fixture directly.",
        ]

    def test_cycle_and_missing_current_node_handled(self):
        cyclic_conv = {
            "id": "conv-cycle",
            "current_node": "a",
            "mapping": {
                "a": {"id": "a", "parent": "b", "message": None},
                "b": {"id": "b", "parent": "a", "message": None},
            },
        }
        nodes = _reconstruct_active_branch(cyclic_conv)
        assert len(nodes) == 2

        missing_conv = {
            "id": "conv-missing",
            "current_node": None,
            "mapping": {},
        }
        assert _reconstruct_active_branch(missing_conv) == []


class TestChatGPTRoleFilteringAndTransform:
    """Default filter imports user turns + saved memories; assistant behind flag."""

    def test_default_filter_excludes_assistant_system_tool(self, tmp_path):
        zip_path = _make_zip_export(
            tmp_path,
            saved_memories=[
                {
                    "id": "saved-1",
                    "content": "User lives in Berlin.",
                    "create_time": 1700002000.0,
                }
            ],
        )
        importer = ChatGPTImporter(file_path=str(zip_path))
        memories = importer.transform(importer.extract())

        roles = {m["metadata"]["role"] for m in memories}
        assert roles == {"user", "memory"}

        contents = [m["content"] for m in memories]
        assert "Remember that I prefer pytest over unittest." in contents
        assert "Show me a minimal pytest fixture for tmp_path." in contents
        assert "User lives in Berlin." in contents
        assert not any("ACTIVE REGEN" in c for c in contents)
        assert not any("System prompt" in c for c in contents)
        assert not any("Tool output" in c for c in contents)

    def test_include_assistant_flag_keeps_assistant_skips_system_tool(self):
        importer = ChatGPTImporter(
            file_path=str(FIXTURE_PATH),
            include_assistant=True,
        )
        memories = importer.transform(importer.extract())

        roles = {m["metadata"]["role"] for m in memories}
        assert roles == {"user", "assistant"}

        contents = [m["content"] for m in memories]
        assert "ACTIVE REGEN: Use the built-in tmp_path fixture directly." in contents
        assert not any("System prompt" in c for c in contents)
        assert not any("Tool output" in c for c in contents)

    def test_metadata_and_timestamp_convention(self):
        importer = ChatGPTImporter(file_path=str(FIXTURE_PATH))
        memories = importer.transform(importer.extract())

        first = memories[0]
        assert first["source"] == "chatgpt-import"
        assert first["scope"] == "global"
        meta = first["metadata"]
        assert meta["source"] == "chatgpt-import"
        assert meta["conversation_id"] == "conv-branches-001"
        assert (
            meta["conversation_title"]
            == "Python Tips (with edit and regenerate branches)"
        )
        assert meta["role"] == "user"
        assert meta["create_time"] == 1700000101.0
        assert (
            meta["imported_at_original"]
            == datetime.fromtimestamp(1700000101.0, tz=timezone.utc).isoformat()
        )

    def test_string_timestamps_are_normalized_and_invalid_values_omitted(self):
        importer = ChatGPTImporter(file_path=str(FIXTURE_PATH))
        memories = importer.transform(
            [
                {
                    "record_type": "saved_memory",
                    "role": "memory",
                    "content": "Timestamp with offset.",
                    "create_time": "2024-01-01T12:00:00+05:00",
                },
                {
                    "record_type": "saved_memory",
                    "role": "memory",
                    "content": "Invalid timestamp.",
                    "create_time": "not-a-date",
                },
            ]
        )

        assert memories[0]["metadata"]["create_time"] == "2024-01-01T12:00:00+05:00"
        assert memories[0]["metadata"]["imported_at_original"] == (
            "2024-01-01T07:00:00+00:00"
        )
        assert memories[1]["metadata"]["create_time"] == "not-a-date"
        assert "imported_at_original" not in memories[1]["metadata"]

    def test_parsing_tolerance_nulls_multimodal_and_out_of_order(self):
        importer = ChatGPTImporter(file_path=str(FIXTURE_PATH))
        memories = importer.transform(importer.extract())

        conv2 = [
            m
            for m in memories
            if m["metadata"].get("conversation_id") == "conv-tolerant-002"
        ]
        # Multimodal user turn + out-of-order text-field user turn
        assert len(conv2) == 2

        mm_msg = conv2[0]
        assert "dark mode terminal theme" in mm_msg["content"]
        assert "high-contrast syntax colors" in mm_msg["content"]
        assert "file-service://" not in mm_msg["content"]
        # Null create_time tolerated (no crash, key omitted)
        assert "imported_at_original" not in mm_msg["metadata"]

        # Out-of-order timestamp stays in tree order after multimodal message
        ooo_msg = conv2[1]
        assert ooo_msg["content"] == "My workspace uses Linux with Python 3.11."
        assert ooo_msg["metadata"]["create_time"] == 1700000500.0


class TestChatGPTInputFormats:
    """Supports .zip (flat or nested), extracted directory, and JSON file."""

    @pytest.mark.parametrize(
        ("as_zip", "with_saved_memories"),
        [(False, False), (False, True), (True, False), (True, True)],
        ids=[
            "directory-no-memories",
            "directory-with-memories",
            "zip-no-memories",
            "zip-with-memories",
        ],
    )
    def test_numbered_conversation_files(self, tmp_path, as_zip, with_saved_memories):
        export_path = _make_numbered_export(
            tmp_path,
            as_zip=as_zip,
            with_saved_memories=with_saved_memories,
        )
        importer = ChatGPTImporter(file_path=str(export_path))
        memories = importer.transform(importer.extract())
        contents = {memory["content"] for memory in memories}

        assert contents == {
            "Single-file conversation turn.",
            "First numbered conversation turn.",
            "Second numbered conversation turn.",
        } | ({"Saved memory from numbered export."} if with_saved_memories else set())

    def test_nested_zip_with_saved_memories(self, tmp_path):
        zip_path = _make_zip_export(
            tmp_path,
            saved_memories=["Prefers concise answers."],
            nested=True,
        )
        importer = ChatGPTImporter(file_path=str(zip_path))
        memories = importer.transform(importer.extract())
        contents = [m["content"] for m in memories]
        assert "Prefers concise answers." in contents
        assert "Remember that I prefer pytest over unittest." in contents

    def test_extracted_directory_export(self, tmp_path):
        export_dir = tmp_path / "extracted"
        export_dir.mkdir()
        (export_dir / "conversations.json").write_text(
            FIXTURE_PATH.read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        (export_dir / "saved_memories.json").write_text(
            json.dumps({"memories": [{"text": "Works on mnemosyne."}]}),
            encoding="utf-8",
        )
        importer = ChatGPTImporter(file_path=str(export_dir))
        memories = importer.transform(importer.extract())
        contents = [m["content"] for m in memories]
        assert "Works on mnemosyne." in contents
        assert "Remember that I prefer pytest over unittest." in contents


class TestChatGPTRunAndSafety:
    """End-to-end run(), cap guard, remember()-only writes, and recallability."""

    def test_reimported_records_do_not_consume_new_capacity(
        self, tmp_path, monkeypatch
    ):
        from mnemosyne.core.memory import Mnemosyne

        _set_working_memory_limit(monkeypatch, 10)
        mem = Mnemosyne(
            session_id="chatgpt_capacity_reimport",
            db_path=tmp_path / "capacity-reimport.db",
        )
        contents = [
            "data:text/plain;base64,aGVsbG8=",
            "Capacity memory 2.",
            "Capacity memory 3.",
            "Capacity memory 4.",
            "Capacity memory 5.",
            "Capacity memory 6.",
            "Capacity memory 7.",
            "Capacity memory 8.",
        ]
        export_path = _write_message_list_export(
            tmp_path, contents, "capacity-export.json"
        )
        importer = ChatGPTImporter(file_path=str(export_path))

        first_result = importer.run(mem)
        second_result = importer.run(mem)

        assert first_result.imported == 8
        assert first_result.failed == 0
        assert second_result.failed == 0
        assert second_result.errors == []
        assert mem.beam.get_working_stats()["total"] == 8

    def test_reimport_plus_one_record_counts_only_the_new_row(
        self, tmp_path, monkeypatch
    ):
        from mnemosyne.core.memory import Mnemosyne

        _set_working_memory_limit(monkeypatch, 10)
        mem = Mnemosyne(
            session_id="chatgpt_capacity_plus_one",
            db_path=tmp_path / "capacity-plus-one.db",
        )
        initial_contents = [
            "data:text/plain;base64,aGVsbG8=",
            "Plus-one memory 2.",
            "Plus-one memory 3.",
            "Plus-one memory 4.",
            "Plus-one memory 5.",
            "Plus-one memory 6.",
            "Plus-one memory 7.",
            "Plus-one memory 8.",
        ]
        initial_export = _write_message_list_export(
            tmp_path, initial_contents, "capacity-initial.json"
        )
        expanded_export = _write_message_list_export(
            tmp_path,
            [*initial_contents, "New ninth memory."],
            "capacity-expanded.json",
        )
        initial_result = ChatGPTImporter(file_path=str(initial_export)).run(mem)
        expanded_result = ChatGPTImporter(file_path=str(expanded_export)).run(mem)

        assert initial_result.imported == 8
        assert initial_result.failed == 0
        assert expanded_result.failed == 0
        assert expanded_result.errors == []
        assert mem.beam.get_working_stats()["total"] == 9

    def test_capacity_is_rechecked_atomically_after_preflight(
        self, tmp_path, monkeypatch
    ):
        from mnemosyne.core.memory import Mnemosyne

        _set_working_memory_limit(monkeypatch, 3)
        db_path = tmp_path / "capacity-race.db"
        mem = Mnemosyne(session_id="chatgpt_capacity_race", db_path=db_path)
        concurrent_writer = Mnemosyne(
            session_id=mem.session_id,
            db_path=db_path,
        )
        export_path = _write_message_list_export(
            tmp_path,
            ["Race memory one.", "Race memory two.", "Race memory three."],
            "capacity-race-export.json",
        )
        original_get = mem.get
        concurrent_write_done = False

        def get_with_concurrent_write(memory_id):
            nonlocal concurrent_write_done
            if not concurrent_write_done:
                concurrent_write_done = True
                concurrent_writer.remember(
                    "Concurrent session memory",
                    scope="global",
                )
            return original_get(memory_id)

        monkeypatch.setattr(mem, "get", get_with_concurrent_write)
        result = ChatGPTImporter(file_path=str(export_path)).run(mem)

        assert concurrent_write_done
        assert result.imported == 2
        assert result.skipped == 1
        assert result.failed == 0
        assert "1 remaining records were not imported" in result.errors[0]
        rows = mem.conn.execute(
            "SELECT content FROM working_memory WHERE session_id = ?",
            (mem.session_id,),
        ).fetchall()
        assert {row[0] for row in rows} == {
            "Concurrent session memory",
            "Race memory one.",
            "Race memory two.",
        }
        assert mem.beam.get_working_stats(session_id=mem.session_id)["total"] == 3

    def test_capacity_check_and_insert_hold_the_write_lock(self, tmp_path, monkeypatch):
        from mnemosyne.core.memory import Mnemosyne

        db_path = tmp_path / "write-lock.db"
        mem = Mnemosyne(session_id="chatgpt_write_lock", db_path=db_path)
        other = sqlite3.connect(db_path, timeout=0)
        export_path = _write_message_list_export(
            tmp_path, ["Locked one.", "Locked two."], "write-lock-export.json"
        )
        steps = []

        def record_lock(step, original):
            def wrapper(*args, **kwargs):
                try:
                    other.execute("BEGIN IMMEDIATE")
                except sqlite3.OperationalError:
                    steps.append((step, "locked"))
                else:
                    other.rollback()
                    steps.append((step, "free"))
                return original(*args, **kwargs)

            return wrapper

        monkeypatch.setattr(
            mem.beam,
            "get_working_stats",
            record_lock("capacity", mem.beam.get_working_stats),
        )
        monkeypatch.setattr(mem, "remember", record_lock("insert", mem.remember))
        try:
            result = ChatGPTImporter(file_path=str(export_path)).run(mem)
        finally:
            other.close()

        assert result.imported == 2
        # The first count is the preflight, which runs before any transaction.
        assert steps == [
            ("capacity", "free"),
            ("capacity", "locked"),
            ("insert", "locked"),
            ("capacity", "locked"),
            ("insert", "locked"),
        ]

    def test_failed_commit_is_not_reported_as_imported(self, tmp_path, monkeypatch):
        from mnemosyne.core.memory import Mnemosyne

        mem = Mnemosyne(
            session_id="chatgpt_commit_failure", db_path=tmp_path / "commit.db"
        )
        export_path = _write_message_list_export(
            tmp_path,
            ["Commit one.", "Commit two.", "Commit three."],
            "commit-failure-export.json",
        )
        real_commit = beam_module._BeamConnection._real_commit

        def fail_for_second_record(conn):
            pending = conn.execute(
                "SELECT COUNT(*) FROM working_memory WHERE content = 'Commit two.'"
            ).fetchone()[0]
            if conn.in_transaction and pending:
                raise sqlite3.OperationalError("disk I/O error")
            real_commit(conn)

        monkeypatch.setattr(
            beam_module._BeamConnection, "_real_commit", fail_for_second_record
        )
        result = ChatGPTImporter(file_path=str(export_path)).run(mem)

        assert (result.imported, result.failed, result.skipped) == (2, 1, 0)
        assert "Commit two." in result.errors[0]
        assert "disk I/O error" in result.errors[0]
        rows = mem.conn.execute("SELECT id, content FROM working_memory").fetchall()
        assert {row[1] for row in rows} == {"Commit one.", "Commit three."}
        assert set(result.memory_ids) == {row[0] for row in rows}

    def test_no_silent_loss_aborts_when_exceeding_cap(self, tmp_path):
        from mnemosyne.core.memory import Mnemosyne

        mem = Mnemosyne(session_id="chatgpt_import", db_path=tmp_path / "test.db")
        importer = ChatGPTImporter(
            file_path=str(FIXTURE_PATH),
            max_items=2,  # fixture has 4 default user turns
        )
        result = importer.run(mem)

        assert result.imported == 0
        assert result.failed == 0
        assert result.errors
        err = result.errors[0]
        assert "4" in err
        assert "2" in err
        assert "silent row loss" in err.lower()
        assert "sleep(force=True)" in err
        assert "import session" in err
        assert "until enough capacity is free" in err
        assert "mnemosyne sleep" not in err
        assert "--include-assistant" not in err
        assert mem.beam.get_working_stats()["total"] == 0

    def test_capacity_check_reserves_existing_target_session_rows(
        self, tmp_path, monkeypatch
    ):
        from mnemosyne.core.memory import Mnemosyne

        _set_working_memory_limit(monkeypatch, 10)
        mem = Mnemosyne(
            session_id="chatgpt_import",
            db_path=tmp_path / "test.db",
        )
        existing_ids = [
            mem.remember(f"Existing memory {index}", scope="global")
            for index in range(9)
        ]
        importer = ChatGPTImporter(
            file_path=str(SAME_CONTENT_FIXTURE_PATH),
        )

        result = importer.run(mem)

        assert result.imported == 0
        assert result.errors
        assert "9 unpinned, unconsolidated rows" in result.errors[0]
        assert "at most 10" in result.errors[0]
        assert mem.beam.get_working_stats(session_id=mem.session_id)["total"] == 9
        assert all(mem.get(memory_id) for memory_id in existing_ids)

    def test_capacity_check_is_limited_to_the_target_session(
        self, tmp_path, monkeypatch
    ):
        from mnemosyne.core.memory import Mnemosyne

        _set_working_memory_limit(monkeypatch, 10)
        db_path = tmp_path / "test.db"
        other_session = Mnemosyne(session_id="other_session", db_path=db_path)
        target_session = Mnemosyne(session_id="import_session", db_path=db_path)
        for index in range(9):
            other_session.remember(f"Other session memory {index}")

        result = ChatGPTImporter(
            file_path=str(SAME_CONTENT_FIXTURE_PATH),
        ).run(target_session)

        assert result.imported == 2
        assert result.failed == 0
        assert (
            other_session.beam.get_working_stats(session_id=other_session.session_id)[
                "total"
            ]
            == 9
        )
        assert (
            target_session.beam.get_working_stats(session_id=target_session.session_id)[
                "total"
            ]
            == 2
        )

    def test_max_items_cannot_exceed_storage_limit(self, tmp_path, monkeypatch):
        from mnemosyne.core.memory import Mnemosyne

        _set_working_memory_limit(monkeypatch, 3)
        mem = Mnemosyne(session_id="chatgpt_import", db_path=tmp_path / "test.db")
        importer = ChatGPTImporter(
            file_path=str(FIXTURE_PATH),
            max_items=100,
        )

        result = importer.run(mem)

        assert result.imported == 0
        assert result.errors
        assert "import limit is 3" in result.errors[0]
        assert "at most 3" in result.errors[0]
        assert mem.beam.get_working_stats(session_id=mem.session_id)["total"] == 0

    def test_dry_run_writes_nothing(self, tmp_path):
        from mnemosyne.core.memory import Mnemosyne

        mem = Mnemosyne(session_id="chatgpt_import", db_path=tmp_path / "test.db")
        importer = ChatGPTImporter(file_path=str(FIXTURE_PATH))
        result = importer.run(mem, dry_run=True)

        assert result.provider == "chatgpt"
        assert result.imported == 4
        assert result.failed == 0
        assert mem.beam.get_working_stats()["total"] == 0

    def test_remember_none_counts_as_skipped(self):
        mem = _fake_import_target([None, "memory-2", "memory-3", "memory-4"])

        result = ChatGPTImporter(file_path=str(FIXTURE_PATH)).run(mem)

        assert result.imported == 3
        assert result.skipped == 1
        assert result.failed == 0
        assert mem.remember.call_count == 4

    def test_record_exception_is_reported_and_processing_continues(self):
        mem = _fake_import_target(
            [ValueError("write rejected"), "memory-2", "memory-3", "memory-4"]
        )

        result = ChatGPTImporter(file_path=str(FIXTURE_PATH)).run(mem)

        assert result.imported == 3
        assert result.failed == 1
        assert result.skipped == 0
        assert "write rejected" in result.errors[0]
        assert mem.remember.call_count == 4

    def test_mixed_write_results_are_counted_and_later_records_are_attempted(self):
        mem = _fake_import_target(
            ["memory-1", None, RuntimeError("temporary failure"), "memory-4"]
        )

        result = ChatGPTImporter(file_path=str(FIXTURE_PATH)).run(mem)

        assert result.imported == 2
        assert result.skipped == 1
        assert result.failed == 1
        assert "temporary failure" in result.errors[0]
        assert result.memory_ids == ["memory-1", "memory-4"]
        assert mem.remember.call_count == 4

    def test_writes_through_remember_only_and_recallable_from_later_session(
        self, tmp_path
    ):
        from mnemosyne.core.memory import Mnemosyne

        db_path = tmp_path / "test.db"
        import_mem = Mnemosyne(session_id="import_run_session", db_path=db_path)
        zip_path = _make_zip_export(
            tmp_path,
            saved_memories=[{"memory": "Favorite language is Python."}],
        )

        with patch.object(
            import_mem, "remember", wraps=import_mem.remember
        ) as remember_spy:
            result = import_from_chatgpt(str(zip_path), import_mem)

        assert isinstance(result, ImporterResult)
        assert result.provider == "chatgpt"
        assert result.imported == 5  # 4 user turns + 1 saved memory
        assert result.failed == 0
        assert remember_spy.call_count == 5

        # Every call used scope='global' and source='chatgpt-import'
        for call in remember_spy.call_args_list:
            assert call.kwargs["source"] == "chatgpt-import"
            assert call.kwargs["scope"] == "global"

        imported_record = import_mem.get(result.memory_ids[0])
        assert imported_record["source"] == "chatgpt-import"
        assert imported_record["trust_tier"] == "IMPORTED"

        # Recallable from a completely different future session
        later_mem = Mnemosyne(session_id="future_session_42", db_path=db_path)
        hits = later_mem.recall("pytest over unittest", top_k=5)
        assert any("pytest over unittest" in h.get("content", "") for h in hits)

        saved_hits = later_mem.recall("Favorite language is Python", top_k=5)
        assert any(
            "Favorite language is Python" in h.get("content", "") for h in saved_hits
        )

    def test_same_content_messages_keep_identity_and_reruns_dedupe(self, tmp_path):
        from mnemosyne.core.memory import Mnemosyne

        mem = Mnemosyne(
            session_id="chatgpt_identity_import",
            db_path=tmp_path / "test.db",
        )
        importer = ChatGPTImporter(file_path=str(SAME_CONTENT_FIXTURE_PATH))

        first_result = importer.run(mem)

        assert first_result.imported == 2
        assert first_result.failed == 0
        assert len(set(first_result.memory_ids)) == 2
        stored = [mem.get(memory_id) for memory_id in first_result.memory_ids]
        stored_metadata = [json.loads(item["metadata"]) for item in stored]
        assert {
            (
                item["conversation_id"],
                item["message_id"],
                item["create_time"],
            )
            for item in stored_metadata
        } == {
            ("conv-identity-001", "message-identity-001", 1700001001.0),
            ("conv-identity-002", "message-identity-002", 1700002001.0),
        }

        second_result = importer.run(mem)

        assert second_result.imported == 2
        assert second_result.failed == 0
        assert second_result.memory_ids == first_result.memory_ids
        assert mem.beam.get_working_stats()["total"] == 2

        later_mem = Mnemosyne(session_id="later_session", db_path=mem.db_path)
        later_result = importer.run(later_mem)

        assert later_result.imported == 2
        assert later_result.failed == 0
        assert later_result.memory_ids == first_result.memory_ids

    def test_data_uri_reimport_uses_original_content_fingerprint(self, tmp_path):
        from mnemosyne.core.memory import Mnemosyne

        export_path = _write_single_message_export(
            tmp_path,
            "data:text/plain;base64,aGVsbG8=",
            "data-uri-export.json",
        )
        mem = Mnemosyne(
            session_id="chatgpt_data_uri_import",
            db_path=tmp_path / "data-uri.db",
        )
        importer = ChatGPTImporter(file_path=str(export_path))

        first_result = importer.run(mem)
        assert first_result.imported == 1
        assert first_result.failed == 0

        second_result = importer.run(mem)

        assert second_result.imported == 1
        assert second_result.failed == 0
        assert second_result.errors == []
        assert second_result.memory_ids == first_result.memory_ids
        assert mem.beam.get_working_stats()["total"] == 1

    def test_same_identity_with_different_original_content_conflicts(self, tmp_path):
        from mnemosyne.core.memory import Mnemosyne

        original_export = _write_single_message_export(
            tmp_path, "Original message.", "original-export.json"
        )
        changed_export = _write_single_message_export(
            tmp_path, "Changed message.", "changed-export.json"
        )
        mem = Mnemosyne(
            session_id="chatgpt_conflict_import",
            db_path=tmp_path / "conflict.db",
        )

        first_result = ChatGPTImporter(file_path=str(original_export)).run(mem)
        second_result = ChatGPTImporter(file_path=str(changed_export)).run(mem)

        assert first_result.imported == 1
        assert second_result.imported == 0
        assert second_result.failed == 1
        assert (
            "ChatGPT message identity already exists with different content"
            in (second_result.errors[0])
        )
        assert mem.beam.get_working_stats()["total"] == 1

    def test_legacy_identity_without_fingerprint_is_reimported_as_noop(self, tmp_path):
        from mnemosyne.core.memory import Mnemosyne

        export_path = _write_single_message_export(
            tmp_path, "Original message.", "legacy-export.json"
        )
        mem = Mnemosyne(
            session_id="chatgpt_legacy_import",
            db_path=tmp_path / "legacy.db",
        )
        importer = ChatGPTImporter(file_path=str(export_path))
        payload = importer.transform(importer.extract())[0]
        memory_id = chatgpt_module._memory_id_for_record(payload, mem.session_id)
        mem.remember(
            payload["content"],
            source=payload["source"],
            metadata={"conversation_id": "conversation-fingerprint"},
            scope="global",
            memory_id=memory_id,
            dedupe=False,
        )

        result = importer.run(mem)

        assert result.imported == 1
        assert result.failed == 0
        assert result.errors == []
        assert mem.beam.get_working_stats()["total"] == 1

    def test_session_scope_uses_session_specific_message_ids(self, tmp_path):
        from mnemosyne.core.memory import Mnemosyne

        db_path = tmp_path / "test.db"
        importer = ChatGPTImporter(
            file_path=str(SAME_CONTENT_FIXTURE_PATH),
            scope="session",
        )
        first_mem = Mnemosyne(session_id="first_session", db_path=db_path)
        second_mem = Mnemosyne(session_id="second_session", db_path=db_path)

        first_result = importer.run(first_mem)
        second_result = importer.run(second_mem)

        assert first_result.imported == 2
        assert second_result.imported == 2
        assert set(first_result.memory_ids).isdisjoint(second_result.memory_ids)
        assert all(first_mem.get(mid) for mid in first_result.memory_ids)
        assert all(second_mem.get(mid) for mid in second_result.memory_ids)


class TestChatGPTWiring:
    """Registration and dispatcher parity with mem0."""

    def test_registered_in_providers(self):
        assert "chatgpt" in PROVIDERS
        assert "chatgpt" in list_providers()
        info = get_provider_info("chatgpt")
        assert info["class"] is ChatGPTImporter
        assert info["env_key"] is None
        assert info["pypi_package"] is None

    def test_import_from_provider_dispatch(self, tmp_path):
        from mnemosyne.core.memory import Mnemosyne

        mem = Mnemosyne(session_id="dispatch_test", db_path=tmp_path / "test.db")
        result = import_from_provider(
            "chatgpt",
            mem,
            file_path=str(FIXTURE_PATH),
            dry_run=True,
        )
        assert result.provider == "chatgpt"
        assert result.imported == 4
        assert result.failed == 0

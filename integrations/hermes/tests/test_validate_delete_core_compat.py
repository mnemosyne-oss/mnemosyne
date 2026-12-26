"""mnemosyne_validate delete must work on a Core without the #1556 helper.

The plugin releases on its own and allows ``mnemosyne-memory>=4.0.0``.
"""

import json

import pytest

from mnemosyne.core.beam import BeamMemory
from mnemosyne_hermes import MnemosyneMemoryProvider


@pytest.mark.parametrize("older_core", [False, True])
def test_validate_delete_removes_memory_and_its_history(tmp_path, monkeypatch, older_core):
    monkeypatch.setenv("MNEMOSYNE_NO_EMBEDDINGS", "1")
    monkeypatch.setenv("MNEMOSYNE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    if older_core:
        monkeypatch.delattr(BeamMemory, "_delete_memory_validation_history", raising=False)
    provider = MnemosyneMemoryProvider()
    provider.initialize("compat", hermes_home=str(tmp_path / "home"))
    try:
        mid = json.loads(provider.handle_tool_call(
            "mnemosyne_remember", {"content": "secret to delete"}
        ))["memory_id"]
        provider.handle_tool_call(
            "mnemosyne_validate",
            {"memory_id": mid, "action": "update", "validator": "me",
             "new_content": "updated secret"},
        )

        result = json.loads(provider.handle_tool_call(
            "mnemosyne_validate",
            {"memory_id": mid, "action": "delete", "validator": "me"},
        ))

        assert "error" not in result, result
        conn = provider._beam.conn
        assert conn.execute(
            "SELECT COUNT(*) FROM working_memory WHERE id = ?", (mid,)
        ).fetchone()[0] == 0
        assert [tuple(row) for row in conn.execute(
            "SELECT action, new_content FROM memory_validations WHERE memory_id = ?",
            (mid,),
        )] == [("delete", None)]
    finally:
        provider.shutdown()

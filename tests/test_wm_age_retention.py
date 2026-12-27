"""Age alone never deletes a memory that was not summarised (issue #1406)."""
from datetime import datetime, timedelta, timezone

import pytest

import mnemosyne.core.beam as bm
from mnemosyne.core.config import MnemosyneConfig


@pytest.fixture
def beam(tmp_path, monkeypatch):
    monkeypatch.delenv("MNEMOSYNE_WM_HARD_EXPIRY", raising=False)
    monkeypatch.setattr(bm, "WORKING_MEMORY_TTL_HOURS", 24)
    memory = bm.BeamMemory(db_path=tmp_path / "retention.db", session_id="idle")
    yield memory
    memory.conn.close()


def _age(memory, memory_id, days=30):
    stamp = (datetime.now(timezone.utc) - timedelta(days=days)).replace(tzinfo=None).isoformat()
    memory.conn.execute(
        "UPDATE working_memory SET timestamp = ?, created_at = ? WHERE id = ?",
        (stamp, stamp, memory_id),
    )
    memory.conn.commit()


def _ids(memory):
    return {row[0] for row in memory.conn.execute("SELECT id FROM working_memory")}


@pytest.mark.parametrize("scope", ["session", "global"])
def test_write_after_a_long_idle_keeps_unsummarised_rows(beam, scope):
    old = beam.remember("an old fact nobody summarised", scope=scope)
    _age(beam, old)

    new = beam.remember("a fact that arrives after the idle time")

    assert _ids(beam) == {old, new}


def test_batch_write_keeps_unsummarised_rows(beam):
    old = beam.remember("an old fact nobody summarised")
    _age(beam, old)

    new = beam.remember_batch([{"content": "a later batch fact"}])

    assert _ids(beam) == {old, *new}


def test_item_cap_still_applies(beam, monkeypatch):
    monkeypatch.setattr(bm, "WORKING_MEMORY_MAX_ITEMS", 1)
    old = beam.remember("the first fact")
    _age(beam, old)

    new = beam.remember("the second, newer fact")

    assert _ids(beam) == {new}


def test_env_opt_in_restores_age_expiry(beam, monkeypatch):
    old = beam.remember("an old fact nobody summarised")
    _age(beam, old)
    monkeypatch.setenv("MNEMOSYNE_WM_HARD_EXPIRY", "1")

    new = beam.remember("a fact that arrives after the idle time")

    assert _ids(beam) == {new}


def test_config_yaml_opt_in_restores_age_expiry(beam):
    old = beam.remember("an old fact nobody summarised")
    _age(beam, old)
    MnemosyneConfig.get_instance().set("wm_hard_expiry", True)

    new = beam.remember("a fact that arrives after the idle time")

    assert _ids(beam) == {new}


def test_removing_config_yaml_withdraws_the_opt_in(beam):
    old = beam.remember("an old fact nobody summarised")
    _age(beam, old)
    config = MnemosyneConfig.get_instance()
    config.set("wm_hard_expiry", True)
    assert config.get_bool("wm_hard_expiry") is True  # cached by the running writer
    config._config_path.unlink()

    new = beam.remember("a fact that arrives after the file was removed")

    assert _ids(beam) == {old, new}


@pytest.mark.parametrize("content", ["", "wm_hard_expiry: [", "- a list\n", "null\n", "~\n"])
def test_unusable_config_yaml_does_not_fall_back_to_the_env_opt_in(beam, monkeypatch, content):
    # A rewrite truncates config.yaml first. The file may say "false" a moment
    # later, so what cannot be read must not let the environment delete rows.
    old = beam.remember("an old fact nobody summarised")
    _age(beam, old)
    config = MnemosyneConfig.get_instance()
    config._config_path.parent.mkdir(parents=True, exist_ok=True)
    config._config_path.write_text(content, encoding="utf-8")
    monkeypatch.setenv("MNEMOSYNE_WM_HARD_EXPIRY", "1")

    new = beam.remember("a fact that arrives during the rewrite")

    assert _ids(beam) == {old, new}


def test_seeding_config_yaml_never_stores_the_environment_opt_in(beam, monkeypatch):
    # Seeding writes the whole file. One shell's variable must
    # not become a standing order to delete for every writer of that file.
    monkeypatch.setenv("MNEMOSYNE_WM_HARD_EXPIRY", "1")
    config = MnemosyneConfig.get_instance()
    config._config_path.unlink(missing_ok=True)

    config.ensure_seeded()

    seeded = config._config_path.read_text(encoding="utf-8")
    assert "wm_bump_cap_hours" in seeded
    assert "wm_hard_expiry" not in seeded


def test_config_migrate_never_stores_the_environment_opt_in(beam, monkeypatch):
    # A bulk export must not turn a "false" shared by every writer into "true".
    config = MnemosyneConfig.get_instance()
    config.set("wm_hard_expiry", False)
    monkeypatch.setenv("MNEMOSYNE_WM_HARD_EXPIRY", "1")

    migrated = config.migrate_from_env()

    assert "wm_hard_expiry" not in migrated
    assert config.get_bool("wm_hard_expiry") is False

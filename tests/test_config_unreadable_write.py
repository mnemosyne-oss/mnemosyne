"""A save must not replace a config.yaml it could not read.

Writers used to treat an unreadable or unparseable file as empty and replace
it with just the new values. That removed ``llm_enabled: false`` and switched
the LLM back on.
"""

import sys

import pytest

from mnemosyne.core.config import ConfigReadError, MnemosyneConfig

BROKEN = b"llm_enabled: false\nbroken: [unclosed\n"
UNUSABLE = {
    "syntax error": BROKEN,
    "a list": b"- llm_enabled: false\n",
    "a bare value": b"false\n",
    "explicit null": b"null\n",
    "explicit tilde": b"~\n",
    "not utf-8": b"llm_enabled: false\nnote: \xff\xfe\x81\n",
}


@pytest.fixture
def config_path(tmp_path, monkeypatch):
    monkeypatch.setenv("MNEMOSYNE_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("PYTHONUTF8", "1")
    monkeypatch.setattr(MnemosyneConfig, "_instance", None)
    return tmp_path / "config.yaml"


@pytest.mark.parametrize("content", UNUSABLE.values(), ids=UNUSABLE.keys())
@pytest.mark.parametrize(
    "write",
    [
        lambda c: c.set("wm_max_items", 5),
        lambda c: c.set_many({"wm_max_items": 5}),
    ],
    ids=["set", "set_many"],
)
def test_write_is_refused_and_file_kept(config_path, content, write):
    config_path.write_bytes(content)

    with pytest.raises(ConfigReadError) as excinfo:
        write(MnemosyneConfig(config_path=config_path))

    assert config_path.read_bytes() == content
    assert str(config_path) in str(excinfo.value)


def test_migrate_is_refused_and_file_kept(config_path, monkeypatch):
    config_path.write_bytes(BROKEN)
    monkeypatch.setenv("MNEMOSYNE_WM_MAX_ITEMS", "5")

    with pytest.raises(ConfigReadError):
        MnemosyneConfig(config_path=config_path).migrate_from_env()

    assert config_path.read_bytes() == BROKEN


@pytest.mark.parametrize(
    "content", [b"", b"# only a comment\n", b"---\n"], ids=["empty", "comment", "marker"]
)
def test_empty_file_can_still_be_written(config_path, content):
    config_path.write_bytes(content)

    MnemosyneConfig(config_path=config_path).set("wm_max_items", 5)

    assert "wm_max_items: 5" in config_path.read_text()


def test_other_settings_survive_a_save(config_path):
    config_path.write_bytes(b"llm_enabled: false\n")

    MnemosyneConfig(config_path=config_path).set("wm_max_items", 5)

    assert "llm_enabled: false" in config_path.read_text()


def test_message_names_the_line_without_quoting_the_file(config_path):
    config_path.write_bytes(b"llm_api_key: sentinel-secret\nbroken: [unclosed\n")

    with pytest.raises(ConfigReadError) as excinfo:
        MnemosyneConfig(config_path=config_path).set("wm_max_items", 5)

    assert "(line 3)" in str(excinfo.value)
    assert "sentinel-secret" not in str(excinfo.value)


@pytest.mark.parametrize(
    "argv",
    [
        ["config", "set", "wm_max_items", "5"],
        ["config", "migrate"],
        ["profile", "apply", "speed"],
    ],
    ids=["set", "migrate", "profile-apply"],
)
def test_cli_says_why_and_keeps_file(config_path, monkeypatch, capsys, argv):
    from mnemosyne import cli

    config_path.write_bytes(BROKEN)
    monkeypatch.setenv("MNEMOSYNE_WM_MAX_ITEMS", "5")
    monkeypatch.setattr(sys, "argv", ["mnemosyne", *argv])

    with pytest.raises(SystemExit) as excinfo:
        cli.run_cli()

    assert excinfo.value.code == 1
    assert "Not writing" in capsys.readouterr().err
    assert config_path.read_bytes() == BROKEN

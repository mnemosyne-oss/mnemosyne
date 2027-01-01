"""CLI contract tests for ChatGPT imports."""

import argparse
import importlib
import os
import subprocess
import sys
from pathlib import Path

import pytest

from mnemosyne.core.importers.base import ImporterResult

REPO_ROOT = Path(__file__).resolve().parents[2]
INTEGRATION_SRC = REPO_ROOT / "integrations" / "hermes" / "src"
FIXTURE_PATH = Path(__file__).parent / "fixtures" / "chatgpt_export.json"


def _run_core_cli(args, tmp_path, *, env_overrides=None):
    env = os.environ.copy()
    env.update(
        {
            "HOME": str(tmp_path / "home"),
            "MNEMOSYNE_DATA_DIR": str(tmp_path / "data"),
            "MNEMOSYNE_NO_EMBEDDINGS": "1",
        }
    )
    if env_overrides:
        env.update(env_overrides)
    return subprocess.run(
        [sys.executable, "-m", "mnemosyne.cli", *args],
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        env=env,
        check=False,
    )


@pytest.fixture(
    params=[
        "hermes_memory_provider.cli",
        "mnemosyne_hermes.cli",
    ],
    ids=["packaged-hermes", "integrated-hermes"],
)
def hermes_cli(request, monkeypatch):
    module_name = request.param
    package_name = module_name.split(".", 1)[0]
    if package_name == "mnemosyne_hermes":
        monkeypatch.syspath_prepend(str(INTEGRATION_SRC))
    for loaded_name in tuple(sys.modules):
        if loaded_name == package_name or loaded_name.startswith(f"{package_name}."):
            del sys.modules[loaded_name]
    return importlib.import_module(module_name)


def _parse_hermes_import_args(cli_module, import_args):
    parser = argparse.ArgumentParser()
    root = parser.add_subparsers(dest="command")
    mnemosyne = root.add_parser("mnemosyne")
    cli_module.register_cli(mnemosyne)
    return parser.parse_args(["mnemosyne", "import", *import_args])


def _patch_hermes_runtime(monkeypatch, cli_module):
    class DummyBeam:
        def __init__(self, *_args, **_kwargs):
            pass

    class DummyMemory:
        def __init__(self, session_id="import_session", **_kwargs):
            self.session_id = session_id
            self.beam = DummyBeam()

    monkeypatch.setattr("mnemosyne.core.beam.BeamMemory", DummyBeam)
    monkeypatch.setattr("mnemosyne.core.memory.Mnemosyne", DummyMemory)
    if hasattr(cli_module, "_resolve_cli_bank"):
        monkeypatch.setattr(cli_module, "_resolve_cli_bank", lambda *_args: None)


@pytest.mark.parametrize("input_flag", ["--file", "--input"])
@pytest.mark.parametrize("include_assistant", [False, True])
def test_both_hermes_clis_forward_chatgpt_input_and_assistant_flag(
    hermes_cli, monkeypatch, input_flag, include_assistant
):
    _patch_hermes_runtime(monkeypatch, hermes_cli)
    captured = {}

    def fake_import(provider, mem, **kwargs):
        captured.update(provider=provider, memory=mem, kwargs=kwargs)
        return ImporterResult(provider="chatgpt", total=1, imported=1)

    monkeypatch.setattr(
        "mnemosyne.core.importers.import_from_provider", fake_import
    )
    import_args = ["--from", "chatgpt", input_flag, "export.zip"]
    if include_assistant:
        import_args.append("--include-assistant")
    args = _parse_hermes_import_args(hermes_cli, import_args)

    assert args.func(args) == 0
    assert captured["provider"] == "chatgpt"
    assert captured["kwargs"]["file_path"] == "export.zip"
    assert captured["kwargs"]["include_assistant"] is include_assistant


def test_both_hermes_clis_reject_missing_chatgpt_input(
    hermes_cli, monkeypatch, capsys
):
    _patch_hermes_runtime(monkeypatch, hermes_cli)
    calls = []
    monkeypatch.setattr(
        "mnemosyne.core.importers.import_from_provider",
        lambda *args, **kwargs: calls.append((args, kwargs)),
    )
    args = _parse_hermes_import_args(hermes_cli, ["--from", "chatgpt"])

    assert args.func(args) == 1
    assert calls == []
    assert "ChatGPT import requires --file/--input" in capsys.readouterr().out


@pytest.mark.parametrize(
    "result",
    [
        ImporterResult(
            provider="chatgpt",
            total=12,
            errors=["capacity exceeded; import aborted"],
        ),
        ImporterResult(
            provider="chatgpt",
            total=3,
            imported=2,
            skipped=1,
            errors=["capacity was reached during import"],
        ),
        ImporterResult(
            provider="chatgpt",
            total=1,
            failed=1,
            errors=["write failed"],
        ),
    ],
    ids=["capacity-abort", "capacity-stop", "write-failure"],
)
def test_both_hermes_clis_return_failure_for_import_errors(
    hermes_cli, monkeypatch, result
):
    _patch_hermes_runtime(monkeypatch, hermes_cli)
    monkeypatch.setattr(
        "mnemosyne.core.importers.import_from_provider",
        lambda *_args, **_kwargs: result,
    )
    args = _parse_hermes_import_args(
        hermes_cli, ["--from", "chatgpt", "--file", "export.zip"]
    )

    assert args.func(args) == 1


@pytest.mark.parametrize("input_flag", ["--file", "--input"])
@pytest.mark.parametrize("include_assistant", [False, True])
def test_core_cli_imports_chatgpt_and_forwards_options(
    monkeypatch, input_flag, include_assistant, capsys
):
    from mnemosyne import cli

    captured = {}
    monkeypatch.setattr(cli, "_get_memory", lambda: object())

    def fake_import(provider, mem, **kwargs):
        captured.update(provider=provider, memory=mem, kwargs=kwargs)
        return ImporterResult(provider="chatgpt", total=1, imported=1)

    monkeypatch.setattr(
        "mnemosyne.core.importers.import_from_provider", fake_import
    )
    args = ["--from", "chatgpt", input_flag, "export.zip"]
    if include_assistant:
        args.append("--include-assistant")

    cli.cmd_import(args)

    assert captured["provider"] == "chatgpt"
    assert captured["kwargs"]["file_path"] == "export.zip"
    assert captured["kwargs"]["include_assistant"] is include_assistant
    assert "1 imported" in capsys.readouterr().out


@pytest.mark.parametrize(
    "result",
    [
        ImporterResult(
            provider="chatgpt",
            total=12,
            errors=["capacity exceeded; import aborted"],
        ),
        ImporterResult(
            provider="chatgpt",
            total=3,
            imported=2,
            skipped=1,
            errors=["capacity was reached during import"],
        ),
        ImporterResult(
            provider="chatgpt",
            total=1,
            failed=1,
            errors=["write failed"],
        ),
    ],
    ids=["capacity-abort", "capacity-stop", "write-failure"],
)
def test_core_cli_returns_failure_for_import_errors(monkeypatch, result):
    from mnemosyne import cli

    monkeypatch.setattr(cli, "_get_memory", lambda: object())
    monkeypatch.setattr(
        "mnemosyne.core.importers.import_from_provider",
        lambda *_args, **_kwargs: result,
    )

    with pytest.raises(SystemExit) as error:
        cli.cmd_import(["--from", "chatgpt", "--file", "export.zip"])

    assert error.value.code == 1


def test_core_cli_requires_chatgpt_input():
    from mnemosyne import cli

    with pytest.raises(SystemExit) as error:
        cli.cmd_import(["--from", "chatgpt"])

    assert error.value.code == 2


def test_core_cli_chatgpt_import_runs_from_command_line(tmp_path):
    result = _run_core_cli(
        [
            "import",
            "--from",
            "chatgpt",
            "--input",
            str(FIXTURE_PATH),
            "--dry-run",
        ],
        tmp_path,
    )

    assert result.returncode == 0, result.stderr
    assert "ChatGPT import: 4 imported, 0 skipped, 0 failed." in result.stdout


def test_core_cli_reports_capacity_abort_with_failure_exit_status(tmp_path):
    result = _run_core_cli(
        [
            "import",
            "--from",
            "chatgpt",
            "--file",
            str(FIXTURE_PATH),
        ],
        tmp_path,
        env_overrides={"MNEMOSYNE_WM_MAX_ITEMS": "2"},
    )

    assert result.returncode == 1
    assert "Aborting to prevent silent row loss." in result.stderr

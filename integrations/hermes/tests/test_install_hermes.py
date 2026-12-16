"""Tests for the profile-aware Mnemosyne Hermes installer."""

from __future__ import annotations

import os
import subprocess
import sys
import venv
from pathlib import Path

import pytest
import yaml
from mnemosyne_hermes import install as install_mod
from mnemosyne_hermes.install import install_plugin


def _skip_on_windows() -> None:
    if sys.platform.startswith("win32"):
        pytest.skip("POSIX symlink test")


def _source() -> Path:
    return install_mod._resolve_package_dir()


def _adoption_fixture(tmp_path):
    """Synthetic installed artifacts; PM is faked ONLY in unit tests."""
    _skip_on_windows()
    import base64
    import csv
    import hashlib

    home = tmp_path / "home"
    site = tmp_path / "prior" / "lib" / "python3.14" / "site-packages"
    python = site.parents[2] / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.symlink_to(sys.executable)
    (python.parent.parent / "pyvenv.cfg").write_text("version = 3.14.6\n")
    for name, version, package, extras in [
        ("mnemosyne-memory", "3.15.1", "mnemosyne", ["embeddings", "mcp"]),
        ("mnemosyne-hermes", "0.5.0", "mnemosyne_hermes", ["all", "mcp"]),
    ]:
        pkg = site / package
        pkg.mkdir(parents=True)
        (pkg / "__init__.py").write_text("# register_memory_provider\n")
        if package == "mnemosyne_hermes":
            (pkg / "plugin.yaml").write_text("name: hermes-mnemosyne\nprovides_tools:\n  - mnemosyne_stats\nprovides_hooks:\n  - pre_llm_call\n")
        info = site / (name.replace("-", "_") + "-" + version + ".dist-info")
        info.mkdir()
        (info / "METADATA").write_text(
            f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n"
            + "".join(f"Provides-Extra: {extra}\n" for extra in extras)
        )
        (info / "WHEEL").write_text("Wheel-Version: 1.0\n")
        with (info / "RECORD").open("w", newline="") as stream:
            writer = csv.writer(stream)
            for path in [*pkg.iterdir(), info / "METADATA", info / "WHEEL"]:
                data = path.read_bytes()
                digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")
                writer.writerow([path.relative_to(site).as_posix(), "sha256=" + digest, len(data)])
            writer.writerow([str((info / "RECORD").relative_to(site)), "", ""])
    target = home / "plugins" / "mnemosyne"
    target.parent.mkdir(parents=True)
    target.symlink_to(site / "mnemosyne_hermes")
    (home / "config.yaml").write_text("memory:\n  provider: mnemosyne\n")
    return home, python, site, target


def test_adopt_pm_pins_pair_extras_and_stable_binding(tmp_path, monkeypatch):
    home, python, site, target = _adoption_fixture(tmp_path)
    calls = []
    monkeypatch.setattr(install_mod, "_sync_adoption_pm", lambda base, candidate: calls.append(candidate))
    args = ["--hermes-home", str(home), "install", "--adopt-pm", "--python", str(python),
            "--core-extras", "embeddings,mcp", "--provider-extras", "mcp"]
    assert install_mod.main(args) == 0
    candidate = home / ".mnemosyne-pm" / "mnemosyne"
    assert calls == [candidate]
    assert target.resolve() == candidate
    manifest = yaml.safe_load((candidate / "plugin.yaml").read_text())
    assert manifest["python_dependencies"] == [
        "mnemosyne-memory[embeddings,mcp]==3.15.1", "mnemosyne-hermes[mcp]==0.5.0"]
    assert manifest["name"] == "hermes-mnemosyne"
    assert manifest["provides_tools"] == ["mnemosyne_stats"]
    assert manifest["provides_hooks"] == ["pre_llm_call"]
    assert str(site) not in (candidate / "__init__.py").read_text()
    before = target.lstat()
    assert install_mod.main(args) == 0
    assert target.lstat().st_ino == before.st_ino
    assert calls == [candidate, candidate]


def test_adopt_pm_conflict_unit_preserves_config_and_binding(tmp_path, monkeypatch):
    home, python, site, target = _adoption_fixture(tmp_path)
    config = (home / "config.yaml").read_bytes()
    original = target.readlink()
    def conflict(*args):
        raise RuntimeError("unit resolver conflict")
    monkeypatch.setattr(install_mod, "_sync_adoption_pm", conflict)
    assert install_mod.main(["--hermes-home", str(home), "install", "--adopt-pm",
        "--python", str(python), "--core-extras", "none", "--provider-extras", "none"]) == 1
    assert target.readlink() == original
    assert (home / "config.yaml").read_bytes() == config


@pytest.mark.parametrize("aliased_home", [False, True])
def test_adopt_pm_home_alias_rerun_and_plan_preserve_binding(tmp_path, monkeypatch, aliased_home):
    """Real filesystem/idempotence unit control; the PM callback is not native evidence."""
    home, python, site, target = _adoption_fixture(tmp_path)
    selected_home = home
    if aliased_home:
        selected_home = tmp_path / "home-alias"
        selected_home.symlink_to(home, target_is_directory=True)
    calls = []
    monkeypatch.setattr(install_mod, "_sync_adoption_pm", lambda base, candidate: calls.append(candidate))
    args = ["--hermes-home", str(selected_home), "install", "--adopt-pm",
            "--python", str(python), "--core-extras", "embeddings", "--provider-extras", "none"]
    config = (home / "config.yaml").read_bytes()
    assert install_mod.main(args) == 0
    candidate = selected_home / ".mnemosyne-pm/mnemosyne"
    assert target.resolve() == candidate.resolve()
    original_stat = target.lstat()
    original_binding = (original_stat.st_dev, original_stat.st_ino, target.readlink())
    payload = {p.name: p.read_bytes() for p in candidate.iterdir()}
    assert install_mod.main(args + ["--dry-run"]) == 0
    assert len(calls) == 1  # A plan never calls PM.
    assert install_mod.main(args) == 0
    assert calls == [candidate, candidate]
    current_stat = target.lstat()
    assert (current_stat.st_dev, current_stat.st_ino, target.readlink()) == original_binding
    assert {p.name: p.read_bytes() for p in candidate.iterdir()} == payload
    assert (home / "config.yaml").read_bytes() == config


def test_adopt_pm_ambiguous_failure_retains_candidate_and_committed_facts(tmp_path, monkeypatch, capsys):
    home, python, site, target = _adoption_fixture(tmp_path)
    facts = home / "new-facts.json"
    original = target.readlink()
    def commit_then_fail(base, candidate):
        facts.write_text(str(candidate))
        raise RuntimeError("connection lost after possible commit")
    monkeypatch.setattr(install_mod, "_sync_adoption_pm", commit_then_fail)
    assert install_mod.main(["--hermes-home", str(home), "install", "--adopt-pm",
        "--python", str(python), "--core-extras", "none", "--provider-extras", "none"]) == 1
    candidate = home / ".mnemosyne-pm/mnemosyne"
    assert facts.read_text() == str(candidate)
    assert (candidate / "plugin.yaml").is_file()
    assert "mnemosyne-memory==3.15.1" in (candidate / "plugin.yaml").read_text()
    assert target.readlink() == original
    error = capsys.readouterr().err
    assert "selection may have changed" in error and "candidate retained" in error


@pytest.mark.parametrize("choices", [[], ["--core-extras", "none"],
    ["--provider-extras", "none"], ["--core-extras", "unknown", "--provider-extras", "none"],
    ["--core-extras", "none", "--provider-extras", "unknown"]])
def test_adopt_pm_missing_or_unknown_extras_are_readonly_refusals(tmp_path, monkeypatch, choices):
    home, python, site, target = _adoption_fixture(tmp_path)
    def forbidden(*args):
        raise AssertionError("extras refusal cannot reach PM")
    monkeypatch.setattr(install_mod, "_sync_adoption_pm", forbidden)
    original = target.lstat()
    config = (home / "config.yaml").read_bytes()
    assert install_mod.main(["--hermes-home", str(home), "install", "--adopt-pm",
        "--python", str(python), *choices]) == 1
    assert target.lstat() == original and (home / "config.yaml").read_bytes() == config
    assert not (home / ".mnemosyne-pm").exists()


def test_adopt_pm_plan_does_not_execute_python_site_or_touch_files(tmp_path, monkeypatch):
    home, python, site, target = _adoption_fixture(tmp_path)
    trap = tmp_path / "executed"
    (site / "surprise.pth").write_text(f"import pathlib; pathlib.Path({str(trap)!r}).touch()\n")
    def forbidden(*args, **kwargs):
        raise AssertionError("read-only adoption cannot execute a subprocess")
    monkeypatch.setattr(install_mod.subprocess, "run", forbidden)
    original = target.lstat()
    original_binding = (original.st_dev, original.st_ino, target.readlink())
    before = (home / "config.yaml").read_bytes()
    assert install_mod.main(["--hermes-home", str(home), "install", "--adopt-pm", "--dry-run",
        "--python", str(python), "--core-extras", "none", "--provider-extras", "none"]) == 0
    current = target.lstat()
    assert (current.st_dev, current.st_ino, target.readlink()) == original_binding
    assert (home / "config.yaml").read_bytes() == before
    assert not (home / ".mnemosyne-pm").exists()
    assert not trap.exists()


def test_adopt_pm_generated_binding_imports_new_not_old_site(tmp_path, monkeypatch):
    home, python, old_site, target = _adoption_fixture(tmp_path)
    new_site = tmp_path / "selected-site"
    new_package = new_site / "mnemosyne_hermes"
    new_package.mkdir(parents=True)
    (new_package / "__init__.py").write_text("origin = __file__\n")
    monkeypatch.setattr(install_mod, "_sync_adoption_pm", lambda *args: None)
    assert install_mod.main(["--hermes-home", str(home), "install", "--adopt-pm",
        "--python", str(python), "--core-extras", "none", "--provider-extras", "none"]) == 0
    code = "import sys,runpy; sys.path.insert(0,sys.argv[1]); print(runpy.run_path(sys.argv[2])['origin'])"
    result = subprocess.run([sys.executable, "-I", "-S", "-B", "-c", code,
        str(new_site), str(target / "__init__.py")], capture_output=True, text=True, check=True)
    assert result.stdout.strip() == str(new_package / "__init__.py")
    assert str(old_site) not in result.stdout


def test_adopt_pm_postcommit_swap_failure_is_explicit_partial(tmp_path, monkeypatch, capsys):
    home, python, site, target = _adoption_fixture(tmp_path)
    facts = home / "facts-unit.json"
    monkeypatch.setattr(install_mod, "_sync_adoption_pm", lambda *args: facts.write_text("new selection"))
    def fail(*args):
        raise OSError("unit binding denied")
    monkeypatch.setattr(install_mod, "_replace_plugin_target_with_staged", fail)
    original = target.readlink()
    assert install_mod.main(["--hermes-home", str(home), "install", "--adopt-pm",
        "--python", str(python), "--core-extras", "none", "--provider-extras", "none"]) == 1
    assert facts.read_text() == "new selection"
    assert target.readlink() == original
    assert "PARTIAL" in capsys.readouterr().err


def test_adopt_pm_revalidates_candidate_after_commit(tmp_path, monkeypatch, capsys):
    home, python, site, target = _adoption_fixture(tmp_path)
    original = target.readlink()
    def change_candidate(base, candidate):
        (candidate / "__init__.py").write_text("# changed during PM operation\n")
    monkeypatch.setattr(install_mod, "_sync_adoption_pm", change_candidate)
    assert install_mod.main(["--hermes-home", str(home), "install", "--adopt-pm",
        "--python", str(python), "--core-extras", "none", "--provider-extras", "none"]) == 1
    assert target.readlink() == original
    assert "PARTIAL" in capsys.readouterr().err


def test_adopt_pm_refuses_direct_old_profile_binding(tmp_path):
    home, python, site, target = _adoption_fixture(tmp_path)
    link = home / "profiles" / "child" / "plugins" / "mnemosyne"
    link.parent.mkdir(parents=True)
    link.symlink_to(site / "mnemosyne_hermes")
    original = target.readlink()
    assert install_mod.main(["--hermes-home", str(home), "install", "--adopt-pm", "--dry-run",
        "--python", str(python), "--core-extras", "none", "--provider-extras", "none"]) == 1
    assert target.readlink() == original
    assert link.readlink() == site / "mnemosyne_hermes"


@pytest.mark.parametrize("change", ["modified", "foreign", "external", "direct-url"])
def test_adopt_pm_refuses_unproven_or_external_target(tmp_path, change):
    home, python, site, target = _adoption_fixture(tmp_path)
    if change == "modified":
        (site / "mnemosyne_hermes" / "__init__.py").write_text("# modified register_memory_provider\n")
    elif change == "foreign":
        target.unlink()
        foreign = tmp_path / "foreign"
        foreign.mkdir()
        (foreign / "__init__.py").write_text("# MnemosyneMemoryProvider register_memory_provider\n")
        (foreign / "plugin.yaml").write_text("name: hermes-mnemosyne\n")
        target.symlink_to(foreign)
    elif change == "external":
        target.unlink()
        target.mkdir()
        (target / "mnemosyne-wrapper.json").write_text('{"schema_version":1,"package":"mnemosyne_hermes"}')
        (target / "__init__.py").write_text("# register_memory_provider\n")
    else:
        (site / "mnemosyne_hermes-0.5.0.dist-info" / "direct_url.json").write_text('{}')
    before = target.readlink() if target.is_symlink() else (target / "__init__.py").read_bytes()
    assert install_mod.main(["--hermes-home", str(home), "install", "--adopt-pm", "--force",
        "--python", str(python), "--core-extras", "none", "--provider-extras", "none"]) == 1
    assert (target.readlink() if target.is_symlink() else (target / "__init__.py").read_bytes()) == before


def _isolate_hermes_python_sources(tmp_path, monkeypatch):
    """Patch fallback interpreter sources so tests only see the mocked hermes launcher."""
    monkeypatch.setattr(install_mod, "hermes_home", lambda: tmp_path / "no_hermes_home")
    monkeypatch.setattr(install_mod.sys, "prefix", install_mod.sys.base_prefix)
    monkeypatch.delenv("VIRTUAL_ENV", raising=False)


def _mark_as_venv(bin_dir):
    """Give a fixture's ``bin/`` the ``pyvenv.cfg`` that makes it a real venv.

    Discovery accepts an interpreter beside the launcher only once the directory
    is shown to be a virtual environment, so a fixture modelling a pip/pipx
    install needs the marker a real one always has. Without it the layout is
    indistinguishable from ``~/.local/bin``, which holds a launcher and an
    unrelated ``python`` and is exactly the #618 failure.
    """
    (bin_dir.parent / "pyvenv.cfg").write_text(
        "home = /usr/bin\ninclude-system-site-packages = false\n", encoding="utf-8"
    )


def _make_profile(hermes_home, name, provider):
    profile = hermes_home / "profiles" / name
    profile.mkdir(parents=True)
    (profile / "config.yaml").write_text(
        f"memory:\n  provider: {provider}\n", encoding="utf-8"
    )
    return profile


def test_find_hermes_python_follows_wrapper_script_to_real_venv(tmp_path, monkeypatch):
    """A PATH shim that execs the real Hermes binary must not pick a stray python beside the shim."""
    # Real Hermes venv layout.
    real_venv = tmp_path / "hermes-agent" / "venv"
    real_bin = real_venv / "bin"
    real_bin.mkdir(parents=True)
    real_hermes = real_bin / "hermes"
    real_hermes.write_text("#!/bin/sh\n", encoding="utf-8")
    real_hermes.chmod(0o755)
    real_python = real_bin / "python"
    real_python.write_text("#!/bin/sh\n", encoding="utf-8")
    real_python.chmod(0o755)
    _mark_as_venv(real_bin)

    # PATH shim in ~/.local/bin that execs the real Hermes binary.
    shim_dir = tmp_path / ".local" / "bin"
    shim_dir.mkdir(parents=True)
    shim = shim_dir / "hermes"
    shim.write_text(
        f'#!/usr/bin/env bash\nexec "{real_hermes}" "$@"\n',
        encoding="utf-8",
    )
    shim.chmod(0o755)

    # A decoy python next to the shim: this is the bug case.
    decoy_python = shim_dir / "python"
    decoy_python.write_text("#!/bin/sh\n", encoding="utf-8")
    decoy_python.chmod(0o755)

    monkeypatch.setattr(install_mod.shutil, "which", lambda _bin: str(shim))
    found = install_mod._find_hermes_python()
    assert found == real_python


def test_resolve_hermes_bin_returns_direct_executable_for_plain_entrypoint(
    tmp_path, monkeypatch
):
    _skip_on_windows()

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    hermes = bin_dir / "hermes"
    hermes.write_text("#!/usr/bin/env python3\nimport hermes.cli\n", encoding="utf-8")
    hermes.chmod(0o755)
    python = bin_dir / "python"
    python.write_text("#!/bin/sh\n", encoding="utf-8")
    python.chmod(0o755)
    _mark_as_venv(bin_dir)

    _isolate_hermes_python_sources(tmp_path, monkeypatch)
    monkeypatch.setattr(install_mod.shutil, "which", lambda _bin: str(hermes))

    assert install_mod._resolve_hermes_bin(str(hermes)) == hermes
    assert install_mod._find_hermes_python() == python


def test_resolve_hermes_bin_follows_symlink_to_wrapper_script_to_real_venv(
    tmp_path, monkeypatch
):
    _skip_on_windows()

    real_venv = tmp_path / "hermes-agent" / "venv"
    real_bin = real_venv / "bin"
    real_bin.mkdir(parents=True)
    real_hermes = real_bin / "hermes"
    real_hermes.write_text("#!/bin/sh\n", encoding="utf-8")
    real_hermes.chmod(0o755)
    real_python = real_bin / "python"
    real_python.write_text("#!/bin/sh\n", encoding="utf-8")
    real_python.chmod(0o755)
    _mark_as_venv(real_bin)

    shim_dir = tmp_path / ".local" / "bin"
    shim_dir.mkdir(parents=True)
    shim = shim_dir / "hermes"
    shim.write_text(
        f'#!/usr/bin/env bash\nexec "{real_hermes}" "$@"\n',
        encoding="utf-8",
    )
    shim.chmod(0o755)

    launcher = tmp_path / "hermes"
    launcher.symlink_to(shim)

    _isolate_hermes_python_sources(tmp_path, monkeypatch)
    monkeypatch.setattr(install_mod.shutil, "which", lambda _bin: str(launcher))

    assert install_mod._resolve_hermes_bin(str(launcher)) == real_hermes
    assert install_mod._find_hermes_python() == real_python


def test_resolve_hermes_bin_resolves_relative_exec_target(tmp_path, monkeypatch):
    _skip_on_windows()

    real_bin = tmp_path / "bin"
    real_bin.mkdir(parents=True)
    real_hermes = real_bin / "hermes"
    real_hermes.write_text("#!/bin/sh\n", encoding="utf-8")
    real_hermes.chmod(0o755)
    real_python = real_bin / "python"
    real_python.write_text("#!/bin/sh\n", encoding="utf-8")
    real_python.chmod(0o755)
    _mark_as_venv(real_bin)

    shim = tmp_path / "hermes"
    shim.write_text(
        '#!/usr/bin/env bash\nexec "./bin/hermes" "$@"\n',
        encoding="utf-8",
    )
    shim.chmod(0o755)

    _isolate_hermes_python_sources(tmp_path, monkeypatch)
    monkeypatch.setattr(install_mod.shutil, "which", lambda _bin: str(shim))

    assert install_mod._resolve_hermes_bin(str(shim)) == real_hermes
    assert install_mod._find_hermes_python() == real_python


def test_resolve_hermes_bin_resolves_bare_exec_target_via_path(tmp_path, monkeypatch):
    _skip_on_windows()

    real_bin = tmp_path / "real" / "bin"
    real_bin.mkdir(parents=True)
    real_hermes = real_bin / "hermes"
    real_hermes.write_text("#!/bin/sh\n", encoding="utf-8")
    real_hermes.chmod(0o755)

    shim_dir = tmp_path / "shim"
    shim_dir.mkdir(parents=True)
    shim = shim_dir / "hermes-launcher"
    shim.write_text(
        '#!/usr/bin/env bash\nexec hermes "$@"\n',
        encoding="utf-8",
    )
    shim.chmod(0o755)

    # Decoy executable next to the wrapper. A bare command name must NOT be
    # resolved relative to the wrapper directory; it should use PATH.
    decoy = shim_dir / "hermes"
    decoy.write_text("#!/bin/sh\n", encoding="utf-8")
    decoy.chmod(0o755)

    _isolate_hermes_python_sources(tmp_path, monkeypatch)
    # Place the real hermes earlier on PATH so the bare exec target resolves to it.
    monkeypatch.setenv("PATH", str(real_bin), prepend=":")

    result = install_mod._resolve_hermes_bin(str(shim))
    assert result == real_hermes
    assert result != decoy


def test_resolve_hermes_bin_returns_none_for_broken_symlink(tmp_path, monkeypatch):
    _skip_on_windows()

    shim = tmp_path / "hermes"
    shim.symlink_to(tmp_path / "missing" / "hermes")

    _isolate_hermes_python_sources(tmp_path, monkeypatch)
    monkeypatch.setattr(install_mod.shutil, "which", lambda _bin: str(shim))

    assert install_mod._resolve_hermes_bin(str(shim)) is None
    assert install_mod._find_hermes_python() is None


def test_resolve_hermes_bin_returns_none_for_non_executable_symlink_target(
    tmp_path, monkeypatch
):
    _skip_on_windows()

    real = tmp_path / "real_hermes"
    real.write_text("#!/bin/sh\n", encoding="utf-8")
    real.chmod(0o644)

    shim = tmp_path / "hermes"
    shim.symlink_to(real)

    _isolate_hermes_python_sources(tmp_path, monkeypatch)
    monkeypatch.setattr(install_mod.shutil, "which", lambda _bin: str(shim))

    assert install_mod._resolve_hermes_bin(str(shim)) is None
    assert install_mod._find_hermes_python() is None


def test_resolve_hermes_bin_returns_none_for_symlink_loop(tmp_path, monkeypatch):
    _skip_on_windows()

    a = tmp_path / "hermes_a"
    b = tmp_path / "hermes_b"
    a.symlink_to(b)
    b.symlink_to(a)

    _isolate_hermes_python_sources(tmp_path, monkeypatch)
    monkeypatch.setattr(install_mod.shutil, "which", lambda _bin: str(a))
    assert install_mod._resolve_hermes_bin(str(a)) is None


def test_resolve_hermes_bin_returns_none_for_wrapper_loop(tmp_path, monkeypatch):
    _skip_on_windows()

    shim = tmp_path / "hermes"
    shim.write_text(
        f'#!/usr/bin/env bash\nexec "{shim}" "$@"\n',
        encoding="utf-8",
    )
    shim.chmod(0o755)

    _isolate_hermes_python_sources(tmp_path, monkeypatch)
    monkeypatch.setattr(install_mod.shutil, "which", lambda _bin: str(shim))

    assert install_mod._resolve_hermes_bin(str(shim)) is None


def test_resolve_hermes_bin_ignores_cwd_decoy_for_dot_slash_target(
    tmp_path, monkeypatch
):
    """`exec ./hermes-real` must resolve beside the wrapper, not a CWD decoy."""
    _skip_on_windows()

    real_bin = tmp_path / "bin"
    real_bin.mkdir(parents=True)
    shim = real_bin / "hermes"
    shim.write_text(
        '#!/usr/bin/env bash\nexec ./hermes-real "$@"\n',
        encoding="utf-8",
    )
    shim.chmod(0o755)
    real_hermes = real_bin / "hermes-real"
    real_hermes.write_text("#!/bin/sh\n", encoding="utf-8")
    real_hermes.chmod(0o755)
    real_python = real_bin / "python"
    real_python.write_text("#!/bin/sh\n", encoding="utf-8")
    real_python.chmod(0o755)
    _mark_as_venv(real_bin)

    # A same-named decoy in the process working directory must not win.
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    decoy_hermes = cwd / "hermes-real"
    decoy_hermes.write_text("#!/bin/sh\n", encoding="utf-8")
    decoy_hermes.chmod(0o755)
    decoy_python = cwd / "python"
    decoy_python.write_text("#!/bin/sh\n", encoding="utf-8")
    decoy_python.chmod(0o755)
    monkeypatch.chdir(cwd)

    _isolate_hermes_python_sources(tmp_path, monkeypatch)
    monkeypatch.setattr(install_mod.shutil, "which", lambda _bin: str(shim))

    assert install_mod._resolve_hermes_bin(str(shim)) == real_hermes
    assert install_mod._find_hermes_python() == real_python


def test_resolve_hermes_bin_follows_env_prefix_exec_target(tmp_path, monkeypatch):
    """`exec env FOO=bar /real/hermes` must resolve to the real binary, not env."""
    _skip_on_windows()

    real_bin = tmp_path / "real" / "bin"
    real_bin.mkdir(parents=True)
    real_hermes = real_bin / "hermes"
    real_hermes.write_text("#!/bin/sh\n", encoding="utf-8")
    real_hermes.chmod(0o755)
    real_python = real_bin / "python"
    real_python.write_text("#!/bin/sh\n", encoding="utf-8")
    real_python.chmod(0o755)
    _mark_as_venv(real_bin)

    shim_dir = tmp_path / "shim"
    shim_dir.mkdir()
    shim = shim_dir / "hermes"
    shim.write_text(
        f'#!/usr/bin/env bash\nexec env FOO=bar "{real_hermes}" "$@"\n',
        encoding="utf-8",
    )
    shim.chmod(0o755)
    # Decoy python beside the wrapper: proves we did not stop at the wrapper.
    decoy_python = shim_dir / "python"
    decoy_python.write_text("#!/bin/sh\n", encoding="utf-8")
    decoy_python.chmod(0o755)

    _isolate_hermes_python_sources(tmp_path, monkeypatch)
    monkeypatch.setattr(install_mod.shutil, "which", lambda _bin: str(shim))

    assert install_mod._resolve_hermes_bin(str(shim)) == real_hermes
    assert install_mod._find_hermes_python() == real_python


def test_resolve_hermes_bin_follows_pre_exec_assignment_target(tmp_path, monkeypatch):
    """`FOO=bar exec /real/hermes` must resolve to the real binary."""
    _skip_on_windows()

    real_bin = tmp_path / "real" / "bin"
    real_bin.mkdir(parents=True)
    real_hermes = real_bin / "hermes"
    real_hermes.write_text("#!/bin/sh\n", encoding="utf-8")
    real_hermes.chmod(0o755)
    real_python = real_bin / "python"
    real_python.write_text("#!/bin/sh\n", encoding="utf-8")
    real_python.chmod(0o755)
    _mark_as_venv(real_bin)

    shim_dir = tmp_path / "shim"
    shim_dir.mkdir()
    shim = shim_dir / "hermes"
    shim.write_text(
        f'#!/usr/bin/env bash\nFOO=bar exec "{real_hermes}" "$@"\n',
        encoding="utf-8",
    )
    shim.chmod(0o755)
    decoy_python = shim_dir / "python"
    decoy_python.write_text("#!/bin/sh\n", encoding="utf-8")
    decoy_python.chmod(0o755)

    _isolate_hermes_python_sources(tmp_path, monkeypatch)
    monkeypatch.setattr(install_mod.shutil, "which", lambda _bin: str(shim))

    assert install_mod._resolve_hermes_bin(str(shim)) == real_hermes
    assert install_mod._find_hermes_python() == real_python


def test_resolve_hermes_bin_rejects_unsupported_env_option(tmp_path, monkeypatch):
    """`exec env -u FOO ...` takes an argument we will not parse, so it is unresolved."""
    _skip_on_windows()

    real_bin = tmp_path / "real" / "bin"
    real_bin.mkdir(parents=True)
    real_hermes = real_bin / "hermes"
    real_hermes.write_text("#!/bin/sh\n", encoding="utf-8")
    real_hermes.chmod(0o755)

    shim_dir = tmp_path / "shim"
    shim_dir.mkdir()
    shim = shim_dir / "hermes"
    shim.write_text(
        f'#!/usr/bin/env bash\nexec env -u FOO "{real_hermes}" "$@"\n',
        encoding="utf-8",
    )
    shim.chmod(0o755)
    # A decoy python beside the wrapper must NOT be selected via a fallback.
    decoy_python = shim_dir / "python"
    decoy_python.write_text("#!/bin/sh\n", encoding="utf-8")
    decoy_python.chmod(0o755)

    _isolate_hermes_python_sources(tmp_path, monkeypatch)
    monkeypatch.setattr(install_mod.shutil, "which", lambda _bin: str(shim))

    assert install_mod._resolve_hermes_bin(str(shim)) is None
    assert install_mod._find_hermes_python() is None


def test_default_install_links_single_home(tmp_path):
    _skip_on_windows()
    source_manifest = _source() / "plugin.yaml"
    source_manifest_before = source_manifest.read_bytes()

    target = install_plugin(hermes_home_path=tmp_path)

    assert target == tmp_path / "plugins" / "mnemosyne"
    assert target.is_symlink()
    assert target.resolve() == _source().resolve()
    assert "python_runtime" not in yaml.safe_load(
        (target / "plugin.yaml").read_text(encoding="utf-8")
    )
    assert source_manifest.read_bytes() == source_manifest_before
    assert install_mod._iter_mnemosyne_profiles(tmp_path) == []


def test_only_opted_in_profile_gets_link(tmp_path):
    _skip_on_windows()
    profile_a = _make_profile(tmp_path, "alice", "mnemosyne")
    profile_b = _make_profile(tmp_path, "bob", "honcho")

    install_plugin(hermes_home_path=tmp_path)

    link_a = profile_a / "plugins" / "mnemosyne"
    assert link_a.is_symlink() and link_a.resolve() == _source().resolve()
    assert not (profile_b / "plugins" / "mnemosyne").exists()


def test_wrapper_install_root_only_does_not_link_opted_in_child_profile(tmp_path):
    _skip_on_windows()
    child = _make_profile(tmp_path, "child", "mnemosyne")

    target = install_plugin(
        hermes_home_path=tmp_path,
        mode="wrapper",
        python=sys.executable,
        link_profiles=False,
    )

    assert target == tmp_path / "plugins" / "mnemosyne"
    assert target.is_dir() and not target.is_symlink()
    assert not (child / "plugins" / "mnemosyne").exists()


@pytest.mark.parametrize(
    ("initial_mode", "root_only_mode"),
    [
        ("symlink", "symlink"),
        ("wrapper", "wrapper"),
        ("symlink", "wrapper"),
        ("wrapper", "symlink"),
    ],
)
def test_root_only_transition_removes_only_recognized_profile_links(
    tmp_path, initial_mode, root_only_mode
):
    _skip_on_windows()
    child = _make_profile(tmp_path, "child", "mnemosyne")
    foreign_profile = _make_profile(tmp_path, "foreign", "mnemosyne")
    directory_profile = _make_profile(tmp_path, "directory", "mnemosyne")
    initial_kwargs = {"hermes_home_path": tmp_path, "mode": initial_mode}
    if initial_mode == "wrapper":
        initial_kwargs["python"] = sys.executable
    install_plugin(**initial_kwargs)

    child_link = child / "plugins" / "mnemosyne"
    foreign_link = foreign_profile / "plugins" / "mnemosyne"
    foreign_target = tmp_path / "foreign-provider"
    foreign_target.mkdir()
    foreign_link.unlink()
    os.symlink(str(foreign_target), str(foreign_link))
    directory_target = directory_profile / "plugins" / "mnemosyne"
    directory_target.unlink()
    directory_target.mkdir()
    marker = directory_target / "foreign.txt"
    marker.write_text("keep", encoding="utf-8")

    root_only_kwargs = {
        "hermes_home_path": tmp_path,
        "mode": root_only_mode,
        "force": True,
        "link_profiles": False,
    }
    if root_only_mode == "wrapper":
        root_only_kwargs["python"] = sys.executable
    elif initial_mode == "wrapper":
        root_only_kwargs["migrate_wrapper_to_symlink"] = True
    install_plugin(**root_only_kwargs)

    assert not child_link.is_symlink() and not child_link.exists()
    assert foreign_link.is_symlink()
    assert foreign_link.resolve() == foreign_target.resolve()
    assert directory_target.is_dir()
    assert marker.read_text(encoding="utf-8") == "keep"


def test_cli_forced_symlink_switch_preserves_custom_child_profile(tmp_path):
    _skip_on_windows()
    root = tmp_path / "plugins" / "mnemosyne"
    previous_package = tmp_path / "previous-package"
    previous_package.mkdir()
    root.parent.mkdir()
    root.symlink_to(previous_package, target_is_directory=True)

    custom_profile = _make_profile(tmp_path, "custom", "mnemosyne")
    custom_target = custom_profile / "plugins" / "mnemosyne"
    custom_target.mkdir(parents=True)
    custom_file = custom_target / "custom.py"
    custom_file.write_bytes(b"# local profile customization\n")

    shared_profile = _make_profile(tmp_path, "shared", "mnemosyne")
    shared_link = shared_profile / "plugins" / "mnemosyne"
    shared_link.parent.mkdir()
    shared_link.symlink_to(_source(), target_is_directory=True)

    args = [
        "--hermes-home", str(tmp_path), "install", "--mode", "symlink",
        "--python", sys.executable, "--force", "--no-profile-links",
    ]
    assert install_mod.main(args) == 0

    assert root.is_symlink() and root.resolve() == _source().resolve()
    assert custom_target.is_dir() and not custom_target.is_symlink()
    assert custom_file.read_bytes() == b"# local profile customization\n"
    assert not shared_link.exists() and not shared_link.is_symlink()


def test_root_only_cleanup_preserves_link_repointed_after_snapshot(tmp_path, monkeypatch):
    _skip_on_windows()
    child = _make_profile(tmp_path, "child", "mnemosyne")
    install_plugin(hermes_home_path=tmp_path, mode="wrapper", python=sys.executable)
    child_link = child / "plugins" / "mnemosyne"
    foreign_target = tmp_path / "foreign-provider"
    foreign_target.mkdir()
    original_swap = install_mod._replace_plugin_target_with_staged

    def swap_then_repoint(target, staged):
        original_swap(target, staged)
        child_link.unlink()
        child_link.symlink_to(foreign_target, target_is_directory=True)

    monkeypatch.setattr(install_mod, "_replace_plugin_target_with_staged", swap_then_repoint)

    install_plugin(
        hermes_home_path=tmp_path,
        force=True,
        mode="wrapper",
        python=sys.executable,
        link_profiles=False,
    )

    assert child_link.is_symlink()
    assert child_link.resolve() == foreign_target.resolve()


def test_root_only_transition_preserves_compatible_foreign_provider_link(tmp_path):
    _skip_on_windows()
    child = _make_profile(tmp_path, "child", "mnemosyne")
    foreign_provider = tmp_path / "foreign-provider"
    foreign_provider.mkdir()
    (foreign_provider / "__init__.py").write_text(
        "class MnemosyneMemoryProvider:\n    pass\n",
        encoding="utf-8",
    )
    (foreign_provider / "plugin.yaml").write_text(
        "name: hermes-mnemosyne\n",
        encoding="utf-8",
    )
    root_link = tmp_path / "plugins" / "mnemosyne"
    root_link.parent.mkdir(parents=True)
    root_link.symlink_to(foreign_provider, target_is_directory=True)
    child_link = child / "plugins" / "mnemosyne"
    child_link.parent.mkdir(parents=True)
    child_link.symlink_to(foreign_provider, target_is_directory=True)

    install_plugin(
        hermes_home_path=tmp_path,
        force=True,
        link_profiles=False,
    )

    assert child_link.is_symlink()
    assert child_link.resolve() == foreign_provider.resolve()


def test_root_only_cleanup_rename_failure_restores_preference(tmp_path, monkeypatch):
    _skip_on_windows()
    child = _make_profile(tmp_path, "child", "mnemosyne")
    install_plugin(hermes_home_path=tmp_path)
    child_link = child / "plugins" / "mnemosyne"
    preference = install_mod._profile_links_preference_path(tmp_path)
    original_replace = Path.replace

    def deny_profile_quarantine(self, target):
        if self == child_link:
            raise PermissionError("profile quarantine denied")
        return original_replace(self, target)

    monkeypatch.setattr(Path, "replace", deny_profile_quarantine)

    with pytest.raises(PermissionError, match="profile quarantine denied"):
        install_plugin(
            hermes_home_path=tmp_path,
            force=True,
            link_profiles=False,
        )

    assert child_link.is_symlink()
    assert install_mod.profile_links_enabled(hermes_home_path=tmp_path) is True
    assert preference.read_text(encoding="utf-8") == '{"link_profiles": true}\n'


def test_root_only_cleanup_failure_restores_effective_legacy_preference(
    tmp_path, monkeypatch
):
    _skip_on_windows()
    child = _make_profile(tmp_path, "child", "mnemosyne")
    install_plugin(hermes_home_path=tmp_path)
    child_link = child / "plugins" / "mnemosyne"
    preference = install_mod._profile_links_preference_path(tmp_path)
    preference.unlink()
    assert install_mod.profile_links_enabled(hermes_home_path=tmp_path) is True
    original_replace = Path.replace

    def deny_profile_quarantine(self, target):
        if self == child_link:
            raise PermissionError("profile quarantine denied")
        return original_replace(self, target)

    monkeypatch.setattr(Path, "replace", deny_profile_quarantine)

    with pytest.raises(PermissionError, match="profile quarantine denied"):
        install_plugin(
            hermes_home_path=tmp_path,
            mode="wrapper",
            python=sys.executable,
            force=True,
            link_profiles=False,
        )

    assert child_link.is_symlink()
    assert install_mod.profile_links_enabled(hermes_home_path=tmp_path) is True
    assert preference.read_text(encoding="utf-8") == '{"link_profiles": true}\n'


def test_root_only_cleanup_failure_remains_primary_when_preference_rollback_fails(
    tmp_path, monkeypatch, capsys
):
    _skip_on_windows()
    child = _make_profile(tmp_path, "child", "mnemosyne")
    install_plugin(hermes_home_path=tmp_path)
    child_link = child / "plugins" / "mnemosyne"
    original_replace = Path.replace

    def deny_profile_quarantine(self, target):
        if self == child_link:
            raise PermissionError("profile quarantine denied")
        return original_replace(self, target)

    def fail_preference_rollback(*args, **kwargs):
        raise OSError("preference rollback denied")

    monkeypatch.setattr(Path, "replace", deny_profile_quarantine)
    monkeypatch.setattr(
        install_mod,
        "_restore_profile_links_preference",
        fail_preference_rollback,
    )

    with pytest.raises(PermissionError, match="profile quarantine denied"):
        install_plugin(
            hermes_home_path=tmp_path,
            force=True,
            link_profiles=False,
        )

    assert child_link.is_symlink()
    assert "Profile-link preference rollback failed" in capsys.readouterr().err


def test_profile_link_snapshot_rejects_repoint_during_classification(tmp_path, monkeypatch):
    _skip_on_windows()
    child = _make_profile(tmp_path, "child", "mnemosyne")
    target = install_plugin(hermes_home_path=tmp_path)
    child_link = child / "plugins" / "mnemosyne"
    foreign_target = tmp_path / "foreign-provider"
    foreign_target.mkdir()
    original_resolve = Path.resolve
    repointed = False

    def resolve_then_repoint(self, *args, **kwargs):
        nonlocal repointed
        resolved = original_resolve(self, *args, **kwargs)
        if self == child_link and not repointed:
            repointed = True
            child_link.unlink()
            child_link.symlink_to(foreign_target, target_is_directory=True)
        return resolved

    monkeypatch.setattr(Path, "resolve", resolve_then_repoint)

    snapshots = install_mod._recognized_profile_links(
        hermes_home_path=tmp_path,
        recognized_targets=(target,),
    )

    assert snapshots == []
    assert child_link.is_symlink()
    assert child_link.resolve() == foreign_target.resolve()


def test_profile_link_cleanup_restores_repointed_quarantined_link(tmp_path, monkeypatch):
    _skip_on_windows()
    child = _make_profile(tmp_path, "child", "mnemosyne")
    target = install_plugin(hermes_home_path=tmp_path)
    child_link = child / "plugins" / "mnemosyne"
    snapshots = install_mod._recognized_profile_links(
        hermes_home_path=tmp_path,
        recognized_targets=(target,),
    )
    foreign_target = tmp_path / "foreign-provider"
    foreign_target.mkdir()
    original_replace = Path.replace
    repointed = False

    def repoint_before_quarantine(self, destination):
        nonlocal repointed
        if self == child_link and not repointed:
            repointed = True
            child_link.unlink()
            child_link.symlink_to(foreign_target, target_is_directory=True)
        return original_replace(self, destination)

    monkeypatch.setattr(Path, "replace", repoint_before_quarantine)

    install_mod._unlink_profile_links(snapshots)

    assert child_link.is_symlink()
    assert child_link.resolve() == foreign_target.resolve()


def test_profile_link_cleanup_restores_directory_replacing_snapshot(tmp_path, monkeypatch):
    _skip_on_windows()
    child = _make_profile(tmp_path, "child", "mnemosyne")
    target = install_plugin(hermes_home_path=tmp_path)
    child_link = child / "plugins" / "mnemosyne"
    snapshots = install_mod._recognized_profile_links(
        hermes_home_path=tmp_path,
        recognized_targets=(target,),
    )
    original_replace = Path.replace
    replaced = False

    def replace_with_directory_before_quarantine(self, destination):
        nonlocal replaced
        if self == child_link and not replaced:
            replaced = True
            child_link.unlink()
            child_link.mkdir()
            (child_link / "keep.txt").write_text("keep", encoding="utf-8")
        return original_replace(self, destination)

    monkeypatch.setattr(Path, "replace", replace_with_directory_before_quarantine)

    install_mod._unlink_profile_links(snapshots)

    assert child_link.is_dir() and not child_link.is_symlink()
    assert (child_link / "keep.txt").read_text(encoding="utf-8") == "keep"


def test_root_only_transition_keeps_links_to_foreign_hermes_provider(tmp_path):
    _skip_on_windows()
    child = _make_profile(tmp_path, "child", "mnemosyne")
    foreign_provider = tmp_path / "foreign-provider"
    foreign_provider.mkdir()
    (foreign_provider / "__init__.py").write_text(
        "# Compatibility note: MnemosyneMemoryProvider is not defined here.\n"
        "def register_memory_provider():\n    return None\n",
        encoding="utf-8",
    )
    (foreign_provider / "plugin.yaml").write_text(
        "name: foreign-memory-provider\n",
        encoding="utf-8",
    )
    root_link = tmp_path / "plugins" / "mnemosyne"
    root_link.parent.mkdir(parents=True)
    os.symlink(str(foreign_provider), str(root_link))
    child_link = child / "plugins" / "mnemosyne"
    child_link.parent.mkdir(parents=True)
    os.symlink(str(root_link), str(child_link))
    original_child_target = child_link.readlink()

    install_plugin(
        hermes_home_path=tmp_path,
        force=True,
        link_profiles=False,
    )

    assert child_link.is_symlink()
    assert child_link.readlink() == original_child_target


def test_root_only_transition_removes_legacy_wrapper_profile_link(tmp_path):
    _skip_on_windows()
    child = _make_profile(tmp_path, "child", "mnemosyne")
    legacy_site = tmp_path / "legacy-site-packages"
    legacy_package = legacy_site / "mnemosyne_hermes"
    legacy_package.mkdir(parents=True)
    root_plugin = tmp_path / "plugins" / "mnemosyne"
    root_plugin.mkdir(parents=True)
    (root_plugin / "__init__.py").write_text(
        f"_PYTHON = {sys.executable!r}\n"
        f"_SITE = {str(legacy_site)!r}\n"
        "from mnemosyne_hermes import *  # noqa: F401,F403,E402\n",
        encoding="utf-8",
    )
    (root_plugin / "plugin.yaml").write_text(
        "name: hermes-mnemosyne\n",
        encoding="utf-8",
    )
    child_link = child / "plugins" / "mnemosyne"
    child_link.parent.mkdir(parents=True)
    os.symlink(str(legacy_package), str(child_link))

    install_plugin(
        hermes_home_path=tmp_path,
        force=True,
        link_profiles=False,
        migrate_wrapper_to_symlink=True,
    )

    assert not child_link.is_symlink() and not child_link.exists()


def test_profile_links_preference_preserves_default_when_profiles_are_added_later(tmp_path):
    _skip_on_windows()

    install_plugin(hermes_home_path=tmp_path)
    _make_profile(tmp_path, "child", "mnemosyne")

    assert install_mod.profile_links_enabled(hermes_home_path=tmp_path) is True


def test_profile_links_enabled_is_false_for_root_only_install(tmp_path):
    _skip_on_windows()
    _make_profile(tmp_path, "child", "mnemosyne")

    install_plugin(hermes_home_path=tmp_path, link_profiles=False)

    assert install_mod.profile_links_enabled(hermes_home_path=tmp_path) is False


def test_rerun_is_idempotent(tmp_path):
    _skip_on_windows()
    profile_a = _make_profile(tmp_path, "alice", "mnemosyne")

    install_plugin(hermes_home_path=tmp_path)
    link_a = profile_a / "plugins" / "mnemosyne"
    first = link_a.readlink()

    # Second profile pass leaves the existing good link untouched.
    install_mod._link_all_profiles(_source(), hermes_home_path=tmp_path)
    assert link_a.is_symlink()
    assert link_a.readlink() == first
    assert link_a.resolve() == _source().resolve()


def test_missing_profiles_dir_is_noop(tmp_path):
    _skip_on_windows()

    assert install_mod._iter_mnemosyne_profiles(tmp_path) == []
    target = install_plugin(hermes_home_path=tmp_path)  # must not raise
    assert target.is_symlink()


def test_profile_without_config_is_skipped(tmp_path):
    _skip_on_windows()
    (tmp_path / "profiles" / "stray").mkdir(parents=True)  # no config.yaml

    assert install_mod._iter_mnemosyne_profiles(tmp_path) == []


def test_uninstall_removes_profile_links(tmp_path):
    _skip_on_windows()
    profile_a = _make_profile(tmp_path, "alice", "mnemosyne")

    install_plugin(hermes_home_path=tmp_path)
    link_a = profile_a / "plugins" / "mnemosyne"
    assert link_a.is_symlink()

    install_mod.uninstall_plugin(hermes_home_path=tmp_path)

    assert not link_a.is_symlink() and not link_a.exists()


def test_wrapper_profile_links_point_to_base_wrapper_and_uninstall_leaves_foreign_link(tmp_path):
    _skip_on_windows()
    profile_a = _make_profile(tmp_path, "alice", "mnemosyne")
    profile_b = _make_profile(tmp_path, "bob", "mnemosyne")
    foreign = tmp_path / "other_provider"
    foreign.mkdir()
    foreign_link = profile_b / "plugins" / "mnemosyne"
    foreign_link.parent.mkdir(parents=True)
    os.symlink(str(foreign), str(foreign_link))

    base_wrapper = install_plugin(
        hermes_home_path=tmp_path,
        mode="wrapper",
        python=sys.executable,
    )
    wrapper_link = profile_a / "plugins" / "mnemosyne"

    assert wrapper_link.is_symlink()
    assert wrapper_link.resolve() == base_wrapper.resolve()
    assert foreign_link.resolve() == foreign.resolve()

    install_mod.uninstall_plugin(hermes_home_path=tmp_path)

    assert not wrapper_link.is_symlink() and not wrapper_link.exists()
    assert foreign_link.is_symlink()
    assert foreign_link.resolve() == foreign.resolve()


def test_force_symlink_install_refuses_to_replace_wrapper_without_migration_flag(tmp_path):
    _skip_on_windows()
    profile = _make_profile(tmp_path, "alice", "mnemosyne")
    target = install_plugin(hermes_home_path=tmp_path, mode="wrapper", python=sys.executable)
    profile_link = profile / "plugins" / "mnemosyne"
    original_init = (target / "__init__.py").read_bytes()

    with pytest.raises(RuntimeError, match="migrate-wrapper-to-symlink"):
        install_plugin(hermes_home_path=tmp_path, force=True)

    assert target.is_dir() and not target.is_symlink()
    assert (target / "__init__.py").read_bytes() == original_init
    assert profile_link.is_symlink()
    assert profile_link.resolve() == target.resolve()


def test_explicit_force_migration_replaces_wrapper_with_symlink_and_warns(tmp_path, capsys):
    _skip_on_windows()
    profile = _make_profile(tmp_path, "alice", "mnemosyne")
    target = install_plugin(hermes_home_path=tmp_path, mode="wrapper", python=sys.executable)

    migrated = install_plugin(
        hermes_home_path=tmp_path,
        force=True,
        migrate_wrapper_to_symlink=True,
    )

    assert migrated == target
    assert target.is_symlink()
    assert target.resolve() == Path(_source()).resolve()
    assert (profile / "plugins" / "mnemosyne").resolve() == Path(_source()).resolve()
    assert "Migrating existing Mnemosyne wrapper to a symlink" in capsys.readouterr().out


@pytest.mark.parametrize("failure", ("missing_python", "unavailable_package"))
def test_forced_wrapper_refresh_preflights_before_preserving_existing_wrapper_links(
    tmp_path, failure
):
    _skip_on_windows()
    selected = _make_profile(tmp_path, "alice", "mnemosyne")
    unselected = _make_profile(tmp_path, "bob", "honcho")
    foreign = tmp_path / "foreign-provider"
    foreign.mkdir()
    foreign_link = unselected / "plugins" / "mnemosyne"
    foreign_link.parent.mkdir(parents=True)
    os.symlink(str(foreign), str(foreign_link))
    target = install_plugin(hermes_home_path=tmp_path, mode="wrapper", python=sys.executable)
    selected_link = selected / "plugins" / "mnemosyne"
    original_init = (target / "__init__.py").read_bytes()

    if failure == "missing_python":
        with pytest.raises(FileNotFoundError, match="Python interpreter not found"):
            install_plugin(
                hermes_home_path=tmp_path,
                force=True,
                mode="wrapper",
                python=tmp_path / "missing-python",
            )
    else:
        environment = tmp_path / "unavailable-environment"
        venv.EnvBuilder(with_pip=False).create(environment)
        with pytest.raises(RuntimeError, match="Selected Python environment cannot import"):
            install_plugin(
                hermes_home_path=tmp_path,
                force=True,
                mode="wrapper",
                python=environment / "bin" / "python",
            )

    assert target.is_dir() and not target.is_symlink()
    assert (target / "__init__.py").read_bytes() == original_init
    assert selected_link.is_symlink() and selected_link.resolve() == target.resolve()
    assert foreign_link.is_symlink() and foreign_link.resolve() == foreign.resolve()


def test_failed_root_only_wrapper_refresh_preserves_target_links_and_preference(tmp_path):
    _skip_on_windows()
    selected = _make_profile(tmp_path, "alice", "mnemosyne")
    target = install_plugin(hermes_home_path=tmp_path, mode="wrapper", python=sys.executable)
    selected_link = selected / "plugins" / "mnemosyne"
    original_init = (target / "__init__.py").read_bytes()
    preference = install_mod._profile_links_preference_path(tmp_path)
    original_preference = preference.read_bytes()

    with pytest.raises(FileNotFoundError, match="Python interpreter not found"):
        install_plugin(
            hermes_home_path=tmp_path,
            force=True,
            mode="wrapper",
            python=tmp_path / "missing-python",
            link_profiles=False,
        )

    assert target.is_dir() and not target.is_symlink()
    assert (target / "__init__.py").read_bytes() == original_init
    assert selected_link.is_symlink() and selected_link.resolve() == target.resolve()
    assert preference.read_bytes() == original_preference
    assert install_mod.profile_links_enabled(hermes_home_path=tmp_path) is True


def test_root_only_wrapper_refresh_preference_failure_preserves_target_and_links(
    tmp_path, monkeypatch
):
    _skip_on_windows()
    selected = _make_profile(tmp_path, "alice", "mnemosyne")
    foreign_profile = _make_profile(tmp_path, "bob", "mnemosyne")
    real_profile = _make_profile(tmp_path, "carol", "mnemosyne")
    target = install_plugin(hermes_home_path=tmp_path, mode="wrapper", python=sys.executable)
    selected_link = selected / "plugins" / "mnemosyne"
    foreign_link = foreign_profile / "plugins" / "mnemosyne"
    foreign_link.unlink()
    foreign_target = tmp_path / "foreign-plugin"
    foreign_target.mkdir()
    foreign_link.symlink_to(foreign_target, target_is_directory=True)
    real_plugin = real_profile / "plugins" / "mnemosyne"
    real_plugin.unlink()
    real_plugin.mkdir()
    marker = real_plugin / "keep.txt"
    marker.write_text("foreign directory", encoding="utf-8")
    original_init = (target / "__init__.py").read_bytes()
    original_inode = target.stat().st_ino
    preference = install_mod._profile_links_preference_path(tmp_path)
    original_preference = preference.read_bytes()

    def fail_preference_write(*args, **kwargs):
        raise OSError("preference write failed")

    monkeypatch.setattr(install_mod, "_write_profile_links_preference", fail_preference_write)

    with pytest.raises(OSError, match="preference write failed"):
        install_plugin(
            hermes_home_path=tmp_path,
            force=True,
            mode="wrapper",
            python=sys.executable,
            link_profiles=False,
        )

    assert target.is_dir() and not target.is_symlink()
    assert target.stat().st_ino == original_inode
    assert (target / "__init__.py").read_bytes() == original_init
    assert selected_link.is_symlink() and selected_link.resolve() == target.resolve()
    assert foreign_link.is_symlink() and foreign_link.resolve() == foreign_target.resolve()
    assert marker.read_text(encoding="utf-8") == "foreign directory"
    assert preference.read_bytes() == original_preference


def test_force_wrapper_refresh_replaces_wrapper_and_keeps_selected_profile_link(tmp_path):
    _skip_on_windows()
    profile = _make_profile(tmp_path, "alice", "mnemosyne")
    target = install_plugin(hermes_home_path=tmp_path, mode="wrapper", python=sys.executable)
    old_inode = target.stat().st_ino

    refreshed = install_plugin(
        hermes_home_path=tmp_path,
        force=True,
        mode="wrapper",
        python=sys.executable,
    )

    assert refreshed == target
    assert target.is_dir() and not target.is_symlink()
    assert target.stat().st_ino != old_inode
    assert install_mod.plugin_state(hermes_home_path=tmp_path).mode == "wrapper"
    assert (profile / "plugins" / "mnemosyne").resolve() == target.resolve()
    assert not list(target.parent.glob(".mnemosyne.previous-*"))


def test_force_wrapper_refresh_replaces_existing_symlink_and_keeps_profile_link(tmp_path):
    _skip_on_windows()
    profile = _make_profile(tmp_path, "alice", "mnemosyne")
    target = install_plugin(hermes_home_path=tmp_path)
    assert target.is_symlink()

    refreshed = install_plugin(
        hermes_home_path=tmp_path,
        force=True,
        mode="wrapper",
        python=sys.executable,
    )

    assert refreshed == target
    assert target.is_dir() and not target.is_symlink()
    assert (profile / "plugins" / "mnemosyne").resolve() == target.resolve()


def test_wrapper_refresh_ignores_post_swap_backup_cleanup_error(tmp_path, monkeypatch):
    _skip_on_windows()
    target = install_plugin(hermes_home_path=tmp_path, mode="wrapper", python=sys.executable)
    original_rmtree = install_mod.shutil.rmtree

    def fail_backup_cleanup(path, *args, **kwargs):
        if Path(path).parent.name.startswith(".mnemosyne.previous-"):
            raise OSError("backup cleanup failed")
        return original_rmtree(path, *args, **kwargs)

    monkeypatch.setattr(install_mod.shutil, "rmtree", fail_backup_cleanup)

    refreshed = install_plugin(
        hermes_home_path=tmp_path,
        force=True,
        mode="wrapper",
        python=sys.executable,
    )

    assert refreshed == target
    assert target.is_dir() and not target.is_symlink()


def test_failed_wrapper_rollback_reports_retained_backup_path(tmp_path, monkeypatch, capsys):
    _skip_on_windows()
    target = install_plugin(hermes_home_path=tmp_path, mode="wrapper", python=sys.executable)
    original_replace = Path.replace

    def fail_swap_and_rollback(self, destination):
        if self.parent.name.startswith(".mnemosyne.staging-"):
            raise OSError("staged swap failed")
        if self.parent.name.startswith(".mnemosyne.previous-"):
            raise OSError("rollback failed")
        return original_replace(self, destination)

    monkeypatch.setattr(Path, "replace", fail_swap_and_rollback)

    with pytest.raises(OSError, match="staged swap failed"):
        install_plugin(
            hermes_home_path=tmp_path,
            force=True,
            mode="wrapper",
            python=sys.executable,
        )

    error = capsys.readouterr().err
    assert "Wrapper rollback failed; previous plugin retained at:" in error
    backup = Path(error.rsplit(": ", 1)[1].strip())
    assert backup.name == target.name
    assert backup.parent.name.startswith(".mnemosyne.previous-")
    assert backup.is_dir()


def test_failed_wrapper_swap_restores_wrapper_and_profile_link(tmp_path, monkeypatch):
    _skip_on_windows()
    profile = _make_profile(tmp_path, "alice", "mnemosyne")
    target = install_plugin(hermes_home_path=tmp_path, mode="wrapper", python=sys.executable)
    profile_link = profile / "plugins" / "mnemosyne"
    original_init = (target / "__init__.py").read_bytes()
    preference = install_mod._profile_links_preference_path(tmp_path)
    original_preference = preference.read_bytes()
    original_replace = Path.replace

    def fail_staged_swap(self, destination):
        if self.parent.name.startswith(".mnemosyne.staging-"):
            raise OSError("staged swap failed")
        return original_replace(self, destination)

    monkeypatch.setattr(Path, "replace", fail_staged_swap)

    with pytest.raises(OSError, match="staged swap failed"):
        install_plugin(
            hermes_home_path=tmp_path,
            force=True,
            mode="wrapper",
            python=sys.executable,
            link_profiles=False,
        )

    assert target.is_dir() and not target.is_symlink()
    assert (target / "__init__.py").read_bytes() == original_init
    assert profile_link.is_symlink()
    assert profile_link.resolve() == target.resolve()
    assert preference.read_bytes() == original_preference
    assert install_mod.profile_links_enabled(hermes_home_path=tmp_path) is True


def test_wrapper_preflight_and_bootstrap_support_real_pep660_editable_install(tmp_path):
    _skip_on_windows()
    environment = tmp_path / "editable-environment"
    venv.EnvBuilder(with_pip=True).create(environment)
    python = environment / "bin" / "python"
    project = _source().parent.parent
    install_result = subprocess.run(
        [str(python), "-m", "pip", "install", "--no-deps", "-e", str(project)],
        capture_output=True,
        text=True,
    )
    assert install_result.returncode == 0, install_result.stderr

    site_packages = install_mod._site_packages_for_python(python)
    assert not (site_packages / "mnemosyne_hermes").exists()
    # The wrapper's selected interpreter must contain both the editable Hermes
    # package and the operational Mnemosyne core. Model the latter with a
    # second editable-style .pth entry, without downloading dependencies.
    (site_packages / "mnemosyne-memory.pth").write_text(
        f"{project.parent.parent}\n", encoding="utf-8"
    )
    assert install_mod._check_wrapper_import(site_packages, python) == (True, None, False)

    wrapper = tmp_path / "hermes-home" / "plugins" / "mnemosyne"
    install_mod._write_wrapper_plugin(wrapper, python=python, site_packages=site_packages)
    expected_source = _source().resolve()
    code = f"""
import importlib.util
import sys
from pathlib import Path

wrapper = Path({str(wrapper)!r})
spec = importlib.util.spec_from_file_location(
    'standalone_mnemosyne_bootstrap', wrapper / '_mnemosyne_bootstrap.py'
)
bootstrap = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bootstrap)
bootstrap.activate()
import mnemosyne_hermes
assert Path(mnemosyne_hermes.__file__).resolve().parent == Path({str(expected_source)!r})
assert sys.path[0] == {str(site_packages.resolve())!r}
"""
    result = subprocess.run(
        [str(python), "-S", "-c", code],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        env={key: value for key, value in os.environ.items() if key != "PYTHONPATH"},
    )

    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    ("force", "mode"),
    [
        (False, "symlink"),
        (True, "wrapper"),
    ],
)
def test_migrate_wrapper_to_symlink_rejects_invalid_flag_combinations(tmp_path, force, mode):
    with pytest.raises(ValueError, match="migrate_wrapper_to_symlink requires"):
        install_plugin(
            hermes_home_path=tmp_path,
            force=force,
            mode=mode,
            migrate_wrapper_to_symlink=True,
        )


def test_link_profile_returns_none_on_symlink_error(tmp_path, monkeypatch):
    _skip_on_windows()
    profile_a = _make_profile(tmp_path, "alice", "mnemosyne")
    _make_profile(tmp_path, "bob", "mnemosyne")
    source = _source()

    attempts = []

    def boom(src, dst):
        attempts.append(dst)
        raise OSError("symlink denied")

    monkeypatch.setattr(install_mod.os, "symlink", boom)

    assert install_mod._link_profile(profile_a, source) is None
    # A failing profile must not abort the batch; both profiles are attempted.
    assert install_mod._link_all_profiles(source, hermes_home_path=tmp_path) == []
    assert len(attempts) == 3  # 1 single call + 2 in the batch


def test_force_overwrite_logs_old_target(tmp_path, capsys):
    _skip_on_windows()
    profile_a = _make_profile(tmp_path, "alice", "mnemosyne")
    other = tmp_path / "other_pkg"
    other.mkdir()
    target = profile_a / "plugins" / "mnemosyne"
    target.parent.mkdir(parents=True)
    os.symlink(str(other), str(target))

    result = install_mod._link_profile(profile_a, _source(), force=True)

    out = capsys.readouterr().out
    assert result is not None
    assert str(other) in out
    assert result.resolve() == _source().resolve()


def test_profile_with_commented_provider_is_skipped(tmp_path):
    _skip_on_windows()
    profile = tmp_path / "profiles" / "carol"
    profile.mkdir(parents=True)
    (profile / "config.yaml").write_text(
        "# memory:\n#   provider: mnemosyne\n", encoding="utf-8"
    )

    assert install_mod._iter_mnemosyne_profiles(tmp_path) == []


def test_profile_with_extra_whitespace_in_provider_is_detected(tmp_path):
    _skip_on_windows()
    profile = tmp_path / "profiles" / "dave"
    profile.mkdir(parents=True)
    (profile / "config.yaml").write_text(
        "memory:\n  provider:   mnemosyne\n", encoding="utf-8"
    )

    assert profile in install_mod._iter_mnemosyne_profiles(tmp_path)


def test_symlinked_profile_dir_is_skipped(tmp_path):
    _skip_on_windows()
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    (outside / "config.yaml").write_text(
        "memory:\n  provider: mnemosyne\n", encoding="utf-8"
    )
    profiles_dir = tmp_path / "profiles"
    profiles_dir.mkdir(parents=True)
    os.symlink(str(outside), str(profiles_dir / "evil-link"))

    assert install_mod._iter_mnemosyne_profiles(tmp_path) == []


def test_uninstall_keeps_foreign_profile_link(tmp_path):
    _skip_on_windows()
    profile_a = _make_profile(tmp_path, "alice", "mnemosyne")
    foreign = tmp_path / "other_provider"
    foreign.mkdir()
    link = profile_a / "plugins" / "mnemosyne"
    link.parent.mkdir(parents=True)
    os.symlink(str(foreign), str(link))

    install_mod.uninstall_plugin(hermes_home_path=tmp_path)

    assert link.is_symlink()
    assert link.resolve() == foreign.resolve()


def test_uninstall_removes_orphaned_link_after_config_change(tmp_path):
    _skip_on_windows()
    profile_a = _make_profile(tmp_path, "alice", "mnemosyne")

    install_plugin(hermes_home_path=tmp_path)
    link = profile_a / "plugins" / "mnemosyne"
    assert link.is_symlink() and link.resolve() == _source().resolve()

    (profile_a / "config.yaml").write_text(
        "memory:\n  provider: honcho\n", encoding="utf-8"
    )

    install_mod.uninstall_plugin(hermes_home_path=tmp_path)

    assert not link.is_symlink() and not link.exists()


def test_uninstall_removes_home_link_too(tmp_path):
    _skip_on_windows()
    install_plugin(hermes_home_path=tmp_path)
    home_link = tmp_path / "plugins" / "mnemosyne"
    assert home_link.is_symlink()

    install_mod.uninstall_plugin(hermes_home_path=tmp_path)

    assert not home_link.is_symlink() and not home_link.exists()


def test_link_all_profiles_continues_on_mkdir_error(tmp_path, monkeypatch):
    _skip_on_windows()
    _make_profile(tmp_path, "alice", "mnemosyne")
    _make_profile(tmp_path, "bob", "mnemosyne")

    from pathlib import Path

    calls = []
    real_mkdir = Path.mkdir

    def boom(self, *args, **kwargs):
        if self.name == "plugins":
            calls.append(self)
            raise PermissionError("denied")
        return real_mkdir(self, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", boom)

    result = install_mod._link_all_profiles(_source(), hermes_home_path=tmp_path)

    assert result == []
    assert len(calls) == 2  # both profiles attempted despite the first failing


def test_malformed_yaml_config_is_treated_as_not_opted_in(tmp_path):
    _skip_on_windows()
    profile = tmp_path / "profiles" / "broken"
    profile.mkdir(parents=True)
    # Raw text contains `provider: mnemosyne` (the regex fallback would match),
    # but the YAML path must return False on YAMLError without reaching it.
    (profile / "config.yaml").write_text(
        "memory:\n  provider: mnemosyne\n  bad: [unclosed\n", encoding="utf-8"
    )

    assert install_mod._iter_mnemosyne_profiles(tmp_path) == []

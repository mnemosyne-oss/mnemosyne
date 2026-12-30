"""Rewriting config.yaml keeps the file's access list on Windows and macOS.

These run on real Windows and macOS, in the ``config-acl`` CI job.
"""

import getpass
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from mnemosyne.core import config as config_module
from mnemosyne.core.config import _atomic_config_write

windows_only = pytest.mark.skipif(sys.platform != "win32", reason="needs Windows DACLs")
macos_only = pytest.mark.skipif(sys.platform != "darwin", reason="needs macOS ACLs")


def _run(*command):
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout


def _dacl(path):
    """(protected, sorted ACEs) of the file, from the SDDL ``icacls`` saves."""
    with tempfile.TemporaryDirectory() as folder:
        saved = Path(folder) / "acl"
        _run("icacls", str(path), "/save", str(saved))
        sddl = saved.read_text(encoding="utf-16-le").splitlines()[1]
    flags, aces = re.search(r"D:([A-Z_]*)((?:\([^)]*\))*)", sddl).groups()
    return "P" in flags, sorted(re.findall(r"\([^)]*\)", aces))


def _mac_acl(path):
    return [line.strip() for line in _run("ls", "-led", str(path)).splitlines()[1:]]


@pytest.fixture
def config_file(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("a: 1\n", encoding="utf-8")
    return Path(os.path.realpath(path))


@windows_only
@pytest.mark.parametrize("protected", [False, True])
def test_windows_dacl_is_on_the_draft_and_the_new_file(config_file, protected):
    if protected:
        _run("icacls", str(config_file), "/inheritance:r", "/grant:r", f"{getpass.getuser()}:(F)")
    # Guests may not read this one file.
    _run("icacls", str(config_file), "/deny", "*S-1-5-32-546:(R)")
    before = _dacl(config_file)
    assert before[0] is protected

    with _atomic_config_write(config_file) as handle:
        (draft,) = config_file.parent.glob(".config.yaml.*.tmp")
        assert _dacl(draft) == before
        handle.write("a: 2\n")

    assert _dacl(config_file) == before
    assert config_file.read_text(encoding="utf-8") == "a: 2\n"


@windows_only
def test_windows_draft_handle_is_closed_when_it_cannot_be_wrapped(config_file, monkeypatch):
    import ctypes
    import msvcrt
    from ctypes import wintypes

    handles = []

    def refuse(handle, flags):
        handles.append(handle)
        raise OSError("no free file descriptor")

    monkeypatch.setattr(msvcrt, "open_osfhandle", refuse)

    with pytest.raises(OSError, match="no free file descriptor"):
        with _atomic_config_write(config_file):
            pass

    query = ctypes.WinDLL("kernel32", use_last_error=True).GetHandleInformation
    query.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    assert not query(handles[0], ctypes.byref(wintypes.DWORD()))
    assert config_file.read_text(encoding="utf-8") == "a: 1\n"


@macos_only
def test_macos_acl_is_carried_to_the_new_file(config_file):
    _run("chmod", "+a", "user:nobody deny read", str(config_file))
    before = _mac_acl(config_file)
    assert before

    with _atomic_config_write(config_file) as handle:
        handle.write("a: 2\n")

    assert _mac_acl(config_file) == before
    assert config_file.read_text(encoding="utf-8") == "a: 2\n"


@macos_only
def test_macos_inherited_acl_is_not_added_to_the_file_or_the_draft(config_file):
    _run("chmod", "+a", "user:nobody allow read,file_inherit,directory_inherit", str(config_file.parent))
    assert _mac_acl(config_file) == []

    with _atomic_config_write(config_file) as handle:
        (staging,) = config_file.parent.glob(".config.yaml.*.tmp")
        assert _mac_acl(staging) == []
        assert _mac_acl(staging / config_file.name) == []
        handle.write("a: 2\n")

    assert _mac_acl(config_file) == []


@windows_only
def test_windows_dacl_changed_during_the_write_is_refused(config_file):
    with pytest.raises(OSError, match="permissions changed"):
        with _atomic_config_write(config_file) as handle:
            _run("icacls", str(config_file), "/deny", "*S-1-5-32-546:(R)")
            handle.write("a: 2\n")

    assert config_file.read_text(encoding="utf-8") == "a: 1\n"


@macos_only
def test_macos_acl_changed_after_it_was_copied_is_refused(config_file, monkeypatch):
    copy = config_module._copy_mode_and_acl

    def copy_then_revoke(target, temporary, mode):
        copied = copy(target, temporary, mode)
        _run("chmod", "+a", "user:nobody deny read", str(target))
        return copied

    monkeypatch.setattr(config_module, "_copy_mode_and_acl", copy_then_revoke)

    with pytest.raises(OSError, match="permissions changed"):
        with _atomic_config_write(config_file) as handle:
            handle.write("a: 2\n")

    assert config_file.read_text(encoding="utf-8") == "a: 1\n"


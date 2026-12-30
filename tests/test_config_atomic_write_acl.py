"""Rewriting config.yaml keeps a Linux POSIX access ACL, or refuses to write."""

import errno
import os
import struct
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from mnemosyne.core import config as config_module
from mnemosyne.core.config import _atomic_config_write

ACCESS = "system.posix_acl_access"


class FakeXattrs:
    """Stands in for the Linux xattr calls, keyed by path."""

    def __init__(self, monkeypatch, *, set_error=None, get_error=None):
        self.values = {}
        self.set_error = set_error
        self.get_error = get_error
        for name in ("getxattr", "setxattr", "removexattr"):
            monkeypatch.setattr(os, name, getattr(self, name), raising=False)
        # Take the Linux path on a developer's Mac or Windows machine too.
        monkeypatch.setattr(config_module, "sys", SimpleNamespace(platform="linux"))

    def getxattr(self, path, name):
        if self.get_error:
            raise OSError(self.get_error, "get failed")
        try:
            return self.values[(os.fspath(path), name)]
        except KeyError:
            raise OSError(errno.ENODATA, "no attribute") from None

    def setxattr(self, path, name, value):
        if self.set_error:
            raise OSError(self.set_error, "set failed")
        self.values[(os.fspath(path), name)] = value

    def removexattr(self, path, name):
        if self.values.pop((os.fspath(path), name), None) is None:
            raise OSError(errno.ENODATA, "no attribute")


@pytest.fixture
def config_file(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("a: 1\n", encoding="utf-8")
    return os.path.realpath(path)


def _rewrite(path):
    with _atomic_config_write(Path(path)) as handle:
        handle.write("a: 2\n")


def _record_replaced(monkeypatch, xattrs):
    """Move the fake attributes along with os.replace, as a rename does."""
    replace = os.replace

    def moving(source, target):
        replace(source, target)
        source, target = os.fspath(source), os.fspath(target)
        xattrs.values.pop((target, ACCESS), None)
        if (source, ACCESS) in xattrs.values:
            xattrs.values[(target, ACCESS)] = xattrs.values.pop((source, ACCESS))

    monkeypatch.setattr(os, "replace", moving)


def test_access_acl_is_carried_to_the_new_file(config_file, monkeypatch):
    xattrs = FakeXattrs(monkeypatch)
    _record_replaced(monkeypatch, xattrs)
    xattrs.values[(config_file, ACCESS)] = b"acl"

    _rewrite(config_file)

    assert xattrs.values.get((config_file, ACCESS)) == b"acl"


def test_inherited_acl_is_dropped_when_the_file_had_none(config_file, monkeypatch):
    xattrs = FakeXattrs(monkeypatch)
    _record_replaced(monkeypatch, xattrs)
    copy = config_module._copy_mode_and_acl

    def inheriting(target, temporary, mode):
        # A default ACL on the folder gives the temporary file one of its own.
        xattrs.values[(os.fspath(temporary), ACCESS)] = b"inherited"
        return copy(target, temporary, mode)

    monkeypatch.setattr(config_module, "_copy_mode_and_acl", inheriting)

    _rewrite(config_file)

    assert (config_file, ACCESS) not in xattrs.values


@pytest.mark.skipif(os.name == "nt", reason="needs POSIX modes")
def test_temporary_file_starts_closed_to_others(config_file, monkeypatch):
    os.chmod(config_file, 0o600)
    seen = []
    copy = config_module._copy_mode_and_acl

    def observing(target, temporary, mode):
        seen.append(os.stat(temporary).st_mode & 0o777)
        return copy(target, temporary, mode)

    monkeypatch.setattr(config_module, "_copy_mode_and_acl", observing)
    previous_umask = os.umask(0o022)
    try:
        _rewrite(config_file)
    finally:
        os.umask(previous_umask)

    assert seen == [0o600]


def test_an_acl_alone_sets_the_permissions(config_file, monkeypatch):
    # The ACL carries the permission bits. A chmod with the mode read earlier
    # could combine two different versions of the permissions.
    xattrs = FakeXattrs(monkeypatch)
    _record_replaced(monkeypatch, xattrs)
    xattrs.values[(config_file, ACCESS)] = b"acl"
    applied = []
    monkeypatch.setattr(os, "chmod", lambda path, mode: applied.append(mode))

    _rewrite(config_file)

    assert applied == []
    assert xattrs.values[(config_file, ACCESS)] == b"acl"


@pytest.mark.parametrize(
    "failure", [{"set_error": errno.EPERM}, {"get_error": errno.EIO}], ids=["set", "get"]
)
def test_write_is_refused_when_the_acl_cannot_be_kept(config_file, monkeypatch, failure):
    xattrs = FakeXattrs(monkeypatch, **failure)
    xattrs.values[(config_file, ACCESS)] = b"acl"

    with pytest.raises(OSError, match="access ACL"):
        _rewrite(config_file)

    with open(config_file, encoding="utf-8") as handle:
        assert handle.read() == "a: 1\n"
    assert os.listdir(os.path.dirname(config_file)) == ["config.yaml"]


def test_filesystem_without_acls_is_written_normally(config_file, monkeypatch):
    FakeXattrs(monkeypatch, get_error=errno.ENOTSUP)

    def unsupported(*args):
        raise OSError(errno.ENOTSUP, "not supported")

    monkeypatch.setattr(os, "removexattr", unsupported)

    _rewrite(config_file)

    with open(config_file, encoding="utf-8") as handle:
        assert handle.read() == "a: 2\n"


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="needs Linux POSIX ACLs")
def test_real_linux_acl_survives_a_rewrite(config_file):
    # version 2, then (tag, permissions, id): owner rw, one named user r,
    # owning group nothing, mask r, others nothing.
    none = 0xFFFFFFFF
    acl = struct.pack("<I", 2) + b"".join(
        struct.pack("<HHI", *entry)
        for entry in (
            (0x01, 6, none),
            (0x02, 4, 65534),
            (0x04, 0, none),
            (0x10, 4, none),
            (0x20, 0, none),
        )
    )
    try:
        os.setxattr(config_file, ACCESS, acl)
    except OSError as exc:
        if exc.errno in (errno.ENOTSUP, errno.EOPNOTSUPP):
            pytest.skip("filesystem without POSIX ACLs")
        raise

    _rewrite(config_file)

    assert os.getxattr(config_file, ACCESS) == acl
    assert os.stat(config_file).st_mode & 0o777 == 0o640


@pytest.mark.parametrize("change", ["acl", "mode", "acl_removed"])
def test_write_is_refused_when_permissions_change_meanwhile(config_file, monkeypatch, change):
    xattrs = FakeXattrs(monkeypatch)
    _record_replaced(monkeypatch, xattrs)
    xattrs.values[(config_file, ACCESS)] = b"acl"
    copy = config_module._copy_mode_and_acl

    def changing(target, temporary, mode):
        copied = copy(target, temporary, mode)
        # Someone else edits the permissions while the new file is written.
        if change == "acl":
            xattrs.values[(config_file, ACCESS)] = b"tightened"
        elif change == "acl_removed":
            del xattrs.values[(config_file, ACCESS)]
        else:
            os.chmod(config_file, 0o400)
        return copied

    monkeypatch.setattr(config_module, "_copy_mode_and_acl", changing)

    with pytest.raises(OSError, match="permissions changed"):
        _rewrite(config_file)

    with open(config_file, encoding="utf-8") as handle:
        assert handle.read() == "a: 1\n"
    assert os.listdir(os.path.dirname(config_file)) == ["config.yaml"]


def test_write_is_refused_when_an_inherited_acl_cannot_be_removed(config_file, monkeypatch):
    FakeXattrs(monkeypatch)

    def refused(*args):
        raise OSError(errno.EPERM, "not permitted")

    monkeypatch.setattr(os, "removexattr", refused)

    with pytest.raises(OSError, match="access ACL"):
        _rewrite(config_file)

    with open(config_file, encoding="utf-8") as handle:
        assert handle.read() == "a: 1\n"
    assert os.listdir(os.path.dirname(config_file)) == ["config.yaml"]


@pytest.mark.skipif(os.name == "nt", reason="needs POSIX modes")
def test_platform_without_xattr_calls_keeps_the_mode(config_file, monkeypatch):
    monkeypatch.delattr(os, "getxattr", raising=False)
    os.chmod(config_file, 0o640)

    _rewrite(config_file)

    assert os.stat(config_file).st_mode & 0o777 == 0o640
    with open(config_file, encoding="utf-8") as handle:
        assert handle.read() == "a: 2\n"


@pytest.mark.skipif(os.name == "nt", reason="needs POSIX modes")
def test_temporary_file_stays_private_while_it_is_written(config_file, monkeypatch):
    xattrs = FakeXattrs(monkeypatch)
    _record_replaced(monkeypatch, xattrs)
    xattrs.values[(config_file, ACCESS)] = b"acl"
    os.chmod(config_file, 0o640)

    with _atomic_config_write(Path(config_file)) as handle:
        handle.write("a: 2\n")
        temporary = os.path.realpath(handle.name)
        assert os.stat(temporary).st_mode & 0o777 == 0o600
        assert (temporary, ACCESS) not in xattrs.values

    assert xattrs.values[(config_file, ACCESS)] == b"acl"


@pytest.mark.skipif(os.name == "nt", reason="needs POSIX modes")
def test_mode_changed_before_the_acl_is_read_is_never_applied(config_file, monkeypatch):
    xattrs = FakeXattrs(monkeypatch)
    xattrs.values[(config_file, ACCESS)] = b"acl"
    os.chmod(config_file, 0o660)
    read = os.getxattr
    chmod = os.chmod
    applied = []

    def lowering(path, name):
        chmod(config_file, 0o640)  # the mask is tightened under our feet
        return read(path, name)

    def recording(path, mode):
        applied.append(mode)
        chmod(path, mode)

    monkeypatch.setattr(os, "getxattr", lowering)
    monkeypatch.setattr(os, "chmod", recording)

    with pytest.raises(OSError, match="permissions changed"):
        _rewrite(config_file)

    assert applied == []
    assert (config_file, ACCESS) in xattrs.values
    assert os.listdir(os.path.dirname(config_file)) == ["config.yaml"]


@pytest.mark.skipif(os.name == "nt", reason="needs POSIX modes")
def test_draft_is_unreachable_while_it_carries_the_grants(config_file, monkeypatch):
    xattrs = FakeXattrs(monkeypatch)
    _record_replaced(monkeypatch, xattrs)
    xattrs.values[(config_file, ACCESS)] = b"acl"
    grant = os.setxattr
    folders = []

    def observing(path, name, value):
        folders.append(os.path.dirname(os.fspath(path)))
        assert os.stat(folders[-1]).st_mode & 0o077 == 0
        grant(path, name, value)

    monkeypatch.setattr(os, "setxattr", observing)

    _rewrite(config_file)

    assert folders and folders[0] != os.path.dirname(config_file)
    assert os.listdir(os.path.dirname(config_file)) == ["config.yaml"]


@pytest.mark.parametrize("field", [4, 5], ids=["owner", "group"])
def test_changed_owner_or_group_is_refused(config_file, monkeypatch, field):
    FakeXattrs(monkeypatch)
    values = list(os.stat(config_file))
    values[field] += 1

    with pytest.raises(OSError, match="permissions changed"):
        config_module._check_unchanged(Path(config_file), os.stat_result(values), None)


@pytest.mark.skipif(os.name == "nt", reason="needs POSIX modes")
def test_permissions_are_checked_again_before_a_retry(config_file, monkeypatch):
    def busy(source, target):
        raise PermissionError("in use")

    monkeypatch.setattr(os, "replace", busy)
    monkeypatch.setattr(config_module.time, "sleep", lambda _: os.chmod(config_file, 0o400))

    with pytest.raises(OSError, match="permissions changed"):
        _rewrite(config_file)

    with open(config_file, encoding="utf-8") as handle:
        assert handle.read() == "a: 1\n"
    assert os.listdir(os.path.dirname(config_file)) == ["config.yaml"]


@pytest.mark.skipif(os.name == "nt", reason="stands in for Windows")
def test_read_only_draft_is_still_removed_after_a_refused_swap(config_file, monkeypatch):
    # Windows will not replace a read-only config, nor delete a read-only draft.
    os.chmod(config_file, 0o400)
    unlink = Path.unlink

    def windows_unlink(path, missing_ok=False):
        if path.exists() and not os.stat(path).st_mode & 0o200:
            raise PermissionError("read-only file")
        unlink(path, missing_ok=missing_ok)

    def refused(source, target):
        raise PermissionError("read-only target")

    monkeypatch.setattr(Path, "unlink", windows_unlink)
    monkeypatch.setattr(os, "replace", refused)
    monkeypatch.setattr(config_module.time, "sleep", lambda _: None)

    with pytest.raises(PermissionError, match="read-only target"):
        _rewrite(config_file)

    assert os.listdir(os.path.dirname(config_file)) == ["config.yaml"]


@pytest.mark.parametrize("failing", ["chmod", "second_unlink"])
def test_failed_cleanup_recovery_keeps_the_write_error(config_file, monkeypatch, caplog, failing):
    attempts = []
    chmod = os.chmod

    def locked(path, missing_ok=False):
        attempts.append(path)
        raise PermissionError("draft is locked")

    def refused_chmod(path, mode):
        if attempts:
            raise PermissionError("chmod refused")
        chmod(path, mode)

    monkeypatch.setattr(Path, "unlink", locked)
    if failing == "chmod":
        monkeypatch.setattr(os, "chmod", refused_chmod)

    with pytest.raises(RuntimeError, match="write failed"):
        with _atomic_config_write(Path(config_file)):
            raise RuntimeError("write failed")

    assert len(attempts) == (1 if failing == "chmod" else 2)
    assert "Could not remove temporary config file" in caplog.text
    with open(config_file, encoding="utf-8") as handle:
        assert handle.read() == "a: 1\n"


@pytest.mark.skipif(os.name == "nt", reason="needs POSIX modes")
def test_special_mode_bits_survive_next_to_an_acl(config_file, monkeypatch):
    # setxattr carries the permission bits, not setuid, setgid or sticky.
    xattrs = FakeXattrs(monkeypatch)
    _record_replaced(monkeypatch, xattrs)
    xattrs.values[(config_file, ACCESS)] = b"acl"
    os.chmod(config_file, 0o4640)

    _rewrite(config_file)

    # The fake ACL sets no permission bits, so the draft's own 0o600 remain.
    assert os.stat(config_file).st_mode & 0o7777 == 0o4600


def test_macos_grant_revoked_after_it_was_copied_is_refused(config_file, monkeypatch):
    # The list on the draft, not the one read before the copy, is what gets
    # published, so it is the one the last check has to compare.
    monkeypatch.setattr(config_module, "sys", SimpleNamespace(platform="darwin"))
    for name in ("getxattr", "setxattr", "removexattr"):
        monkeypatch.delattr(os, name, raising=False)
    monkeypatch.setattr(config_module, "_read_acl", lambda target: None)
    monkeypatch.setattr(
        config_module,
        "_copy_mac_acl",
        lambda source, target: None if source is None else b"short-lived grant",
    )

    with pytest.raises(OSError, match="permissions changed"):
        with _atomic_config_write(Path(config_file)) as handle:
            handle.write("a: 2\n")

    with open(config_file, encoding="utf-8") as handle:
        assert handle.read() == "a: 1\n"

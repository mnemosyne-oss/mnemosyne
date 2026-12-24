"""Rewriting config.yaml keeps a Linux POSIX access ACL, or refuses to write."""

import errno
import os
import struct
import sys

import pytest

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
    from pathlib import Path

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
    chown = os.chown

    def inheriting(path, uid, gid):
        chown(path, uid, gid)
        # A default ACL on the folder gives the temporary file one of its own.
        xattrs.values[(os.fspath(path), ACCESS)] = b"inherited"

    monkeypatch.setattr(os, "chown", inheriting)

    _rewrite(config_file)

    assert (config_file, ACCESS) not in xattrs.values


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

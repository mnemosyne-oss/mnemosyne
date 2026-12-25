"""Threaded ``discover_banks``: ordering, thread bound, strict mode, cycles."""

from __future__ import annotations

import os
import threading
from pathlib import Path

import pytest

from mnemosyne.core import fleet_census
from mnemosyne.core.fleet_census import discover_banks

windows_only = pytest.mark.skipif(os.name != "nt", reason="Windows-only")


def _touch(path, content=b"x"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def _junction(link, target):
    import _winapi

    _winapi.CreateJunction(str(target), str(link))


@pytest.fixture(autouse=True)
def six_threads(monkeypatch):
    """Exercise the threaded path on every platform."""
    monkeypatch.setattr(fleet_census, "_DISCOVERY_THREADS", 6)


@pytest.fixture
def fleet(tmp_path):
    root = tmp_path / "fleet"
    for i in range(6):
        for j in range(4):
            _touch(root / f"d{i}" / f"e{j}" / "bank.db")
        _touch(root / f"d{i}" / "z.db")
    _touch(root / "a.db")
    return root


@pytest.mark.parametrize("strict", [False, True])
def test_order_does_not_depend_on_scheduling(fleet, monkeypatch, strict):
    expected = [fleet / "a.db"]
    for i in range(6):
        expected.append(fleet / f"d{i}" / "z.db")
        expected.extend(fleet / f"d{i}" / f"e{j}" / "bank.db" for j in range(4))

    for _ in range(5):
        assert discover_banks(fleet, strict=strict) == expected
    monkeypatch.setattr(fleet_census, "_DISCOVERY_THREADS", 1)
    assert discover_banks(fleet, strict=strict) == expected


def test_threads_are_bounded_and_gone_afterwards(fleet, monkeypatch):
    real_scandir = os.scandir
    workers = set()
    barrier = threading.Barrier(2, timeout=30)
    lock = threading.Lock()

    def scandir(path="."):
        with lock:
            workers.add(threading.current_thread())
        if Path(path).name in ("d0", "d1"):
            barrier.wait()
        return real_scandir(path)

    monkeypatch.setattr(os, "scandir", scandir)
    discover_banks(fleet)

    assert 1 < len(workers) <= 6
    assert not [
        t for t in workers if t is not threading.current_thread() and t.is_alive()
    ]


def test_walk_survives_thread_exhaustion(fleet, monkeypatch):
    expected = discover_banks(fleet)

    def start(self):
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(threading.Thread, "start", start)
    assert discover_banks(fleet, strict=True) == expected


class _Entry:
    """A directory entry whose type cannot be read."""

    def __init__(self, entry):
        self.name = entry.name
        self.path = entry.path

    def is_dir(self, *, follow_symlinks=True):
        raise PermissionError("type denied")


class _Listing:
    """A listing that breaks after one entry, or yields untyped entries."""

    def __init__(self, listing, mode):
        self._listing = listing
        self._mode = mode

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._listing.close()

    def __iter__(self):
        for entry in self._listing:
            if self._mode == "untyped":
                yield _Entry(entry)
            else:
                yield entry
                raise OSError("listing interrupted")


@pytest.mark.parametrize("mode", ["denied", "partial", "untyped"])
def test_strict_raises_on_an_incomplete_listing(fleet, monkeypatch, mode):
    blocked = fleet / "d3"
    real_scandir = os.scandir
    expected = [p for p in discover_banks(fleet) if blocked not in p.parents]
    if mode == "untyped":
        # Untyped entries still count as files by suffix in the default mode.
        expected.insert(expected.index(fleet / "d4" / "z.db"), blocked / "z.db")

    def scandir(path="."):
        if Path(path) != blocked:
            return real_scandir(path)
        if mode == "denied":
            raise PermissionError("denied")
        return _Listing(real_scandir(path), mode)

    monkeypatch.setattr(os, "scandir", scandir)
    assert discover_banks(fleet) == expected
    with pytest.raises(OSError):
        discover_banks(fleet, strict=True)
    assert not [t for t in threading.enumerate() if t.name == "fleet-discovery"]


def test_strict_keeps_known_files_and_links_on_the_fast_path(tmp_path, monkeypatch):
    from contextlib import nullcontext
    from unittest.mock import Mock

    regular = Mock(spec=os.DirEntry)
    regular.name = "notes.txt"
    regular.is_dir.return_value = False
    regular.is_file.return_value = True
    link = Mock(spec=os.DirEntry)
    link.name = "alias"
    link.is_dir.return_value = link.is_file.return_value = False
    link.is_symlink.return_value = True
    monkeypatch.setattr(os, "scandir", lambda path: nullcontext([regular, link]))
    assert discover_banks(tmp_path, strict=True) == []
    regular.stat.assert_not_called()
    link.stat.assert_not_called()


def test_strict_raises_on_a_failed_stat(fleet, monkeypatch):
    blocked = fleet / "d2" / "z.db"
    real_stat = os.stat
    expected = [p for p in discover_banks(fleet) if p != blocked]

    def fake_stat(path, *args, **kwargs):
        if not isinstance(path, int) and os.fspath(path) == str(blocked):
            raise PermissionError("denied")
        return real_stat(path, *args, **kwargs)

    monkeypatch.setattr(os, "stat", fake_stat)
    assert discover_banks(fleet) == expected
    with pytest.raises(PermissionError):
        discover_banks(fleet, strict=True)


def test_strict_treats_a_missing_root_as_empty_but_not_a_denied_one(
    tmp_path, monkeypatch
):
    root = tmp_path / "fleet"
    assert discover_banks(root, strict=True) == []

    real_stat = os.stat

    def fake_stat(path, *args, **kwargs):
        if not isinstance(path, int) and os.fspath(path) == str(root):
            raise PermissionError("denied")
        return real_stat(path, *args, **kwargs)

    monkeypatch.setattr(os, "stat", fake_stat)
    with pytest.raises(PermissionError):
        discover_banks(root, strict=True)


@windows_only
@pytest.mark.parametrize("strict", [False, True])
def test_junction_cycles_terminate_without_losing_banks(tmp_path, strict):
    outer = tmp_path / "outer"
    root = outer / "fleet"
    expected = [
        _touch(root / "a" / "bank.db"),
        root / "up" / "sibling" / "bank.db",
        _touch(root / "x" / "bank.db"),
        root / "x" / "to-y" / "bank.db",
        _touch(root / "y" / "bank.db"),
        root / "y" / "to-x" / "bank.db",
    ]
    _touch(outer / "sibling" / "bank.db")
    _junction(root / "a" / "loop", root)
    _junction(root / "up", outer)
    _junction(root / "x" / "to-y", root / "y")
    _junction(root / "y" / "to-x", root / "x")

    assert discover_banks(root, strict=strict) == expected


@windows_only
def test_dangling_junction_is_dropped_or_raised(fleet, tmp_path):
    expected = discover_banks(fleet)
    target = tmp_path / "gone"
    target.mkdir()
    _junction(fleet / "dangling", target)
    target.rmdir()

    assert discover_banks(fleet) == expected
    with pytest.raises(OSError):
        discover_banks(fleet, strict=True)

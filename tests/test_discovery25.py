"""Parity of ``discover_banks`` against the original ``os.walk``."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from mnemosyne.core.fleet_census import _SKIP_DIR_NAMES, discover_banks


def _walk_discover_banks(root):
    """The original ``os.walk`` implementation, frozen as the reference."""
    root = Path(root)
    candidates = []
    if not root.is_dir():
        return candidates
    resolved_root = root.resolve()
    root_is_snapshot_tree = resolved_root.name == "state-snapshots"
    profile_collections = set()
    for dirpath, dirnames, filenames in os.walk(root):
        directory = Path(dirpath)
        relative_parts = directory.relative_to(root).parts
        at_root = not relative_parts
        layout_path = resolved_root if at_root else directory
        in_snapshot_tree = root_is_snapshot_tree or "state-snapshots" in relative_parts
        has_profile_parent = directory.parent in profile_collections or (
            at_root and resolved_root.parent.name == "profiles"
        )
        is_profile_collection = (
            layout_path.name == "profiles"
            and (len(relative_parts) <= 1 or has_profile_parent)
            and (
                not has_profile_parent
                or not (layout_path / "mnemosyne" / "data").is_dir()
            )
        )
        if is_profile_collection:
            profile_collections.add(directory)
        is_backup_parent = not is_profile_collection and (
            has_profile_parent or (at_root and layout_path.name != "banks")
        )
        dirnames[:] = sorted(
            d
            for d in dirnames
            if d not in _SKIP_DIR_NAMES
            and (d != "backup" or not is_backup_parent)
            and (not in_snapshot_tree or not d.endswith(".partial"))
        )
        for filename in sorted(filenames):
            if not filename.endswith(".db"):
                continue
            path = directory / filename
            try:
                if path.stat().st_size == 0:
                    continue
            except OSError:
                continue
            candidates.append(path)
    return candidates


def _touch(path, content=b"x"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def _symlink(link, target, is_dir=False):
    try:
        link.symlink_to(target, target_is_directory=is_dir)
    except OSError as exc:
        pytest.skip(f"symlinks unavailable: {exc}")


def _assert_parity(root):
    found = discover_banks(root)
    assert [str(p) for p in found] == [str(p) for p in _walk_discover_banks(root)]
    return found


@pytest.fixture
def fleet(tmp_path):
    root = tmp_path / "fleet"
    for relative in (
        "z.db",
        "a.db",
        "notes.txt",
        "a/x.db",
        "a-b/x.db",
        "a/b/x.db",
        "B/x.db",
        "folder.db/inner.db",
        "backup/x.db",
        "backups/x.db",
        "a/backup/x.db",
        "a/backups/x.db",
        "build/x.db",
        "cache/x.db",
        "a/.cache/x.db",
        "node_modules/x.db",
        "live.partial/x.db",
        "state-snapshots/done/x.db",
        "state-snapshots/new.partial/x.db",
        "state-snapshots/done/deep/old.partial/x.db",
        "profiles/x.db",
        "profiles/active/mnemosyne/data/banks/backup/x.db",
        "profiles/active/backup/x.db",
        "profiles/active/state-snapshots/new.partial/x.db",
        "profiles/backup/mnemosyne/data/x.db",
        "profiles/backup/backup/x.db",
        "profiles/banks/x.db",
        "profiles/banks/backup/x.db",
        "profiles/profiles/nested/backup/x.db",
        "profiles/profiles/backup/x.db",
        "a/profiles/backup/x.db",
        "a/profiles/one/backup/x.db",
    ):
        _touch(root / relative)
    _touch(root / "a" / "empty.db", b"")
    return root


@pytest.mark.parametrize("nested_profile_has_data", [False, True])
@pytest.mark.parametrize(
    "relative",
    [
        ".",
        "a",
        "a/profiles",
        "cache",
        "profiles",
        "profiles/active",
        "profiles/backup",
        "profiles/banks",
        "profiles/profiles",
        "profiles/active/mnemosyne/data/banks",
        "state-snapshots",
        "missing",
        "a.db",
    ],
)
def test_layout_and_order_match_walk(fleet, relative, nested_profile_has_data):
    if nested_profile_has_data:
        _touch(fleet / "profiles" / "profiles" / "mnemosyne" / "data" / "x.db")
    found = _assert_parity(fleet / relative)
    assert bool(found) == (relative not in ("missing", "a.db"))


@pytest.mark.parametrize("relative", [".", "profiles"])
def test_relative_root_spelling_matches_walk(fleet, monkeypatch, relative):
    monkeypatch.chdir(fleet)
    assert _assert_parity(Path(relative))


def test_each_call_reads_the_tree_afresh(fleet):
    before = _assert_parity(fleet)
    added = _touch(fleet / "a" / "new.db")
    assert set(_assert_parity(fleet)) - set(before) == {added}
    added.unlink()
    assert _assert_parity(fleet) == before


def test_bank_held_open_by_a_writer_is_found(tmp_path):
    bank = tmp_path / "live.db"
    with open(bank, "wb", buffering=0) as handle:
        handle.write(b"x" * 4096)
        assert _assert_parity(tmp_path) == [bank]


def test_symlinks_match_walk(fleet, tmp_path):
    external = _touch(tmp_path / "external" / "x.db")
    _symlink(fleet / "linked", external.parent, is_dir=True)
    _symlink(fleet / "linked-dir.db", external.parent, is_dir=True)
    _symlink(fleet / "linked-file.db", external)
    _symlink(fleet / "broken.db", tmp_path / "gone.db")
    found = _assert_parity(fleet)
    assert fleet / "linked-file.db" in found
    assert not {
        fleet / "linked" / "x.db",
        fleet / "linked-dir.db",
        fleet / "linked-dir.db" / "x.db",
        fleet / "broken.db",
    } & set(found)

    alias = tmp_path / "state-snapshots"
    _symlink(alias, fleet, is_dir=True)
    assert alias / "live.partial" / "x.db" in _assert_parity(alias)


@pytest.mark.skipif(os.name != "nt", reason="junctions are Windows-only")
def test_junction_matches_walk(fleet, tmp_path):
    import _winapi

    external = _touch(tmp_path / "external" / "x.db")
    _winapi.CreateJunction(str(external.parent), str(fleet / "junction"))
    assert fleet / "junction" / "x.db" in _assert_parity(fleet)


class _BrokenListing:
    """Yield one real entry, then fail like an interrupted listing."""

    def __init__(self, listing):
        self._listing = listing
        self._yielded = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._listing.close()

    def __iter__(self):
        return self

    def __next__(self):
        if self._yielded:
            raise OSError("listing interrupted")
        self._yielded = True
        return next(self._listing)


@pytest.mark.parametrize("partial", [False, True])
def test_listing_errors_drop_only_that_directory(fleet, monkeypatch, partial):
    real_scandir = os.scandir
    blocked = fleet / "a"

    def scandir(path="."):
        if Path(path) != blocked:
            return real_scandir(path)
        if partial:
            return _BrokenListing(real_scandir(path))
        raise PermissionError("denied")

    expected = [p for p in discover_banks(fleet) if blocked not in p.parents]
    monkeypatch.setattr(os, "scandir", scandir)
    assert _assert_parity(fleet) == expected


def test_nested_tree_matches_walk(tmp_path):
    root = tmp_path / "fleet"
    for i in range(12):
        for j in range(8):
            for k in range(5):
                leaf = root / f"d{i}" / f"d{j}" / f"d{k}"
                _touch(leaf / "notes.txt")
                if k == 0:
                    _touch(leaf / "bank.db")
    assert len(_assert_parity(root)) == 96

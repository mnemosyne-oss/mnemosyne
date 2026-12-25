"""MNEMOSYNE_FLEET_EXCLUDE: opt-in pruning of bank discovery (#1393)."""

import json
import logging
import ntpath
import os
import sqlite3

import pytest

from mnemosyne.core import federation_handshake, fleet_census


def make_bank(path, rows=()):
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE conflicts (id INTEGER PRIMARY KEY, fact_a_id TEXT, fact_b_id TEXT, "
                 "conflict_type TEXT, resolution TEXT, created_at TEXT)")
    conn.executemany("INSERT INTO conflicts (fact_a_id, fact_b_id) VALUES (?, ?)", rows)
    conn.commit()
    conn.close()
    return path


@pytest.fixture
def fleet(tmp_path, monkeypatch):
    for name in ("MNEMOSYNE_FLEET_EXCLUDE", "MNEMOSYNE_FLEET_ROOT", "MNEMOSYNE_HOME",
                 "MNEMOSYNE_SHARED_DB_PATH", "MNEMOSYNE_FEDERATION_PROBE_TIMEOUT_MS",
                 "MNEMOSYNE_FEDERATION_TOTAL_BUDGET_MS"):
        monkeypatch.delenv(name, raising=False)
    root = tmp_path / "fleet"
    make_bank(root / "mnemosyne" / "data" / "mnemosyne.db")
    make_bank(root / "profiles" / "keeper" / "mnemosyne" / "data" / "mnemosyne.db")
    make_bank(root / "profiles" / "keeper" / "browser" / "unusual-name.db", [("a", "b")])
    return root


@pytest.fixture
def locked(fleet):
    path = fleet / "profiles" / "keeper" / "browser" / "cache.db"
    conn = sqlite3.connect(path, isolation_level=None)
    conn.execute("CREATE TABLE t (x)")
    conn.execute("BEGIN EXCLUSIVE")
    yield path
    conn.close()


def exclude(monkeypatch, *entries):
    monkeypatch.setenv("MNEMOSYNE_FLEET_EXCLUDE", os.pathsep.join(str(e) for e in entries))


def probe(fleet):
    home = fleet / "profiles" / "keeper" / "mnemosyne" / "data" / "mnemosyne.db"
    return federation_handshake.probe_fleet(("a", "b"), home, fleet_root=fleet, retries=0)


def found(fleet):
    return {p.relative_to(fleet).as_posix() for p in fleet_census.discover_banks(fleet)}


def test_default_searches_everything_and_reports_nothing(fleet, locked):
    report = fleet_census.census(fleet)
    assert report["excluded"] == [] and report["unreadable"] and not report["bound_holds"]
    decision = probe(fleet)
    assert decision.refused
    assert "excluded_dirs" not in decision.audit_events()[-1]["metadata"]


def test_excluding_a_locked_subtree_clears_census_and_probe(fleet, locked, monkeypatch):
    exclude(monkeypatch, "profiles/keeper/browser")
    report = fleet_census.census(fleet)
    assert report["bound_holds"] and report["excluded"] == ["profiles/keeper/browser"]
    decision = probe(fleet)
    assert decision.proceed and not decision.failed
    metadata = decision.audit_events()[-1]["metadata"]
    assert metadata["excluded_dirs"] == ["profiles/keeper/browser"]
    json.dumps(metadata)


@pytest.mark.parametrize("spelling", ["relative", "absolute", "alias-absolute"])
def test_accepted_spellings(fleet, tmp_path, monkeypatch, spelling):
    alias = tmp_path / "alias"
    alias.symlink_to(fleet, target_is_directory=True)
    relative = "profiles/keeper/browser"
    entry = {"relative": relative + "/", "absolute": fleet / relative,
             "alias-absolute": alias / relative}[spelling]
    exclude(monkeypatch, "", entry, "")
    root = alias if spelling == "alias-absolute" else fleet
    assert fleet_census.resolve_exclusions(root) == [relative]
    assert len(fleet_census.discover_banks(root)) == 2
    assert fleet_census.census(root)["excluded"] == [relative]
    monkeypatch.setenv("MNEMOSYNE_FLEET_ROOT", str(root))
    home = fleet / "profiles" / "keeper" / "mnemosyne" / "data" / "mnemosyne.db"
    decision = federation_handshake.probe_fleet(("a", "b"), home)
    assert decision.excluded_dirs == [relative] and decision.proceed


@pytest.mark.parametrize("entry,reason", [
    (".", "not below the fleet root"), ("..", "'..' is not supported"),
    ("/", "not below the fleet root"), ("profiles/keeper/brow*", "globs"), ("odd[1]", "globs"),
    ("profiles/nope", "not a directory"), ("profiles/keeper/browser/unusual-name.db", "not a directory"),
    ("missing/../profiles/keeper", "'..' is not supported"), ("link/../profiles", "'..' is not supported"),
    ("mnemosyne", "holds the root or shared bank"), ("mnemosyne/data", "holds the root or shared bank"),
    ("link", "reached through a symlink"), ("loop", "not a directory"),
])
def test_an_unusable_entry_widens_the_search(fleet, monkeypatch, caplog, entry, reason):
    (fleet / "link").symlink_to(fleet / "profiles", target_is_directory=True)
    (fleet / "loop").symlink_to(fleet / "loop")
    make_bank(fleet / "odd[1]" / "mnemosyne.db")
    everything = found(fleet)
    exclude(monkeypatch, entry)
    with caplog.at_level(logging.WARNING):
        assert fleet_census.resolve_exclusions(fleet) == []
        assert found(fleet) == everything
    assert reason in caplog.text


@pytest.mark.parametrize("how", ["symlinked-out", "tilde-home"])
def test_the_root_bank_stays_protected(fleet, tmp_path, monkeypatch, how):
    bank = fleet / "mnemosyne" / "data" / "mnemosyne.db"
    if how == "symlinked-out":
        bank.rename(tmp_path / "moved.db")
        bank.symlink_to(tmp_path / "moved.db")
    else:
        monkeypatch.setenv("HOME", str(fleet))
        monkeypatch.setenv("MNEMOSYNE_HOME", "~/mnemosyne")
    exclude(monkeypatch, "mnemosyne")
    assert fleet_census.resolve_exclusions(fleet) == []


def test_an_explicit_shared_bank_protects_its_directory(fleet, monkeypatch):
    shared = make_bank(fleet / "surface" / "mnemosyne.db")
    exclude(monkeypatch, "surface")
    home = fleet / "profiles" / "keeper" / "mnemosyne" / "data" / "mnemosyne.db"
    decision = federation_handshake.probe_fleet(("a", "b"), home, fleet_root=fleet, shared_db=shared)
    assert decision.excluded_dirs == []


def test_shared_bank_directory_cannot_be_excluded(fleet, monkeypatch):
    make_bank(fleet / "surface" / "data" / "shared" / "mnemosyne.db")
    monkeypatch.setenv("MNEMOSYNE_SHARED_DB_PATH", str(fleet / "surface" / "data" / "shared" / "mnemosyne.db"))
    exclude(monkeypatch, "surface")
    assert fleet_census.resolve_exclusions(fleet) == []


def test_excluding_a_directory_keeps_a_distinct_case_only_peer(fleet, monkeypatch):
    peer = fleet / "profiles" / "keeper" / "Browser"
    if peer.exists():
        pytest.skip("requires a filesystem with distinct case-only siblings")
    make_bank(peer / "peer.db", [("a", "b")])
    # Reproduce Windows normcase on a host that permits case-only siblings.
    monkeypatch.setattr(os.path, "normcase", ntpath.normcase)
    exclude(monkeypatch, "profiles/keeper/browser")
    assert fleet_census.resolve_exclusions(fleet) == ["profiles/keeper/browser"]
    assert "profiles/keeper/Browser/peer.db" in found(fleet)
    assert "profiles/keeper/browser/unusual-name.db" not in found(fleet)


def alias_directory_stat(monkeypatch, alias, actual, *, descendants=True):
    """Simulate POSIX case-insensitive lookup without changing path spelling."""
    def with_alias(operation):
        def stat_with_alias(path, *args, **kwargs):
            if not isinstance(path, int):
                raw = os.fsdecode(path)
                if raw == str(alias) or (descendants and raw.startswith(str(alias) + os.sep)):
                    path = str(actual) + raw[len(str(alias)):]
            return operation(path, *args, **kwargs)

        return stat_with_alias

    monkeypatch.setattr(os, "stat", with_alias(os.stat))
    monkeypatch.setattr(os, "lstat", with_alias(os.lstat))


@pytest.mark.skipif(os.name == "nt", reason="models POSIX spelling-preserving resolution")
def test_protected_bank_directory_cannot_be_excluded_through_an_alias(fleet, monkeypatch):
    shared = make_bank(fleet / "surface" / "nested" / "bank.db")
    alias_directory_stat(monkeypatch, fleet / "Surface", shared.parent.parent)
    monkeypatch.setenv("MNEMOSYNE_SHARED_DB_PATH", str(fleet / "Surface" / "nested" / "bank.db"))
    exclude(monkeypatch, "surface", "profiles/keeper/browser")
    report = fleet_census.census(fleet)
    assert report["excluded"] == ["profiles/keeper/browser"]
    assert str(shared) in {bank["path"] for bank in report["banks"]}


@pytest.mark.skipif(os.name == "nt", reason="models POSIX spelling-preserving resolution")
def test_unprotected_directory_alias_uses_the_walk_spelling(fleet, monkeypatch):
    keeper = fleet / "profiles" / "keeper"
    alias_directory_stat(monkeypatch, keeper / "Browser", keeper / "browser")
    exclude(monkeypatch, "profiles/keeper/Browser")
    assert fleet_census.resolve_exclusions(fleet) == ["profiles/keeper/browser"]
    assert "profiles/keeper/browser/unusual-name.db" not in found(fleet)


def test_excluding_a_case_only_link_leaves_its_target_in_scope(fleet, monkeypatch):
    keeper = fleet / "profiles" / "keeper"
    link = keeper / "Browser"
    if link.exists():
        pytest.skip("requires a filesystem with distinct case-only siblings")
    link.symlink_to(keeper / "browser", target_is_directory=True)
    make_bank(keeper / "spare" / "spare.db")
    exclude(monkeypatch, "profiles/keeper/Browser", "profiles/keeper/spare")
    assert fleet_census.resolve_exclusions(fleet) == ["profiles/keeper/spare"]
    assert "profiles/keeper/browser/unusual-name.db" in found(fleet)


@pytest.mark.skipif(os.name == "nt", reason="models POSIX spelling-preserving resolution")
def test_alias_of_a_symlink_does_not_exclude_its_target(fleet, monkeypatch):
    keeper = fleet / "profiles" / "keeper"
    link = keeper / "linked"
    link.symlink_to(keeper / "browser", target_is_directory=True)
    alias_directory_stat(monkeypatch, keeper / "Linked", link)
    make_bank(keeper / "spare" / "spare.db")
    exclude(monkeypatch, "profiles/keeper/Linked", "profiles/keeper/spare")
    assert fleet_census.resolve_exclusions(fleet) == ["profiles/keeper/spare"]
    assert "profiles/keeper/browser/unusual-name.db" in found(fleet)


@pytest.mark.skipif(os.name == "nt", reason="models POSIX spelling-preserving resolution")
def test_ambiguous_directory_alias_does_not_narrow_the_search(fleet, monkeypatch):
    keeper = fleet / "profiles" / "keeper"
    peer = keeper / "peer"
    make_bank(peer / "peer.db")
    alias_directory_stat(monkeypatch, peer, keeper / "browser", descendants=False)
    alias_directory_stat(monkeypatch, keeper / "Browser", keeper / "browser")
    exclude(monkeypatch, "profiles/keeper/Browser")
    # The two entries report the same identity; no unique name can be picked.
    assert fleet_census.resolve_exclusions(fleet) == []
    assert {"profiles/keeper/peer/peer.db", "profiles/keeper/browser/unusual-name.db"} <= found(fleet)


def test_protected_metadata_error_does_not_narrow_the_search(fleet, monkeypatch, caplog):
    surface = fleet / "surface"
    shared = make_bank(surface / "bank.db")
    monkeypatch.setenv("MNEMOSYNE_SHARED_DB_PATH", str(shared))
    original_stat = os.stat

    def guarded_stat(path, *args, **kwargs):
        if path == str(surface):
            raise PermissionError("cannot stat protected directory")
        return original_stat(path, *args, **kwargs)

    monkeypatch.setattr(os, "stat", guarded_stat)
    exclude(monkeypatch, "profiles/keeper/browser")
    assert fleet_census.resolve_exclusions(fleet) == []
    assert "PermissionError" in caplog.text


def test_explicit_banks_are_neither_filtered_nor_reported(fleet, monkeypatch):
    bank = fleet / "profiles" / "keeper" / "browser" / "unusual-name.db"
    exclude(monkeypatch, "profiles/keeper/browser")
    report = fleet_census.census(fleet, banks=[bank])
    assert report["banks_scanned"] == 1 and report["excluded"] == []
    home = fleet / "profiles" / "keeper" / "mnemosyne" / "data" / "mnemosyne.db"
    decision = federation_handshake.probe_fleet(("a", "b"), home, fleet_root=fleet, banks=[bank])
    assert decision.federated and decision.excluded_dirs == []


@pytest.mark.parametrize("how", ["alias-and-symlinked-out", "explicit-symlinked-out"])
def test_a_symlinked_bank_still_protects_its_directory(fleet, tmp_path, monkeypatch, how):
    outside = make_bank(tmp_path / "outside.db")
    (fleet / "surface").mkdir()
    link = fleet / "surface" / "mnemosyne.db"
    link.symlink_to(outside)
    exclude(monkeypatch, "surface")
    home = fleet / "profiles" / "keeper" / "mnemosyne" / "data" / "mnemosyne.db"
    if how == "explicit-symlinked-out":
        decision = federation_handshake.probe_fleet(("a", "b"), home, fleet_root=fleet, shared_db=link)
        assert decision.excluded_dirs == []
    else:
        alias = tmp_path / "alias"
        alias.symlink_to(fleet, target_is_directory=True)
        monkeypatch.setenv("MNEMOSYNE_SHARED_DB_PATH", str(alias / "surface" / "mnemosyne.db"))
        assert fleet_census.resolve_exclusions(fleet) == []


@pytest.mark.parametrize("name", ["MNEMOSYNE_HOME", "MNEMOSYNE_SHARED_DB_PATH"])
def test_an_unexpandable_bank_setting_excludes_nothing_without_raising(fleet, monkeypatch, name):
    monkeypatch.setenv(name, "~no-such-user-for-this-test/x")
    exclude(monkeypatch, "profiles/keeper/browser")
    applied = fleet_census.resolve_exclusions(fleet)
    # MNEMOSYNE_HOME is used unexpanded, so only the shared path cannot be named.
    assert applied == ([] if name == "MNEMOSYNE_SHARED_DB_PATH" else ["profiles/keeper/browser"])


@pytest.mark.parametrize("hops", [1, 2])
def test_a_bank_behind_a_linked_folder_and_file_protects_every_folder_on_the_way(
        fleet, tmp_path, monkeypatch, hops):
    target = make_bank(tmp_path / "outside.db")
    folders = ["surface", "middle"][:hops]
    for name in reversed(folders):
        (fleet / name).mkdir()
        (fleet / name / "mnemosyne.db").symlink_to(target)
        target = fleet / name / "mnemosyne.db"
    (fleet / "surface-alias").symlink_to(fleet / "surface", target_is_directory=True)
    monkeypatch.setenv("MNEMOSYNE_SHARED_DB_PATH", str(fleet / "surface-alias" / "mnemosyne.db"))
    for name in folders:
        exclude(monkeypatch, name, "profiles/keeper/browser")
        assert fleet_census.resolve_exclusions(fleet) == ["profiles/keeper/browser"]


@pytest.mark.skipif(os.name == "nt", reason="Windows drops trailing spaces from names")
def test_whitespace_is_part_of_a_folder_name(fleet, monkeypatch):
    make_bank(fleet / "browser" / "real.db")
    (fleet / "browser ").mkdir()
    exclude(monkeypatch, "browser ", "   ")
    assert fleet_census.resolve_exclusions(fleet) == ["browser "]
    assert "browser/real.db" in found(fleet)


@pytest.mark.parametrize("links,setting,folder", [
    # a chain of linked folders
    ({"a/link1": "../b/link2", "b/link2": "OUT"}, "a/link1/mnemosyne.db", "b"),
    # a file link that leads through a linked folder
    ({"a/mnemosyne.db": "../b/dir/mnemosyne.db", "b/dir": "OUT"}, "a/mnemosyne.db", "b"),
    # ".." after a linked folder is the target's parent, not the link's
    ({"a/dir": "../real/sub"}, "a/dir/../mnemosyne.db", "real"),
    # "//" names the same directory as "/"
    ({"a/link": "/ROOT/b/dir", "b/dir": "OUT"}, "a/link/mnemosyne.db", "b"),
])
def test_every_folder_on_the_way_to_a_bank_is_protected(
        fleet, tmp_path, monkeypatch, links, setting, folder):
    out = tmp_path / "out"
    make_bank(out / "mnemosyne.db")
    (fleet / "real" / "sub").mkdir(parents=True)
    make_bank(fleet / "real" / "mnemosyne.db")
    for name, target in links.items():
        link = fleet / name
        link.parent.mkdir(exist_ok=True)
        link.symlink_to(out if target == "OUT" else target.replace("/ROOT", f"/{fleet}"))
    monkeypatch.setenv("MNEMOSYNE_SHARED_DB_PATH", f"{fleet}/{setting}")
    exclude(monkeypatch, folder, "profiles/keeper/browser")
    assert fleet_census.resolve_exclusions(fleet) == ["profiles/keeper/browser"]


def test_a_looping_bank_link_excludes_nothing(fleet, monkeypatch):
    (fleet / "loop.db").symlink_to(fleet / "loop.db")
    monkeypatch.setenv("MNEMOSYNE_SHARED_DB_PATH", str(fleet / "loop.db"))
    exclude(monkeypatch, "profiles/keeper/browser")
    assert fleet_census.resolve_exclusions(fleet) == []


@pytest.mark.parametrize("link,plain", [
    ("\\\\?\\UNC\\server\\share\\bank", "\\\\server\\share\\bank"),
    ("\\\\?\\C:\\fleet\\bank", "C:\\fleet\\bank"),
    ("../bank", "../bank"),
])
def test_extended_length_link_targets_are_unprefixed(link, plain):
    assert fleet_census._plain_target(link) == plain

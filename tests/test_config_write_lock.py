"""Concurrent config.yaml writers do not drop each other's settings (#1536)."""

import errno
import os
import stat
import struct
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from mnemosyne.core import config as config_module
from mnemosyne.core.config import DEFAULTS, MnemosyneConfig

ACCESS = "system.posix_acl_access"
REPO = Path(__file__).resolve().parents[1]
posix_only = pytest.mark.skipif(os.name == "nt", reason="needs POSIX files")

# One writer in its own process. It stops between its read and its write until
# the other writer has either read too (no lock: both now hold the old file) or
# is seen waiting for the lock. Without a lock "first" writes before "second",
# so the keys of "first" are always lost. Nothing depends on timing: a meeting
# that never happens ends in an error, not in a pass.
WRITER = """
import os, sys, time
from pathlib import Path
from mnemosyne.core import config as config_module

path, me, operation = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
other = {"first": "second", "second": "first"}[me]
marks = path.parent / "marks"
sleep, write = time.sleep, config_module._atomic_config_write

def wait_for(*names):
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        for name in names:
            if (marks / name).exists():
                return name
        sleep(0.005)
    sys.exit(f"{me} never saw {names}")

def waiting(seconds):
    (marks / f"{me}.waiting").touch()
    sleep(seconds)

met = False

def write_after_meeting(target):
    global met
    if not met:
        met = True
        (marks / f"{me}.read").touch()
        seen = wait_for(f"{other}.waiting", f"{other}.read")
        if seen == f"{other}.read" and me == "second":
            wait_for(f"{other}.done")
    return write(target)

time.sleep = waiting
config_module._atomic_config_write = write_after_meeting
config = config_module.MnemosyneConfig(config_path=path)
if operation == "set":
    config.set(me, 1)
elif operation == "set_many":
    config.set_many({me: 1, me + "_too": 1})
elif operation == "migrate":
    config.migrate_from_env()
else:
    config.ensure_seeded()
(marks / f"{me}.done").touch()
"""


def _start(script, *args, **env):
    return subprocess.Popen(
        [sys.executable, "-c", script, *map(str, args)],
        cwd=REPO,
        env={**os.environ, "PYTHONPATH": str(REPO), **env},
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def _finish(process):
    try:
        out, err = process.communicate(timeout=90)
    finally:
        process.kill()
    assert process.returncode == 0, out + err


def _values(path):
    return yaml.safe_load(path.read_text(encoding="utf-8"))


@pytest.fixture
def config_file(tmp_path):
    return tmp_path / "config.yaml"


@pytest.fixture
def no_wait(monkeypatch):
    monkeypatch.setattr(config_module, "_CONFIG_LOCK_TIMEOUT_SECONDS", 0.05)


def _race(path, first, second):
    (path.parent / "marks").mkdir()
    migrated = {"MNEMOSYNE_EP_LIMIT": "7", "MNEMOSYNE_SP_MAX": "8"}
    writers = [
        _start(WRITER, path, me, operation, **(migrated if operation == "migrate" else {}))
        for me, operation in (("first", first), ("second", second))
    ]
    try:
        for writer in writers:
            _finish(writer)
    finally:
        for writer in writers:
            writer.kill()
    waited = [m.name for m in (path.parent / "marks").glob("*.waiting")]
    return _values(path), waited


@pytest.mark.parametrize(
    ("first", "second", "expected"),
    [
        ("set", "set", {"first": 1, "second": 1}),
        ("set_many", "set_many", {"first": 1, "first_too": 1, "second": 1, "second_too": 1}),
        ("migrate", "set", {"ep_limit": "7", "sp_max": "8", "second": 1}),
        ("set", "migrate", {"ep_limit": "7", "sp_max": "8", "first": 1}),
    ],
)
def test_two_processes_keep_each_others_keys(config_file, monkeypatch, first, second, expected):
    for name in config_module.ENV_VAR_MAP.values():
        monkeypatch.delenv(name, raising=False)
    config_file.write_text("before: 0\n", encoding="utf-8")

    values, waited = _race(config_file, first, second)

    assert values == {"before": 0, **expected}
    assert len(waited) == 1  # they did overlap, and one waited for the other


def test_seeding_does_not_overwrite_a_config_created_meanwhile(config_file, monkeypatch):
    for name in config_module.ENV_VAR_MAP.values():
        monkeypatch.delenv(name, raising=False)

    values, waited = _race(config_file, "set", "seed")

    assert values.pop("first") == 1
    # Either the other writer created the file, or the seed came first.
    assert values in ({}, DEFAULTS)
    assert len(waited) == 1


def test_seeding_looks_again_once_it_has_the_lock(config_file, monkeypatch):
    config = MnemosyneConfig(config_path=config_file)
    waiting = threading.Event()
    sleep = config_module.time.sleep
    monkeypatch.setattr(config_module.time, "sleep", lambda s: waiting.set() or sleep(s))
    seeding = threading.Thread(target=config.ensure_seeded)

    with config_module._config_write_lock(config_file):
        seeding.start()  # finds no file, then waits for the lock
        assert waiting.wait(30)
        config_file.write_text("a: 1\n", encoding="utf-8")
    seeding.join()

    assert _values(config_file) == {"a": 1}
    assert config.get("a") == 1


@pytest.mark.parametrize("shared", [True, False], ids=["one-instance", "own-instances"])
def test_threads_keep_each_others_keys(config_file, shared):
    instance = MnemosyneConfig(config_path=config_file)
    barrier = threading.Barrier(6)
    errors = []

    def save(number):
        config = instance if shared else MnemosyneConfig(config_path=config_file)
        barrier.wait()
        try:
            for index in range(5):
                config.set(f"key_{number}_{index}", index)
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=save, args=(n,)) for n in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert errors == []
    assert len(_values(config_file)) == 30


@pytest.mark.parametrize("operation", ["set", "set_many", "migrate", "seed"])
def test_no_writer_goes_on_without_the_lock(config_file, monkeypatch, no_wait, operation):
    monkeypatch.setenv("MNEMOSYNE_EP_LIMIT", "7")
    if operation != "seed":
        config_file.write_text("a: 1\n", encoding="utf-8")
    config = MnemosyneConfig(config_path=config_file)

    with config_module._config_write_lock(config_file):
        with pytest.raises(config_module.ConfigLockError, match=r"config\.yaml\.lock"):
            {
                "set": lambda: config.set("a", 2),
                "set_many": lambda: config.set_many({"a": 2}),
                "migrate": config.migrate_from_env,
                "seed": config.ensure_seeded,
            }[operation]()

    if operation == "seed":
        assert not config_file.exists()
    else:
        assert _values(config_file) == {"a": 1}


def test_migration_is_one_write(config_file, monkeypatch):
    monkeypatch.setenv("MNEMOSYNE_EP_LIMIT", "7")
    monkeypatch.setenv("MNEMOSYNE_SP_MAX", "8")
    writes = []
    write = config_module._atomic_config_write
    monkeypatch.setattr(
        config_module, "_atomic_config_write", lambda path: writes.append(path) or write(path)
    )

    migrated = MnemosyneConfig(config_path=config_file).migrate_from_env()

    assert {"ep_limit", "sp_max"} <= set(migrated)
    assert len(writes) == 1


def test_failed_write_releases_the_lock(config_file, monkeypatch, no_wait):
    config = MnemosyneConfig(config_path=config_file)
    config.set("a", 1)

    def failing(*args, **kwargs):
        raise RuntimeError("write failed")

    with monkeypatch.context() as patch:
        patch.setattr(yaml, "dump", failing)
        with pytest.raises(RuntimeError, match="write failed"):
            config.set("a", 2)

    config.set("b", 1)
    assert _values(config_file) == {"a": 1, "b": 1}


def test_unreadable_config_is_refused_and_releases_the_lock(config_file, monkeypatch, no_wait):
    monkeypatch.setenv("MNEMOSYNE_EP_LIMIT", "7")
    broken = "llm_enabled: false\nbroken: [unclosed\n"
    config_file.write_text(broken, encoding="utf-8")
    config = MnemosyneConfig(config_path=config_file)

    for write in (lambda: config.set("a", 1), config.migrate_from_env):
        with pytest.raises(config_module.ConfigReadError):
            write()
        assert config_file.read_text(encoding="utf-8") == broken

    config_file.write_text("llm_enabled: false\n", encoding="utf-8")
    config.set("a", 1)
    assert _values(config_file) == {"llm_enabled": False, "a": 1}


def test_killed_writer_releases_the_lock(config_file, monkeypatch):
    config = MnemosyneConfig(config_path=config_file)
    holder = _start(
        "import sys, time\n"
        "from pathlib import Path\n"
        "from mnemosyne.core.config import _config_write_lock\n"
        "with _config_write_lock(Path(sys.argv[1])):\n"
        "    print('locked', flush=True)\n"
        "    time.sleep(600)\n",
        config_file,
    )
    try:
        assert holder.stdout.readline().strip() == "locked"
        with monkeypatch.context() as patch:
            patch.setattr(config_module, "_CONFIG_LOCK_TIMEOUT_SECONDS", 0.05)
            with pytest.raises(config_module.ConfigLockError):
                config.set("a", 1)
    finally:
        holder.kill()
        holder.communicate()

    config.set("a", 1)
    assert _values(config_file) == {"a": 1}


def test_symlinked_config_is_locked_next_to_its_target(tmp_path, no_wait):
    for name in ("shared", "home"):
        (tmp_path / name).mkdir()
    target = tmp_path / "shared" / "config.yaml"
    target.write_text("a: 1\n", encoding="utf-8")
    link = tmp_path / "home" / "config.yaml"
    try:
        link.symlink_to(target)
    except OSError:
        pytest.skip("symlinks are not available")

    with config_module._config_write_lock(target):
        with pytest.raises(config_module.ConfigLockError):
            MnemosyneConfig(config_path=link).set("a", 2)
    MnemosyneConfig(config_path=link).set("b", 2)

    assert link.is_symlink()
    assert _values(target) == {"a": 1, "b": 2}
    assert [p.name for p in link.parent.iterdir()] == ["config.yaml"]
    assert {p.name for p in target.parent.iterdir()} == {"config.yaml", "config.yaml.lock"}


@pytest.mark.parametrize("code", [errno.EINVAL, errno.ENOLCK], ids=["EINVAL", "ENOLCK"])
def test_unsupported_locking_refuses_the_write_at_once(config_file, monkeypatch, code):
    config_file.write_text("a: 1\n", encoding="utf-8")

    def unsupported(*args):
        raise OSError(code, "locking is not supported")

    if os.name == "nt":
        import msvcrt

        monkeypatch.setattr(msvcrt, "locking", unsupported)
    else:
        import fcntl

        monkeypatch.setattr(fcntl, "flock", unsupported)
    monkeypatch.setattr(config_module.time, "sleep", lambda _: pytest.fail("waited"))

    with pytest.raises(config_module.ConfigLockError, match="not supported"):
        MnemosyneConfig(config_path=config_file).set("a", 2)

    assert _values(config_file) == {"a": 1}


@pytest.mark.parametrize(
    "command", [["config", "set", "a", "2"], ["config", "migrate"], ["profile", "apply", "speed"]]
)
def test_cli_says_why_nothing_was_saved(tmp_path, monkeypatch, capsys, no_wait, command):
    from mnemosyne import cli

    monkeypatch.setenv("MNEMOSYNE_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(cli, "DATA_DIR", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["mnemosyne", *command])

    with config_module._config_write_lock(tmp_path / "config.yaml"):
        with pytest.raises(SystemExit) as stopped:
            cli.run_cli()

    output = capsys.readouterr()
    assert stopped.value.code == 1
    assert "Not writing" in output.err
    assert "another writer is holding it" in output.err
    assert "Traceback" not in output.err
    assert output.out == ""
    assert not (tmp_path / "config.yaml").exists()


def test_apply_profile_returns_the_lock_error(config_file, no_wait):
    from mnemosyne.core.profiles import apply_profile

    with config_module._config_write_lock(config_file):
        applied, errors = apply_profile("speed", config_path=config_file)

    assert not applied
    assert len(errors) == 1
    assert errors[0].startswith("Not writing")
    assert not config_file.exists()


def test_lock_error_after_seeding_does_not_say_that_nothing_was_saved(config_file, no_wait):
    config = MnemosyneConfig(config_path=config_file)
    config.ensure_seeded()

    with config_module._config_write_lock(config_file):
        with pytest.raises(config_module.ConfigLockError) as refused:
            config.set("a", 1)

    assert config_file.exists()
    assert "The change was not saved" in str(refused.value)
    assert "Nothing" not in str(refused.value)


def test_lock_is_not_inherited_by_child_programs(config_file, monkeypatch):
    seen = []
    lock = config_module._try_lock
    monkeypatch.setattr(
        config_module, "_try_lock", lambda fd: seen.append(os.get_inheritable(fd)) or lock(fd)
    )

    MnemosyneConfig(config_path=config_file).set("a", 1)

    assert seen == [False]


@posix_only
def test_a_lock_on_a_deleted_file_does_not_count(config_file, monkeypatch, no_wait):
    lock_path = config_file.with_name("config.yaml.lock")
    lock = config_module._try_lock
    deleted = []

    def deleting(fd):
        lock(fd)
        if not deleted:
            deleted.append(True)
            lock_path.unlink()

    monkeypatch.setattr(config_module, "_try_lock", deleting)

    with config_module._config_write_lock(config_file):
        assert lock_path.exists()
        with pytest.raises(config_module.ConfigLockError):
            MnemosyneConfig(config_path=config_file).set("a", 1)


@posix_only
@pytest.mark.parametrize(
    ("folder", "expected"),
    [(0o700, 0o600), (0o755, 0o600), (0o775, 0o660), (0o2770, 0o660), (0o1777, 0o666)],
    ids=oct,
)
def test_lock_file_is_open_to_the_writers_of_the_folder(config_file, folder, expected):
    os.chmod(config_file.parent, folder)
    previous_umask = os.umask(0o077)
    try:
        MnemosyneConfig(config_path=config_file).set("a", 1)
    finally:
        os.umask(previous_umask)

    lock = os.stat(config_file.with_name("config.yaml.lock"))
    assert stat.S_IMODE(lock.st_mode) == expected
    assert lock.st_gid == os.stat(config_file.parent).st_gid


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="needs Linux POSIX ACLs")
def test_lock_file_follows_the_acl_of_the_folder(config_file):
    def acl(*entries):
        packed = (struct.pack("<HHI", tag, perm, who) for tag, perm, who in entries)
        return struct.pack("<I", 2) + b"".join(packed)

    # owner, a user who may write, a user who may only look, group, mask, others
    none = 0xFFFFFFFF
    who = ((0x01, none), (0x02, 65533), (0x02, 65534), (0x04, none), (0x10, none), (0x20, none))
    folder = config_file.parent
    try:
        os.setxattr(folder, ACCESS, acl(*((t, p, w) for (t, w), p in zip(who, (7, 7, 5, 5, 7, 5)))))
    except OSError as exc:
        if exc.errno in (errno.ENOTSUP, errno.EOPNOTSUPP):
            pytest.skip("filesystem without POSIX ACLs")
        raise

    MnemosyneConfig(config_path=config_file).set("a", 1)

    shared = os.getxattr(folder / "config.yaml.lock", ACCESS)
    assert shared == acl(*((t, p, w) for (t, w), p in zip(who, (6, 6, 0, 0, 6, 0))))


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="needs Linux POSIX ACLs")
@pytest.mark.parametrize(
    ("folder", "owner", "group", "others"),
    [(0o755, 6, 0, 0), (0o775, 6, 6, 0), (0o777, 6, 6, 6), (0o707, 6, 0, 6)],
    ids=["755", "775", "777", "707"],
)
def test_folder_owner_and_group_can_use_a_lock_they_do_not_own(
    config_file, monkeypatch, folder, owner, group, others
):
    real = os.stat(config_file.parent)
    foreign = SimpleNamespace(
        st_mode=stat.S_IFDIR | folder, st_uid=real.st_uid + 1, st_gid=real.st_gid + 1
    )

    class Folder(type(Path())):
        def stat(self, **kwargs):
            return foreign

    def refused(*args):
        raise PermissionError(errno.EPERM, "not the owner")

    monkeypatch.setattr(os, "fchown", refused)
    lock_path = config_file.with_name("config.yaml.lock")
    lock_path.touch()
    fd = os.open(lock_path, os.O_RDWR)
    try:
        config_module._share_lock_file(fd, Folder(config_file.parent))
    finally:
        os.close(fd)

    try:
        acl = os.getxattr(lock_path, ACCESS)
    except OSError:
        pytest.skip("filesystem without POSIX ACLs")
    entries = {(tag, who): perm for tag, perm, who in struct.iter_unpack("<HHI", acl[4:])}
    none = 0xFFFFFFFF
    assert entries == {
        (0x01, none): 6,
        (0x02, foreign.st_uid): owner,
        (0x04, none): others,
        (0x08, foreign.st_gid): group,
        (0x10, none): 6,
        (0x20, none): others,
    }


@posix_only
def test_lock_file_opened_read_only_is_enough(config_file):
    lock_path = config_file.with_name("config.yaml.lock")
    lock_path.touch()
    os.chmod(lock_path, 0o444)

    MnemosyneConfig(config_path=config_file).set("a", 1)

    assert _values(config_file) == {"a": 1}
    assert stat.S_IMODE(os.stat(lock_path).st_mode) == 0o444


@posix_only
@pytest.mark.parametrize("planted", ["symlink", "dangling", "pipe", "folder"])
def test_planted_lock_path_is_refused(config_file, monkeypatch, planted):
    lock_path = config_file.with_name("config.yaml.lock")
    victim = config_file.with_name("victim")
    if planted == "pipe":
        os.mkfifo(lock_path)
    elif planted == "folder":
        lock_path.mkdir()
    else:
        lock_path.symlink_to(victim)
        if planted == "symlink":
            victim.write_text("keep", encoding="utf-8")
    monkeypatch.setattr(config_module.time, "sleep", lambda _: pytest.fail("waited"))

    with pytest.raises(config_module.ConfigLockError, match=r"config\.yaml\.lock"):
        MnemosyneConfig(config_path=config_file).set("a", 1)

    assert not config_file.exists()
    assert victim.exists() == (planted == "symlink")


@posix_only
@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root may do anything")
@pytest.mark.parametrize("case", ["read-only folder", "lock of another user"])
def test_missing_permission_is_named(config_file, monkeypatch, no_wait, case):
    config_file.write_text("a: 1\n", encoding="utf-8")
    lock_path = config_file.with_name("config.yaml.lock")
    if case == "read-only folder":
        os.chmod(config_file.parent, 0o500)
        reason = "cannot create the lock file"
        monkeypatch.setattr(config_module.time, "sleep", lambda _: pytest.fail("waited"))
    else:
        lock_path.touch()
        os.chmod(lock_path, 0)
        reason = "this user may not open it"
    try:
        with pytest.raises(config_module.ConfigLockError, match=reason):
            MnemosyneConfig(config_path=config_file).set("a", 2)
    finally:
        os.chmod(config_file.parent, 0o700)

    assert _values(config_file) == {"a": 1}

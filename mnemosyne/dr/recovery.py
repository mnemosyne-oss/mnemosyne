"""
Mnemosyne Disaster Recovery System

Comprehensive backup, restore, and integrity verification for Mnemosyne.
"""

import contextlib
import gzip
import io
import os
from typing import Iterator, List, Optional, Set, Tuple
import json
import hashlib
import logging
import re
import shutil
import sqlite3
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict

logger = logging.getLogger(__name__)


class _RestoreRefusedError(RuntimeError):
    """An unusable backup or unsafe target deliberately refused by restore."""


class _RestoreTargetRefusedError(_RestoreRefusedError):
    """A target condition that an older backup cannot resolve."""


# Windows refuses to rename over a file that is open, and the default restore
# has to keep its writer lock on an existing target open through the rename
# (#1600). There, the default restore only writes to a path with no database.
_WINDOWS = sys.platform == "win32"


class _WindowsExistingTargetError(_RestoreTargetRefusedError):
    """Default restore over an existing database on Windows.

    The message is fixed and names no path, so the CLI can print it.
    """

    def __init__(self) -> None:
        super().__init__(
            "On Windows, restore does not replace an existing database, and "
            "this one was left unchanged. Restore to a new path instead: run "
            "'mnemosyne restore <backup>' with MNEMOSYNE_DATA_DIR set to a "
            "fresh directory and MNEMOSYNE_BANK unset. To replace a WAL-mode "
            "database, stop every process that uses it and run "
            "'mnemosyne restore --offline <backup>'."
        )


def get_default_paths():
    """Get default Mnemosyne paths.

    These MUST resolve to the same location the live store uses (see
    ``mnemosyne.core.beam``), or backup/restore -- and ``mnemosyne reindex``'s
    auto-backup -- operate on a different database than the one in use. The
    precedence mirrors beam:

    * data dir: ``MNEMOSYNE_DATA_DIR`` if set, else
      ``$HERMES_HOME/mnemosyne/data`` (``HERMES_HOME`` defaults to ``~/.hermes``).
    * backups: ``MNEMOSYNE_BACKUP_DIR`` if set, else a ``backups`` dir alongside
      the data dir.

    Previously this hardcoded ``~/.mnemosyne/data``, which disagreed with the
    store whenever ``MNEMOSYNE_DATA_DIR`` or ``HERMES_HOME`` was set, so
    operations failed with "Database not found".
    """
    if os.environ.get("MNEMOSYNE_DATA_DIR"):
        data_dir = Path(os.environ["MNEMOSYNE_DATA_DIR"])
    else:
        root = Path(os.environ.get("HERMES_HOME", Path.home() / ".hermes"))
        data_dir = root / "mnemosyne" / "data"
    backup_dir = Path(
        os.environ.get("MNEMOSYNE_BACKUP_DIR", data_dir.parent / "backups")
    )
    db_path = data_dir / "mnemosyne.db"
    return data_dir, backup_dir, db_path


_STORE_DIGEST_CHARS = 32
_STORE_BACKUPS_DIRNAME = "stores"


def _resolved(path: Path) -> Path:
    return Path(path).expanduser().resolve()


def _store_backup_dir(db_path: Path, backup_root: Path, default_db: Path) -> Path:
    """Return the directory for automatic backups of ``db_path``.

    The default store keeps ``backup_root``. Any other store gets its own
    subdirectory named after its file stem and a digest of its resolved path,
    so backups of different stores never share a directory or a filename.
    """
    source = _resolved(db_path)
    if source == _resolved(default_db):
        return backup_root
    digest = hashlib.sha256(os.fsencode(str(source))).hexdigest()[:_STORE_DIGEST_CHARS]
    return backup_root / _STORE_BACKUPS_DIRNAME / f"{source.stem}-{digest}"


def _allocate_unique_backup_path(backup_dir: Path, timestamp: str) -> tuple[Path, Path, Path]:
    """Atomically allocate a unique backup filename and private staging paths.

    Uses ``O_CREAT | O_EXCL`` on a hidden reservation file and private staging
    paths so in-progress backups are never visible to ``rotate_backups()``,
    ``list_backups()``, or other glob consumers until fully published. A name
    that is already taken gets a numbered ``_01`` to ``_99`` suffix instead of
    being replaced.
    """
    import secrets

    suffix = ""
    for attempt in range(100):
        name = f"mnemosyne_backup_{timestamp}{suffix}.db.gz"
        final_path = backup_dir / name
        reservation = backup_dir / f".{name}.reserve"
        staged_path = backup_dir / f".{name}.staging-{os.getpid()}-{secrets.token_hex(4)}"

        if final_path.exists():
            suffix = f"_{attempt + 1:02d}"
            continue

        try:
            fd = os.open(str(reservation), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            os.close(fd)
        except FileExistsError:
            suffix = f"_{attempt + 1:02d}"
            continue

        if final_path.exists():
            try:
                reservation.unlink()
            except OSError:
                pass
            suffix = f"_{attempt + 1:02d}"
            continue

        try:
            fd = os.open(str(staged_path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            os.close(fd)
            return final_path, staged_path, reservation
        except BaseException:
            try:
                reservation.unlink()
            except OSError:
                pass
            raise
    raise RuntimeError(f"Could not allocate a unique backup filename in {backup_dir}")


def _file_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for chunk in iter(lambda: source.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _unique_staged_path(db_path: Path) -> Path:
    """A staged-restore path unique per invocation, so concurrent restores to
    the same target cannot clobber each other's staging file."""
    import secrets

    token = secrets.token_hex(4)
    return db_path.with_name(f"{db_path.name}.{os.getpid()}.{token}.restore_staged")


def _fsync_dir(path: Path) -> None:
    """fsync a directory so rename/replace metadata reaches durable storage.

    Platforms without ``os.O_DIRECTORY`` (Windows) cannot open a directory
    for fsync, so the call is skipped there instead of raising after the
    caller has already published its files.
    """
    directory_flag = getattr(os, "O_DIRECTORY", None)
    if directory_flag is None:
        return
    try:
        fd = os.open(str(path), os.O_RDONLY | directory_flag)
    except (OSError, ValueError):
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _flush_and_fsync(handle) -> None:
    """Flush a file object opened for writing and fsync its own descriptor.

    Windows maps ``os.fsync`` to ``FlushFileBuffers``, which needs a handle
    with write access, so a staged file is synced through the handle that
    wrote it rather than through a read-only reopen.
    """
    handle.flush()
    os.fsync(handle.fileno())


def _sqlite_ro_uri(db_path: Path) -> str:
    """Return a percent-encoded ``?mode=ro`` URI for *db_path*.

    Raw f-string splicing lets a path containing ``?``, ``#`` or ``%`` select a
    different file or silently drop ``mode=ro`` (each backup then capturing an
    unnamed read-write connection). ``Path.as_uri()`` percent-encodes the
    reserved characters, so the query string actually applies. Absolute paths
    only — callers always hand the function a resolved config-driven path.
    """
    return str(Path(db_path).absolute().as_uri()) + "?mode=ro"


def create_backup(db_path: Optional[Path] = None, backup_dir: Optional[Path] = None, format: Optional[str] = None) -> Dict:
    """
    Create a compressed backup of the database.

    Without ``backup_dir``, backups of the default database go to the default
    backup directory and backups of any other database go to its own
    ``stores/<stem>-<digest>`` subdirectory there. Backup names carry
    microseconds and are never overwritten.

    By default, backups serialize an online snapshot into a binary SQLite archive
    (``format='sqlite3'``), preserving FTS5 and vec0 virtual tables (#640).
    Legacy text SQL dump format is available via ``format='sql'`` or environment
    variable ``MNEMOSYNE_BACKUP_FORMAT=sql``.

    Returns:
        Dict with backup_path, size, checksum, timestamp and source_db
    """
    _, default_backup_dir, default_db = get_default_paths()
    db_path = db_path or default_db
    if backup_dir is None:
        backup_dir = _store_backup_dir(db_path, default_backup_dir, default_db)

    if not db_path.exists():
        raise FileNotFoundError(f"Database not found: {db_path}")

    backup_dir.mkdir(parents=True, exist_ok=True)

    raw_format = format if format is not None else os.environ.get("MNEMOSYNE_BACKUP_FORMAT")
    if raw_format is None:
        target_format = "sqlite3"
    else:
        target_format = raw_format.strip().lower()
        if target_format not in ("sqlite3", "sql"):
            raise ValueError(
                f"Invalid backup format: {raw_format!r}. Expected 'sqlite3' or 'sql'."
            )

    now = datetime.now()
    timestamp = now.strftime("%Y%m%d_%H%M%S")
    backup_path, staged_backup_path, reservation_path = _allocate_unique_backup_path(
        backup_dir, now.strftime("%Y%m%d_%H%M%S_%f")
    )
    meta_path = backup_path.with_suffix(".gz.json")
    staged_meta_path = staged_backup_path.with_suffix(".gz.json")

    staged_sqlite = None
    try:
        if target_format == "sqlite3":
            # Use sqlite3 online backup API to copy into a private temporary file
            # database, then gzip the resulting SQLite database bytes.
            # sqlite3.backup() is lock-aware (acquires read-lock), includes
            # uncommitted WAL frames, is atomic, and preserves FTS5/vec0
            # virtual tables without iterdump syntax conflicts (#640).
            staged_sqlite = staged_backup_path.with_suffix(".tmp.db")
            sqlite_fd = os.open(str(staged_sqlite), os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600)
            os.close(sqlite_fd)
            src = sqlite3.connect(_sqlite_ro_uri(db_path), uri=True)
            try:
                _load_sqlite_vec(src)
                dst = sqlite3.connect(str(staged_sqlite))
                try:
                    _load_sqlite_vec(dst)
                    src.backup(dst)
                finally:
                    dst.close()
            finally:
                src.close()

            with open(staged_sqlite, "rb") as raw_in:
                dump_bytes = raw_in.read()
            try:
                staged_sqlite.unlink()
            except OSError:
                pass
            staged_sqlite = None
        else:
            # Legacy text SQL dump format via iterdump()
            src = sqlite3.connect(_sqlite_ro_uri(db_path), uri=True)
            try:
                _load_sqlite_vec(src)
                dst = sqlite3.connect(":memory:")
                try:
                    _load_sqlite_vec(dst)
                    src.backup(dst)
                    buf = io.BytesIO()
                    for line in dst.iterdump():
                        buf.write((line + "\n").encode("utf-8"))
                finally:
                    dst.close()
            finally:
                src.close()
            dump_bytes = buf.getvalue()

        with open(staged_backup_path, "wb") as raw_out:
            with gzip.GzipFile(fileobj=raw_out, mode="wb") as f_out:
                f_out.write(dump_bytes)
            _flush_and_fsync(raw_out)

        # Calculate checksums. ``dump_checksum`` covers the decompressed payload
        # so restore can detect corruption that survives gzip decompression.
        db_checksum = _file_sha256(db_path)[:16]
        backup_checksum = _file_sha256(staged_backup_path)[:16]
        dump_checksum = hashlib.sha256(dump_bytes).hexdigest()

        # Create metadata
        metadata = {
            "timestamp": timestamp,
            "original_size": db_path.stat().st_size,
            "backup_size": staged_backup_path.stat().st_size,
            "db_checksum": db_checksum,
            "backup_checksum": backup_checksum,
            "dump_checksum": dump_checksum,
            "compressed": True,
            "format": target_format,
            "source_db": str(_resolved(db_path)),
        }

        # Save metadata to staging path with mode 0600 then publish both atomically
        meta_fd = os.open(str(staged_meta_path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        os.close(meta_fd)
        with open(staged_meta_path, "w") as f:
            json.dump(metadata, f, indent=2)
            _flush_and_fsync(f)

        try:
            os.chmod(staged_backup_path, 0o600)
            os.chmod(staged_meta_path, 0o600)
        except OSError:
            pass

        os.replace(staged_meta_path, meta_path)
        os.replace(staged_backup_path, backup_path)
        try:
            os.chmod(backup_path, 0o600)
            os.chmod(meta_path, 0o600)
        except OSError:
            pass

        try:
            reservation_path.unlink()
        except OSError:
            pass
        _fsync_dir(backup_dir)

        return {
            "backup_path": str(backup_path),
            "metadata_path": str(meta_path),
            **metadata,
        }
    except BaseException:
        for stale in (staged_backup_path, staged_meta_path, reservation_path, staged_sqlite):
            if stale is not None:
                try:
                    stale.unlink()
                except OSError:
                    pass
        raise


def _load_sqlite_vec(conn: sqlite3.Connection) -> None:
    """Load sqlite-vec on a connection when the extension is available.

    Mirrors core/beam.py's graceful fallback: absence of sqlite-vec just means
    no vec0 virtual tables to introspect.

    Security: sqlite_vec.load() registers itself via SQLite's extension-loading
    facility, which requires enable_load_extension(True). We MUST re-disable
    extension loading before returning, regardless of whether the load
    succeeded, failed with OperationalError, or the module was absent — callers
    (notably restore_backup's executescript of backup-provided SQL) must never
    run with extension loading left enabled. See security-privacy-audit-6a I-1.
    """
    try:
        conn.enable_load_extension(True)
        import sqlite_vec

        sqlite_vec.load(conn)
    except (ImportError, AttributeError, sqlite3.NotSupportedError, sqlite3.OperationalError):
        pass  # optional extra; absence/breakage just means no vec0 tables
    finally:
        try:
            conn.enable_load_extension(False)
        except (AttributeError, sqlite3.NotSupportedError, sqlite3.OperationalError):
            pass


def _reject_active_sidecars(db_path: Path) -> None:
    """Refuse sidecars until all clients are externally quiesced and cleaned up.

    Sidecars may hold committed WAL frames or belong to active readers and
    writers. A last read-only client can also leave empty files. Existence
    alone cannot distinguish these cases, and an empty WAL or successful
    checkpoint is not proof that all clients have stopped.
    """
    for suffix in ("-wal", "-shm"):
        sidecar = db_path.with_name(db_path.name + suffix)
        if sidecar.exists():
            raise _RestoreTargetRefusedError(
                f"Refusing to restore while a sidecar exists: {sidecar}. "
                "It may be active or a leftover from read-only backup/verification. "
                "Stop all processes using this store, including readers; then run "
                "'PRAGMA wal_checkpoint(TRUNCATE)' in a read-write maintenance "
                "connection and close it. Retry after SQLite removes the sidecars; "
                "do not delete them manually."
            )


def _prepare_offline_restore_target(db_path: Path) -> None:
    """Let SQLite clean up the target while all clients are stopped."""
    if not db_path.is_file():
        raise _RestoreTargetRefusedError("Offline restore requires an existing WAL database.")
    try:
        uri = db_path.resolve().as_uri() + "?mode=rw"
        with contextlib.closing(sqlite3.connect(uri, uri=True, timeout=0)) as conn:
            # Exclusive *locking mode* is needed in WAL. An exclusive
            # transaction alone can coexist with readers in normal mode.
            if conn.execute("PRAGMA locking_mode=EXCLUSIVE").fetchone()[0] != "exclusive":
                raise _RestoreTargetRefusedError("Refusing offline restore: exclusive locking unavailable.")
            conn.execute("BEGIN EXCLUSIVE")
            if conn.execute("PRAGMA journal_mode").fetchone()[0] != "wal":
                raise _RestoreTargetRefusedError("Offline restore requires an existing WAL database.")
            conn.rollback()
            # Rollback ends the write transaction but retains the file
            # lock in exclusive locking mode until the connection closes.
            if conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0] != 0:
                raise _RestoreTargetRefusedError("Refusing offline restore: SQLite checkpoint is busy.")
        # Exclusive WAL uses a private index and can leave the old SHM
        # file behind. A normal read-write connection lets SQLite clean
        # up that shared index when the last connection closes.
        with contextlib.closing(sqlite3.connect(uri, uri=True, timeout=0)) as conn:
            if conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0] != 0:
                raise _RestoreTargetRefusedError("Refusing offline restore: SQLite checkpoint is busy.")
    except sqlite3.Error as exc:
        raise _RestoreTargetRefusedError(
            f"Refusing offline restore: SQLite maintenance could not open or checkpoint {db_path} "
            f"exclusively ({exc}). Keep all readers and writers stopped until restore finishes."
        ) from exc


def _acquire_writer_lock(db_path: Path, *, uri: Optional[str] = None) -> Optional[sqlite3.Connection]:
    """Acquire and HOLD an exclusive writer lock on the target.

    A probe that begins and immediately rolls back does not cover the staging
    window — a writer can start after the probe and race the replace. Instead
    this takes ``BEGIN IMMEDIATE`` on a kept-open connection and returns it;
    the caller releases it in a ``finally`` only after ``os.replace``. That
    keeps SQLite's write lock held across the whole check-then-replace window
    so a competing writer cannot enter.

    Returns the locked connection (to be closed by the caller), or None when
    the target does not exist yet (nothing to lock).
    """
    if not db_path.exists():
        return None
    lock_conn = sqlite3.connect(uri or f"file:{db_path}?mode=rwc", uri=True)
    try:
        lock_conn.execute("PRAGMA busy_timeout=0")
        lock_conn.execute("BEGIN IMMEDIATE")
    except sqlite3.OperationalError as exc:
        lock_conn.close()
        raise _RestoreTargetRefusedError(
            f"Refusing to restore: a live writer appears to hold {db_path} "
            f"({exc}). Stop all Mnemosyne processes before restoring."
        ) from exc
    return lock_conn


def _release_writer_lock(conn: Optional[sqlite3.Connection]) -> None:
    """Safely roll back and close a held writer-lock connection.

    Returns None so call sites rebind (lock_conn = _release_writer_lock(
    lock_conn)), making cleanup idempotent: the finally can call it on
    a connection that was already released. Tolerates an already-closed
    connection by swallowing sqlite3.Error. Replaces the duplicated
    rollback()/close() blocks in the restore paths.
    """
    if conn is None:
        return None
    try:
        conn.rollback()
    except sqlite3.Error:
        pass
    try:
        conn.close()
    except sqlite3.Error:
        pass
    return None


def _reacquire_writer_lock(db_path: Path) -> sqlite3.Connection:
    """Re-acquire the exclusive writer lock on the *replacement* inode.

    os.replace swaps the path to a new inode; the connection held since
    before the replace still locks the OLD (now-unlinked) inode. This must be
    called immediately after os.replace so the new inode is covered for
    post-replace verify and rollback. It delegates to _acquire_writer_lock
    (no second lock implementation) and raises a visible RuntimeError if
    the new inode cannot be locked — never silently continuing.
    """
    return _acquire_writer_lock(db_path)


def _fsync_path(path: Path) -> None:
    """Sync an existing file through a writable, non-truncating binary handle."""
    with open(path, "r+b") as handle:
        _flush_and_fsync(handle)


def _sql_statements(dump_text: str) -> Iterator[str]:
    """Yield SQL statements without changing any character in their literals.

    Only SQLite decides whether an unquoted semicolon completes a statement:
    trigger bodies can contain several such semicolons. The small lexer avoids
    repeatedly parsing semicolons inside long quoted values or comments.
    """
    start = index = 0
    quote = None
    comment = None
    while index < len(dump_text):
        char = dump_text[index]
        pair = dump_text[index:index + 2]
        if comment == "line":
            if char == "\n":
                comment = None
        elif comment == "block":
            if pair == "*/":
                comment = None
                index += 2
                continue
        elif quote:
            if char == quote:
                if quote != "]" and index + 1 < len(dump_text) and dump_text[index + 1] == quote:
                    index += 2
                    continue
                quote = None
        elif pair in ("--", "/*"):
            comment = "line" if pair == "--" else "block"
            index += 2
            continue
        elif char in ("'", '"', "`", "["):
            quote = "]" if char == "[" else char
        elif char == ";" and sqlite3.complete_statement(dump_text[start:index + 1]):
            yield dump_text[start:index + 1]
            start = index + 1
        index += 1
    if start < len(dump_text):
        yield dump_text[start:]


def _sql_statement_body(stmt: str) -> str:
    """Ignore leading SQL comments for classification, leaving literals intact."""
    return re.sub(r"\A(?:\s+|--[^\n]*(?:\n|$)|/\*.*?\*/)*", "", stmt, flags=re.DOTALL).strip()


def _virtual_tables_in_dump(dump_text: str) -> Set[str]:
    """Collect virtual-table names from DDL *statements* in the dump.

    Scanning the raw text lets an ordinary row whose payload mentions
    ``'CREATE VIRTUAL TABLE user USING fts5(body)'`` inject a phantom table
    name and later cause real rows to be skipped as shadow statements. The
    scan is therefore statement-level: a name is only accepted when it comes
    from a literal ``CREATE VIRTUAL TABLE`` statement or from the embedded
    DDL of an iterdump-style ``sqlite_master`` bootstrap row (see
    :func:`_virtual_ddl_from_master_row`).
    """
    names: Set[str] = set()
    for raw_stmt in _sql_statements(dump_text):
        stmt = _sql_statement_body(raw_stmt)
        if not stmt:
            continue
        embedded = _virtual_ddl_from_master_row(stmt)
        if embedded or re.match(r"CREATE\s+VIRTUAL\s+TABLE\b", stmt, re.IGNORECASE):
            target = _statement_target(embedded or stmt)
            if target:
                names.add(target)
    return names


_SQL_IDENTIFIER = (
    r'''(?:"(?:[^"]|"")*"|'(?:[^']|'')*'|`(?:[^`]|``)*`|\[[^\]]*\]|'''
    r"[A-Za-z_\u0080-\U0010ffff][A-Za-z_0-9$\u0080-\U0010ffff]*)"
)
_SQLITE_NAME_LOWER = str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz")


def _statement_target(stmt: str) -> Optional[str]:
    """Return the target table name of a DDL/DML statement, or None."""
    ident = _SQL_IDENTIFIER
    target = rf"(?:{ident}\s*\.\s*)?({ident})"
    patterns = [
        rf"create\s+virtual\s+table\s+(?:if\s+not\s+exists\s+)?{target}",
        rf"create\s+(?:temp(?:orary)?\s+)?table\s+(?:if\s+not\s+exists\s+)?{target}",
        rf"insert\s+(?:or\s+\w+\s+)?into\s+{target}",
        rf"delete\s+from\s+{target}",
        rf"update\s+{target}",
        rf"alter\s+table\s+{target}",
        rf"drop\s+table\s+(?:if\s+exists\s+)?{target}",
        rf"create\s+(?:unique\s+)?index\s+(?:if\s+not\s+exists\s+)?{ident}\s+on\s+{target}",
    ]
    for pat in patterns:
        m = re.match(pat, stmt.strip(), re.IGNORECASE)
        if m:
            name = m.group(1)
            if name[0] in ('"', "'", "`"):
                name = name[1:-1].replace(name[0] * 2, name[0])
            elif name[0] == "[":
                name = name[1:-1]
            # SQLite folds ASCII identifiers only, not Unicode case pairs.
            return name.translate(_SQLITE_NAME_LOWER)
    return None


def _is_shadow_stmt(stmt: str, shadow_tables: Set[str]) -> bool:
    """Skip duplicate DDL only for module-created tables, preserving their data."""
    return bool(
        re.match(r"CREATE\s+(?:TEMP(?:ORARY)?\s+)?TABLE\b", stmt, re.IGNORECASE)
        and _statement_target(stmt) in shadow_tables
    )


_SQL_STRING_LITERAL = r"'(?:[^']|'')*'"
_SQL_DDL_TOKEN = re.compile(rf"/\*.*?\*/|--[^\n]*|{_SQL_IDENTIFIER}|[^\s]", re.DOTALL)


def _fts5_options(ddl: str) -> list[str]:
    """Return tokens starting at the opening parenthesis of FTS5 DDL."""
    tokens = [
        match.lower()
        for match in _SQL_DDL_TOKEN.findall(ddl)
        if not match.startswith(("/*", "--"))
    ]
    if "(" not in tokens:
        return []
    options_start = tokens.index("(")
    if tokens[options_start - 1].strip("\"'`[]") != "fts5":
        return []
    return tokens[options_start:]


def _is_contentless_fts5(options: list[str]) -> bool:
    """Detect FTS5's empty content option in already accepted SQLite DDL."""
    # FTS5 accepts a prefix of "content" and interprets an omitted value
    # as empty. The DDL has already been parsed successfully by SQLite.
    for index in range(len(options) - 3):
        delimiter, key, equals, value = options[index:index + 4]
        if delimiter in ("(", ",") and "content".startswith(key) and equals == "=":
            return value in (",", ")", "''", '""', "``", "[]")
    return False


_VT_MASTER_RE = re.compile(
    r"^\s*INSERT\s+INTO\s+['\"]?sqlite_master['\"]?\s*"
    r"\(\s*type\s*,\s*name\s*,\s*tbl_name\s*,\s*rootpage\s*,\s*sql\s*\)\s*"
    rf"VALUES\s*\(\s*'table'\s*,\s*{_SQL_STRING_LITERAL}\s*,\s*"
    rf"{_SQL_STRING_LITERAL}\s*,\s*\d+\s*,\s*(?P<sql>{_SQL_STRING_LITERAL})\s*\)\s*;?\s*$",
    re.IGNORECASE | re.DOTALL,
)


def _virtual_ddl_from_master_row(stmt: str) -> Optional[str]:
    """Return the embedded ``CREATE VIRTUAL TABLE`` SQL, if any, from an
    ``iterdump``-style raw ``sqlite_master`` bootstrap row.

    ``sqlite3.Connection.iterdump()`` does not emit real ``CREATE VIRTUAL TABLE``
    statements for FTS5/vec0 tables: it wraps them in a raw ``sqlite_master``
    insert between ``PRAGMA writable_schema=ON`` and ``=OFF`` (Python bpo-44516).
    Replaying that insert as-is registers the table row without materializing
    the virtual table, so the following logical-row inserts fail against an
    empty schema ("no such table"). The replay of a legacy dump must therefore
    expand this shape: decode and execute the embedded virtual DDL instead of
    the raw master-row insert. Returns ``None`` for every other statement shape.
    """
    match = _VT_MASTER_RE.fullmatch(stmt)
    if not match:
        return None
    # Decode only the SQL string field, not arbitrary text or SQL around it.
    ddl = match.group("sql")[1:-1].replace("''", "'")
    if not re.match(r"\s*CREATE\s+VIRTUAL\s+TABLE\b", ddl, re.IGNORECASE):
        return None
    return ddl


def restore_backup(backup_path: Path, db_path: Path = None, *, offline: bool = False) -> Dict:
    """Restore database from a compressed backup. Fail-closed.

    Sequence:

      1. Read the backup and its metadata sidecar. Metadata MUST be a readable
         JSON object containing ``backup_checksum``; missing/malformed/unreadable
         metadata or a missing file checksum is rejected (never silently
         restored). ``dump_checksum`` is optional for compatibility with older
         valid backups.
      2. Verify the gzip file checksum and the decompressed dump checksum (when
         recorded).
      3. By default, reject WAL/SHM sidecars and hold a SQLite writer lock
         from this point through ``os.replace``. Offline restore instead
         performs exclusive SQLite maintenance after validating the staged DB.
      4. Rebuild the dump into a uniquely-named staged DB in the target
         directory, load sqlite-vec where supported, and run
         ``PRAGMA integrity_check``. fsync the staged file.
      5. Preserve the original as ``.restore_preserved`` and replace the
         target with the staged file. Take a writer lock on the replacement
         and release the old-inode lock, if any. Fsync the parent directory.
      6. Run ``PRAGMA integrity_check`` under the new-inode lock. If it fails,
         restore the preserved original in place, fsync, and raise — never
         report success after a failed post-replace check.

    On Windows the default mode restores to a new path only. An existing
    target is refused, and so is one that appears while the backup is being
    staged. SQLite never opens it, and no preserved copy is made.
    ``offline=True`` can replace an existing WAL database there, because it
    holds no connection during the replace.

    Any error before the atomic replace leaves the original target untouched.
    The held writer lock and the staged file are cleaned up in all cases.

    Args:
        backup_path: Path to the .gz backup file.
        db_path: Destination database path.
        offline: Allow SQLite to clean up target sidecars after staging.
            The caller must stop all readers and writers and prevent new
            connections until the restore finishes.

    Returns:
        Dict with restore status and details. Raises on any validation
        failure so the caller can report a structured error.
    """
    _, _, default_db = get_default_paths()
    db_path = Path(db_path or default_db)
    if offline:
        db_path = db_path.resolve()
    backup_path = Path(backup_path)

    if not backup_path.exists():
        raise FileNotFoundError(f"Backup not found: {backup_path}")

    db_path.parent.mkdir(parents=True, exist_ok=True)

    # --- 1. Read backup + require readable metadata ------------------------
    meta_path = backup_path.with_suffix(".gz.json")
    if not meta_path.exists():
        raise _RestoreRefusedError(
            f"Backup metadata sidecar not found: {meta_path}. Refusing to "
            f"restore without checksum verification."
        )
    try:
        with open(meta_path) as f:
            metadata = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        raise _RestoreRefusedError(
            f"Backup metadata is unreadable or malformed ({exc}). Refusing "
            f"to restore without checksum verification."
        ) from exc
    if not isinstance(metadata, dict):
        raise _RestoreRefusedError("Backup metadata is not a JSON object; refusing to restore.")

    with gzip.open(backup_path, "rb") as f_in:
        dump_bytes = f_in.read()

    backup_checksum = _file_sha256(backup_path)[:16]
    dump_checksum = hashlib.sha256(dump_bytes).hexdigest()

    expected_backup = metadata.get("backup_checksum")
    if not expected_backup:
        raise _RestoreRefusedError(
            "Backup metadata lacks a backup_checksum; refusing to restore "
            "without file checksum verification."
        )
    if expected_backup != backup_checksum:
        raise _RestoreRefusedError(
            f"Backup file checksum mismatch: metadata={expected_backup} "
            f"actual={backup_checksum}. The backup file is corrupted or was "
            f"modified; refusing to restore."
        )
    # dump_checksum is optional: older valid backups predate it. Only verify
    # when present, so this stays backward compatible.
    expected_dump = metadata.get("dump_checksum")
    if expected_dump and expected_dump != dump_checksum:
        raise _RestoreRefusedError(
            f"Backup payload checksum mismatch: metadata={expected_dump} "
            f"actual={dump_checksum}. The decompressed dump is corrupted; "
            f"refusing to restore."
        )

    # --- 2/3. Check and lock the target for the default restore path -------
    lock_conn = None
    if not offline:
        if _WINDOWS and db_path.exists():
            raise _WindowsExistingTargetError()
        _reject_active_sidecars(db_path)
        if not _WINDOWS:
            # On Windows a target can only be here if it was just created.
            # Opening it could replay its hot journal; the rename refuses it.
            lock_conn = _acquire_writer_lock(db_path)
    staged_path = _unique_staged_path(db_path)
    preserved_path = db_path.with_name(db_path.name + ".restore_preserved")
    preserved_existed = (offline or not _WINDOWS) and db_path.exists()
    published = False
    try:
        # --- 4. Rebuild into the staged DB and validate ------------------
        if dump_bytes.startswith(b"SQLite format 3\x00"):
            # Binary SQLite restore path (#640): write decompressed SQLite bytes
            # directly to staged_path, load sqlite-vec, and verify integrity.
            staged_fd = os.open(str(staged_path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            os.close(staged_fd)
            with open(staged_path, "wb") as f_staged:
                f_staged.write(dump_bytes)
                _flush_and_fsync(f_staged)

            tmp_db = sqlite3.connect(str(staged_path))
            _load_sqlite_vec(tmp_db)
            try:
                integrity = tmp_db.execute("PRAGMA integrity_check").fetchone()[0]
                if integrity != "ok":
                    raise _RestoreRefusedError(
                        f"Staged restore failed integrity_check: {integrity}. "
                        f"Refusing to replace target."
                    )
                try:
                    tmp_db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                except sqlite3.OperationalError:
                    pass
                tmp_db.close()
            except Exception:
                try:
                    tmp_db.close()
                except Exception:
                    pass
                raise
        else:
            # Legacy SQL text dump fallback: replay via executescript
            staged_fd = os.open(str(staged_path), os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600)
            os.close(staged_fd)
            tmp_db = sqlite3.connect(str(staged_path))
            _load_sqlite_vec(tmp_db)
            tmp_db.set_authorizer(
                lambda action, *_args: (
                    sqlite3.SQLITE_DENY
                    if action == sqlite3.SQLITE_ATTACH
                    else sqlite3.SQLITE_OK
                )
            )
            try:
                dump_text = dump_bytes.decode("utf-8")
                virtual_tables = _virtual_tables_in_dump(dump_text)
                declared_tables = {
                    _statement_target(body)
                    for raw in _sql_statements(dump_text)
                    if re.match(
                        r"CREATE\s+(?:TEMP(?:ORARY)?\s+)?TABLE\b",
                        body := _sql_statement_body(raw), re.IGNORECASE,
                    )
                }
                shadow_tables: Set[str] = set()
                snapshot_virtual_tables: Set[str] = set()
                fts5_snapshots: Set[str] = set()
                executed = 0

                def _replay_stmt(raw_stmt: str) -> None:
                    nonlocal executed
                    stmt = _sql_statement_body(raw_stmt)
                    if not stmt:
                        return
                    if (
                        _statement_target(stmt) in snapshot_virtual_tables
                        and re.match(r"INSERT\b", stmt, re.IGNORECASE)
                    ):
                        # iterdump includes both logical rows and physical
                        # shadow data. Restore the latter once: logical rows
                        # lose contentless FTS terms and implicit rowid gaps.
                        return
                    if _is_shadow_stmt(stmt, shadow_tables):
                        logger.warning(
                            "Skipping shadow-table DDL in legacy SQL dump: %s",
                            stmt[:120],
                        )
                        return
                    # iterdump emits FTS5/vec0 tables as a raw sqlite_master
                    # bootstrap row, not a real CREATE VIRTUAL TABLE statement.
                    # Replay the embedded virtual DDL directly: the raw master
                    # insert would register the row without materializing the
                    # table, and the following logical-row inserts would fail
                    # against an empty schema (reproduced live: iterdump
                    # #bpo-44516 shape, table items_fts unavailable).
                    virtual_ddl = _virtual_ddl_from_master_row(stmt)
                    is_bootstrap = virtual_ddl is not None
                    if not virtual_ddl and re.match(r"CREATE\s+VIRTUAL\s+TABLE\b", stmt, re.IGNORECASE):
                        virtual_ddl = stmt
                    if virtual_ddl:
                        before = {r[0] for r in tmp_db.execute(
                            "SELECT name FROM sqlite_master WHERE type='table'"
                        )}
                        tmp_db.execute(virtual_ddl)
                        resolved_target = _statement_target(virtual_ddl)
                        if resolved_target not in virtual_tables:
                            raise _RestoreRefusedError("Unrecognized virtual-table name in legacy SQL dump")
                        # Observe the module's real output, including option-
                        # dependent FTS/vec0 tables. Suffixes alone are unsafe:
                        # an ordinary ft_stat/ft_content can be legitimate data.
                        created = {
                            r[0]
                            for r in tmp_db.execute("SELECT name FROM sqlite_master WHERE type='table'")
                            if r[0] not in before
                            and not r[0].startswith("sqlite_")
                            and r[0].translate(_SQLITE_NAME_LOWER) != resolved_target
                        }
                        owned = {name.translate(_SQLITE_NAME_LOWER) for name in created}
                        shadow_tables.update(owned)
                        fts5_options = _fts5_options(virtual_ddl)
                        # A contentless FTS logical row carries NULL instead
                        # of indexed text, so replay needs the physical index.
                        if owned and (
                            is_bootstrap or owned & declared_tables
                            or _is_contentless_fts5(fts5_options)
                        ):
                            if not owned <= declared_tables:
                                raise _RestoreRefusedError("Incomplete virtual-table snapshot in legacy SQL dump")
                            snapshot_virtual_tables.add(resolved_target)
                            if fts5_options:
                                fts5_snapshots.add(resolved_target)
                            # Module constructors seed tables such as FTS
                            # config/data; the dump supplies their exact rows.
                            for name in created:
                                quoted = '"' + name.replace('"', '""') + '"'
                                tmp_db.execute(f"DELETE FROM {quoted}")
                        executed += 1
                        return
                    tmp_db.execute(raw_stmt)
                    executed += 1

                for stmt in _sql_statements(dump_text):
                    # A trailing malformed statement raises and fails closed.
                    _replay_stmt(stmt)

                if executed == 0:
                    raise _RestoreRefusedError(
                        "Refusing to restore: legacy SQL dump replayed zero "
                        "statements (empty or comments-only payload)."
                    )
                # SQLite before 3.44 does not inspect FTS5 virtual tables
                # during PRAGMA integrity_check. Validate replayed indexes
                # before they can replace the target.
                for name in sorted(fts5_snapshots):
                    quoted = '"' + name.replace('"', '""') + '"'
                    try:
                        tmp_db.execute(f"INSERT INTO main.{quoted}({quoted}) VALUES ('integrity-check')")
                    except sqlite3.DatabaseError as exc:
                        raise _RestoreRefusedError(
                            f"Invalid FTS5 index in legacy SQL dump for table {name!r}: {exc}"
                        ) from exc
                integrity = tmp_db.execute("PRAGMA integrity_check").fetchone()[0]
                if integrity != "ok":
                    raise _RestoreRefusedError(
                        f"Staged restore failed integrity_check: {integrity}. "
                        f"Refusing to replace target."
                    )
                schema_objects = tmp_db.execute(
                    "SELECT COUNT(*) FROM sqlite_master "
                    "WHERE type IN ('table','index','view','trigger')"
                ).fetchone()[0]
                if schema_objects == 0:
                    raise _RestoreRefusedError(
                        "Refusing to restore: legacy replay created no schema "
                        "objects (degenerate payload)."
                    )
                tmp_db.commit()
                try:
                    tmp_db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                except sqlite3.OperationalError:
                    pass
                tmp_db.close()
            except Exception:
                try:
                    tmp_db.close()
                except Exception:
                    pass
                raise

        _fsync_path(staged_path)

        # --- 5. Preserve original, atomic replace -------------------------
        if offline:
            if db_path.exists() != preserved_existed:
                raise _RestoreTargetRefusedError(f"Refusing offline restore: target changed during staging: {db_path}.")
            _prepare_offline_restore_target(db_path)
            _reject_active_sidecars(db_path)
        if preserved_existed:
            shutil.copy2(db_path, preserved_path)
        if offline:
            # Refuse WAL/SHM that appeared after maintenance. The caller's
            # offline window must still cover the file replacement itself.
            _reject_active_sidecars(db_path)
        if _WINDOWS and not offline:
            # Unlike os.replace, os.rename on Windows fails when the target
            # exists, so a database created since the check above survives.
            try:
                os.rename(staged_path, db_path)
            except FileExistsError as exc:
                raise _WindowsExistingTargetError() from exc
        else:
            os.replace(staged_path, db_path)
        staged_path = None  # consumed by replace
        published = True
        # Acquire writer lock on the replacement inode BEFORE releasing the
        # old-inode lock, ensuring no window where both inodes are unlocked.
        if offline:
            new_lock = _acquire_writer_lock(db_path, uri=db_path.as_uri() + "?mode=rw")
        else:
            new_lock = _reacquire_writer_lock(db_path)
        lock_conn = _release_writer_lock(lock_conn)
        lock_conn = new_lock
        _fsync_dir(db_path.parent)

        # --- 6. Post-replace integrity check; restore original on failure
        if not verify_integrity(db_path):
            # Never report success after a failed post-replace check. Restore
            # the preserved original in place, fsync, and raise.
            integrity_error = _RestoreRefusedError(
                f"Post-replace integrity_check failed for {db_path}."
            )
            if preserved_existed and preserved_path.exists():
                try:
                    shutil.copy2(preserved_path, db_path)
                    _fsync_path(db_path)
                    _fsync_dir(db_path.parent)
                except OSError as exc:
                    raise exc from integrity_error
            raise _RestoreRefusedError(
                f"Post-replace integrity_check failed for {db_path}. The "
                f"original target was restored from {preserved_path}."
            )
    except BaseException as exc:
        if published:
            try:
                exc._target_published = True  # type: ignore[attr-defined]
            except (AttributeError, TypeError):
                pass
        raise
    finally:
        lock_conn = _release_writer_lock(lock_conn)
        if staged_path is not None and staged_path.exists():
            try:
                staged_path.unlink()
            except OSError:
                pass

    return {
        "restored": True,
        "backup_used": str(backup_path),
        "database_path": str(db_path),
        "integrity_check": True,
        "backup_checksum": backup_checksum,
        "dump_checksum": dump_checksum,
        "preserved_original": str(preserved_path) if preserved_existed else None,
    }


def _recorded_source(backup: Path):
    """Return the ``source_db`` recorded in the metadata of ``backup``, or None."""
    try:
        with open(backup.with_suffix(".gz.json")) as f:
            source = json.load(f).get("source_db")
    except (OSError, ValueError, AttributeError):
        return None
    return source if isinstance(source, str) else None


def emergency_restore(backup_dir: Path = None, db_path: Path = None) -> Dict:
    """
    Automatically restore from the most recent valid backup.

    Only backups whose metadata records ``db_path`` as ``source_db`` are
    selected. Backups without a recorded source, such as files written before
    ``source_db`` existed, stay on disk and are never selected automatically.
    ``restore_backup`` accepts one only when its metadata sidecar is present
    and checksum-verifiable; a backup without a sidecar is refused.

    On Windows an existing ``db_path`` is refused, as in ``restore_backup``.

    Returns:
        Dict with restore status
    """
    _, default_backup_dir, default_db = get_default_paths()
    backup_dir = backup_dir or default_backup_dir
    db_path = db_path or default_db
    target = str(_resolved(db_path))

    # Find all backups of this database
    candidates = sorted(backup_dir.glob("mnemosyne_backup_*.db.gz"), reverse=True)
    sources = {backup: _recorded_source(backup) for backup in candidates}
    backups = [backup for backup in candidates if sources[backup] == target]

    if not backups:
        unverified = sum(1 for backup in candidates if sources[backup] is None)
        if unverified:
            raise FileNotFoundError(
                f"No backups of {target} found in {backup_dir}; {unverified} "
                "backup(s) there have no recorded source_db and need an "
                "explicit restore"
            )
        raise FileNotFoundError("No backups found in " + str(backup_dir))

    # A blocked target applies to all candidates. Keep the check in
    # restore_backup too, since sidecars may appear after this preflight.
    if _WINDOWS and Path(db_path).exists():
        raise _WindowsExistingTargetError()
    _reject_active_sidecars(Path(db_path))

    # Try each backup until one works. A candidate refusal (e.g. a missing or
    # checksum-mismatched metadata sidecar) means THAT backup is unusable —
    # it must not stop the search for an older valid one. Refusals are
    # recorded: if nothing restores and a refusal exists, the newest refusal
    # verdict is raised verbatim (fail closed, no "all backups failed"
    # generic text misreporting that specific verdict).
    newest_refusal: Optional[Tuple[int, Path, _RestoreRefusedError]] = None
    last_error = None
    target_published = False
    for attempt, backup in enumerate(backups, start=1):
        try:
            result = restore_backup(backup, db_path)
            if result["integrity_check"]:
                return {"restored": True, "backup_used": str(backup), "attempts": attempt}
        except _WindowsExistingTargetError:
            if not target_published:
                raise
            break  # an earlier attempt published the target: report that failure
        except _RestoreTargetRefusedError:
            raise
        except _RestoreRefusedError as exc:
            if newest_refusal is None:
                newest_refusal = (attempt, backup, exc)
            if getattr(exc, "_target_published", False):
                target_published = True
            logger.warning(
                "emergency_restore: candidate %s refused (%s); trying older backups",
                backup.name, str(exc)[:120],
            )
            last_error = exc
            continue
        except Exception as exc:
            if getattr(exc, "_target_published", False):
                target_published = True
            logger.warning(
                "emergency_restore: backup %s failed; trying older backups",
                backup.name, exc_info=True,
            )
            last_error = exc
            continue

    if newest_refusal is not None:
        attempt, backup, refusal = newest_refusal
        raise _RestoreRefusedError(
            f"emergency_restore refused after trying {len(backups)} backup(s); "
            f"newest refusal (attempt {attempt}, {backup.name}): {refusal}"
        ) from refusal
    raise RuntimeError("All backups failed integrity check") from last_error


def verify_integrity(db_path: Path = None) -> bool:
    """
    Verify SQLite database integrity.

    Returns:
        True if database is valid, False otherwise
    """

    _, _, default_db = get_default_paths()
    db_path = db_path or default_db

    if not db_path.exists():
        return False

    try:
        with contextlib.closing(sqlite3.connect(_sqlite_ro_uri(db_path), uri=True)) as conn:
            result = conn.execute("PRAGMA integrity_check").fetchone()
            return bool(result) and result[0] == "ok"
    except Exception:
        return False


def list_backups(backup_dir: Path = None) -> List[Dict]:
    """
    List all available backups with metadata.

    Returns:
        List of backup information dictionaries
    """
    _, default_backup_dir, _ = get_default_paths()
    backup_dir = backup_dir or default_backup_dir

    backups = []
    for backup_file in sorted(
        backup_dir.glob("mnemosyne_backup_*.db.gz"), reverse=True
    ):
        meta_file = backup_file.with_suffix(".gz.json")

        info = {
            "file": str(backup_file),
            "name": backup_file.name,
            "size": backup_file.stat().st_size,
            "modified": datetime.fromtimestamp(backup_file.stat().st_mtime).isoformat(),
        }

        if meta_file.exists():
            try:
                with open(meta_file) as f:
                    info["metadata"] = json.load(f)
            except (OSError, json.JSONDecodeError):
                continue

        backups.append(info)

    return backups


def rotate_backups(backup_dir: Path = None, keep: int = 10) -> Dict:
    """
    Rotate backups, keeping only the most recent N.

    Args:
        keep: Number of backups to retain

    Returns:
        Dict with rotation results
    """
    _, default_backup_dir, _ = get_default_paths()
    backup_dir = backup_dir or default_backup_dir

    if not isinstance(keep, int) or keep < 0:
        raise ValueError("keep must be a non-negative integer")

    backups = sorted(backup_dir.glob("mnemosyne_backup_*.db.gz"))

    to_delete = backups if keep == 0 else (backups[:-keep] if len(backups) > keep else [])
    deleted = []

    for backup in to_delete:
        # Delete backup and metadata
        try:
            backup.unlink()
        except FileNotFoundError:
            continue
        meta = backup.with_suffix(".gz.json")
        if meta.exists():
            try:
                meta.unlink()
            except FileNotFoundError:
                pass
        deleted.append(backup.name)

    return {
        "total_backups": len(backups),
        "kept": keep,
        "deleted": len(deleted),
        "deleted_files": deleted,
    }


def health_check() -> Dict:
    """
    Comprehensive health check of Mnemosyne system.

    Returns:
        Dict with health status of all components
    """
    data_dir, backup_dir, db_path = get_default_paths()

    # Check database
    db_exists = db_path.exists()
    db_valid = verify_integrity(db_path) if db_exists else False

    # Check backups
    backups = sorted(
        backup_dir.glob("mnemosyne_backup_*.db.gz"),
        key=lambda path: path.stat().st_mtime,
    ) if backup_dir.exists() else []

    return {
        "database": {
            "exists": db_exists,
            "valid": db_valid,
            "path": str(db_path),
            "message": "Database integrity verified"
            if db_valid
            else "Database missing or corrupt",
        },
        "backups": {
            "total": len(backups),
            "latest": str(backups[-1]) if backups else None,
            "directory": str(backup_dir),
        },
        "status": "healthy" if db_valid else "unhealthy",
    }


# CLI interface
if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print(
            "Usage: python -m mnemosyne.dr [backup|restore|emergency|verify|list|health|rotate]"
        )
        sys.exit(1)

    cmd = sys.argv[1]

    if cmd == "backup":
        result = create_backup()
        print(json.dumps(result, indent=2))

    elif cmd == "restore":
        if len(sys.argv) <= 2:
            print("restore requires a backup path")
            sys.exit(2)
        result = restore_backup(Path(sys.argv[2]))
        print(json.dumps(result, indent=2))

    elif cmd == "emergency":
        result = emergency_restore()
        print(json.dumps(result, indent=2))

    elif cmd == "verify":
        valid = verify_integrity()
        print(json.dumps({"valid": valid}))

    elif cmd == "list":
        backups = list_backups()
        print(json.dumps(backups, indent=2))

    elif cmd == "health":
        status = health_check()
        print(json.dumps(status, indent=2))

    elif cmd == "rotate":
        result = rotate_backups()
        print(json.dumps(result, indent=2))

    else:
        print(f"Unknown command: {cmd}")
        sys.exit(1)

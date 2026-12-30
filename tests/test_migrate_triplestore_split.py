"""
Tests for scripts/migrate_triplestore_split.py (E6).

Verifies:
- Annotation-flavored rows move from `triples` to `annotations`
- Temporal / non-annotation rows are left in `triples` untouched
- Idempotent re-run is a no-op
- Empty DB / fresh install is a no-op
- File-level backup is written by default
- Dry-run reports counts without writing
"""

import importlib.util
import os
import sqlite3
import sys
import tempfile
import unittest
from unittest import mock
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

# Migration logic now lives in the package (post-E6 review fix). The
# CLI wrapper at scripts/migrate_triplestore_split.py is also loaded
# below so the CLI entry-point tests still exercise its argparse layer.
from mnemosyne.migrations import e6_triplestore_split as migrate_module
from mnemosyne.core.triples import TripleStore

_CLI_SCRIPT_PATH = (
    Path(__file__).parent.parent / "scripts" / "migrate_triplestore_split.py"
)
_cli_spec = importlib.util.spec_from_file_location(
    "migrate_triplestore_split_cli", _CLI_SCRIPT_PATH
)
cli_module = importlib.util.module_from_spec(_cli_spec)
_cli_spec.loader.exec_module(cli_module)


class TestMigrateTripleStoreSplit(unittest.TestCase):
    def setUp(self):
        # Use a fresh temp DB per test
        self.tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        self.tmp.close()
        self.db_path = Path(self.tmp.name)
        # Collected log lines from the migration's log_fn for assertions.
        self.logs: list[str] = []

    def tearDown(self):
        for suffix in ("", "-wal", "-shm", ".pre_e6_backup"):
            p = Path(str(self.tmp.name) + suffix)
            try:
                os.unlink(p)
            except OSError:
                pass

    def _log(self, line: str) -> None:
        self.logs.append(line)

    def _seed_legacy_triples(self, rows: list[tuple]) -> None:
        """Seed the triples table directly with annotation- and/or
        temporal-flavored rows.

        rows: list of (subject, predicate, object, source, confidence)
        """
        # Initialize the schema by instantiating TripleStore — it ensures
        # the triples table exists with the expected columns.
        store = TripleStore(db_path=self.db_path)
        cursor = store.conn.cursor()
        for subject, predicate, object_, source, confidence in rows:
            cursor.execute(
                """
                INSERT INTO triples
                    (subject, predicate, object, valid_from, source, confidence)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    subject,
                    predicate,
                    object_,
                    datetime.now().isoformat()[:10],
                    source,
                    confidence,
                ),
            )
        store.conn.commit()
        store.conn.close()

    def _count_annotations(self) -> int:
        conn = sqlite3.connect(str(self.db_path))
        try:
            cursor = conn.execute("SELECT COUNT(*) FROM annotations")
            return cursor.fetchone()[0]
        except sqlite3.OperationalError:
            return 0
        finally:
            conn.close()

    def _annotations_rows(self) -> list[dict]:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        try:
            cursor = conn.execute("SELECT * FROM annotations ORDER BY id")
            return [dict(r) for r in cursor.fetchall()]
        except sqlite3.OperationalError:
            return []
        finally:
            conn.close()

    def _triples_rows(self) -> list[dict]:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        try:
            cursor = conn.execute("SELECT * FROM triples ORDER BY id")
            return [dict(r) for r in cursor.fetchall()]
        except sqlite3.OperationalError:
            return []
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # Migration moves annotation-flavored rows
    # ------------------------------------------------------------------

    def test_migrates_mentions_and_facts(self):
        self._seed_legacy_triples(
            [
                ("mem-1", "mentions", "Alice", "extraction", 0.9),
                ("mem-1", "mentions", "Bob", "extraction", 0.9),
                ("mem-1", "fact", "The user enjoys coffee", "test", 0.7),
                ("mem-2", "occurred_on", "2026-01-15", "ingest", 1.0),
                ("mem-3", "has_source", "tool:cron", "ingest", 1.0),
            ]
        )

        written = migrate_module.migrate(
            db_path=self.db_path, dry_run=False, backup=False, log_fn=self._log
        )

        self.assertEqual(written, 5)
        self.assertEqual(self._count_annotations(), 5)

        rows = self._annotations_rows()
        by_kind = {}
        for r in rows:
            by_kind.setdefault(r["kind"], []).append(r)
        self.assertEqual(len(by_kind["mentions"]), 2)
        self.assertEqual(len(by_kind["fact"]), 1)
        self.assertEqual(len(by_kind["occurred_on"]), 1)
        self.assertEqual(len(by_kind["has_source"]), 1)

        # Both mentions for mem-1 preserved — the silent-destruction
        # bug is fixed for the migrated data.
        mention_values = {r["value"] for r in by_kind["mentions"]}
        self.assertEqual(mention_values, {"Alice", "Bob"})

    def test_leaves_non_annotation_triples_in_place(self):
        """Rows with predicates outside ANNOTATION_KINDS stay in `triples`."""
        self._seed_legacy_triples(
            [
                ("user", "prefers", "concise responses", "stated", 1.0),
                ("Maya", "assigned_to", "auth-migration", "stated", 1.0),
                ("mem-1", "mentions", "Alice", "extraction", 0.9),
            ]
        )

        written = migrate_module.migrate(
            db_path=self.db_path, dry_run=False, backup=False, log_fn=self._log
        )

        self.assertEqual(written, 1)  # only the "mentions" row migrated

        # triples still has all 3 rows — we don't delete source rows.
        self.assertEqual(len(self._triples_rows()), 3)

        # annotations has only the mention.
        anns = self._annotations_rows()
        self.assertEqual(len(anns), 1)
        self.assertEqual(anns[0]["kind"], "mentions")

    def test_preserves_source_and_confidence(self):
        self._seed_legacy_triples(
            [("mem-1", "fact", "Some fact long enough", "extract-v1", 0.65)]
        )

        migrate_module.migrate(
            db_path=self.db_path, dry_run=False, backup=False, log_fn=self._log
        )

        rows = self._annotations_rows()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["source"], "extract-v1")
        self.assertEqual(rows[0]["confidence"], 0.65)

    # ------------------------------------------------------------------
    # Idempotency
    # ------------------------------------------------------------------

    def test_rerun_is_noop_after_first_migration(self):
        self._seed_legacy_triples(
            [
                ("mem-1", "mentions", "Alice", "extraction", 0.9),
                ("mem-1", "mentions", "Bob", "extraction", 0.9),
            ]
        )

        first = migrate_module.migrate(
            db_path=self.db_path, dry_run=False, backup=False, log_fn=self._log
        )
        self.assertEqual(first, 2)

        second = migrate_module.migrate(
            db_path=self.db_path, dry_run=False, backup=False, log_fn=self._log
        )
        self.assertEqual(second, 0)

        # Count unchanged
        self.assertEqual(self._count_annotations(), 2)

    def test_rerun_after_new_annotation_added_post_migration(self):
        """If a new annotation-predicate row appears in triples after the
        first migration, a second run should pick it up but not re-migrate
        the original rows."""
        self._seed_legacy_triples(
            [("mem-1", "mentions", "Alice", "extraction", 0.9)]
        )
        migrate_module.migrate(
            db_path=self.db_path, dry_run=False, backup=False, log_fn=self._log
        )
        self.assertEqual(self._count_annotations(), 1)

        # Simulate a legacy caller writing a new annotation row to triples
        # after the migration ran (e.g., an external script using add_facts
        # during the deprecation period).
        conn = sqlite3.connect(str(self.db_path))
        conn.execute(
            """
            INSERT INTO triples
                (subject, predicate, object, valid_from, source, confidence)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            ("mem-1", "mentions", "Bob", "2026-05-10", "extraction", 0.9),
        )
        conn.commit()
        conn.close()

        # Re-run the migration; should pick up only the new row.
        written = migrate_module.migrate(
            db_path=self.db_path, dry_run=False, backup=False, log_fn=self._log
        )
        self.assertEqual(written, 1)
        self.assertEqual(self._count_annotations(), 2)

    # ------------------------------------------------------------------
    # Edge cases
    # ------------------------------------------------------------------

    def test_empty_database_is_noop(self):
        """Fresh install — no triples table — should run cleanly."""
        # Create empty DB file (no schema yet)
        sqlite3.connect(str(self.db_path)).close()

        written = migrate_module.migrate(
            db_path=self.db_path, dry_run=False, backup=False, log_fn=self._log
        )
        self.assertEqual(written, 0)

    def test_no_annotation_rows_is_noop(self):
        """triples table exists with only current-truth rows — nothing to migrate."""
        self._seed_legacy_triples(
            [("user", "prefers", "concise", "stated", 1.0)]
        )
        written = migrate_module.migrate(
            db_path=self.db_path, dry_run=False, backup=False, log_fn=self._log
        )
        self.assertEqual(written, 0)
        self.assertEqual(self._count_annotations(), 0)

    # ------------------------------------------------------------------
    # Dry-run and backup
    # ------------------------------------------------------------------

    def test_dry_run_reports_count_without_writing(self):
        self._seed_legacy_triples(
            [
                ("mem-1", "mentions", "Alice", "extraction", 0.9),
                ("mem-1", "fact", "Some fact long enough", "test", 0.7),
            ]
        )

        written = migrate_module.migrate(
            db_path=self.db_path, dry_run=True, backup=False, log_fn=self._log
        )

        self.assertEqual(written, 2)  # reports the count
        self.assertEqual(self._count_annotations(), 0)  # but doesn't write

    def test_backup_creates_pre_e6_file(self):
        self._seed_legacy_triples(
            [("mem-1", "mentions", "Alice", "extraction", 0.9)]
        )

        migrate_module.migrate(
            db_path=self.db_path, dry_run=False, backup=True, log_fn=self._log
        )

        backup_path = Path(str(self.db_path) + ".pre_e6_backup")
        self.assertTrue(
            backup_path.exists(),
            "Backup file should be written with .pre_e6_backup suffix",
        )

    def test_backup_includes_rows_still_in_the_wal(self):
        TripleStore(db_path=self.db_path).conn.close()
        # Keep a writer open with checkpoints off so the committed row is
        # still only in the -wal file when migrate() takes the backup.
        writer = sqlite3.connect(self.db_path)
        self.addCleanup(writer.close)
        writer.execute("PRAGMA journal_mode=WAL")
        writer.execute("PRAGMA wal_autocheckpoint=0")
        writer.execute(
            "INSERT INTO triples (subject, predicate, object, valid_from, source, confidence) "
            "VALUES ('mem-1', 'mentions', 'Alice', '2026-12-08', 'extraction', 0.9)"
        )
        writer.commit()

        migrate_module.migrate(
            db_path=self.db_path, dry_run=False, backup=True, log_fn=self._log
        )

        backup = sqlite3.connect(str(self.db_path) + ".pre_e6_backup")
        self.addCleanup(backup.close)
        self.assertEqual(
            backup.execute("SELECT COUNT(*) FROM triples").fetchone()[0], 1
        )

    @unittest.skipIf(os.name == "nt", "POSIX mode bits")
    def test_backup_is_readable_by_the_owner_only(self):
        self._seed_legacy_triples(
            [("mem-1", "mentions", "Alice", "extraction", 0.9)]
        )
        old_umask = os.umask(0o022)
        self.addCleanup(os.umask, old_umask)

        migrate_module.migrate(
            db_path=self.db_path, dry_run=False, backup=True, log_fn=self._log
        )

        backup_path = Path(str(self.db_path) + ".pre_e6_backup")
        self.assertEqual(backup_path.stat().st_mode & 0o777, 0o600)

    @unittest.skipIf(os.name == "nt", "POSIX mode bits")
    def test_backup_is_written_under_a_restrictive_umask(self):
        self._seed_legacy_triples(
            [("mem-1", "mentions", "Alice", "extraction", 0.9)]
        )
        old_umask = os.umask(0o222)
        self.addCleanup(os.umask, old_umask)

        migrate_module.migrate(
            db_path=self.db_path, dry_run=False, backup=True, log_fn=self._log
        )

        backup_path = Path(str(self.db_path) + ".pre_e6_backup")
        backup = sqlite3.connect(str(backup_path))
        self.addCleanup(backup.close)
        self.assertEqual(
            backup.execute("SELECT COUNT(*) FROM triples").fetchone()[0], 1
        )

    def test_failed_backup_leaves_no_file_for_the_retry(self):
        self._seed_legacy_triples(
            [("mem-1", "mentions", "Alice", "extraction", 0.9)]
        )
        backup_path = Path(str(self.db_path) + ".pre_e6_backup")
        connect = sqlite3.connect

        def failing_connect(path, *args, **kwargs):
            if str(path) == str(backup_path):
                raise sqlite3.OperationalError("disk I/O error")
            return connect(path, *args, **kwargs)

        with mock.patch.object(migrate_module.sqlite3, "connect", failing_connect):
            with self.assertRaises(sqlite3.OperationalError):
                migrate_module.migrate(
                    db_path=self.db_path, dry_run=False, backup=True, log_fn=self._log
                )
        self.assertFalse(backup_path.exists())

        migrate_module.migrate(
            db_path=self.db_path, dry_run=False, backup=True, log_fn=self._log
        )
        backup = sqlite3.connect(str(backup_path))
        self.addCleanup(backup.close)
        self.assertEqual(
            backup.execute("SELECT COUNT(*) FROM triples").fetchone()[0], 1
        )

    def test_partial_backup_is_removed_and_retry_is_readable(self):
        self._seed_legacy_triples(
            [("mem-1", "mentions", "Alice", "extraction", 0.9)]
        )
        backup_path = self.db_path.with_suffix(self.db_path.suffix + ".pre_e6_backup")
        original_triples = self._triples_rows()
        original_annotations = self._annotations_rows()
        connect = sqlite3.connect

        class PartialBackupConnection(sqlite3.Connection):
            def backup(self, target):
                target.execute("CREATE TABLE partial_snapshot (marker TEXT)")
                target.execute("INSERT INTO partial_snapshot VALUES ('written')")
                target.commit()
                assert backup_path.stat().st_size > 0
                raise sqlite3.OperationalError("injected snapshot write failure")

        def connect_for_failed_backup(*args, **kwargs):
            return connect(*args, factory=PartialBackupConnection, **kwargs)

        with mock.patch.object(migrate_module.sqlite3, "connect", connect_for_failed_backup):
            with self.assertRaisesRegex(sqlite3.OperationalError, "injected snapshot write failure"):
                migrate_module.migrate(self.db_path, log_fn=self._log)
        self.assertFalse(backup_path.exists())
        self.assertEqual(self._triples_rows(), original_triples)
        self.assertEqual(self._annotations_rows(), original_annotations)

        self.assertEqual(migrate_module.migrate(self.db_path, log_fn=self._log), 1)
        backup = connect(backup_path)
        try:
            self.assertEqual(backup.execute("PRAGMA integrity_check").fetchone(), ("ok",))
            backup.row_factory = sqlite3.Row
            rows = backup.execute("SELECT * FROM triples ORDER BY id")
            self.assertEqual([dict(row) for row in rows], original_triples)
        finally:
            backup.close()
        self.assertEqual(self._count_annotations(), 1)

    def test_locked_database_stops_the_migration_until_released(self):
        self._seed_legacy_triples(
            [("mem-1", "mentions", "Alice", "extraction", 0.9)]
        )
        backup_path = Path(str(self.db_path) + ".pre_e6_backup")
        # A rollback-journal connection that takes an exclusive lock after
        # the migration's preflight read blocks the backup's reads.
        locker = sqlite3.connect(str(self.db_path), isolation_level=None)
        self.addCleanup(locker.close)
        locker.execute("PRAGMA journal_mode=DELETE")
        write_backup = migrate_module._write_backup

        def lock_then_write_backup(db_path, path):
            locker.execute("BEGIN EXCLUSIVE")
            write_backup(db_path, path)

        with mock.patch.object(migrate_module, "_write_backup", lock_then_write_backup), \
                mock.patch.object(migrate_module, "_BACKUP_LOCK_TIMEOUT_S", 0.1):
            with self.assertRaisesRegex(sqlite3.OperationalError, "locked"):
                migrate_module.migrate(
                    db_path=self.db_path, dry_run=False, backup=True, log_fn=self._log
                )
        self.assertFalse(backup_path.exists())
        locker.execute("ROLLBACK")
        self.assertEqual(self._count_annotations(), 0)

        migrate_module.migrate(
            db_path=self.db_path, dry_run=False, backup=True, log_fn=self._log
        )
        backup = sqlite3.connect(str(backup_path))
        self.addCleanup(backup.close)
        self.assertEqual(
            backup.execute("SELECT COUNT(*) FROM triples").fetchone()[0], 1
        )
        self.assertEqual(self._count_annotations(), 1)

    def test_backup_does_not_overwrite_existing(self):
        """If a backup already exists (e.g., earlier failed migration),
        don't overwrite it — the existing backup is likely closer to
        the user's original state."""
        self._seed_legacy_triples(
            [("mem-1", "mentions", "Alice", "extraction", 0.9)]
        )

        # Pre-create a backup file with sentinel content
        backup_path = Path(str(self.db_path) + ".pre_e6_backup")
        backup_path.write_bytes(b"existing backup content")

        migrate_module.migrate(
            db_path=self.db_path, dry_run=False, backup=True, log_fn=self._log
        )

        # Backup contents unchanged
        self.assertEqual(backup_path.read_bytes(), b"existing backup content")

    def test_no_backup_flag_skips_file(self):
        self._seed_legacy_triples(
            [("mem-1", "mentions", "Alice", "extraction", 0.9)]
        )

        migrate_module.migrate(
            db_path=self.db_path, dry_run=False, backup=False, log_fn=self._log
        )

        backup_path = Path(str(self.db_path) + ".pre_e6_backup")
        self.assertFalse(backup_path.exists())


class TestHasPendingMigration(unittest.TestCase):
    """`has_pending_migration` is the cheap pre-flight check used by
    BeamMemory's auto-migrate hook to short-circuit on every init."""

    def setUp(self):
        self.tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        self.tmp.close()
        self.db_path = Path(self.tmp.name)

    def tearDown(self):
        try:
            os.unlink(self.tmp.name)
        except OSError:
            pass

    def test_empty_db_has_no_pending(self):
        sqlite3.connect(str(self.db_path)).close()
        conn = sqlite3.connect(str(self.db_path))
        try:
            self.assertFalse(migrate_module.has_pending_migration(conn))
        finally:
            conn.close()

    def test_triples_without_annotations_kinds_has_no_pending(self):
        """Current-truth rows (non-annotation predicates) don't trigger."""
        from mnemosyne.core.triples import init_triples
        init_triples(self.db_path)
        conn = sqlite3.connect(str(self.db_path))
        conn.execute(
            "INSERT INTO triples (subject, predicate, object, valid_from) "
            "VALUES ('user', 'prefers', 'concise', '2026-01-01')"
        )
        conn.commit()
        try:
            self.assertFalse(migrate_module.has_pending_migration(conn))
        finally:
            conn.close()

    def test_unmigrated_annotation_row_has_pending(self):
        from mnemosyne.core.triples import init_triples
        init_triples(self.db_path)
        conn = sqlite3.connect(str(self.db_path))
        conn.execute(
            "INSERT INTO triples (subject, predicate, object, valid_from) "
            "VALUES ('mem-1', 'mentions', 'Alice', '2026-01-01')"
        )
        conn.commit()
        try:
            self.assertTrue(migrate_module.has_pending_migration(conn))
        finally:
            conn.close()

    def test_after_migration_no_pending(self):
        """Post-migration the fast-path should return False, allowing
        BeamMemory init to skip the heavyweight classify scan."""
        from mnemosyne.core.triples import init_triples
        init_triples(self.db_path)
        conn = sqlite3.connect(str(self.db_path))
        conn.execute(
            "INSERT INTO triples (subject, predicate, object, valid_from) "
            "VALUES ('mem-1', 'mentions', 'Alice', '2026-01-01')"
        )
        conn.commit()
        conn.close()

        migrate_module.migrate(
            db_path=self.db_path, dry_run=False, backup=False, log_fn=lambda _: None
        )

        conn = sqlite3.connect(str(self.db_path))
        try:
            self.assertFalse(migrate_module.has_pending_migration(conn))
        finally:
            conn.close()


class TestMigrationViaCLI(unittest.TestCase):
    """Exercise the argparse / main() entry point."""

    def setUp(self):
        self.tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        self.tmp.close()
        self.db_path = Path(self.tmp.name)

        # Seed
        store = TripleStore(db_path=self.db_path)
        store.conn.execute(
            """
            INSERT INTO triples
                (subject, predicate, object, valid_from, source, confidence)
            VALUES ('mem-1', 'mentions', 'Alice', '2026-05-10', 'test', 1.0)
            """
        )
        store.conn.commit()
        store.conn.close()

    def tearDown(self):
        for suffix in ("", ".pre_e6_backup"):
            try:
                os.unlink(str(self.tmp.name) + suffix)
            except OSError:
                pass

    def test_main_returns_0_on_success(self):
        rc = cli_module.main(
            ["--db", str(self.db_path), "--no-backup"]
        )
        self.assertEqual(rc, 0)

    def test_main_returns_2_on_dry_run_with_pending_work(self):
        rc = cli_module.main(
            ["--db", str(self.db_path), "--dry-run", "--no-backup"]
        )
        self.assertEqual(rc, 2)

    def test_main_returns_1_on_missing_db(self):
        rc = cli_module.main(["--db", "/nonexistent/path.db"])
        self.assertEqual(rc, 1)


if __name__ == "__main__":
    unittest.main()

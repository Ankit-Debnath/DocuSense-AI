"""
Unit & Integration Tests for Pending File Deletions Reliability & Maintenance CLI
================================================================================
Verifies:
  1. Successful retry unlinking and outbox record removal.
  2. Missing physical file cleanup (purges orphan outbox record).
  3. Re-referenced file detection (preserves physical file and clears outbox).
  4. Transient OS/file-locking errors trigger exponential backoff and release lock.
  5. Terminal failure capping when retry limit is reached (status='failed').
  6. Expired processing lease reclamation by subsequent workers.
  7. Multi-worker concurrency safety under simulated parallel execution.
  8. Flask CLI 'cleanup-deletions' command execution and output.
"""

import os
import shutil
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from app import create_app
from config import Config
from database.db import get_db, init_db
from database.models import (
    delete_physical_pdf_file,
    retry_pending_file_deletions,
)


class DeletionsReliabilityTestConfig(Config):
    TESTING = True
    WTF_CSRF_ENABLED = False
    SECRET_KEY = "test-secret-key-for-pending-deletions"


class PendingDeletionsReliabilityTestCase(unittest.TestCase):
    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.test_upload_dir = os.path.join(self.test_dir, "uploads")
        self.test_instance_dir = os.path.join(self.test_dir, "instance")
        os.makedirs(self.test_upload_dir, exist_ok=True)
        os.makedirs(self.test_instance_dir, exist_ok=True)
        self.test_db_path = os.path.join(self.test_instance_dir, "test.db")

        class CustomConfig(DeletionsReliabilityTestConfig):
            UPLOAD_FOLDER = self.test_upload_dir
            INSTANCE_FOLDER = self.test_instance_dir
            DATABASE_PATH = self.test_db_path

        self.app = create_app(CustomConfig)
        self.client = self.app.test_client()

    def tearDown(self):
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def _create_physical_file(self, filename: str) -> str:
        filepath = os.path.join(self.test_upload_dir, filename)
        with open(filepath, "wb") as f:
            f.write(b"%PDF-1.4 simulated test file content\n")
        return filepath

    # =========================================================================
    # 1. Successful Retry
    # =========================================================================

    def test_retry_successful_unlinking_and_cleanup(self):
        """Physical file deletion succeeds on retry, removing the outbox record."""
        filename = "retry_success_test.pdf"
        filepath = self._create_physical_file(filename)

        # Enqueue pending deletion with next_retry_at=0
        conn = get_db(self.test_db_path)
        with conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT INTO pending_file_deletions (filename, retry_count, status, next_retry_at)
                VALUES (?, 0, 'pending', 0)
                """,
                (filename,)
            )
        conn.close()

        self.assertTrue(os.path.exists(filepath))

        stats = retry_pending_file_deletions(
            upload_folder=self.test_upload_dir,
            db_path=self.test_db_path
        )

        self.assertEqual(stats["attempted"], 1)
        self.assertEqual(stats["cleaned"], 1)
        self.assertEqual(stats["failed"], 0)
        self.assertFalse(os.path.exists(filepath))

        # Check DB outbox is empty
        conn = get_db(self.test_db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM pending_file_deletions WHERE filename = ?", (filename,))
        count = cursor.fetchone()[0]
        conn.close()
        self.assertEqual(count, 0)

    # =========================================================================
    # 2. Non-existent Physical File
    # =========================================================================

    def test_retry_nonexistent_file_purges_record(self):
        """If file was already removed externally, retry cleans up the outbox record."""
        filename = "already_gone.pdf"
        filepath = os.path.join(self.test_upload_dir, filename)
        if os.path.exists(filepath):
            os.remove(filepath)

        conn = get_db(self.test_db_path)
        with conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT INTO pending_file_deletions (filename, retry_count, status, next_retry_at)
                VALUES (?, 0, 'pending', 0)
                """,
                (filename,)
            )
        conn.close()

        stats = retry_pending_file_deletions(
            upload_folder=self.test_upload_dir,
            db_path=self.test_db_path
        )

        self.assertEqual(stats["cleaned"], 1)
        self.assertEqual(stats["failed"], 0)

        conn = get_db(self.test_db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM pending_file_deletions WHERE filename = ?", (filename,))
        count = cursor.fetchone()[0]
        conn.close()
        self.assertEqual(count, 0)

    # =========================================================================
    # 3. Re-referenced File Handling
    # =========================================================================

    def test_retry_rereferenced_file_preserves_file_and_removes_job(self):
        """Files re-referenced by active document records are preserved on disk."""
        from database.models import create_user
        uid = create_user("ref_user@example.com", "Password123!", is_verified=True, db_path=self.test_db_path)

        filename = "rereferenced_doc.pdf"
        filepath = self._create_physical_file(filename)

        conn = get_db(self.test_db_path)
        with conn:
            cursor = conn.cursor()
            # Insert active document referencing this filename
            cursor.execute(
                """
                INSERT INTO documents (filename, original_filename, page_count, character_count, status, user_id)
                VALUES (?, 'orig.pdf', 1, 100, 'processed', ?)
                """,
                (filename, uid)
            )
            cursor.execute(
                """
                INSERT INTO pending_file_deletions (filename, retry_count, status, next_retry_at)
                VALUES (?, 0, 'pending', 0)
                """,
                (filename,)
            )
        conn.close()

        stats = retry_pending_file_deletions(
            upload_folder=self.test_upload_dir,
            db_path=self.test_db_path
        )

        self.assertEqual(stats["skipped_referenced"], 1)
        self.assertEqual(stats["cleaned"], 0)
        self.assertTrue(os.path.exists(filepath))

        # Check job removed from pending_file_deletions table
        conn = get_db(self.test_db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM pending_file_deletions WHERE filename = ?", (filename,))
        count = cursor.fetchone()[0]
        conn.close()
        self.assertEqual(count, 0)

    # =========================================================================
    # 4. OS Error & Exponential Backoff
    # =========================================================================

    def test_retry_oserror_advances_retry_count_and_backoff(self):
        """Transient OS errors increment retry_count, calculate future next_retry_at, and unlock."""
        filename = "locked_file.pdf"
        filepath = self._create_physical_file(filename)

        conn = get_db(self.test_db_path)
        with conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT INTO pending_file_deletions (filename, retry_count, status, next_retry_at)
                VALUES (?, 1, 'pending', 0)
                """,
                (filename,)
            )
        conn.close()

        with patch("os.remove", side_effect=PermissionError("WinError 32: The process cannot access the file")):
            stats = retry_pending_file_deletions(
                upload_folder=self.test_upload_dir,
                db_path=self.test_db_path
            )

        self.assertEqual(stats["failed"], 1)
        self.assertEqual(stats["cleaned"], 0)
        self.assertTrue(os.path.exists(filepath))

        conn = get_db(self.test_db_path)
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT retry_count, status, next_retry_at, locked_at, last_error
            FROM pending_file_deletions
            WHERE filename = ?
            """,
            (filename,)
        )
        row = cursor.fetchone()
        conn.close()

        self.assertIsNotNone(row)
        self.assertEqual(row["retry_count"], 2)
        self.assertEqual(row["status"], "pending")
        self.assertIsNone(row["locked_at"])  # lock released
        self.assertIn("PermissionError", row["last_error"])
        # Backoff: min(3600, 5 * (2 ** 2)) = 20s
        self.assertGreater(row["next_retry_at"], time.time())

    # =========================================================================
    # 5. Terminal Failure Cap
    # =========================================================================

    def test_retry_exceeding_max_retries_marks_terminal_failure(self):
        """When retries reach max_retries limit, status transitions permanently to 'failed'."""
        filename = "permanently_locked.pdf"
        filepath = self._create_physical_file(filename)

        conn = get_db(self.test_db_path)
        with conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT INTO pending_file_deletions (filename, retry_count, status, next_retry_at)
                VALUES (?, 4, 'pending', 0)
                """,
                (filename,)
            )
        conn.close()

        with patch("os.remove", side_effect=OSError("Hardware I/O error")):
            stats = retry_pending_file_deletions(
                upload_folder=self.test_upload_dir,
                db_path=self.test_db_path,
                max_retries=5
            )

        self.assertEqual(stats["failed"], 1)

        conn = get_db(self.test_db_path)
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT retry_count, status, last_error, locked_at
            FROM pending_file_deletions
            WHERE filename = ?
            """,
            (filename,)
        )
        row = cursor.fetchone()
        conn.close()

        self.assertIsNotNone(row)
        self.assertEqual(row["retry_count"], 5)
        self.assertEqual(row["status"], "failed")
        self.assertIsNone(row["locked_at"])
        self.assertIn("Hardware I/O error", row["last_error"])

        # Running again without failed status inclusion should not pick it up
        stats_subsequent = retry_pending_file_deletions(
            upload_folder=self.test_upload_dir,
            db_path=self.test_db_path,
            max_retries=5
        )
        self.assertEqual(stats_subsequent["attempted"], 0)

    # =========================================================================
    # 6. Expired Processing Lease Recovery
    # =========================================================================

    def test_expired_processing_lease_recovery(self):
        """A stale job whose worker crashed during processing (lease expired) is reclaimed."""
        filename = "abandoned_job.pdf"
        filepath = self._create_physical_file(filename)

        stale_lock_time = time.time() - 400  # older than 300s lease
        conn = get_db(self.test_db_path)
        with conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT INTO pending_file_deletions (filename, retry_count, status, locked_at)
                VALUES (?, 1, 'processing', ?)
                """,
                (filename, stale_lock_time)
            )
        conn.close()

        stats = retry_pending_file_deletions(
            upload_folder=self.test_upload_dir,
            db_path=self.test_db_path,
            lease_seconds=300
        )

        self.assertEqual(stats["attempted"], 1)
        self.assertEqual(stats["cleaned"], 1)
        self.assertFalse(os.path.exists(filepath))

    # =========================================================================
    # 7. Concurrent Worker Simulation
    # =========================================================================

    def test_concurrent_worker_simulation(self):
        """Multiple concurrent workers process pending jobs without conflict or duplicate work."""
        file_count = 12
        filenames = [f"concurrent_test_{i}.pdf" for i in range(file_count)]
        for fname in filenames:
            self._create_physical_file(fname)

        conn = get_db(self.test_db_path)
        with conn:
            cursor = conn.cursor()
            for fname in filenames:
                cursor.execute(
                    """
                    INSERT INTO pending_file_deletions (filename, retry_count, status, next_retry_at)
                    VALUES (?, 0, 'pending', 0)
                    """,
                    (fname,)
                )
        conn.close()

        def worker_task():
            return retry_pending_file_deletions(
                upload_folder=self.test_upload_dir,
                db_path=self.test_db_path,
                batch_size=5
            )

        with ThreadPoolExecutor(max_workers=4) as executor:
            futures = [executor.submit(worker_task) for _ in range(4)]
            results = [f.result() for f in futures]

        total_cleaned = sum(r["cleaned"] for r in results)
        total_failed = sum(r["failed"] for r in results)

        self.assertEqual(total_failed, 0)
        # Check all physical files are cleaned up
        for fname in filenames:
            self.assertFalse(os.path.exists(os.path.join(self.test_upload_dir, fname)))

        # Remaining in DB should be zero
        conn = get_db(self.test_db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM pending_file_deletions")
        remaining = cursor.fetchone()[0]
        conn.close()
        self.assertEqual(remaining, 0)

    # =========================================================================
    # 8. CLI Command Execution
    # =========================================================================

    def test_cli_cleanup_deletions_command(self):
        """flask cleanup-deletions CLI command executes successfully and prints stats."""
        filename = "cli_test_file.pdf"
        filepath = self._create_physical_file(filename)

        conn = get_db(self.test_db_path)
        with conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT INTO pending_file_deletions (filename, retry_count, status, next_retry_at)
                VALUES (?, 0, 'pending', 0)
                """,
                (filename,)
            )
        conn.close()

        runner = self.app.test_cli_runner()
        result = runner.invoke(args=["cleanup-deletions", "--batch-size", "10", "--max-retries", "5"])

        self.assertEqual(result.exit_code, 0)
        self.assertIn("Cleanup complete:", result.output)
        self.assertIn("cleaned=1", result.output)
        self.assertFalse(os.path.exists(filepath))


if __name__ == "__main__":
    unittest.main()

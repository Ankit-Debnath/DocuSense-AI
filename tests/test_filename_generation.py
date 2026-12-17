"""
Tests for Filename Generation, Full UUID4 Entropy & Deletion Isolation
======================================================================
Verifies:
  1. Generated filenames contain the complete 32-character hexadecimal UUID4 prefix.
  2. Sequential generations produce unique collision-free filenames.
  3. Sanitization of directory traversal characters and special characters.
  4. Preservation of file extensions.
  5. Backward compatibility for existing stored filenames (8-character prefixes).
  6. Isolation of pending deletion jobs (deleting file A never deletes file B even if sharing base suffix).
"""

import os
import shutil
import string
import tempfile
import unittest
import uuid
from unittest.mock import patch

from database.db import get_db, init_db
from database.models import (
    retry_pending_file_deletions,
    validate_filename_for_deletion,
)
from pdf_processing.validator import generate_safe_filename
from routes.pdf_routes import _validate_stored_filename


class FilenameGenerationTestCase(unittest.TestCase):
    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.test_upload_dir = os.path.join(self.test_dir, "uploads")
        self.test_instance_dir = os.path.join(self.test_dir, "instance")
        os.makedirs(self.test_upload_dir, exist_ok=True)
        os.makedirs(self.test_instance_dir, exist_ok=True)
        self.test_db_path = os.path.join(self.test_instance_dir, "test.db")
        init_db(self.test_db_path)

    def tearDown(self):
        shutil.rmtree(self.test_dir, ignore_errors=True)

    # =========================================================================
    # 1. Complete UUID4 Prefix Verification
    # =========================================================================

    def test_generated_filename_contains_complete_uuid4_prefix(self):
        """Generated filename must contain full 32-character hex UUID4 representation."""
        deterministic_uuid = uuid.UUID("12345678-1234-5678-1234-567812345678")
        with patch("uuid.uuid4", return_value=deterministic_uuid):
            safe_name = generate_safe_filename("quarterly_report.pdf")

        expected_prefix = "12345678123456781234567812345678"
        self.assertEqual(len(expected_prefix), 32)
        self.assertEqual(safe_name, f"{expected_prefix}_quarterly_report.pdf")

        # Test live generation without mock
        live_safe_name = generate_safe_filename("annual_review.pdf")
        prefix, sep, suffix = live_safe_name.partition("_")
        self.assertEqual(sep, "_")
        self.assertEqual(len(prefix), 32)
        self.assertTrue(all(c in string.hexdigits for c in prefix))
        self.assertEqual(suffix, "annual_review.pdf")

    # =========================================================================
    # 2. Entropy and Uniqueness Across Generations
    # =========================================================================

    def test_different_generations_produce_different_filenames(self):
        """Repeated invocations for identical filename must produce completely distinct outputs."""
        generated = [generate_safe_filename("document.pdf") for _ in range(100)]
        self.assertEqual(len(generated), 100)
        self.assertEqual(len(set(generated)), 100)

    # =========================================================================
    # 3. Path Traversal & Special Character Sanitization
    # =========================================================================

    def test_sanitized_original_filenames_remain_correct(self):
        """Path traversal sequences and unsafe characters must be sanitized."""
        unsafe_traversal = "../../../etc/passwd.pdf"
        safe_traversal = generate_safe_filename(unsafe_traversal)
        self.assertNotIn("..", safe_traversal)
        self.assertNotIn("/", safe_traversal)
        self.assertNotIn("\\", safe_traversal)
        self.assertTrue(safe_traversal.endswith("etc_passwd.pdf"))

        unsafe_chars = "Quarterly Report (Draft #2) [FINAL]!.pdf"
        safe_chars = generate_safe_filename(unsafe_chars)
        self.assertTrue(safe_chars.endswith("Quarterly_Report_Draft_2_FINAL.pdf"))

        # Empty or dot-only original filename falls back to document.pdf
        empty_safe = generate_safe_filename("")
        self.assertTrue(empty_safe.endswith("document.pdf"))

        dots_safe = generate_safe_filename("...")
        self.assertTrue(dots_safe.endswith("document.pdf"))

    # =========================================================================
    # 4. File Extension Preservation
    # =========================================================================

    def test_file_extensions_preserved(self):
        """Extensions such as .pdf and uppercase variants must be preserved."""
        res_standard = generate_safe_filename("whitepaper.pdf")
        self.assertTrue(res_standard.endswith(".pdf"))

        res_upper = generate_safe_filename("whitepaper.PDF")
        self.assertTrue(res_upper.endswith(".PDF") or res_upper.endswith(".pdf"))

        res_multipart = generate_safe_filename("archive.v1.pdf")
        self.assertTrue(res_multipart.endswith("archive.v1.pdf"))

    # =========================================================================
    # 5. Compatibility with Existing Stored Filenames
    # =========================================================================

    def test_existing_stored_filenames_remain_valid(self):
        """Existing filenames with 8-character prefixes or custom names remain fully valid."""
        legacy_filename = "a1b2c3d4_legacy_document.pdf"
        full_uuid_filename = "12345678123456781234567812345678_new_document.pdf"

        # Create dummy physical files so os.path.isfile checks succeed
        path_legacy_disk = os.path.join(self.test_upload_dir, legacy_filename)
        path_full_disk = os.path.join(self.test_upload_dir, full_uuid_filename)
        with open(path_legacy_disk, "wb") as f:
            f.write(b"%PDF-1.4 legacy\n")
        with open(path_full_disk, "wb") as f:
            f.write(b"%PDF-1.4 full\n")

        # Validate stored filename in upload router
        is_safe_legacy, path_legacy = _validate_stored_filename(legacy_filename, self.test_upload_dir)
        self.assertTrue(is_safe_legacy)
        self.assertEqual(path_legacy, os.path.realpath(path_legacy_disk))

        is_safe_full, path_full = _validate_stored_filename(full_uuid_filename, self.test_upload_dir)
        self.assertTrue(is_safe_full)
        self.assertEqual(path_full, os.path.realpath(path_full_disk))

        # Validate deletion validator
        is_del_safe_legacy, del_path_legacy = validate_filename_for_deletion(legacy_filename, self.test_upload_dir)
        self.assertTrue(is_del_safe_legacy)
        self.assertEqual(del_path_legacy, os.path.realpath(path_legacy_disk))

        is_del_safe_full, del_path_full = validate_filename_for_deletion(full_uuid_filename, self.test_upload_dir)
        self.assertTrue(is_del_safe_full)
        self.assertEqual(del_path_full, os.path.realpath(path_full_disk))

    # =========================================================================
    # 6. Deletion Isolation Between Filenames Sharing Same Suffix
    # =========================================================================

    def test_pending_deletion_isolation_between_distinct_generated_filenames(self):
        """Deleting file A never touches file B, even if both share identical original suffix."""
        fname_a = "11111111111111111111111111111111_quarterly_report.pdf"
        fname_b = "22222222222222222222222222222222_quarterly_report.pdf"

        path_a = os.path.join(self.test_upload_dir, fname_a)
        path_b = os.path.join(self.test_upload_dir, fname_b)

        with open(path_a, "wb") as f:
            f.write(b"%PDF-1.4 file A content\n")
        with open(path_b, "wb") as f:
            f.write(b"%PDF-1.4 file B content\n")

        self.assertTrue(os.path.exists(path_a))
        self.assertTrue(os.path.exists(path_b))

        # Enqueue pending deletion strictly for file A
        conn = get_db(self.test_db_path)
        with conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT INTO pending_file_deletions (filename, retry_count, status, next_retry_at)
                VALUES (?, 0, 'pending', 0)
                """,
                (fname_a,)
            )
        conn.close()

        # Run outbox retry cleanup
        stats = retry_pending_file_deletions(
            upload_folder=self.test_upload_dir,
            db_path=self.test_db_path
        )

        self.assertEqual(stats["cleaned"], 1)
        self.assertEqual(stats["failed"], 0)

        # File A must be removed; File B must remain completely intact
        self.assertFalse(os.path.exists(path_a))
        self.assertTrue(os.path.exists(path_b))

        # Verify DB outbox cleared for file A
        conn = get_db(self.test_db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM pending_file_deletions WHERE filename = ?", (fname_a,))
        count = cursor.fetchone()[0]
        conn.close()
        self.assertEqual(count, 0)


if __name__ == "__main__":
    unittest.main()

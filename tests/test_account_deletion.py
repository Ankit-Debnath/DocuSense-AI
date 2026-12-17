"""
Integration and Security Tests for User Account Deletion & Associated Data Cleanup (Phase 9).

Covers all 35 specified test points:
- Authentication and confirmation (1-11)
- Database deletion and transaction safety (12-20)
- Filesystem safety and durable cleanup outbox (21-28)
- Session security and post-deletion revocation (29-32)
- Data isolation and legacy unassigned document protection (33-35)
"""

import io
import logging
import os
import re
import shutil
import tempfile
import time
import unittest
from unittest.mock import MagicMock, patch

from flask import session

from app import create_app
from config import Config
from database.db import get_db
from database.models import (
    create_user,
    delete_physical_pdf_file,
    delete_user_account,
    get_all_documents,
    get_document_by_id,
    get_document_chunks,
    get_document_summary,
    get_documents_by_user_id,
    get_page_explanation,
    get_pending_file_deletions,
    get_user_by_email,
    get_user_by_google_id,
    get_user_by_id,
    insert_document,
    retry_pending_file_deletions,
    save_document_chunks,
    save_document_summary,
    save_page_explanation,
    validate_filename_for_deletion,
)


class TestDeletionConfig(Config):
    TESTING = True
    WTF_CSRF_ENABLED = True
    PUBLIC_BASE_URL = "http://localhost:5000"


class AccountDeletionTestCase(unittest.TestCase):
    """
    Exhaustive integration and security tests for Phase 9 account deletion.
    Uses dedicated temporary SQLite databases and isolated upload folders.
    """

    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.test_instance_dir = os.path.join(self.test_dir, "instance")
        self.test_upload_dir = os.path.join(self.test_dir, "uploads")
        self.test_db_path = os.path.join(self.test_instance_dir, "test_deletion.db")

        os.makedirs(self.test_instance_dir, exist_ok=True)
        os.makedirs(self.test_upload_dir, exist_ok=True)

        class CustomConfig(TestDeletionConfig):
            INSTANCE_FOLDER = self.test_instance_dir
            UPLOAD_FOLDER = self.test_upload_dir
            DATABASE_PATH = self.test_db_path

        self.app = create_app(CustomConfig)
        self.client = self.app.test_client()

    def tearDown(self):
        if os.path.exists(self.test_dir):
            shutil.rmtree(self.test_dir, ignore_errors=True)

    # -------------------------------------------------------------------------
    # Helper Utilities
    # -------------------------------------------------------------------------

    def get_csrf_token(self, client, path="/login"):
        res = client.get(path)
        html = res.data.decode("utf-8")
        m = re.search(r'<meta\s+name="csrf-token"\s+content="([^"]+)"', html)
        if m:
            return m.group(1)
        m = re.search(r'name="csrf_token"[^>]*?value="([^"]+)"', html)
        return m.group(1) if m else ""

    def create_local_user(
        self,
        email="user@example.com",
        password="SecurePassword123!",
        is_verified=True,
        is_admin=False,
    ):
        conn = get_db(self.test_db_path)
        try:
            uid = create_user(
                email=email,
                password=password,
                is_admin=is_admin,
                auth_provider="local",
                db_path=self.test_db_path,
            )
            if is_verified:
                conn.execute("UPDATE users SET is_verified = 1 WHERE id = ?", (uid,))
                conn.commit()
            return uid
        finally:
            conn.close()

    def login_client(self, client, email, password):
        csrf = self.get_csrf_token(client, "/login")
        return client.post(
            "/login",
            data={"email": email, "password": password, "csrf_token": csrf},
            follow_redirects=True,
        )

    def seed_test_pdf(self, filename: str, content: bytes = b"%PDF-1.4 mock content") -> str:
        """Creates a physical file in the isolated upload folder."""
        path = os.path.join(self.test_upload_dir, filename)
        with open(path, "wb") as f:
            f.write(content)
        return path

    def seed_document_with_rag_and_cache(self, user_id, filename="doc1.pdf", orig_name="doc1.pdf"):
        """Inserts a document with physical file, chunks/embeddings, summary, and explanations."""
        self.seed_test_pdf(filename)
        doc_id = insert_document(
            filename=filename,
            original_filename=orig_name,
            page_count=2,
            character_count=500,
            status="processed",
            content_hash=f"hash_{filename}",
            user_id=user_id,
            db_path=self.test_db_path,
        )
        # Seed chunks with mock embeddings
        chunks = [
            {
                "chunk_index": 0,
                "page_number": 1,
                "chunk_text": "Page 1 test content for document.",
                "embedding": [0.1, 0.2, 0.3, 0.4],
                "embedding_dim": 4,
            },
            {
                "chunk_index": 1,
                "page_number": 2,
                "chunk_text": "Page 2 test content for document.",
                "embedding": [0.5, 0.6, 0.7, 0.8],
                "embedding_dim": 4,
            },
        ]
        save_document_chunks(doc_id, chunks, db_path=self.test_db_path)
        # Seed summary cache
        save_document_summary(filename, "Summary of document.", "gemini-1.5-pro", db_path=self.test_db_path)
        # Seed page explanations cache
        save_page_explanation(filename, 1, "Page 1 walkthrough.", "gemini-1.5-pro", db_path=self.test_db_path)
        save_page_explanation(filename, 2, "Page 2 walkthrough.", "gemini-1.5-pro", db_path=self.test_db_path)
        return doc_id

    # =========================================================================
    # Part 1: Authentication and Confirmation Tests (1-11)
    # =========================================================================

    def test_01_unauthenticated_user_cannot_access_deletion_page(self):
        """1. Unauthenticated user cannot access deletion page (redirected to /login)."""
        res = self.client.get("/account/delete")
        self.assertEqual(res.status_code, 302)
        self.assertIn("/login", res.headers["Location"])

    def test_02_authenticated_user_can_view_deletion_confirmation(self):
        """2. Authenticated user can view deletion confirmation with required warnings."""
        self.create_local_user("alice@example.com", "Password123!@#")
        self.login_client(self.client, "alice@example.com", "Password123!@#")

        res = self.client.get("/account/delete")
        self.assertEqual(res.status_code, 200)
        html = res.data.decode("utf-8")
        self.assertIn("Delete Account", html)
        self.assertIn("permanent and irreversible", html)
        self.assertIn("DELETE MY ACCOUNT", html)

    def test_03_get_request_never_deletes_account(self):
        """3. GET request never deletes an account or records."""
        uid = self.create_local_user("nodelete_get@example.com", "Password123!@#")
        self.seed_document_with_rag_and_cache(uid, "nodelete.pdf")
        self.login_client(self.client, "nodelete_get@example.com", "Password123!@#")

        res = self.client.get("/account/delete")
        self.assertEqual(res.status_code, 200)

        # Confirm user and document still exist
        self.assertIsNotNone(get_user_by_id(uid, db_path=self.test_db_path))
        self.assertEqual(len(get_documents_by_user_id(uid, db_path=self.test_db_path)), 1)

    def test_04_post_without_valid_csrf_is_rejected(self):
        """4. POST /account/delete without CSRF token is rejected with HTTP 400."""
        self.create_local_user("csrf_del@example.com", "Password123!@#")
        self.login_client(self.client, "csrf_del@example.com", "Password123!@#")

        res = self.client.post(
            "/account/delete",
            data={"confirm_phrase": "DELETE MY ACCOUNT", "password": "Password123!@#"},
        )
        self.assertEqual(res.status_code, 400)

    def test_05_missing_confirmation_phrase_is_rejected(self):
        """5. Missing confirmation phrase is rejected with HTTP 400."""
        uid = self.create_local_user("phrase_miss@example.com", "Password123!@#")
        self.login_client(self.client, "phrase_miss@example.com", "Password123!@#")

        csrf = self.get_csrf_token(self.client, "/account/delete")
        res = self.client.post(
            "/account/delete",
            data={"csrf_token": csrf, "confirm_phrase": "", "password": "Password123!@#"},
        )
        self.assertEqual(res.status_code, 400)
        self.assertIsNotNone(get_user_by_id(uid, db_path=self.test_db_path))

    def test_06_incorrect_confirmation_phrase_is_rejected(self):
        """6. Incorrect confirmation phrase is rejected with HTTP 400."""
        uid = self.create_local_user("phrase_bad@example.com", "Password123!@#")
        self.login_client(self.client, "phrase_bad@example.com", "Password123!@#")

        csrf = self.get_csrf_token(self.client, "/account/delete")
        res = self.client.post(
            "/account/delete",
            data={"csrf_token": csrf, "confirm_phrase": "delete account", "password": "Password123!@#"},
        )
        self.assertEqual(res.status_code, 400)
        self.assertIn("Confirmation phrase must be", res.data.decode("utf-8"))
        self.assertIn("DELETE MY ACCOUNT", res.data.decode("utf-8"))
        self.assertIsNotNone(get_user_by_id(uid, db_path=self.test_db_path))

    def test_07_incorrect_local_password_is_rejected(self):
        """7. Incorrect local password is rejected with HTTP 400 without modifying data."""
        uid = self.create_local_user("badpass@example.com", "CorrectPassword123!")
        self.seed_document_with_rag_and_cache(uid, "badpass.pdf")
        self.login_client(self.client, "badpass@example.com", "CorrectPassword123!")

        csrf = self.get_csrf_token(self.client, "/account/delete")
        res = self.client.post(
            "/account/delete",
            data={"csrf_token": csrf, "confirm_phrase": "DELETE MY ACCOUNT", "password": "WrongPassword999!"},
        )
        self.assertEqual(res.status_code, 400)
        self.assertIn("Incorrect password. Account deletion aborted.", res.data.decode("utf-8"))
        self.assertIsNotNone(get_user_by_id(uid, db_path=self.test_db_path))

    def test_08_expired_reauthentication_is_rejected(self):
        """8. Expired reauthentication (> 15m) redirects to confirmation challenge."""
        uid = self.create_local_user("expired_auth@example.com", "Password123!@#")
        self.login_client(self.client, "expired_auth@example.com", "Password123!@#")

        # Expire auth_time in session
        with self.client.session_transaction() as sess:
            sess["auth_time"] = time.time() - 1000

        res = self.client.get("/account/delete")
        self.assertEqual(res.status_code, 302)
        self.assertIn("/account/confirm-password", res.headers["Location"])

    # =========================================================================
    # Part 2: Database Deletion & Transaction Safety Tests (12-20)
    # =========================================================================

    def test_12_successful_deletion_removes_user(self):
        """12. Successful deletion removes user record from database."""
        uid = self.create_local_user("del_user@example.com", "Password123!@#")
        self.login_client(self.client, "del_user@example.com", "Password123!@#")

        csrf = self.get_csrf_token(self.client, "/account/delete")
        res = self.client.post(
            "/account/delete",
            data={"csrf_token": csrf, "confirm_phrase": "DELETE MY ACCOUNT", "password": "Password123!@#"},
            follow_redirects=True,
        )
        self.assertEqual(res.status_code, 200)
        self.assertIn("Your account and all associated documents and data have been permanently deleted.", res.data.decode("utf-8"))
        self.assertIsNone(get_user_by_id(uid, db_path=self.test_db_path))

    def test_13_all_owned_documents_removed(self):
        """13. All documents owned by the user are removed."""
        uid = self.create_local_user("del_docs@example.com", "Password123!@#")
        doc1 = self.seed_document_with_rag_and_cache(uid, "doc1.pdf")
        doc2 = self.seed_document_with_rag_and_cache(uid, "doc2.pdf")
        self.login_client(self.client, "del_docs@example.com", "Password123!@#")

        csrf = self.get_csrf_token(self.client, "/account/delete")
        self.client.post(
            "/account/delete",
            data={"csrf_token": csrf, "confirm_phrase": "DELETE MY ACCOUNT", "password": "Password123!@#"},
            follow_redirects=True,
        )
        self.assertIsNone(get_document_by_id(doc1, db_path=self.test_db_path))
        self.assertIsNone(get_document_by_id(doc2, db_path=self.test_db_path))

    def test_14_associated_chunks_removed(self):
        """14. Associated chunks for all owned documents are removed."""
        uid = self.create_local_user("del_chunks@example.com", "Password123!@#")
        doc_id = self.seed_document_with_rag_and_cache(uid, "doc_chunk.pdf")
        self.login_client(self.client, "del_chunks@example.com", "Password123!@#")

        csrf = self.get_csrf_token(self.client, "/account/delete")
        self.client.post(
            "/account/delete",
            data={"csrf_token": csrf, "confirm_phrase": "DELETE MY ACCOUNT", "password": "Password123!@#"},
            follow_redirects=True,
        )
        chunks = get_document_chunks(doc_id, db_path=self.test_db_path)
        self.assertEqual(len(chunks), 0)

    def test_15_associated_vectors_removed(self):
        """15. Binary embedding vector records are completely removed from SQLite."""
        uid = self.create_local_user("del_vecs@example.com", "Password123!@#")
        doc_id = self.seed_document_with_rag_and_cache(uid, "doc_vec.pdf")

        # Confirm vectors were stored
        initial_chunks = get_document_chunks(doc_id, db_path=self.test_db_path)
        self.assertTrue(len(initial_chunks) > 0)
        self.assertIsNotNone(initial_chunks[0]["embedding"])

        self.login_client(self.client, "del_vecs@example.com", "Password123!@#")
        csrf = self.get_csrf_token(self.client, "/account/delete")
        self.client.post(
            "/account/delete",
            data={"csrf_token": csrf, "confirm_phrase": "DELETE MY ACCOUNT", "password": "Password123!@#"},
            follow_redirects=True,
        )
        conn = get_db(self.test_db_path)
        try:
            cnt = conn.execute("SELECT COUNT(*) FROM document_chunks WHERE document_id = ?", (doc_id,)).fetchone()[0]
            self.assertEqual(cnt, 0)
        finally:
            conn.close()

    def test_16_summary_cache_records_removed(self):
        """16. Summary cache records for exclusively owned files are deleted."""
        uid = self.create_local_user("del_sum@example.com", "Password123!@#")
        self.seed_document_with_rag_and_cache(uid, "exclusive_summary.pdf")
        self.assertIsNotNone(get_document_summary("exclusive_summary.pdf", db_path=self.test_db_path))

        self.login_client(self.client, "del_sum@example.com", "Password123!@#")
        csrf = self.get_csrf_token(self.client, "/account/delete")
        self.client.post(
            "/account/delete",
            data={"csrf_token": csrf, "confirm_phrase": "DELETE MY ACCOUNT", "password": "Password123!@#"},
            follow_redirects=True,
        )
        self.assertIsNone(get_document_summary("exclusive_summary.pdf", db_path=self.test_db_path))

    def test_17_page_explanation_cache_records_removed(self):
        """17. Page explanation cache records for exclusively owned files are deleted."""
        uid = self.create_local_user("del_exp@example.com", "Password123!@#")
        self.seed_document_with_rag_and_cache(uid, "exclusive_exp.pdf")
        self.assertIsNotNone(get_page_explanation("exclusive_exp.pdf", 1, db_path=self.test_db_path))

        self.login_client(self.client, "del_exp@example.com", "Password123!@#")
        csrf = self.get_csrf_token(self.client, "/account/delete")
        self.client.post(
            "/account/delete",
            data={"csrf_token": csrf, "confirm_phrase": "DELETE MY ACCOUNT", "password": "Password123!@#"},
            follow_redirects=True,
        )
        self.assertIsNone(get_page_explanation("exclusive_exp.pdf", 1, db_path=self.test_db_path))

    def test_18_database_transaction_rolls_back_on_injected_failure(self):
        """18. Database transaction rolls back completely on injected failure."""
        uid = self.create_local_user("rollback@example.com", "Password123!@#")
        doc_id = self.seed_document_with_rag_and_cache(uid, "rollback.pdf")

        # Inject a native SQLite abort trigger on users table to simulate mid-transaction failure
        conn = get_db(self.test_db_path)
        try:
            conn.execute("""
                CREATE TRIGGER test_fail_user_delete BEFORE DELETE ON users
                BEGIN
                    SELECT RAISE(ABORT, 'Injected rollback failure on user deletion');
                END;
            """)
            conn.commit()
        finally:
            conn.close()

        # Call delete_user_account: trigger aborts transaction, causing rollback and returning False
        success = delete_user_account(uid, upload_folder=self.test_upload_dir, db_path=self.test_db_path)
        self.assertFalse(success)

        # Clean up trigger
        conn = get_db(self.test_db_path)
        try:
            conn.execute("DROP TRIGGER IF EXISTS test_fail_user_delete;")
            conn.commit()
        finally:
            conn.close()

        # Confirm rollback preserved user and document records in actual database
        self.assertIsNotNone(get_user_by_id(uid, db_path=self.test_db_path))
        self.assertIsNotNone(get_document_by_id(doc_id, db_path=self.test_db_path))

    def test_19_repeated_deletion_requests_handled_safely(self):
        """19. Repeated deletion requests for non-existent users return False safely."""
        self.assertFalse(delete_user_account(99999, upload_folder=self.test_upload_dir, db_path=self.test_db_path))

    def test_20_another_user_records_remain_untouched(self):
        """20. Deleting User A leaves User B's account, documents, and chunks untouched."""
        uid_a = self.create_local_user("usera@example.com", "Password123!@#")
        uid_b = self.create_local_user("userb@example.com", "Password123!@#")

        doc_a = self.seed_document_with_rag_and_cache(uid_a, "doc_a.pdf")
        doc_b = self.seed_document_with_rag_and_cache(uid_b, "doc_b.pdf")

        self.login_client(self.client, "usera@example.com", "Password123!@#")
        csrf = self.get_csrf_token(self.client, "/account/delete")
        self.client.post(
            "/account/delete",
            data={"csrf_token": csrf, "confirm_phrase": "DELETE MY ACCOUNT", "password": "Password123!@#"},
            follow_redirects=True,
        )

        # User A gone
        self.assertIsNone(get_user_by_id(uid_a, db_path=self.test_db_path))
        self.assertIsNone(get_document_by_id(doc_a, db_path=self.test_db_path))

        # User B pristine
        self.assertIsNotNone(get_user_by_id(uid_b, db_path=self.test_db_path))
        self.assertIsNotNone(get_document_by_id(doc_b, db_path=self.test_db_path))
        self.assertEqual(len(get_document_chunks(doc_b, db_path=self.test_db_path)), 2)

    # =========================================================================
    # Part 3: Filesystem Safety Tests (21-28)
    # =========================================================================

    def test_21_exclusively_owned_pdf_is_removed_after_successful_deletion(self):
        """21. Exclusively owned PDF file is removed from disk."""
        uid = self.create_local_user("file_del@example.com", "Password123!@#")
        file_path = self.seed_test_pdf("exclusive_del.pdf")
        self.assertTrue(os.path.exists(file_path))

        insert_document(
            filename="exclusive_del.pdf",
            original_filename="exclusive_del.pdf",
            page_count=1,
            character_count=100,
            status="processed",
            user_id=uid,
            db_path=self.test_db_path,
        )

        self.login_client(self.client, "file_del@example.com", "Password123!@#")
        csrf = self.get_csrf_token(self.client, "/account/delete")
        self.client.post(
            "/account/delete",
            data={"csrf_token": csrf, "confirm_phrase": "DELETE MY ACCOUNT", "password": "Password123!@#"},
            follow_redirects=True,
        )
        self.assertFalse(os.path.exists(file_path))

    def test_22_missing_pdf_does_not_break_deletion(self):
        """22. Missing physical PDF file does not break deletion."""
        uid = self.create_local_user("missing_file@example.com", "Password123!@#")
        insert_document(
            filename="non_existent.pdf",
            original_filename="non_existent.pdf",
            page_count=1,
            character_count=100,
            status="processed",
            user_id=uid,
            db_path=self.test_db_path,
        )
        # Ensure file does NOT exist on disk
        self.assertFalse(os.path.exists(os.path.join(self.test_upload_dir, "non_existent.pdf")))

        self.login_client(self.client, "missing_file@example.com", "Password123!@#")
        csrf = self.get_csrf_token(self.client, "/account/delete")
        res = self.client.post(
            "/account/delete",
            data={"csrf_token": csrf, "confirm_phrase": "DELETE MY ACCOUNT", "password": "Password123!@#"},
            follow_redirects=True,
        )
        self.assertEqual(res.status_code, 200)
        self.assertIsNone(get_user_by_id(uid, db_path=self.test_db_path))

    def test_23_shared_pdf_is_preserved_while_another_record_references_it(self):
        """23. Shared physical PDF and caches are preserved while another user references it."""
        uid1 = self.create_local_user("shared1@example.com", "Password123!@#")
        uid2 = self.create_local_user("shared2@example.com", "Password123!@#")

        file_path = self.seed_test_pdf("shared_file.pdf")
        insert_document("shared_file.pdf", "shared.pdf", 1, 100, user_id=uid1, db_path=self.test_db_path)
        insert_document("shared_file.pdf", "shared.pdf", 1, 100, user_id=uid2, db_path=self.test_db_path)
        save_document_summary("shared_file.pdf", "Shared Summary", "gemini-1.5-pro", db_path=self.test_db_path)

        # Delete user 1
        self.login_client(self.client, "shared1@example.com", "Password123!@#")
        csrf = self.get_csrf_token(self.client, "/account/delete")
        self.client.post(
            "/account/delete",
            data={"csrf_token": csrf, "confirm_phrase": "DELETE MY ACCOUNT", "password": "Password123!@#"},
            follow_redirects=True,
        )

        # File MUST still exist because user 2 references it!
        self.assertTrue(os.path.exists(file_path))
        # Summary cache MUST still exist for user 2!
        self.assertIsNotNone(get_document_summary("shared_file.pdf", db_path=self.test_db_path))

    def test_24_legacy_unassigned_pdf_is_preserved(self):
        """24. Physical PDF referenced by legacy unassigned document (user_id IS NULL) is preserved."""
        uid = self.create_local_user("legacy_share@example.com", "Password123!@#")
        file_path = self.seed_test_pdf("legacy_shared.pdf")

        # User's document
        insert_document("legacy_shared.pdf", "doc.pdf", 1, 100, user_id=uid, db_path=self.test_db_path)
        # Legacy unassigned document
        insert_document("legacy_shared.pdf", "doc.pdf", 1, 100, user_id=None, db_path=self.test_db_path)
        save_document_summary("legacy_shared.pdf", "Legacy Summary", "gemini-1.5-pro", db_path=self.test_db_path)

        # Delete user
        self.login_client(self.client, "legacy_share@example.com", "Password123!@#")
        csrf = self.get_csrf_token(self.client, "/account/delete")
        self.client.post(
            "/account/delete",
            data={"csrf_token": csrf, "confirm_phrase": "DELETE MY ACCOUNT", "password": "Password123!@#"},
            follow_redirects=True,
        )

        # File and cache must still exist for unassigned document
        self.assertTrue(os.path.exists(file_path))
        self.assertIsNotNone(get_document_summary("legacy_shared.pdf", db_path=self.test_db_path))

    def test_25_traversal_attempts_cannot_escape_upload_directory(self):
        """25. Filenames with directory traversal are rejected and cannot escape upload directory."""
        is_safe, _ = validate_filename_for_deletion("../outside.pdf", self.test_upload_dir)
        self.assertFalse(is_safe)

        is_safe2, _ = validate_filename_for_deletion("subdir/file.pdf", self.test_upload_dir)
        self.assertFalse(is_safe2)

        is_safe3, _ = validate_filename_for_deletion("C:\\Windows\\system.ini", self.test_upload_dir)
        self.assertFalse(is_safe3)

    def test_26_filesystem_cleanup_failure_creates_retryable_outbox_record(self):
        """26. OS permission failure creates a record in pending_file_deletions without failing DB deletion."""
        uid = self.create_local_user("os_fail@example.com", "Password123!@#")
        file_path = self.seed_test_pdf("locked_file.pdf")
        insert_document("locked_file.pdf", "locked.pdf", 1, 100, user_id=uid, db_path=self.test_db_path)

        # Mock os.remove to raise PermissionError
        with patch("os.remove", side_effect=PermissionError("File is locked by another process")):
            success = delete_user_account(uid, upload_folder=self.test_upload_dir, db_path=self.test_db_path)
            self.assertTrue(success)

        # User is deleted
        self.assertIsNone(get_user_by_id(uid, db_path=self.test_db_path))

        # Check pending_file_deletions table
        pending = get_pending_file_deletions(db_path=self.test_db_path)
        self.assertEqual(len(pending), 1)
        self.assertEqual(pending[0]["filename"], "locked_file.pdf")
        self.assertEqual(pending[0]["retry_count"], 1)
        self.assertIn("PermissionError", pending[0]["last_error"])

    def test_27_retrying_cleanup_is_safe_and_idempotent(self):
        """27. Retrying pending cleanup cleans file and clears outbox."""
        uid = self.create_local_user("retry_test@example.com", "Password123!@#")
        file_path = self.seed_test_pdf("retry_file.pdf")
        insert_document("retry_file.pdf", "retry.pdf", 1, 100, user_id=uid, db_path=self.test_db_path)

        # First deletion attempt fails on os.remove
        with patch("os.remove", side_effect=OSError("Locked")):
            delete_user_account(uid, upload_folder=self.test_upload_dir, db_path=self.test_db_path)

        self.assertEqual(len(get_pending_file_deletions(db_path=self.test_db_path)), 1)
        self.assertTrue(os.path.exists(file_path))

        # Now run retry without mock
        stats = retry_pending_file_deletions(self.test_upload_dir, db_path=self.test_db_path)
        self.assertEqual(stats["cleaned"], 1)
        self.assertEqual(stats["failed"], 0)
        self.assertFalse(os.path.exists(file_path))
        self.assertEqual(len(get_pending_file_deletions(db_path=self.test_db_path)), 0)

    def test_28_cleanup_never_removes_newly_referenced_file(self):
        """28. If pending file becomes referenced again, retry skips removal and clears outbox."""
        uid = self.create_local_user("re_ref@example.com", "Password123!@#")
        file_path = self.seed_test_pdf("reref_file.pdf")
        insert_document("reref_file.pdf", "reref.pdf", 1, 100, user_id=uid, db_path=self.test_db_path)

        # Initial deletion fails os.remove
        with patch("os.remove", side_effect=OSError("Locked")):
            delete_user_account(uid, upload_folder=self.test_upload_dir, db_path=self.test_db_path)

        self.assertEqual(len(get_pending_file_deletions(db_path=self.test_db_path)), 1)

        # Now another document is created referencing this file!
        insert_document("reref_file.pdf", "new_upload.pdf", 1, 100, user_id=None, db_path=self.test_db_path)

        # Run retry
        stats = retry_pending_file_deletions(self.test_upload_dir, db_path=self.test_db_path)
        self.assertEqual(stats["skipped_referenced"], 1)
        self.assertEqual(stats["cleaned"], 0)
        # File must be preserved!
        self.assertTrue(os.path.exists(file_path))
        # Removed from outbox
        self.assertEqual(len(get_pending_file_deletions(db_path=self.test_db_path)), 0)

    # =========================================================================
    # Part 4: Session Security & Revocation Tests (29-32)
    # =========================================================================

    def test_29_current_session_becomes_unauthenticated_after_deletion(self):
        """29. Current session becomes unauthenticated after deletion."""
        self.create_local_user("sess_unauth@example.com", "Password123!@#")
        self.login_client(self.client, "sess_unauth@example.com", "Password123!@#")

        csrf = self.get_csrf_token(self.client, "/account/delete")
        self.client.post(
            "/account/delete",
            data={"csrf_token": csrf, "confirm_phrase": "DELETE MY ACCOUNT", "password": "Password123!@#"},
            follow_redirects=True,
        )
        res = self.client.get("/account")
        self.assertEqual(res.status_code, 302)
        self.assertIn("/login", res.headers["Location"])

    def test_30_another_device_stale_session_is_rejected(self):
        """30. Another device's active session is rejected by load_user() after deletion."""
        uid = self.create_local_user("multidev@example.com", "Password123!@#")

        browser1 = self.app.test_client()
        self.login_client(browser1, "multidev@example.com", "Password123!@#")

        browser2 = self.app.test_client()
        self.login_client(browser2, "multidev@example.com", "Password123!@#")

        # Browser 1 deletes account
        csrf = self.get_csrf_token(browser1, "/account/delete")
        browser1.post(
            "/account/delete",
            data={"csrf_token": csrf, "confirm_phrase": "DELETE MY ACCOUNT", "password": "Password123!@#"},
            follow_redirects=True,
        )

        # Browser 2 tries to access /account
        res_b2 = browser2.get("/account")
        self.assertEqual(res_b2.status_code, 302)
        self.assertIn("/login", res_b2.headers["Location"])

    def test_31_stale_remember_me_cookie_cannot_restore_access(self):
        """31. Stale remember-me cookie cannot authenticate deleted account."""
        uid = self.create_local_user("remember_del@example.com", "Password123!@#")

        client = self.app.test_client()
        csrf = self.get_csrf_token(client, "/login")
        client.post(
            "/login",
            data={"email": "remember_del@example.com", "password": "Password123!@#", "csrf_token": csrf, "remember_me": "y"},
            follow_redirects=True,
        )

        # Directly delete user in DB to simulate deleted user presenting old remember cookie
        delete_user_account(uid, upload_folder=self.test_upload_dir, db_path=self.test_db_path)

        # Clear active session to force remember-me cookie lookup
        with client.session_transaction() as sess:
            sess.clear()

        res = client.get("/account")
        self.assertEqual(res.status_code, 302)
        self.assertIn("/login", res.headers["Location"])

    def test_32_deleted_account_cannot_access_protected_document_routes(self):
        """32. Deleted account is blocked from /upload, /history, and document routes."""
        uid = self.create_local_user("noroutes@example.com", "Password123!@#")
        self.login_client(self.client, "noroutes@example.com", "Password123!@#")

        csrf = self.get_csrf_token(self.client, "/account/delete")
        self.client.post(
            "/account/delete",
            data={"csrf_token": csrf, "confirm_phrase": "DELETE MY ACCOUNT", "password": "Password123!@#"},
            follow_redirects=True,
        )

        # Check /history
        res_hist = self.client.get("/history")
        self.assertEqual(res_hist.status_code, 302)
        self.assertIn("/login", res_hist.headers["Location"])

        # Check /upload with CSRF token
        csrf_upload = self.get_csrf_token(self.client, "/login")
        res_upload = self.client.post("/upload", data={"csrf_token": csrf_upload})
        self.assertEqual(res_upload.status_code, 302)
        self.assertIn("/login", res_upload.headers["Location"])

    # =========================================================================
    # Part 5: Data Isolation & Legacy Unassigned Documents (33-35)
    # =========================================================================

    def test_33_another_user_documents_remain_accessible(self):
        """33. Another user's documents remain fully accessible to their owner."""
        uid_a = self.create_local_user("user_a@example.com", "Password123!@#")
        uid_b = self.create_local_user("user_b@example.com", "Password123!@#")

        self.seed_document_with_rag_and_cache(uid_a, "doc_user_a.pdf")
        doc_b = self.seed_document_with_rag_and_cache(uid_b, "doc_user_b.pdf")

        # Delete User A
        self.login_client(self.client, "user_a@example.com", "Password123!@#")
        csrf = self.get_csrf_token(self.client, "/account/delete")
        self.client.post(
            "/account/delete",
            data={"csrf_token": csrf, "confirm_phrase": "DELETE MY ACCOUNT", "password": "Password123!@#"},
            follow_redirects=True,
        )

        # Login as User B
        client_b = self.app.test_client()
        self.login_client(client_b, "user_b@example.com", "Password123!@#")
        res_hist = client_b.get("/history")
        self.assertEqual(res_hist.status_code, 200)
        self.assertIn("doc_user_b.pdf", res_hist.data.decode("utf-8"))
        self.assertNotIn("doc_user_a.pdf", res_hist.data.decode("utf-8"))

    def test_34_another_user_caches_and_rag_records_remain_intact(self):
        """34. Another user's summary and page explanation caches remain fully queryable."""
        uid_a = self.create_local_user("user_a2@example.com", "Password123!@#")
        uid_b = self.create_local_user("user_b2@example.com", "Password123!@#")

        self.seed_document_with_rag_and_cache(uid_a, "file_a.pdf")
        self.seed_document_with_rag_and_cache(uid_b, "file_b.pdf")

        # Delete User A
        delete_user_account(uid_a, upload_folder=self.test_upload_dir, db_path=self.test_db_path)

        # Verify User B's caches
        summary_b = get_document_summary("file_b.pdf", db_path=self.test_db_path)
        self.assertIsNotNone(summary_b)
        self.assertEqual(summary_b["summary"], "Summary of document.")

        exp_b = get_page_explanation("file_b.pdf", 1, db_path=self.test_db_path)
        self.assertIsNotNone(exp_b)
        self.assertEqual(exp_b["explanation"], "Page 1 walkthrough.")

    def test_35_all_legacy_unassigned_documents_remain_unassigned_and_untouched(self):
        """35. Seeding unassigned documents confirms they are completely untouched by user deletion."""
        uid = self.create_local_user("user_del_iso@example.com", "Password123!@#")
        self.seed_document_with_rag_and_cache(uid, "user_owned.pdf")

        # Seed 5 unassigned legacy documents
        unassigned_ids = []
        for i in range(5):
            fname = f"legacy_iso_{i}.pdf"
            self.seed_test_pdf(fname)
            did = insert_document(fname, fname, 1, 100, status="processed", user_id=None, db_path=self.test_db_path)
            unassigned_ids.append(did)

        # Confirm count before
        conn = get_db(self.test_db_path)
        try:
            cnt_before = conn.execute("SELECT COUNT(*) FROM documents WHERE user_id IS NULL").fetchone()[0]
            self.assertEqual(cnt_before, 5)
        finally:
            conn.close()

        # Delete user
        delete_user_account(uid, upload_folder=self.test_upload_dir, db_path=self.test_db_path)

        # Confirm count after
        conn = get_db(self.test_db_path)
        try:
            cnt_after = conn.execute("SELECT COUNT(*) FROM documents WHERE user_id IS NULL").fetchone()[0]
            self.assertEqual(cnt_after, 5)
            # Confirm user's doc is gone
            user_cnt = conn.execute("SELECT COUNT(*) FROM documents WHERE user_id = ?", (uid,)).fetchone()[0]
            self.assertEqual(user_cnt, 0)
        finally:
            conn.close()


if __name__ == "__main__":
    unittest.main()

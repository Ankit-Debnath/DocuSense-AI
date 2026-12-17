"""
DocuSense-AI — Phase 12: Final Authentication Security Remediation Test Suite.

Comprehensive regression tests covering:
- SEC-01: Q&A History isolation and retirement of legacy un-scoped keys
- SEC-02: Multi-device Remember-Me cookie revocation on password change & reset
- SEC-03: Password-reset rate limiting, safe memory pruning, and ceiling enforcement
- SEC-04: Account deletion authorization, single-use nonce consumption, and reauth bounds
- SEC-05: Protection of /save-key with authentication, admin authorization, CSRF, and prod mode block
"""

import os
import shutil
import tempfile
import time
import json
import io
import hashlib
import unittest
from unittest.mock import patch, MagicMock

from flask import session
from flask_login.utils import encode_cookie

from app import create_app
from config import Config
from database.db import init_db, get_db
from database.models import (
    create_user,
    get_user_by_id,
    get_user_by_email,
    update_user_password,
    insert_document,
    delete_user_account,
    create_deletion_authorization,
    check_deletion_authorization,
    consume_deletion_authorization,
)
from services.email_service import (
    prune_expired_cooldown_records,
    _reset_records,
    DEFAULT_RESET_RECORD_TTL,
    MAX_RESET_RECORDS_CEILING,
    check_password_reset_cooldown,
    generate_password_reset_token,
    send_password_reset_email,
)


def create_minimal_pdf(text: str = "Test document content") -> bytes:
    """Creates a minimal valid PDF binary with extractable text."""
    pdf_content = f"""%PDF-1.4
1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj
2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj
3 0 obj << /Type /Page /Parent 2 0 R /Resources << /Font << /F1 4 0 R >> >> /MediaBox [0 0 612 792] /Contents 5 0 R >> endobj
4 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj
5 0 obj << /Length {len(text) + 20} >> stream
BT
/F1 20 Tf
50 700 Td
({text}) Tj
ET
endstream
endobj
xref
0 6
0000000000 65535 f
0000000009 00000 n
0000000058 00000 n
00000000115 00000 n
0000000262 00000 n
0000000341 00000 n
trailer << /Root 1 0 R /Size 6 >>
startxref
450
%%EOF"""
    return pdf_content.encode("latin-1")


class Phase12SecurityRemediationTestCase(unittest.TestCase):
    """Rigorous regression tests for all Phase 12 security remediations."""

    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.upload_dir = os.path.join(self.test_dir, "uploads")
        self.instance_dir = os.path.join(self.test_dir, "instance")
        os.makedirs(self.upload_dir, exist_ok=True)
        os.makedirs(self.instance_dir, exist_ok=True)
        self.db_path = os.path.join(self.instance_dir, "test_phase12.db")

        test_upload = self.upload_dir
        test_instance = self.instance_dir
        test_db = self.db_path

        class TestAppConfig(Config):
            TESTING = True
            SECRET_KEY = "test-secret-key-phase12"
            WTF_CSRF_ENABLED = False
            UPLOAD_FOLDER = test_upload
            INSTANCE_FOLDER = test_instance
            DATABASE_PATH = test_db
            MAIL_BACKEND = "console"
            APP_ENV = "development"

        self.config_cls = TestAppConfig
        self.app = create_app(TestAppConfig)
        self.client = self.app.test_client()

        with self.app.app_context():
            init_db(self.db_path)

        # Clear in-memory cooldown tracker before each test
        _reset_records.clear()

    def tearDown(self):
        _reset_records.clear()
        if os.path.exists(self.test_dir):
            shutil.rmtree(self.test_dir, ignore_errors=True)

    # =========================================================================
    # SEC-01: Q&A History Isolation & Dual-Key Compatibility Retirement
    # =========================================================================

    def test_sec01_unscoped_history_key_is_never_read_or_written(self):
        """SEC-01: /ask and /analysis only access user-scoped qa_history_{user_id}_{filename}."""
        user_id = create_user("sec01_user@example.com", "Password1234!", is_verified=True, db_path=self.db_path)
        self.client.post("/login", data={"email": "sec01_user@example.com", "password": "Password1234!"})

        filename = "test_doc.pdf"
        doc_path = os.path.join(self.upload_dir, filename)
        with open(doc_path, "wb") as f:
            f.write(create_minimal_pdf("Test content"))

        doc_id = insert_document(filename, "test.pdf", 1, 50, "processed", "hash01", user_id=user_id, db_path=self.db_path)

        with patch("routes.pdf_routes.answer_pdf_question") as mock_ask:
            mock_ask.return_value = {
                "success": True,
                "answer": "Test answer [Page 1].",
                "page_citations": [1],
                "verified_citations": [1],
                "citation_status": "verified",
                "insufficient_evidence": False,
                "model_used": "gemini-2.5",
            }
            res = self.client.post("/ask", data={
                "stored_filename": filename,
                "original_filename": "test.pdf",
                "question": "What is the content?"
            })
            self.assertEqual(res.status_code, 200)

        with self.client.session_transaction() as sess:
            # Unscoped key MUST NOT exist
            self.assertNotIn(f"qa_history_{filename}", sess)
            # User-scoped key MUST exist and have 1 turn
            user_key = f"qa_history_{user_id}_{filename}"
            self.assertIn(user_key, sess)
            self.assertEqual(len(sess[user_key]), 1)
            self.assertEqual(sess[user_key][0]["question"], "What is the content?")

    def test_sec01_user_a_history_is_not_visible_to_user_b(self):
        """SEC-01: User A's QA turns are strictly isolated and not rendered for User B."""
        user_a = create_user("user_a@example.com", "Password1234!", is_verified=True, db_path=self.db_path)
        user_b = create_user("user_b@example.com", "Password1234!", is_verified=True, db_path=self.db_path)

        filename = "shared_name.pdf"
        doc_path = os.path.join(self.upload_dir, filename)
        with open(doc_path, "wb") as f:
            f.write(create_minimal_pdf("Content"))

        doc_b = insert_document(filename, "shared.pdf", 1, 50, "processed", "hash_b", user_id=user_b, db_path=self.db_path)

        # Preload User A's history into session
        with self.client.session_transaction() as sess:
            sess[f"qa_history_{user_a}_{filename}"] = [{
                "question": "Secret Question from User A?",
                "answer": "Secret Answer from User A.",
                "page_citations": [1],
                "verified_citations": [1],
                "citation_status": "verified",
                "insufficient_evidence": False,
                "model_used": "gemini-2.5",
                "success": True,
            }]

        # Log in as User B
        self.client.post("/login", data={"email": "user_b@example.com", "password": "Password1234!"})

        # User B views the analysis page
        res = self.client.get(f"/analysis/{doc_b}")
        self.assertEqual(res.status_code, 200)
        content = res.get_data(as_text=True)

        # User A's secret question MUST NOT appear in User B's view
        self.assertNotIn("Secret Question from User A?", content)
        self.assertNotIn("Secret Answer from User A.", content)

    def test_sec01_upload_clears_user_scoped_history(self):
        """SEC-01: Re-uploading a file clears the active user's existing history for that filename."""
        user_id = create_user("upload_qa@example.com", "Password1234!", is_verified=True, db_path=self.db_path)
        self.client.post("/login", data={"email": "upload_qa@example.com", "password": "Password1234!"})

        pdf_bytes = create_minimal_pdf("Content for upload test")
        content_hash = hashlib.sha256(pdf_bytes).hexdigest()
        stored_filename = "stored_fresh.pdf"

        # Pre-register document so it triggers the deduplication branch and retains exact stored_filename
        insert_document(
            filename=stored_filename,
            original_filename="fresh.pdf",
            page_count=1,
            character_count=23,
            status="processed",
            content_hash=content_hash,
            user_id=user_id,
            db_path=self.db_path
        )

        # Place the physical file in upload_dir so deduplication branch finds it
        with open(os.path.join(self.upload_dir, stored_filename), "wb") as f:
            f.write(pdf_bytes)

        user_key = f"qa_history_{user_id}_{stored_filename}"
        legacy_key = f"qa_history_{stored_filename}"

        with self.client.session_transaction() as sess:
            sess[user_key] = [{"question": "Old question", "answer": "Old answer"}]
            sess[legacy_key] = [{"question": "Legacy question", "answer": "Legacy answer"}]

        data = {"pdf_file": (io.BytesIO(pdf_bytes), "fresh.pdf")}
        res = self.client.post("/upload", data=data, content_type="multipart/form-data")
        self.assertEqual(res.status_code, 200)

        with self.client.session_transaction() as sess:
            self.assertNotIn(user_key, sess)
            self.assertNotIn(legacy_key, sess)

    # =========================================================================
    # SEC-02: Multi-Device Remember-Me Invalidation on Password Change & Reset
    # =========================================================================

    def test_sec02_mandatory_multi_device_password_change_revocation(self):
        """
        SEC-02 Mandatory Scenario:
        1. Client A logs in with remember_me=True.
        2. Client B logs in separately.
        3. Client B changes user's password through authorized account-management workflow (/account/password).
        4. session_version increments in database.
        5. Client A's session cookie is removed while original remember_token cookie is retained.
        6. Client A requests protected route (/account or /history).
        7. Authentication MUST FAIL and redirect to /login.
        """
        user_id = create_user("multidevice@example.com", "OldPassword123!", is_verified=True, db_path=self.db_path)

        # Device 1 / Client A logs in with remember_me=True
        client_a = self.app.test_client()
        res_a = client_a.post("/login", data={
            "email": "multidevice@example.com",
            "password": "OldPassword123!",
            "remember_me": "y"
        })
        self.assertEqual(res_a.status_code, 302)

        # Verify Client A received remember_token
        rem_cookie = client_a.get_cookie("remember_token")
        self.assertIsNotNone(rem_cookie)
        self.assertIn("1:", rem_cookie.value)  # Contains session_version 1

        # Verify Client A can access /account before password change
        res_a_pre = client_a.get("/account")
        self.assertEqual(res_a_pre.status_code, 200)

        # Device 2 / Client B logs in separately
        client_b = self.app.test_client()
        res_b = client_b.post("/login", data={
            "email": "multidevice@example.com",
            "password": "OldPassword123!"
        })
        self.assertEqual(res_b.status_code, 302)

        # Client B changes the password through authorized /account/password workflow
        res_pwd = client_b.post("/account/password", data={
            "current_password": "OldPassword123!",
            "password": "NewPassword123!",
            "confirm_password": "NewPassword123!"
        }, follow_redirects=False)
        self.assertEqual(res_pwd.status_code, 302)

        # Verify session_version incremented in the database
        user_row = get_user_by_id(user_id, db_path=self.db_path)
        self.assertEqual(user_row["session_version"], 2)

        # Client A's active session is terminated (simulated by clearing the session cookie while retaining remember_token)
        client_a.delete_cookie("session")
        self.assertIsNone(client_a.get_cookie("session"))
        self.assertIsNotNone(client_a.get_cookie("remember_token"))

        # Client A requests protected route with old remember_token
        res_a_post = client_a.get("/account")

        # Authentication MUST FAIL and redirect to /login
        self.assertEqual(res_a_post.status_code, 302)
        self.assertIn("/login", res_a_post.headers.get("Location", ""))

        # Client A requesting /history also fails and redirects to /login
        res_a_history = client_a.get("/history")
        self.assertEqual(res_a_history.status_code, 302)
        self.assertIn("/login", res_a_history.headers.get("Location", ""))

    def test_sec02_remember_me_succeeds_when_session_version_is_valid(self):
        """SEC-02: Remember-me successfully re-authenticates when session_version matches."""
        user_id = create_user("valid_rem@example.com", "Password1234!", is_verified=True, db_path=self.db_path)

        res = self.client.post("/login", data={
            "email": "valid_rem@example.com",
            "password": "Password1234!",
            "remember_me": "y"
        })
        self.assertEqual(res.status_code, 302)
        self.assertIsNotNone(self.client.get_cookie("remember_token"))

        # Clear session cookie to simulate browser restart
        self.client.delete_cookie("session")
        self.assertIsNone(self.client.get_cookie("session"))

        # Access protected route: should succeed via remember-me
        res_account = self.client.get("/account")
        self.assertEqual(res_account.status_code, 200)

    def test_sec02_password_reset_invalidates_all_remember_tokens(self):
        """SEC-02: Password reset via token increments session_version and invalidates remember cookies."""
        user_id = create_user("reset_rem@example.com", "OldPassword123!", is_verified=True, db_path=self.db_path)

        # Log in with remember-me
        self.client.post("/login", data={
            "email": "reset_rem@example.com",
            "password": "OldPassword123!",
            "remember_me": "y"
        })
        self.assertIsNotNone(self.client.get_cookie("remember_token"))

        # Generate password reset token
        user_row = get_user_by_id(user_id, db_path=self.db_path)
        reset_token = generate_password_reset_token(
            user_row["id"],
            user_row["email"],
            user_row["password_hash"],
            secret_key=self.app.config["SECRET_KEY"]
        )

        # Complete password reset
        client_reset = self.app.test_client()
        res_reset = client_reset.post(f"/reset-password/{reset_token}", data={
            "password": "BrandNewPassword123!",
            "confirm_password": "BrandNewPassword123!"
        })
        self.assertEqual(res_reset.status_code, 302)

        # Old client clears session and presents remember-me cookie
        self.client.delete_cookie("session")
        res_post = self.client.get("/account")

        # Must fail and redirect to /login
        self.assertEqual(res_post.status_code, 302)
        self.assertIn("/login", res_post.headers.get("Location", ""))

    def test_sec02_malformed_and_unversioned_remember_tokens_fail_closed(self):
        """SEC-02: Malformed tokens, garbage strings, and unversioned tokens fail closed."""
        user_id = create_user("token_test@example.com", "Password1234!", is_verified=True, db_path=self.db_path)

        # 1. Arbitrary garbage string
        self.client.set_cookie("remember_token", "random_unparseable_garbage")
        res = self.client.get("/account")
        self.assertEqual(res.status_code, 302)
        self.assertIn("/login", res.headers.get("Location", ""))

        # 2. Legacy unversioned token (encode_cookie("1"))
        with self.app.app_context():
            unversioned = encode_cookie(str(user_id))
            invalid_format = encode_cookie(f"{user_id}:notanumber")

        self.client.set_cookie("remember_token", unversioned)
        res = self.client.get("/account")
        self.assertEqual(res.status_code, 302)
        self.assertIn("/login", res.headers.get("Location", ""))

        # 3. Non-numeric session_version in token
        self.client.set_cookie("remember_token", invalid_format)
        res = self.client.get("/account")
        self.assertEqual(res.status_code, 302)
        self.assertIn("/login", res.headers.get("Location", ""))

    def test_sec02_inactive_or_deleted_user_remember_cookie_fails_closed(self):
        """SEC-02: Inactive or deleted user cannot authenticate via remember token."""
        user_id = create_user("inactive_rem@example.com", "Password1234!", is_verified=True, db_path=self.db_path)

        self.client.post("/login", data={
            "email": "inactive_rem@example.com",
            "password": "Password1234!",
            "remember_me": "y"
        })
        self.assertIsNotNone(self.client.get_cookie("remember_token"))
        self.client.delete_cookie("session")

        # Deactivate user
        conn = get_db(self.db_path)
        conn.execute("UPDATE users SET is_active = 0 WHERE id = ?", (user_id,))
        conn.commit()
        conn.close()

        res_inactive = self.client.get("/account")
        self.assertEqual(res_inactive.status_code, 302)
        self.assertIn("/login", res_inactive.headers.get("Location", ""))

        # Delete user
        delete_user_account(user_id, db_path=self.db_path)
        res_deleted = self.client.get("/account")
        self.assertEqual(res_deleted.status_code, 302)
        self.assertIn("/login", res_deleted.headers.get("Location", ""))

    def test_sec02_remember_me_restoration_does_not_refresh_auth_time(self):
        """SEC-02: Restoring session via remember-me leaves auth_time as None and _fresh as False."""
        user_id = create_user("fresh_rem@example.com", "Password1234!", is_verified=True, db_path=self.db_path)

        # Log in with remember-me
        self.client.post("/login", data={
            "email": "fresh_rem@example.com",
            "password": "Password1234!",
            "remember_me": "y"
        })
        self.assertIsNotNone(self.client.get_cookie("remember_token"))

        # Clear session cookie to simulate browser restart
        self.client.delete_cookie("session")
        self.assertIsNone(self.client.get_cookie("session"))

        # Access ordinary protected route
        res = self.client.get("/account")
        self.assertEqual(res.status_code, 200)

        # Check session: auth_time MUST NOT be refreshed to time.time(), _fresh MUST be False
        with self.client.session_transaction() as sess:
            self.assertIsNone(sess.get("auth_time"))
            self.assertFalse(sess.get("_fresh", True))

    def test_sec02_remember_me_restored_session_cannot_delete_local_account_without_reauth(self):
        """SEC-02: Remember-me restored session cannot satisfy recent-authentication for account deletion."""
        user_id = create_user("rem_del@example.com", "Password1234!", is_verified=True, db_path=self.db_path)

        # Log in with remember-me
        self.client.post("/login", data={
            "email": "rem_del@example.com",
            "password": "Password1234!",
            "remember_me": "y"
        })
        self.client.delete_cookie("session")

        # GET /account/delete must redirect to /account/confirm-password
        res_get = self.client.get("/account/delete")
        self.assertEqual(res_get.status_code, 302)
        self.assertIn("/account/confirm-password", res_get.headers.get("Location", ""))

        # POST /account/delete must also fail closed and redirect to /account/confirm-password
        res_post = self.client.post("/account/delete", data={
            "password": "Password1234!",
            "confirm_phrase": "DELETE MY ACCOUNT"
        })
        self.assertEqual(res_post.status_code, 302)
        self.assertIn("/account/confirm-password", res_post.headers.get("Location", ""))
        # User MUST still exist
        self.assertIsNotNone(get_user_by_id(user_id, db_path=self.db_path))

        # Re-authenticate by confirming password
        res_confirm = self.client.post("/account/confirm-password", data={
            "password": "Password1234!"
        })
        self.assertEqual(res_confirm.status_code, 302)

        # Now GET /account/delete succeeds (200)
        res_get_fresh = self.client.get("/account/delete")
        self.assertEqual(res_get_fresh.status_code, 200)

    def test_sec02_genuinely_fresh_login_satisfies_authentication_age(self):
        """SEC-02: Genuinely fresh login satisfies the 15-minute authentication freshness requirement."""
        user_id = create_user("fresh_login@example.com", "Password1234!", is_verified=True, db_path=self.db_path)

        # Fresh login without remember-me
        self.client.post("/login", data={
            "email": "fresh_login@example.com",
            "password": "Password1234!"
        })

        # GET /account/delete succeeds directly with 200 without redirecting to confirmation
        res = self.client.get("/account/delete")
        self.assertEqual(res.status_code, 200)

    def test_sec02_expired_or_malformed_auth_time_rejected(self):
        """SEC-02: Expired, malformed, negative, or missing auth_time fails closed."""
        user_id = create_user("malformed_auth@example.com", "Password1234!", is_verified=True, db_path=self.db_path)
        self.client.post("/login", data={"email": "malformed_auth@example.com", "password": "Password1234!"})

        # 1. Expired auth_time (> 900s)
        with self.client.session_transaction() as sess:
            sess["auth_time"] = time.time() - 901
        res_expired = self.client.get("/account/delete")
        self.assertEqual(res_expired.status_code, 302)
        self.assertIn("/account/confirm-password", res_expired.headers.get("Location", ""))

        # 2. Malformed string auth_time
        with self.client.session_transaction() as sess:
            sess["auth_time"] = "invalid_string_timestamp"
        res_str = self.client.get("/account/delete")
        self.assertEqual(res_str.status_code, 302)
        self.assertIn("/account/confirm-password", res_str.headers.get("Location", ""))

        # 3. Negative auth_time
        with self.client.session_transaction() as sess:
            sess["auth_time"] = -100.0
        res_neg = self.client.get("/account/delete")
        self.assertEqual(res_neg.status_code, 302)
        self.assertIn("/account/confirm-password", res_neg.headers.get("Location", ""))

        # 4. Missing auth_time
        with self.client.session_transaction() as sess:
            sess.pop("auth_time", None)
        res_missing = self.client.get("/account/delete")
        self.assertEqual(res_missing.status_code, 302)
        self.assertIn("/account/confirm-password", res_missing.headers.get("Location", ""))

    # =========================================================================
    # SEC-03: Password-Reset Rate Limiting & Safe Memory Pruning
    # =========================================================================

    def test_sec03_cooldown_enforcement_and_remaining_seconds(self):
        """SEC-03: Rate limiter rejects duplicate requests within cooldown and calculates seconds."""
        create_user("ratelimit@example.com", "Password1234!", is_verified=True, db_path=self.db_path)

        # First request succeeds
        allowed1, rem1 = check_password_reset_cooldown("ratelimit@example.com")
        self.assertTrue(allowed1)
        self.assertEqual(rem1, 0)

        # Second immediate request is throttled
        allowed2, rem2 = check_password_reset_cooldown("ratelimit@example.com")
        self.assertFalse(allowed2)
        self.assertGreater(rem2, 0)
        self.assertLessEqual(rem2, 60)

    def test_sec03_prune_expired_cooldown_records_and_memory_ceiling(self):
        """SEC-03: Safe in-memory pruning removes expired entries and respects MAX_RESET_RECORDS_CEILING."""
        now = time.time()

        # Seed expired entries (> 3600s old)
        for i in range(10):
            _reset_records[f"expired_{i}@example.com"] = now - DEFAULT_RESET_RECORD_TTL - 10

        # Seed active entry (< 60s old)
        _reset_records["active@example.com"] = now

        # Call pruning
        prune_expired_cooldown_records()

        # Expired entries pruned, active entry preserved
        self.assertEqual(len(_reset_records), 1)
        self.assertIn("active@example.com", _reset_records)

        # Test ceiling enforcement: exceed MAX_RESET_RECORDS_CEILING
        _reset_records.clear()
        for i in range(MAX_RESET_RECORDS_CEILING + 50):
            _reset_records[f"user_{i}@example.com"] = now + i

        self.assertGreater(len(_reset_records), MAX_RESET_RECORDS_CEILING)
        prune_expired_cooldown_records()
        self.assertLessEqual(len(_reset_records), MAX_RESET_RECORDS_CEILING)

    # =========================================================================
    # SEC-04: Account Deletion Authorization & Genuine Server-Side Nonce
    # =========================================================================

    def test_sec04_consumed_nonce_cannot_be_reused(self):
        """SEC-04: Nonce can only be consumed once; subsequent consumption fails closed."""
        user_id = create_user("once@example.com", "Password1234!", is_verified=True, db_path=self.db_path)

        nonce = create_deletion_authorization(
            user_id=user_id,
            purpose="google_account_deletion",
            lifetime_seconds=900,
            db_path=self.db_path,
        )

        # First consumption succeeds
        first_consumed = consume_deletion_authorization(user_id, nonce, "google_account_deletion", db_path=self.db_path)
        self.assertTrue(first_consumed)

        # Second consumption on the same nonce fails
        second_consumed = consume_deletion_authorization(user_id, nonce, "google_account_deletion", db_path=self.db_path)
        self.assertFalse(second_consumed)

    def test_sec04_expired_nonce_is_rejected(self):
        """SEC-04: Expired authorization nonce fails closed and cannot be consumed."""
        user_id = create_user("expired_auth@example.com", "Password1234!", is_verified=True, db_path=self.db_path)

        # Create nonce that is already expired (lifetime_seconds = -10)
        nonce = create_deletion_authorization(
            user_id=user_id,
            purpose="google_account_deletion",
            lifetime_seconds=-10,
            db_path=self.db_path,
        )

        self.assertFalse(check_deletion_authorization(user_id, nonce, "google_account_deletion", db_path=self.db_path))
        self.assertFalse(consume_deletion_authorization(user_id, nonce, "google_account_deletion", db_path=self.db_path))

    def test_sec04_nonce_belonging_to_another_user_is_rejected(self):
        """SEC-04: Nonce bound to User A cannot be consumed by User B."""
        user_a = create_user("usera@example.com", "Password1234!", is_verified=True, db_path=self.db_path)
        user_b = create_user("userb@example.com", "Password1234!", is_verified=True, db_path=self.db_path)

        nonce_a = create_deletion_authorization(
            user_id=user_a,
            purpose="google_account_deletion",
            lifetime_seconds=900,
            db_path=self.db_path,
        )

        # Attempt to consume User A's nonce using User B's id
        consumed = consume_deletion_authorization(user_b, nonce_a, "google_account_deletion", db_path=self.db_path)
        self.assertFalse(consumed)

        # Both users remain intact
        self.assertIsNotNone(get_user_by_id(user_a, db_path=self.db_path))
        self.assertIsNotNone(get_user_by_id(user_b, db_path=self.db_path))

    def test_sec04_concurrent_consumption_attempts_cannot_both_succeed(self):
        """SEC-04: Concurrent calls to consume_deletion_authorization cannot both succeed (atomic update)."""
        import concurrent.futures

        user_id = create_user("concurrent@example.com", "Password1234!", is_verified=True, db_path=self.db_path)
        nonce = create_deletion_authorization(
            user_id=user_id,
            purpose="google_account_deletion",
            lifetime_seconds=900,
            db_path=self.db_path,
        )

        results = []
        def try_consume():
            return consume_deletion_authorization(
                user_id=user_id,
                nonce=nonce,
                purpose="google_account_deletion",
                db_path=self.db_path,
            )

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
            f1 = executor.submit(try_consume)
            f2 = executor.submit(try_consume)
            results = [f1.result(), f2.result()]

        # Exactly one thread succeeds in consuming the nonce
        self.assertEqual(results.count(True), 1)
        self.assertEqual(results.count(False), 1)

    def test_sec04_invalid_csrf_does_not_delete_account(self):
        """SEC-04: POST /account/delete without valid CSRF fails with 400 and does not delete user."""
        class CsrfTestConfig(self.config_cls):
            WTF_CSRF_ENABLED = True

        csrf_app = create_app(CsrfTestConfig)
        csrf_client = csrf_app.test_client()

        with csrf_app.app_context():
            uid = create_user("csrf_sec04@example.com", "Password1234!", is_verified=True, db_path=self.db_path)

        csrf_client.post("/login", data={"email": "csrf_sec04@example.com", "password": "Password1234!"})

        # POST without CSRF token
        res = csrf_client.post("/account/delete", data={
            "password": "Password1234!",
            "confirm_phrase": "DELETE MY ACCOUNT"
        })
        self.assertEqual(res.status_code, 400)
        self.assertIsNotNone(get_user_by_id(uid, db_path=self.db_path))

    # =========================================================================
    # SEC-05: Protection of /save-key Endpoint
    # =========================================================================

    def test_sec05_anonymous_post_to_save_key_redirects_to_login(self):
        """SEC-05: Unauthenticated request to /save-key redirects to /login."""
        res = self.client.post("/save-key", data={"gemini_api_key": "AIzaSyTestKey123"})
        self.assertEqual(res.status_code, 302)
        self.assertIn("/login", res.headers.get("Location", ""))

    def test_sec05_authenticated_non_admin_post_returns_403(self):
        """SEC-05: Authenticated non-admin request to /save-key returns 403 Forbidden."""
        user_id = create_user("regular_user@example.com", "Password1234!", is_verified=True, is_admin=False, db_path=self.db_path)
        self.client.post("/login", data={"email": "regular_user@example.com", "password": "Password1234!"})

        res = self.client.post("/save-key", data={"gemini_api_key": "AIzaSyTestKey123"})
        self.assertEqual(res.status_code, 403)

    def test_sec05_authenticated_admin_post_in_dev_succeeds(self):
        """SEC-05: Authenticated administrator can save key in development mode."""
        admin_id = create_user("admin_user@example.com", "Password1234!", is_verified=True, is_admin=True, db_path=self.db_path)
        self.client.post("/login", data={"email": "admin_user@example.com", "password": "Password1234!"})

        with patch("routes.pdf_routes.is_production_mode", return_value=False), \
             patch("routes.pdf_routes.save_api_key", return_value=(True, "Saved")):
            res = self.client.post("/save-key", data={"gemini_api_key": "AIzaSyTestKey1234567890"})
            self.assertEqual(res.status_code, 302)

    def test_sec05_production_mode_blocks_save_key_even_for_admin(self):
        """SEC-05: Production mode strictly blocks /save-key with 403 even for administrators."""
        admin_id = create_user("admin_prod@example.com", "Password1234!", is_verified=True, is_admin=True, db_path=self.db_path)
        self.client.post("/login", data={"email": "admin_prod@example.com", "password": "Password1234!"})

        with patch("routes.pdf_routes.is_production_mode", return_value=True):
            res = self.client.post("/save-key", data={"gemini_api_key": "AIzaSyTestKey1234567890"})
            self.assertEqual(res.status_code, 403)


if __name__ == "__main__":
    unittest.main()

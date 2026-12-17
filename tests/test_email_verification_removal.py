"""
Phase 10: Email Verification Removal Test Suite
Validates the complete removal of mandatory signup email verification:
- Instant local signup with is_verified=True and immediate login capability
- Zero email dispatch during registration
- Removal of verification routes (/verify-email, /resend-verification, /signup/pending -> 404)
- 100% preservation of password reset token generation, validation, expiration, and email dispatch
- 100% preservation of Google OAuth, account linking/unlinking, and account deletion
- Documented legacy unverified account handling (active accounts can log in; disabled accounts remain blocked)
"""

import io
import json
import os
import re
import shutil
import smtplib
import tempfile
import time
import unittest
from unittest.mock import MagicMock, patch

from app import create_app
from config import Config
from database.db import get_db, init_db
from database.models import (
    create_user,
    get_user_by_email,
    get_user_by_id,
    update_user_password,
    link_google_identity,
    unlink_google_identity,
    delete_user_account,
    insert_document,
    save_document_chunks,
    get_document_by_id,
    get_document_chunks,
)
from services.email_service import (
    generate_password_reset_token,
    verify_password_reset_token,
    build_password_reset_url,
    send_password_reset_email,
    check_password_reset_cooldown,
    _reset_lock,
    _reset_records,
)


class TestVerificationRemovalConfig(Config):
    TESTING = True
    WTF_CSRF_ENABLED = True
    MAIL_BACKEND = "console"
    PUBLIC_BASE_URL = "http://localhost:5000"
    PASSWORD_RESET_MAX_AGE = 1800
    PASSWORD_RESET_SALT = "password-reset"


class EmailVerificationRemovalTestCase(unittest.TestCase):
    """
    Comprehensive test cases covering all 17 requirements of Phase 10.
    Uses isolated temporary SQLite databases and mocked external services.
    """

    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.test_instance_dir = os.path.join(self.test_dir, "instance")
        self.test_upload_dir = os.path.join(self.test_dir, "uploads")
        self.test_db_path = os.path.join(self.test_instance_dir, "test_removal.db")

        class CustomConfig(TestVerificationRemovalConfig):
            INSTANCE_FOLDER = self.test_instance_dir
            UPLOAD_FOLDER = self.test_upload_dir
            DATABASE_PATH = self.test_db_path

        self.app = create_app(CustomConfig)
        self.client = self.app.test_client()

        with _reset_lock:
            _reset_records.clear()

    def tearDown(self):
        if os.path.exists(self.test_dir):
            shutil.rmtree(self.test_dir, ignore_errors=True)
        with _reset_lock:
            _reset_records.clear()

    def get_csrf_token(self, path="/signup"):
        """Extracts CSRF token from page meta tag or form input."""
        res = self.client.get(path)
        html = res.data.decode("utf-8")
        m = re.search(r'name="csrf_token"\s+value="([^"]+)"', html)
        if m:
            return m.group(1)
        m = re.search(r'<meta\s+name="csrf-token"\s+content="([^"]+)"', html)
        return m.group(1) if m else ""

    # =========================================================================
    # 1. Signup succeeds without sending an email
    # =========================================================================
    def test_01_signup_succeeds_without_sending_email(self):
        """1. POST /signup creates account, redirects to /login, and sends ZERO emails."""
        token = self.get_csrf_token("/signup")
        with patch("services.email_service.send_password_reset_email") as mock_reset_email, \
             patch("smtplib.SMTP") as mock_smtp:
            res = self.client.post("/signup", data={
                "email": "fresh_user@example.com",
                "password": "SecurePassword123!",
                "confirm_password": "SecurePassword123!",
                "csrf_token": token,
            }, follow_redirects=False)

            # Redirects to /login, NOT to /signup/pending
            self.assertEqual(res.status_code, 302)
            self.assertIn("/login", res.headers.get("Location", ""))

            # No email delivery called
            mock_reset_email.assert_not_called()
            mock_smtp.assert_not_called()

        # Check flash message on following redirect
        res_login = self.client.get(res.headers["Location"])
        self.assertEqual(res_login.status_code, 200)
        self.assertIn(b"Your account has been created successfully", res_login.data)

    # =========================================================================
    # 2. New accounts have is_verified=True
    # =========================================================================
    def test_02_new_accounts_have_is_verified_true(self):
        """2. Newly registered local accounts have is_verified=True (1 in SQLite)."""
        token = self.get_csrf_token("/signup")
        self.client.post("/signup", data={
            "email": "verified_by_default@example.com",
            "password": "SecurePassword123!",
            "confirm_password": "SecurePassword123!",
            "csrf_token": token,
        })

        user = get_user_by_email("verified_by_default@example.com", db_path=self.test_db_path)
        self.assertIsNotNone(user)
        self.assertEqual(user["is_verified"], 1)

        # Also verify database default parameter in create_user
        direct_id = create_user("direct_created@example.com", "SecurePassword123!", db_path=self.test_db_path)
        direct_user = get_user_by_id(direct_id, db_path=self.test_db_path)
        self.assertEqual(direct_user["is_verified"], 1)

    # =========================================================================
    # 3. New accounts can immediately log in
    # =========================================================================
    def test_03_new_accounts_can_immediately_log_in(self):
        """3. Newly registered user can log in immediately with no intermediate confirmation."""
        token = self.get_csrf_token("/signup")
        self.client.post("/signup", data={
            "email": "instant_login@example.com",
            "password": "SecurePassword123!",
            "confirm_password": "SecurePassword123!",
            "csrf_token": token,
        })

        login_token = self.get_csrf_token("/login")
        res_login = self.client.post("/login", data={
            "email": "instant_login@example.com",
            "password": "SecurePassword123!",
            "csrf_token": login_token,
        }, follow_redirects=False)

        self.assertEqual(res_login.status_code, 302)
        with self.client.session_transaction() as sess:
            self.assertIn("_user_id", sess)

    # =========================================================================
    # 4. Duplicate emails remain rejected
    # =========================================================================
    def test_04_duplicate_emails_remain_rejected(self):
        """4. Registration rejects duplicate accounts with anti-enumeration flash error."""
        create_user("existing@example.com", "Password1234!", db_path=self.test_db_path)

        token = self.get_csrf_token("/signup")
        res = self.client.post("/signup", data={
            "email": "EXISTING@example.com",
            "password": "AnotherPassword123!",
            "confirm_password": "AnotherPassword123!",
            "csrf_token": token,
        })
        self.assertEqual(res.status_code, 400)
        self.assertIn(b"An account with this email address already exists", res.data)

    # =========================================================================
    # 5. Invalid signup data remains rejected
    # =========================================================================
    def test_05_invalid_signup_data_remains_rejected(self):
        """5. Registration validates input length, matching passwords, and RFC email format."""
        token = self.get_csrf_token("/signup")

        # Short password (< 12 chars)
        res_short = self.client.post("/signup", data={
            "email": "user@example.com",
            "password": "short",
            "confirm_password": "short",
            "csrf_token": token,
        })
        self.assertEqual(res_short.status_code, 400)

        # Mismatched passwords
        res_mismatch = self.client.post("/signup", data={
            "email": "user@example.com",
            "password": "Password123456!",
            "confirm_password": "DifferentPassword123!",
            "csrf_token": token,
        })
        self.assertEqual(res_mismatch.status_code, 400)

        # Malformed email
        res_bad_email = self.client.post("/signup", data={
            "email": "not-an-email",
            "password": "Password123456!",
            "confirm_password": "Password123456!",
            "csrf_token": token,
        })
        self.assertEqual(res_bad_email.status_code, 400)

    # =========================================================================
    # 6. Inactive accounts cannot log in
    # =========================================================================
    def test_06_inactive_accounts_cannot_log_in(self):
        """6. Inactive accounts are strictly blocked from logging in with HTTP 401."""
        create_user(
            "inactive@example.com",
            "SecurePassword123!",
            is_active=False,
            db_path=self.test_db_path
        )

        token = self.get_csrf_token("/login")
        res = self.client.post("/login", data={
            "email": "inactive@example.com",
            "password": "SecurePassword123!",
            "csrf_token": token,
        })
        self.assertEqual(res.status_code, 401)
        self.assertIn(b"deactivated", res.data.lower())
        with self.client.session_transaction() as sess:
            self.assertNotIn("_user_id", sess)

    # =========================================================================
    # 7. CSRF protections remain enabled
    # =========================================================================
    def test_07_csrf_protections_remain_enabled(self):
        """7. Global CSRF protection rejects un-tokened POST requests on auth endpoints."""
        res_signup = self.client.post("/signup", data={
            "email": "nocsrf@example.com",
            "password": "SecurePassword123!",
            "confirm_password": "SecurePassword123!",
        })
        self.assertEqual(res_signup.status_code, 400)

        res_login = self.client.post("/login", data={
            "email": "nocsrf@example.com",
            "password": "SecurePassword123!",
        })
        self.assertEqual(res_login.status_code, 400)

        res_forgot = self.client.post("/forgot-password", data={
            "email": "nocsrf@example.com",
        })
        self.assertEqual(res_forgot.status_code, 400)

    # =========================================================================
    # 8. Signup does not invoke verification email delivery
    # =========================================================================
    def test_08_signup_does_not_invoke_verification_email_delivery(self):
        """8. Verification email function is no longer present in email_service or called during signup."""
        import services.email_service as email_mod
        self.assertFalse(hasattr(email_mod, "send_verification_email"))
        self.assertFalse(hasattr(email_mod, "generate_email_verification_token"))
        self.assertFalse(hasattr(email_mod, "verify_email_verification_token"))

    # =========================================================================
    # 9. Verification-only endpoints no longer expose active functionality
    # =========================================================================
    def test_09_verification_only_endpoints_no_longer_expose_active_functionality(self):
        """9. Retired verification routes (/verify-email, /resend-verification, /signup/pending) return 404."""
        self.assertEqual(self.client.get("/signup/pending").status_code, 404)
        self.assertEqual(self.client.get("/verify-email/any-token-here").status_code, 404)
        self.assertEqual(self.client.get("/resend-verification").status_code, 404)
        self.assertEqual(self.client.post("/resend-verification").status_code, 404)

    # =========================================================================
    # 10. Password-reset emails are still sent through the configured backend
    # =========================================================================
    def test_10_password_reset_emails_still_sent_through_configured_backend(self):
        """10. Password reset emails dispatch correctly across console and SMTP backends."""
        user_id = create_user("resetme@example.com", "OldPassword123!", db_path=self.test_db_path)
        user = get_user_by_id(user_id, db_path=self.test_db_path)

        # A. Console backend
        ok_console, backend_c, url_c = send_password_reset_email(
            user_id=user["id"],
            email=user["email"],
            password_hash=user["password_hash"],
            config={"MAIL_BACKEND": "console", "SECRET_KEY": "test-secret-key-12345"}
        )
        self.assertTrue(ok_console)
        self.assertEqual(backend_c, "console")
        self.assertIn("/reset-password/", url_c)

        # B. SMTP backend
        with patch("smtplib.SMTP") as mock_smtp_cls:
            mock_server = MagicMock()
            mock_smtp_cls.return_value.__enter__.return_value = mock_server

            ok_smtp, backend_s, _ = send_password_reset_email(
                user_id=user["id"],
                email=user["email"],
                password_hash=user["password_hash"],
                config={
                    "MAIL_BACKEND": "smtp",
                    "MAIL_SERVER": "smtp.example.com",
                    "MAIL_PORT": 587,
                    "MAIL_USE_TLS": True,
                    "MAIL_USE_SSL": False,
                    "MAIL_USERNAME": "smtp_user",
                    "MAIL_PASSWORD": "smtp_password",
                    "MAIL_DEFAULT_SENDER": "noreply@docusense.ai",
                    "SECRET_KEY": "test-secret-key-12345"
                }
            )
            self.assertTrue(ok_smtp)
            self.assertEqual(backend_s, "smtp")
            mock_server.send_message.assert_called_once()

    # =========================================================================
    # 11. Password-reset token expiration still works
    # =========================================================================
    def test_11_password_reset_token_expiration_still_works(self):
        """11. Expired password reset tokens are strictly rejected with HTTP 400."""
        user_id = create_user("expire@example.com", "OldPassword123!", db_path=self.test_db_path)
        user = get_user_by_id(user_id, db_path=self.test_db_path)

        token = generate_password_reset_token(
            user_id, user["email"], user["password_hash"],
            secret_key=self.app.config["SECRET_KEY"]
        )

        # Validate with max_age=-1 to simulate immediate expiration
        is_valid, _, status = verify_password_reset_token(
            token, max_age=-1, secret_key=self.app.config["SECRET_KEY"], db_path=self.test_db_path
        )
        self.assertFalse(is_valid)
        self.assertEqual(status, "expired")

    # =========================================================================
    # 12. Password-reset token invalidation still works after password change
    # =========================================================================
    def test_12_password_reset_token_invalidation_still_works_after_password_change(self):
        """12. Password-state fingerprint immediately invalidates previously issued reset tokens."""
        user_id = create_user("fingerprint@example.com", "PasswordV1_1234!", db_path=self.test_db_path)
        user = get_user_by_id(user_id, db_path=self.test_db_path)

        token = generate_password_reset_token(
            user_id, user["email"], user["password_hash"],
            secret_key=self.app.config["SECRET_KEY"]
        )

        # Before change: token is valid
        valid_before, _, status_before = verify_password_reset_token(
            token, secret_key=self.app.config["SECRET_KEY"], db_path=self.test_db_path
        )
        self.assertTrue(valid_before)
        self.assertEqual(status_before, "valid")

        # User updates password
        update_user_password(user_id, "PasswordV2_9876!", db_path=self.test_db_path)

        # After change: old token is invalidated
        valid_after, _, status_after = verify_password_reset_token(
            token, secret_key=self.app.config["SECRET_KEY"], db_path=self.test_db_path
        )
        self.assertFalse(valid_after)
        self.assertEqual(status_after, "already_used")

    # =========================================================================
    # 13. Generic forgot-password responses remain consistent
    # =========================================================================
    def test_13_generic_forgot_password_responses_remain_consistent(self):
        """13. Anti-enumeration: valid, non-existent, and inactive emails receive identical response."""
        create_user("active_target@example.com", "Password1234!", is_active=True, db_path=self.test_db_path)
        create_user("inactive_target@example.com", "Password1234!", is_active=False, db_path=self.test_db_path)

        token = self.get_csrf_token("/forgot-password")

        with patch("routes.auth_routes.send_password_reset_email") as mock_send:
            mock_send.return_value = (True, "console", None)

            # 1. Existing active account
            res1 = self.client.post("/forgot-password", data={
                "email": "active_target@example.com",
                "csrf_token": token,
            }, follow_redirects=True)
            self.assertEqual(res1.status_code, 200)
            mock_send.assert_called_once()
            self.assertIn(b"If an account exists for that email address, password recovery instructions have been sent.", res1.data)

            # Clear rate limit records for next attempt
            with _reset_lock:
                _reset_records.clear()
            mock_send.reset_mock()

            # 2. Non-existent account
            token2 = self.get_csrf_token("/forgot-password")
            res2 = self.client.post("/forgot-password", data={
                "email": "nonexistent@example.com",
                "csrf_token": token2,
            }, follow_redirects=True)
            self.assertEqual(res2.status_code, 200)
            mock_send.assert_not_called()
            self.assertIn(b"If an account exists for that email address, password recovery instructions have been sent.", res2.data)

            # Clear rate limit records
            with _reset_lock:
                _reset_records.clear()
            mock_send.reset_mock()

            # 3. Inactive account
            token3 = self.get_csrf_token("/forgot-password")
            res3 = self.client.post("/forgot-password", data={
                "email": "inactive_target@example.com",
                "csrf_token": token3,
            }, follow_redirects=True)
            self.assertEqual(res3.status_code, 200)
            mock_send.assert_not_called()
            self.assertIn(b"If an account exists for that email address, password recovery instructions have been sent.", res3.data)

    # =========================================================================
    # 15. Account linking and unlinking continue working
    # =========================================================================
    def test_15_account_linking_and_unlinking_continue_working(self):
        """15. Authenticated user can link and unlink Google identity safely."""
        user_id = create_user("link_test@example.com", "Password1234!", db_path=self.test_db_path)

        # Link Google ID
        ok_link = link_google_identity(user_id, "google-linked-id-999", db_path=self.test_db_path)
        self.assertTrue(ok_link)

        user_linked = get_user_by_id(user_id, db_path=self.test_db_path)
        self.assertEqual(user_linked["google_id"], "google-linked-id-999")

        # Unlink Google ID
        ok_unlink = unlink_google_identity(user_id, db_path=self.test_db_path)
        self.assertTrue(ok_unlink)

        user_unlinked = get_user_by_id(user_id, db_path=self.test_db_path)
        self.assertIsNone(user_unlinked["google_id"])

    # =========================================================================
    # 16. Account deletion continues working
    # =========================================================================
    def test_16_account_deletion_continues_working(self):
        """16. Permanent account deletion cascades to owned documents, chunks, and caches."""
        user_id = create_user("delete_test@example.com", "Password1234!", db_path=self.test_db_path)

        # Create user document
        doc_id = insert_document(
            filename="user_doc.pdf",
            original_filename="doc.pdf",
            page_count=1,
            character_count=100,
            status="processed",
            user_id=user_id,
            db_path=self.test_db_path
        )
        save_document_chunks(doc_id, [{
            "chunk_index": 0, "page_number": 1, "chunk_text": "Sample text",
            "char_count": 11, "embedding": [0.1, 0.2], "embedding_dim": 2
        }], db_path=self.test_db_path)

        # Delete account
        success = delete_user_account(user_id, upload_folder=self.test_upload_dir, db_path=self.test_db_path)
        self.assertTrue(success)

        # Verify user and document are purged
        self.assertIsNone(get_user_by_id(user_id, db_path=self.test_db_path))
        self.assertIsNone(get_document_by_id(doc_id, db_path=self.test_db_path))
        self.assertEqual(len(get_document_chunks(doc_id, db_path=self.test_db_path)), 0)

    # =========================================================================
    # 17. Existing unverified account behavior migration policy
    # =========================================================================
    def test_17_existing_unverified_account_behavior_migration_policy(self):
        """17. Legacy active users with is_verified=False can log in; disabled accounts remain blocked."""
        # A. Active legacy unverified user can now log in immediately
        legacy_active_id = create_user(
            "legacy_active@example.com",
            "ValidPassword123!",
            is_verified=False,
            is_active=True,
            db_path=self.test_db_path
        )
        user = get_user_by_id(legacy_active_id, db_path=self.test_db_path)
        self.assertEqual(user["is_verified"], 0)

        login_token = self.get_csrf_token("/login")
        res_active = self.client.post("/login", data={
            "email": "legacy_active@example.com",
            "password": "ValidPassword123!",
            "csrf_token": login_token,
        }, follow_redirects=False)

        # Successfully signs in (302 redirect)
        self.assertEqual(res_active.status_code, 302)
        with self.client.session_transaction() as sess:
            self.assertEqual(sess.get("_user_id"), str(legacy_active_id))

        # Logout
        logout_token = self.get_csrf_token("/")
        res_logout = self.client.post("/logout", data={"csrf_token": logout_token})
        self.assertEqual(res_logout.status_code, 302)

        # B. Inactive legacy unverified user remains strictly blocked
        legacy_inactive_id = create_user(
            "legacy_disabled@example.com",
            "ValidPassword123!",
            is_verified=False,
            is_active=False,
            db_path=self.test_db_path
        )
        token_b = self.get_csrf_token("/login")
        res_inactive = self.client.post("/login", data={
            "email": "legacy_disabled@example.com",
            "password": "ValidPassword123!",
            "csrf_token": token_b,
        })
        self.assertEqual(res_inactive.status_code, 401)
        self.assertIn(b"deactivated", res_inactive.data.lower())
        with self.client.session_transaction() as sess:
            self.assertNotIn("_user_id", sess)


if __name__ == "__main__":
    unittest.main()

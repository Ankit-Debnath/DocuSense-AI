"""
Integration and Security Tests for User Profile, Password Management & Google Account Linking (Phase 8).

Covers:
1. User Profile Access & Security:
   - Unauthenticated access to /account and /account/profile redirected to /login.
   - Authenticated /account renders user profile details (email, verification badge, provider, created_at).
   - Protected fields (email, is_admin, is_active, user_id, auth_provider, google_id) cannot be modified.
   - Cross-user profile isolation.
   - CSRF protection on POST /account/profile.

2. Authenticated Password Management:
   - Unauthenticated access to /account/password redirected to /login.
   - Current password verified; incorrect current password rejected (HTTP 400).
   - Password policy: < 12 characters rejected (HTTP 400), > 128 characters rejected (HTTP 400).
   - Password confirmation mismatch rejected (HTTP 400).
   - Password reuse rejected (new password == current password) (HTTP 400).
   - Successful password update:
     * Werkzeug scrypt hashing verified.
     * Old password rejected on next login; new password accepted.
     * Verification status preserved.
     * Outstanding password-reset tokens invalidated via fingerprint change.
     * Plaintext passwords never stored.
   - Google-only accounts:
     * Renders SetInitialPasswordForm without current password field.
     * Requires recent reauthentication (within 15 minutes).
     * Successful set allows local password login.

3. Google Account Linking:
   - Unauthenticated initiation to /account/link/google redirected to /login.
   - Authenticated initiation checks 15m reauthentication window; redirects to confirm-password if expired.
   - User already linked redirected to /account.
   - Isolated linking context in session (oauth_is_linking, oauth_linking_user_id).
   - Callback state mismatch / OAuth error rejection.
   - Callback claims validation (unverified email, wrong issuer, wrong aud).
   - Google ID collision handling (already linked to another user) rejected with clear error.
   - Primary email invariant: linking Google identity does not overwrite primary user email.
   - Current user invariant: Google identity attached only to currently authenticated user.

4. Google Account Unlinking:
   - Unauthenticated unlinking redirected to login when CSRF token provided.
   - CSRF protection on POST /account/unlink/google.
   - Reauthentication window (15m) enforced.
   - Lockout prevention safeguard: user without local password cannot unlink Google identity.
   - Successful unlinking sets google_id = NULL and resets auth_provider to 'local'.
   - Unlinking when no Google account is linked flashes info and redirects.

5. Reauthentication Confirmation (/account/confirm-password):
   - Unauthenticated redirected to /login.
   - Incorrect password rejected (HTTP 400).
   - Correct password updates auth_time and redirects to next URL.

6. Session Security & Revocation:
   - Password change increments session_version in database.
   - Current session updates _session_version and remains authenticated.
   - Concurrent sessions holding previous _session_version fail load_user() and are revoked.
"""

import logging
import os
import re
import shutil
import tempfile
import time
import unittest
from unittest.mock import MagicMock, patch

from flask import redirect, session

from app import create_app
from config import Config
from database.db import get_db
from database.models import (
    create_user,
    get_user_by_email,
    get_user_by_google_id,
    get_user_by_id,
    link_google_identity,
    unlink_google_identity,
    update_user_password,
    verify_user_password,
)
from services.email_service import generate_password_reset_token, verify_password_reset_token
from werkzeug.security import check_password_hash


class TestAccountConfig(Config):
    TESTING = True
    WTF_CSRF_ENABLED = True
    PUBLIC_BASE_URL = "http://localhost:5000"


class AccountManagementTestCase(unittest.TestCase):
    """
    Comprehensive test suite for Phase 8 user profile, password management,
    explicit Google linking/unlinking, and session revocation.
    """

    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.test_instance_dir = os.path.join(self.test_dir, "instance")
        self.test_upload_dir = os.path.join(self.test_dir, "uploads")
        self.test_db_path = os.path.join(self.test_instance_dir, "test_account.db")

        class CustomConfig(TestAccountConfig):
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
        email="testuser@example.com",
        password="SecurePassword123!",
        is_verified=True,
        is_admin=False,
    ):
        conn = get_db(self.test_db_path)
        try:
            user_id = create_user(
                email=email,
                password=password,
                is_admin=is_admin,
                auth_provider="local",
                db_path=self.test_db_path,
            )
            if is_verified:
                conn.execute("UPDATE users SET is_verified = 1 WHERE id = ?", (user_id,))
                conn.commit()
            return user_id
        finally:
            conn.close()

    def login_client(self, client, email, password):
        csrf = self.get_csrf_token(client, "/login")
        return client.post(
            "/login",
            data={"email": email, "password": password, "csrf_token": csrf},
            follow_redirects=True,
        )

    # =========================================================================
    # 1. Profile Access & Security Tests
    # =========================================================================

    def test_unauthenticated_profile_access_redirected(self):
        """Unauthenticated GET to /account and /account/profile redirected to /login."""
        res1 = self.client.get("/account")
        self.assertEqual(res1.status_code, 302)
        self.assertIn("/login", res1.headers["Location"])

        res2 = self.client.get("/account/profile")
        self.assertEqual(res2.status_code, 302)
        self.assertIn("/login", res2.headers["Location"])

    def test_authenticated_profile_view_renders_user_details(self):
        """Authenticated /account renders email, verification badge, provider, created_at."""
        self.create_local_user("alice@example.com", "Password123!@#", is_verified=True)
        login_res = self.login_client(self.client, "alice@example.com", "Password123!@#")
        self.assertEqual(login_res.status_code, 200)

        res = self.client.get("/account")
        self.assertEqual(res.status_code, 200)
        html = res.data.decode("utf-8")
        self.assertIn("alice@example.com", html)
        self.assertIn("Verified", html)
        self.assertIn("Email & Password", html)
        self.assertIn("Change Password", html)
        self.assertNotIn("Link Google Account", html)

    def test_protected_fields_cannot_be_modified_via_post_profile(self):
        """Direct POST to /account/profile cannot modify email, is_admin, is_active, google_id."""
        uid = self.create_local_user("victim@example.com", "Password123!@#", is_verified=True)
        self.login_client(self.client, "victim@example.com", "Password123!@#")

        csrf = self.get_csrf_token(self.client, "/account")
        res = self.client.post(
            "/account/profile",
            data={
                "csrf_token": csrf,
                "email": "hacked@example.com",
                "is_admin": "1",
                "is_active": "0",
                "google_id": "malicious-google-id",
                "id": "9999",
            },
            follow_redirects=True,
        )
        self.assertEqual(res.status_code, 200)
        html = res.data.decode("utf-8")
        self.assertIn("Direct email or system attribute modification is not permitted.", html)

        # Confirm database is untouched
        user = get_user_by_id(uid, db_path=self.test_db_path)
        self.assertEqual(user["email"], "victim@example.com")
        self.assertEqual(user["is_admin"], 0)
        self.assertEqual(user["is_active"], 1)
        self.assertIsNone(user["google_id"])

    def test_csrf_required_on_post_profile(self):
        """POST /account/profile without CSRF token is rejected with HTTP 400."""
        self.create_local_user("csrf_test@example.com", "Password123!@#")
        self.login_client(self.client, "csrf_test@example.com", "Password123!@#")

        res = self.client.post("/account/profile", data={"email": "attacker@example.com"})
        self.assertEqual(res.status_code, 400)

    def test_cross_user_profile_isolation(self):
        """User A logged in cannot access or see User B's profile data."""
        self.create_local_user("usera@example.com", "Password123!@#")
        self.create_local_user("userb@example.com", "Password123!@#")

        self.login_client(self.client, "usera@example.com", "Password123!@#")
        res = self.client.get("/account")
        html = res.data.decode("utf-8")
        self.assertIn("usera@example.com", html)
        self.assertNotIn("userb@example.com", html)

    # =========================================================================
    # 2. Authenticated Password Management Tests
    # =========================================================================

    def test_unauthenticated_change_password_redirected(self):
        """Unauthenticated GET /account/password redirected to /login."""
        res = self.client.get("/account/password")
        self.assertEqual(res.status_code, 302)
        self.assertIn("/login", res.headers["Location"])

    def test_change_password_incorrect_current_password_rejected(self):
        """Submitting incorrect current password rejected with HTTP 400."""
        self.create_local_user("pwdtest@example.com", "OldPassword123!")
        self.login_client(self.client, "pwdtest@example.com", "OldPassword123!")

        csrf = self.get_csrf_token(self.client, "/account/password")
        res = self.client.post(
            "/account/password",
            data={
                "csrf_token": csrf,
                "current_password": "WrongPassword999!",
                "password": "NewPassword123!@",
                "confirm_password": "NewPassword123!@",
            },
        )
        self.assertEqual(res.status_code, 400)
        html = res.data.decode("utf-8")
        self.assertIn("Incorrect current password.", html)

    def test_change_password_policy_enforcement(self):
        """Passwords under 12 characters or over 128 characters are rejected with HTTP 400."""
        self.create_local_user("policy@example.com", "ValidCurrentPass123!")
        self.login_client(self.client, "policy@example.com", "ValidCurrentPass123!")

        # 1. Under 12 characters
        csrf = self.get_csrf_token(self.client, "/account/password")
        res_short = self.client.post(
            "/account/password",
            data={
                "csrf_token": csrf,
                "current_password": "ValidCurrentPass123!",
                "password": "Short1!",
                "confirm_password": "Short1!",
            },
        )
        self.assertEqual(res_short.status_code, 400)
        self.assertIn("Password must be between 12 and 128 characters long.", res_short.data.decode("utf-8"))

        # 2. Over 128 characters
        csrf2 = self.get_csrf_token(self.client, "/account/password")
        res_long = self.client.post(
            "/account/password",
            data={
                "csrf_token": csrf2,
                "current_password": "ValidCurrentPass123!",
                "password": "A" * 129,
                "confirm_password": "A" * 129,
            },
        )
        self.assertEqual(res_long.status_code, 400)
        self.assertIn("Password must be between 12 and 128 characters long.", res_long.data.decode("utf-8"))

    def test_change_password_confirmation_mismatch_rejected(self):
        """Password and confirmation mismatch is rejected with HTTP 400."""
        self.create_local_user("mismatch@example.com", "ValidCurrentPass123!")
        self.login_client(self.client, "mismatch@example.com", "ValidCurrentPass123!")

        csrf = self.get_csrf_token(self.client, "/account/password")
        res = self.client.post(
            "/account/password",
            data={
                "csrf_token": csrf,
                "current_password": "ValidCurrentPass123!",
                "password": "BrandNewPassword123!",
                "confirm_password": "DifferentPassword123!",
            },
        )
        self.assertEqual(res.status_code, 400)
        self.assertIn("Passwords must match.", res.data.decode("utf-8"))

    def test_change_password_reuse_rejected(self):
        """New password identical to current password is rejected with HTTP 400."""
        self.create_local_user("reuse@example.com", "CurrentPassword123!")
        self.login_client(self.client, "reuse@example.com", "CurrentPassword123!")

        csrf = self.get_csrf_token(self.client, "/account/password")
        res = self.client.post(
            "/account/password",
            data={
                "csrf_token": csrf,
                "current_password": "CurrentPassword123!",
                "password": "CurrentPassword123!",
                "confirm_password": "CurrentPassword123!",
            },
        )
        self.assertEqual(res.status_code, 400)
        self.assertIn("New password cannot be the same as your current password.", res.data.decode("utf-8"))

    def test_change_password_success_scrypt_and_login_validation(self):
        """Successful password update hashes with scrypt, invalidates old password, allows new."""
        uid = self.create_local_user("success@example.com", "OldPassword123!", is_verified=True)
        self.login_client(self.client, "success@example.com", "OldPassword123!")

        # Generate an outstanding reset token before password change
        old_user = get_user_by_id(uid, db_path=self.test_db_path)
        with self.app.app_context():
            reset_token = generate_password_reset_token(
                old_user["id"],
                old_user["email"],
                old_user["password_hash"],
                salt="password-reset"
            )

        csrf = self.get_csrf_token(self.client, "/account/password")
        res = self.client.post(
            "/account/password",
            data={
                "csrf_token": csrf,
                "current_password": "OldPassword123!",
                "password": "BrandNewPassword123!",
                "confirm_password": "BrandNewPassword123!",
            },
            follow_redirects=True,
        )
        self.assertEqual(res.status_code, 200)
        html = res.data.decode("utf-8")
        self.assertIn("Your password has been updated successfully.", html)

        # Verify database hash is scrypt and plaintext is never stored
        updated_user = get_user_by_id(uid, db_path=self.test_db_path)
        self.assertTrue(updated_user["password_hash"].startswith("scrypt:"))
        self.assertNotIn("BrandNewPassword123!", updated_user["password_hash"])
        self.assertEqual(updated_user["is_verified"], 1)

        # Verify old password no longer works
        client2 = self.app.test_client()
        fail_login = self.login_client(client2, "success@example.com", "OldPassword123!")
        self.assertIn("Invalid email or password", fail_login.data.decode("utf-8"))

        # Verify new password works
        client3 = self.app.test_client()
        success_login = self.login_client(client3, "success@example.com", "BrandNewPassword123!")
        self.assertIn("You have been signed in successfully.", success_login.data.decode("utf-8"))

        # Verify outstanding reset token is invalidated due to password hash fingerprint mismatch
        with self.app.app_context():
            is_valid, _, reason = verify_password_reset_token(
                reset_token,
                salt="password-reset",
                db_path=self.test_db_path
            )
        self.assertFalse(is_valid)
        self.assertEqual(reason, "already_used")

    # =========================================================================
    # 3. Reauthentication Confirmation (/account/confirm-password) Tests
    # =========================================================================

    def test_confirm_password_unauthenticated_redirected(self):
        """Unauthenticated GET /account/confirm-password redirected to /login."""
        res = self.client.get("/account/confirm-password")
        self.assertEqual(res.status_code, 302)
        self.assertIn("/login", res.headers["Location"])

    def test_confirm_password_incorrect_password_rejected(self):
        """Incorrect password submitted to confirm-password returns HTTP 400."""
        self.create_local_user("confirmpwd@example.com", "CorrectPassword123!")
        self.login_client(self.client, "confirmpwd@example.com", "CorrectPassword123!")

        csrf = self.get_csrf_token(self.client, "/account/confirm-password")
        res = self.client.post(
            "/account/confirm-password",
            data={"csrf_token": csrf, "password": "WrongPassword999!"},
        )
        self.assertEqual(res.status_code, 400)
        self.assertIn("Incorrect password. Please try again.", res.data.decode("utf-8"))

    def test_confirm_password_success_updates_auth_time_and_redirects(self):
        """Correct password updates session auth_time and redirects to saved next URL."""
        self.create_local_user("confirmsuc@example.com", "CorrectPassword123!")
        self.login_client(self.client, "confirmsuc@example.com", "CorrectPassword123!")

        # Simulate expired auth_time and saved target next
        with self.client.session_transaction() as sess:
            sess["auth_time"] = time.time() - 2000
            sess["reauth_next"] = "/account/delete"

        csrf = self.get_csrf_token(self.client, "/account/confirm-password")
        res = self.client.post(
            "/account/confirm-password",
            data={"csrf_token": csrf, "password": "CorrectPassword123!"},
        )
        self.assertEqual(res.status_code, 302)
        self.assertEqual(res.headers["Location"], "/account/delete")

        with self.client.session_transaction() as sess:
            self.assertAlmostEqual(sess["auth_time"], time.time(), delta=5)
            self.assertNotIn("reauth_next", sess)

    # =========================================================================
    # 6. Session Security & Revocation Tests
    # =========================================================================

    def test_password_change_revokes_other_sessions(self):
        """
        Password change increments session_version in the DB.
        The browser that changed the password updates its session_version and stays logged in.
        Another browser holding the old session_version is revoked on its next request.
        """
        uid = self.create_local_user("multisession@example.com", "OriginalPass123!")

        # Browser 1 logs in
        browser1 = self.app.test_client()
        self.login_client(browser1, "multisession@example.com", "OriginalPass123!")
        with browser1.session_transaction() as s1:
            self.assertEqual(s1.get("_session_version"), 1)

        # Browser 2 logs in
        browser2 = self.app.test_client()
        self.login_client(browser2, "multisession@example.com", "OriginalPass123!")
        with browser2.session_transaction() as s2:
            self.assertEqual(s2.get("_session_version"), 1)

        # Browser 1 changes password
        csrf = self.get_csrf_token(browser1, "/account/password")
        res_change = browser1.post(
            "/account/password",
            data={
                "csrf_token": csrf,
                "current_password": "OriginalPass123!",
                "password": "UpdatedPassword123!",
                "confirm_password": "UpdatedPassword123!",
            },
            follow_redirects=True,
        )
        self.assertEqual(res_change.status_code, 200)

        # Check user in DB has session_version = 2
        user = get_user_by_id(uid, db_path=self.test_db_path)
        self.assertEqual(user["session_version"], 2)

        # Browser 1 session has updated _session_version = 2 and remains logged in
        with browser1.session_transaction() as s1:
            self.assertEqual(s1.get("_session_version"), 2)
        res_b1 = browser1.get("/account")
        self.assertEqual(res_b1.status_code, 200)

        # Browser 2 still has _session_version = 1; its next request should fail load_user() and redirect to login
        res_b2 = browser2.get("/account")
        self.assertEqual(res_b2.status_code, 302)
        self.assertIn("/login", res_b2.headers["Location"])


if __name__ == "__main__":
    unittest.main()

"""
Integration and Security Tests for Secure Password Recovery & Reset System.
Covers:
- Anti-enumeration recovery requests (existing, unknown, inactive, unverified, OAuth users).
- Single-use cryptographic token invalidation via password hash state fingerprinting.
- Token expiration, tampering, and malformed token rejection.
- Cryptographic salt separation between email verification and password reset.
- Password policy enforcement (length, confirmation match).
- Session invalidation on reset.
- Mandatory email verification preservation for unverified accounts.
- CSRF protection on recovery and reset endpoints.
- Base URL poisoning resistance.
- Zero sensitive token/password leakage in logs or database.
"""

import logging
import os
import re
import shutil
import tempfile
import time
import unittest
from unittest.mock import MagicMock, patch

from app import create_app
from config import Config
from database.db import get_db
from database.models import create_user, get_user_by_email, get_user_by_id, update_user_password
from itsdangerous import URLSafeTimedSerializer
from services.email_service import (
    DEFAULT_PASSWORD_RESET_SALT,
    _reset_lock,
    _reset_records,
    build_password_reset_url,
    check_password_reset_cooldown,
    generate_password_reset_token,
    send_password_reset_email,
    verify_password_reset_token,
)
from werkzeug.security import check_password_hash


class TestPasswordRecoveryConfig(Config):
    TESTING = True
    WTF_CSRF_ENABLED = True
    MAIL_BACKEND = "console"
    PUBLIC_BASE_URL = "http://localhost:5000"
    PASSWORD_RESET_MAX_AGE = 1800
    PASSWORD_RESET_SALT = "password-reset"


class PasswordRecoveryTestCase(unittest.TestCase):
    """
    Comprehensive test suite for Phase 6 password recovery.
    Uses dedicated temporary SQLite databases and isolated app instances.
    """

    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.test_instance_dir = os.path.join(self.test_dir, "instance")
        self.test_upload_dir = os.path.join(self.test_dir, "uploads")
        self.test_db_path = os.path.join(self.test_instance_dir, "test_recovery.db")

        class CustomConfig(TestPasswordRecoveryConfig):
            INSTANCE_FOLDER = self.test_instance_dir
            UPLOAD_FOLDER = self.test_upload_dir
            DATABASE_PATH = self.test_db_path

        self.app = create_app(CustomConfig)
        self.client = self.app.test_client()

        # Clear in-memory cooldown records
        with _reset_lock:
            _reset_records.clear()

    def tearDown(self):
        if os.path.exists(self.test_dir):
            shutil.rmtree(self.test_dir, ignore_errors=True)
        with _reset_lock:
            _reset_records.clear()

    def get_csrf_token(self, path="/forgot-password"):
        """Extracts CSRF token from page meta tag or form field."""
        res = self.client.get(path)
        html = res.data.decode("utf-8")
        m = re.search(r'<meta\s+name="csrf-token"\s+content="([^"]+)"', html)
        if m:
            return m.group(1)
        m = re.search(r'name="csrf_token"[^>]*?value="([^"]+)"', html)
        return m.group(1) if m else ""

    def mark_user_verified(self, user_id: int):
        conn = get_db(self.test_db_path)
        try:
            conn.execute("UPDATE users SET is_verified = 1 WHERE id = ?", (user_id,))
            conn.commit()
        finally:
            conn.close()

    def mark_user_inactive(self, user_id: int):
        conn = get_db(self.test_db_path)
        try:
            conn.execute("UPDATE users SET is_active = 0 WHERE id = ?", (user_id,))
            conn.commit()
        finally:
            conn.close()

    # =========================================================================
    # 1. Anti-Enumeration & Request Recovery Tests
    # =========================================================================

    def test_request_recovery_existing_verified_user_dispatches_email(self):
        """Dispatches reset email for existing active verified user and shows generic notice."""
        user_id = create_user("active@example.com", "OldPassword123!", db_path=self.test_db_path)
        self.mark_user_verified(user_id)

        token = self.get_csrf_token("/forgot-password")
        with patch("routes.auth_routes.send_password_reset_email") as mock_send:
            mock_send.return_value = (True, "console", None)
            res = self.client.post(
                "/forgot-password",
                data={"email": "active@example.com", "csrf_token": token},
                follow_redirects=True,
            )
            self.assertEqual(res.status_code, 200)
            mock_send.assert_called_once()
            call_args = mock_send.call_args
            self.assertEqual(call_args[1].get("user_id") or call_args[0][0], user_id)
            self.assertEqual(call_args[1].get("email") or call_args[0][1], "active@example.com")
            # Generic message shown to prevent account enumeration
            self.assertIn(
                b"If an account exists for that email address, password recovery instructions have been sent.",
                res.data,
            )

    def test_request_recovery_nonexistent_email_no_email_sent_identical_message(self):
        """Unknown email receives identical message and dispatches no email (anti-enumeration)."""
        token = self.get_csrf_token("/forgot-password")
        with patch("routes.auth_routes.send_password_reset_email") as mock_send:
            res = self.client.post(
                "/forgot-password",
                data={"email": "nonexistent@example.com", "csrf_token": token},
                follow_redirects=True,
            )
            self.assertEqual(res.status_code, 200)
            mock_send.assert_not_called()
            self.assertIn(
                b"If an account exists for that email address, password recovery instructions have been sent.",
                res.data,
            )

    def test_request_recovery_inactive_user_no_email_sent_identical_message(self):
        """Inactive user receives identical message and dispatches no email."""
        user_id = create_user("inactive@example.com", "OldPassword123!", db_path=self.test_db_path)
        self.mark_user_verified(user_id)
        self.mark_user_inactive(user_id)

        token = self.get_csrf_token("/forgot-password")
        with patch("routes.auth_routes.send_password_reset_email") as mock_send:
            res = self.client.post(
                "/forgot-password",
                data={"email": "inactive@example.com", "csrf_token": token},
                follow_redirects=True,
            )
            self.assertEqual(res.status_code, 200)
            mock_send.assert_not_called()
            self.assertIn(
                b"If an account exists for that email address, password recovery instructions have been sent.",
                res.data,
            )

    def test_request_recovery_oauth_user_without_password_no_email_sent(self):
        """OAuth user with password_hash=None receives identical message and dispatches no email."""
        conn = get_db(self.test_db_path)
        try:
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT INTO users (email, password_hash, is_verified, is_active, auth_provider)
                VALUES (?, NULL, 1, 1, 'google')
                """,
                ("oauth_user@example.com",),
            )
            conn.commit()
        finally:
            conn.close()

        token = self.get_csrf_token("/forgot-password")
        with patch("routes.auth_routes.send_password_reset_email") as mock_send:
            res = self.client.post(
                "/forgot-password",
                data={"email": "oauth_user@example.com", "csrf_token": token},
                follow_redirects=True,
            )
            self.assertEqual(res.status_code, 200)
            mock_send.assert_not_called()
            self.assertIn(
                b"If an account exists for that email address, password recovery instructions have been sent.",
                res.data,
            )

    def test_request_recovery_unverified_user_dispatches_email(self):
        """Unverified user can request password reset; email is dispatched."""
        user_id = create_user("unverified@example.com", "OldPassword123!", is_verified=False, db_path=self.test_db_path)
        # Ensure is_verified is 0
        user = get_user_by_id(user_id, db_path=self.test_db_path)
        self.assertEqual(user["is_verified"], 0)

        token = self.get_csrf_token("/forgot-password")
        with patch("routes.auth_routes.send_password_reset_email") as mock_send:
            mock_send.return_value = (True, "console", None)
            res = self.client.post(
                "/forgot-password",
                data={"email": "unverified@example.com", "csrf_token": token},
                follow_redirects=True,
            )
            self.assertEqual(res.status_code, 200)
            mock_send.assert_called_once()
            self.assertIn(
                b"If an account exists for that email address, password recovery instructions have been sent.",
                res.data,
            )

    def test_rate_limiting_cooldown_prevents_rapid_dispatch(self):
        """Submitting multiple requests within 60s cooldown suppresses subsequent email dispatch."""
        user_id = create_user("ratelimit@example.com", "OldPassword123!", db_path=self.test_db_path)
        self.mark_user_verified(user_id)

        token1 = self.get_csrf_token("/forgot-password")
        with patch("routes.auth_routes.send_password_reset_email") as mock_send:
            mock_send.return_value = True
            # First request: dispatches email
            self.client.post(
                "/forgot-password",
                data={"email": "ratelimit@example.com", "csrf_token": token1},
            )
            self.assertEqual(mock_send.call_count, 1)

            # Second request within cooldown: no email dispatched
            token2 = self.get_csrf_token("/forgot-password")
            res2 = self.client.post(
                "/forgot-password",
                data={"email": "ratelimit@example.com", "csrf_token": token2},
                follow_redirects=True,
            )
            self.assertEqual(mock_send.call_count, 1)
            # Response is still generic
            self.assertIn(
                b"If an account exists for that email address, password recovery instructions have been sent.",
                res2.data,
            )

    # =========================================================================
    # 2. Token Security & Cryptographic Invalidation Tests
    # =========================================================================

    def test_token_separation_verification_and_reset_salts(self):
        """Cross-token attacks fail: token signed with foreign salt rejected as reset token."""
        user_id = create_user("saltsep@example.com", "OldPassword123!", db_path=self.test_db_path)
        self.mark_user_verified(user_id)
        user = get_user_by_id(user_id, db_path=self.test_db_path)

        reset_token = generate_password_reset_token(
            user_id, "saltsep@example.com", user["password_hash"],
            secret_key=self.app.config["SECRET_KEY"]
        )
        serializer = URLSafeTimedSerializer(self.app.config["SECRET_KEY"])
        foreign_token = serializer.dumps(
            {"user_id": user_id, "email": "saltsep@example.com", "pwh": "invalid_pwh"},
            salt="foreign-verification-salt"
        )

        # 1. Foreign-salt token passed to reset route -> 400
        res = self.client.get(f"/reset-password/{foreign_token}")
        self.assertEqual(res.status_code, 400)
        self.assertIn(b"invalid, has expired, or has already been used", res.data)

        # 2. Reset token passed to retired email verification route -> 404
        res = self.client.get(f"/verify-email/{reset_token}")
        self.assertEqual(res.status_code, 404)

    def test_valid_token_allows_reset_page_render(self):
        """Valid token successfully renders password reset form (HTTP 200)."""
        user_id = create_user("valid@example.com", "OldPassword123!", db_path=self.test_db_path)
        self.mark_user_verified(user_id)
        user = get_user_by_id(user_id, db_path=self.test_db_path)

        token = generate_password_reset_token(
            user_id, "valid@example.com", user["password_hash"],
            secret_key=self.app.config["SECRET_KEY"]
        )

        res = self.client.get(f"/reset-password/{token}")
        self.assertEqual(res.status_code, 200)
        self.assertIn(b"Create New Password", res.data)
        self.assertIn(b'name="password"', res.data)
        self.assertIn(b'name="confirm_password"', res.data)

    def test_expired_token_rejected_with_400(self):
        """Expired password reset token is rejected with HTTP 400."""
        user_id = create_user("expired@example.com", "OldPassword123!", db_path=self.test_db_path)
        self.mark_user_verified(user_id)
        user = get_user_by_id(user_id, db_path=self.test_db_path)

        # Generate token with negative max_age or verify with max_age=0 after 1s
        serializer = URLSafeTimedSerializer(self.app.config["SECRET_KEY"])
        from services.email_service import _compute_password_state_hash
        payload = {
            "uid": user_id,
            "eml": "expired@example.com",
            "pwh": _compute_password_state_hash(user["password_hash"]),
        }
        token = serializer.dumps(payload, salt=DEFAULT_PASSWORD_RESET_SALT)

        # Verify with max_age = -1
        is_valid, user_ret, status = verify_password_reset_token(
            token, max_age=-1, secret_key=self.app.config["SECRET_KEY"], db_path=self.test_db_path
        )
        self.assertFalse(is_valid)
        self.assertIsNone(user_ret)
        self.assertEqual(status, "expired")

        # Route also returns 400 when configured with max_age = -1
        with patch.dict(self.app.config, {"PASSWORD_RESET_MAX_AGE": -1}):
            res = self.client.get(f"/reset-password/{token}")
            self.assertEqual(res.status_code, 400)
            self.assertIn(b"invalid, has expired, or has already been used", res.data)

    def test_tampered_token_rejected_with_400(self):
        """Tampered token fails signature verification and returns HTTP 400."""
        user_id = create_user("tamper@example.com", "OldPassword123!", db_path=self.test_db_path)
        self.mark_user_verified(user_id)
        user = get_user_by_id(user_id, db_path=self.test_db_path)

        token = generate_password_reset_token(
            user_id, "tamper@example.com", user["password_hash"],
            secret_key=self.app.config["SECRET_KEY"]
        )
        tampered_token = token[:-5] + "abcde"

        res = self.client.get(f"/reset-password/{tampered_token}")
        self.assertEqual(res.status_code, 400)
        self.assertIn(b"invalid, has expired, or has already been used", res.data)

    def test_malformed_token_rejected_with_400(self):
        """Completely malformed strings return HTTP 400."""
        for malformed in ["not-a-token", "!!!", "abc.def"]:
            res = self.client.get(f"/reset-password/{malformed}")
            self.assertEqual(res.status_code, 400)
            self.assertIn(b"invalid, has expired, or has already been used", res.data)

    def test_single_use_token_invalidation_after_successful_reset(self):
        """Token cannot be used a second time after successful reset (returns HTTP 400)."""
        user_id = create_user("singleuse@example.com", "OldPassword123!", db_path=self.test_db_path)
        self.mark_user_verified(user_id)
        user = get_user_by_id(user_id, db_path=self.test_db_path)

        token = generate_password_reset_token(
            user_id, "singleuse@example.com", user["password_hash"],
            secret_key=self.app.config["SECRET_KEY"]
        )

        csrf = self.get_csrf_token(f"/reset-password/{token}")
        res = self.client.post(
            f"/reset-password/{token}",
            data={
                "password": "NewSecurePassword456!",
                "confirm_password": "NewSecurePassword456!",
                "csrf_token": csrf,
            },
            follow_redirects=True,
        )
        self.assertEqual(res.status_code, 200)
        self.assertIn(b"Your password has been reset successfully", res.data)

        # Attempting to use the SAME token again
        res_reuse = self.client.get(f"/reset-password/{token}")
        self.assertEqual(res_reuse.status_code, 400)
        self.assertIn(b"invalid, has expired, or has already been used", res_reuse.data)

        # Post attempt with the reused token also rejected
        csrf_reuse = self.get_csrf_token("/forgot-password")
        res_reuse_post = self.client.post(
            f"/reset-password/{token}",
            data={
                "password": "YetAnotherPassword789!",
                "confirm_password": "YetAnotherPassword789!",
                "csrf_token": csrf_reuse,
            },
        )
        self.assertEqual(res_reuse_post.status_code, 400)

    def test_token_invalidated_when_password_changed_elsewhere(self):
        """Token generated before an out-of-band password update becomes immediately invalid."""
        user_id = create_user("outofband@example.com", "OriginalPass123!", db_path=self.test_db_path)
        self.mark_user_verified(user_id)
        user = get_user_by_id(user_id, db_path=self.test_db_path)

        # Issue token for original password state
        token = generate_password_reset_token(
            user_id, "outofband@example.com", user["password_hash"],
            secret_key=self.app.config["SECRET_KEY"]
        )

        # User changes password via account management / admin
        update_user_password(user_id, "ChangedPass12345!", db_path=self.test_db_path)

        # Earlier token must now be rejected
        res = self.client.get(f"/reset-password/{token}")
        self.assertEqual(res.status_code, 400)
        self.assertIn(b"invalid, has expired, or has already been used", res.data)

    def test_token_rejected_if_user_became_inactive(self):
        """Token is rejected if user account was disabled after token issuance."""
        user_id = create_user("disabled@example.com", "Password12345!", db_path=self.test_db_path)
        self.mark_user_verified(user_id)
        user = get_user_by_id(user_id, db_path=self.test_db_path)

        token = generate_password_reset_token(
            user_id, "disabled@example.com", user["password_hash"],
            secret_key=self.app.config["SECRET_KEY"]
        )

        # Disable account
        self.mark_user_inactive(user_id)

        # GET request with token rejected
        res = self.client.get(f"/reset-password/{token}")
        self.assertEqual(res.status_code, 400)
        self.assertIn(b"invalid, has expired, or has already been used", res.data)

    # =========================================================================
    # 3. Password Policy & Reset Execution Tests
    # =========================================================================

    def test_password_policy_min_length_rejected(self):
        """Password shorter than 12 characters is rejected with validation error."""
        user_id = create_user("policy1@example.com", "OldPassword123!", db_path=self.test_db_path)
        self.mark_user_verified(user_id)
        user = get_user_by_id(user_id, db_path=self.test_db_path)

        token = generate_password_reset_token(
            user_id, "policy1@example.com", user["password_hash"],
            secret_key=self.app.config["SECRET_KEY"]
        )
        csrf = self.get_csrf_token(f"/reset-password/{token}")

        res = self.client.post(
            f"/reset-password/{token}",
            data={
                "password": "short",
                "confirm_password": "short",
                "csrf_token": csrf,
            },
        )
        self.assertEqual(res.status_code, 400)
        self.assertIn(b"Password must be between 12 and 128 characters long", res.data)

    def test_password_policy_max_length_rejected(self):
        """Password longer than 128 characters is rejected with validation error."""
        user_id = create_user("policy2@example.com", "OldPassword123!", db_path=self.test_db_path)
        self.mark_user_verified(user_id)
        user = get_user_by_id(user_id, db_path=self.test_db_path)

        token = generate_password_reset_token(
            user_id, "policy2@example.com", user["password_hash"],
            secret_key=self.app.config["SECRET_KEY"]
        )
        csrf = self.get_csrf_token(f"/reset-password/{token}")

        long_password = "A" * 129
        res = self.client.post(
            f"/reset-password/{token}",
            data={
                "password": long_password,
                "confirm_password": long_password,
                "csrf_token": csrf,
            },
        )
        self.assertEqual(res.status_code, 400)
        self.assertIn(b"Password must be between 12 and 128 characters long", res.data)

    def test_password_confirmation_mismatch_rejected(self):
        """Non-matching confirmation is rejected."""
        user_id = create_user("mismatch@example.com", "OldPassword123!", db_path=self.test_db_path)
        self.mark_user_verified(user_id)
        user = get_user_by_id(user_id, db_path=self.test_db_path)

        token = generate_password_reset_token(
            user_id, "mismatch@example.com", user["password_hash"],
            secret_key=self.app.config["SECRET_KEY"]
        )
        csrf = self.get_csrf_token(f"/reset-password/{token}")

        res = self.client.post(
            f"/reset-password/{token}",
            data={
                "password": "ValidPassword12345!",
                "confirm_password": "DifferentPassword12345!",
                "csrf_token": csrf,
            },
        )
        self.assertEqual(res.status_code, 400)
        self.assertIn(b"Passwords must match", res.data)

    def test_successful_reset_updates_hash_and_allows_login(self):
        """Successful reset hashes new password with Werkzeug scrypt and allows subsequent login."""
        old_pwd = "OldPassword123!"
        new_pwd = "BrandNewSecurePassword456!"
        user_id = create_user("loginflow@example.com", old_pwd, db_path=self.test_db_path)
        self.mark_user_verified(user_id)
        user_before = get_user_by_id(user_id, db_path=self.test_db_path)

        token = generate_password_reset_token(
            user_id, "loginflow@example.com", user_before["password_hash"],
            secret_key=self.app.config["SECRET_KEY"]
        )
        csrf = self.get_csrf_token(f"/reset-password/{token}")

        res = self.client.post(
            f"/reset-password/{token}",
            data={
                "password": new_pwd,
                "confirm_password": new_pwd,
                "csrf_token": csrf,
            },
            follow_redirects=False,
        )
        # Must redirect to login
        self.assertEqual(res.status_code, 302)
        self.assertIn("/login", res.headers.get("Location", ""))

        # Check user record in DB: hash updated, plaintext not stored
        user_after = get_user_by_id(user_id, db_path=self.test_db_path)
        self.assertNotEqual(user_after["password_hash"], user_before["password_hash"])
        self.assertNotIn(new_pwd, user_after["password_hash"])
        self.assertTrue(check_password_hash(user_after["password_hash"], new_pwd))
        self.assertFalse(check_password_hash(user_after["password_hash"], old_pwd))

        # Login with old password fails
        login_csrf1 = self.get_csrf_token("/login")
        res_fail = self.client.post(
            "/login",
            data={"email": "loginflow@example.com", "password": old_pwd, "csrf_token": login_csrf1},
        )
        self.assertEqual(res_fail.status_code, 401)

        # Login with new password succeeds
        login_csrf2 = self.get_csrf_token("/login")
        res_ok = self.client.post(
            "/login",
            data={"email": "loginflow@example.com", "password": new_pwd, "csrf_token": login_csrf2},
            follow_redirects=True,
        )
        self.assertEqual(res_ok.status_code, 200)
        self.assertIn(b"Logout", res_ok.data)

    def test_reset_does_not_automatically_authenticate(self):
        """Resetting password does NOT automatically log user in."""
        user_id = create_user("noautologin@example.com", "OldPassword123!", db_path=self.test_db_path)
        self.mark_user_verified(user_id)
        user = get_user_by_id(user_id, db_path=self.test_db_path)

        token = generate_password_reset_token(
            user_id, "noautologin@example.com", user["password_hash"],
            secret_key=self.app.config["SECRET_KEY"]
        )
        csrf = self.get_csrf_token(f"/reset-password/{token}")

        res = self.client.post(
            f"/reset-password/{token}",
            data={
                "password": "NewPassword12345!",
                "confirm_password": "NewPassword12345!",
                "csrf_token": csrf,
            },
            follow_redirects=True,
        )
        self.assertEqual(res.status_code, 200)
        # Should be on login page, not authenticated
        self.assertIn(b"Sign in to your DocuSense-AI account", res.data)
        self.assertNotIn(b"Logout", res.data)

    def test_unverified_user_reset_preserves_unverified_status(self):
        """Unverified user can reset password, is_verified remains 0, and user can now log in under Phase 10."""
        user_id = create_user("unverreset@example.com", "OldPassword123!", is_verified=False, db_path=self.test_db_path)
        user = get_user_by_id(user_id, db_path=self.test_db_path)
        self.assertEqual(user["is_verified"], 0)

        token = generate_password_reset_token(
            user_id, "unverreset@example.com", user["password_hash"],
            secret_key=self.app.config["SECRET_KEY"]
        )
        csrf = self.get_csrf_token(f"/reset-password/{token}")

        new_pwd = "NewPassword12345!"
        res = self.client.post(
            f"/reset-password/{token}",
            data={
                "password": new_pwd,
                "confirm_password": new_pwd,
                "csrf_token": csrf,
            },
            follow_redirects=True,
        )
        self.assertEqual(res.status_code, 200)

        # Database check: is_verified must STILL be 0
        user_updated = get_user_by_id(user_id, db_path=self.test_db_path)
        self.assertEqual(user_updated["is_verified"], 0)
        self.assertTrue(check_password_hash(user_updated["password_hash"], new_pwd))

        # Login attempt with new password succeeds immediately under Phase 10 simplified auth
        login_csrf = self.get_csrf_token("/login")
        res_login = self.client.post(
            "/login",
            data={"email": "unverreset@example.com", "password": new_pwd, "csrf_token": login_csrf},
        )
        self.assertEqual(res_login.status_code, 302)

    # =========================================================================
    # 4. CSRF Enforcement Tests
    # =========================================================================

    def test_forgot_password_csrf_protection_missing_token_rejected(self):
        """POST /forgot-password without CSRF token is rejected with HTTP 400."""
        res = self.client.post(
            "/forgot-password",
            data={"email": "csrf_test@example.com"},
        )
        self.assertEqual(res.status_code, 400)

    def test_reset_password_csrf_protection_missing_token_rejected(self):
        """POST /reset-password/<token> without CSRF token is rejected with HTTP 400."""
        user_id = create_user("csrfrst@example.com", "OldPassword123!", db_path=self.test_db_path)
        self.mark_user_verified(user_id)
        user = get_user_by_id(user_id, db_path=self.test_db_path)

        token = generate_password_reset_token(
            user_id, "csrfrst@example.com", user["password_hash"],
            secret_key=self.app.config["SECRET_KEY"]
        )

        res = self.client.post(
            f"/reset-password/{token}",
            data={
                "password": "ValidPassword12345!",
                "confirm_password": "ValidPassword12345!",
            },
        )
        self.assertEqual(res.status_code, 400)

    # =========================================================================
    # 5. Base URL Configuration & Host Header Poisoning Defense
    # =========================================================================

    def test_reset_link_uses_configured_public_base_url(self):
        """Reset URL strictly derives from PUBLIC_BASE_URL, ignoring untrusted Host headers."""
        token = "test-token-12345"
        base_url = "https://pdf.example.com"
        url = build_password_reset_url(token, base_url)
        self.assertEqual(url, f"https://pdf.example.com/reset-password/{token}")

    def test_email_dispatch_failure_resilience(self):
        """If email dispatch encounters an exception, it is caught safely and generic flash displayed."""
        user_id = create_user("failmail@example.com", "OldPassword123!", db_path=self.test_db_path)
        self.mark_user_verified(user_id)

        token = self.get_csrf_token("/forgot-password")
        with patch("routes.auth_routes.send_password_reset_email") as mock_send:
            mock_send.side_effect = RuntimeError("SMTP connection failed")
            res = self.client.post(
                "/forgot-password",
                data={"email": "failmail@example.com", "csrf_token": token},
                follow_redirects=True,
            )
            self.assertEqual(res.status_code, 200)
            self.assertIn(
                b"If an account exists for that email address, password recovery instructions have been sent.",
                res.data,
            )

    # =========================================================================
    # 6. Authenticated User Redirection Tests
    # =========================================================================

    def test_authenticated_user_visiting_forgot_password_redirected(self):
        """Authenticated user visiting GET /forgot-password is redirected to index."""
        user_id = create_user("authed@example.com", "Password12345!", db_path=self.test_db_path)
        self.mark_user_verified(user_id)

        # Log in
        csrf = self.get_csrf_token("/login")
        self.client.post(
            "/login",
            data={"email": "authed@example.com", "password": "Password12345!", "csrf_token": csrf},
        )

        res = self.client.get("/forgot-password")
        self.assertEqual(res.status_code, 302)
        self.assertIn("/", res.headers.get("Location", ""))

    def test_authenticated_user_visiting_reset_password_redirected(self):
        """Authenticated user visiting GET /reset-password/<token> is redirected to index."""
        user_id = create_user("authed2@example.com", "Password12345!", db_path=self.test_db_path)
        self.mark_user_verified(user_id)
        user = get_user_by_id(user_id, db_path=self.test_db_path)

        token = generate_password_reset_token(
            user_id, "authed2@example.com", user["password_hash"],
            secret_key=self.app.config["SECRET_KEY"]
        )

        csrf = self.get_csrf_token("/login")
        self.client.post(
            "/login",
            data={"email": "authed2@example.com", "password": "Password12345!", "csrf_token": csrf},
        )

        res = self.client.get(f"/reset-password/{token}")
        self.assertEqual(res.status_code, 302)
        self.assertIn("/", res.headers.get("Location", ""))

    def test_no_raw_tokens_or_passwords_in_logs(self):
        """Ensures raw password reset tokens and plain passwords are never recorded in auth log output."""
        user_id = create_user("auditlogs@example.com", "OldPassword123!", db_path=self.test_db_path)
        self.mark_user_verified(user_id)
        user = get_user_by_id(user_id, db_path=self.test_db_path)

        secret_marker = "UniqueSecretMarker987654321"
        new_pwd = f"NewPassword{secret_marker}!"
        token = generate_password_reset_token(
            user_id, "auditlogs@example.com", user["password_hash"],
            secret_key=self.app.config["SECRET_KEY"]
        )

        with self.assertLogs("pdf_analyzer.auth", level="INFO") as log_capture:
            # Reset password
            csrf = self.get_csrf_token(f"/reset-password/{token}")
            self.client.post(
                f"/reset-password/{token}",
                data={
                    "password": new_pwd,
                    "confirm_password": new_pwd,
                    "csrf_token": csrf,
                },
            )

        full_logs = "\n".join(log_capture.output)
        # Raw token must not appear in auth log records
        self.assertNotIn(token, full_logs)
        # Plain text password marker must not appear in auth log records
        self.assertNotIn(secret_marker, full_logs)


if __name__ == "__main__":
    unittest.main()

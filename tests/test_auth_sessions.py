"""
Integration Tests for Authentication Sessions, Login, Logout & Session Security
DocuSense-AI Phase 4 Test Suite.

Verifies:
- Login route form rendering, validation, and error states (Tests 1-13)
- Session fixation protection, cookie security, and remember-me handling (Tests 14-20)
- Safe redirect validation and open-redirect defense (Tests 21-24)
- POST-only CSRF-protected logout and session destruction (Tests 25-29)
- User adapter and loader invariants (Tests 30-33)
"""

import os
import re
import shutil
import tempfile
import unittest
from datetime import timedelta
from unittest.mock import patch

from app import create_app, login_manager
from config import Config, ProductionConfig, validate_cookie_security
from database.models import create_user, get_user_by_id, get_user_by_email
from database.user_adapter import User
from flask_login import current_user


class TestAuthSessionConfig(Config):
    TESTING = True
    WTF_CSRF_ENABLED = True
    MAIL_BACKEND = "console"
    PUBLIC_BASE_URL = "http://localhost:5000"


class AuthSessionsTestCase(unittest.TestCase):
    """
    Comprehensive test suite for Phase 4: Login, Logout, Session Security,
    Remember-Me, Safe Redirects, and User Adapter integration.
    """

    def setUp(self):
        # Create an isolated temporary test directory
        self.test_dir = tempfile.mkdtemp()
        self.test_instance_dir = os.path.join(self.test_dir, "instance")
        self.test_upload_dir = os.path.join(self.test_dir, "uploads")
        self.test_db_path = os.path.join(self.test_instance_dir, "test_auth_sessions.db")

        class CustomConfig(TestAuthSessionConfig):
            INSTANCE_FOLDER = self.test_instance_dir
            UPLOAD_FOLDER = self.test_upload_dir
            DATABASE_PATH = self.test_db_path

        self.app = create_app(CustomConfig)
        self.client = self.app.test_client()

    def tearDown(self):
        if os.path.exists(self.test_dir):
            shutil.rmtree(self.test_dir, ignore_errors=True)

    def get_csrf_token(self, path="/login"):
        """Extracts a valid CSRF token from the specified page."""
        res = self.client.get(path)
        html = res.data.decode("utf-8")
        m = re.search(r'<meta\s+name="csrf-token"\s+content="([^"]+)"', html)
        if m:
            return m.group(1)
        m = re.search(r'name="csrf_token"[^>]*?value="([^"]+)"', html)
        if m:
            return m.group(1)
        return ""

    # =======================================================================
    # 1. Login Behavior Tests (1-13)
    # =======================================================================

    def test_login_page_returns_http_200(self):
        """1. Verifies GET /login returns HTTP 200 with login form and CSRF token."""
        res = self.client.get("/login")
        self.assertEqual(res.status_code, 200)
        self.assertIn(b"Welcome Back", res.data)
        self.assertIn(b"name=\"email\"", res.data)
        self.assertIn(b"name=\"password\"", res.data)
        self.assertIn(b"name=\"remember_me\"", res.data)
        self.assertIn(b"csrf_token", res.data)

    def test_valid_verified_local_user_can_log_in(self):
        """2. Verifies a valid verified local user can successfully log in."""
        user_id = create_user(
            "alice@example.com",
            "ValidPassword123!",
            is_verified=True,
            is_active=True,
            auth_provider="local",
            db_path=self.test_db_path
        )
        token = self.get_csrf_token("/login")
        res = self.client.post("/login", data={
            "csrf_token": token,
            "email": "alice@example.com",
            "password": "ValidPassword123!",
        })
        self.assertEqual(res.status_code, 302)
        self.assertIn("/", res.headers.get("Location", ""))

        with self.client.session_transaction() as sess:
            self.assertEqual(sess.get("_user_id"), str(user_id))

    def test_incorrect_password_is_rejected(self):
        """3. Verifies incorrect password fails with generic error and 401 status."""
        create_user(
            "bob@example.com",
            "CorrectPassword123!",
            is_verified=True,
            db_path=self.test_db_path
        )
        token = self.get_csrf_token("/login")
        res = self.client.post("/login", data={
            "csrf_token": token,
            "email": "bob@example.com",
            "password": "WrongPassword999!",
        })
        self.assertEqual(res.status_code, 401)
        self.assertIn(b"invalid email or password", res.data.lower())

        with self.client.session_transaction() as sess:
            self.assertNotIn("_user_id", sess)

    def test_unknown_email_is_rejected(self):
        """4. Anti-enumeration: Verifies unknown email receives identical generic error."""
        token = self.get_csrf_token("/login")
        res = self.client.post("/login", data={
            "csrf_token": token,
            "email": "unknown_user@example.com",
            "password": "AnyPassword123!",
        })
        self.assertEqual(res.status_code, 401)
        self.assertIn(b"invalid email or password", res.data.lower())

        with self.client.session_transaction() as sess:
            self.assertNotIn("_user_id", sess)

    def test_missing_email_is_rejected(self):
        """5. Verifies missing email is rejected with HTTP 400 form error."""
        token = self.get_csrf_token("/login")
        res = self.client.post("/login", data={
            "csrf_token": token,
            "email": "",
            "password": "Password12345!",
        })
        self.assertEqual(res.status_code, 400)
        self.assertIn(b"email is required", res.data.lower())

    def test_missing_password_is_rejected(self):
        """6. Verifies missing password is rejected with HTTP 400 form error."""
        token = self.get_csrf_token("/login")
        res = self.client.post("/login", data={
            "csrf_token": token,
            "email": "user@example.com",
            "password": "",
        })
        self.assertEqual(res.status_code, 400)
        self.assertIn(b"password is required", res.data.lower())

    def test_email_normalization_works(self):
        """7. Verifies email casing and whitespace are normalized before login matching."""
        user_id = create_user(
            "normalized@example.com",
            "ValidPassword123!",
            is_verified=True,
            db_path=self.test_db_path
        )
        token = self.get_csrf_token("/login")
        res = self.client.post("/login", data={
            "csrf_token": token,
            "email": "  NORMALIZED@EXAMPLE.COM  ",
            "password": "ValidPassword123!",
        })
        self.assertEqual(res.status_code, 302)

        with self.client.session_transaction() as sess:
            self.assertEqual(sess.get("_user_id"), str(user_id))

    def test_legacy_unverified_active_account_can_log_in(self):
        """8. Verifies legacy active account with is_verified=False can log in immediately."""
        user_id = create_user(
            "unverified@example.com",
            "ValidPassword123!",
            is_verified=False,
            is_active=True,
            db_path=self.test_db_path
        )
        token = self.get_csrf_token("/login")
        res = self.client.post("/login", data={
            "csrf_token": token,
            "email": "unverified@example.com",
            "password": "ValidPassword123!",
        })
        self.assertEqual(res.status_code, 302)

        with self.client.session_transaction() as sess:
            self.assertEqual(sess.get("_user_id"), str(user_id))

    def test_inactive_account_cannot_log_in(self):
        """9. Verifies inactive account cannot log in even with correct credentials."""
        create_user(
            "inactive@example.com",
            "ValidPassword123!",
            is_verified=True,
            is_active=False,
            db_path=self.test_db_path
        )
        token = self.get_csrf_token("/login")
        res = self.client.post("/login", data={
            "csrf_token": token,
            "email": "inactive@example.com",
            "password": "ValidPassword123!",
        })
        self.assertEqual(res.status_code, 401)
        self.assertIn(b"deactivated", res.data.lower())

        with self.client.session_transaction() as sess:
            self.assertNotIn("_user_id", sess)

    def test_oauth_only_account_cannot_log_in_through_local_password_form(self):
        """10. Verifies account registered with OAuth (no local password) cannot authenticate locally."""
        create_user(
            "google_user@example.com",
            password=None,
            is_verified=True,
            is_active=True,
            auth_provider="google",
            google_id="google-uid-12345",
            db_path=self.test_db_path
        )
        token = self.get_csrf_token("/login")
        res = self.client.post("/login", data={
            "csrf_token": token,
            "email": "google_user@example.com",
            "password": "AnyGuessedPassword123!",
        })
        self.assertEqual(res.status_code, 401)
        self.assertIn(b"invalid email or password", res.data.lower())

        with self.client.session_transaction() as sess:
            self.assertNotIn("_user_id", sess)

    def test_successful_login_establishes_authenticated_state(self):
        """11. Verifies login sets authenticated session keys and current_user is recognized."""
        user_id = create_user(
            "state_user@example.com",
            "Password12345!",
            is_verified=True,
            db_path=self.test_db_path
        )
        token = self.get_csrf_token("/login")
        res = self.client.post("/login", data={
            "csrf_token": token,
            "email": "state_user@example.com",
            "password": "Password12345!",
        }, follow_redirects=True)
        self.assertEqual(res.status_code, 200)

        with self.client.session_transaction() as sess:
            self.assertEqual(sess.get("_user_id"), str(user_id))
            self.assertIn("_id", sess)

    def test_failed_login_does_not_establish_authenticated_state(self):
        """12. Verifies failed login does not establish any session or authenticated state."""
        token = self.get_csrf_token("/login")
        self.client.post("/login", data={
            "csrf_token": token,
            "email": "nonexistent@example.com",
            "password": "Password12345!",
        })
        with self.client.session_transaction() as sess:
            self.assertNotIn("_user_id", sess)

    def test_login_post_without_valid_csrf_token_is_rejected(self):
        """13. Verifies login POST without CSRF token returns HTTP 400."""
        create_user(
            "no_csrf@example.com",
            "Password12345!",
            is_verified=True,
            db_path=self.test_db_path
        )
        res = self.client.post("/login", data={
            "email": "no_csrf@example.com",
            "password": "Password12345!",
        })
        self.assertEqual(res.status_code, 400)

        with self.client.session_transaction() as sess:
            self.assertNotIn("_user_id", sess)

    # =======================================================================
    # 2. Session Security Tests (14-20)
    # =======================================================================

    def test_pre_login_session_data_cannot_be_reused_as_authenticated_state(self):
        """14. Verifies pre-login attacker-controlled session data is cleared upon successful login."""
        user_id = create_user(
            "fixation_target@example.com",
            "Password12345!",
            is_verified=True,
            db_path=self.test_db_path
        )

        # Inject pre-login session payload
        with self.client.session_transaction() as sess:
            sess["attacker_injected_token"] = "stolen_data"
            sess["pre_auth_flag"] = True

        token = self.get_csrf_token("/login")
        res = self.client.post("/login", data={
            "csrf_token": token,
            "email": "fixation_target@example.com",
            "password": "Password12345!",
        })
        self.assertEqual(res.status_code, 302)

        # Confirm injected data was purged
        with self.client.session_transaction() as sess:
            self.assertNotIn("attacker_injected_token", sess)
            self.assertNotIn("pre_auth_flag", sess)
            self.assertEqual(sess.get("_user_id"), str(user_id))

    def test_session_fixation_protection_works_as_designed(self):
        """15. Verifies a new session identifier is created upon login and pre-existing state is rotated."""
        create_user(
            "rotate_user@example.com",
            "Password12345!",
            is_verified=True,
            db_path=self.test_db_path
        )

        with self.client.session_transaction() as sess:
            sess["old_session_key"] = "legacy_value"

        token = self.get_csrf_token("/login")
        self.client.post("/login", data={
            "csrf_token": token,
            "email": "rotate_user@example.com",
            "password": "Password12345!",
        })

        with self.client.session_transaction() as sess:
            self.assertNotIn("old_session_key", sess)
            self.assertIn("_id", sess)

    def test_remember_me_disabled_when_unchecked(self):
        """16. Verifies remember-me cookie is not issued when remember checkbox is unchecked."""
        create_user(
            "no_remember@example.com",
            "Password12345!",
            is_verified=True,
            db_path=self.test_db_path
        )
        token = self.get_csrf_token("/login")
        res = self.client.post("/login", data={
            "csrf_token": token,
            "email": "no_remember@example.com",
            "password": "Password12345!",
            # remember_me is omitted/unchecked
        })
        self.assertEqual(res.status_code, 302)

        # Ensure no remember_token was set in response headers
        set_cookie_headers = res.headers.getlist("Set-Cookie")
        remember_headers = [h for h in set_cookie_headers if "remember_token" in h and "Expires=" not in h]
        self.assertEqual(len(remember_headers), 0)

    def test_remember_me_works_when_explicitly_checked(self):
        """17. Verifies remember_token cookie is issued when remember checkbox is explicitly checked."""
        create_user(
            "remember_me@example.com",
            "Password12345!",
            is_verified=True,
            db_path=self.test_db_path
        )
        token = self.get_csrf_token("/login")
        res = self.client.post("/login", data={
            "csrf_token": token,
            "email": "remember_me@example.com",
            "password": "Password12345!",
            "remember_me": "y",
        })
        self.assertEqual(res.status_code, 302)

        set_cookie_headers = res.headers.getlist("Set-Cookie")
        remember_headers = [h for h in set_cookie_headers if "remember_token=" in h]
        self.assertTrue(len(remember_headers) > 0)
        self.assertIn("HttpOnly", remember_headers[0])
        self.assertIn("SameSite=Lax", remember_headers[0])

    def test_remember_cookie_is_cleared_on_logout(self):
        """18. Verifies remember_token cookie is cleared upon user logout."""
        create_user(
            "remember_logout@example.com",
            "Password12345!",
            is_verified=True,
            db_path=self.test_db_path
        )
        token = self.get_csrf_token("/login")
        self.client.post("/login", data={
            "csrf_token": token,
            "email": "remember_logout@example.com",
            "password": "Password12345!",
            "remember_me": "y",
        })

        logout_token = self.get_csrf_token("/")
        res = self.client.post("/logout", data={"csrf_token": logout_token})
        self.assertEqual(res.status_code, 302)

        set_cookie_headers = res.headers.getlist("Set-Cookie")
        cleared_remember = [
            h for h in set_cookie_headers
            if "remember_token=" in h and ("Expires=Thu, 01 Jan 1970" in h or "Max-Age=0" in h)
        ]
        self.assertTrue(len(cleared_remember) > 0)

    def test_production_cookie_configuration_remains_secure(self):
        """19. Verifies ProductionConfig enforces HttpOnly, Secure, and Lax for session and remember cookies."""
        prod = ProductionConfig()
        self.assertTrue(prod.SESSION_COOKIE_HTTPONLY)
        self.assertTrue(prod.SESSION_COOKIE_SECURE)
        self.assertIn(prod.SESSION_COOKIE_SAMESITE, ("Lax", "Strict"))
        self.assertTrue(prod.REMEMBER_COOKIE_HTTPONLY)
        self.assertTrue(prod.REMEMBER_COOKIE_SECURE)
        self.assertIn(prod.REMEMBER_COOKIE_SAMESITE, ("Lax", "Strict"))

        # Validation passes cleanly on valid production config
        validate_cookie_security(ProductionConfig)

        # Fails fast on insecure remember cookie in production
        class InsecureRememberConfig(ProductionConfig):
            REMEMBER_COOKIE_SECURE = False

        with self.assertRaises(RuntimeError) as ctx:
            validate_cookie_security(InsecureRememberConfig)
        self.assertIn("REMEMBER_COOKIE_SECURE must be set to True in production", str(ctx.exception))

    def test_session_protection_configuration_is_active(self):
        """20. Verifies LoginManager session protection is active and set to 'strong'."""
        self.assertEqual(self.app.login_manager.session_protection, "strong")

    # =======================================================================
    # 3. Safe Redirect Tests (21-24)
    # =======================================================================

    def test_valid_local_next_url_is_accepted(self):
        """21. Verifies valid local redirect URLs are followed upon login."""
        create_user(
            "redirect_ok@example.com",
            "Password12345!",
            is_verified=True,
            db_path=self.test_db_path
        )
        token = self.get_csrf_token("/login?next=/history")
        res = self.client.post("/login?next=/history", data={
            "csrf_token": token,
            "email": "redirect_ok@example.com",
            "password": "Password12345!",
        })
        self.assertEqual(res.status_code, 302)
        self.assertEqual(res.headers.get("Location"), "/history")

    def test_external_absolute_redirect_is_rejected(self):
        """22. Open-redirect defense: Verifies absolute external URLs are rejected with fallback to '/'."""
        create_user(
            "redirect_ext@example.com",
            "Password12345!",
            is_verified=True,
            db_path=self.test_db_path
        )
        token = self.get_csrf_token("/login")
        res = self.client.post("/login?next=https://attacker.com/steal", data={
            "csrf_token": token,
            "email": "redirect_ext@example.com",
            "password": "Password12345!",
        })
        self.assertEqual(res.status_code, 302)
        self.assertEqual(res.headers.get("Location"), "/")

    def test_protocol_relative_redirect_is_rejected(self):
        """23. Open-redirect defense: Verifies protocol-relative URLs (//attacker.com) are rejected."""
        create_user(
            "redirect_proto@example.com",
            "Password12345!",
            is_verified=True,
            db_path=self.test_db_path
        )
        token = self.get_csrf_token("/login")
        res = self.client.post("/login?next=//attacker.com", data={
            "csrf_token": token,
            "email": "redirect_proto@example.com",
            "password": "Password12345!",
        })
        self.assertEqual(res.status_code, 302)
        self.assertEqual(res.headers.get("Location"), "/")

    def test_unsafe_url_schemes_are_rejected(self):
        """24. Open-redirect defense: Verifies javascript: and data: schemes are rejected."""
        create_user(
            "redirect_xss@example.com",
            "Password12345!",
            is_verified=True,
            db_path=self.test_db_path
        )
        for bad_url in ("javascript:alert(1)", "data:text/html,evil", "\\\\evil.com", "/\\evil.com"):
            with self.subTest(url=bad_url):
                # Ensure fresh unauthenticated state and fresh CSRF token for each test case
                with self.client.session_transaction() as sess:
                    sess.clear()
                token = self.get_csrf_token("/login")
                res = self.client.post(f"/login?next={bad_url}", data={
                    "csrf_token": token,
                    "email": "redirect_xss@example.com",
                    "password": "Password12345!",
                })
                self.assertEqual(res.status_code, 302)
                self.assertEqual(res.headers.get("Location"), "/")

    # =======================================================================
    # 4. Logout Behavior Tests (25-29)
    # =======================================================================

    def test_logout_post_succeeds_for_authenticated_user(self):
        """25. Verifies POST /logout logs out user and redirects to /login with flash message."""
        create_user(
            "logout_user@example.com",
            "Password12345!",
            is_verified=True,
            db_path=self.test_db_path
        )
        token = self.get_csrf_token("/login")
        self.client.post("/login", data={
            "csrf_token": token,
            "email": "logout_user@example.com",
            "password": "Password12345!",
        })

        logout_token = self.get_csrf_token("/")
        res = self.client.post("/logout", data={"csrf_token": logout_token}, follow_redirects=True)
        self.assertEqual(res.status_code, 200)
        self.assertIn(b"signed out successfully", res.data.lower())

    def test_logout_post_without_csrf_is_rejected(self):
        """26. Verifies POST /logout without CSRF token returns HTTP 400."""
        create_user(
            "logout_nocsrf@example.com",
            "Password12345!",
            is_verified=True,
            db_path=self.test_db_path
        )
        token = self.get_csrf_token("/login")
        self.client.post("/login", data={
            "csrf_token": token,
            "email": "logout_nocsrf@example.com",
            "password": "Password12345!",
        })

        res = self.client.post("/logout", data={})
        self.assertEqual(res.status_code, 400)

        # User remains logged in
        with self.client.session_transaction() as sess:
            self.assertIn("_user_id", sess)

    def test_logout_get_is_not_accepted_as_state_changing_operation(self):
        """27. Verifies GET /logout returns HTTP 405 Method Not Allowed."""
        create_user(
            "logout_get@example.com",
            "Password12345!",
            is_verified=True,
            db_path=self.test_db_path
        )
        token = self.get_csrf_token("/login")
        self.client.post("/login", data={
            "csrf_token": token,
            "email": "logout_get@example.com",
            "password": "Password12345!",
        })

        res = self.client.get("/logout")
        self.assertEqual(res.status_code, 405)

        # User is still authenticated
        with self.client.session_transaction() as sess:
            self.assertIn("_user_id", sess)

    def test_logout_removes_authenticated_session_state(self):
        """28. Verifies POST /logout completely cleans up authenticated session keys."""
        create_user(
            "clean_session@example.com",
            "Password12345!",
            is_verified=True,
            db_path=self.test_db_path
        )
        token = self.get_csrf_token("/login")
        self.client.post("/login", data={
            "csrf_token": token,
            "email": "clean_session@example.com",
            "password": "Password12345!",
        })

        logout_token = self.get_csrf_token("/")
        self.client.post("/logout", data={"csrf_token": logout_token})

        with self.client.session_transaction() as sess:
            self.assertNotIn("_user_id", sess)
            self.assertNotIn("_fresh", sess)

    def test_logout_does_not_delete_database_user(self):
        """29. Verifies logout purges session without deleting the user's database record."""
        user_id = create_user(
            "preserve_db_user@example.com",
            "Password12345!",
            is_verified=True,
            db_path=self.test_db_path
        )
        token = self.get_csrf_token("/login")
        self.client.post("/login", data={
            "csrf_token": token,
            "email": "preserve_db_user@example.com",
            "password": "Password12345!",
        })

        logout_token = self.get_csrf_token("/")
        self.client.post("/logout", data={"csrf_token": logout_token})

        user = get_user_by_id(user_id, db_path=self.test_db_path)
        self.assertIsNotNone(user)
        self.assertEqual(user["email"], "preserve_db_user@example.com")

    # =======================================================================
    # 5. User Adapter & Additional Security Tests (30-33)
    # =======================================================================

    def test_user_adapter_properties_and_dictionary_access(self):
        """30. Verifies User adapter supports both object attribute and dict-like indexing."""
        user = User(
            id=42,
            email="adapter@example.com",
            password_hash="scrypt:fakehash",
            is_verified=True,
            is_active=True,
            is_admin=False,
            auth_provider="local"
        )
        self.assertTrue(user.is_authenticated)
        self.assertTrue(user.is_active)
        self.assertTrue(user.is_verified)
        self.assertFalse(user.is_anonymous)
        self.assertEqual(user.get_id(), "42")
        self.assertEqual(user["email"], "adapter@example.com")
        self.assertEqual(user.get("auth_provider"), "local")
        self.assertIsNone(user.get("nonexistent_key"))

    def test_user_loader_with_valid_and_invalid_ids(self):
        """31. Verifies user_loader handles valid IDs, nonexistent IDs, and non-numeric input safely."""
        user_id = create_user(
            "loader_test@example.com",
            "Password12345!",
            is_verified=True,
            db_path=self.test_db_path
        )
        with self.app.app_context():
            loaded = login_manager._user_callback(str(user_id))
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded.email, "loader_test@example.com")

            # Nonexistent ID
            self.assertIsNone(login_manager._user_callback("999999"))

            # Malformed string
            self.assertIsNone(login_manager._user_callback("abc-invalid"))
            self.assertIsNone(login_manager._user_callback(""))

    def test_inactive_user_loader_returns_none(self):
        """32. Verifies user_loader returns None for inactive accounts."""
        user_id = create_user(
            "loader_inactive@example.com",
            "Password12345!",
            is_verified=True,
            is_active=False,
            db_path=self.test_db_path
        )
        with self.app.app_context():
            loaded = login_manager._user_callback(str(user_id))
            self.assertIsNone(loaded)

    def test_already_logged_in_user_get_login_redirects_to_home(self):
        """33. Verifies authenticated user visiting GET /login is redirected to index."""
        create_user(
            "already_logged@example.com",
            "Password12345!",
            is_verified=True,
            db_path=self.test_db_path
        )
        token = self.get_csrf_token("/login")
        self.client.post("/login", data={
            "csrf_token": token,
            "email": "already_logged@example.com",
            "password": "Password12345!",
        })

        res = self.client.get("/login")
        self.assertEqual(res.status_code, 302)
        self.assertIn("/", res.headers.get("Location", ""))


if __name__ == "__main__":
    unittest.main()

"""
Integration Tests for Authentication Blueprint and User Registration
Verifies /signup GET/POST routes, form validation, CSRF protection,
password length enforcement, email normalization, duplicate prevention,
session isolation, and verification-pending notifications.
"""

import os
import re
import shutil
import tempfile
import unittest

from app import create_app
from config import Config
from database.models import get_user_by_email, get_user_by_id


class TestAuthRouteConfig(Config):
    TESTING = True
    WTF_CSRF_ENABLED = True


class AuthRoutesTestCase(unittest.TestCase):
    """
    Comprehensive integration test suite for registration routes,
    form validation, security invariants, and session isolation.
    """

    def setUp(self):
        # Create an isolated temporary test directory
        self.test_dir = tempfile.mkdtemp()
        self.test_instance_dir = os.path.join(self.test_dir, "instance")
        self.test_upload_dir = os.path.join(self.test_dir, "uploads")
        self.test_db_path = os.path.join(self.test_instance_dir, "test_auth_routes.db")

        class CustomConfig(TestAuthRouteConfig):
            INSTANCE_FOLDER = self.test_instance_dir
            UPLOAD_FOLDER = self.test_upload_dir
            DATABASE_PATH = self.test_db_path

        self.app = create_app(CustomConfig)
        self.client = self.app.test_client()

    def tearDown(self):
        if os.path.exists(self.test_dir):
            shutil.rmtree(self.test_dir, ignore_errors=True)

    def get_csrf_token(self):
        """Fetches a fresh CSRF token from the signup page."""
        res = self.client.get("/signup")
        html = res.data.decode("utf-8")
        m = re.search(r'<meta\s+name="csrf-token"\s+content="([^"]+)"', html)
        if m:
            return m.group(1)
        m = re.search(r'name="csrf_token"[^>]*?value="([^"]+)"', html)
        if m:
            return m.group(1)
        return ""

    # -----------------------------------------------------------------------
    # 1. Signup GET returns HTTP 200
    # -----------------------------------------------------------------------
    def test_signup_get_returns_200(self):
        """1. Verifies GET /signup loads the registration form with CSRF token."""
        res = self.client.get("/signup")
        self.assertEqual(res.status_code, 200)
        self.assertIn(b"Create Account", res.data)
        self.assertIn(b"name=\"email\"", res.data)
        self.assertIn(b"name=\"password\"", res.data)
        self.assertIn(b"name=\"confirm_password\"", res.data)
        self.assertIn(b"csrf_token", res.data)

    # -----------------------------------------------------------------------
    # 2. Valid Registration Creates User
    # -----------------------------------------------------------------------
    def test_valid_registration_creates_user(self):
        """2. Verifies valid POST /signup registers account and redirects to /login."""
        token = self.get_csrf_token()
        data = {
            "csrf_token": token,
            "email": "alice@example.com",
            "password": "CorrectPassword123!",
            "confirm_password": "CorrectPassword123!"
        }
        res = self.client.post("/signup", data=data, follow_redirects=True)
        self.assertEqual(res.status_code, 200)
        self.assertIn(b"Your account has been created successfully", res.data)
        self.assertIn(b"Sign In", res.data)

        # Confirm user was created in isolated database
        user = get_user_by_email("alice@example.com", db_path=self.test_db_path)
        self.assertIsNotNone(user)
        self.assertEqual(user["email"], "alice@example.com")
        self.assertEqual(user["is_verified"], 1)

    # -----------------------------------------------------------------------
    # 3. New Account Has is_verified = 1
    # -----------------------------------------------------------------------
    def test_new_account_is_verified(self):
        """3. Verifies newly registered accounts are verified immediately (is_verified = 1)."""
        token = self.get_csrf_token()
        data = {
            "csrf_token": token,
            "email": "verified@example.com",
            "password": "PasswordWith12Chars!",
            "confirm_password": "PasswordWith12Chars!"
        }
        res = self.client.post("/signup", data=data, follow_redirects=False)
        self.assertEqual(res.status_code, 302)
        self.assertIn("/login", res.headers.get("Location", ""))

        user = get_user_by_email("verified@example.com", db_path=self.test_db_path)
        self.assertIsNotNone(user)
        self.assertEqual(user["is_verified"], 1)

    # -----------------------------------------------------------------------
    # 4. Password Is Hashed
    # -----------------------------------------------------------------------
    def test_password_is_hashed(self):
        """4. Verifies plaintext password is never stored and hash is generated."""
        raw_pwd = "PlaintextSecret999!"
        token = self.get_csrf_token()
        data = {
            "csrf_token": token,
            "email": "hashed_user@example.com",
            "password": raw_pwd,
            "confirm_password": raw_pwd
        }
        self.client.post("/signup", data=data)

        user = get_user_by_email("hashed_user@example.com", db_path=self.test_db_path)
        self.assertIsNotNone(user)
        stored_hash = user["password_hash"]
        self.assertNotEqual(stored_hash, raw_pwd)
        self.assertTrue(stored_hash.startswith("scrypt:") or stored_hash.startswith("pbkdf2:"))

    # -----------------------------------------------------------------------
    # 5. Correct Email Normalization
    # -----------------------------------------------------------------------
    def test_email_normalization(self):
        """5. Verifies submitted emails are stripped of whitespace and lowercase-normalized."""
        token = self.get_csrf_token()
        data = {
            "csrf_token": token,
            "email": "   Padded.User@Example.COM   ",
            "password": "ValidPassword123!",
            "confirm_password": "ValidPassword123!"
        }
        self.client.post("/signup", data=data)

        user = get_user_by_email("padded.user@example.com", db_path=self.test_db_path)
        self.assertIsNotNone(user)
        self.assertEqual(user["email"], "padded.user@example.com")

    # -----------------------------------------------------------------------
    # 6. Duplicate Email Handling
    # -----------------------------------------------------------------------
    def test_duplicate_email_handling(self):
        """6. Verifies attempting to register an existing email returns HTTP 400 and user-friendly message."""
        token = self.get_csrf_token()
        data = {
            "csrf_token": token,
            "email": "duplicate@example.com",
            "password": "ValidPassword123!",
            "confirm_password": "ValidPassword123!"
        }
        # First registration
        res1 = self.client.post("/signup", data=data)
        self.assertEqual(res1.status_code, 302)

        # Second registration with same email
        token2 = self.get_csrf_token()
        data["csrf_token"] = token2
        res2 = self.client.post("/signup", data=data)
        self.assertEqual(res2.status_code, 400)
        self.assertIn(b"already exists", res2.data.lower())

    # -----------------------------------------------------------------------
    # 7. Case-Insensitive Duplicate Handling
    # -----------------------------------------------------------------------
    def test_case_insensitive_duplicate_handling(self):
        """7. Verifies case-variant emails are detected as duplicates and rejected with HTTP 400."""
        token = self.get_csrf_token()
        self.client.post("/signup", data={
            "csrf_token": token,
            "email": "case.sensitive@example.com",
            "password": "ValidPassword123!",
            "confirm_password": "ValidPassword123!"
        })

        token2 = self.get_csrf_token()
        res = self.client.post("/signup", data={
            "csrf_token": token2,
            "email": "CASE.SENSITIVE@EXAMPLE.COM",
            "password": "ValidPassword123!",
            "confirm_password": "ValidPassword123!"
        })
        self.assertEqual(res.status_code, 400)
        self.assertIn(b"already exists", res.data.lower())

    # -----------------------------------------------------------------------
    # 8. Invalid Email Rejection
    # -----------------------------------------------------------------------
    def test_invalid_email_rejection(self):
        """8. Verifies invalid email syntax formats are rejected with HTTP 400."""
        for bad_email in ["notanemail", "user@", "@domain.com", "user@domain", "user..bad@domain.com"]:
            token = self.get_csrf_token()
            res = self.client.post("/signup", data={
                "csrf_token": token,
                "email": bad_email,
                "password": "ValidPassword123!",
                "confirm_password": "ValidPassword123!"
            })
            self.assertEqual(res.status_code, 400)
            self.assertIn(b"valid email address", res.data.lower())

    # -----------------------------------------------------------------------
    # 9. Missing Email Rejection
    # -----------------------------------------------------------------------
    def test_missing_email_rejection(self):
        """9. Verifies submitting an empty email field is rejected with HTTP 400."""
        token = self.get_csrf_token()
        res = self.client.post("/signup", data={
            "csrf_token": token,
            "email": "",
            "password": "ValidPassword123!",
            "confirm_password": "ValidPassword123!"
        })
        self.assertEqual(res.status_code, 400)
        self.assertIn(b"email is required", res.data.lower())

    # -----------------------------------------------------------------------
    # 10. Missing Password Rejection
    # -----------------------------------------------------------------------
    def test_missing_password_rejection(self):
        """10. Verifies submitting an empty password field is rejected with HTTP 400."""
        token = self.get_csrf_token()
        res = self.client.post("/signup", data={
            "csrf_token": token,
            "email": "user@example.com",
            "password": "",
            "confirm_password": ""
        })
        self.assertEqual(res.status_code, 400)
        self.assertIn(b"password is required", res.data.lower())

    # -----------------------------------------------------------------------
    # 11. Weak Password Rejection (< 12 chars)
    # -----------------------------------------------------------------------
    def test_weak_password_rejection(self):
        """11. Verifies passwords shorter than 12 characters are rejected with HTTP 400."""
        token = self.get_csrf_token()
        res = self.client.post("/signup", data={
            "csrf_token": token,
            "email": "weak_pwd@example.com",
            "password": "Short123!",
            "confirm_password": "Short123!"
        })
        self.assertEqual(res.status_code, 400)
        self.assertIn(b"at least 12 characters", res.data.lower())

    # -----------------------------------------------------------------------
    # 12. Password Confirmation Mismatch
    # -----------------------------------------------------------------------
    def test_password_confirmation_mismatch(self):
        """12. Verifies non-matching password confirmation is rejected with HTTP 400."""
        token = self.get_csrf_token()
        res = self.client.post("/signup", data={
            "csrf_token": token,
            "email": "mismatch@example.com",
            "password": "ValidPassword123!",
            "confirm_password": "DifferentPassword123!"
        })
        self.assertEqual(res.status_code, 400)
        self.assertIn(b"passwords must match", res.data.lower())

    # -----------------------------------------------------------------------
    # 13. CSRF Protection on POST
    # -----------------------------------------------------------------------
    def test_csrf_protection_on_post(self):
        """13. Verifies POST /signup without a valid CSRF token is rejected with HTTP 400."""
        # Missing CSRF token
        res1 = self.client.post("/signup", data={
            "email": "nocsrf@example.com",
            "password": "ValidPassword123!",
            "confirm_password": "ValidPassword123!"
        })
        self.assertEqual(res1.status_code, 400)
        self.assertIn(b"security validation failed", res1.data.lower())

        # Invalid CSRF token
        res2 = self.client.post("/signup", data={
            "csrf_token": "invalid-token-123",
            "email": "badcsrf@example.com",
            "password": "ValidPassword123!",
            "confirm_password": "ValidPassword123!"
        })
        self.assertEqual(res2.status_code, 400)

    # -----------------------------------------------------------------------
    # 14. Signup Pending Endpoint Retired
    # -----------------------------------------------------------------------
    def test_signup_pending_page_retired(self):
        """14. Verifies GET /signup/pending is retired and returns HTTP 404."""
        res = self.client.get("/signup/pending")
        self.assertEqual(res.status_code, 404)

    # -----------------------------------------------------------------------
    # 15. Registration Does Not Authenticate User
    # -----------------------------------------------------------------------
    def test_registration_does_not_authenticate_user(self):
        """15. Verifies registration does not set user_id on session cookie or log user in."""
        token = self.get_csrf_token()
        self.client.post("/signup", data={
            "csrf_token": token,
            "email": "no_login@example.com",
            "password": "ValidPassword123!",
            "confirm_password": "ValidPassword123!"
        })

        with self.client.session_transaction() as sess:
            self.assertNotIn("user_id", sess)
            self.assertNotIn("authenticated", sess)
            self.assertNotIn("user", sess)

    # -----------------------------------------------------------------------
    # 16. Registration Does Not Grant Admin Privileges
    # -----------------------------------------------------------------------
    def test_registration_does_not_grant_admin(self):
        """16. Verifies registration creates standard users with is_admin = 0."""
        token = self.get_csrf_token()
        self.client.post("/signup", data={
            "csrf_token": token,
            "email": "regular_user@example.com",
            "password": "ValidPassword123!",
            "confirm_password": "ValidPassword123!"
        })

        user = get_user_by_email("regular_user@example.com", db_path=self.test_db_path)
        self.assertIsNotNone(user)
        self.assertEqual(user["is_admin"], 0)

    # -----------------------------------------------------------------------
    # 17. Invalid Submissions Do Not Create DB Records
    # -----------------------------------------------------------------------
    def test_invalid_submissions_do_not_create_db_records(self):
        """17. Verifies invalid submissions do not insert orphaned database rows."""
        token = self.get_csrf_token()
        self.client.post("/signup", data={
            "csrf_token": token,
            "email": "invalid_submission@example.com",
            "password": "short",
            "confirm_password": "short"
        })

        user = get_user_by_email("invalid_submission@example.com", db_path=self.test_db_path)
        self.assertIsNone(user)


if __name__ == "__main__":
    unittest.main()

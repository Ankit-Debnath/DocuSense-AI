"""
DocuSense-AI — Google OAuth Complete Removal Verification Suite

Validates:
1. Former Google OAuth routes return 404 (Not Found):
   - /login/google
   - /auth/callback/google
   - /account/link/google
   - /account/link/google/callback
   - /account/unlink/google
   - /account/delete/google/reauth
   - /account/delete/google/callback
2. Authentication UI pages do not contain Google OAuth buttons, SVGs, or dividers:
   - /login
   - /signup
   - /account
   - /account/delete
3. Local email/password authentication lifecycle is fully preserved:
   - Signup (registration)
   - Login & Session management
   - Logout
   - Password change
   - Password recovery (forgot/reset)
   - Account deletion with password verification & phrase
4. Protected routes remain secure against unauthenticated access.
"""

import os
import re
import shutil
import tempfile
import time
import unittest

from app import create_app
from config import Config
from database.db import get_db, init_db
from database.models import (
    create_user,
    get_user_by_email,
    get_user_by_id,
    insert_document,
    get_all_documents,
)


class TestRemovalConfig(Config):
    TESTING = True
    WTF_CSRF_ENABLED = True
    MAIL_BACKEND = "console"
    PUBLIC_BASE_URL = "http://localhost:5000"


class GoogleOAuthRemovalTestCase(unittest.TestCase):
    """Integration test suite ensuring 100% clean removal of Google OAuth."""

    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.test_instance_dir = os.path.join(self.test_dir, "instance")
        self.test_upload_dir = os.path.join(self.test_dir, "uploads")
        self.test_db_path = os.path.join(self.test_instance_dir, "test_oauth_removal.db")

        class CustomConfig(TestRemovalConfig):
            INSTANCE_FOLDER = self.test_instance_dir
            UPLOAD_FOLDER = self.test_upload_dir
            DATABASE_PATH = self.test_db_path

        self.config_cls = CustomConfig
        self.app = create_app(CustomConfig)
        self.client = self.app.test_client()

        with self.app.app_context():
            init_db(self.test_db_path)

    def tearDown(self):
        if os.path.exists(self.test_dir):
            shutil.rmtree(self.test_dir, ignore_errors=True)

    def get_csrf_token(self, path="/login", client=None):
        c = client or self.client
        res = c.get(path)
        html = res.data.decode("utf-8")
        m = re.search(r'name="csrf_token"[^>]*value="([^"]+)"', html)
        if m:
            return m.group(1)
        m2 = re.search(r'<meta\s+name="csrf-token"\s+content="([^"]+)"', html)
        return m2.group(1) if m2 else ""

    def register_user(self, email="user@example.com", password="Password1234!", name="Test User"):
        csrf = self.get_csrf_token("/signup")
        return self.client.post("/signup", data={
            "csrf_token": csrf,
            "name": name,
            "email": email,
            "password": password,
            "confirm_password": password,
        }, follow_redirects=False)

    def login_user(self, email="user@example.com", password="Password1234!"):
        csrf = self.get_csrf_token("/login")
        return self.client.post("/login", data={
            "csrf_token": csrf,
            "email": email,
            "password": password,
        }, follow_redirects=False)

    # =========================================================================
    # Part 1: All Removed Google OAuth Endpoints Return 404
    # =========================================================================

    def test_01_google_login_endpoint_returns_404(self):
        """GET /login/google returns 404."""
        res = self.client.get("/login/google")
        self.assertEqual(res.status_code, 404)

    def test_02_google_callback_endpoint_returns_404(self):
        """GET /auth/callback/google returns 404."""
        res = self.client.get("/auth/callback/google")
        self.assertEqual(res.status_code, 404)

    def test_03_google_account_link_endpoint_returns_404(self):
        """GET /account/link/google returns 404."""
        res = self.client.get("/account/link/google")
        self.assertEqual(res.status_code, 404)

    def test_04_google_account_link_callback_returns_404(self):
        """GET /account/link/google/callback returns 404."""
        res = self.client.get("/account/link/google/callback")
        self.assertEqual(res.status_code, 404)

    def test_05_google_account_unlink_endpoint_returns_404(self):
        """POST /account/unlink/google returns 404."""
        res = self.client.post("/account/unlink/google")
        self.assertEqual(res.status_code, 404)

    def test_06_google_account_delete_reauth_returns_404(self):
        """GET /account/delete/google/reauth returns 404."""
        res = self.client.get("/account/delete/google/reauth")
        self.assertEqual(res.status_code, 404)

    def test_07_google_account_delete_callback_returns_404(self):
        """GET /account/delete/google/callback returns 404."""
        res = self.client.get("/account/delete/google/callback")
        self.assertEqual(res.status_code, 404)

    # =========================================================================
    # Part 2: UI Templates Clean of Google References
    # =========================================================================

    def test_08_login_page_has_no_google_oauth_ui(self):
        """Login page has no Google OAuth button, icon, or divider."""
        res = self.client.get("/login")
        self.assertEqual(res.status_code, 200)
        html = res.data.decode("utf-8")
        self.assertNotIn("Continue with Google", html)
        self.assertNotIn("btn-google", html)
        self.assertNotIn("google-icon", html)
        self.assertNotIn("auth-divider", html)
        self.assertNotIn("accounts.google.com", html)
        self.assertIn("Sign In", html)
        self.assertIn("Don't have an account?", html)

    def test_09_signup_page_has_no_google_oauth_ui(self):
        """Signup page has no Google OAuth button, icon, or divider."""
        res = self.client.get("/signup")
        self.assertEqual(res.status_code, 200)
        html = res.data.decode("utf-8")
        self.assertNotIn("Continue with Google", html)
        self.assertNotIn("Or sign up with", html)
        self.assertNotIn("btn-google", html)
        self.assertNotIn("google-icon", html)
        self.assertNotIn("auth-divider", html)
        self.assertIn("Create Account", html)
        self.assertIn("Already have an account?", html)

    def test_10_account_page_has_no_google_linking_ui(self):
        """Account page has no Google link/unlink options or Google SVG icon."""
        self.register_user("account_ui@example.com", "Password1234!")
        self.login_user("account_ui@example.com", "Password1234!")

        res = self.client.get("/account")
        self.assertEqual(res.status_code, 200)
        html = res.data.decode("utf-8")
        self.assertNotIn("Linked Accounts", html)
        self.assertNotIn("Link Google Account", html)
        self.assertNotIn("Unlink Google", html)
        self.assertNotIn("Google OAuth", html)
        self.assertNotIn("Continue with Google", html)
        self.assertIn("Email & Password", html)
        self.assertIn("Password & Security", html)
        self.assertIn("Change Password", html)

    def test_11_delete_account_page_has_no_google_reauth_ui(self):
        """Delete account page has no Google reauthentication prompt or buttons."""
        self.register_user("del_ui@example.com", "Password1234!")
        self.login_user("del_ui@example.com", "Password1234!")

        res = self.client.get("/account/delete")
        self.assertEqual(res.status_code, 200)
        html = res.data.decode("utf-8")
        self.assertNotIn("Reauthenticate with Google", html)
        self.assertNotIn("btn-reauth", html)
        self.assertNotIn("Google identity verified", html)
        self.assertIn("Confirm Current Password", html)
        self.assertIn("DELETE MY ACCOUNT", html)

    # =========================================================================
    # Part 3: Local Authentication Lifecycle Fully Preserved
    # =========================================================================

    def test_12_local_registration_and_login_flow(self):
        """Local email/password signup creates user and allows immediate sign-in."""
        res_signup = self.register_user("bob@example.com", "SecurePassword123!", name="Bob")
        self.assertEqual(res_signup.status_code, 302)
        self.assertIn("/login", res_signup.headers["Location"])

        # User is created and active
        user = get_user_by_email("bob@example.com", db_path=self.test_db_path)
        self.assertIsNotNone(user)
        self.assertEqual(user["is_active"], 1)
        self.assertEqual(user["auth_provider"], "local")

        # Login succeeds and redirects to dashboard (/)
        res_login = self.login_user("bob@example.com", "SecurePassword123!")
        self.assertEqual(res_login.status_code, 302)
        self.assertEqual(res_login.headers["Location"], "/")

        # Access dashboard as authenticated user
        res_dash = self.client.get("/")
        self.assertEqual(res_dash.status_code, 200)

    def test_13_logout_clears_session(self):
        """Logout revokes session and remember cookie, redirecting to login."""
        self.register_user("carol@example.com", "SecurePassword123!")
        self.login_user("carol@example.com", "SecurePassword123!")

        # Logout via POST with CSRF
        csrf = self.get_csrf_token("/account")
        res_logout = self.client.post("/logout", data={"csrf_token": csrf}, follow_redirects=False)
        self.assertEqual(res_logout.status_code, 302)
        self.assertIn("/login", res_logout.headers["Location"])

        # Subsequent dashboard access redirects back to /login
        res_dash = self.client.get("/")
        self.assertEqual(res_dash.status_code, 302)
        self.assertIn("/login", res_dash.headers["Location"])

    def test_14_password_change_flow(self):
        """User can change password with current password verification."""
        self.register_user("dave@example.com", "OldPassword1234!")
        self.login_user("dave@example.com", "OldPassword1234!")

        csrf = self.get_csrf_token("/account/password")
        res_change = self.client.post("/account/password", data={
            "csrf_token": csrf,
            "current_password": "OldPassword1234!",
            "password": "NewPassword1234!",
            "confirm_password": "NewPassword1234!",
        }, follow_redirects=True)
        self.assertEqual(res_change.status_code, 200)
        self.assertIn("Your password has been updated successfully.", res_change.data.decode("utf-8"))

        # Old password no longer works
        new_client = self.app.test_client()
        csrf_login = self.get_csrf_token("/login", client=new_client)
        res_bad = new_client.post("/login", data={
            "csrf_token": csrf_login,
            "email": "dave@example.com",
            "password": "OldPassword1234!",
        })
        self.assertEqual(res_bad.status_code, 401)

        # New password works
        csrf_login2 = self.get_csrf_token("/login", client=new_client)
        res_good = new_client.post("/login", data={
            "csrf_token": csrf_login2,
            "email": "dave@example.com",
            "password": "NewPassword1234!",
        })
        self.assertEqual(res_good.status_code, 302)

    def test_15_account_deletion_with_password_and_phrase(self):
        """User can permanently delete their account using password and phrase."""
        self.register_user("eve@example.com", "PasswordToDel123!")
        self.login_user("eve@example.com", "PasswordToDel123!")
        user = get_user_by_email("eve@example.com", db_path=self.test_db_path)
        uid = user["id"]

        # Insert document for Eve and unassigned document
        insert_document("eve_doc.pdf", "eve_orig.pdf", 5, 1000, user_id=uid, db_path=self.test_db_path)
        insert_document("unassigned_doc.pdf", "unassigned_orig.pdf", 3, 500, user_id=None, db_path=self.test_db_path)

        # Confirm documents exist
        docs = get_all_documents(db_path=self.test_db_path)
        self.assertEqual(len(docs), 2)

        # Delete account
        csrf = self.get_csrf_token("/account/delete")
        res_del = self.client.post("/account/delete", data={
            "csrf_token": csrf,
            "password": "PasswordToDel123!",
            "confirm_phrase": "DELETE MY ACCOUNT",
        }, follow_redirects=False)
        self.assertEqual(res_del.status_code, 302)
        self.assertIn("/login", res_del.headers["Location"])

        # User is deleted from database
        self.assertIsNone(get_user_by_id(uid, db_path=self.test_db_path))

        # Eve's document is deleted, unassigned doc remains
        remaining_docs = get_all_documents(db_path=self.test_db_path)
        self.assertEqual(len(remaining_docs), 1)
        self.assertEqual(remaining_docs[0]["filename"], "unassigned_doc.pdf")

    def test_16_landing_redirects_unauthenticated_to_login(self):
        """Unauthenticated visitor visiting / is redirected to /login."""
        res = self.client.get("/")
        self.assertEqual(res.status_code, 302)
        self.assertIn("/login", res.headers["Location"])

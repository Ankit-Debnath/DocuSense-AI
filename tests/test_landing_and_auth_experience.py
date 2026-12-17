"""
DocuSense-AI — Authentication-First Landing Experience Test Suite

Covers:
1. Anonymous GET `/` redirects to sign-in (/login).
2. Authenticated GET `/` displays the existing upload dashboard.
3. Anonymous users cannot upload PDFs.
4. Anonymous users cannot access document routes.
5. Anonymous users cannot access history.
6. Successful login redirects to the dashboard.
7. Successful signup redirects to login.
8. Authenticated users visiting `/login` and `/signup` are redirected appropriately.
9. Safe `next` redirects continue working.
10. Malicious external `next` URLs remain rejected, and `/login` is never looped.
11. Google OAuth login redirects to the dashboard.
12. Route protection & ownership: anonymous and unauthorized access fails closed.
13. Navigation UI: unauthenticated views omit Upload/History; authenticated views include them.
"""

import io
import os
import re
import shutil
import tempfile
import unittest
from unittest.mock import patch, MagicMock

import pypdf
from flask import session
from app import create_app
from config import Config
from database.db import init_db
from database.models import create_user, insert_document


def create_minimal_pdf_bytes(text: str = "Test document content") -> bytes:
    """Helper creating minimal valid PDF bytes."""
    writer = pypdf.PdfWriter()
    writer.add_blank_page(width=100, height=100)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


class LandingAndAuthExperienceTestCase(unittest.TestCase):
    """Rigorous tests for the authentication-first landing and navigation experience."""

    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.upload_dir = os.path.join(self.test_dir, "uploads")
        self.instance_dir = os.path.join(self.test_dir, "instance")
        os.makedirs(self.upload_dir, exist_ok=True)
        os.makedirs(self.instance_dir, exist_ok=True)
        self.db_path = os.path.join(self.instance_dir, "test_landing.db")

        test_upload = self.upload_dir
        test_instance = self.instance_dir
        test_db = self.db_path

        class TestAppConfig(Config):
            TESTING = True
            SECRET_KEY = "test-landing-secret-key-32bytes-secure!"
            WTF_CSRF_ENABLED = True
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

    def tearDown(self):
        if os.path.exists(self.test_dir):
            shutil.rmtree(self.test_dir, ignore_errors=True)

    def get_csrf_token(self, client=None, path="/login"):
        """Extracts CSRF token from page meta tag, form input, or /csrf-token."""
        active_client = client or self.client
        res = active_client.get("/csrf-token")
        data = res.get_json(silent=True)
        if data and "csrf_token" in data:
            return data["csrf_token"]
        res = active_client.get(path, follow_redirects=True)
        html = res.data.decode("utf-8")
        m = re.search(r'<meta\s+name="csrf-token"\s+content="([^"]+)"', html)
        if m:
            return m.group(1)
        m2 = re.search(r'name="csrf_token"[^>]*value="([^"]+)"', html)
        return m2.group(1) if m2 else ""

    def login_user(self, email="user@example.com", password="Password1234!"):
        """Helper to create and authenticate a user."""
        uid = create_user(email, password, is_verified=True, db_path=self.db_path)
        token = self.get_csrf_token(self.client, path="/login")
        res = self.client.post("/login", data={
            "email": email,
            "password": password,
            "csrf_token": token
        })
        return uid, res

    # =========================================================================
    # 1. Landing Route & Initial Visitor Redirection
    # =========================================================================

    def test_01_anonymous_get_root_redirects_to_signin(self):
        """1. Unauthenticated visitor opening GET / is redirected to /login."""
        res = self.client.get("/")
        self.assertEqual(res.status_code, 302)
        self.assertIn("/login", res.headers.get("Location", ""))

    def test_02_authenticated_get_root_displays_upload_dashboard(self):
        """2. Authenticated user opening GET / displays the PDF upload dashboard directly."""
        self.login_user("auth_visitor@example.com", "Password1234!")
        res = self.client.get("/")
        self.assertEqual(res.status_code, 200)
        content = res.get_data(as_text=True)
        self.assertIn("PDF Analyzer", content)
        self.assertIn('enctype="multipart/form-data"', content)
        self.assertIn('type="file"', content)

    # =========================================================================
    # 2. Anonymous Access Control on Sensitive Routes
    # =========================================================================

    def test_03_anonymous_user_cannot_upload_pdf(self):
        """3. Anonymous POST /upload is blocked and redirected to /login."""
        pdf_data = create_minimal_pdf_bytes("Secret document")
        token = self.get_csrf_token(self.client, path="/login")
        res = self.client.post("/upload", data={
            "pdf_file": (io.BytesIO(pdf_data), "sample.pdf"),
            "csrf_token": token
        })
        self.assertEqual(res.status_code, 302)
        self.assertIn("/login", res.headers.get("Location", ""))

    def test_04_anonymous_user_cannot_access_document_routes(self):
        """4. Anonymous GET /history/<id> or /analysis/<id> is redirected to /login."""
        res_history_doc = self.client.get("/history/1")
        self.assertEqual(res_history_doc.status_code, 302)
        self.assertIn("/login", res_history_doc.headers.get("Location", ""))

        res_analysis = self.client.get("/analysis/1")
        self.assertEqual(res_analysis.status_code, 302)
        self.assertIn("/login", res_analysis.headers.get("Location", ""))

        res_analysis_named = self.client.get("/analysis/sample.pdf")
        self.assertEqual(res_analysis_named.status_code, 302)
        self.assertIn("/login", res_analysis_named.headers.get("Location", ""))

    def test_05_anonymous_user_cannot_access_history(self):
        """5. Anonymous GET /history is blocked and redirected to /login."""
        res = self.client.get("/history")
        self.assertEqual(res.status_code, 302)
        self.assertIn("/login", res.headers.get("Location", ""))

    # =========================================================================
    # 3. Post-Authentication & Post-Registration Navigation
    # =========================================================================

    def test_06_successful_login_redirects_to_dashboard(self):
        """6. Successful login without next parameter redirects to the PDF upload dashboard (/)." """
        create_user("john@example.com", "Password1234!", is_verified=True, db_path=self.db_path)
        token = self.get_csrf_token(self.client, path="/login")
        res = self.client.post("/login", data={
            "email": "john@example.com",
            "password": "Password1234!",
            "csrf_token": token
        })
        self.assertEqual(res.status_code, 302)
        self.assertEqual(res.headers.get("Location"), "/")

    def test_07_successful_signup_redirects_to_login(self):
        """7. Successful signup redirects to /login and does not automatically authenticate user."""
        token = self.get_csrf_token(self.client, path="/signup")
        res = self.client.post("/signup", data={
            "name": "Jane Doe",
            "email": "jane@example.com",
            "password": "Password1234!",
            "confirm_password": "Password1234!",
            "csrf_token": token
        })
        self.assertEqual(res.status_code, 302)
        self.assertIn("/login", res.headers.get("Location", ""))

        # Verify new user is NOT automatically authenticated
        with self.client.session_transaction() as sess:
            self.assertNotIn("_user_id", sess)

    def test_08_authenticated_users_visiting_login_or_signup_redirected_to_dashboard(self):
        """8. Authenticated users navigating to /login or /signup are redirected to dashboard."""
        self.login_user("bob@example.com", "Password1234!")

        # GET /login redirects to dashboard
        res_login = self.client.get("/login")
        self.assertEqual(res_login.status_code, 302)
        self.assertEqual(res_login.headers.get("Location"), "/")

        # GET /signup redirects to dashboard
        res_signup = self.client.get("/signup")
        self.assertEqual(res_signup.status_code, 302)
        self.assertEqual(res_signup.headers.get("Location"), "/")

    def test_09_safe_next_redirect_continues_working(self):
        """9. Safe relative next parameter is honored after successful login."""
        create_user("next_user@example.com", "Password1234!", is_verified=True, db_path=self.db_path)
        token = self.get_csrf_token(self.client, path="/login")
        res = self.client.post("/login?next=/history", data={
            "email": "next_user@example.com",
            "password": "Password1234!",
            "csrf_token": token
        })
        self.assertEqual(res.status_code, 302)
        self.assertEqual(res.headers.get("Location"), "/history")

    def test_10_malicious_external_next_urls_rejected(self):
        """10. External or malformed next URLs fall back to dashboard; /login next does not loop."""
        create_user("secure_user@example.com", "Password1234!", is_verified=True, db_path=self.db_path)

        bad_targets = [
            "https://evil.com/steal",
            "//evil.com",
            "/\\evil.com",
            "\\\\evil.com",
            "javascript:alert(1)",
            "/login",
            "/login?next=%2F",
        ]

        for bad in bad_targets:
            self.client.delete_cookie("session")
            token = self.get_csrf_token(self.client, path="/login")
            res = self.client.post(f"/login?next={bad}", data={
                "email": "secure_user@example.com",
                "password": "Password1234!",
                "csrf_token": token
            })
            self.assertEqual(res.status_code, 302)
            self.assertEqual(res.headers.get("Location"), "/")

    # =========================================================================
    # 4. Google OAuth Route Removal
    # =========================================================================

    def test_11_google_oauth_routes_are_not_found(self):
        """11. Google OAuth endpoints return 404 following complete removal."""
        res_login = self.client.get("/login/google")
        self.assertEqual(res_login.status_code, 404)

        res_callback = self.client.get("/auth/callback/google")
        self.assertEqual(res_callback.status_code, 404)

    # =========================================================================
    # 5. UI Elements & Navigation Isolation
    # =========================================================================

    def test_12_unauthenticated_ui_omits_upload_and_history_links(self):
        """12. Unauthenticated visitors do not see Upload or History navbar links, only Sign In/Sign Up."""
        res = self.client.get("/login")
        self.assertEqual(res.status_code, 200)
        content = res.get_data(as_text=True)

        # Upload and History navigation must NOT be visible to unauthenticated visitors
        self.assertNotIn('<a href="/" class="nav-link">Upload</a>', content)
        self.assertNotIn('<a href="/history" class="nav-link">History</a>', content)

        # Sign In and Sign Up navigation must be present
        self.assertIn("Sign In", content)
        self.assertIn("Sign Up", content)

    def test_13_authenticated_ui_displays_upload_history_account_logout(self):
        """13. Authenticated users see Upload, History, email, Account, and Logout."""
        self.login_user("nav_user@example.com", "Password1234!")
        res = self.client.get("/")
        self.assertEqual(res.status_code, 200)
        content = res.get_data(as_text=True)

        self.assertIn("Upload", content)
        self.assertIn("History", content)
        self.assertIn("nav_user@example.com", content)
        self.assertIn("Account", content)
        self.assertIn("Logout", content)

    # =========================================================================
    # 6. Document Ownership Isolation Continuity
    # =========================================================================

    def test_14_document_ownership_isolation_preserved(self):
        """14. User A cannot access User B's documents, caches, or history records."""
        uid_a, _ = self.login_user("usera@example.com", "Password1234!")
        self.client.delete_cookie("session")

        uid_b, _ = self.login_user("userb@example.com", "Password1234!")

        # Insert document for User A
        doc_a_id = insert_document(
            filename="user_a_doc.pdf",
            original_filename="user_a_original.pdf",
            page_count=2,
            character_count=500,
            status="processed",
            user_id=uid_a,
            db_path=self.db_path
        )

        # User B (currently logged in) tries to access User A's document
        res_view = self.client.get(f"/history/{doc_a_id}")
        self.assertEqual(res_view.status_code, 404)

        # User B's history must not list User A's document
        res_hist = self.client.get("/history")
        self.assertEqual(res_hist.status_code, 200)
        self.assertNotIn("user_a_original.pdf", res_hist.get_data(as_text=True))


if __name__ == "__main__":
    unittest.main()

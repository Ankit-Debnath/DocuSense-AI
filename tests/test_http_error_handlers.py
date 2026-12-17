"""
Unit and Integration Tests for HTTP Error Handling (403, 404, 500)
Verifies:
- Dedicated error templates (403.html, 404.html, 500.html) are rendered for browser requests.
- Correct HTTP status codes (403, 404, 500) are returned.
- JSON error responses are returned for API/AJAX requests with correct status codes.
- Request ID correlation headers (X-Request-ID) and body values are included.
- Stack traces and internal exception messages are strictly prevented from leaking to clients.
- Error pages render properly for both authenticated and unauthenticated users.
"""

import os
import shutil
import tempfile
import unittest
from flask import abort

from app import create_app
from config import Config
from database.models import create_user


class ErrorHandlerTestConfig(Config):
    TESTING = True
    WTF_CSRF_ENABLED = True
    SECRET_KEY = "test-secret-key-for-error-handlers-32c"


class HttpErrorHandlersTestCase(unittest.TestCase):
    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.test_upload_dir = os.path.join(self.test_dir, "uploads")
        self.test_instance_dir = os.path.join(self.test_dir, "instance")
        self.test_db_path = os.path.join(self.test_instance_dir, "test.db")

        class CustomConfig(ErrorHandlerTestConfig):
            UPLOAD_FOLDER = self.test_upload_dir
            INSTANCE_FOLDER = self.test_instance_dir
            DATABASE_PATH = self.test_db_path

        self.app = create_app(CustomConfig)

        # Register deliberate test endpoints for triggering specific status codes
        @self.app.route("/test-trigger-403")
        def trigger_403():
            abort(403)

        @self.app.route("/test-trigger-500")
        def trigger_500():
            raise RuntimeError("Deliberate internal exception for error handler testing: sensitive_secret_12345")

        self.client = self.app.test_client()

    def get_csrf_token(self):
        res = self.client.get("/csrf-token")
        data = res.get_json(silent=True)
        if data and "csrf_token" in data:
            return data["csrf_token"]
        return ""

    def tearDown(self):
        shutil.rmtree(self.test_dir, ignore_errors=True)

    # =========================================================================
    # 1. 403 Forbidden Tests
    # =========================================================================

    def test_403_html_request_renders_template_with_correct_status(self):
        """Browser request triggering 403 must render 403.html with HTTP status 403."""
        res = self.client.get("/test-trigger-403", headers={"Accept": "text/html"})
        self.assertEqual(res.status_code, 403)
        self.assertIn(b"Access Denied", res.data)
        self.assertIn(b"403 Forbidden", res.data)
        self.assertIn(b"Return to Dashboard", res.data)
        self.assertIn("X-Request-ID", res.headers)

    def test_403_json_request_returns_structured_json(self):
        """API/JSON request triggering 403 must return structured JSON with status 403."""
        res = self.client.get(
            "/test-trigger-403",
            headers={"Accept": "application/json", "X-Requested-With": "XMLHttpRequest"}
        )
        self.assertEqual(res.status_code, 403)
        self.assertTrue(res.is_json)
        data = res.get_json()
        self.assertFalse(data["success"])
        self.assertEqual(data["status"], 403)
        self.assertIn("forbidden", data["error"].lower())
        self.assertIn("request_id", data)

    # =========================================================================
    # 2. 404 Not Found Tests
    # =========================================================================

    def test_404_html_request_renders_template_with_correct_status(self):
        """Browser request for non-existent route must render 404.html with HTTP status 404."""
        res = self.client.get("/completely-non-existent-route-xyz", headers={"Accept": "text/html"})
        self.assertEqual(res.status_code, 404)
        self.assertIn(b"Page Not Found", res.data)
        self.assertIn(b"404 Not Found", res.data)
        self.assertIn(b"Return to Dashboard", res.data)
        self.assertIn("X-Request-ID", res.headers)

    def test_404_json_request_returns_structured_json(self):
        """API/JSON request for non-existent route must return structured JSON with status 404."""
        res = self.client.get(
            "/completely-non-existent-route-xyz",
            headers={"Accept": "application/json"}
        )
        self.assertEqual(res.status_code, 404)
        self.assertTrue(res.is_json)
        data = res.get_json()
        self.assertFalse(data["success"])
        self.assertEqual(data["status"], 404)
        self.assertIn("not found", data["error"].lower())
        self.assertIn("request_id", data)

    # =========================================================================
    # 3. 500 Internal Server Error Tests
    # =========================================================================

    def test_500_html_request_renders_template_and_does_not_leak_stack_traces(self):
        """Browser request triggering unhandled exception must render 500.html without leaking stack traces."""
        res = self.client.get("/test-trigger-500", headers={"Accept": "text/html"})
        self.assertEqual(res.status_code, 500)
        self.assertIn(b"An Unexpected Error Occurred", res.data)
        self.assertIn(b"500 Server Error", res.data)
        self.assertIn("X-Request-ID", res.headers)

        # CRITICAL: Verify sensitive internal exception details are NOT exposed
        self.assertNotIn(b"sensitive_secret_12345", res.data)
        self.assertNotIn(b"Traceback (most recent call last)", res.data)
        self.assertNotIn(b"RuntimeError", res.data)

    def test_500_json_request_returns_structured_json_without_internal_details(self):
        """API/JSON request triggering 500 must return structured JSON with status 500 and no leaked details."""
        res = self.client.get(
            "/test-trigger-500",
            headers={"Accept": "application/json", "X-Requested-With": "XMLHttpRequest"}
        )
        self.assertEqual(res.status_code, 500)
        self.assertTrue(res.is_json)
        data = res.get_json()
        self.assertFalse(data["success"])
        self.assertEqual(data["status"], 500)
        self.assertEqual(data["error"], "An internal server error occurred.")
        self.assertIn("request_id", data)
        self.assertNotIn("sensitive_secret_12345", str(data))

    # =========================================================================
    # 4. User Context (Authenticated vs Unauthenticated)
    # =========================================================================

    def test_error_pages_render_for_authenticated_users(self):
        """Error templates must display properly with user navigation when authenticated."""
        create_user("error_test_user@example.com", "Password123!@#", is_verified=True, db_path=self.test_db_path)
        token = self.get_csrf_token()
        self.client.post(
            "/login",
            data={"email": "error_test_user@example.com", "password": "Password123!@#", "csrf_token": token},
            follow_redirects=True,
        )

        res = self.client.get("/non-existent-auth-page")
        self.assertEqual(res.status_code, 404)
        self.assertIn(b"error_test_user@example.com", res.data)
        self.assertIn(b"View Document History", res.data)


if __name__ == "__main__":
    unittest.main()

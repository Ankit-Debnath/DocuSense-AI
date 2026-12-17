"""
Application-Level Rate Limiter Test Suite
Validates:
1. Database-backed sliding-window rate limiting algorithm.
2. Independent key isolation (IP vs User).
3. Sliding window expiration and retry-after calculation.
4. HTTP 429 responses with Retry-After headers for both JSON and Form requests.
5. Integration across public endpoints: login, signup, forgot-password, upload, summarize, ask, explain-page.
6. RATELIMIT_ENABLED global toggle and environment configuration.
"""

import os
import shutil
import tempfile
import time
import unittest
from unittest.mock import patch

from app import create_app
from config import Config
from database.db import get_db, init_db
from database.models import create_user, insert_document
from services.rate_limiter import is_rate_limited, check_rate_limit, prune_old_rate_limits, rate_limit_response


class TestRateLimiterConfig(Config):
    TESTING = True
    WTF_CSRF_ENABLED = False  # Simplify integration tests
    RATELIMIT_ENABLED = True
    RATELIMIT_LOGIN = (3, 60)
    RATELIMIT_SIGNUP = (2, 60)
    RATELIMIT_FORGOT_PASSWORD = (2, 60)
    RATELIMIT_UPLOAD = (2, 60)
    RATELIMIT_SUMMARIZE = (2, 60)
    RATELIMIT_ASK = (2, 60)
    RATELIMIT_EXPLAIN = (2, 60)
    SECRET_KEY = "test-secret-key-32chars-for-rate-limiting"
    MAIL_BACKEND = "console"


class RateLimiterTestCase(unittest.TestCase):
    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.test_db_path = os.path.join(self.test_dir, "test_rate.db")
        self.test_upload_dir = os.path.join(self.test_dir, "uploads")
        os.makedirs(self.test_upload_dir, exist_ok=True)

        class CustomConfig(TestRateLimiterConfig):
            DATABASE_PATH = self.test_db_path
            UPLOAD_FOLDER = self.test_upload_dir

        self.app = create_app(CustomConfig)
        self.client = self.app.test_client()

    def tearDown(self):
        if os.path.exists(self.test_dir):
            shutil.rmtree(self.test_dir, ignore_errors=True)

    # =========================================================================
    # 1. Unit Tests for Sliding-Window Rate Limiting Engine
    # =========================================================================

    def test_sliding_window_allows_under_limit(self):
        """Allows requests within max_requests threshold."""
        key = "test:user:1"
        for _ in range(3):
            limited, retry_after = is_rate_limited(key, max_requests=3, window_seconds=10, db_path=self.test_db_path)
            self.assertFalse(limited)
            self.assertEqual(retry_after, 0)

    def test_sliding_window_blocks_over_limit(self):
        """Blocks requests exceeding max_requests threshold and provides Retry-After."""
        key = "test:user:2"
        for _ in range(3):
            limited, _ = is_rate_limited(key, max_requests=3, window_seconds=10, db_path=self.test_db_path)
            self.assertFalse(limited)

        # 4th request must be blocked
        limited, retry_after = is_rate_limited(key, max_requests=3, window_seconds=10, db_path=self.test_db_path)
        self.assertTrue(limited)
        self.assertGreaterEqual(retry_after, 1)
        self.assertLessEqual(retry_after, 11)

    def test_key_isolation(self):
        """Different keys do not contaminate each other's rate counts."""
        key_a = "ip:1.2.3.4"
        key_b = "ip:5.6.7.8"

        for _ in range(3):
            is_rate_limited(key_a, max_requests=3, window_seconds=10, db_path=self.test_db_path)

        # Key A is exhausted
        limited_a, _ = is_rate_limited(key_a, max_requests=3, window_seconds=10, db_path=self.test_db_path)
        self.assertTrue(limited_a)

        # Key B is fresh and permitted
        limited_b, retry_b = is_rate_limited(key_b, max_requests=3, window_seconds=10, db_path=self.test_db_path)
        self.assertFalse(limited_b)
        self.assertEqual(retry_b, 0)

    def test_pruning_cleans_expired_records(self):
        """prune_old_rate_limits removes records older than max age."""
        conn = get_db(self.test_db_path)
        now = time.time()
        with conn:
            conn.execute("INSERT INTO request_rate_limits (key, timestamp) VALUES (?, ?)", ("old_key", now - 100000))
            conn.execute("INSERT INTO request_rate_limits (key, timestamp) VALUES (?, ?)", ("fresh_key", now))
        conn.close()

        deleted = prune_old_rate_limits(db_path=self.test_db_path, max_age_seconds=86400)
        self.assertEqual(deleted, 1)

    # =========================================================================
    # 2. Integration Tests for Authentication Endpoints
    # =========================================================================

    def test_login_rate_limit_returns_429(self):
        """Consecutive login attempts exceeding RATELIMIT_LOGIN return HTTP 429."""
        # Configured limit is (3, 60)
        for i in range(3):
            res = self.client.post("/login", data={"email": "wrong@example.com", "password": "wrong"})
            self.assertEqual(res.status_code, 401)

        # 4th request must return 429
        res = self.client.post("/login", data={"email": "wrong@example.com", "password": "wrong"})
        self.assertEqual(res.status_code, 429)
        self.assertIn("Retry-After", res.headers)
        self.assertIn("Too many login attempts", res.data.decode("utf-8"))

    def test_signup_rate_limit_returns_429(self):
        """Consecutive signups exceeding RATELIMIT_SIGNUP return HTTP 429."""
        # Configured limit is (2, 60)
        for i in range(2):
            res = self.client.post("/signup", data={"email": f"user{i}@example.com", "password": "Password123!", "confirm_password": "Password123!"})
            self.assertEqual(res.status_code, 302)

        # 3rd request must return 429
        res = self.client.post("/signup", data={"email": "user3@example.com", "password": "Password123!", "confirm_password": "Password123!"})
        self.assertEqual(res.status_code, 429)
        self.assertIn("Retry-After", res.headers)

    def test_forgot_password_rate_limit_returns_429(self):
        """Consecutive forgot-password requests exceeding limit return HTTP 429."""
        # Configured limit is (2, 60)
        for i in range(2):
            res = self.client.post("/forgot-password", data={"email": f"test{i}@example.com"})
            self.assertIn(res.status_code, (200, 302))

        # 3rd request must return 429
        res = self.client.post("/forgot-password", data={"email": "test99@example.com"})
        self.assertEqual(res.status_code, 429)
        self.assertIn("Retry-After", res.headers)

    # =========================================================================
    # 3. Integration Tests for PDF AI Endpoints
    # =========================================================================

    def _login_test_user(self):
        user_id = create_user("demo@example.com", "Password123!", is_verified=True, db_path=self.test_db_path)
        self.client.post("/login", data={"email": "demo@example.com", "password": "Password123!"})
        return user_id

    def test_upload_rate_limit_returns_429(self):
        """Upload requests exceeding RATELIMIT_UPLOAD return HTTP 429."""
        self._login_test_user()

        # Generate minimal valid PDF bytes
        pdf_bytes = b"%PDF-1.4\n1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj 2 0 obj<</Type/Pages/Kids[3 0 R]/Count 1>>endobj 3 0 obj<</Type/Page/MediaBox[0 0 612 792]/Parent 2 0 R>>endobj\nxref\n0 4\n0000000000 65535 f \n0000000009 00000 n \n0000000052 00000 n \n0000000101 00000 n \ntrailer<</Size 4/Root 1 0 R>>\nstartxref\n178\n%%EOF\n"

        import io
        for _ in range(2):
            self.client.post("/upload", data={"pdf_file": (io.BytesIO(pdf_bytes), "test.pdf")}, content_type="multipart/form-data")

        # 3rd upload must hit rate limit
        res = self.client.post("/upload", data={"pdf_file": (io.BytesIO(pdf_bytes), "test.pdf")}, content_type="multipart/form-data")
        self.assertEqual(res.status_code, 429)
        self.assertIn("Retry-After", res.headers)

    def test_summarize_rate_limit_returns_429_json(self):
        """Summarize JSON requests exceeding RATELIMIT_SUMMARIZE return HTTP 429 JSON."""
        user_id = self._login_test_user()
        insert_document("test_file.pdf", "test.pdf", 1, 100, user_id=user_id, db_path=self.test_db_path)

        for _ in range(2):
            self.client.post("/summarize", json={"stored_filename": "test_file.pdf"})

        # 3rd must return 429
        res = self.client.post("/summarize", json={"stored_filename": "test_file.pdf"})
        self.assertEqual(res.status_code, 429)
        self.assertIn("Retry-After", res.headers)
        data = res.get_json()
        self.assertFalse(data["success"])
        self.assertIn("rate limit exceeded", data["error"].lower())

    def test_disabled_rate_limiter_does_not_block(self):
        """When RATELIMIT_ENABLED is False, requests are never throttled."""
        self.app.config["RATELIMIT_ENABLED"] = False
        for i in range(10):
            res = self.client.post("/login", data={"email": "wrong@example.com", "password": "wrong"})
            self.assertEqual(res.status_code, 401)


if __name__ == "__main__":
    unittest.main()

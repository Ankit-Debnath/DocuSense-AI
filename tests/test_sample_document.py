"""
Test Suite for Pre-Seeded Sample Document Feature
Validates:
1. /load-sample requires authentication.
2. POST /load-sample provisions the sample PDF, registers document record, and pre-seeds summary cache.
3. Redirects to view_analysis result view.
4. Second invocation safely detects existing document for the user.
"""

import os
import shutil
import tempfile
import unittest

from unittest.mock import patch
from app import create_app
from config import Config
from database.db import get_db
from database.models import create_user, get_document_summary


class TestSampleDocConfig(Config):
    TESTING = True
    WTF_CSRF_ENABLED = False
    RATELIMIT_ENABLED = False
    SECRET_KEY = "test-secret-sample-doc-32chars-long"
    MAIL_BACKEND = "console"


class SampleDocumentTestCase(unittest.TestCase):
    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.test_db_path = os.path.join(self.test_dir, "test_sample.db")
        self.test_upload_dir = os.path.join(self.test_dir, "uploads")
        os.makedirs(self.test_upload_dir, exist_ok=True)

        class CustomConfig(TestSampleDocConfig):
            DATABASE_PATH = self.test_db_path
            UPLOAD_FOLDER = self.test_upload_dir

        self.app = create_app(CustomConfig)
        self.client = self.app.test_client()

    def tearDown(self):
        if os.path.exists(self.test_dir):
            shutil.rmtree(self.test_dir, ignore_errors=True)

    def test_load_sample_requires_login(self):
        """Unauthenticated POST /load-sample redirects to login."""
        res = self.client.post("/load-sample")
        self.assertEqual(res.status_code, 302)
        self.assertIn("/login", res.headers.get("Location", ""))

    def test_load_sample_provisions_document_and_summary(self):
        """Authenticated POST /load-sample creates document record and seeds summary."""
        user_id = create_user("recruiter@example.com", "Password123!", is_verified=True, db_path=self.test_db_path)
        self.client.post("/login", data={"email": "recruiter@example.com", "password": "Password123!"})

        res = self.client.post("/load-sample")
        self.assertEqual(res.status_code, 302)
        redirect_location = res.headers.get("Location", "")
        self.assertTrue("/analysis/" in redirect_location or "/history/" in redirect_location)

        # Verify summary was cached in SQLite
        conn = get_db(self.test_db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT filename FROM documents WHERE user_id = ?", (user_id,))
        row = cursor.fetchone()
        self.assertIsNotNone(row)
        stored_filename = row[0]
        conn.close()

        cached_summary = get_document_summary(stored_filename, db_path=self.test_db_path)
        self.assertIsNotNone(cached_summary)
        self.assertIn("Foundations", cached_summary["summary"])

    def test_load_sample_deduplicates_for_same_user(self):
        """Second call to /load-sample reuses existing record without duplicate insertions."""
        user_id = create_user("recruiter2@example.com", "Password123!", is_verified=True, db_path=self.test_db_path)
        self.client.post("/login", data={"email": "recruiter2@example.com", "password": "Password123!"})

        res1 = self.client.post("/load-sample")
        self.assertEqual(res1.status_code, 302)

        res2 = self.client.post("/load-sample")
        self.assertEqual(res2.status_code, 302)
        self.assertEqual(res1.headers.get("Location"), res2.headers.get("Location"))

        # Verify exactly one document exists for user
        conn = get_db(self.test_db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM documents WHERE user_id = ?", (user_id,))
        count = cursor.fetchone()[0]
        conn.close()
        self.assertEqual(count, 1)


    def test_load_sample_removes_file_when_extraction_fails(self):
        """Failed extraction must not leave an orphaned PDF."""
        create_user(
            "extractfail@example.com",
            "Password123!",
            is_verified=True,
            db_path=self.test_db_path
        )
        self.client.post(
            "/login",
            data={
                "email": "extractfail@example.com",
                "password": "Password123!"
            }
        )

        with patch("routes.pdf_routes.extract_text_from_pdf") as mock_extract:
            mock_extract.return_value = {
                "success": False,
                "total_pages": 0,
                "total_characters": 0,
                "pages": [],
                "error": "Simulated extraction failure"
            }

            response = self.client.post("/load-sample")

        self.assertEqual(response.status_code, 302)
        self.assertEqual(os.listdir(self.test_upload_dir), [])

        conn = get_db(self.test_db_path)
        try:
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*) FROM documents")
            self.assertEqual(cursor.fetchone()[0], 0)
        finally:
            conn.close()

    def test_load_sample_removes_file_when_database_insert_fails(self):
        """Failed document insertion must not leave an orphaned PDF."""
        create_user(
            "insertfail@example.com",
            "Password123!",
            is_verified=True,
            db_path=self.test_db_path
        )
        self.client.post(
            "/login",
            data={
                "email": "insertfail@example.com",
                "password": "Password123!"
            }
        )

        successful_extraction = {
            "success": True,
            "total_pages": 1,
            "total_characters": 100,
            "has_extractable_text": True,
            "pages": [
                {
                    "page_number": 1,
                    "text": "Sample content",
                    "character_count": 100
                }
            ],
            "error": None
        }

        with patch(
            "routes.pdf_routes.extract_text_from_pdf",
            return_value=successful_extraction
        ), patch(
            "routes.pdf_routes.insert_document",
            side_effect=RuntimeError("Simulated database failure")
        ):
            response = self.client.post("/load-sample")

        self.assertEqual(response.status_code, 302)
        self.assertEqual(os.listdir(self.test_upload_dir), [])

        conn = get_db(self.test_db_path)
        try:
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*) FROM documents")
            self.assertEqual(cursor.fetchone()[0], 0)
        finally:
            conn.close()

    def test_load_sample_isolated_between_different_users(self):
        """Different users must receive separate sample document records."""
        user_a_id = create_user(
            "sampleusera@example.com",
            "Password123!",
            is_verified=True,
            db_path=self.test_db_path
        )
        user_b_id = create_user(
            "sampleuserb@example.com",
            "Password123!",
            is_verified=True,
            db_path=self.test_db_path
        )

        client_a = self.app.test_client()
        client_b = self.app.test_client()

        client_a.post(
            "/login",
            data={
                "email": "sampleusera@example.com",
                "password": "Password123!"
            }
        )
        response_a = client_a.post("/load-sample")
        self.assertEqual(response_a.status_code, 302)

        client_b.post(
            "/login",
            data={
                "email": "sampleuserb@example.com",
                "password": "Password123!"
            }
        )
        response_b = client_b.post("/load-sample")
        self.assertEqual(response_b.status_code, 302)

        conn = get_db(self.test_db_path)
        try:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT id, filename, user_id
                FROM documents
                WHERE user_id IN (?, ?)
                ORDER BY user_id
                """,
                (user_a_id, user_b_id)
            )
            rows = cursor.fetchall()
        finally:
            conn.close()

        self.assertEqual(len(rows), 2)
        self.assertEqual({row["user_id"] for row in rows}, {user_a_id, user_b_id})
        self.assertNotEqual(rows[0]["filename"], rows[1]["filename"])
        self.assertNotEqual(rows[0]["id"], rows[1]["id"])

    def test_load_sample_removes_file_when_extraction_raises(self):
        """Unexpected extraction exception must not leave an orphaned PDF or document record."""
        create_user(
            "extractraise@example.com",
            "Password123!",
            is_verified=True,
            db_path=self.test_db_path
        )
        self.client.post(
            "/login",
            data={
                "email": "extractraise@example.com",
                "password": "Password123!"
            }
        )

        with patch(
            "routes.pdf_routes.extract_text_from_pdf",
            side_effect=RuntimeError("Simulated extraction failure")
        ):
            response = self.client.post("/load-sample")

        self.assertEqual(response.status_code, 302)
        self.assertEqual(os.listdir(self.test_upload_dir), [])

        conn = get_db(self.test_db_path)
        try:
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*) FROM documents")
            self.assertEqual(cursor.fetchone()[0], 0)
        finally:
            conn.close()

    def test_load_sample_handles_insert_committed_then_raises(self):
        """Exception raised after database insert/commit must recover and not leave database record with missing file."""
        from database.models import insert_document as real_insert_document

        user_id = create_user(
            "postcommit@example.com",
            "Password123!",
            is_verified=True,
            db_path=self.test_db_path
        )
        self.client.post(
            "/login",
            data={
                "email": "postcommit@example.com",
                "password": "Password123!"
            }
        )

        def insert_and_raise(*args, **kwargs):
            real_insert_document(*args, **kwargs)
            raise RuntimeError("Simulated post-commit failure")

        with patch("routes.pdf_routes.insert_document", side_effect=insert_and_raise):
            response = self.client.post("/load-sample")

        self.assertEqual(response.status_code, 302)

        # Verify database and filesystem consistency:
        conn = get_db(self.test_db_path)
        try:
            cursor = conn.cursor()
            cursor.execute("SELECT id, filename, user_id FROM documents WHERE user_id = ?", (user_id,))
            rows = cursor.fetchall()
        finally:
            conn.close()

        # Must have committed exactly one document record for this user
        self.assertEqual(len(rows), 1)

        # Assert that no committed document record references a missing file
        for row in rows:
            file_on_disk = os.path.join(self.test_upload_dir, row["filename"])
            self.assertTrue(
                os.path.isfile(file_on_disk),
                f"Committed document record {row['id']} references missing file '{row['filename']}'"
            )

        # Verify successful recovery redirect
        redirect_location = response.headers.get("Location", "")
        self.assertIn("/analysis/", redirect_location)


if __name__ == "__main__":
    unittest.main()

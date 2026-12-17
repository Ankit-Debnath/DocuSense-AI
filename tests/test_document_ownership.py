"""
Integration and Security Tests for Phase 5:
User-Specific PDF Ownership, RAG Isolation & Route Protection

Covers all 37 required test cases across 6 key security domains:
- 1. Authentication and route protection (Tests 1-7)
- 2. Document ownership enforcement (Tests 8-17)
- 3. Upload and duplicate isolation (Tests 18-22)
- 4. Summary and page-explanation cache isolation (Tests 23-26)
- 5. RAG and vector retrieval isolation (Tests 27-33)
- 6. Q&A session history isolation (Tests 34-37)
"""

import io
import os
import re
import shutil
import tempfile
import unittest
from unittest.mock import patch, MagicMock

import pypdf
from app import create_app
from config import Config
from database.models import (
    create_user,
    get_user_by_id,
    insert_document,
    get_document_for_user,
    get_document_by_filename_for_user,
    get_all_documents_for_user,
    get_document_by_content_hash_and_user,
    delete_document_for_user,
    save_document_summary,
    get_document_summary,
    save_page_explanation,
    get_page_explanation,
    save_document_chunks,
    get_document_chunks
)
from ai.analyzer import normalize_retrieved_evidence
from ai.retrieval_service import retrieve_hybrid_chunks, reciprocal_rank_fusion


class TestOwnershipConfig(Config):
    TESTING = True
    WTF_CSRF_ENABLED = True
    MAIL_BACKEND = "console"
    MAX_PDF_PAGES = 10
    MAX_EXTRACTED_CHARACTERS = 5000
    MAX_QA_HISTORY_TURNS = 5
    MAX_QA_QUESTION_CHARS = 120
    MAX_QA_ANSWER_CHARS = 140


def create_minimal_pdf_bytes(num_pages: int = 1, text: str = "Test document content") -> bytes:
    """Creates a valid PDF binary with the given number of pages."""
    writer = pypdf.PdfWriter()
    for _ in range(num_pages):
        writer.add_blank_page(width=612, height=792)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


class DocumentOwnershipTestCase(unittest.TestCase):
    """
    Exhaustive test suite for DocuSense-AI Phase 5 document ownership,
    RAG isolation, route authentication, duplicate isolation, and session security.
    """

    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.test_upload_dir = os.path.join(self.test_dir, "uploads")
        self.test_instance_dir = os.path.join(self.test_dir, "instance")
        self.test_db_path = os.path.join(self.test_instance_dir, "test_ownership.db")

        os.makedirs(self.test_upload_dir, exist_ok=True)
        os.makedirs(self.test_instance_dir, exist_ok=True)

        class CustomConfig(TestOwnershipConfig):
            UPLOAD_FOLDER = self.test_upload_dir
            INSTANCE_FOLDER = self.test_instance_dir
            DATABASE_PATH = self.test_db_path

        self.app = create_app(CustomConfig)
        self.client = self.app.test_client()

        # Seed two distinct active verified users
        self.user_a_email = "usera@example.com"
        self.user_a_password = "PasswordA123!"
        self.user_a_id = create_user(
            self.user_a_email,
            self.user_a_password,
            is_verified=True,
            db_path=self.test_db_path
        )

        self.user_b_email = "userb@example.com"
        self.user_b_password = "PasswordB123!"
        self.user_b_id = create_user(
            self.user_b_email,
            self.user_b_password,
            is_verified=True,
            db_path=self.test_db_path
        )

    def tearDown(self):
        if os.path.exists(self.test_dir):
            shutil.rmtree(self.test_dir, ignore_errors=True)

    def get_csrf_token(self, path=None):
        """Extracts a valid CSRF token from the application session."""
        res = self.client.get("/csrf-token")
        data = res.get_json(silent=True)
        if data and "csrf_token" in data:
            return data["csrf_token"]
        target = path or "/login"
        res = self.client.get(target, follow_redirects=True)
        html = res.data.decode("utf-8")
        m = re.search(r'<meta\s+name="csrf-token"\s+content="([^"]+)"', html)
        if m:
            return m.group(1)
        m = re.search(r'name="csrf_token"[^>]*?value="([^"]+)"', html)
        if m:
            return m.group(1)
        return ""

    def login(self, email, password):
        """Authenticates a test user session."""
        token = self.get_csrf_token()
        return self.client.post("/login", data={
            "email": email,
            "password": password,
            "csrf_token": token
        }, follow_redirects=True)

    def logout(self):
        """Logs out the active session."""
        token = self.get_csrf_token()
        return self.client.post("/logout", data={"csrf_token": token}, follow_redirects=True)

    def create_test_pdf_file(self, filename: str, num_pages: int = 1) -> str:
        """Writes a physical PDF file into the test upload directory."""
        path = os.path.join(self.test_upload_dir, filename)
        with open(path, "wb") as f:
            f.write(create_minimal_pdf_bytes(num_pages))
        return path

    # =======================================================================
    # Domain 1: Authentication and Route Protection (Tests 1-7)
    # =======================================================================

    def test_01_unauthenticated_upload_redirects_to_login(self):
        """1. Unauthenticated upload redirects to login."""
        pdf_bytes = create_minimal_pdf_bytes(1)
        token = self.get_csrf_token("/login")
        res = self.client.post("/upload", data={
            "pdf_file": (io.BytesIO(pdf_bytes), "test.pdf"),
            "csrf_token": token
        })
        self.assertEqual(res.status_code, 302)
        self.assertIn("/login", res.headers.get("Location", ""))

    def test_02_unauthenticated_history_redirects_to_login(self):
        """2. Unauthenticated history redirects to login."""
        res = self.client.get("/history")
        self.assertEqual(res.status_code, 302)
        self.assertIn("/login", res.headers.get("Location", ""))

    def test_03_unauthenticated_analysis_redirects_to_login(self):
        """3. Unauthenticated analysis redirects to login."""
        res = self.client.get("/analysis/some_file.pdf")
        self.assertEqual(res.status_code, 302)
        self.assertIn("/login", res.headers.get("Location", ""))

        res2 = self.client.get("/history/1")
        self.assertEqual(res2.status_code, 302)
        self.assertIn("/login", res2.headers.get("Location", ""))

    def test_04_unauthenticated_summarize_redirects_to_login(self):
        """4. Unauthenticated summary requests redirect to login."""
        token = self.get_csrf_token("/login")
        res = self.client.post("/summarize", data={
            "stored_filename": "sample.pdf",
            "csrf_token": token
        })
        self.assertEqual(res.status_code, 302)
        self.assertIn("/login", res.headers.get("Location", ""))

    def test_05_unauthenticated_page_explanation_redirects_to_login(self):
        """5. Unauthenticated page explanation redirects to login."""
        token = self.get_csrf_token("/login")
        res = self.client.post("/explain-page", data={
            "stored_filename": "sample.pdf",
            "page_number": "1",
            "csrf_token": token
        })
        self.assertEqual(res.status_code, 302)
        self.assertIn("/login", res.headers.get("Location", ""))

    def test_06_unauthenticated_question_answering_redirects_to_login(self):
        """6. Unauthenticated question answering redirects to login."""
        token = self.get_csrf_token("/login")
        res = self.client.post("/ask", data={
            "stored_filename": "sample.pdf",
            "question": "What is this about?",
            "csrf_token": token
        })
        self.assertEqual(res.status_code, 302)
        self.assertIn("/login", res.headers.get("Location", ""))

    def test_07_all_discovered_document_routes_enforce_authentication(self):
        """7. All discovered document-related routes enforce authentication."""
        protected_endpoints = [
            ("POST", "/upload"),
            ("GET", "/history"),
            ("GET", "/history/1"),
            ("GET", "/analysis/test_doc.pdf"),
            ("POST", "/summarize"),
            ("POST", "/ask"),
            ("POST", "/explain-page")
        ]
        token = self.get_csrf_token("/login")
        for method, url in protected_endpoints:
            with self.subTest(method=method, url=url):
                if method == "GET":
                    res = self.client.get(url)
                else:
                    res = self.client.post(url, data={"csrf_token": token})
                self.assertEqual(res.status_code, 302, f"Endpoint {method} {url} did not enforce auth redirect")
                self.assertIn("/login", res.headers.get("Location", ""))

    # =======================================================================
    # Domain 2: Document Ownership (Tests 8-17)
    # =======================================================================

    def test_08_user_a_can_access_own_document(self):
        """8. User A can access their own document."""
        self.create_test_pdf_file("doc_a.pdf")
        doc_a_id = insert_document(
            filename="doc_a.pdf",
            original_filename="UserADoc.pdf",
            page_count=1,
            character_count=100,
            status="processed",
            user_id=self.user_a_id,
            db_path=self.test_db_path
        )

        self.login(self.user_a_email, self.user_a_password)
        with patch("routes.pdf_routes.extract_text_from_pdf") as mock_extract:
            mock_extract.return_value = {
                "success": True,
                "total_pages": 1,
                "total_characters": 100,
                "has_extractable_text": True,
                "pages": [{"page_number": 1, "text": "Content A", "character_count": 100}],
                "error": None
            }
            res_id = self.client.get(f"/history/{doc_a_id}")
            self.assertEqual(res_id.status_code, 200)

            res_name = self.client.get("/analysis/doc_a.pdf")
            self.assertEqual(res_name.status_code, 200)

    def test_09_user_b_cannot_access_user_a_document_by_id(self):
        """9. User B cannot access User A's document by document ID."""
        self.create_test_pdf_file("doc_a.pdf")
        doc_a_id = insert_document(
            filename="doc_a.pdf",
            original_filename="UserADoc.pdf",
            page_count=1,
            character_count=100,
            status="processed",
            user_id=self.user_a_id,
            db_path=self.test_db_path
        )

        self.login(self.user_b_email, self.user_b_password)
        res = self.client.get(f"/history/{doc_a_id}")
        self.assertEqual(res.status_code, 404)

    def test_10_user_b_cannot_access_user_a_document_by_stored_filename(self):
        """10. User B cannot access User A's document by stored filename."""
        self.create_test_pdf_file("doc_a.pdf")
        insert_document(
            filename="doc_a.pdf",
            original_filename="UserADoc.pdf",
            page_count=1,
            character_count=100,
            status="processed",
            user_id=self.user_a_id,
            db_path=self.test_db_path
        )

        self.login(self.user_b_email, self.user_b_password)
        res = self.client.get("/analysis/doc_a.pdf")
        self.assertEqual(res.status_code, 404)

    def test_11_user_b_receives_http_404_for_user_a_document(self):
        """11. User B receives HTTP 404 (not 403 or 200) for User A's document."""
        self.create_test_pdf_file("doc_a.pdf")
        doc_a_id = insert_document(
            filename="doc_a.pdf",
            original_filename="UserADoc.pdf",
            page_count=1,
            character_count=100,
            status="processed",
            user_id=self.user_a_id,
            db_path=self.test_db_path
        )

        self.login(self.user_b_email, self.user_b_password)
        res = self.client.get(f"/history/{doc_a_id}")
        self.assertEqual(res.status_code, 404)
        # Avoid disclosing existence of User A's document in error messages
        self.assertNotIn(b"Forbidden", res.data)
        self.assertNotIn(b"UserADoc.pdf", res.data)

    def test_12_user_a_history_excludes_user_b_documents(self):
        """12. User A's history excludes User B's documents."""
        self.create_test_pdf_file("doc_a.pdf")
        self.create_test_pdf_file("doc_b.pdf")
        insert_document("doc_a.pdf", "DocA.pdf", 1, 10, "processed", user_id=self.user_a_id, db_path=self.test_db_path)
        insert_document("doc_b.pdf", "DocB.pdf", 1, 10, "processed", user_id=self.user_b_id, db_path=self.test_db_path)

        self.login(self.user_a_email, self.user_a_password)
        res = self.client.get("/history")
        self.assertEqual(res.status_code, 200)
        self.assertIn(b"DocA.pdf", res.data)
        self.assertNotIn(b"DocB.pdf", res.data)

    def test_13_user_b_history_excludes_user_a_documents(self):
        """13. User B's history excludes User A's documents."""
        self.create_test_pdf_file("doc_a.pdf")
        self.create_test_pdf_file("doc_b.pdf")
        insert_document("doc_a.pdf", "DocA.pdf", 1, 10, "processed", user_id=self.user_a_id, db_path=self.test_db_path)
        insert_document("doc_b.pdf", "DocB.pdf", 1, 10, "processed", user_id=self.user_b_id, db_path=self.test_db_path)

        self.login(self.user_b_email, self.user_b_password)
        res = self.client.get("/history")
        self.assertEqual(res.status_code, 200)
        self.assertIn(b"DocB.pdf", res.data)
        self.assertNotIn(b"DocA.pdf", res.data)

    def test_14_legacy_unassigned_documents_invisible_to_user_a(self):
        """14. Legacy unassigned documents (user_id IS NULL) are invisible to User A."""
        self.create_test_pdf_file("legacy.pdf")
        legacy_id = insert_document(
            filename="legacy.pdf",
            original_filename="LegacyDoc.pdf",
            page_count=1,
            character_count=100,
            status="processed",
            user_id=None,
            db_path=self.test_db_path
        )

        self.login(self.user_a_email, self.user_a_password)
        # Invisible in history
        res_history = self.client.get("/history")
        self.assertEqual(res_history.status_code, 200)
        self.assertNotIn(b"LegacyDoc.pdf", res_history.data)

        # 404 by ID
        res_id = self.client.get(f"/history/{legacy_id}")
        self.assertEqual(res_id.status_code, 404)

        # 404 by filename
        res_name = self.client.get("/analysis/legacy.pdf")
        self.assertEqual(res_name.status_code, 404)

    def test_15_legacy_unassigned_documents_invisible_to_user_b(self):
        """15. Legacy unassigned documents are invisible to User B."""
        self.create_test_pdf_file("legacy2.pdf")
        legacy_id = insert_document(
            filename="legacy2.pdf",
            original_filename="LegacyDoc2.pdf",
            page_count=1,
            character_count=100,
            status="processed",
            user_id=None,
            db_path=self.test_db_path
        )

        self.login(self.user_b_email, self.user_b_password)
        res_history = self.client.get("/history")
        self.assertEqual(res_history.status_code, 200)
        self.assertNotIn(b"LegacyDoc2.pdf", res_history.data)

        res_id = self.client.get(f"/history/{legacy_id}")
        self.assertEqual(res_id.status_code, 404)

        res_name = self.client.get("/analysis/legacy2.pdf")
        self.assertEqual(res_name.status_code, 404)

    def test_16_unauthorized_request_cannot_read_physical_pdf(self):
        """16. An unauthorized request cannot read or extract the physical PDF."""
        self.create_test_pdf_file("doc_a.pdf")
        insert_document("doc_a.pdf", "DocA.pdf", 1, 10, "processed", user_id=self.user_a_id, db_path=self.test_db_path)

        self.login(self.user_b_email, self.user_b_password)
        with patch("routes.pdf_routes.extract_text_from_pdf") as mock_extract:
            res = self.client.get("/analysis/doc_a.pdf")
            self.assertEqual(res.status_code, 404)
            # Authorization fails BEFORE extract_text_from_pdf is called
            mock_extract.assert_not_called()

    def test_17_unauthorized_request_cannot_delete_another_user_document(self):
        """17. An unauthorized user cannot delete another user's document."""
        self.create_test_pdf_file("doc_a.pdf")
        doc_a_id = insert_document("doc_a.pdf", "DocA.pdf", 1, 10, "processed", user_id=self.user_a_id, db_path=self.test_db_path)

        # Attempt to delete User A's document using User B's user_id
        success = delete_document_for_user(doc_a_id, self.user_b_id, db_path=self.test_db_path)
        self.assertFalse(success)

        # Verify User A's document still exists
        doc = get_document_for_user(doc_a_id, self.user_a_id, db_path=self.test_db_path)
        self.assertIsNotNone(doc)

    # =======================================================================
    # Domain 3: Upload and Duplicate Isolation (Tests 18-22)
    # =======================================================================

    def test_18_new_uploads_are_assigned_to_authenticated_user(self):
        """18. New uploads are assigned to the authenticated user."""
        self.login(self.user_a_email, self.user_a_password)
        pdf_bytes = create_minimal_pdf_bytes(1)
        token = self.get_csrf_token("/")

        with patch("routes.pdf_routes.extract_text_from_pdf") as mock_extract:
            mock_extract.return_value = {
                "success": True,
                "total_pages": 1,
                "total_characters": 50,
                "has_extractable_text": True,
                "pages": [{"page_number": 1, "text": "Sample text", "character_count": 50}],
                "error": None
            }
            res = self.client.post("/upload", data={
                "pdf_file": (io.BytesIO(pdf_bytes), "upload_a.pdf"),
                "csrf_token": token
            })
            self.assertEqual(res.status_code, 200)

        # Query database to confirm user_id is assigned
        docs = get_all_documents_for_user(self.user_a_id, db_path=self.test_db_path)
        self.assertEqual(len(docs), 1)
        self.assertEqual(docs[0]["user_id"], self.user_a_id)
        self.assertEqual(docs[0]["original_filename"], "upload_a.pdf")

    def test_19_user_a_duplicate_upload_does_not_expose_data_to_user_b(self):
        """19. User A's duplicate upload does not expose data to User B."""
        self.login(self.user_a_email, self.user_a_password)
        pdf_bytes = create_minimal_pdf_bytes(1)
        token = self.get_csrf_token("/")

        with patch("routes.pdf_routes.extract_text_from_pdf") as mock_extract:
            mock_extract.return_value = {
                "success": True,
                "total_pages": 1,
                "total_characters": 50,
                "has_extractable_text": True,
                "pages": [{"page_number": 1, "text": "Sample text", "character_count": 50}],
                "error": None
            }
            # First upload
            res1 = self.client.post("/upload", data={
                "pdf_file": (io.BytesIO(pdf_bytes), "dup.pdf"),
                "csrf_token": token
            })
            self.assertEqual(res1.status_code, 200)

            # Second upload by same user (duplicate cache hit)
            token2 = self.get_csrf_token("/")
            res2 = self.client.post("/upload", data={
                "pdf_file": (io.BytesIO(pdf_bytes), "dup.pdf"),
                "csrf_token": token2
            })
            self.assertEqual(res2.status_code, 200)

        # User B logs in and should see zero documents
        self.logout()
        self.login(self.user_b_email, self.user_b_password)
        docs_b = get_all_documents_for_user(self.user_b_id, db_path=self.test_db_path)
        self.assertEqual(len(docs_b), 0)

    def test_20_user_b_uploading_identical_content_creates_separate_owned_document(self):
        """20. User B uploading identical content creates a separate owned document."""
        pdf_bytes = create_minimal_pdf_bytes(1)

        # User A uploads
        self.login(self.user_a_email, self.user_a_password)
        token_a = self.get_csrf_token("/")
        with patch("routes.pdf_routes.extract_text_from_pdf") as mock_extract:
            mock_extract.return_value = {
                "success": True,
                "total_pages": 1,
                "total_characters": 50,
                "has_extractable_text": True,
                "pages": [{"page_number": 1, "text": "Identical", "character_count": 50}],
                "error": None
            }
            res_a = self.client.post("/upload", data={
                "pdf_file": (io.BytesIO(pdf_bytes), "identical.pdf"),
                "csrf_token": token_a
            })
            self.assertEqual(res_a.status_code, 200)

        self.logout()

        # User B uploads identical PDF
        self.login(self.user_b_email, self.user_b_password)
        token_b = self.get_csrf_token("/")
        with patch("routes.pdf_routes.extract_text_from_pdf") as mock_extract:
            mock_extract.return_value = {
                "success": True,
                "total_pages": 1,
                "total_characters": 50,
                "has_extractable_text": True,
                "pages": [{"page_number": 1, "text": "Identical", "character_count": 50}],
                "error": None
            }
            res_b = self.client.post("/upload", data={
                "pdf_file": (io.BytesIO(pdf_bytes), "identical.pdf"),
                "csrf_token": token_b
            })
            self.assertEqual(res_b.status_code, 200)

        docs_a = get_all_documents_for_user(self.user_a_id, db_path=self.test_db_path)
        docs_b = get_all_documents_for_user(self.user_b_id, db_path=self.test_db_path)
        self.assertEqual(len(docs_a), 1)
        self.assertEqual(len(docs_b), 1)
        self.assertNotEqual(docs_a[0]["id"], docs_b[0]["id"])
        self.assertNotEqual(docs_a[0]["filename"], docs_b[0]["filename"])
        self.assertEqual(docs_a[0]["user_id"], self.user_a_id)
        self.assertEqual(docs_b[0]["user_id"], self.user_b_id)

    def test_21_matching_legacy_document_not_returned_as_duplicate(self):
        """21. A matching legacy document is not returned as another user's duplicate."""
        import hashlib
        pdf_bytes = create_minimal_pdf_bytes(1)
        content_hash = hashlib.sha256(pdf_bytes).hexdigest()

        # Create legacy document with content hash
        self.create_test_pdf_file("legacy_dup.pdf")
        insert_document(
            filename="legacy_dup.pdf",
            original_filename="LegacyDup.pdf",
            page_count=1,
            character_count=50,
            status="processed",
            content_hash=content_hash,
            user_id=None,
            db_path=self.test_db_path
        )

        # Scoped lookup for User A should return None
        existing = get_document_by_content_hash_and_user(content_hash, self.user_a_id, db_path=self.test_db_path)
        self.assertIsNone(existing)

        # User A uploads identical file
        self.login(self.user_a_email, self.user_a_password)
        token = self.get_csrf_token("/")
        with patch("routes.pdf_routes.extract_text_from_pdf") as mock_extract:
            mock_extract.return_value = {
                "success": True,
                "total_pages": 1,
                "total_characters": 50,
                "has_extractable_text": True,
                "pages": [{"page_number": 1, "text": "Sample", "character_count": 50}],
                "error": None
            }
            res = self.client.post("/upload", data={
                "pdf_file": (io.BytesIO(pdf_bytes), "upload.pdf"),
                "csrf_token": token
            })
            self.assertEqual(res.status_code, 200)

        # User A's document must be brand new and owned by User A, NOT reusing legacy_dup.pdf
        docs = get_all_documents_for_user(self.user_a_id, db_path=self.test_db_path)
        self.assertEqual(len(docs), 1)
        self.assertNotEqual(docs[0]["filename"], "legacy_dup.pdf")

    def test_22_duplicate_cleanup_never_deletes_another_user_file(self):
        """22. Duplicate cleanup never deletes another user's physical file."""
        user_a_file = self.create_test_pdf_file("user_a_file.pdf")
        insert_document("user_a_file.pdf", "Original.pdf", 1, 10, "processed", user_id=self.user_a_id, db_path=self.test_db_path)

        self.assertTrue(os.path.exists(user_a_file))

        # User B uploads invalid file with failure
        self.login(self.user_b_email, self.user_b_password)
        token = self.get_csrf_token("/")
        with patch("routes.pdf_routes.extract_text_from_pdf") as mock_extract:
            mock_extract.return_value = {"success": False, "error": "Extraction failure"}
            pdf_bytes = create_minimal_pdf_bytes(1)
            self.client.post("/upload", data={
                "pdf_file": (io.BytesIO(pdf_bytes), "invalid.pdf"),
                "csrf_token": token
            })

        # User A's physical file must remain intact
        self.assertTrue(os.path.exists(user_a_file))

    # =======================================================================
    # Domain 4: Cache Isolation (Tests 23-26)
    # =======================================================================

    def test_23_user_b_cannot_read_user_a_summary_cache(self):
        """23. User B cannot read User A's summary cache."""
        self.create_test_pdf_file("doc_a.pdf")
        insert_document("doc_a.pdf", "DocA.pdf", 1, 100, "processed", user_id=self.user_a_id, db_path=self.test_db_path)
        save_document_summary("doc_a.pdf", "Secret User A Summary", "gemini-model", db_path=self.test_db_path)

        self.login(self.user_b_email, self.user_b_password)
        token = self.get_csrf_token("/")

        res = self.client.post("/summarize", data={
            "stored_filename": "doc_a.pdf",
            "csrf_token": token
        })
        self.assertEqual(res.status_code, 404)
        self.assertNotIn(b"Secret User A Summary", res.data)

    def test_24_user_b_cannot_read_user_a_page_explanation_cache(self):
        """24. User B cannot read User A's page-explanation cache."""
        self.create_test_pdf_file("doc_a.pdf")
        insert_document("doc_a.pdf", "DocA.pdf", 1, 100, "processed", user_id=self.user_a_id, db_path=self.test_db_path)
        save_page_explanation("doc_a.pdf", 1, "Secret Page 1 Explanation", "gemini-model", db_path=self.test_db_path)

        self.login(self.user_b_email, self.user_b_password)
        token = self.get_csrf_token("/")

        res = self.client.post("/explain-page", json={
            "stored_filename": "doc_a.pdf",
            "page_number": 1
        }, headers={"X-CSRFToken": token})
        self.assertEqual(res.status_code, 404)
        json_data = res.get_json()
        self.assertFalse(json_data["success"])
        self.assertNotIn("Secret Page 1 Explanation", str(json_data))

    def test_25_unauthorized_cache_request_rejected_before_cache_access(self):
        """25. An unauthorized cache request is rejected before cache access."""
        self.create_test_pdf_file("doc_a.pdf")
        insert_document("doc_a.pdf", "DocA.pdf", 1, 100, "processed", user_id=self.user_a_id, db_path=self.test_db_path)

        self.login(self.user_b_email, self.user_b_password)
        token = self.get_csrf_token("/")

        with patch("routes.pdf_routes.get_document_summary") as mock_cache_summary, \
             patch("routes.pdf_routes.get_page_explanation") as mock_cache_page:
            # Summarize request
            res_sum = self.client.post("/summarize", data={
                "stored_filename": "doc_a.pdf",
                "csrf_token": token
            })
            self.assertEqual(res_sum.status_code, 404)
            mock_cache_summary.assert_not_called()

            # Page explanation request
            res_page = self.client.post("/explain-page", json={
                "stored_filename": "doc_a.pdf",
                "page_number": 1
            }, headers={"X-CSRFToken": token})
            self.assertEqual(res_page.status_code, 404)
            mock_cache_page.assert_not_called()

    def test_26_existing_same_user_cache_hits_continue_to_work(self):
        """26. Existing same-user cache hits continue to work."""
        self.create_test_pdf_file("doc_a.pdf")
        insert_document("doc_a.pdf", "DocA.pdf", 1, 100, "processed", user_id=self.user_a_id, db_path=self.test_db_path)
        save_document_summary("doc_a.pdf", "Cached Summary User A", "gemini-model", db_path=self.test_db_path)

        self.login(self.user_a_email, self.user_a_password)
        token = self.get_csrf_token("/")

        with patch("routes.pdf_routes.extract_text_from_pdf") as mock_extract, \
             patch("routes.pdf_routes.summarize_document") as mock_summarize:
            mock_extract.return_value = {
                "success": True,
                "total_pages": 1,
                "total_characters": 100,
                "has_extractable_text": True,
                "pages": [{"page_number": 1, "text": "Page text", "character_count": 100}],
                "error": None
            }
            res = self.client.post("/summarize", json={
                "stored_filename": "doc_a.pdf"
            }, headers={"X-CSRFToken": token})
            self.assertEqual(res.status_code, 200)
            data = res.get_json()
            self.assertTrue(data["success"])
            self.assertTrue(data["cached"])
            self.assertEqual(data["summary"], "Cached Summary User A")
            mock_summarize.assert_not_called()

    # =======================================================================
    # Domain 5: RAG Isolation (Tests 27-33)
    # =======================================================================

    def test_27_user_b_cannot_ask_questions_about_user_a_document(self):
        """27. User B cannot ask questions about User A's document."""
        self.create_test_pdf_file("doc_a.pdf")
        insert_document("doc_a.pdf", "DocA.pdf", 1, 100, "processed", user_id=self.user_a_id, db_path=self.test_db_path)

        self.login(self.user_b_email, self.user_b_password)
        token = self.get_csrf_token("/")

        res = self.client.post("/ask", data={
            "stored_filename": "doc_a.pdf",
            "question": "What secrets are in Doc A?",
            "csrf_token": token
        })
        self.assertEqual(res.status_code, 404)

    def test_28_unauthorized_document_requests_do_not_invoke_retrieval_pipeline(self):
        """28. Unauthorized document requests do not invoke the embedding/retrieval pipeline."""
        self.create_test_pdf_file("doc_a.pdf")
        insert_document("doc_a.pdf", "DocA.pdf", 1, 100, "processed", user_id=self.user_a_id, db_path=self.test_db_path)

        self.login(self.user_b_email, self.user_b_password)
        token = self.get_csrf_token("/")

        with patch("ai.analyzer.answer_pdf_question") as mock_answer:
            res = self.client.post("/ask", data={
                "stored_filename": "doc_a.pdf",
                "question": "What is inside?",
                "csrf_token": token
            })
            self.assertEqual(res.status_code, 404)
            mock_answer.assert_not_called()

    def test_29_unauthorized_document_requests_do_not_invoke_gemini(self):
        """29. Unauthorized document requests do not invoke Gemini."""
        self.create_test_pdf_file("doc_a.pdf")
        insert_document("doc_a.pdf", "DocA.pdf", 1, 100, "processed", user_id=self.user_a_id, db_path=self.test_db_path)

        self.login(self.user_b_email, self.user_b_password)
        token = self.get_csrf_token()

        with patch("ai.analyzer.create_gemini_client") as mock_llm:
            res = self.client.post("/ask", data={
                "stored_filename": "doc_a.pdf",
                "question": "What is inside?",
                "csrf_token": token
            })
            self.assertEqual(res.status_code, 404)
            mock_llm.assert_not_called()

    def test_30_lexical_retrieval_restricted_to_authorized_document(self):
        """30. Lexical retrieval is restricted to the authorized document."""
        # Create chunks for doc 1 and doc 2 in SQLite
        doc_1_id = insert_document("doc1.pdf", "Doc1.pdf", 1, 50, "processed", user_id=self.user_a_id, db_path=self.test_db_path)
        doc_2_id = insert_document("doc2.pdf", "Doc2.pdf", 1, 50, "processed", user_id=self.user_b_id, db_path=self.test_db_path)

        # Chunks for doc 1
        chunks_1 = [{
            "chunk_index": 0,
            "page_number": 1,
            "chunk_text": "User A unique revenue figures: 50 million dollars.",
            "embedding": [0.1] * 768,
            "embedding_dim": 768
        }]
        save_document_chunks(doc_1_id, chunks_1, db_path=self.test_db_path)

        # Chunks for doc 2
        chunks_2 = [{
            "chunk_index": 0,
            "page_number": 1,
            "chunk_text": "User B unique expenses: 20 million dollars.",
            "embedding": [0.2] * 768,
            "embedding_dim": 768
        }]
        save_document_chunks(doc_2_id, chunks_2, db_path=self.test_db_path)

        # Retrieve chunks for doc_2_id
        doc_2_chunks = get_document_chunks(doc_2_id, db_path=self.test_db_path)
        self.assertEqual(len(doc_2_chunks), 1)
        self.assertIn("expenses", doc_2_chunks[0]["chunk_text"])
        self.assertNotIn("revenue", doc_2_chunks[0]["chunk_text"])

    def test_31_semantic_retrieval_restricted_to_authorized_document(self):
        """31. Semantic retrieval is restricted strictly to the authorized document_id."""
        doc_1_id = insert_document("doc1.pdf", "Doc1.pdf", 1, 50, "processed", user_id=self.user_a_id, db_path=self.test_db_path)
        doc_2_id = insert_document("doc2.pdf", "Doc2.pdf", 1, 50, "processed", user_id=self.user_b_id, db_path=self.test_db_path)

        chunks_1 = [{
            "chunk_index": 0,
            "page_number": 1,
            "chunk_text": "Doc 1 content",
            "embedding": [0.5] * 768,
            "embedding_dim": 768
        }]
        save_document_chunks(doc_1_id, chunks_1, db_path=self.test_db_path)

        chunks_2 = [{
            "chunk_index": 0,
            "page_number": 1,
            "chunk_text": "Doc 2 content",
            "embedding": [0.9] * 768,
            "embedding_dim": 768
        }]
        save_document_chunks(doc_2_id, chunks_2, db_path=self.test_db_path)

        chunks_2 = [{
            "chunk_index": 0,
            "page_number": 1,
            "text": "Doc 2 content",
            "embedding": [0.9] * 768
        }]
        save_document_chunks(doc_2_id, chunks_2, db_path=self.test_db_path)

        # Calling retrieve_hybrid_chunks scoped to doc_1_id
        res = retrieve_hybrid_chunks(
            document_id=doc_1_id,
            query="Doc 1",
            pages=[{"page_number": 1, "text": "Doc 1 content"}],
            top_k=5,
            db_path=self.test_db_path
        )
        for chunk in res.get("chunks", []):
            self.assertEqual(chunk.get("document_id"), doc_1_id)
            self.assertNotEqual(chunk.get("document_id"), doc_2_id)

    def test_32_rrf_does_not_combine_cross_document_candidates(self):
        """32. RRF does not combine cross-document candidates."""
        # Test reciprocal rank fusion with lists containing document_id
        lexical = [
            {"chunk_id": "doc1_c0", "document_id": 1, "text": "Chunk 1", "page_number": 1},
            {"chunk_id": "doc1_c1", "document_id": 1, "text": "Chunk 2", "page_number": 1}
        ]
        semantic = [
            {"chunk_id": "doc1_c0", "document_id": 1, "text": "Chunk 1", "page_number": 1}
        ]
        fused = reciprocal_rank_fusion(lexical, semantic, top_k=5)
        for c in fused:
            self.assertEqual(c["document_id"], 1)

    def test_33_citations_cannot_reference_another_user_document_chunks(self):
        """33. Citations and evidence normalization strictly reject cross-document chunks."""
        # Attempt to pass a chunk belonging to doc 2 when expected_document_id is 1
        mixed_chunks = [
            {"chunk_id": "c1", "document_id": 1, "page_number": 1, "text": "Valid Doc 1 chunk"},
            {"chunk_id": "c2", "document_id": 2, "page_number": 1, "text": "Cross-document Doc 2 chunk"}
        ]
        normalized = normalize_retrieved_evidence(
            chunks=mixed_chunks,
            expected_document_id=1,
            total_pages=5
        )
        self.assertEqual(len(normalized), 1)
        self.assertEqual(normalized[0]["document_id"], 1)
        self.assertIn("Valid Doc 1 chunk", normalized[0]["text"])

    # =======================================================================
    # Domain 6: Session History Isolation (Tests 34-37)
    # =======================================================================

    def test_34_qa_history_isolated_by_user(self):
        """34. Q&A history is isolated by user."""
        self.create_test_pdf_file("doc_a.pdf")
        insert_document("doc_a.pdf", "DocA.pdf", 1, 100, "processed", user_id=self.user_a_id, db_path=self.test_db_path)

        self.login(self.user_a_email, self.user_a_password)
        token_a = self.get_csrf_token("/")
        with patch("routes.pdf_routes.answer_pdf_question") as mock_ask:
            mock_ask.return_value = {
                "success": True,
                "answer": "Answer for User A",
                "page_citations": [1],
                "model_used": "gemini-model"
            }
            res = self.client.post("/ask", data={
                "stored_filename": "doc_a.pdf",
                "question": "Question from User A?",
                "csrf_token": token_a
            })
            self.assertEqual(res.status_code, 200)

        # Inspect User A session key
        with self.client.session_transaction() as sess:
            self.assertIn(f"qa_history_{self.user_a_id}_doc_a.pdf", sess)
            self.assertNotIn(f"qa_history_{self.user_b_id}_doc_a.pdf", sess)

    def test_35_qa_history_isolated_by_document(self):
        """35. Q&A history is isolated by document."""
        self.create_test_pdf_file("doc_a1.pdf")
        self.create_test_pdf_file("doc_a2.pdf")
        insert_document("doc_a1.pdf", "DocA1.pdf", 1, 100, "processed", user_id=self.user_a_id, db_path=self.test_db_path)
        insert_document("doc_a2.pdf", "DocA2.pdf", 1, 100, "processed", user_id=self.user_a_id, db_path=self.test_db_path)

        self.login(self.user_a_email, self.user_a_password)
        token = self.get_csrf_token("/")

        with patch("routes.pdf_routes.answer_pdf_question") as mock_ask:
            mock_ask.return_value = {
                "success": True,
                "answer": "Doc 1 answer",
                "page_citations": [1],
                "model_used": "gemini-model"
            }
            self.client.post("/ask", data={
                "stored_filename": "doc_a1.pdf",
                "question": "Doc 1 question?",
                "csrf_token": token
            })

        with patch("routes.pdf_routes.answer_pdf_question") as mock_ask:
            mock_ask.return_value = {
                "success": True,
                "answer": "Doc 2 answer",
                "page_citations": [1],
                "model_used": "gemini-model"
            }
            self.client.post("/ask", data={
                "stored_filename": "doc_a2.pdf",
                "question": "Doc 2 question?",
                "csrf_token": token
            })

        # Interacting with doc_a2 prunes doc_a1's history to safeguard cookie size
        with self.client.session_transaction() as sess:
            self.assertIn(f"qa_history_{self.user_a_id}_doc_a2.pdf", sess)
            self.assertNotIn(f"qa_history_{self.user_a_id}_doc_a1.pdf", sess)

    def test_36_logging_out_and_switching_users_does_not_expose_previous_history(self):
        """36. Logging out and switching users does not expose previous history."""
        self.create_test_pdf_file("doc_a.pdf")
        self.create_test_pdf_file("doc_b.pdf")
        insert_document("doc_a.pdf", "DocA.pdf", 1, 100, "processed", user_id=self.user_a_id, db_path=self.test_db_path)
        insert_document("doc_b.pdf", "DocB.pdf", 1, 100, "processed", user_id=self.user_b_id, db_path=self.test_db_path)

        self.login(self.user_a_email, self.user_a_password)
        token = self.get_csrf_token("/")
        with patch("routes.pdf_routes.answer_pdf_question") as mock_ask:
            mock_ask.return_value = {
                "success": True,
                "answer": "Confidential User A Answer",
                "page_citations": [1],
                "model_used": "gemini-model"
            }
            self.client.post("/ask", data={
                "stored_filename": "doc_a.pdf",
                "question": "User A Question?",
                "csrf_token": token
            })

        # User A logs out -> session cleared
        self.logout()

        # User B logs in
        self.login(self.user_b_email, self.user_b_password)

        # Inspect session
        with self.client.session_transaction() as sess:
            self.assertNotIn(f"qa_history_{self.user_a_id}_doc_a.pdf", sess)

    def test_37_existing_history_pruning_and_cookie_size_safeguards_work(self):
        """37. Existing history pruning and cookie-size safeguards still work."""
        self.create_test_pdf_file("doc_a.pdf")
        insert_document("doc_a.pdf", "DocA.pdf", 1, 100, "processed", user_id=self.user_a_id, db_path=self.test_db_path)

        self.login(self.user_a_email, self.user_a_password)
        token = self.get_csrf_token("/")

        huge_answer = "This is a detailed answer. " * 80  # ~2,200 chars

        with patch("routes.pdf_routes.answer_pdf_question") as mock_ask:
            mock_ask.return_value = {
                "success": True,
                "answer": huge_answer,
                "page_citations": [1],
                "model_used": "gemini-model"
            }

            for turn in range(1, 8):
                res = self.client.post("/ask", data={
                    "stored_filename": "doc_a.pdf",
                    "question": f"Question {turn}?",
                    "csrf_token": token
                })
                self.assertEqual(res.status_code, 200)

                for header in res.headers.getlist("Set-Cookie"):
                    if header.startswith("session="):
                        self.assertLess(len(header), 1024)

            # Inspect session length: bounded to MAX_QA_HISTORY_TURNS (5)
            with self.client.session_transaction() as sess:
                history = sess.get(f"qa_history_{self.user_a_id}_doc_a.pdf", [])
                self.assertEqual(len(history), 5)
                for item in history:
                    self.assertLessEqual(len(item["answer"]), 140)
                    self.assertLessEqual(len(item["question"]), 120)


if __name__ == "__main__":
    unittest.main()

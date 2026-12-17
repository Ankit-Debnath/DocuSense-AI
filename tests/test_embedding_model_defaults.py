"""
Focused Tests for Embedding Model Default Correction & Precedence
==================================================================
Verifies:
  1. Default embedding model is 'gemini-embedding-001' across constants and configuration.
  2. Explicit environment configuration overrides the default model.
  3. Flask application configuration retains higher precedence over environment and defaults.
  4. Existing documents indexed with 'gemini-embedding-001' are not unnecessarily reindexed.
  5. Documents indexed with a different model are recognized as stale.
  6. Failed reindexing preserves existing valid vectors in SQLite.
  7. Model mismatch prevents incompatible vector comparisons in retrieval.
"""

import os
import shutil
import tempfile
import unittest
from unittest.mock import patch, MagicMock

from app import create_app
from config import Config
from ai.llm_client import (
    DEFAULT_EMBEDDING_MODEL,
    get_embedding_model_name,
)
from ai.embedding_client import EmbeddingError
from ai.indexing_service import (
    get_document_indexing_status,
    ensure_document_indexed,
)
from ai.retrieval_service import retrieve_semantic_chunks
from database.db import get_db, init_db
from database.models import (
    create_user,
    insert_document,
    save_document_chunks,
    get_document_chunks,
    count_document_chunks,
)


class EmbeddingModelDefaultsTestCase(unittest.TestCase):
    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.upload_dir = os.path.join(self.test_dir, "uploads")
        self.instance_dir = os.path.join(self.test_dir, "instance")
        os.makedirs(self.upload_dir, exist_ok=True)
        os.makedirs(self.instance_dir, exist_ok=True)
        self.db_path = os.path.join(self.instance_dir, "test.db")
        init_db(self.db_path)

        # Seed test user and sample document
        self.user_id = create_user("embed_test@example.com", "Password123!", db_path=self.db_path)
        self.filename = "sample_test.pdf"
        self.pdf_path = os.path.join(self.upload_dir, self.filename)
        with open(self.pdf_path, "wb") as f:
            f.write(b"%PDF-1.4 dummy content for embedding tests\n")

        self.doc_id = insert_document(
            filename=self.filename,
            original_filename="sample.pdf",
            page_count=1,
            character_count=50,
            status="processed",
            content_hash="test_hash_embedding_001",
            user_id=self.user_id,
            db_path=self.db_path
        )

        class TestAppConfig(Config):
            TESTING = True
            WTF_CSRF_ENABLED = False
            DATABASE_PATH = self.db_path
            UPLOAD_FOLDER = self.upload_dir
            SECRET_KEY = "test-secret-key-embedding-defaults"

        self.app = create_app(TestAppConfig)

    def tearDown(self):
        shutil.rmtree(self.test_dir, ignore_errors=True)

    # =========================================================================
    # 1. Default Embedding Model Verification
    # =========================================================================

    def test_default_embedding_model_is_gemini_embedding_001(self):
        """Default embedding model must be 'gemini-embedding-001' across constants and resolution."""
        self.assertEqual(DEFAULT_EMBEDDING_MODEL, "gemini-embedding-001")

        # When all layers (Flask, environ, .env) are unset, get_embedding_model_name returns default
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("EMBEDDING_MODEL", None)
            with patch("ai.llm_client._get_from_env_file", return_value=None):
                model = get_embedding_model_name()
                self.assertEqual(model, "gemini-embedding-001")

    # =========================================================================
    # 2. Environment Configuration Override
    # =========================================================================

    def test_explicit_environment_configuration_overrides_default(self):
        """Explicit os.environ['EMBEDDING_MODEL'] overrides the default model."""
        with patch.dict(os.environ, {"EMBEDDING_MODEL": "custom-gemini-embed-override"}):
            with patch("ai.llm_client._get_from_env_file", return_value=None):
                model = get_embedding_model_name()
                self.assertEqual(model, "custom-gemini-embed-override")

    # =========================================================================
    # 3. Flask Configuration Precedence
    # =========================================================================

    def test_flask_configuration_retains_higher_precedence(self):
        """current_app.config['EMBEDDING_MODEL'] takes precedence over environ and defaults."""
        with patch.dict(os.environ, {"EMBEDDING_MODEL": "environ-level-model"}):
            self.app.config["EMBEDDING_MODEL"] = "flask-app-level-model"
            with self.app.app_context():
                model = get_embedding_model_name()
                self.assertEqual(model, "flask-app-level-model")

    # =========================================================================
    # 4. Existing Documents Indexed with gemini-embedding-001 Not Re-indexed
    # =========================================================================

    def test_existing_documents_indexed_with_gemini_embedding_001_not_reindexed(self):
        """Documents already indexed with gemini-embedding-001 must reuse the index without reindexing."""
        initial_chunks = [
            {
                "chunk_index": 0,
                "page_number": 1,
                "chunk_text": "First chunk content.",
                "char_count": 20,
                "embedding": [0.1, 0.2, 0.3],
                "embedding_dim": 3,
                "embedding_model": "gemini-embedding-001"
            }
        ]
        save_document_chunks(self.doc_id, initial_chunks, db_path=self.db_path)

        # Confirm indexing status: matching model -> not stale
        with patch("ai.indexing_service.get_embedding_model_name", return_value="gemini-embedding-001"):
            status = get_document_indexing_status(self.doc_id, db_path=self.db_path)
            self.assertTrue(status["indexed"])
            self.assertFalse(status["is_stale"])
            self.assertEqual(status["stored_model"], "gemini-embedding-001")
            self.assertEqual(status["target_model"], "gemini-embedding-001")

            with patch("ai.indexing_service.index_document") as mock_index:
                res = ensure_document_indexed(
                    self.doc_id,
                    file_path=self.pdf_path,
                    db_path=self.db_path
                )
                self.assertTrue(res["indexed"])
                self.assertFalse(res["freshly_indexed"])
                self.assertEqual(res["chunk_count"], 1)
                # index_document must NOT be called
                mock_index.assert_not_called()

    # =========================================================================
    # 5. Documents Indexed with Different Model Recognized as Stale
    # =========================================================================

    def test_documents_indexed_with_different_model_recognized_as_stale(self):
        """Documents stored with an older or different model are detected as stale."""
        older_chunks = [
            {
                "chunk_index": 0,
                "page_number": 1,
                "chunk_text": "Legacy chunk content.",
                "char_count": 21,
                "embedding": [0.4, 0.5, 0.6],
                "embedding_dim": 3,
                "embedding_model": "legacy-embedding-model-v0"
            }
        ]
        save_document_chunks(self.doc_id, older_chunks, db_path=self.db_path)

        with patch("ai.indexing_service.get_embedding_model_name", return_value="gemini-embedding-001"):
            status = get_document_indexing_status(self.doc_id, db_path=self.db_path)
            self.assertTrue(status["indexed"])
            self.assertTrue(status["is_stale"])
            self.assertEqual(status["stored_model"], "legacy-embedding-model-v0")
            self.assertEqual(status["target_model"], "gemini-embedding-001")

    # =========================================================================
    # 6. Failed Reindexing Preserves Existing Valid Vectors
    # =========================================================================

    def test_failed_reindexing_preserves_existing_valid_vectors(self):
        """When reindexing fails during embedding generation, previous valid vectors remain intact."""
        original_vectors = [0.123, 0.456, 0.789]
        initial_chunks = [
            {
                "chunk_index": 0,
                "page_number": 1,
                "chunk_text": "Original protected chunk.",
                "char_count": 25,
                "embedding": original_vectors,
                "embedding_dim": 3,
                "embedding_model": "gemini-embedding-001"
            }
        ]
        save_document_chunks(self.doc_id, initial_chunks, db_path=self.db_path)

        # Trigger reindexing to a new model, but simulate embedding API failure
        with patch("ai.indexing_service.extract_text_from_pdf", return_value={"success": True, "pages": [{"page_number": 1, "text": "Page text"}], "total_characters": 9}), \
             patch("ai.indexing_service.chunk_extracted_pages", return_value=[{"chunk_index": 0, "page_number": 1, "text": "Page text", "char_count": 9}]), \
             patch("ai.indexing_service.embed_documents", side_effect=EmbeddingError("API Quota Exceeded")):
            res = ensure_document_indexed(
                self.doc_id,
                file_path=self.pdf_path,
                model_name="new-experimental-embedding-model",
                db_path=self.db_path
            )
            self.assertFalse(res["indexed"])
            self.assertIn("API Quota Exceeded", str(res.get("error")))

        # Verify SQLite vector state: previous valid chunks must still exist untouched
        stored = get_document_chunks(self.doc_id, db_path=self.db_path)
        self.assertEqual(len(stored), 1)
        self.assertEqual(stored[0]["embedding_model"], "gemini-embedding-001")
        self.assertEqual(stored[0]["chunk_text"], "Original protected chunk.")

    # =========================================================================
    # 7. Model Mismatch Prevents Incompatible Vector Comparisons
    # =========================================================================

    def test_model_mismatch_prevents_incompatible_vector_comparisons(self):
        """retrieve_semantic_chunks must reject semantic comparisons when models mismatch."""
        initial_chunks = [
            {
                "chunk_index": 0,
                "page_number": 1,
                "chunk_text": "Semantic document text.",
                "char_count": 23,
                "embedding": [0.8, 0.6],
                "embedding_dim": 2,
                "embedding_model": "gemini-embedding-001"
            }
        ]
        save_document_chunks(self.doc_id, initial_chunks, db_path=self.db_path)

        # Query embedding generated with an incompatible model name
        with patch("ai.retrieval_service.embed_query", return_value=[0.8, 0.6]):
            results = retrieve_semantic_chunks(
                document_id=self.doc_id,
                query="test query",
                top_k=2,
                model_name="incompatible-different-model",
                db_path=self.db_path
            )
            # Mismatch between stored 'gemini-embedding-001' and query 'incompatible-different-model' must return []
            self.assertEqual(results, [])


if __name__ == "__main__":
    unittest.main()

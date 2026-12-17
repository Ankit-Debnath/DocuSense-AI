"""
Regression Tests for Embedding Model Mismatch Detection, Atomic Re-Indexing,
Index Preservation on Failure, and Concurrency Controls.
"""

import os
import shutil
import tempfile
import threading
import time
import unittest
from unittest.mock import patch, MagicMock

from database.db import init_db
from database.models import (
    insert_document,
    save_document_chunks,
    get_document_chunks,
    count_document_chunks,
    get_document_embedding_model,
    deserialize_embedding,
    serialize_embedding
)
from ai.indexing_service import (
    get_document_indexing_status,
    ensure_document_indexed,
    index_document,
    _get_document_lock
)
from ai.embedding_client import EmbeddingError
from ai.retrieval_service import retrieve_semantic_chunks, retrieve_hybrid_chunks


def create_sample_pdf_bytes(text: str = "Apollo 11 landed on the moon on July 20, 1969.") -> bytes:
    """Creates a valid PDF binary with extractable text."""
    pdf_content = f"""%PDF-1.4
1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj
2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj
3 0 obj << /Type /Page /Parent 2 0 R /Resources << /Font << /F1 4 0 R >> >> /MediaBox [0 0 612 792] /Contents 5 0 R >> endobj
4 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj
5 0 obj << /Length {len(text) + 20} >> stream
BT
/F1 20 Tf
50 700 Td
({text}) Tj
ET
endstream
endobj
xref
0 6
0000000000 65535 f
0000000009 00000 n
0000000058 00000 n
0000000115 00000 n
0000000262 00000 n
0000000341 00000 n
trailer << /Root 1 0 R /Size 6 >>
startxref
450
%%EOF"""
    return pdf_content.encode("latin-1")


class ReindexingRegressionTestCase(unittest.TestCase):
    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.db_path = os.path.join(self.test_dir, "test_reindexing.db")
        init_db(self.db_path)

        self.upload_dir = os.path.join(self.test_dir, "uploads")
        os.makedirs(self.upload_dir, exist_ok=True)

        self.pdf_filename = "test_doc.pdf"
        self.pdf_path = os.path.join(self.upload_dir, self.pdf_filename)
        with open(self.pdf_path, "wb") as f:
            f.write(create_sample_pdf_bytes("DocuSense AI provides intelligent document analysis and RAG capabilities."))

        self.doc_id = insert_document(
            filename=self.pdf_filename,
            original_filename="original_test.pdf",
            page_count=1,
            character_count=70,
            status="processed",
            content_hash="reindex_test_hash_1",
            db_path=self.db_path
        )

        # Baseline chunks stored with model 'gemini-embedding-001'
        self.initial_chunks = [
            {
                "chunk_index": 0,
                "page_number": 1,
                "chunk_text": "DocuSense AI provides intelligent document analysis.",
                "char_count": 52,
                "embedding": [0.9, 0.1],
                "embedding_dim": 2,
                "embedding_model": "gemini-embedding-001"
            },
            {
                "chunk_index": 1,
                "page_number": 1,
                "chunk_text": "RAG capabilities enable semantic question answering.",
                "char_count": 52,
                "embedding": [0.1, 0.9],
                "embedding_dim": 2,
                "embedding_model": "gemini-embedding-001"
            }
        ]
        save_document_chunks(self.doc_id, self.initial_chunks, db_path=self.db_path)

    def tearDown(self):
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def test_matching_embedding_model_reuses_index_without_reindexing(self):
        """When stored model matches target model, existing index must be reused without re-indexing."""
        status = get_document_indexing_status(
            self.doc_id,
            target_model="gemini-embedding-001",
            db_path=self.db_path
        )
        self.assertTrue(status["indexed"])
        self.assertFalse(status["is_stale"])
        self.assertEqual(status["chunk_count"], 2)
        self.assertEqual(status["stored_model"], "gemini-embedding-001")

        with patch("ai.indexing_service.index_document") as mock_index:
            res = ensure_document_indexed(
                self.doc_id,
                file_path=self.pdf_path,
                model_name="gemini-embedding-001",
                db_path=self.db_path
            )
            self.assertTrue(res["indexed"])
            self.assertFalse(res["freshly_indexed"])
            self.assertEqual(res["chunk_count"], 2)
            mock_index.assert_not_called()

    def test_different_embedding_model_detected_as_stale(self):
        """When stored model differs from target model, index must be flagged as stale."""
        status = get_document_indexing_status(
            self.doc_id,
            target_model="text-embedding-004",
            db_path=self.db_path
        )
        self.assertTrue(status["indexed"])
        self.assertTrue(status["is_stale"])
        self.assertEqual(status["stored_model"], "gemini-embedding-001")
        self.assertEqual(status["target_model"], "text-embedding-004")

    def test_reindexing_after_model_change(self):
        """When target model changes, ensure_document_indexed must re-index atomically with new model."""
        new_model = "text-embedding-004"
        mock_chunks = [
            {"chunk_index": 0, "page_number": 1, "text": "Chunk 0 text", "char_count": 12},
            {"chunk_index": 1, "page_number": 1, "text": "Chunk 1 text", "char_count": 12}
        ]
        new_embeddings = [
            [0.5, 0.5, 0.707],
            [0.1, 0.2, 0.9]
        ]

        with patch("ai.indexing_service.chunk_extracted_pages", return_value=mock_chunks), \
             patch("ai.indexing_service.embed_documents", return_value=new_embeddings):
            res = ensure_document_indexed(
                self.doc_id,
                file_path=self.pdf_path,
                model_name=new_model,
                db_path=self.db_path
            )
            self.assertTrue(res["indexed"])
            self.assertTrue(res["freshly_indexed"])
            self.assertIsNone(res.get("error"))

        # Verify database chunks now have new model and dimension
        stored_chunks = get_document_chunks(self.doc_id, db_path=self.db_path)
        self.assertEqual(len(stored_chunks), 2)
        for chunk in stored_chunks:
            self.assertEqual(chunk["embedding_model"], new_model)
            self.assertEqual(chunk["embedding_dim"], 3)
            recovered = deserialize_embedding(chunk["embedding"])
            self.assertEqual(len(recovered), 3)

        # Status check for new model must now be not stale
        new_status = get_document_indexing_status(self.doc_id, target_model=new_model, db_path=self.db_path)
        self.assertTrue(new_status["indexed"])
        self.assertFalse(new_status["is_stale"])
        self.assertEqual(new_status["stored_model"], new_model)

    def test_embedding_generation_failure_preserves_previous_valid_index(self):
        """If embedding generation fails during re-indexing, the previous valid index must be preserved."""
        failing_model = "text-embedding-004"
        mock_chunks = [
            {"chunk_index": 0, "page_number": 1, "text": "Chunk 0 text", "char_count": 12},
            {"chunk_index": 1, "page_number": 1, "text": "Chunk 1 text", "char_count": 12}
        ]

        with patch("ai.indexing_service.chunk_extracted_pages", return_value=mock_chunks), \
             patch("ai.indexing_service.embed_documents", side_effect=EmbeddingError("API quota exhausted: 429")):
            res = ensure_document_indexed(
                self.doc_id,
                file_path=self.pdf_path,
                model_name=failing_model,
                db_path=self.db_path
            )
            self.assertFalse(res["indexed"])
            self.assertIn("Embedding generation failed", res.get("error", ""))

        # Verify SQLite still has the original chunks intact
        stored_chunks = get_document_chunks(self.doc_id, db_path=self.db_path)
        self.assertEqual(len(stored_chunks), 2)
        for chunk in stored_chunks:
            self.assertEqual(chunk["embedding_model"], "gemini-embedding-001")
            self.assertEqual(chunk["embedding_dim"], 2)

        # Vector data must still be identical to original
        vec0 = deserialize_embedding(stored_chunks[0]["embedding"])
        self.assertAlmostEqual(vec0[0], 0.9, places=4)
        self.assertAlmostEqual(vec0[1], 0.1, places=4)

    def test_partial_indexing_failure_count_mismatch_preserves_previous_index(self):
        """If embedding generation returns an unexpected number of vectors, previous index must be preserved."""
        new_model = "text-embedding-004"
        mock_chunks = [
            {"chunk_index": 0, "page_number": 1, "text": "Chunk 0 text", "char_count": 12},
            {"chunk_index": 1, "page_number": 1, "text": "Chunk 1 text", "char_count": 12}
        ]
        # Return only 1 embedding for 2 chunks
        mismatched_embeddings = [[0.1, 0.2, 0.3]]

        with patch("ai.indexing_service.chunk_extracted_pages", return_value=mock_chunks), \
             patch("ai.indexing_service.embed_documents", return_value=mismatched_embeddings):
            res = ensure_document_indexed(
                self.doc_id,
                file_path=self.pdf_path,
                model_name=new_model,
                db_path=self.db_path
            )
            self.assertFalse(res["indexed"])
            self.assertIn("embeddings for", res.get("error", "").lower())

        # Verify SQLite still has the original 2 chunks intact
        stored_chunks = get_document_chunks(self.doc_id, db_path=self.db_path)
        self.assertEqual(len(stored_chunks), 2)
        for chunk in stored_chunks:
            self.assertEqual(chunk["embedding_model"], "gemini-embedding-001")

    def test_duplicate_indexing_prevention_concurrent_calls(self):
        """Concurrent calls to ensure_document_indexed must serialize and not produce duplicate chunks."""
        # Create a fresh unindexed document
        fresh_filename = "concurrent_doc.pdf"
        fresh_path = os.path.join(self.upload_dir, fresh_filename)
        with open(fresh_path, "wb") as f:
            f.write(create_sample_pdf_bytes("Concurrent indexing safety test content."))

        fresh_doc_id = insert_document(
            filename=fresh_filename,
            original_filename="fresh.pdf",
            page_count=1,
            character_count=45,
            status="processed",
            content_hash="concurrent_test_hash",
            db_path=self.db_path
        )

        num_threads = 6
        results = [None] * num_threads
        barrier = threading.Barrier(num_threads)

        def worker(thread_idx: int):
            barrier.wait()
            # Add slight simulated API delay inside embed_documents
            def mock_embed(texts, **kwargs):
                time.sleep(0.02)
                return [[0.1 * i, 0.2 * i] for i in range(len(texts))]

            with patch("ai.indexing_service.embed_documents", side_effect=mock_embed):
                res = ensure_document_indexed(
                    fresh_doc_id,
                    file_path=fresh_path,
                    model_name="gemini-embedding-001",
                    db_path=self.db_path
                )
                results[thread_idx] = res

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(num_threads)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        # Exactly 1 thread must have performed fresh indexing; others should reuse
        freshly_indexed_count = sum(1 for r in results if r and r.get("freshly_indexed"))
        self.assertEqual(freshly_indexed_count, 1)

        # Chunks in DB must not be duplicated
        total_chunks = count_document_chunks(fresh_doc_id, db_path=self.db_path)
        stored_chunks = get_document_chunks(fresh_doc_id, db_path=self.db_path)
        self.assertEqual(total_chunks, len(stored_chunks))
        # Ensure indices are unique 0..N-1
        chunk_indices = [c["chunk_index"] for c in stored_chunks]
        self.assertEqual(len(chunk_indices), len(set(chunk_indices)))

    def test_retrieval_after_successful_reindexing(self):
        """Semantic and hybrid retrieval must succeed with the new model vectors after re-indexing."""
        new_model = "text-embedding-004"
        mock_chunks = [
            {"chunk_index": 0, "page_number": 1, "text": "intelligent document analysis", "char_count": 29},
            {"chunk_index": 1, "page_number": 1, "text": "unrelated content here", "char_count": 22}
        ]
        # doc chunk 0: high similarity with query [1.0, 0.0, 0.0]
        # doc chunk 1: low similarity with query [1.0, 0.0, 0.0]
        new_embeddings = [
            [0.99, 0.01, 0.0],
            [0.01, 0.99, 0.0]
        ]

        with patch("ai.indexing_service.chunk_extracted_pages", return_value=mock_chunks), \
             patch("ai.indexing_service.embed_documents", return_value=new_embeddings):
            res = ensure_document_indexed(
                self.doc_id,
                file_path=self.pdf_path,
                model_name=new_model,
                db_path=self.db_path
            )
            self.assertTrue(res["indexed"])

        # Perform semantic retrieval with query vector in 3D matching new model
        with patch("ai.retrieval_service.embed_query", return_value=[1.0, 0.0, 0.0]):
            semantic_results = retrieve_semantic_chunks(
                document_id=self.doc_id,
                query="intelligent document analysis",
                top_k=2,
                model_name=new_model,
                db_path=self.db_path
            )
            self.assertEqual(len(semantic_results), 2)
            # Chunk 0 should be top ranked due to higher cosine similarity
            self.assertEqual(semantic_results[0]["chunk_index"], 0)
            self.assertGreater(semantic_results[0]["similarity_score"], semantic_results[1]["similarity_score"])

            # Perform hybrid retrieval with query embedding
            pages = [{"page_number": 1, "text": "intelligent document analysis"}]
            hybrid_results = retrieve_hybrid_chunks(
                document_id=self.doc_id,
                query="intelligent document analysis",
                pages=pages,
                top_k=2,
                model_name=new_model,
                db_path=self.db_path
            )
            self.assertEqual(hybrid_results["retrieval_method"], "hybrid")
            self.assertGreaterEqual(len(hybrid_results["chunks"]), 1)
            self.assertEqual(hybrid_results["chunks"][0]["chunk_index"], 0)


if __name__ == "__main__":
    unittest.main()

import json
import os
import unittest
from unittest.mock import MagicMock, patch

from ai.analyzer import answer_pdf_question, verify_grounded_citations
from ai.retrieval_service import reciprocal_rank_fusion, retrieve_hybrid_chunks
from pdf_processing.chunker import chunk_extracted_pages, retrieve_relevant_chunks
from pdf_processing.extractor import (
    _clean_layout_text,
    _extract_page_text,
    extract_single_page_from_pdf,
    extract_text_from_pdf,
)

PYTORCH_PDF_PATH = os.path.join("uploads", "d724a21f_Deep_Learning_with_PyTorch.pdf")
PREFACE_QUESTION = (
    "What are the four numbered parts listed under "
    "'Every chapter follows the same pattern' in the Preface?"
)


class TestExtractionAndChunkingAccuracy(unittest.TestCase):
    def test_clean_layout_text_preserves_paragraphs_and_list_indentation(self):
        raw = (
            "Chapter   1\n\n\n"
            "Preface\n\n"
            "This   book   uses   PyTorch   and   VAEs.\n"
            "Every   chapter   follows   the   same   pattern:\n"
            "    1.  Intuition  —  in  words.\n"
            "    2.  Mathematics  —  the  formulas.\n"
        )
        cleaned = _clean_layout_text(raw)
        self.assertIn("PyTorch and VAEs.", cleaned)
        self.assertIn("Chapter 1\n\nPreface", cleaned)
        self.assertIn("    1. Intuition — in words.", cleaned)
        self.assertIn("    2. Mathematics — the formulas.", cleaned)

    def test_extract_page_text_falls_back_on_type_error(self):
        mock_page = MagicMock()

        def legacy_extract_text():
            return "Legacy plain text"

        mock_page.extract_text.side_effect = legacy_extract_text
        # Calling with extraction_mode kwarg raises TypeError, triggering fallback
        result = _extract_page_text(mock_page)
        self.assertEqual(result, "Legacy plain text")

    def test_extract_single_page_exception_returns_safe_failure(self):
        if not os.path.isfile(PYTORCH_PDF_PATH):
            self.skipTest("Deep_Learning_with_PyTorch.pdf not present in uploads/")

        with patch("pdf_processing.extractor._extract_page_text", side_effect=RuntimeError("secret internal path")):
            res = extract_single_page_from_pdf(PYTORCH_PDF_PATH, 6)

        self.assertFalse(res["success"])
        self.assertEqual(res["error"], "Unable to extract text from page 6.")
        self.assertNotIn("secret internal path", res["error"])

    def test_extract_pytorch_pdf_page_6_fixes_kerning_and_preserves_list(self):
        if not os.path.isfile(PYTORCH_PDF_PATH):
            self.skipTest("Deep_Learning_with_PyTorch.pdf not present in uploads/")

        ext = extract_text_from_pdf(PYTORCH_PDF_PATH)
        self.assertTrue(ext["success"])
        self.assertEqual(ext["total_pages"], 72)

        page_6 = ext["pages"][5]
        self.assertEqual(page_6["page_number"], 6)
        self.assertIn("PyTorch implementation", page_6["text"])
        self.assertNotIn("PyT orch", page_6["text"])
        self.assertIn("1. Intuition", page_6["text"])
        self.assertIn("2. Mathematics", page_6["text"])
        self.assertIn("3. PyTorch implementation", page_6["text"])
        self.assertIn("4. A small project", page_6["text"])

    def test_word_boundary_matching_avoids_false_substring_hits(self):
        chunks = [
            {
                "chunk_id": 1,
                "chunk_index": 0,
                "page_number": 1,
                "text": "This particular department studies partial apartments and partners.",
            },
            {
                "chunk_id": 2,
                "chunk_index": 1,
                "page_number": 2,
                "text": "The section has four numbered part entries listed clearly.",
            },
        ]
        results = retrieve_relevant_chunks(chunks, "part", top_k=1)
        self.assertEqual(results[0]["page_number"], 2)

    def test_chunk_metadata_preserved_and_preface_list_kept_together(self):
        if not os.path.isfile(PYTORCH_PDF_PATH):
            self.skipTest("Deep_Learning_with_PyTorch.pdf not present in uploads/")

        ext = extract_text_from_pdf(PYTORCH_PDF_PATH)
        chunks = chunk_extracted_pages(ext["pages"])
        top = retrieve_relevant_chunks(chunks, PREFACE_QUESTION, top_k=4)

        self.assertTrue(top)
        best = top[0]
        self.assertEqual(best["page_number"], 6)
        for item in ("1. Intuition", "2. Mathematics", "3. PyTorch implementation", "4. A small project"):
            self.assertIn(item, best["text"])

    def test_retrieve_hybrid_chunks_uses_default_chunk_size_for_rrf_alignment(self):
        pages = [
            {
                "page_number": 1,
                "text": ("Alpha intro sentence. " * 45)
                + "\n\nBeta target section:\n1. First item.\n2. Second item.\n"
                + ("Gamma filler sentence. " * 20),
            }
        ]
        expected_chunks = chunk_extracted_pages(pages)
        captured_chunks = []

        def spy_retrieve(chunks, query, top_k=4):
            captured_chunks.extend(chunks)
            return chunks[:top_k]

        with patch("ai.retrieval_service.retrieve_relevant_chunks", side_effect=spy_retrieve):
            res = retrieve_hybrid_chunks(document_id=None, query="Beta target", pages=pages, top_k=2)

        self.assertEqual(res["retrieval_method"], "keyword_only")
        self.assertEqual(len(captured_chunks), len(expected_chunks))
        self.assertEqual(
            [c["chunk_index"] for c in captured_chunks],
            [c["chunk_index"] for c in expected_chunks],
        )

    def test_rrf_fuses_identical_page_and_chunk_index(self):
        shared_lex = {"page_number": 6, "chunk_index": 41, "text": "Every chapter follows the same pattern."}
        shared_sem = {"page_number": 6, "chunk_index": 41, "text": "Every chapter follows the same pattern.", "similarity_score": 0.91}
        other_lex = {"page_number": 10, "chunk_index": 55, "text": "Unrelated section."}

        fused = reciprocal_rank_fusion([other_lex, shared_lex], [shared_sem], top_k=2)
        self.assertEqual(fused[0]["page_number"], 6)
        self.assertEqual(fused[0]["sources"], ["lexical", "semantic"])


class TestGroundedPrefaceQAAndCitations(unittest.TestCase):
    def test_preface_question_grounded_answer_and_verified_citation(self):
        if not os.path.isfile(PYTORCH_PDF_PATH):
            self.skipTest("Deep_Learning_with_PyTorch.pdf not present in uploads/")

        ext = extract_text_from_pdf(PYTORCH_PDF_PATH)
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.text = json.dumps({
            "answer": (
                "According to the Preface [Page 6], every chapter follows the same four numbered parts:\n"
                "1. Intuition\n"
                "2. Mathematics\n"
                "3. PyTorch implementation\n"
                "4. A small project"
            ),
            "citations": [
                {
                    "evidence_id": "E1",
                    "page_number": 6,
                    "supporting_quote": (
                        "Every chapter follows the same pattern: "
                        "1. Intuition — what the model is doing and why it works, in words and pictures."
                    ),
                }
            ],
            "insufficient_evidence": False,
        })
        mock_client.models.generate_content.return_value = mock_response

        with patch("ai.retrieval_service.retrieve_hybrid_chunks") as mock_retrieve:
            chunks = chunk_extracted_pages(ext["pages"])
            top_chunks = retrieve_relevant_chunks(chunks, PREFACE_QUESTION, top_k=4)
            for c in top_chunks:
                c["document_id"] = 63
            mock_retrieve.return_value = {
                "chunks": top_chunks,
                "retrieval_method": "keyword_only",
                "lexical_count": len(top_chunks),
                "semantic_count": 0,
            }

            res = answer_pdf_question(
                pages=ext["pages"],
                question=PREFACE_QUESTION,
                client=mock_client,
                document_id=63,
            )

        self.assertTrue(res["success"])
        self.assertEqual(res["citation_status"], "verified")
        self.assertEqual(res["verified_citations"], [6])
        self.assertFalse(res["insufficient_evidence"])
        answer = res["answer"]
        idx_1 = answer.index("1. Intuition")
        idx_2 = answer.index("2. Mathematics")
        idx_3 = answer.index("3. PyTorch implementation")
        idx_4 = answer.index("4. A small project")
        self.assertTrue(idx_1 < idx_2 < idx_3 < idx_4)

    def test_missing_information_returns_insufficient_evidence(self):
        pages = [{"page_number": 1, "text": "Neural networks use gradient descent to minimize loss."}]
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.text = json.dumps({
            "answer": "The uploaded document does not contain enough evidence to answer this question.",
            "citations": [],
            "insufficient_evidence": True,
        })
        mock_client.models.generate_content.return_value = mock_response

        res = answer_pdf_question(
            pages=pages,
            question="What is the capital of Australia?",
            client=mock_client,
            document_id=1,
        )

        self.assertTrue(res["success"])
        self.assertTrue(res["insufficient_evidence"])
        self.assertEqual(res["verified_citations"], [])
        self.assertEqual(res["citation_status"], "not_applicable")

    def test_citation_verification_rejects_unrelated_page(self):
        evidence = [
            {
                "evidence_id": "E1",
                "page_number": 6,
                "text": "Every chapter follows the same pattern: 1. Intuition.",
                "document_id": 63,
            }
        ]
        parsed = {
            "answer": "It lists Intuition [Page 12].",
            "citations": [
                {
                    "evidence_id": "E1",
                    "page_number": 12,
                    "supporting_quote": "Every chapter follows the same pattern",
                }
            ],
            "insufficient_evidence": False,
        }
        ver = verify_grounded_citations(parsed, evidence, total_pages=72)
        self.assertEqual(ver["citation_status"], "invalid")
        self.assertEqual(ver["verified_citations"], [])

    def test_attempt_timeout_config_disables_hidden_sdk_retries(self):
        from ai.analyzer import _with_attempt_timeout_config

        cfg = _with_attempt_timeout_config(None, remaining_seconds=12.0)
        self.assertIsNotNone(cfg)
        self.assertEqual(cfg.http_options.timeout, 12000)
        self.assertEqual(cfg.http_options.retry_options.attempts, 1)

    def test_run_with_deadline_enforces_hard_wall_clock_timeout(self):
        import time as py_time
        from ai.analyzer import _run_with_deadline

        t0 = py_time.monotonic()
        with self.assertRaises(TimeoutError):
            _run_with_deadline(lambda: py_time.sleep(5.0), timeout_seconds=0.15, operation_label="Slow call")
        elapsed = py_time.monotonic() - t0
        self.assertLess(elapsed, 1.5)

    def test_run_with_deadline_propagates_exceptions_and_bounds_workers(self):
        import threading
        from ai.analyzer import _run_with_deadline

        # Exception inside worker propagates unchanged
        with self.assertRaisesRegex(ValueError, "boom"):
            _run_with_deadline(lambda: (_ for _ in ()).throw(ValueError("boom")), timeout_seconds=1.0)

        # Bounded semaphore prevents spawning unbounded daemon threads when slots are saturated
        release = threading.Event()
        small_sem = threading.BoundedSemaphore(1)

        with patch("ai.analyzer._gemini_worker_semaphore", small_sem):
            with self.assertRaises(TimeoutError):
                _run_with_deadline(lambda: release.wait(timeout=2.0), timeout_seconds=0.08, operation_label="First")

            # While first worker is still running, second call fails fast without spawning another thread
            with self.assertRaisesRegex(TimeoutError, "too many Gemini requests"):
                _run_with_deadline(lambda: "should-not-run", timeout_seconds=0.2, operation_label="Second")

            release.set()
            # Wait briefly for daemon worker to finish and release semaphore
            acquired = small_sem.acquire(timeout=1.0)
            self.assertTrue(acquired)
            small_sem.release()


class TestMorphologicalLexicalAndIndexingReliability(unittest.TestCase):
    def test_morphological_normalization_handles_plurals_and_verbs_safely(self):
        from pdf_processing.chunker import _normalize_token

        self.assertEqual(_normalize_token("followed"), "follow")
        self.assertEqual(_normalize_token("follows"), "follow")
        self.assertEqual(_normalize_token("following"), "follow")
        self.assertEqual(_normalize_token("chapters"), "chapter")
        self.assertEqual(_normalize_token("chapter"), "chapter")
        self.assertEqual(_normalize_token("components"), "component")
        self.assertEqual(_normalize_token("component"), "component")
        self.assertEqual(_normalize_token("elements"), "element")
        self.assertEqual(_normalize_token("element"), "element")
        self.assertEqual(_normalize_token("batches"), "batch")
        self.assertEqual(_normalize_token("studies"), "study")
        self.assertEqual(_normalize_token("running"), "run")
        # Preserve technical/short words ending in ss/us/is
        self.assertEqual(_normalize_token("loss"), "loss")
        self.assertEqual(_normalize_token("class"), "class")
        self.assertEqual(_normalize_token("analysis"), "analysis")
        self.assertEqual(_normalize_token("this"), "this")

    def test_exact_failing_question_retrieves_preface_chunk_rank_1(self):
        if not os.path.isfile(PYTORCH_PDF_PATH):
            self.skipTest("Deep_Learning_with_PyTorch.pdf not present in uploads/")

        ext = extract_text_from_pdf(PYTORCH_PDF_PATH)
        chunks = chunk_extracted_pages(ext["pages"])
        question = "What are the four components followed by every chapter?"
        top = retrieve_relevant_chunks(chunks, question, top_k=4)

        self.assertTrue(top)
        best = top[0]
        self.assertEqual(best["page_number"], 6)
        for item in ("1. Intuition", "2. Mathematics", "3. PyTorch implementation", "4. A small project"):
            self.assertIn(item, best["text"])

    def test_list_intent_and_grammatical_form_variants(self):
        from pdf_processing.chunker import LIST_INTENT_KEYWORDS

        for kw in ("components", "elements", "items", "steps", "points", "numbered"):
            self.assertIn(kw, LIST_INTENT_KEYWORDS)

        chunks = [
            {
                "chunk_id": 1,
                "chunk_index": 0,
                "page_number": 1,
                "text": "A general paragraph mentioning chapter organization briefly without a list.",
            },
            {
                "chunk_id": 2,
                "chunk_index": 1,
                "page_number": 2,
                "text": "Every chapter follows a structured template:\n1. First element.\n2. Second element.",
            },
        ]
        # Query uses 'chapters' + 'followed' + 'elements' (all different grammatical forms)
        res = retrieve_relevant_chunks(chunks, "Which elements are followed by chapters?", top_k=2)
        self.assertEqual(res[0]["page_number"], 2)

    def _make_dummy_embedding_client(self):
        class DummyResp:
            def __init__(self, texts):
                self.embeddings = [
                    type(
                        "E",
                        (),
                        {
                            "values": [
                                float(sum(ord(c) for c in t) % 97 + 1),
                                float(len(t) % 53 + 1),
                                float(t.lower().count("chapter") + t.lower().count("pattern") + 0.1),
                            ]
                        },
                    )()
                    for t in texts
                ]

        return type(
            "DummyClient",
            (),
            {
                "models": type(
                    "M",
                    (),
                    {
                        "embed_content": lambda _self, model, contents, config=None: DummyResp(
                            contents if isinstance(contents, list) else [contents]
                        )
                    },
                )()
            },
        )()

    def _make_minimal_pdf_bytes(self, text="Sample document chapter text"):
        import io
        return (
            b"%PDF-1.4\n"
            b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n"
            b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n"
            b"3 0 obj << /Type /Page /Parent 2 0 R /Resources << /Font << /F1 4 0 R >> >> "
            b"/MediaBox [0 0 612 792] /Contents 5 0 R >> endobj\n"
            b"4 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n"
            b"5 0 obj << /Length " + str(len(text) + 32).encode("ascii") + b" >> stream\n"
            b"BT /F1 12 Tf 100 700 Td (" + text.encode("ascii") + b") Tj ET\n"
            b"endstream\nendobj\n"
            b"xref\n0 6\n0000000000 65535 f \n0000000009 00000 n \n0000000058 00000 n \n"
            b"0000000115 00000 n \n0000000262 00000 n \n0000000341 00000 n \n"
            b"trailer << /Root 1 0 R /Size 6 >>\nstartxref\n420\n%%EOF"
        )

    def test_upload_triggers_indexing_and_gracefully_handles_embedding_failure(self):
        import io
        import shutil
        import tempfile
        from app import create_app
        from config import Config
        from database.models import create_user, count_document_chunks, get_all_documents_for_user

        tmp = tempfile.mkdtemp()
        try:
            class UploadIndexConfig(Config):
                TESTING = True
                WTF_CSRF_ENABLED = False
                AUTO_INDEX_ON_UPLOAD = True
                UPLOAD_FOLDER = os.path.join(tmp, "uploads")
                INSTANCE_FOLDER = os.path.join(tmp, "instance")
                DATABASE_PATH = os.path.join(tmp, "instance", "test.db")
                EMBEDDING_MODEL = "gemini-embedding-001"

            app = create_app(UploadIndexConfig)
            client = app.test_client()
            user_id = create_user("idx_user@example.com", "Password1234!", db_path=UploadIndexConfig.DATABASE_PATH)
            client.post("/login", data={"email": "idx_user@example.com", "password": "Password1234!"})

            dummy = self._make_dummy_embedding_client()
            with patch("ai.embedding_client.create_gemini_client", return_value=dummy):
                res = client.post(
                    "/upload",
                    data={"pdf_file": (io.BytesIO(self._make_minimal_pdf_bytes("Indexed upload text")), "idx_ok.pdf")},
                    content_type="multipart/form-data",
                )
            self.assertEqual(res.status_code, 200)
            docs = get_all_documents_for_user(user_id, db_path=UploadIndexConfig.DATABASE_PATH)
            self.assertEqual(len(docs), 1)
            self.assertGreater(count_document_chunks(docs[0]["id"], db_path=UploadIndexConfig.DATABASE_PATH), 0)

            # Upload with embedding failure still succeeds gracefully
            with patch("ai.embedding_client.create_gemini_client", side_effect=RuntimeError("API down")):
                res_fail = client.post(
                    "/upload",
                    data={"pdf_file": (io.BytesIO(self._make_minimal_pdf_bytes("Fallback upload text")), "idx_fail.pdf")},
                    content_type="multipart/form-data",
                )
            self.assertEqual(res_fail.status_code, 200)
            docs2 = get_all_documents_for_user(user_id, db_path=UploadIndexConfig.DATABASE_PATH)
            self.assertEqual(len(docs2), 2)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_backfill_zero_chunk_docs_deduplicates_and_respects_ownership(self):
        import shutil
        import tempfile
        from database.db import init_db
        from database.models import (
            create_user,
            insert_document,
            count_document_chunks,
            get_document_chunks,
        )
        from ai.indexing_service import backfill_unindexed_documents

        tmp = tempfile.mkdtemp()
        try:
            uploads = os.path.join(tmp, "uploads")
            os.makedirs(uploads, exist_ok=True)
            db_path = os.path.join(tmp, "test.db")
            init_db(db_path)

            user_a = create_user("owner_a@example.com", "Password1234!", db_path=db_path)
            user_b = create_user("owner_b@example.com", "Password1234!", db_path=db_path)

            pdf_a = os.path.join(uploads, "a.pdf")
            pdf_b = os.path.join(uploads, "b.pdf")
            with open(pdf_a, "wb") as f:
                f.write(self._make_minimal_pdf_bytes("User A document content"))
            with open(pdf_b, "wb") as f:
                f.write(self._make_minimal_pdf_bytes("User B document content"))

            doc_a = insert_document("a.pdf", "a.pdf", 1, 25, "processed", user_id=user_a, db_path=db_path)
            doc_b = insert_document("b.pdf", "b.pdf", 1, 25, "processed", user_id=user_b, db_path=db_path)
            dummy = self._make_dummy_embedding_client()

            # Backfill strictly scoped to User A
            s1 = backfill_unindexed_documents(
                user_id=user_a,
                upload_folder=uploads,
                client=dummy,
                model_name="gemini-embedding-001",
                db_path=db_path,
            )
            self.assertEqual(s1["indexed"], 1)
            self.assertEqual(count_document_chunks(doc_a, db_path=db_path), 1)
            self.assertEqual(count_document_chunks(doc_b, db_path=db_path), 0)
            stored_chunks = get_document_chunks(doc_a, db_path=db_path)
            self.assertEqual(stored_chunks[0]["embedding_model"], "gemini-embedding-001")

            # Re-running backfill must not duplicate chunks
            s2 = backfill_unindexed_documents(
                user_id=user_a,
                upload_folder=uploads,
                client=dummy,
                model_name="gemini-embedding-001",
                db_path=db_path,
            )
            self.assertEqual(s2["checked"], 0)
            self.assertEqual(s2["indexed"], 0)
            self.assertEqual(count_document_chunks(doc_a, db_path=db_path), 1)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_hybrid_retrieval_falls_back_gracefully_when_embeddings_fail(self):
        pages = [
            {
                "page_number": 6,
                "text": "Every chapter follows the same pattern:\n1. Intuition\n2. Mathematics\n3. PyTorch implementation\n4. A small project",
            }
        ]
        with patch("ai.indexing_service.ensure_document_indexed", side_effect=RuntimeError("Embedding offline")):
            res = retrieve_hybrid_chunks(
                document_id=999,
                query="What are the four components followed by every chapter?",
                pages=pages,
                top_k=2,
            )
        self.assertEqual(res["retrieval_method"], "keyword_only")
        self.assertEqual(res["chunks"][0]["page_number"], 6)


if __name__ == "__main__":
    unittest.main()

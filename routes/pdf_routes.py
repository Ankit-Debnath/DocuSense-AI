"""
PDF Routes Blueprint
Handles PDF upload, history viewing, API key management, cached summarization, and grounded Q&A.
Features SQLite summary caching and structured performance timing logs.
"""

from contextlib import contextmanager
import hashlib
import logging
import os
import re
import shutil
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlsplit
from flask import Blueprint, render_template, request, redirect, url_for, flash, current_app, jsonify, session
from flask_wtf.csrf import generate_csrf
from flask_login import login_required, current_user

from pdf_processing.validator import validate_pdf_file, generate_safe_filename
from pdf_processing.extractor import extract_text_from_pdf, extract_single_page_from_pdf
from config import is_production_mode
from database.models import (
    insert_document,
    get_all_documents,
    get_document_by_id,
    get_document_by_content_hash,
    get_document_by_filename,
    get_document_for_user,
    get_document_by_filename_for_user,
    get_all_documents_for_user,
    get_document_by_content_hash_and_user,
    delete_document_for_user,
    save_document_summary,
    get_document_summary,
    delete_document_summary,
    save_page_explanation,
    get_page_explanation,
    get_document_page_explanations,
    delete_page_explanation
)
from ai.analyzer import summarize_document, answer_pdf_question, explain_page_content
from ai.llm_client import save_api_key
from services.rate_limiter import check_rate_limit, rate_limit_response

# Structured route performance logger
logger = logging.getLogger("pdf_analyzer.routes")
if not logger.handlers:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)

pdf_bp = Blueprint("pdf", __name__)

# Defaults for Q&A conversational turns retained in client-side session cookie
DEFAULT_MAX_QA_HISTORY_TURNS = 5
DEFAULT_MAX_QA_QUESTION_CHARS = 120
DEFAULT_MAX_QA_ANSWER_CHARS = 140


def is_safe_redirect_url(target: str) -> bool:
    """
    Validates that a redirect target is strictly a safe, same-origin relative path.
    Rejects:
      - None, empty, or whitespace strings
      - Strings not starting with a leading '/'
      - Protocol-relative URLs ('//evil.com')
      - Backslash-based bypasses ('/\\evil.com', '\\evil.com')
      - Absolute URLs with scheme or netloc ('https://evil.com', 'http://...')
      - Paths containing backslashes
      - Dangerous URL schemes (javascript:, data:)
    """
    if not target or not isinstance(target, str):
        return False

    trimmed = target.strip()
    if not trimmed:
        return False

    # Must start with exactly one forward slash; reject protocol-relative or backslash-based paths
    if not trimmed.startswith("/") or trimmed.startswith("//") or trimmed.startswith("/\\") or trimmed.startswith("\\"):
        return False

    try:
        parts = urlsplit(trimmed)
    except ValueError:
        return False

    # For safe relative paths, both scheme and netloc (hostname) must be empty
    if parts.scheme or parts.netloc:
        return False

    # Disallow backslashes anywhere in the path
    if "\\" in parts.path:
        return False

    return True


def _validate_stored_filename(stored_filename: str, upload_folder: str) -> tuple[bool, str]:
    """
    Validates that stored_filename is a safe, single-element basename
    and that the resolved path is strictly contained inside upload_folder.
    Protects against directory traversal (../, absolute paths, special characters).
    """
    if not stored_filename:
        return False, ""

    # Strictly reject path separators or relative directory navigation
    if "/" in stored_filename or "\\" in stored_filename or ".." in stored_filename:
        return False, ""

    clean_name = os.path.basename(stored_filename)
    if not clean_name or clean_name != stored_filename:
        return False, ""

    resolved_folder = os.path.realpath(upload_folder)
    resolved_path = os.path.realpath(os.path.join(resolved_folder, clean_name))

    # Must not resolve to the directory itself
    if resolved_path == resolved_folder:
        return False, ""

    # Must reside strictly within the uploads directory
    try:
        if os.path.commonpath([resolved_folder, resolved_path]) != resolved_folder:
            return False, ""
    except ValueError:
        return False, ""

    if not os.path.isfile(resolved_path):
        return False, ""

    return True, resolved_path


def _extract_page_topic(page_number: int, page_text: str, explanation: Optional[str] = None) -> str:
    """
    Extracts a concise, human-readable topic label for a page accordion header.
    Prefers the heading from a cached AI explanation if present; otherwise derives
    the first meaningful heading/title line from the page text without extra API calls.
    """
    # 1. Prefer cached AI explanation heading (e.g. "# Page 2 — Backpropagation")
    if explanation:
        for line in explanation.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            m = re.match(r'^#{1,3}\s+(.+)$', stripped)
            if m:
                heading = m.group(1).strip()
                heading = re.sub(rf'^Page\s+{int(page_number)}\s*[—–\-:]\s*', '', heading, flags=re.IGNORECASE).strip()
                heading = heading.replace("**", "").strip(" -—–:")
                if heading and not re.match(rf'^Page\s+{int(page_number)}$', heading, flags=re.IGNORECASE):
                    return heading[:75].rstrip() + ("…" if len(heading) > 75 else "")
                break

    # 2. Derive concise heading/topic from extracted PDF text (only genuine heading-like lines,
    #    never leaking raw body sentences or single-token identifiers).
    if not page_text or not page_text.strip():
        return ""

    candidates: List[str] = []
    for raw_line in page_text.splitlines():
        line = re.sub(r'\s+', ' ', raw_line).strip()
        if not line:
            continue
        # Skip bare page numbers, symbols only, URLs, or single-token underscore identifiers
        if (
            re.match(r'^\d+$', line)
            or re.match(r'^[\W_]+$', line)
            or re.match(r'^https?://', line, flags=re.IGNORECASE)
            or (" " not in line and "_" in line)
        ):
            continue
        # Only consider short heading-like lines (not full prose sentences)
        if len(line) > 75 or (line.endswith(".") and not re.match(r'^(Chapter|Section|Part|Appendix)\b', line, flags=re.IGNORECASE)):
            continue
        candidates.append(line)
        if len(candidates) >= 2:
            break

    if not candidates:
        return ""

    first = candidates[0].strip(" -—–:")
    # Combine short section/chapter markers like "Chapter 1" + "Preface"
    if len(candidates) >= 2 and re.match(r'^(Chapter|Section|Part|Appendix)\s+[\dA-Za-z]+$', first, flags=re.IGNORECASE):
        second = candidates[1].strip(" -—–:")
        if second and len(second) <= 60:
            topic = f"{first}: {second}"
        else:
            topic = first
    else:
        topic = first

    # Trim cleanly on a word boundary if long
    max_len = 72
    if len(topic) > max_len:
        truncated = topic[:max_len].rsplit(" ", 1)[0].rstrip(" ,;:-—–")
        topic = (truncated or topic[:max_len]) + "…"
    return topic


def _enrich_pages_with_explanations(pages: List[Dict[str, Any]], stored_filename: str) -> List[Dict[str, Any]]:
    """
    Enriches page dictionaries with cached AI walkthrough explanations from SQLite
    and concise topic titles for page-by-page accordion headers.
    """
    cached_map = get_document_page_explanations(stored_filename)
    for p in pages:
        page_num = p["page_number"]
        cached = cached_map.get(page_num)
        explanation = cached["explanation"] if cached else None
        p["explanation"] = explanation
        p["explanation_model"] = cached["model_used"] if cached else None
        topic = _extract_page_topic(page_num, p.get("text") or "", explanation)
        p["topic_title"] = topic
        p["display_title"] = f"Page {page_num} — {topic}" if topic else f"Page {page_num}"
    return pages


def _cleanup_sample_file(file_path: str) -> None:
    """
    Safely removes a newly provisioned sample file during failure handling.
    Catches and logs any filesystem errors so cleanup failures never cause
    unhandled exceptions or crash the request.
    """
    if file_path and os.path.exists(file_path):
        try:
            os.remove(file_path)
        except Exception as cleanup_err:
            logger.warning(
                "[SAMPLE ERROR] Failed to clean up sample file '%s': %s",
                file_path,
                cleanup_err
            )


@pdf_bp.route("/", methods=["GET"])
def index():
    """
    Renders the homepage containing the PDF upload interface for authenticated users.
    Redirects unauthenticated visitors to the sign-in page.
    """
    if not current_user.is_authenticated:
        return redirect(url_for("auth.login"))
    return render_template("index.html")


@pdf_bp.route("/load-sample", methods=["POST"])
@login_required
def load_sample():
    """
    Loads a curated sample document for the authenticated user to enable zero-friction evaluation.
    Copies the sample PDF from sample_documents/ to uploads/, registers the document in SQLite,
    extracts pages, and seeds pre-computed summary cache so recruiters can immediately test.
    """
    sample_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "sample_documents")
    sample_filename = "foundations_of_deep_learning.pdf"
    sample_src_path = os.path.join(sample_dir, sample_filename)

    if not os.path.exists(sample_src_path):
        flash("Sample document is not available.", "error")
        return redirect(url_for("pdf.index"))

    upload_folder = current_app.config["UPLOAD_FOLDER"]
    os.makedirs(upload_folder, exist_ok=True)

    # Compute hash of sample
    hasher = hashlib.sha256()
    with open(sample_src_path, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    content_hash = hasher.hexdigest()

    # Check if user already loaded this sample
    existing_doc = get_document_by_content_hash_and_user(content_hash, current_user.id)
    if existing_doc:
        is_safe, existing_path = _validate_stored_filename(existing_doc["filename"], upload_folder)
        if is_safe and os.path.isfile(existing_path):
            flash("Sample document loaded from your history.", "info")
            return redirect(url_for("pdf.view_analysis", doc_id=existing_doc["id"]))

    # Copy to uploads with a safe unique filename
    safe_filename = generate_safe_filename("Foundations_of_Deep_Learning.pdf")
    destination_path = os.path.join(upload_folder, safe_filename)
    try:
        shutil.copyfile(sample_src_path, destination_path)
    except OSError as err:
        logger.error("Failed to copy sample document: %s", err)
        _cleanup_sample_file(destination_path)
        flash("Failed to provision sample document.", "error")
        return redirect(url_for("pdf.index"))

    # Extract text from the copied sample PDF
    try:
        extraction_result = extract_text_from_pdf(destination_path)
    except Exception as exc:
        logger.error(
            "[SAMPLE ERROR] Unexpected error extracting text from sample PDF '%s': %s",
            destination_path,
            exc
        )
        _cleanup_sample_file(destination_path)
        flash("Failed to parse sample document.", "error")
        return redirect(url_for("pdf.index"))

    if not isinstance(extraction_result, dict) or not extraction_result.get("success"):
        logger.warning(
            "[SAMPLE ERROR] Failed to extract text from sample PDF '%s': %s",
            destination_path,
            extraction_result.get("error") if isinstance(extraction_result, dict) else "Extraction unsuccessful"
        )
        _cleanup_sample_file(destination_path)
        flash("Failed to parse sample document.", "error")
        return redirect(url_for("pdf.index"))

    # Persist document record in SQLite with current_user ownership
    try:
        doc_id = insert_document(
            filename=safe_filename,
            original_filename="Foundations_of_Deep_Learning.pdf",
            page_count=extraction_result["total_pages"],
            character_count=extraction_result["total_characters"],
            status="processed",
            content_hash=content_hash,
            user_id=current_user.id
        )
    except Exception as exc:
        logger.error(
            "[SAMPLE ERROR] Database insertion failed or raised post-commit for sample document (%s): %s",
            safe_filename,
            exc
        )
        # Verify whether the record was actually committed despite the exception
        recovered_doc = None
        recovery_lookup_succeeded = False
        try:
            recovered_doc = get_document_by_filename_for_user(safe_filename, current_user.id)
            recovery_lookup_succeeded = True
        except Exception as lookup_exc:
            logger.error(
                "[SAMPLE ERROR] Failed to query document state during recovery for '%s': %s",
                safe_filename,
                lookup_exc
            )

        if recovery_lookup_succeeded and recovered_doc:
            if os.path.isfile(destination_path):
                logger.info(
                    "[SAMPLE RECOVERY] Recovered committed document ID %s for '%s' despite post-commit exception.",
                    recovered_doc["id"],
                    safe_filename
                )
                doc_id = recovered_doc["id"]
            else:
                logger.critical(
                    "[SAMPLE ERROR] Inconsistent state: record exists for '%s' (ID %s) but file is missing.",
                    safe_filename,
                    recovered_doc["id"]
                )
                flash("A database error occurred while registering the sample document. Please try again.", "error")
                return redirect(url_for("pdf.index"))
        elif recovery_lookup_succeeded and not recovered_doc:
            _cleanup_sample_file(destination_path)
            flash("A database error occurred while registering the sample document. Please try again.", "error")
            return redirect(url_for("pdf.index"))
        else:
            # Recovery lookup itself failed: transaction state is uncertain. Preserve file for investigation.
            logger.error(
                "[SAMPLE ERROR] Transaction state uncertain for '%s'. Preserving file at '%s' for investigation.",
                safe_filename,
                destination_path
            )
            flash("A database error occurred while registering the sample document. Please try again.", "error")
            return redirect(url_for("pdf.index"))

    # Pre-seed high quality executive summary cache
    sample_summary = (
        "### Executive Overview\n\n"
        "**Chapter 1: Foundations — Tensors, Autograd, and the Computation Graph** presents the mathematical "
        "and architectural cornerstones of modern deep learning frameworks.\n\n"
        "### Key Findings\n"
        "- **Tensors & Dimensionality:** Examines multi-dimensional array operations, strided memory layouts, "
        "and GPU-accelerated linear algebra.\n"
        "- **Automatic Differentiation (Autograd):** Explains reverse-mode automatic differentiation, "
        "tracking gradient tapes, and the chain rule application.\n"
        "- **Computation Graphs:** Contrasts static graph compilation with dynamic define-by-run graphs in PyTorch.\n\n"
        "### Strategic Takeaways\n"
        "Provides foundational intuition for parameter optimization, tensor broadcasting, and the mechanics "
        "underpinning multi-layer perceptrons."
    )
    save_document_summary(safe_filename, sample_summary, model_used="curated-demo-gemini-3.5-flash-lite")

    flash("Sample document 'Foundations of Deep Learning' loaded successfully! Explore the summary, page walkthroughs, and ask grounded questions below.", "success")
    return redirect(url_for("pdf.view_analysis", doc_id=doc_id))


@pdf_bp.route("/upload", methods=["POST"])
@login_required
def upload_pdf():
    """
    Handles PDF file uploads:
    - Requires authenticated user session via @login_required
    - Verifies 'pdf_file' exists in request.files
    - Validates file extension and PDF signature
    - Computes SHA-256 content hash and checks for duplicate uploads strictly for current user
    - Reuses existing stored document, summary, and page explanations if hash matches user's owned document
    - Otherwise saves the file safely with a sanitized, collision-free filename
    - Extracts text page-by-page using pypdf (with latency measurement)
    - Saves document metadata, content hash, and user_id=current_user.id to SQLite
    - Renders the results page or flashes errors
    """
    upload_t0 = time.perf_counter()

    # Rate limiting guard
    reqs, win = current_app.config.get("RATELIMIT_UPLOAD", (15, 600))
    is_limited, retry_after = check_rate_limit("upload", reqs, win)
    if is_limited:
        return rate_limit_response(
            retry_after,
            message=f"Upload rate limit exceeded. Please wait {retry_after} seconds before uploading another document."
        )

    # Check if the file part is present in the request
    if "pdf_file" not in request.files:
        flash("No file part found in request.", "error")
        return redirect(url_for("pdf.index"))

    file = request.files["pdf_file"]

    # Validate the file (presence, extension, and PDF header signature)
    is_valid, error_message = validate_pdf_file(
        file,
        current_app.config["ALLOWED_EXTENSIONS"]
    )

    if not is_valid:
        flash(error_message, "error")
        return redirect(url_for("pdf.index"))

    # Compute SHA-256 hash of the uploaded PDF content
    hasher = hashlib.sha256()
    while chunk := file.stream.read(65536):
        hasher.update(chunk)
    content_hash = hasher.hexdigest()
    # Rewind stream immediately for any subsequent operations
    file.stream.seek(0)

    upload_folder = current_app.config["UPLOAD_FOLDER"]
    os.makedirs(upload_folder, exist_ok=True)

    # Check for existing stored document with matching content hash strictly owned by current user
    existing_doc = get_document_by_content_hash_and_user(content_hash, current_user.id)
    if existing_doc:
        is_safe, existing_path = _validate_stored_filename(existing_doc["filename"], upload_folder)
        if is_safe and os.path.isfile(existing_path):
            extract_t0 = time.perf_counter()
            extraction_result = extract_text_from_pdf(existing_path)
            extract_ms = (time.perf_counter() - extract_t0) * 1000

            if extraction_result["success"]:
                safe_filename = existing_doc["filename"]
                total_upload_ms = (time.perf_counter() - upload_t0) * 1000
                logger.info(
                    "[PERF] Duplicate Upload CACHE HIT | User: %s | File: %s | Reused: %s | Hash: %s | Extraction: %.2f ms | Total: %.2f ms",
                    current_user.id,
                    file.filename,
                    safe_filename,
                    content_hash,
                    extract_ms,
                    total_upload_ms
                )

                # Check if summary is already cached
                cached_row = get_document_summary(safe_filename)
                cached_summary_result = None
                if cached_row:
                    cached_summary_result = {
                        "success": True,
                        "summary": cached_row["summary"],
                        "error": None,
                        "model_used": cached_row["model_used"],
                        "cached": True
                    }

                # Clear previous Q&A session history for newly uploaded file (user-scoped)
                session.pop(f"qa_history_{current_user.id}_{safe_filename}", None)
                session.pop(f"qa_history_{safe_filename}", None)

                # Render results page with page-by-page extracted content and cached AI controls
                enriched_pages = _enrich_pages_with_explanations(extraction_result["pages"], safe_filename)
                return render_template(
                    "result.html",
                    filename=existing_doc["original_filename"],
                    stored_filename=safe_filename,
                    total_pages=extraction_result["total_pages"],
                    total_characters=extraction_result["total_characters"],
                    has_extractable_text=extraction_result["has_extractable_text"],
                    pages=enriched_pages,
                    summary_result=cached_summary_result,
                    qa_history=[]
                )

    # Cache miss or missing stored file: generate a collision-free and safe filename
    safe_filename = generate_safe_filename(file.filename)

    # Save the file to the dedicated uploads folder
    destination_path = os.path.join(upload_folder, safe_filename)
    try:
        file.save(destination_path)
    except OSError as save_exc:
        logger.error(
            "[UPLOAD ERROR] Failed to save uploaded file '%s' to '%s': %s",
            file.filename,
            destination_path,
            save_exc
        )
        if os.path.exists(destination_path):
            try:
                os.remove(destination_path)
            except OSError as cleanup_exc:
                logger.warning(
                    "[UPLOAD ERROR] Failed to clean up partial file '%s': %s",
                    destination_path,
                    cleanup_exc
                )
        flash("An error occurred while saving the uploaded file. Please try again.", "error")
        return redirect(url_for("pdf.index"))

    # Extract text and metadata from the saved PDF with timing
    extract_t0 = time.perf_counter()
    extraction_result = extract_text_from_pdf(destination_path)
    extract_ms = (time.perf_counter() - extract_t0) * 1000

    # Handle extraction errors (e.g., password-protected or corrupted PDFs)
    if not extraction_result["success"]:
        if os.path.exists(destination_path):
            try:
                os.remove(destination_path)
            except OSError as cleanup_exc:
                logger.warning(
                    "[UPLOAD ERROR] Failed to clean up invalid PDF file '%s': %s",
                    destination_path,
                    cleanup_exc
                )
        flash(extraction_result["error"] or "Failed to extract text from the PDF.", "error")
        return redirect(url_for("pdf.index"))

    # Persist document metadata and content hash in SQLite database with current_user ownership
    try:
        doc_id = insert_document(
            filename=safe_filename,
            original_filename=file.filename,
            page_count=extraction_result["total_pages"],
            character_count=extraction_result["total_characters"],
            status="processed",
            content_hash=content_hash,
            user_id=current_user.id
        )
    except Exception as db_exc:
        logger.error(
            "[UPLOAD ERROR] Database insertion failed for '%s' (%s). Cleaning up file '%s': %s",
            file.filename,
            safe_filename,
            destination_path,
            db_exc
        )
        if os.path.exists(destination_path):
            try:
                os.remove(destination_path)
            except OSError as cleanup_exc:
                logger.warning(
                    "[UPLOAD ERROR] Failed to clean up orphaned file '%s': %s",
                    destination_path,
                    cleanup_exc
                )
        flash("A database error occurred while registering the document. Please try again.", "error")
        return redirect(url_for("pdf.index"))

    # Trigger best-effort semantic indexing for hybrid RAG (never fails a valid upload).
    # Skipped in TESTING mode unless explicitly enabled via AUTO_INDEX_ON_UPLOAD=True.
    auto_index_enabled = current_app.config.get(
        "AUTO_INDEX_ON_UPLOAD",
        not current_app.config.get("TESTING", False),
    )
    if auto_index_enabled and extraction_result.get("has_extractable_text") and doc_id:
        try:
            from ai.indexing_service import ensure_document_indexed
            index_status = ensure_document_indexed(
                document_id=doc_id,
                file_path=destination_path,
            )
            if index_status.get("indexed"):
                logger.info(
                    "[PERF] Upload Semantic Indexing Complete | User: %s | DocID: %s | Chunks: %d | Fresh: %s",
                    current_user.id,
                    doc_id,
                    index_status.get("chunk_count", 0),
                    index_status.get("freshly_indexed", False),
                )
            else:
                logger.warning(
                    "[INDEXING] Post-upload semantic indexing skipped/failed for DocID=%s (%s): %s. "
                    "Keyword retrieval remains available.",
                    doc_id,
                    safe_filename,
                    index_status.get("error") or "unknown error",
                )
        except Exception as idx_exc:
            logger.warning(
                "[INDEXING] Unexpected post-upload indexing error for DocID=%s (%s): %s. "
                "Keyword retrieval remains available.",
                doc_id,
                safe_filename,
                idx_exc,
            )

    total_upload_ms = (time.perf_counter() - upload_t0) * 1000
    logger.info(
        "[PERF] Upload & Extraction Complete | User: %s | Filename: %s | Pages: %d | Chars: %d | Hash: %s | Extraction: %.2f ms | Total Upload: %.2f ms",
        current_user.id,
        safe_filename,
        extraction_result["total_pages"],
        extraction_result["total_characters"],
        content_hash,
        extract_ms,
        total_upload_ms
    )

    # Check if summary is already cached
    cached_row = get_document_summary(safe_filename)
    cached_summary_result = None
    if cached_row:
        cached_summary_result = {
            "success": True,
            "summary": cached_row["summary"],
            "error": None,
            "model_used": cached_row["model_used"],
            "cached": True
        }

    # Clear previous Q&A session history for newly uploaded file (user-scoped)
    session.pop(f"qa_history_{current_user.id}_{safe_filename}", None)
    session.pop(f"qa_history_{safe_filename}", None)

    # Render results page with page-by-page extracted content and AI controls
    enriched_pages = _enrich_pages_with_explanations(extraction_result["pages"], safe_filename)
    return render_template(
        "result.html",
        filename=file.filename,
        stored_filename=safe_filename,
        total_pages=extraction_result["total_pages"],
        total_characters=extraction_result["total_characters"],
        has_extractable_text=extraction_result["has_extractable_text"],
        pages=enriched_pages,
        summary_result=cached_summary_result,
        qa_history=[]
    )


@pdf_bp.route("/history", methods=["GET"])
@login_required
def history():
    """
    Renders the document history page displaying documents owned strictly by the authenticated user, newest first.
    Excludes other users' documents and legacy unassigned documents.
    """
    documents = get_all_documents_for_user(current_user.id)
    return render_template("history.html", documents=documents)


@pdf_bp.route("/history/<int:doc_id>", methods=["GET"])
@pdf_bp.route("/analysis/<path:stored_filename>", methods=["GET"])
@pdf_bp.route("/analysis/<int:doc_id>", methods=["GET"])
@login_required
def view_analysis(doc_id: Optional[int] = None, stored_filename: Optional[str] = None):
    """
    Renders complete extraction and analysis results for an existing document owned by the authenticated user.
    Verifies user ownership before file, cache, or extraction access.
    Returns HTTP 404 if the document does not exist, belongs to another user, or is unassigned.
    """
    if doc_id is not None:
        doc = get_document_for_user(doc_id, current_user.id)
    elif stored_filename:
        if stored_filename.isdigit():
            doc = get_document_for_user(int(stored_filename), current_user.id)
        else:
            doc = None
        if not doc:
            doc = get_document_by_filename_for_user(stored_filename, current_user.id)
    else:
        doc = None

    if not doc:
        flash("Document record not found in history.", "error")
        return render_template("history.html", documents=get_all_documents_for_user(current_user.id)), 404

    upload_folder = current_app.config["UPLOAD_FOLDER"]
    is_valid, file_path = _validate_stored_filename(doc["filename"], upload_folder)
    if not is_valid:
        flash("Document file not found on disk or invalid filename.", "error")
        return redirect(url_for("pdf.history"))

    extract_t0 = time.perf_counter()
    extraction_result = extract_text_from_pdf(file_path)
    extract_ms = (time.perf_counter() - extract_t0) * 1000

    if not extraction_result["success"]:
        flash(extraction_result["error"] or "Failed to read document.", "error")
        return redirect(url_for("pdf.history"))

    cached_row = get_document_summary(doc["filename"])
    cached_summary_result = None
    if cached_row:
        cached_summary_result = {
            "success": True,
            "summary": cached_row["summary"],
            "error": None,
            "model_used": cached_row["model_used"],
            "cached": True
        }

    qa_history = session.get(f"qa_history_{current_user.id}_{doc['filename']}") or []
    enriched_pages = _enrich_pages_with_explanations(extraction_result["pages"], doc["filename"])

    return render_template(
        "result.html",
        filename=doc["original_filename"],
        stored_filename=doc["filename"],
        total_pages=extraction_result["total_pages"],
        total_characters=extraction_result["total_characters"],
        has_extractable_text=extraction_result["has_extractable_text"],
        pages=enriched_pages,
        summary_result=cached_summary_result,
        qa_history=qa_history
    )


@pdf_bp.route("/save-key", methods=["POST"])
def save_key():
    """
    Handles API key management.
    - In production environments, modifying server credentials via web requests
      is strictly forbidden (HTTP 403).
    - In development/staging environments, requires authenticated administrator
      privileges (is_admin=True) to modify application credentials.
    - Rejects unauthenticated requests with redirect/401 and non-admin requests with 403.
    - Protected by global CSRF validation. Never logs or echoes submitted keys.
    """
    is_prod = is_production_mode(current_app.config)
    web_config_enabled = current_app.config.get("ENABLE_WEB_KEY_CONFIG", not is_prod)

    # 1. Enforce production-mode restrictions
    if is_prod or not web_config_enabled:
        err_msg = "API key modification via web request is disabled in production. Please set GEMINI_API_KEY in your environment."
        if request.is_json:
            return jsonify({"success": False, "error": err_msg}), 403
        flash(err_msg, "error")
        return render_template("index.html"), 403

    # 2. Require authentication
    if not current_user.is_authenticated:
        if request.is_json:
            return jsonify({"success": False, "error": "Authentication required."}), 401
        flash("Please sign in to update application configuration.", "error")
        return redirect(url_for("auth.login", next=request.url))

    # 3. Require administrator privileges (key is application-wide)
    if not getattr(current_user, "is_admin", False):
        err_msg = "Administrator privileges required to modify application credentials."
        if request.is_json:
            return jsonify({"success": False, "error": err_msg}), 403
        flash(err_msg, "error")
        return render_template("index.html"), 403

    # 4. Extract credentials safely
    data = request.get_json(silent=True) if request.is_json else request.form
    if data is None:
        data = request.form

    api_key = str(data.get("gemini_api_key", "")).strip()
    return_url = str(data.get("return_url", "")).strip()

    if not api_key:
        if request.is_json:
            return jsonify({"success": False, "error": "API key cannot be empty."}), 400
        flash("API key cannot be empty.", "error")
    else:
        success = save_api_key(api_key)
        if success:
            logger.info("Application Gemini API key updated by admin user_id=%d", current_user.id)
            if request.is_json:
                return jsonify({"success": True, "message": "Google Gemini API key saved successfully."}), 200
            flash("Google Gemini API key saved successfully into .env!", "success")
        else:
            logger.error("Failed to save application Gemini API key by admin user_id=%d", current_user.id)
            if request.is_json:
                return jsonify({"success": False, "error": "Failed to save API key. Please check filesystem permissions."}), 500
            flash("Failed to save API key. Please check filesystem permissions or set GEMINI_API_KEY in your environment.", "error")

    if return_url and is_safe_redirect_url(return_url):
        return redirect(return_url)
    return redirect(url_for("pdf.index"))


@pdf_bp.route("/summarize", methods=["POST"])
@login_required
def summarize():
    """
    Generates an executive summary for an uploaded document using Gemini.
    Strictly verifies authenticated document ownership before accessing caches, files, or Gemini.
    Checks SQLite cache first to eliminate duplicate API requests.
    Supports force-regeneration via 'regenerate=true'.
    """
    summarize_t0 = time.perf_counter()

    # Rate limiting guard
    reqs, win = current_app.config.get("RATELIMIT_SUMMARIZE", (15, 600))
    is_limited, retry_after = check_rate_limit("summarize", reqs, win)
    if is_limited:
        return rate_limit_response(
            retry_after,
            message=f"Summarization rate limit exceeded. Please wait {retry_after} seconds before requesting another summary."
        )

    data = request.get_json(silent=True) if request.is_json else request.form
    if data is None:
        data = request.form

    stored_filename = str(data.get("stored_filename", "")).strip()
    regenerate = str(data.get("regenerate", "")).strip().lower() in ("true", "1")

    # Authorize document ownership before any cache lookup, file access, or Gemini call
    doc = get_document_by_filename_for_user(stored_filename, current_user.id)
    if not doc:
        if request.is_json:
            return jsonify({"success": False, "error": "Document not found."}), 404
        flash("Document record not found in history.", "error")
        return render_template("history.html", documents=get_all_documents_for_user(current_user.id)), 404

    original_filename = doc["original_filename"]

    is_valid, file_path = _validate_stored_filename(stored_filename, current_app.config["UPLOAD_FOLDER"])
    if not is_valid:
        if request.is_json:
            return jsonify({"success": False, "error": "Invalid document reference or file not found."}), 404
        flash("Invalid document reference or file not found.", "error")
        return redirect(url_for("pdf.history"))

    # 1. Check SQLite summary cache unless force-regenerating
    cached_row = get_document_summary(stored_filename) if not regenerate else None
    if cached_row:
        total_ms = (time.perf_counter() - summarize_t0) * 1000
        logger.info(
            "[PERF] Summarize CACHE HIT | User: %s | File: %s | Model: %s | Latency: %.2f ms (Saved Gemini Call)",
            current_user.id,
            stored_filename,
            cached_row["model_used"],
            total_ms
        )
        summary_result = {
            "success": True,
            "summary": cached_row["summary"],
            "error": None,
            "model_used": cached_row["model_used"],
            "cached": True,
            "timing_ms": {"prep_ms": 0.0, "api_ms": 0.0, "total_ms": total_ms}
        }

        # Need pages for rendering result.html
        extract_t0 = time.perf_counter()
        extraction_result = extract_text_from_pdf(file_path)
        extract_ms = (time.perf_counter() - extract_t0) * 1000

        if request.is_json:
            return jsonify(summary_result)

        qa_history = session.get(f"qa_history_{current_user.id}_{stored_filename}") or []
        enriched_pages = _enrich_pages_with_explanations(extraction_result["pages"], stored_filename)
        return render_template(
            "result.html",
            filename=original_filename,
            stored_filename=stored_filename,
            total_pages=extraction_result["total_pages"],
            total_characters=extraction_result["total_characters"],
            has_extractable_text=extraction_result["has_extractable_text"],
            pages=enriched_pages,
            summary_result=summary_result,
            qa_history=qa_history
        )

    # 2. Cache miss or explicit regeneration: extract and call Gemini
    if regenerate:
        delete_document_summary(stored_filename)

    extract_t0 = time.perf_counter()
    extraction_result = extract_text_from_pdf(file_path)
    extract_ms = (time.perf_counter() - extract_t0) * 1000

    summary_result = summarize_document(
        extraction_result["pages"],
        document_title=original_filename,
        total_pages=extraction_result["total_pages"]
    )
    summary_result["cached"] = False

    # 3. Cache successful summary in SQLite
    if summary_result["success"]:
        save_document_summary(
            filename=stored_filename,
            summary=summary_result["summary"],
            model_used=summary_result["model_used"]
        )

    total_summarize_ms = (time.perf_counter() - summarize_t0) * 1000
    logger.info(
        "[PERF] Summarize Finished | User: %s | File: %s | Extraction: %.2f ms | Success: %s | Total Route: %.2f ms",
        current_user.id,
        stored_filename,
        extract_ms,
        summary_result["success"],
        total_summarize_ms
    )

    if request.is_json:
        return jsonify(summary_result)

    qa_history = session.get(f"qa_history_{current_user.id}_{stored_filename}") or []
    enriched_pages = _enrich_pages_with_explanations(extraction_result["pages"], stored_filename)
    return render_template(
        "result.html",
        filename=original_filename,
        stored_filename=stored_filename,
        total_pages=extraction_result["total_pages"],
        total_characters=extraction_result["total_characters"],
        has_extractable_text=extraction_result["has_extractable_text"],
        pages=enriched_pages,
        summary_result=summary_result,
        qa_history=qa_history
    )


@pdf_bp.route("/ask", methods=["POST"])
@login_required
def ask():
    """
    Answers a user question grounded in the uploaded document using Gemini.
    Strictly verifies authenticated document ownership before accessing extraction, retrieval, or Gemini.
    Logs structured timings for PDF extraction, chunk retrieval, and Gemini inference.
    """
    ask_t0 = time.perf_counter()

    # Support both Form submission and JSON payload
    data = request.get_json(silent=True) if request.is_json else request.form
    if data is None:
        data = request.form

    stored_filename = str(data.get("stored_filename", "")).strip()
    question = str(data.get("question", "")).strip()

    # Authorize document ownership before any extraction, retrieval, or Gemini call
    doc = get_document_by_filename_for_user(stored_filename, current_user.id)
    if not doc:
        if request.is_json or request.headers.get("Accept") == "application/json":
            return jsonify({"success": False, "error": "Document not found."}), 404
        flash("Document record not found in history.", "error")
        return render_template("history.html", documents=get_all_documents_for_user(current_user.id)), 404

    original_filename = doc["original_filename"]
    doc_id = doc["id"]

    is_valid, file_path = _validate_stored_filename(stored_filename, current_app.config["UPLOAD_FOLDER"])
    if not is_valid:
        if request.is_json or request.headers.get("Accept") == "application/json":
            return jsonify({"success": False, "error": "Invalid document reference or file not found."}), 404
        flash("Invalid document reference or file not found.", "error")
        return redirect(url_for("pdf.history"))

    history_key = f"qa_history_{current_user.id}_{stored_filename}"

    # Handle explicit clear conversation request
    is_clear = str(data.get("clear_chat", "")).strip().lower() in ("true", "1")
    if is_clear:
        session.pop(history_key, None)
        qa_history = []
        qa_result = None
        question = ""
        if request.is_json or request.headers.get("Accept") == "application/json":
            return jsonify({"success": True, "cleared": True})
        extract_t0 = time.perf_counter()
        extraction_result = extract_text_from_pdf(file_path)
    else:
        if not question:
            if request.is_json or request.headers.get("Accept") == "application/json":
                return jsonify({"success": False, "error": "Please enter a question about the document."}), 400
            flash("Please enter a question about the document.", "error")
            return redirect(url_for("pdf.history"))

        # Rate limiting guard for question answering
        reqs, win = current_app.config.get("RATELIMIT_ASK", (30, 600))
        is_limited, retry_after = check_rate_limit("ask", reqs, win)
        if is_limited:
            return rate_limit_response(
                retry_after,
                message=f"Question rate limit exceeded. Please wait {retry_after} seconds before asking another question."
            )

        extract_t0 = time.perf_counter()
        extraction_result = extract_text_from_pdf(file_path)
        extract_ms = (time.perf_counter() - extract_t0) * 1000

        qa_result = answer_pdf_question(
            extraction_result["pages"],
            question,
            document_id=doc_id,
            file_path=file_path,
            total_pages=extraction_result["total_pages"]
        )

        total_ask_ms = (time.perf_counter() - ask_t0) * 1000
        logger.info(
            "[PERF] QA Finished | User: %s | File: %s | Extraction: %.2f ms | Success: %s | Total Route: %.2f ms",
            current_user.id,
            stored_filename,
            extract_ms,
            qa_result["success"],
            total_ask_ms
        )

        qa_history = session.get(history_key) or []
        if qa_result.get("success"):
            max_turns = current_app.config.get("MAX_QA_HISTORY_TURNS", DEFAULT_MAX_QA_HISTORY_TURNS)
            max_q_chars = current_app.config.get("MAX_QA_QUESTION_CHARS", DEFAULT_MAX_QA_QUESTION_CHARS)
            max_a_chars = current_app.config.get("MAX_QA_ANSWER_CHARS", DEFAULT_MAX_QA_ANSWER_CHARS)

            raw_answer = qa_result.get("answer", "").strip()
            compact_answer = raw_answer[:max_a_chars] if len(raw_answer) > max_a_chars else raw_answer

            citations_for_history = qa_result.get("verified_citations") or qa_result.get("page_citations") or []

            qa_history.append({
                "question": question[:max_q_chars],
                "answer": compact_answer,
                "page_citations": citations_for_history[:10],
                "verified_citations": (qa_result.get("verified_citations") or [])[:10],
                "citation_status": qa_result.get("citation_status", "not_applicable"),
                "insufficient_evidence": qa_result.get("insufficient_evidence", False),
                "model_used": qa_result.get("model_used", ""),
                "success": True
            })
            # Bound history entries to maintain safe client-side cookie limits
            if len(qa_history) > max_turns:
                qa_history = qa_history[-max_turns:]

            # Prune any old qa_history keys from other documents to prevent cookie accumulation
            valid_qa_keys = {history_key}
            for k in list(session.keys()):
                if k.startswith("qa_history_") and k not in valid_qa_keys:
                    session.pop(k, None)

            session[history_key] = qa_history

    # Also pass existing cached summary if available
    cached_row = get_document_summary(stored_filename)
    summary_result = None
    if cached_row:
        summary_result = {
            "success": True,
            "summary": cached_row["summary"],
            "model_used": cached_row["model_used"],
            "cached": True
        }

    if request.is_json or request.headers.get("Accept") == "application/json":
        return jsonify(qa_result if qa_result else {"success": True, "cleared": True})

    # Prepare display history: current turn displays full response while cookie retains bounded excerpt
    rendered_history = [dict(item) for item in qa_history]
    if qa_result and qa_result.get("success") and rendered_history:
        rendered_history[-1]["answer"] = qa_result.get("answer", "")
        rendered_history[-1]["evidence_passages"] = qa_result.get("evidence_passages", [])
        rendered_history[-1]["citation_status"] = qa_result.get("citation_status", "not_applicable")
        rendered_history[-1]["verified_citations"] = qa_result.get("verified_citations", [])
    elif qa_result and qa_result.get("citation_status") == "invalid":
        # Unsuccessful invalid turns are not persisted to session, but must be rendered for the active response
        rendered_history.append({
            "question": question,
            "answer": qa_result.get("answer", ""),
            "page_citations": qa_result.get("page_citations", []),
            "verified_citations": qa_result.get("verified_citations", []),
            "citation_status": "invalid",
            "insufficient_evidence": False,
            "evidence_passages": qa_result.get("evidence_passages", []),
            "model_used": qa_result.get("model_used", ""),
            "success": False
        })

    enriched_pages = _enrich_pages_with_explanations(extraction_result["pages"], stored_filename)
    return render_template(
        "result.html",
        filename=original_filename,
        stored_filename=stored_filename,
        total_pages=extraction_result["total_pages"],
        total_characters=extraction_result["total_characters"],
        has_extractable_text=extraction_result["has_extractable_text"],
        pages=enriched_pages,
        summary_result=summary_result,
        qa_result=qa_result,
        qa_history=rendered_history,
        last_question=question
    )


_page_explain_registry_lock = threading.Lock()
_page_explain_inflight: Dict[Tuple[str, int], Dict[str, Any]] = {}


@contextmanager
def _acquire_page_explain_lock(stored_filename: str, page_number: int):
    """
    Reference-counted per-(document, page) single-flight lock with exception-safe cleanup.
    Prevents duplicate concurrent Gemini calls for the same uncached page while allowing
    different pages or documents to proceed independently.
    """
    key = (stored_filename, int(page_number))
    with _page_explain_registry_lock:
        entry = _page_explain_inflight.get(key)
        if entry is None:
            entry = {"lock": threading.Lock(), "waiters": 0}
            _page_explain_inflight[key] = entry
        entry["waiters"] += 1

    page_lock = entry["lock"]
    acquired = False
    try:
        acquired = page_lock.acquire()
        yield
    finally:
        if acquired:
            page_lock.release()
        with _page_explain_registry_lock:
            entry["waiters"] -= 1
            if entry["waiters"] <= 0:
                _page_explain_inflight.pop(key, None)


@pdf_bp.route("/explain-page", methods=["POST"])
@login_required
def explain_page():
    """
    Generates and caches a publication-grade walkthrough of an individual PDF page.
    Verifies authentication, input validity, and document ownership before checking caches
    or consuming explanation-generation rate limit quota. Coordinates single-flight page
    generation and preserves previously cached explanations if regeneration fails.
    """
    explain_t0 = time.perf_counter()

    # Support both Form submission and JSON payload
    data = request.get_json(silent=True) or request.form

    stored_filename = (data.get("stored_filename") or "").strip()
    page_num_str = str(data.get("page_number", "")).strip()
    regenerate = str(data.get("regenerate", "")).strip().lower() in ("true", "1")

    if not page_num_str.isdigit() or int(page_num_str) < 1:
        return jsonify({"success": False, "error": "Invalid or missing page number."}), 400

    page_number = int(page_num_str)

    # Authorize document ownership and valid file before cache lookup, quota consumption, or Gemini call
    doc = get_document_by_filename_for_user(stored_filename, current_user.id)
    if not doc:
        return jsonify({"success": False, "error": "Document not found."}), 404

    original_filename = doc["original_filename"]

    is_valid, file_path = _validate_stored_filename(stored_filename, current_app.config["UPLOAD_FOLDER"])
    if not is_valid:
        return jsonify({"success": False, "error": "Invalid document reference or file not found."}), 404

    # 1. Check SQLite cache before consuming rate limit quota unless force-regenerating
    cached = get_page_explanation(stored_filename, page_number) if not regenerate else None
    if cached:
        total_ms = (time.perf_counter() - explain_t0) * 1000
        logger.info(
            "[PERF] Page Explain CACHE HIT | User: %s | File: %s | Page: %d | Latency: %.2f ms",
            current_user.id,
            stored_filename,
            page_number,
            total_ms
        )
        return jsonify({
            "success": True,
            "page_number": page_number,
            "explanation": cached["explanation"],
            "model_used": cached["model_used"],
            "cached": True,
            "timing_ms": {"api_ms": 0.0, "total_ms": total_ms}
        })

    # 2. Single-flight deduplication per (stored_filename, page_number)
    with _acquire_page_explain_lock(stored_filename, page_number):
        if not regenerate:
            cached = get_page_explanation(stored_filename, page_number)
            if cached:
                total_ms = (time.perf_counter() - explain_t0) * 1000
                logger.info(
                    "[PERF] Page Explain SINGLE-FLIGHT CACHE HIT | User: %s | File: %s | Page: %d | Latency: %.2f ms",
                    current_user.id,
                    stored_filename,
                    page_number,
                    total_ms
                )
                return jsonify({
                    "success": True,
                    "page_number": page_number,
                    "explanation": cached["explanation"],
                    "model_used": cached["model_used"],
                    "cached": True,
                    "timing_ms": {"api_ms": 0.0, "total_ms": total_ms}
                })

        # 3. Enforce rate limiting guard (30 requests / 10 min) only on uncached/regeneration requests
        reqs, win = current_app.config.get("RATELIMIT_EXPLAIN", (30, 600))
        is_limited, retry_after = check_rate_limit("explain", reqs, win)
        if is_limited:
            return rate_limit_response(
                retry_after,
                message=f"Page explanation rate limit exceeded. Please wait {retry_after} seconds before requesting another explanation."
            )

        # 4. Extract only the requested page instead of parsing the entire PDF
        extraction_result = extract_single_page_from_pdf(file_path, page_number)
        if not extraction_result["success"]:
            if extraction_result.get("page_not_found"):
                return jsonify({"success": False, "error": f"Page {page_number} not found in document."}), 404
            return jsonify({"success": False, "error": extraction_result["error"] or "Failed to read PDF."}), 500

        # 5. Generate structured explanation with Gemini (do NOT pre-delete cache on regenerate)
        result = explain_page_content(
            page_number=page_number,
            page_text=extraction_result["text"],
            total_pages=extraction_result["total_pages"],
            document_title=original_filename
        )

        # 6. Cache/overwrite explanation in SQLite ONLY upon successful generation
        if result["success"]:
            save_page_explanation(
                filename=stored_filename,
                page_number=page_number,
                explanation=result["explanation"],
                model_used=result["model_used"]
            )

    total_ms = (time.perf_counter() - explain_t0) * 1000
    result["cached"] = False
    if "timing_ms" in result:
        result["timing_ms"]["total_ms"] = total_ms

    logger.info(
        "[PERF] Page Explain Complete | User: %s | File: %s | Page: %d | Success: %s | Total: %.2f ms",
        current_user.id,
        stored_filename,
        page_number,
        result["success"],
        total_ms
    )

    return jsonify(result)


@pdf_bp.route("/csrf-token", methods=["GET"])
def get_csrf_token():
    """
    Returns a fresh CSRF token for asynchronous client requests.
    Enables automatic token renewal without requiring a full page refresh.
    """
    token = generate_csrf()
    return jsonify({"success": True, "csrf_token": token})

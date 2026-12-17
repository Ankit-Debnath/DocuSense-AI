"""
Database Models & Query Helpers
Provides clean, parameterized data-access functions for document records, summaries, chunks, and users.
Features binary embedding vector serialization via Python struct and secure password hashing.
"""

import logging
import math
import os
import struct
from typing import Any, Dict, List, Optional
import sqlite3
import secrets
import time
from flask import current_app
from werkzeug.security import generate_password_hash, check_password_hash
from database.db import get_db

logger = logging.getLogger("pdf_analyzer.database")


def insert_document(
    filename: str,
    original_filename: str,
    page_count: int,
    character_count: int,
    status: str = "processed",
    content_hash: Optional[str] = None,
    user_id: Optional[int] = None,
    db_path: Optional[str] = None
) -> int:
    """
    Inserts a newly processed document record into the SQLite database.
    Uses parameterized queries ('?') to completely prevent SQL injection.
    Supports optional user_id for multi-user document ownership.

    Returns:
        int: The primary key ID of the newly inserted record.
    """
    conn = get_db(db_path)
    try:
        cursor = conn.cursor()

        query = """
            INSERT INTO documents (filename, original_filename, page_count, character_count, status, content_hash, user_id)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """
        cursor.execute(query, (filename, original_filename, page_count, character_count, status, content_hash, user_id))
        conn.commit()

        doc_id = cursor.lastrowid
        return doc_id
    finally:
        if db_path is not None and conn is not None:
            conn.close()


def get_all_documents(db_path: Optional[str] = None) -> List[sqlite3.Row]:
    """
    Retrieves all previously uploaded documents, ordered newest first.
    """
    conn = get_db(db_path)
    try:
        cursor = conn.cursor()

        query = """
            SELECT id, filename, original_filename, upload_time, page_count, character_count, status, content_hash, user_id
            FROM documents
            ORDER BY upload_time DESC, id DESC
        """
        cursor.execute(query)
        rows = cursor.fetchall()
        return rows
    finally:
        if db_path is not None and conn is not None:
            conn.close()


def get_document_by_id(doc_id: int, db_path: Optional[str] = None) -> Optional[sqlite3.Row]:
    """
    Retrieves a single document record by its primary key ID.
    Uses parameterized query to prevent SQL injection.
    """
    conn = get_db(db_path)
    try:
        cursor = conn.cursor()

        query = """
            SELECT id, filename, original_filename, upload_time, page_count, character_count, status, content_hash, user_id
            FROM documents
            WHERE id = ?
        """
        cursor.execute(query, (doc_id,))
        row = cursor.fetchone()
        return row
    finally:
        if db_path is not None and conn is not None:
            conn.close()


def get_document_by_content_hash(
    content_hash: str,
    db_path: Optional[str] = None
) -> Optional[sqlite3.Row]:
    """
    Retrieves an existing processed document matching a content hash (SHA-256).
    Returns the most recent matching record, or None if no match.
    """
    if not content_hash:
        return None

    conn = get_db(db_path)
    try:
        cursor = conn.cursor()

        query = """
            SELECT id, filename, original_filename, upload_time, page_count, character_count, status, content_hash, user_id
            FROM documents
            WHERE content_hash = ? AND status = 'processed'
            ORDER BY id DESC
            LIMIT 1
        """
        cursor.execute(query, (content_hash,))
        row = cursor.fetchone()
        return row
    finally:
        if db_path is not None and conn is not None:
            conn.close()


def get_document_by_filename(
    filename: str,
    db_path: Optional[str] = None
) -> Optional[sqlite3.Row]:
    """
    Retrieves a single document record by its stored filename.
    """
    if not filename:
        return None

    conn = get_db(db_path)
    try:
        cursor = conn.cursor()

        query = """
            SELECT id, filename, original_filename, upload_time, page_count, character_count, status, content_hash, user_id
            FROM documents
            WHERE filename = ?
            ORDER BY id DESC
            LIMIT 1
        """
        cursor.execute(query, (filename,))
        row = cursor.fetchone()
        return row
    finally:
        if db_path is not None and conn is not None:
            conn.close()


def get_document_for_user(
    doc_id: int,
    user_id: int,
    db_path: Optional[str] = None
) -> Optional[sqlite3.Row]:
    """
    Retrieves a single document record strictly scoped to the authenticated owner.
    Returns None if the document does not exist, belongs to another user,
    or is an unassigned legacy document (user_id IS NULL).
    """
    if not isinstance(doc_id, int) or doc_id <= 0:
        return None
    if not isinstance(user_id, int) or user_id <= 0:
        return None

    conn = get_db(db_path)
    try:
        cursor = conn.cursor()
        query = """
            SELECT id, filename, original_filename, upload_time, page_count, character_count, status, content_hash, user_id
            FROM documents
            WHERE id = ? AND user_id = ?
        """
        cursor.execute(query, (doc_id, user_id))
        return cursor.fetchone()
    finally:
        if db_path is not None and conn is not None:
            conn.close()


def get_document_by_filename_for_user(
    filename: str,
    user_id: int,
    db_path: Optional[str] = None
) -> Optional[sqlite3.Row]:
    """
    Retrieves a single document record by stored filename strictly scoped to the authenticated owner.
    Returns None if the document does not exist, belongs to another user,
    or is an unassigned legacy document (user_id IS NULL).
    """
    if not filename or not isinstance(filename, str):
        return None
    if not isinstance(user_id, int) or user_id <= 0:
        return None

    conn = get_db(db_path)
    try:
        cursor = conn.cursor()
        query = """
            SELECT id, filename, original_filename, upload_time, page_count, character_count, status, content_hash, user_id
            FROM documents
            WHERE filename = ? AND user_id = ?
            ORDER BY id DESC
            LIMIT 1
        """
        cursor.execute(query, (filename, user_id))
        return cursor.fetchone()
    finally:
        if db_path is not None and conn is not None:
            conn.close()


def get_all_documents_for_user(
    user_id: int,
    db_path: Optional[str] = None
) -> List[sqlite3.Row]:
    """
    Retrieves all documents owned by a specific authenticated user, ordered newest first.
    Never returns unassigned legacy documents (user_id IS NULL) or documents owned by other users.
    """
    if not isinstance(user_id, int) or user_id <= 0:
        return []

    conn = get_db(db_path)
    try:
        cursor = conn.cursor()
        query = """
            SELECT id, filename, original_filename, upload_time, page_count, character_count, status, content_hash, user_id
            FROM documents
            WHERE user_id = ?
            ORDER BY upload_time DESC, id DESC
        """
        cursor.execute(query, (user_id,))
        return cursor.fetchall()
    finally:
        if db_path is not None and conn is not None:
            conn.close()


def get_document_by_content_hash_and_user(
    content_hash: str,
    user_id: int,
    db_path: Optional[str] = None
) -> Optional[sqlite3.Row]:
    """
    Retrieves an existing processed document matching a content hash (SHA-256)
    strictly scoped to the specified user.
    Never returns legacy documents or documents owned by other users.
    """
    if not content_hash or not isinstance(content_hash, str):
        return None
    if not isinstance(user_id, int) or user_id <= 0:
        return None

    conn = get_db(db_path)
    try:
        cursor = conn.cursor()
        query = """
            SELECT id, filename, original_filename, upload_time, page_count, character_count, status, content_hash, user_id
            FROM documents
            WHERE content_hash = ? AND user_id = ? AND status = 'processed'
            ORDER BY id DESC
            LIMIT 1
        """
        cursor.execute(query, (content_hash, user_id))
        return cursor.fetchone()
    finally:
        if db_path is not None and conn is not None:
            conn.close()


def save_document_summary(
    filename: str,
    summary: str,
    model_used: str,
    db_path: Optional[str] = None
) -> bool:
    """
    Saves or updates a generated summary for a document in the cache table.
    Gracefully catches and logs database errors so cache failures never crash the app.
    """
    conn = None
    try:
        conn = get_db(db_path)
        cursor = conn.cursor()

        query = """
            INSERT INTO document_summaries (filename, summary, model_used, created_at)
            VALUES (?, ?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(filename) DO UPDATE SET
                summary = excluded.summary,
                model_used = excluded.model_used,
                created_at = CURRENT_TIMESTAMP
        """
        cursor.execute(query, (filename, summary, model_used))
        conn.commit()
        return True
    except Exception as exc:
        logger.warning("Cache save failed for '%s': %s", filename, exc)
        return False
    finally:
        if db_path is not None and conn is not None:
            conn.close()


def get_document_summary(
    filename: str,
    db_path: Optional[str] = None
) -> Optional[sqlite3.Row]:
    """
    Retrieves a cached summary from the database for a document.
    Returns None if no cached summary exists.
    """
    conn = None
    try:
        conn = get_db(db_path)
        cursor = conn.cursor()

        query = """
            SELECT filename, summary, model_used, created_at
            FROM document_summaries
            WHERE filename = ?
        """
        cursor.execute(query, (filename,))
        row = cursor.fetchone()
        return row
    except Exception as exc:
        logger.warning("Cache lookup failed for '%s': %s", filename, exc)
        return None
    finally:
        if db_path is not None and conn is not None:
            conn.close()


def delete_document_summary(
    filename: str,
    db_path: Optional[str] = None
) -> bool:
    """
    Deletes a cached summary for a document (used when explicitly regenerating).
    Gracefully catches and logs database errors so cache failures never crash the app.
    """
    conn = None
    try:
        conn = get_db(db_path)
        cursor = conn.cursor()

        query = "DELETE FROM document_summaries WHERE filename = ?"
        cursor.execute(query, (filename,))
        conn.commit()
        return True
    except Exception as exc:
        logger.warning("Cache deletion failed for '%s': %s", filename, exc)
        return False
    finally:
        if db_path is not None and conn is not None:
            conn.close()


def save_page_explanation(
    filename: str,
    page_number: int,
    explanation: str,
    model_used: str,
    db_path: Optional[str] = None
) -> bool:
    """
    Saves or updates a structured technical explanation for a specific page in SQLite.
    Gracefully catches and logs errors so database issues never crash the app.
    """
    conn = None
    try:
        conn = get_db(db_path)
        cursor = conn.cursor()

        query = """
            INSERT INTO page_explanations (filename, page_number, explanation, model_used, created_at)
            VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(filename, page_number) DO UPDATE SET
                explanation = excluded.explanation,
                model_used = excluded.model_used,
                created_at = CURRENT_TIMESTAMP
        """
        cursor.execute(query, (filename, page_number, explanation, model_used))
        conn.commit()
        return True
    except Exception as exc:
        logger.warning("Failed to save page explanation for '%s' p%d: %s", filename, page_number, exc)
        return False
    finally:
        if db_path is not None and conn is not None:
            conn.close()


def get_page_explanation(
    filename: str,
    page_number: int,
    db_path: Optional[str] = None
) -> Optional[sqlite3.Row]:
    """
    Retrieves a cached page explanation from SQLite for a specific document and page.
    """
    conn = None
    try:
        conn = get_db(db_path)
        cursor = conn.cursor()

        query = """
            SELECT filename, page_number, explanation, model_used, created_at
            FROM page_explanations
            WHERE filename = ? AND page_number = ?
        """
        cursor.execute(query, (filename, page_number))
        return cursor.fetchone()
    except Exception as exc:
        logger.warning("Failed to get page explanation for '%s' p%d: %s", filename, page_number, exc)
        return None
    finally:
        if db_path is not None and conn is not None:
            conn.close()


def get_document_page_explanations(
    filename: str,
    db_path: Optional[str] = None
) -> Dict[int, Dict[str, Any]]:
    """
    Retrieves all cached page explanations for a document as a dict keyed by page_number.
    """
    conn = None
    try:
        conn = get_db(db_path)
        cursor = conn.cursor()

        query = """
            SELECT page_number, explanation, model_used, created_at
            FROM page_explanations
            WHERE filename = ?
            ORDER BY page_number ASC
        """
        cursor.execute(query, (filename,))
        rows = cursor.fetchall()
        result: Dict[int, Dict[str, Any]] = {}
        for row in rows:
            result[row["page_number"]] = {
                "explanation": row["explanation"],
                "model_used": row["model_used"],
                "created_at": row["created_at"]
            }
        return result
    except Exception as exc:
        logger.warning("Failed to get all page explanations for '%s': %s", filename, exc)
        return {}
    finally:
        if db_path is not None and conn is not None:
            conn.close()


def delete_page_explanation(
    filename: str,
    page_number: int,
    db_path: Optional[str] = None
) -> bool:
    """
    Deletes a specific page explanation cache entry.
    """
    conn = None
    try:
        conn = get_db(db_path)
        cursor = conn.cursor()

        query = "DELETE FROM page_explanations WHERE filename = ? AND page_number = ?"
        cursor.execute(query, (filename, page_number))
        conn.commit()
        return True
    except Exception as exc:
        logger.warning("Failed to delete page explanation for '%s' p%d: %s", filename, page_number, exc)
        return False
    finally:
        if db_path is not None and conn is not None:
            conn.close()


# ---------------------------------------------------------------------------
# Vector Embedding Serialization (Python struct IEEE 754 32-bit float '<f')
# ---------------------------------------------------------------------------

def serialize_embedding(vector: List[float]) -> bytes:
    """
    Serializes a floating-point embedding vector into a compact binary BLOB using Python's struct module.

    Representation:
        Uses standard IEEE 754 32-bit single-precision floating point ('<f' little-endian).
        Serializing Python 64-bit double-precision floats to 32-bit floats introduces minor precision
        loss beyond 7 significant decimal digits (e.g. ~1e-7 relative difference), which is the standard,
        native representation for deep learning embedding vectors while halving the storage size compared to 64-bit doubles.

    Parameters:
        vector: Non-empty sequence of finite numeric float values.

    Returns:
        bytes: Binary representation (4 bytes per dimension).

    Raises:
        ValueError: If vector is empty, contains non-numeric values, or contains non-finite values (NaN/Inf).
    """
    if not isinstance(vector, (list, tuple)) or len(vector) == 0:
        raise ValueError("Embedding vector must be a non-empty sequence of numbers.")

    clean_vector: List[float] = []
    for idx, val in enumerate(vector):
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ValueError(f"Embedding value at index {idx} is non-numeric: {val!r}")
        f_val = float(val)
        if not math.isfinite(f_val):
            raise ValueError(f"Embedding value at index {idx} is non-finite (NaN or Inf): {val!r}")
        clean_vector.append(f_val)

    return struct.pack(f"<{len(clean_vector)}f", *clean_vector)


def deserialize_embedding(blob: bytes, expected_dimension: Optional[int] = None) -> List[float]:
    """
    Deserializes a binary BLOB into a list of Python floats using IEEE 754 32-bit float unpack ('<f').

    Parameters:
        blob: Binary bytes object containing serialized 32-bit floats.
        expected_dimension: Optional expected dimension to validate.

    Returns:
        List[float]: The recovered embedding vector.

    Raises:
        TypeError: If blob is not a bytes-like object.
        ValueError: If blob is empty, length is not a multiple of 4, dimension mismatches,
                    or unpacked values contain non-finite numbers.
    """
    if not isinstance(blob, (bytes, bytearray, memoryview)):
        raise TypeError(f"Embedding BLOB must be bytes-like object, got {type(blob).__name__}.")

    if len(blob) == 0:
        raise ValueError("Embedding BLOB cannot be empty.")

    if len(blob) % 4 != 0:
        raise ValueError(f"Malformed embedding BLOB length ({len(blob)} bytes): must be a multiple of 4.")

    dimension = len(blob) // 4
    if expected_dimension is not None and dimension != expected_dimension:
        raise ValueError(
            f"Embedding dimension mismatch: expected {expected_dimension}, but BLOB contains {dimension} dimensions."
        )

    raw_floats = struct.unpack(f"<{dimension}f", blob)
    clean_vector = list(raw_floats)
    for idx, val in enumerate(clean_vector):
        if not math.isfinite(val):
            raise ValueError(f"Malformed embedding BLOB: value at index {idx} unpacked to non-finite float.")

    return clean_vector


# ---------------------------------------------------------------------------
# Document Chunks Persistence Helpers
# ---------------------------------------------------------------------------

def save_document_chunks(
    document_id: int,
    chunks: List[Dict[str, Any]],
    db_path: Optional[str] = None
) -> bool:
    """
    Atomically saves or replaces chunks for a document in SQLite.
    Executes within a single transaction with automatic rollback on error.

    Parameters:
        document_id: Existing document integer ID.
        chunks: List of chunk dictionaries. Each dict should contain:
            - chunk_index: int (0-based stable index)
            - page_number: int (1-based PDF page)
            - chunk_text: str (non-empty chunk text)
            - char_count: Optional[int] (defaults to len(chunk_text))
            - embedding: bytes (serialized BLOB) or List[float] (will be serialized)
            - embedding_dim: int (e.g. 768)
            - embedding_model: str (e.g. 'models/gemini-embedding-001')
        db_path: Optional custom database path for testing.

    Returns:
        bool: True if chunks were successfully persisted, False otherwise.
    """
    if not isinstance(document_id, int) or document_id <= 0:
        logger.error("Invalid document_id for saving chunks: %r", document_id)
        return False

    if not isinstance(chunks, list):
        logger.error("Chunks must be a list for document_id=%d", document_id)
        return False

    conn = None
    try:
        conn = get_db(db_path)
        with conn:
            cursor = conn.cursor()

            # Verify document exists to preserve foreign-key integrity
            cursor.execute("SELECT id FROM documents WHERE id = ?", (document_id,))
            if not cursor.fetchone():
                logger.error("Cannot save chunks: Document id=%d does not exist.", document_id)
                return False

            # Delete any previous chunks for this document to ensure clean re-indexing
            cursor.execute("DELETE FROM document_chunks WHERE document_id = ?", (document_id,))

            if not chunks:
                return True

            prepared_rows = []
            for item in chunks:
                chunk_idx = item["chunk_index"]
                page_num = item["page_number"]
                chunk_txt = item["chunk_text"]
                char_count = item.get("char_count", len(chunk_txt))
                raw_emb = item["embedding"]
                dim = item["embedding_dim"]
                model_name = item.get("embedding_model") or "gemini-embedding-001"

                # Serialize if list of floats passed
                if isinstance(raw_emb, (list, tuple)):
                    blob_emb = serialize_embedding(raw_emb)
                elif isinstance(raw_emb, (bytes, bytearray, memoryview)):
                    blob_emb = bytes(raw_emb)
                else:
                    raise TypeError(f"Invalid embedding type: {type(raw_emb).__name__}")

                prepared_rows.append((
                    document_id,
                    chunk_idx,
                    page_num,
                    chunk_txt,
                    char_count,
                    blob_emb,
                    dim,
                    model_name
                ))

            insert_query = """
                INSERT INTO document_chunks (
                    document_id,
                    chunk_index,
                    page_number,
                    chunk_text,
                    char_count,
                    embedding,
                    embedding_dim,
                    embedding_model
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """
            cursor.executemany(insert_query, prepared_rows)
        return True
    except Exception as exc:
        logger.error("Failed to save chunks for document_id=%d: %s", document_id, exc)
        return False
    finally:
        if db_path is not None and conn is not None:
            conn.close()


def get_document_chunks(
    document_id: int,
    db_path: Optional[str] = None
) -> List[sqlite3.Row]:
    """
    Retrieves all stored chunks and embeddings for a document, ordered by chunk_index.
    """
    if not isinstance(document_id, int) or document_id <= 0:
        return []

    conn = None
    try:
        conn = get_db(db_path)
        cursor = conn.cursor()
        query = """
            SELECT id, document_id, chunk_index, page_number, chunk_text,
                   char_count, embedding, embedding_dim, embedding_model, created_at
            FROM document_chunks
            WHERE document_id = ?
            ORDER BY chunk_index ASC
        """
        cursor.execute(query, (document_id,))
        return cursor.fetchall()
    except Exception as exc:
        logger.error("Failed to retrieve chunks for document_id=%d: %s", document_id, exc)
        return []
    finally:
        if db_path is not None and conn is not None:
            conn.close()


def count_document_chunks(
    document_id: int,
    db_path: Optional[str] = None
) -> int:
    """
    Returns the count of indexed chunks stored for a document.
    """
    if not isinstance(document_id, int) or document_id <= 0:
        return 0

    conn = None
    try:
        conn = get_db(db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM document_chunks WHERE document_id = ?", (document_id,))
        row = cursor.fetchone()
        return row[0] if row else 0
    except Exception as exc:
        logger.error("Failed to count chunks for document_id=%d: %s", document_id, exc)
        return 0
    finally:
        if db_path is not None and conn is not None:
            conn.close()


def get_document_embedding_model(
    document_id: int,
    db_path: Optional[str] = None
) -> Optional[str]:
    """
    Retrieves the stored embedding model for an indexed document.
    Returns the embedding_model of the chunks, or None if no chunks exist.
    """
    if not isinstance(document_id, int) or document_id <= 0:
        return None

    conn = None
    try:
        conn = get_db(db_path)
        cursor = conn.cursor()
        cursor.execute(
            "SELECT embedding_model FROM document_chunks WHERE document_id = ? AND embedding_model IS NOT NULL LIMIT 1",
            (document_id,)
        )
        row = cursor.fetchone()
        return row[0] if row else None
    except Exception as exc:
        logger.error("Failed to query embedding model for document_id=%d: %s", document_id, exc)
        return None
    finally:
        if db_path is not None and conn is not None:
            conn.close()


def delete_document_chunks(
    document_id: int,
    db_path: Optional[str] = None
) -> bool:
    """
    Deletes all stored chunks for a specific document.
    """
    if not isinstance(document_id, int) or document_id <= 0:
        return False

    conn = None
    try:
        conn = get_db(db_path)
        with conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM document_chunks WHERE document_id = ?", (document_id,))
        return True
    except Exception as exc:
        logger.error("Failed to delete chunks for document_id=%d: %s", document_id, exc)
        return False
    finally:
        if db_path is not None and conn is not None:
            conn.close()


def delete_document(
    document_id: int,
    db_path: Optional[str] = None
) -> bool:
    """
    Deletes a document record from the documents table.
    Foreign key CASCADE automatically removes associated document_chunks when enabled.
    Also explicitly cleans up associated document_chunks, summaries, and page explanations.
    """
    if not isinstance(document_id, int) or document_id <= 0:
        return False

    conn = None
    try:
        conn = get_db(db_path)
        with conn:
            cursor = conn.cursor()
            cursor.execute("SELECT filename FROM documents WHERE id = ?", (document_id,))
            row = cursor.fetchone()
            if not row:
                return False
            stored_filename = row["filename"]

            # Explicit cascade cleanup for robustness across all SQLite connection modes
            cursor.execute("DELETE FROM document_chunks WHERE document_id = ?", (document_id,))
            cursor.execute("DELETE FROM document_summaries WHERE filename = ?", (stored_filename,))
            cursor.execute("DELETE FROM page_explanations WHERE filename = ?", (stored_filename,))
            cursor.execute("DELETE FROM documents WHERE id = ?", (document_id,))
        return True
    except Exception as exc:
        logger.error("Failed to delete document_id=%d: %s", document_id, exc)
        return False
    finally:
        if db_path is not None and conn is not None:
            conn.close()


def delete_document_for_user(
    document_id: int,
    user_id: int,
    db_path: Optional[str] = None
) -> bool:
    """
    Deletes a document record strictly verifying ownership by user_id.
    Returns False if the document does not exist, belongs to another user,
    or is an unassigned legacy document.
    """
    if not isinstance(document_id, int) or document_id <= 0:
        return False
    if not isinstance(user_id, int) or user_id <= 0:
        return False

    conn = None
    try:
        conn = get_db(db_path)
        with conn:
            cursor = conn.cursor()
            cursor.execute("SELECT filename FROM documents WHERE id = ? AND user_id = ?", (document_id, user_id))
            row = cursor.fetchone()
            if not row:
                return False
            stored_filename = row["filename"]

            cursor.execute("DELETE FROM document_chunks WHERE document_id = ?", (document_id,))
            cursor.execute("DELETE FROM document_summaries WHERE filename = ?", (stored_filename,))
            cursor.execute("DELETE FROM page_explanations WHERE filename = ?", (stored_filename,))
            cursor.execute("DELETE FROM documents WHERE id = ? AND user_id = ?", (document_id, user_id))
        return True
    except Exception as exc:
        logger.error("Failed to delete document_id=%d for user_id=%d: %s", document_id, user_id, exc)
        return False
    finally:
        if db_path is not None and conn is not None:
            conn.close()


# ---------------------------------------------------------------------------
# User Models & Authentication Data Access
# ---------------------------------------------------------------------------

def normalize_email(email: Optional[str]) -> str:
    """
    Normalizes an email address by stripping surrounding whitespace and converting to lowercase.
    Raises ValueError if email is empty, None, or not a string.
    """
    if email is None or not isinstance(email, str):
        raise ValueError("Email must be a non-empty string.")
    clean = email.strip().lower()
    if not clean:
        raise ValueError("Email cannot be blank or whitespace.")
    return clean


def create_user(
    email: str,
    password: Optional[str] = None,
    is_verified: bool = True,
    is_active: bool = True,
    is_admin: bool = False,
    auth_provider: str = "local",
    google_id: Optional[str] = None,
    db_path: Optional[str] = None
) -> int:
    """
    Creates a new user record in the SQLite database.
    Normalizes email to lowercase and hashes password using werkzeug scrypt.
    Handles duplicate email or identity collisions cleanly by raising ValueError.

    Returns:
        int: The primary key ID of the newly created user.
    """
    clean_email = normalize_email(email)

    password_hash = None
    if password is not None:
        if not isinstance(password, str) or not password:
            raise ValueError("Password must be a non-empty string when provided.")
        password_hash = generate_password_hash(password)

    clean_google_id = google_id.strip() if (google_id and isinstance(google_id, str) and google_id.strip()) else None
    clean_provider = auth_provider.strip().lower() if auth_provider else "local"

    conn = get_db(db_path)
    try:
        cursor = conn.cursor()
        query = """
            INSERT INTO users (email, password_hash, is_verified, is_active, is_admin, auth_provider, google_id)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """
        cursor.execute(
            query,
            (
                clean_email,
                password_hash,
                1 if is_verified else 0,
                1 if is_active else 0,
                1 if is_admin else 0,
                clean_provider,
                clean_google_id
            )
        )
        conn.commit()
        return cursor.lastrowid
    except sqlite3.IntegrityError as exc:
        logger.warning("Uniqueness violation creating user '%s': %s", clean_email, exc)
        raise ValueError(f"User with email '{clean_email}' or identity already exists.") from exc
    finally:
        if db_path is not None and conn is not None:
            conn.close()


def get_user_by_id(user_id: int, db_path: Optional[str] = None) -> Optional[sqlite3.Row]:
    """
    Retrieves a user record by primary key ID.
    Returns None if user_id is invalid or record does not exist.
    """
    if not isinstance(user_id, int) or user_id <= 0:
        return None

    conn = get_db(db_path)
    try:
        cursor = conn.cursor()
        query = """
            SELECT id, email, password_hash, is_verified, is_active, is_admin,
                   auth_provider, google_id, session_version, created_at, updated_at
            FROM users
            WHERE id = ?
        """
        cursor.execute(query, (user_id,))
        return cursor.fetchone()
    finally:
        if db_path is not None and conn is not None:
            conn.close()


def get_user_by_email(email: str, db_path: Optional[str] = None) -> Optional[sqlite3.Row]:
    """
    Retrieves a user record by email address (case-insensitive via collation/normalization).
    Returns None if email is empty or record does not exist.
    """
    if not email or not isinstance(email, str):
        return None

    clean_email = email.strip().lower()
    if not clean_email:
        return None

    conn = get_db(db_path)
    try:
        cursor = conn.cursor()
        query = """
            SELECT id, email, password_hash, is_verified, is_active, is_admin,
                   auth_provider, google_id, session_version, created_at, updated_at
            FROM users
            WHERE email = ?
        """
        cursor.execute(query, (clean_email,))
        return cursor.fetchone()
    finally:
        if db_path is not None and conn is not None:
            conn.close()


def get_user_by_google_id(google_id: str, db_path: Optional[str] = None) -> Optional[sqlite3.Row]:
    """
    Retrieves a user record by Google OpenID identifier.
    Returns None if google_id is empty or record does not exist.
    """
    if not google_id or not isinstance(google_id, str):
        return None

    clean_gid = google_id.strip()
    if not clean_gid:
        return None

    conn = get_db(db_path)
    try:
        cursor = conn.cursor()
        query = """
            SELECT id, email, password_hash, is_verified, is_active, is_admin,
                   auth_provider, google_id, session_version, created_at, updated_at
            FROM users
            WHERE google_id = ?
        """
        cursor.execute(query, (clean_gid,))
        return cursor.fetchone()
    finally:
        if db_path is not None and conn is not None:
            conn.close()


def verify_user_password(
    user_or_hash: Any,
    password: str,
    db_path: Optional[str] = None
) -> bool:
    """
    Verifies a plaintext password against a stored password hash, a user sqlite3.Row, or a user ID.
    Uses werkzeug.security.check_password_hash for constant-time cryptographic verification.
    Returns False if password is empty, incorrect, or if the account has no password set (e.g. Google OAuth).
    """
    if not password or not isinstance(password, str):
        return False

    stored_hash = None
    if isinstance(user_or_hash, str):
        stored_hash = user_or_hash
    elif isinstance(user_or_hash, int):
        user = get_user_by_id(user_or_hash, db_path=db_path)
        if not user:
            return False
        stored_hash = user["password_hash"]
    elif hasattr(user_or_hash, "keys") and callable(getattr(user_or_hash, "keys")) and "password_hash" in user_or_hash.keys():
        stored_hash = user_or_hash["password_hash"]
    elif hasattr(user_or_hash, "__getitem__"):
        try:
            stored_hash = user_or_hash["password_hash"]
        except (KeyError, IndexError, TypeError):
            return False
    else:
        return False

    if not stored_hash or not isinstance(stored_hash, str):
        return False

    return check_password_hash(stored_hash, password)


def verify_password(stored_password_hash: Optional[str], password: str) -> bool:
    """
    Direct alias for verifying a candidate plaintext password against a stored password hash.
    """
    return verify_user_password(stored_password_hash, password)


def update_user_password(
    user_id: int,
    new_password: str,
    db_path: Optional[str] = None
) -> bool:
    """
    Updates the password for an existing user.
    Hashes the new password using Werkzeug scrypt before storing.
    Never stores plaintext passwords.
    """
    if not isinstance(user_id, int) or user_id <= 0:
        return False

    if not new_password or not isinstance(new_password, str):
        raise ValueError("New password must be a non-empty string.")

    password_hash = generate_password_hash(new_password)
    conn = None
    try:
        conn = get_db(db_path)
        with conn:
            cursor = conn.cursor()
            cursor.execute("""
                UPDATE users
                SET password_hash = ?, session_version = session_version + 1, updated_at = CURRENT_TIMESTAMP
                WHERE id = ?
            """, (password_hash, user_id))
            return cursor.rowcount > 0
    finally:
        if db_path is not None and conn is not None:
            conn.close()


def link_google_identity(
    user_id: int,
    google_id: str,
    db_path: Optional[str] = None
) -> bool:
    """
    Explicitly links a Google OpenID identifier to an existing authenticated user.
    Protects against duplicate association with another user via unique constraint.
    """
    if not isinstance(user_id, int) or user_id <= 0:
        return False
    clean_gid = google_id.strip() if isinstance(google_id, str) and google_id.strip() else None
    if not clean_gid:
        raise ValueError("Google identifier must be a non-empty string.")

    conn = None
    try:
        conn = get_db(db_path)
        with conn:
            cursor = conn.cursor()
            # Check if google_id is already assigned to a different user
            cursor.execute("SELECT id FROM users WHERE google_id = ?", (clean_gid,))
            existing = cursor.fetchone()
            if existing and existing["id"] != user_id:
                raise ValueError("This Google account is already linked to another user.")

            cursor.execute("""
                UPDATE users
                SET google_id = ?, updated_at = CURRENT_TIMESTAMP
                WHERE id = ?
            """, (clean_gid, user_id))
            return cursor.rowcount > 0
    except sqlite3.IntegrityError as exc:
        logger.warning("Uniqueness violation linking google_id '%s' to user_id=%d: %s", clean_gid, user_id, exc)
        raise ValueError("This Google account is already linked to another user.") from exc
    finally:
        if db_path is not None and conn is not None:
            conn.close()


def unlink_google_identity(
    user_id: int,
    db_path: Optional[str] = None
) -> bool:
    """
    Unlinks a Google identity from a user account.
    Enforces security invariant: users cannot unlink Google unless they have a valid local password.
    """
    if not isinstance(user_id, int) or user_id <= 0:
        return False

    conn = None
    try:
        conn = get_db(db_path)
        with conn:
            cursor = conn.cursor()
            cursor.execute("SELECT id, password_hash, auth_provider FROM users WHERE id = ?", (user_id,))
            user = cursor.fetchone()
            if not user:
                return False
            if not user["password_hash"]:
                raise ValueError("Cannot unlink Google account without a local password set.")

            cursor.execute("""
                UPDATE users
                SET google_id = NULL, auth_provider = 'local', updated_at = CURRENT_TIMESTAMP
                WHERE id = ?
            """, (user_id,))
            return cursor.rowcount > 0
    finally:
        if db_path is not None and conn is not None:
            conn.close()


def update_user_verification_status(
    user_id: int,
    is_verified: bool = True,
    db_path: Optional[str] = None
) -> bool:
    """
    Updates the email verification status of a user.
    """
    if not isinstance(user_id, int) or user_id <= 0:
        return False

    conn = None
    try:
        conn = get_db(db_path)
        with conn:
            cursor = conn.cursor()
            cursor.execute("""
                UPDATE users
                SET is_verified = ?, updated_at = CURRENT_TIMESTAMP
                WHERE id = ?
            """, (1 if is_verified else 0, user_id))
            return cursor.rowcount > 0
    finally:
        if db_path is not None and conn is not None:
            conn.close()


def update_user_profile(
    user_id: int,
    email: Optional[str] = None,
    is_active: Optional[bool] = None,
    is_admin: Optional[bool] = None,
    google_id: Optional[str] = None,
    auth_provider: Optional[str] = None,
    db_path: Optional[str] = None
) -> bool:
    """
    Updates non-password profile fields for a user.
    Handles duplicate email violations cleanly.
    """
    if not isinstance(user_id, int) or user_id <= 0:
        return False

    updates = []
    params = []

    if email is not None:
        clean_email = normalize_email(email)
        updates.append("email = ?")
        params.append(clean_email)

    if is_active is not None:
        updates.append("is_active = ?")
        params.append(1 if is_active else 0)

    if is_admin is not None:
        updates.append("is_admin = ?")
        params.append(1 if is_admin else 0)

    if google_id is not None:
        clean_gid = google_id.strip() if isinstance(google_id, str) and google_id.strip() else None
        updates.append("google_id = ?")
        params.append(clean_gid)

    if auth_provider is not None:
        updates.append("auth_provider = ?")
        params.append(auth_provider.strip().lower())

    if not updates:
        return True

    updates.append("updated_at = CURRENT_TIMESTAMP")
    params.append(user_id)

    conn = None
    try:
        conn = get_db(db_path)
        with conn:
            cursor = conn.cursor()
            query = f"UPDATE users SET {', '.join(updates)} WHERE id = ?"
            cursor.execute(query, tuple(params))
            return cursor.rowcount > 0
    except sqlite3.IntegrityError as exc:
        logger.warning("Uniqueness violation updating profile for user_id=%d: %s", user_id, exc)
        raise ValueError(f"Profile update failed due to uniqueness constraint: {exc}") from exc
    finally:
        if db_path is not None and conn is not None:
            conn.close()


def get_documents_by_user_id(
    user_id: int,
    db_path: Optional[str] = None
) -> List[sqlite3.Row]:
    """
    Retrieves all documents owned by a specific user, ordered newest first.
    Excludes unassigned legacy documents (user_id IS NULL).
    """
    if not isinstance(user_id, int) or user_id <= 0:
        return []

    conn = get_db(db_path)
    try:
        cursor = conn.cursor()
        query = """
            SELECT id, filename, original_filename, upload_time, page_count, character_count, status, content_hash, user_id
            FROM documents
            WHERE user_id = ?
            ORDER BY upload_time DESC, id DESC
        """
        cursor.execute(query, (user_id,))
        return cursor.fetchall()
    finally:
        if db_path is not None and conn is not None:
            conn.close()


def validate_filename_for_deletion(filename: str, upload_folder: str) -> tuple[bool, str]:
    """
    Validates that a filename targeted for deletion is a safe single-element basename
    and that the resolved path is strictly contained within the upload_folder.
    Prevents path traversal attempts (../, absolute paths, backslashes).
    """
    if not filename or not isinstance(filename, str):
        return False, ""

    # Reject directory separators or traversal indicators
    if "/" in filename or "\\" in filename or ".." in filename:
        return False, ""

    clean_name = os.path.basename(filename)
    if not clean_name or clean_name != filename:
        return False, ""

    resolved_folder = os.path.realpath(upload_folder)
    resolved_path = os.path.realpath(os.path.join(resolved_folder, clean_name))

    # Path must resolve strictly inside upload_folder
    if resolved_path == resolved_folder:
        return False, ""

    if not resolved_path.startswith(resolved_folder + os.sep):
        return False, ""

    return True, resolved_path


def delete_physical_pdf_file(
    filename: str,
    upload_folder: str,
    db_path: Optional[str] = None
) -> bool:
    """
    Safely removes a physical PDF file from the uploads directory only if:
    1. The filename is safe and confined inside upload_folder.
    2. No remaining document record in the database references this filename.
    Durable cleanup records in pending_file_deletions are removed on success.
    """
    is_safe, resolved_path = validate_filename_for_deletion(filename, upload_folder)
    if not is_safe:
        logger.warning("Rejected unsafe filename for physical deletion: %r", filename)
        return False

    # Re-verify that no document in the database references this filename
    conn = None
    try:
        conn = get_db(db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM documents WHERE filename = ?", (filename,))
        count_row = cursor.fetchone()
        remaining_refs = count_row[0] if count_row else 0
        if remaining_refs > 0:
            logger.info(
                "Skipping physical file deletion for '%s': still referenced by %d document(s). Removing from outbox.",
                filename,
                remaining_refs
            )
            # File is referenced again; remove from pending deletion outbox
            with conn:
                cursor.execute("DELETE FROM pending_file_deletions WHERE filename = ?", (filename,))
            return False

        # If file does not exist on disk, consider it cleaned up
        if not os.path.exists(resolved_path):
            with conn:
                cursor.execute("DELETE FROM pending_file_deletions WHERE filename = ?", (filename,))
            return True

        # Attempt filesystem removal
        try:
            os.remove(resolved_path)
            with conn:
                cursor.execute("DELETE FROM pending_file_deletions WHERE filename = ?", (filename,))
            logger.info("Successfully removed physical PDF file: %s", filename)
            return True
        except OSError as os_err:
            logger.error("OS error removing physical PDF file '%s': %s", filename, os_err)
            with conn:
                cursor.execute("""
                    INSERT INTO pending_file_deletions (filename, retry_count, last_error, status, next_retry_at)
                    VALUES (?, 1, ?, 'pending', 0)
                    ON CONFLICT(filename) DO UPDATE SET
                        retry_count = retry_count + 1,
                        last_error = excluded.last_error,
                        status = 'pending',
                        updated_at = CURRENT_TIMESTAMP
                """, (filename, f"{type(os_err).__name__}: {os_err}"))
            return False
    except Exception as exc:
        logger.error("Database error while processing physical deletion for '%s': %s", filename, exc)
        return False
    finally:
        if db_path is not None and conn is not None:
            conn.close()


def get_pending_file_deletions(db_path: Optional[str] = None) -> List[sqlite3.Row]:
    """
    Retrieves all pending durable file cleanup jobs.
    """
    conn = None
    try:
        conn = get_db(db_path)
        cursor = conn.cursor()
        cursor.execute("""
            SELECT id, filename, retry_count, last_error, created_at, updated_at
            FROM pending_file_deletions
            ORDER BY id ASC
        """)
        return cursor.fetchall()
    except Exception as exc:
        logger.error("Failed to query pending file deletions: %s", exc)
        return []
    finally:
        if db_path is not None and conn is not None:
            conn.close()


def retry_pending_file_deletions(
    upload_folder: str,
    db_path: Optional[str] = None,
    max_retries: int = 10,
    batch_size: int = 50,
    lease_seconds: int = 300
) -> Dict[str, Any]:
    """
    Idempotent durable retry mechanism for pending physical PDF deletions.
    Features:
      - Bounded batch processing (avoids blocking startup or maintenance runs).
      - Multi-worker concurrency safety via atomic status leasing (status='processing', locked_at=now).
      - Exponential backoff for locked files (next_retry_at).
      - Terminal failure marking when retry_count exceeds max_retries.
      - Preservation of files that become re-referenced by active documents.
    """
    now = time.time()
    conn = None
    candidates = []

    try:
        conn = get_db(db_path)
        with conn:
            cursor = conn.cursor()
            # Atomically acquire lease on up to batch_size eligible jobs in a single operation
            query = """
                UPDATE pending_file_deletions
                SET status = 'processing', locked_at = ?
                WHERE id IN (
                    SELECT id FROM pending_file_deletions
                    WHERE (status = 'pending' AND (next_retry_at IS NULL OR next_retry_at <= ?))
                       OR (status = 'processing' AND (locked_at IS NULL OR locked_at < ?))
                    ORDER BY id ASC
                    LIMIT ?
                )
                RETURNING id, filename, retry_count
            """
            cursor.execute(query, (now, now, now - lease_seconds, batch_size))
            candidates = cursor.fetchall()
    except Exception as exc:
        logger.error("Failed to query and lease pending deletions for retry: %s", exc)
        return {"attempted": 0, "cleaned": 0, "failed": 0, "skipped_referenced": 0}
    finally:
        if db_path is not None and conn is not None:
            conn.close()

    stats = {
        "attempted": len(candidates),
        "cleaned": 0,
        "failed": 0,
        "skipped_referenced": 0
    }

    for job in candidates:
        job_id = job["id"]
        fname = job["filename"]
        prior_retries = job["retry_count"]

        # Validate filename safety
        is_safe, resolved_path = validate_filename_for_deletion(fname, upload_folder)
        if not is_safe:
            logger.warning("Pending deletion job id=%d has unsafe filename: %r", job_id, fname)
            _mark_job_failed(job_id, fname, "Unsafe filename rejected", db_path=db_path)
            stats["failed"] += 1
            continue

        conn = None
        try:
            conn = get_db(db_path)
            cursor = conn.cursor()

            # Re-verify active document references
            cursor.execute("SELECT COUNT(*) FROM documents WHERE filename = ?", (fname,))
            count_row = cursor.fetchone()
            remaining_refs = count_row[0] if count_row else 0

            if remaining_refs > 0:
                logger.info(
                    "Skipping deletion for '%s': re-referenced by %d document(s). Removing from outbox.",
                    fname,
                    remaining_refs
                )
                with conn:
                    cursor.execute("DELETE FROM pending_file_deletions WHERE id = ?", (job_id,))
                stats["skipped_referenced"] += 1
                continue

            # If file does not exist on disk, consider it cleaned up
            if not os.path.exists(resolved_path):
                with conn:
                    cursor.execute("DELETE FROM pending_file_deletions WHERE id = ?", (job_id,))
                stats["cleaned"] += 1
                continue

            # Attempt physical file removal
            try:
                os.remove(resolved_path)
                with conn:
                    cursor.execute("DELETE FROM pending_file_deletions WHERE id = ?", (job_id,))
                logger.info("Successfully cleaned up physical PDF: %s", fname)
                stats["cleaned"] += 1
            except OSError as os_err:
                new_retries = prior_retries + 1
                err_msg = f"{type(os_err).__name__}: {os_err}"
                logger.warning("OS error deleting '%s' (attempt %d): %s", fname, new_retries, os_err)

                with conn:
                    if new_retries >= max_retries:
                        # Terminal failure: file exceeded retry budget
                        cursor.execute(
                            """
                            UPDATE pending_file_deletions
                            SET retry_count = ?, status = 'failed', last_error = ?,
                                locked_at = NULL, updated_at = CURRENT_TIMESTAMP
                            WHERE id = ?
                            """,
                            (new_retries, err_msg, job_id)
                        )
                    else:
                        # Exponential backoff capped at 1 hour
                        backoff = min(3600, 5 * (2 ** new_retries))
                        next_retry = time.time() + backoff
                        cursor.execute(
                            """
                            UPDATE pending_file_deletions
                            SET retry_count = ?, status = 'pending', next_retry_at = ?,
                                last_error = ?, locked_at = NULL, updated_at = CURRENT_TIMESTAMP
                            WHERE id = ?
                            """,
                            (new_retries, next_retry, err_msg, job_id)
                        )
                stats["failed"] += 1
        except Exception as exc:
            logger.error("Database error processing pending deletion job id=%d: %s", job_id, exc)
            # Release lease on database error so job can be retried later
            try:
                if conn is not None:
                    with conn:
                        conn.execute(
                            "UPDATE pending_file_deletions SET status = 'pending', locked_at = NULL WHERE id = ?",
                            (job_id,)
                        )
            except Exception:
                pass
            stats["failed"] += 1
        finally:
            if db_path is not None and conn is not None:
                conn.close()

    return stats


def _mark_job_failed(job_id: int, filename: str, error_msg: str, db_path: Optional[str] = None) -> None:
    """Helper to mark a pending deletion job as permanently failed."""
    conn = None
    try:
        conn = get_db(db_path)
        with conn:
            conn.execute(
                """
                UPDATE pending_file_deletions
                SET status = 'failed', last_error = ?, locked_at = NULL, updated_at = CURRENT_TIMESTAMP
                WHERE id = ?
                """,
                (error_msg, job_id)
            )
    except Exception as exc:
        logger.error("Failed to mark job %d as failed: %s", job_id, exc)
    finally:
        if db_path is not None and conn is not None:
            conn.close()


def delete_user_account(
    user_id: int,
    upload_folder: Optional[str] = None,
    db_path: Optional[str] = None
) -> bool:
    """
    Safely and permanently deletes an authenticated user account and all associated data:
    1. Identifies all documents owned by user_id.
    2. Identifies associated chunks, vector records, summary caches and page explanation caches.
    3. Identifies physical PDF filenames that are exclusively referenced by this user's documents.
       Preserves physical files and shared caches if any other user or legacy document references them.
    4. Executes complete database deletion (chunks, summaries, page explanations, documents, user)
       within an atomic SQLite transaction. Rolls back completely on failure.
    5. Preserves all other users' documents and every legacy unassigned document (user_id IS NULL).
    6. Post-transaction, safely removes exclusively owned physical PDF files and tracks any
       cleanup failures in pending_file_deletions for durable retry.
    """
    if not isinstance(user_id, int) or user_id <= 0:
        return False

    conn = None
    exclusive_filenames: List[str] = []
    try:
        conn = get_db(db_path)
        conn.execute("PRAGMA foreign_keys = ON;")

        with conn:
            cursor = conn.cursor()

            # 1. Verify user exists
            cursor.execute("SELECT id, email FROM users WHERE id = ?", (user_id,))
            user_row = cursor.fetchone()
            if not user_row:
                logger.warning("Cannot delete user_id=%d: record not found.", user_id)
                return False

            # 2. Collect owned documents and filenames
            cursor.execute("SELECT id, filename FROM documents WHERE user_id = ?", (user_id,))
            owned_docs = cursor.fetchall()
            doc_ids = [d["id"] for d in owned_docs]
            candidate_filenames = list(dict.fromkeys(d["filename"] for d in owned_docs))

            # 3. Determine which filenames are exclusively owned by this user
            for fname in candidate_filenames:
                cursor.execute(
                    "SELECT COUNT(*) FROM documents WHERE filename = ? AND (user_id != ? OR user_id IS NULL)",
                    (fname, user_id)
                )
                ref_count = cursor.fetchone()[0]
                if ref_count == 0:
                    exclusive_filenames.append(fname)
                else:
                    logger.info(
                        "Preserving shared filename '%s': referenced by %d other document(s).",
                        fname,
                        ref_count
                    )

            # 4. Clean up summary cache and page explanations for exclusively owned filenames
            for fname in exclusive_filenames:
                cursor.execute("DELETE FROM document_summaries WHERE filename = ?", (fname,))
                cursor.execute("DELETE FROM page_explanations WHERE filename = ?", (fname,))
                if upload_folder:
                    cursor.execute(
                        "INSERT OR IGNORE INTO pending_file_deletions (filename) VALUES (?)",
                        (fname,)
                    )

            # 5. Clean up document chunks (embeddings) explicitly
            for doc_id in doc_ids:
                cursor.execute("DELETE FROM document_chunks WHERE document_id = ?", (doc_id,))

            # 6. Delete owned document records
            cursor.execute("DELETE FROM documents WHERE user_id = ?", (user_id,))

            # 7. Delete any server-side deletion authorization records
            cursor.execute("DELETE FROM account_deletion_authorizations WHERE user_id = ?", (user_id,))

            # 8. Delete user record
            cursor.execute("DELETE FROM users WHERE id = ?", (user_id,))

        logger.info(
            "Database deletion completed for user_id=%d: %d docs, %d exclusive files",
            user_id,
            len(doc_ids),
            len(exclusive_filenames)
        )
    except Exception as exc:
        logger.error("Failed to delete user_id=%d in database transaction: %s", user_id, exc)
        return False
    finally:
        if db_path is not None and conn is not None:
            conn.close()

    # 8. Post-transaction physical file cleanup
    if upload_folder and exclusive_filenames:
        for fname in exclusive_filenames:
            delete_physical_pdf_file(fname, upload_folder, db_path=db_path)

    return True


def delete_user(
    user_id: int,
    db_path: Optional[str] = None
) -> bool:
    """
    Deletes a user record and associated data (backward-compatible wrapper around delete_user_account).
    """
    upload_folder = None
    try:
        if current_app:
            upload_folder = current_app.config.get("UPLOAD_FOLDER")
    except Exception:
        upload_folder = None

    return delete_user_account(user_id, upload_folder=upload_folder, db_path=db_path)


# =============================================================================
# Server-Side Deletion Authorization Nonces (SEC-04)
# =============================================================================

def create_deletion_authorization(
    user_id: int,
    purpose: str = "google_account_deletion",
    lifetime_seconds: int = 900,
    db_path: Optional[str] = None
) -> str:
    """
    Generates and persists a cryptographically secure, single-use deletion authorization
    nonce in SQLite. Binds the nonce to the authenticated user ID, purpose, creation time,
    and expiry timestamp.
    Safely prunes expired authorization records before creating the new record.
    Returns the generated hex nonce.
    """
    if not isinstance(user_id, int) or user_id <= 0:
        raise ValueError("Invalid user_id for deletion authorization.")

    # Clean up expired records first without affecting active records
    cleanup_expired_deletion_authorizations(db_path=db_path)

    nonce = secrets.token_hex(32)
    now = time.time()
    expires_at = now + lifetime_seconds

    conn = None
    try:
        conn = get_db(db_path)
        with conn:
            conn.execute(
                """
                INSERT INTO account_deletion_authorizations (user_id, nonce, purpose, created_at, expires_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (user_id, nonce, purpose, now, expires_at)
            )
        return nonce
    finally:
        if db_path is not None and conn is not None:
            conn.close()


def check_deletion_authorization(
    user_id: int,
    nonce: Optional[str],
    purpose: str = "google_account_deletion",
    db_path: Optional[str] = None
) -> bool:
    """
    Validates whether a deletion authorization nonce is currently active, valid, unconsumed,
    and unexpired for the specified user and purpose. (Read-only check for UI rendering).
    Fails closed on missing, malformed, expired, or user-mismatched parameters.
    """
    if not isinstance(user_id, int) or user_id <= 0 or not nonce or not isinstance(nonce, str):
        return False

    clean_nonce = nonce.strip()
    if not clean_nonce:
        return False

    now = time.time()
    conn = None
    try:
        conn = get_db(db_path)
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT id FROM account_deletion_authorizations
            WHERE nonce = ?
              AND user_id = ?
              AND purpose = ?
              AND used_at IS NULL
              AND expires_at > ?
            """,
            (clean_nonce, user_id, purpose, now)
        )
        row = cursor.fetchone()
        return row is not None
    except Exception as exc:
        logger.error("Failed to check deletion authorization: %s", exc)
        return False
    finally:
        if db_path is not None and conn is not None:
            conn.close()


def consume_deletion_authorization(
    user_id: int,
    nonce: Optional[str],
    purpose: str = "google_account_deletion",
    db_path: Optional[str] = None
) -> bool:
    """
    Atomically consumes a deletion authorization nonce.
    Uses an atomic UPDATE with strict condition 'used_at IS NULL AND expires_at > now'.
    Exactly one concurrent execution can succeed; any replay, concurrent duplicate,
    expired, or mismatched attempt fails closed and returns False.
    """
    if not isinstance(user_id, int) or user_id <= 0 or not nonce or not isinstance(nonce, str):
        return False

    clean_nonce = nonce.strip()
    if not clean_nonce:
        return False

    now = time.time()
    conn = None
    try:
        conn = get_db(db_path)
        with conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                UPDATE account_deletion_authorizations
                SET used_at = ?
                WHERE nonce = ?
                  AND user_id = ?
                  AND purpose = ?
                  AND used_at IS NULL
                  AND expires_at > ?
                """,
                (now, clean_nonce, user_id, purpose, now)
            )
            return cursor.rowcount == 1
    except Exception as exc:
        logger.error("Failed to consume deletion authorization: %s", exc)
        return False
    finally:
        if db_path is not None and conn is not None:
            conn.close()


def cleanup_expired_deletion_authorizations(
    max_keep_used_seconds: int = 3600,
    db_path: Optional[str] = None
) -> int:
    """
    Safely prunes expired or consumed deletion authorization nonces.
    Never deletes active, unexpired, and unconsumed authorization records.
    """
    now = time.time()
    conn = None
    try:
        conn = get_db(db_path)
        with conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                DELETE FROM account_deletion_authorizations
                WHERE expires_at < ?
                   OR (used_at IS NOT NULL AND used_at < ?)
                """,
                (now, now - max_keep_used_seconds)
            )
            return cursor.rowcount
    except Exception as exc:
        logger.error("Failed to cleanup expired deletion authorizations: %s", exc)
        return 0
    finally:
        if db_path is not None and conn is not None:
            conn.close()
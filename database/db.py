"""
Database Connection & Setup
Manages the SQLite database connection, table creation, and teardown.
"""

import os
import sqlite3
from flask import g, current_app

DEFAULT_DB_TIMEOUT = 15.0
DEFAULT_BUSY_TIMEOUT_MS = 15000


def _configure_connection(conn: sqlite3.Connection) -> sqlite3.Connection:
    """
    Configures row factory, explicit busy timeout, and foreign key enforcement on a SQLite connection.
    """
    conn.row_factory = sqlite3.Row
    conn.execute(f"PRAGMA busy_timeout = {DEFAULT_BUSY_TIMEOUT_MS};")
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def get_db(db_path=None):
    """
    Returns an active SQLite database connection.
    If running within a Flask application context, stores and reuses the connection on flask.g.
    If db_path is provided directly (e.g., in unit tests), connects to that path directly.
    """
    if db_path is not None:
        conn = sqlite3.connect(db_path, timeout=DEFAULT_DB_TIMEOUT)
        return _configure_connection(conn)

    if "db" not in g:
        path = current_app.config.get("DATABASE_PATH")
        # Ensure instance directory exists
        os.makedirs(os.path.dirname(path), exist_ok=True)
        conn = sqlite3.connect(path, timeout=DEFAULT_DB_TIMEOUT)
        g.db = _configure_connection(conn)

    return g.db


def close_db(e=None):
    """
    Closes the database connection at the end of the Flask request lifecycle.
    """
    db = g.pop("db", None)
    if db is not None:
        db.close()


def init_db(db_path=None):
    """
    Initializes the SQLite database and creates necessary tables if they do not exist.
    """
    if db_path is None:
        db_path = current_app.config.get("DATABASE_PATH")

    os.makedirs(os.path.dirname(db_path), exist_ok=True)

    conn = sqlite3.connect(db_path, timeout=DEFAULT_DB_TIMEOUT)
    _configure_connection(conn)
    try:
        # Enable Write-Ahead Logging (WAL) for superior reader/writer concurrency
        cursor = conn.execute("PRAGMA journal_mode = WAL;")
        result = cursor.fetchone()
        actual_mode = str(result[0]).strip().lower() if result else ""
        if actual_mode != "wal":
            raise RuntimeError(
                f"Failed to enable SQLite WAL mode on '{db_path}'. "
                f"Expected 'wal', but got '{actual_mode}'."
            )

        with conn:
            cursor = conn.cursor()

            # Create users table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    email TEXT UNIQUE NOT NULL COLLATE NOCASE,
                    password_hash TEXT,
                    is_verified BOOLEAN NOT NULL DEFAULT 0,
                    is_active BOOLEAN NOT NULL DEFAULT 1,
                    is_admin BOOLEAN NOT NULL DEFAULT 0,
                    auth_provider TEXT NOT NULL DEFAULT 'local',
                    google_id TEXT UNIQUE,
                    session_version INTEGER NOT NULL DEFAULT 1,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """)
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_users_email ON users(email);")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_users_google_id ON users(google_id);")

            # Safe backward-compatible migration: add session_version column if missing in legacy databases
            cursor.execute("PRAGMA table_info(users);")
            user_columns = [col[1] for col in cursor.fetchall()]
            if "session_version" not in user_columns:
                cursor.execute("ALTER TABLE users ADD COLUMN session_version INTEGER NOT NULL DEFAULT 1;")

            # Create the documents table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS documents (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    filename TEXT NOT NULL,
                    original_filename TEXT NOT NULL,
                    upload_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    page_count INTEGER NOT NULL,
                    character_count INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    content_hash TEXT,
                    user_id INTEGER REFERENCES users(id) ON DELETE CASCADE
                );
            """)

            # Safe backward-compatible migration: add content_hash column if missing in legacy databases
            cursor.execute("PRAGMA table_info(documents);")
            columns = [col[1] for col in cursor.fetchall()]
            if "content_hash" not in columns:
                cursor.execute("ALTER TABLE documents ADD COLUMN content_hash TEXT;")

            cursor.execute("CREATE INDEX IF NOT EXISTS idx_documents_content_hash ON documents(content_hash);")

            # Safe backward-compatible migration: add nullable user_id column if missing in legacy databases
            if "user_id" not in columns:
                cursor.execute("ALTER TABLE documents ADD COLUMN user_id INTEGER REFERENCES users(id) ON DELETE CASCADE;")

            cursor.execute("CREATE INDEX IF NOT EXISTS idx_documents_user_id ON documents(user_id);")

            # Create document_summaries cache table to prevent redundant re-summarization
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS document_summaries (
                    filename TEXT PRIMARY KEY,
                    summary TEXT NOT NULL,
                    model_used TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """)

            # Create page_explanations cache table for page-by-page technical walkthroughs
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS page_explanations (
                    filename TEXT NOT NULL,
                    page_number INTEGER NOT NULL,
                    explanation TEXT NOT NULL,
                    model_used TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (filename, page_number)
                );
            """)

            # Create document_chunks table for persistent vector storage and semantic RAG
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS document_chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                    chunk_index INTEGER NOT NULL,
                    page_number INTEGER NOT NULL,
                    chunk_text TEXT NOT NULL,
                    char_count INTEGER NOT NULL,
                    embedding BLOB,
                    embedding_dim INTEGER,
                    embedding_model TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(document_id, chunk_index)
                );
            """)
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_document_chunks_doc_id ON document_chunks(document_id);")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_document_chunks_page ON document_chunks(document_id, page_number);")

            # Create pending_file_deletions table for durable, retryable physical PDF cleanup
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS pending_file_deletions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    filename TEXT NOT NULL UNIQUE,
                    retry_count INTEGER NOT NULL DEFAULT 0,
                    last_error TEXT,
                    status TEXT NOT NULL DEFAULT 'pending',
                    locked_at REAL,
                    next_retry_at REAL DEFAULT 0,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """)
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_pending_file_deletions_filename ON pending_file_deletions(filename);")

            # Backward-compatible column check and migration for existing databases
            cursor.execute("PRAGMA table_info(pending_file_deletions);")
            existing_pfd_cols = {col["name"] for col in cursor.fetchall()}
            if "status" not in existing_pfd_cols:
                cursor.execute("ALTER TABLE pending_file_deletions ADD COLUMN status TEXT NOT NULL DEFAULT 'pending';")
            if "locked_at" not in existing_pfd_cols:
                cursor.execute("ALTER TABLE pending_file_deletions ADD COLUMN locked_at REAL;")
            if "next_retry_at" not in existing_pfd_cols:
                cursor.execute("ALTER TABLE pending_file_deletions ADD COLUMN next_retry_at REAL DEFAULT 0;")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_pending_file_deletions_status ON pending_file_deletions(status, next_retry_at);")

            # Create account_deletion_authorizations table for genuine server-side single-use deletion nonce verification
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS account_deletion_authorizations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    nonce TEXT NOT NULL UNIQUE,
                    purpose TEXT NOT NULL DEFAULT 'google_account_deletion',
                    created_at REAL NOT NULL,
                    expires_at REAL NOT NULL,
                    used_at REAL
                );
            """)
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_del_auth_nonce ON account_deletion_authorizations(nonce);")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_del_auth_user ON account_deletion_authorizations(user_id);")

            # Create request_rate_limits table for multi-worker application-level rate limiting
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS request_rate_limits (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    key TEXT NOT NULL,
                    timestamp REAL NOT NULL
                );
            """)
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_rate_limits_key_ts ON request_rate_limits(key, timestamp);")
    finally:
        conn.close()


def init_app(app):
    """
    Registers database functions with the Flask application:
    - Automatically closes database connection on request teardown
    - Initializes the database tables at application startup
    """
    app.teardown_appcontext(close_db)
    with app.app_context():
        init_db()

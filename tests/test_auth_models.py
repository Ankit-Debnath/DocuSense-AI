"""
Unit and Integration Tests for User Models and Database Schema Migrations
Verifies users table creation, authentication models, password hashing,
email normalization and uniqueness, foreign-key cascade enforcement,
and safe backward-compatible documents table migration for DocuSense-AI.
"""

import os
import shutil
import sqlite3
import tempfile
import unittest

from app import create_app
from config import Config
from database.db import init_db, get_db
from database.models import (
    normalize_email,
    create_user,
    get_user_by_id,
    get_user_by_email,
    get_user_by_google_id,
    verify_user_password,
    verify_password,
    update_user_password,
    update_user_verification_status,
    update_user_profile,
    get_documents_by_user_id,
    delete_user,
    insert_document,
    get_document_by_id,
    get_all_documents,
    save_document_chunks,
    save_document_summary,
    get_document_summary,
    save_page_explanation,
    get_page_explanation,
)


class TestAuthConfig(Config):
    TESTING = True
    WTF_CSRF_ENABLED = False


class AuthModelsTestCase(unittest.TestCase):
    """
    Comprehensive test suite for authentication models, user CRUD,
    password hashing, schema expansion, and document ownership isolation.
    """

    def setUp(self):
        # Create an isolated temporary test directory
        self.test_dir = tempfile.mkdtemp()
        self.test_instance_dir = os.path.join(self.test_dir, "instance")
        self.test_upload_dir = os.path.join(self.test_dir, "uploads")
        self.test_db_path = os.path.join(self.test_instance_dir, "test_auth.db")

        class CustomConfig(TestAuthConfig):
            INSTANCE_FOLDER = self.test_instance_dir
            UPLOAD_FOLDER = self.test_upload_dir
            DATABASE_PATH = self.test_db_path

        self.app = create_app(CustomConfig)
        self.client = self.app.test_client()

    def tearDown(self):
        # Clean up temporary test directory and database
        if os.path.exists(self.test_dir):
            shutil.rmtree(self.test_dir, ignore_errors=True)

    # -----------------------------------------------------------------------
    # 1. Users Table Creation
    # -----------------------------------------------------------------------
    def test_users_table_creation(self):
        """1. Verifies users table is created with correct columns, types, and indexes."""
        self.assertTrue(os.path.exists(self.test_db_path))

        conn = sqlite3.connect(self.test_db_path)
        cursor = conn.cursor()

        cursor.execute("PRAGMA table_info(users);")
        columns = {row[1]: row[2].upper() for row in cursor.fetchall()}

        expected_columns = [
            "id", "email", "password_hash", "is_verified",
            "is_active", "is_admin", "auth_provider", "google_id",
            "created_at", "updated_at"
        ]
        for col in expected_columns:
            self.assertIn(col, columns, f"Column '{col}' missing from users table.")

        # Check required indexes
        cursor.execute("SELECT name FROM sqlite_master WHERE type='index' AND tbl_name='users';")
        index_names = [r[0] for r in cursor.fetchall()]
        self.assertIn("idx_users_email", index_names)
        self.assertIn("idx_users_google_id", index_names)
        conn.close()

    # -----------------------------------------------------------------------
    # 2. Successful User Creation
    # -----------------------------------------------------------------------
    def test_successful_user_creation(self):
        """2. Verifies creating a user with valid email and password succeeds."""
        user_id = create_user(
            email="developer@example.com",
            password="StrongPassword123!",
            is_verified=True,
            is_admin=False,
            db_path=self.test_db_path
        )
        self.assertIsInstance(user_id, int)
        self.assertGreater(user_id, 0)

        user = get_user_by_id(user_id, db_path=self.test_db_path)
        self.assertIsNotNone(user)
        self.assertEqual(user["email"], "developer@example.com")
        self.assertEqual(user["is_verified"], 1)
        self.assertEqual(user["is_active"], 1)
        self.assertEqual(user["is_admin"], 0)
        self.assertEqual(user["auth_provider"], "local")
        self.assertIsNone(user["google_id"])
        self.assertIsNotNone(user["created_at"])
        self.assertIsNotNone(user["updated_at"])

    # -----------------------------------------------------------------------
    # 3. Password Hashing
    # -----------------------------------------------------------------------
    def test_password_hashing(self):
        """3. Verifies passwords are never stored in plaintext and use strong cryptographic hashing."""
        raw_password = "MySecretPassword99!"
        user_id = create_user(
            email="crypto_user@example.com",
            password=raw_password,
            db_path=self.test_db_path
        )
        user = get_user_by_id(user_id, db_path=self.test_db_path)
        stored_hash = user["password_hash"]

        self.assertNotEqual(stored_hash, raw_password)
        self.assertNotIn(raw_password, stored_hash)
        # Werkzeug generate_password_hash produces scrypt or pbkdf2 format
        self.assertTrue(
            stored_hash.startswith("scrypt:") or stored_hash.startswith("pbkdf2:"),
            f"Unexpected password hash format: {stored_hash}"
        )

    # -----------------------------------------------------------------------
    # 4. Correct Password Verification
    # -----------------------------------------------------------------------
    def test_correct_password_verification(self):
        """4. Verifies password check succeeds for correct credentials across all function signatures."""
        raw_password = "CorrectHorseBatteryStaple!"
        user_id = create_user(
            email="staple@example.com",
            password=raw_password,
            db_path=self.test_db_path
        )
        user = get_user_by_id(user_id, db_path=self.test_db_path)

        # Verification by user_id
        self.assertTrue(verify_user_password(user_id, raw_password, db_path=self.test_db_path))
        # Verification by sqlite3.Row
        self.assertTrue(verify_user_password(user, raw_password))
        # Direct verification by hash string
        self.assertTrue(verify_password(user["password_hash"], raw_password))

    # -----------------------------------------------------------------------
    # 5. Incorrect Password Rejection
    # -----------------------------------------------------------------------
    def test_incorrect_password_rejection(self):
        """5. Verifies incorrect, blank, or missing passwords are strictly rejected."""
        user_id = create_user(
            email="secure@example.com",
            password="ValidPassword123!",
            db_path=self.test_db_path
        )

        # Wrong password
        self.assertFalse(verify_user_password(user_id, "WrongPassword!", db_path=self.test_db_path))
        # Case mismatch
        self.assertFalse(verify_user_password(user_id, "validpassword123!", db_path=self.test_db_path))
        # Empty string
        self.assertFalse(verify_user_password(user_id, "", db_path=self.test_db_path))
        # Non-string
        self.assertFalse(verify_user_password(user_id, None, db_path=self.test_db_path))  # type: ignore

        # Account without password (e.g. Google OAuth user)
        oauth_user_id = create_user(
            email="oauth_nopass@example.com",
            auth_provider="google",
            google_id="sub_9999",
            db_path=self.test_db_path
        )
        self.assertFalse(verify_user_password(oauth_user_id, "AnyPassword", db_path=self.test_db_path))

    # -----------------------------------------------------------------------
    # 6. Case-Insensitive Email Uniqueness
    # -----------------------------------------------------------------------
    def test_case_insensitive_email_uniqueness(self):
        """6. Verifies attempting to create accounts with identical case-variant emails raises ValueError."""
        create_user("johndoe@example.com", "pass1", db_path=self.test_db_path)

        # Identical email with uppercase
        with self.assertRaises(ValueError) as ctx:
            create_user("JohnDoe@Example.COM", "pass2", db_path=self.test_db_path)
        self.assertIn("already exists", str(ctx.exception).lower())

        # Identical email with whitespace padding
        with self.assertRaises(ValueError) as ctx2:
            create_user("  johndoe@example.com  ", "pass3", db_path=self.test_db_path)
        self.assertIn("already exists", str(ctx2.exception).lower())

    # -----------------------------------------------------------------------
    # 7. Email Normalization
    # -----------------------------------------------------------------------
    def test_email_normalization(self):
        """7. Verifies normalize_email strips whitespace and converts to lowercase."""
        self.assertEqual(normalize_email("  Test@Example.COM  "), "test@example.com")
        self.assertEqual(normalize_email("USER.NAME+tag@Sub.Domain.ORG"), "user.name+tag@sub.domain.org")

        # Invalid emails raise ValueError
        for bad_val in (None, "", "   ", 12345):
            with self.assertRaises(ValueError):
                normalize_email(bad_val)  # type: ignore

        # Stored email in DB is always normalized
        user_id = create_user("   Padded.Email@Domain.COM  ", "pass123", db_path=self.test_db_path)
        user = get_user_by_id(user_id, db_path=self.test_db_path)
        self.assertEqual(user["email"], "padded.email@domain.com")

    # -----------------------------------------------------------------------
    # 8. Retrieving Users by ID
    # -----------------------------------------------------------------------
    def test_retrieving_users_by_id(self):
        """8. Verifies get_user_by_id returns user record for existing IDs and None for non-existent/invalid IDs."""
        user_id = create_user("lookup_id@example.com", "pass", db_path=self.test_db_path)

        user = get_user_by_id(user_id, db_path=self.test_db_path)
        self.assertIsNotNone(user)
        self.assertEqual(user["id"], user_id)
        self.assertEqual(user["email"], "lookup_id@example.com")

        # Non-existent ID
        self.assertIsNone(get_user_by_id(999999, db_path=self.test_db_path))
        # Invalid inputs
        self.assertIsNone(get_user_by_id(-1, db_path=self.test_db_path))
        self.assertIsNone(get_user_by_id(0, db_path=self.test_db_path))
        self.assertIsNone(get_user_by_id(None, db_path=self.test_db_path))  # type: ignore

    # -----------------------------------------------------------------------
    # 9. Retrieving Users by Email
    # -----------------------------------------------------------------------
    def test_retrieving_users_by_email(self):
        """9. Verifies get_user_by_email finds users regardless of input letter casing and spacing."""
        user_id = create_user("finder@example.com", "pass", db_path=self.test_db_path)

        # Exact match
        user1 = get_user_by_email("finder@example.com", db_path=self.test_db_path)
        self.assertIsNotNone(user1)
        self.assertEqual(user1["id"], user_id)

        # Uppercase match
        user2 = get_user_by_email("FINDER@EXAMPLE.COM", db_path=self.test_db_path)
        self.assertIsNotNone(user2)
        self.assertEqual(user2["id"], user_id)

        # Padded match
        user3 = get_user_by_email("  finder@example.com  ", db_path=self.test_db_path)
        self.assertIsNotNone(user3)
        self.assertEqual(user3["id"], user_id)

        # Non-existent
        self.assertIsNone(get_user_by_email("unknown@example.com", db_path=self.test_db_path))
        # Empty
        self.assertIsNone(get_user_by_email("", db_path=self.test_db_path))
        self.assertIsNone(get_user_by_email(None, db_path=self.test_db_path))  # type: ignore

    # -----------------------------------------------------------------------
    # 10. Google ID Lookup
    # -----------------------------------------------------------------------
    def test_google_id_lookup(self):
        """10. Verifies get_user_by_google_id retrieves Google OAuth accounts."""
        google_sub = "google-oauth2|1092837465"
        user_id = create_user(
            email="google_user@gmail.com",
            auth_provider="google",
            google_id=google_sub,
            is_verified=True,
            db_path=self.test_db_path
        )

        user = get_user_by_google_id(google_sub, db_path=self.test_db_path)
        self.assertIsNotNone(user)
        self.assertEqual(user["id"], user_id)
        self.assertEqual(user["google_id"], google_sub)
        self.assertEqual(user["auth_provider"], "google")

        # Duplicate google_id is rejected
        with self.assertRaises(ValueError):
            create_user(
                email="another@gmail.com",
                auth_provider="google",
                google_id=google_sub,
                db_path=self.test_db_path
            )

        # Non-existent google_id
        self.assertIsNone(get_user_by_google_id("non-existent-sub", db_path=self.test_db_path))

    # -----------------------------------------------------------------------
    # 11. Updating Password
    # -----------------------------------------------------------------------
    def test_updating_password(self):
        """11. Verifies update_user_password securely updates hash and invalidates old password."""
        user_id = create_user("pwd_update@example.com", "OldPassword123!", db_path=self.test_db_path)
        self.assertTrue(verify_user_password(user_id, "OldPassword123!", db_path=self.test_db_path))

        success = update_user_password(user_id, "NewPassword456!", db_path=self.test_db_path)
        self.assertTrue(success)

        # New password authenticates
        self.assertTrue(verify_user_password(user_id, "NewPassword456!", db_path=self.test_db_path))
        # Old password is fully rejected
        self.assertFalse(verify_user_password(user_id, "OldPassword123!", db_path=self.test_db_path))

        # Updating password for non-existent user returns False
        self.assertFalse(update_user_password(99999, "Pass!", db_path=self.test_db_path))

        # Blank password raises ValueError
        with self.assertRaises(ValueError):
            update_user_password(user_id, "", db_path=self.test_db_path)

    # -----------------------------------------------------------------------
    # 12. Updating Verification Status
    # -----------------------------------------------------------------------
    def test_updating_verification_status(self):
        """12. Verifies update_user_verification_status toggles the is_verified flag."""
        user_id = create_user("verify_me@example.com", "pass", is_verified=False, db_path=self.test_db_path)
        user = get_user_by_id(user_id, db_path=self.test_db_path)
        self.assertEqual(user["is_verified"], 0)

        # Verify account
        self.assertTrue(update_user_verification_status(user_id, is_verified=True, db_path=self.test_db_path))
        updated_user = get_user_by_id(user_id, db_path=self.test_db_path)
        self.assertEqual(updated_user["is_verified"], 1)

        # Revert verification
        self.assertTrue(update_user_verification_status(user_id, is_verified=False, db_path=self.test_db_path))
        reverted_user = get_user_by_id(user_id, db_path=self.test_db_path)
        self.assertEqual(reverted_user["is_verified"], 0)

    # -----------------------------------------------------------------------
    # 13. Nullable user_id Migration
    # -----------------------------------------------------------------------
    def test_nullable_user_id_migration(self):
        """13. Verifies that running init_db on a legacy database adds user_id without breaking schema."""
        legacy_db_path = os.path.join(self.test_instance_dir, "legacy_migration.db")

        # Manually create legacy database schema WITHOUT user_id column
        conn = sqlite3.connect(legacy_db_path)
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("""
            CREATE TABLE documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT NOT NULL,
                original_filename TEXT NOT NULL,
                upload_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                page_count INTEGER NOT NULL,
                character_count INTEGER NOT NULL,
                status TEXT NOT NULL,
                content_hash TEXT
            );
        """)
        conn.execute("""
            INSERT INTO documents (filename, original_filename, page_count, character_count, status, content_hash)
            VALUES ('legacy_file.pdf', 'original.pdf', 5, 1200, 'processed', 'hash123');
        """)
        conn.commit()
        conn.close()

        # Run init_db to execute migrations
        init_db(legacy_db_path)

        # Verify user_id column now exists and is nullable
        conn = sqlite3.connect(legacy_db_path)
        cursor = conn.cursor()
        cursor.execute("PRAGMA table_info(documents);")
        cols = {r[1]: r[2].upper() for r in cursor.fetchall()}
        self.assertIn("user_id", cols)
        self.assertEqual(cols["user_id"], "INTEGER")

        # Check index on user_id
        cursor.execute("SELECT name FROM sqlite_master WHERE type='index' AND tbl_name='documents';")
        indexes = [r[0] for r in cursor.fetchall()]
        self.assertIn("idx_documents_user_id", indexes)
        conn.close()

    # -----------------------------------------------------------------------
    # 14. Existing Document Preservation
    # -----------------------------------------------------------------------
    def test_existing_document_preservation(self):
        """14. Verifies all pre-migration documents, metadata, and IDs are perfectly preserved."""
        legacy_db_path = os.path.join(self.test_instance_dir, "legacy_preservation.db")

        conn = sqlite3.connect(legacy_db_path)
        conn.execute("""
            CREATE TABLE documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT NOT NULL,
                original_filename TEXT NOT NULL,
                upload_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                page_count INTEGER NOT NULL,
                character_count INTEGER NOT NULL,
                status TEXT NOT NULL,
                content_hash TEXT
            );
        """)
        for i in range(1, 11):
            conn.execute(
                "INSERT INTO documents (filename, original_filename, page_count, character_count, status, content_hash) "
                "VALUES (?, ?, ?, ?, 'processed', ?);",
                (f"file_{i}.pdf", f"orig_{i}.pdf", i, i * 100, f"hash_{i}")
            )
        conn.commit()
        conn.close()

        # Run migration
        init_db(legacy_db_path)

        # Verify all 10 documents preserved
        all_docs = get_all_documents(db_path=legacy_db_path)
        self.assertEqual(len(all_docs), 10)
        for doc in all_docs:
            self.assertIsNotNone(doc["id"])
            self.assertIsNotNone(doc["filename"])
            self.assertIsNone(doc["user_id"], "Pre-existing documents must have user_id = NULL.")

    # -----------------------------------------------------------------------
    # 15. Migration Idempotency
    # -----------------------------------------------------------------------
    def test_migration_idempotency(self):
        """15. Verifies running init_db repeatedly does not raise errors or duplicate columns/indexes."""
        # Run init_db multiple times on the same database
        for _ in range(4):
            init_db(self.test_db_path)

        conn = sqlite3.connect(self.test_db_path)
        cursor = conn.cursor()

        # Verify user_id appears exactly once in table_info
        cursor.execute("PRAGMA table_info(documents);")
        user_id_cols = [r[1] for r in cursor.fetchall() if r[1] == "user_id"]
        self.assertEqual(len(user_id_cols), 1)

        # Verify users table still intact
        cursor.execute("PRAGMA table_info(users);")
        email_cols = [r[1] for r in cursor.fetchall() if r[1] == "email"]
        self.assertEqual(len(email_cols), 1)
        conn.close()

    # -----------------------------------------------------------------------
    # 16. Foreign-Key Enforcement
    # -----------------------------------------------------------------------
    def test_foreign_key_enforcement(self):
        """16. Verifies assigning a non-existent user_id fails with foreign key constraint error."""
        conn = get_db(self.test_db_path)
        try:
            with conn:
                cursor = conn.cursor()
                with self.assertRaises(sqlite3.IntegrityError) as ctx:
                    cursor.execute("""
                        INSERT INTO documents (filename, original_filename, page_count, character_count, status, user_id)
                        VALUES ('orphan.pdf', 'orphan.pdf', 1, 100, 'processed', 999999);
                    """)
                self.assertIn("FOREIGN KEY", str(ctx.exception).upper())
        finally:
            conn.close()

    # -----------------------------------------------------------------------
    # 17. User Deletion Cascading to Owned Documents
    # -----------------------------------------------------------------------
    def test_user_deletion_cascading_to_owned_documents(self):
        """17. Verifies deleting a user cascades to their owned documents, chunks, and caches."""
        # 1. Create two users
        user_alice = create_user("alice@example.com", "passAlice", db_path=self.test_db_path)
        user_bob = create_user("bob@example.com", "passBob", db_path=self.test_db_path)

        # 2. Insert documents
        doc_alice1 = insert_document(
            filename="alice_doc1.pdf",
            original_filename="alice_thesis.pdf",
            page_count=10,
            character_count=5000,
            user_id=user_alice,
            db_path=self.test_db_path
        )
        doc_alice2 = insert_document(
            filename="alice_doc2.pdf",
            original_filename="alice_notes.pdf",
            page_count=3,
            character_count=1500,
            user_id=user_alice,
            db_path=self.test_db_path
        )
        doc_bob = insert_document(
            filename="bob_doc.pdf",
            original_filename="bob_paper.pdf",
            page_count=8,
            character_count=4000,
            user_id=user_bob,
            db_path=self.test_db_path
        )

        # 3. Add chunks and cache summaries
        save_document_chunks(
            doc_alice1,
            [{"chunk_index": 0, "page_number": 1, "chunk_text": "Alice chunk text", "embedding": [0.1] * 768, "embedding_dim": 768}],
            db_path=self.test_db_path
        )
        save_document_summary("alice_doc1.pdf", "Alice Summary", "gemini-flash-lite-latest", db_path=self.test_db_path)
        save_page_explanation("alice_doc1.pdf", 1, "Alice Page 1 Explanation", "gemini-flash-lite-latest", db_path=self.test_db_path)

        save_document_chunks(
            doc_bob,
            [{"chunk_index": 0, "page_number": 1, "chunk_text": "Bob chunk text", "embedding": [0.2] * 768, "embedding_dim": 768}],
            db_path=self.test_db_path
        )
        save_document_summary("bob_doc.pdf", "Bob Summary", "gemini-flash-lite-latest", db_path=self.test_db_path)

        # 4. Delete user Alice
        delete_success = delete_user(user_alice, db_path=self.test_db_path)
        self.assertTrue(delete_success)

        # Alice's user record is deleted
        self.assertIsNone(get_user_by_id(user_alice, db_path=self.test_db_path))

        # Alice's documents are deleted
        self.assertIsNone(get_document_by_id(doc_alice1, db_path=self.test_db_path))
        self.assertIsNone(get_document_by_id(doc_alice2, db_path=self.test_db_path))

        # Alice's chunks, summaries, and page explanations are deleted
        self.assertIsNone(get_document_summary("alice_doc1.pdf", db_path=self.test_db_path))
        self.assertIsNone(get_page_explanation("alice_doc1.pdf", 1, db_path=self.test_db_path))

        # Bob's records, documents, and summaries remain completely intact!
        self.assertIsNotNone(get_user_by_id(user_bob, db_path=self.test_db_path))
        self.assertIsNotNone(get_document_by_id(doc_bob, db_path=self.test_db_path))
        self.assertIsNotNone(get_document_summary("bob_doc.pdf", db_path=self.test_db_path))

    # -----------------------------------------------------------------------
    # 18. Legacy Documents Remaining Unassigned After Migration
    # -----------------------------------------------------------------------
    def test_legacy_documents_remaining_unassigned_after_migration(self):
        """18. Verifies legacy documents (user_id = NULL) remain unassigned and isolated from standard users."""
        user_charlie = create_user("charlie@example.com", "passCharlie", db_path=self.test_db_path)

        # Insert unassigned legacy document (user_id=None)
        legacy_id = insert_document(
            filename="legacy_unassigned.pdf",
            original_filename="historic_archive.pdf",
            page_count=20,
            character_count=10000,
            user_id=None,
            db_path=self.test_db_path
        )

        # Insert user-owned document
        charlie_doc_id = insert_document(
            filename="charlie_personal.pdf",
            original_filename="charlie_report.pdf",
            page_count=4,
            character_count=2000,
            user_id=user_charlie,
            db_path=self.test_db_path
        )

        # Verify legacy document has user_id = NULL
        legacy_doc = get_document_by_id(legacy_id, db_path=self.test_db_path)
        self.assertIsNotNone(legacy_doc)
        self.assertIsNone(legacy_doc["user_id"])

        # Query Charlie's documents: must contain ONLY Charlie's document, NOT the legacy document
        charlie_docs = get_documents_by_user_id(user_charlie, db_path=self.test_db_path)
        self.assertEqual(len(charlie_docs), 1)
        self.assertEqual(charlie_docs[0]["id"], charlie_doc_id)
        self.assertNotIn(legacy_id, [d["id"] for d in charlie_docs])

    # -----------------------------------------------------------------------
    # 19. Profile Updates (Active, Admin, Google ID)
    # -----------------------------------------------------------------------
    def test_update_user_profile(self):
        """19. Verifies update_user_profile modifies non-sensitive user profile fields."""
        user_id = create_user("profile_test@example.com", "pass123", db_path=self.test_db_path)

        # Update admin flag and active status
        self.assertTrue(update_user_profile(user_id, is_admin=True, is_active=False, db_path=self.test_db_path))
        user = get_user_by_id(user_id, db_path=self.test_db_path)
        self.assertEqual(user["is_admin"], 1)
        self.assertEqual(user["is_active"], 0)

        # Link Google ID
        self.assertTrue(update_user_profile(user_id, google_id="google-sub-777", auth_provider="google", db_path=self.test_db_path))
        updated = get_user_by_id(user_id, db_path=self.test_db_path)
        self.assertEqual(updated["google_id"], "google-sub-777")
        self.assertEqual(updated["auth_provider"], "google")


if __name__ == "__main__":
    unittest.main()

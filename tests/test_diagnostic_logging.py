"""
Unit Tests for Secure Gemini Diagnostic Logging and Redaction Infrastructure
Tests RotatingFileHandler initialization, 5MB maxBytes/3 backupCount, duplicate handler prevention,
API key and query parameter redaction, and log rotation.
"""

import logging
import os
import shutil
import tempfile
import unittest
from logging.handlers import RotatingFileHandler
from unittest.mock import patch

from ai.analyzer import (
    _redact_sensitive_info,
    _get_diagnostic_logger,
    _log_gemini_diagnostic_error,
    _format_error_message,
)
import ai.analyzer as analyzer_mod


class DiagnosticLoggingTestCase(unittest.TestCase):
    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.instance_dir = os.path.join(self.test_dir, "instance")
        os.makedirs(self.instance_dir, exist_ok=True)

        # Reset global diagnostic logger state for test isolation
        with analyzer_mod._diagnostic_lock:
            diag_logger = logging.getLogger("pdf_analyzer.gemini_diagnostic")
            for h in list(diag_logger.handlers):
                if isinstance(h, RotatingFileHandler):
                    h.close()
                    diag_logger.removeHandler(h)
            analyzer_mod._diagnostic_logger = None

    def tearDown(self):
        with analyzer_mod._diagnostic_lock:
            diag_logger = logging.getLogger("pdf_analyzer.gemini_diagnostic")
            for h in list(diag_logger.handlers):
                if isinstance(h, RotatingFileHandler):
                    h.close()
                    diag_logger.removeHandler(h)
            analyzer_mod._diagnostic_logger = None
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def test_redact_sensitive_info_active_api_key(self):
        """Actively configured API key must be redacted from error text."""
        test_key = "AIzaSy_MOCK_ACTIVE_KEY_abcdef12345678"
        raw_msg = f"Transport failure while communicating with key {test_key} on endpoint."

        with patch("ai.llm_client.get_api_key", return_value=test_key):
            clean = _redact_sensitive_info(raw_msg)
            self.assertNotIn(test_key, clean)
            self.assertIn("[REDACTED]", clean)

    def test_redact_sensitive_info_url_query_parameters(self):
        """Query parameters like key=..., api_key=..., token=... must be redacted."""
        test_urls = [
            "https://generativelanguage.googleapis.com/v1beta/models?key=AIzaNotRealKey123&alt=json",
            "https://api.example.com/v1/generate?api_key=sk-1234567890abcdef&model=test",
            "Failed request at https://example.com/endpoint?token=secret_token_val_999",
            "Authentication failed with auth_token=jwt_xyz_888&password=mypassword123",
        ]

        for raw in test_urls:
            clean = _redact_sensitive_info(raw)
            self.assertNotIn("AIzaNotRealKey123", clean)
            self.assertNotIn("sk-1234567890abcdef", clean)
            self.assertNotIn("secret_token_val_999", clean)
            self.assertNotIn("mypassword123", clean)
            self.assertIn("[REDACTED]", clean)

    def test_redact_sensitive_info_google_key_patterns(self):
        """Pattern matching standard Google API key formats (AIza..., AQ....) must be redacted."""
        aiza_key = "AIzaSyD-1234567890abcdefghijklmnopqrst"
        aq_key = "AQ.abcdefghijklmnopqrstuvwxyz0123456789_xyz"
        raw = f"ClientError: AIza key {aiza_key} and secondary key {aq_key} failed."

        clean = _redact_sensitive_info(raw)
        self.assertNotIn(aiza_key, clean)
        self.assertNotIn(aq_key, clean)
        self.assertEqual(clean.count("[REDACTED]"), 2)

    def test_redact_sensitive_info_empty_or_none(self):
        """Empty or None input must return empty string safely."""
        self.assertEqual(_redact_sensitive_info(None), "")
        self.assertEqual(_redact_sensitive_info(""), "")

    def test_format_error_message_redacts_credentials(self):
        """User-facing error formatting must redact any credential strings in exceptions."""
        exc = Exception("Google API returned 400 Bad Request for key=AIzaSySecretCredentialVal12345678")
        clean_user_facing = _format_error_message(exc)
        self.assertNotIn("AIzaSySecretCredentialVal12345678", clean_user_facing)
        self.assertIn("key=[REDACTED]", clean_user_facing)

    def test_diagnostic_logger_initialization_and_configuration(self):
        """Diagnostic logger must use RotatingFileHandler with 5MB maxBytes and 3 backups."""
        logger = _get_diagnostic_logger(log_dir=self.instance_dir)
        self.assertIsNotNone(logger)
        rot_handlers = [h for h in logger.handlers if isinstance(h, RotatingFileHandler)]
        self.assertEqual(len(rot_handlers), 1)

        handler = rot_handlers[0]
        self.assertEqual(handler.maxBytes, 5 * 1024 * 1024)  # 5 MB
        self.assertEqual(handler.backupCount, 3)

        # Expected log file path
        expected_path = os.path.join(self.instance_dir, "gemini_error.log")
        self.assertEqual(os.path.abspath(handler.baseFilename), os.path.abspath(expected_path))

    def test_diagnostic_logger_no_duplicate_handlers(self):
        """Repeated calls to _get_diagnostic_logger must not add duplicate handlers."""
        logger1 = _get_diagnostic_logger(log_dir=self.instance_dir)
        logger2 = _get_diagnostic_logger(log_dir=self.instance_dir)

        self.assertIs(logger1, logger2)
        rot_handlers = [h for h in logger1.handlers if isinstance(h, RotatingFileHandler)]
        self.assertEqual(len(rot_handlers), 1)

    def test_log_gemini_diagnostic_error_writes_redacted_data(self):
        """_log_gemini_diagnostic_error must log redacted details to gemini_error.log."""
        # Initialize logger targeting our test instance directory
        _get_diagnostic_logger(log_dir=self.instance_dir)

        sensitive_key = "AIzaSySecretTestKey12345678901234567"
        exc = Exception(f"Quota error at https://gemini.googleapis.com?key={sensitive_key}&query=test")

        _log_gemini_diagnostic_error(
            operation="test_summarize",
            model="gemini-2.5-flash",
            exc=exc
        )

        log_file = os.path.join(self.instance_dir, "gemini_error.log")
        self.assertTrue(os.path.isfile(log_file))

        with open(log_file, "r", encoding="utf-8") as f:
            content = f.read()

        # Sensitive key must be completely redacted
        self.assertNotIn(sensitive_key, content)
        self.assertIn("key=[REDACTED]", content)
        self.assertIn("Operation: test_summarize", content)
        self.assertIn("Model: gemini-2.5-flash", content)
        self.assertIn("Error: Exception:", content)

    def test_log_rotation_behavior(self):
        """RotatingFileHandler must rotate log file when maxBytes is exceeded."""
        test_log_file = os.path.join(self.instance_dir, "rotation_test.log")
        # Create a small rotating handler with 200 bytes maxBytes and 3 backups
        rot_handler = RotatingFileHandler(
            test_log_file,
            maxBytes=200,
            backupCount=3,
            encoding="utf-8"
        )
        test_logger = logging.getLogger("test_rotation_logger")
        test_logger.setLevel(logging.ERROR)
        test_logger.addHandler(rot_handler)

        try:
            # Write enough data to trigger rotation multiple times
            for i in range(15):
                test_logger.error(f"Log message entry number {i}: " + ("x" * 50))

            # Backup files should have been created
            backup1 = f"{test_log_file}.1"
            self.assertTrue(os.path.isfile(test_log_file))
            self.assertTrue(os.path.isfile(backup1))
        finally:
            rot_handler.close()
            test_logger.removeHandler(rot_handler)


if __name__ == "__main__":
    unittest.main()

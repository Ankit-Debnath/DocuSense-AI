"""
Tests for Configuration Precedence in ai/llm_client.py
Verifies:
1. current_app.config takes highest precedence.
2. os.environ takes second precedence.
3. .env file acts as development fallback when config/environ are unset.
4. Default fallback values returned when all are unset or placeholder.
5. Monkeypatching os.environ cleanly overrides .env without disk mutation.
6. Existing function signatures and return types are strictly preserved.
"""

import os
import tempfile
import unittest
from unittest.mock import patch
from flask import Flask

from ai.llm_client import (
    get_api_key,
    get_model_name,
    get_embedding_model_name,
    get_timeout_seconds,
    DEFAULT_FAST_MODEL,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_TIMEOUT_SECONDS,
    _is_valid_key_value,
    _get_from_env_file,
)


class ConfigPrecedenceTestCase(unittest.TestCase):
    def setUp(self):
        self.app = Flask(__name__)
        self.orig_env = dict(os.environ)

    def tearDown(self):
        os.environ.clear()
        os.environ.update(self.orig_env)

    # =========================================================================
    # 1. get_api_key() Precedence Tests
    # =========================================================================

    def test_api_key_current_app_config_takes_precedence_over_environ(self):
        """current_app.config has highest priority over os.environ and .env."""
        self.app.config["GEMINI_API_KEY"] = "app-config-key-12345"
        os.environ["GEMINI_API_KEY"] = "environ-key-67890"

        with self.app.app_context():
            key = get_api_key()
            self.assertEqual(key, "app-config-key-12345")

    def test_api_key_environ_takes_precedence_over_env_file(self):
        """os.environ overrides .env file fallback when outside or unset in app context."""
        os.environ["GEMINI_API_KEY"] = "environ-override-key"

        with patch("ai.llm_client._get_from_env_file", return_value="disk-env-key"):
            key = get_api_key()
            self.assertEqual(key, "environ-override-key")

    def test_api_key_env_file_used_as_fallback_when_environ_unset(self):
        """.env file is read when neither current_app nor os.environ has the key."""
        os.environ.pop("GEMINI_API_KEY", None)

        with patch("ai.llm_client._get_from_env_file", return_value="fallback-env-key-999"):
            key = get_api_key()
            self.assertEqual(key, "fallback-env-key-999")

    def test_api_key_placeholder_values_ignored(self):
        """Placeholder values (e.g. your_gemini_api_key_here) are rejected across all layers."""
        self.app.config["GEMINI_API_KEY"] = "your_gemini_api_key_here"
        os.environ["GEMINI_API_KEY"] = "YOUR_API_KEY"

        with self.app.app_context():
            with patch("ai.llm_client._get_from_env_file", return_value="none"):
                key = get_api_key()
                self.assertIsNone(key)

    # =========================================================================
    # 2. get_model_name() Precedence Tests
    # =========================================================================

    def test_model_name_current_app_config_priority(self):
        """current_app.config['GEMINI_MODEL'] overrides os.environ and defaults."""
        self.app.config["GEMINI_MODEL"] = "gemini-config-custom-tier"
        os.environ["GEMINI_MODEL"] = "gemini-environ-tier"

        with self.app.app_context():
            model = get_model_name()
            self.assertEqual(model, "gemini-config-custom-tier")

    def test_model_name_environ_priority_over_env_file(self):
        """os.environ['GEMINI_MODEL'] overrides .env fallback."""
        os.environ["GEMINI_MODEL"] = "gemini-environ-tier"

        with patch("ai.llm_client._get_from_env_file", return_value="gemini-disk-tier"):
            model = get_model_name()
            self.assertEqual(model, "gemini-environ-tier")

    def test_model_name_default_fallback_when_all_unset(self):
        """When unset in config, environ, and .env, returns DEFAULT_FAST_MODEL."""
        os.environ.pop("GEMINI_MODEL", None)

        with patch("ai.llm_client._get_from_env_file", return_value=None):
            model = get_model_name()
            self.assertEqual(model, DEFAULT_FAST_MODEL)

    # =========================================================================
    # 3. get_embedding_model_name() Precedence Tests
    # =========================================================================

    def test_embedding_model_current_app_config_priority(self):
        """current_app.config['EMBEDDING_MODEL'] overrides os.environ and defaults."""
        self.app.config["EMBEDDING_MODEL"] = "custom-test-embedding-model"
        os.environ["EMBEDDING_MODEL"] = "environ-embedding-model"

        with self.app.app_context():
            model = get_embedding_model_name()
            self.assertEqual(model, "custom-test-embedding-model")

    def test_embedding_model_environ_priority_over_env_file(self):
        """os.environ['EMBEDDING_MODEL'] overrides .env disk fallback."""
        os.environ["EMBEDDING_MODEL"] = "environ-embedding-model"

        with patch("ai.llm_client._get_from_env_file", return_value="disk-embedding-model"):
            model = get_embedding_model_name()
            self.assertEqual(model, "environ-embedding-model")

    def test_embedding_model_default_fallback_when_all_unset(self):
        """When unset across all layers, returns DEFAULT_EMBEDDING_MODEL ('gemini-embedding-001')."""
        os.environ.pop("EMBEDDING_MODEL", None)

        with patch("ai.llm_client._get_from_env_file", return_value=None):
            model = get_embedding_model_name()
            self.assertEqual(model, DEFAULT_EMBEDDING_MODEL)
            self.assertEqual(model, "gemini-embedding-001")
            self.assertEqual(DEFAULT_EMBEDDING_MODEL, "gemini-embedding-001")

    # =========================================================================
    # 4. get_timeout_seconds() Precedence Tests
    # =========================================================================

    def test_timeout_current_app_config_priority(self):
        """current_app.config['GEMINI_TIMEOUT_SECONDS'] overrides os.environ."""
        self.app.config["GEMINI_TIMEOUT_SECONDS"] = 45
        os.environ["GEMINI_TIMEOUT_SECONDS"] = "20"

        with self.app.app_context():
            timeout = get_timeout_seconds()
            self.assertEqual(timeout, 45)

    def test_timeout_environ_priority_over_env_file(self):
        """os.environ['GEMINI_TIMEOUT_SECONDS'] overrides .env disk fallback."""
        os.environ["GEMINI_TIMEOUT_SECONDS"] = "25"

        with patch("ai.llm_client._get_from_env_file", return_value="15"):
            timeout = get_timeout_seconds()
            self.assertEqual(timeout, 25)

    def test_timeout_default_fallback_when_unset(self):
        """When unset across all layers, returns DEFAULT_TIMEOUT_SECONDS."""
        os.environ.pop("GEMINI_TIMEOUT_SECONDS", None)

        with patch("ai.llm_client._get_from_env_file", return_value=None):
            timeout = get_timeout_seconds()
            self.assertEqual(timeout, DEFAULT_TIMEOUT_SECONDS)


if __name__ == "__main__":
    unittest.main()

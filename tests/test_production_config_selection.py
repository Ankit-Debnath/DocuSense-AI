"""
Unit Tests for Production Configuration Selection, Debug Safeguards, and Cookie Security
Tests:
- Automatic ProductionConfig selection when is_production_mode() is True and config_class is None.
- Automatic Config selection when in development mode.
- Preservation of explicit custom configuration overrides.
- Enforcement that DEBUG is strictly False in production.
- Production SECRET_KEY validation.
- Production SMTP configuration validation.
- Secure cookie enforcement in production.
"""

import os
import unittest
from unittest.mock import patch

from app import create_app
from config import Config, ProductionConfig, DevelopmentConfig, is_production_mode


class ProductionConfigSelectionTestCase(unittest.TestCase):
    def setUp(self):
        self.orig_env = os.environ.copy()

    def tearDown(self):
        os.environ.clear()
        os.environ.update(self.orig_env)

    def test_create_app_defaults_to_production_config_in_production_mode(self):
        """When running in production environment, create_app() with no arguments must select ProductionConfig."""
        os.environ["FLASK_ENV"] = "production"
        os.environ["SECRET_KEY"] = "sufficiently-strong-random-key-32chars-prod"
        os.environ["SESSION_COOKIE_SECURE"] = "true"
        os.environ["MAIL_BACKEND"] = "console"  # Console backend avoids mandatory external SMTP check

        app = create_app()
        self.assertEqual(app.config.get("ENV"), "production")
        self.assertFalse(app.config.get("DEBUG"))
        self.assertFalse(app.debug)
        self.assertTrue(app.config.get("SESSION_COOKIE_SECURE"))

    def test_create_app_defaults_to_config_in_development_mode(self):
        """When running in development environment, create_app() with no arguments must select Config."""
        os.environ.pop("FLASK_ENV", None)
        os.environ.pop("ENVIRONMENT", None)
        os.environ.pop("APP_ENV", None)
        os.environ.pop("PRODUCTION", None)

        app = create_app()
        self.assertEqual(app.config.get("ENV"), "development")
        self.assertFalse(app.config.get("SESSION_COOKIE_SECURE"))

    def test_create_app_preserves_explicit_caller_overrides(self):
        """Explicitly passed configuration classes must always be respected."""
        class TestExplicitConfig(Config):
            TESTING = True
            ENV = "testing"
            CUSTOM_MARKER = "custom_value_xyz"

        app = create_app(TestExplicitConfig)
        self.assertEqual(app.config.get("ENV"), "testing")
        self.assertEqual(app.config.get("CUSTOM_MARKER"), "custom_value_xyz")

    def test_debug_mode_strictly_disabled_in_production(self):
        """In production mode, DEBUG is forced to False even if environment or config attempts to enable it."""
        class ProdWithDebugConfig(ProductionConfig):
            DEBUG = True
            SECRET_KEY = "strong-production-key-for-debug-test-12345"
            SESSION_COOKIE_SECURE = True
            MAIL_BACKEND = "console"

        os.environ["FLASK_ENV"] = "production"
        os.environ["FLASK_DEBUG"] = "1"
        os.environ["DEBUG"] = "1"

        app = create_app(ProdWithDebugConfig)
        self.assertFalse(app.config.get("DEBUG"))
        self.assertFalse(app.debug)

    def test_production_fails_without_secret_key(self):
        """ProductionConfig without SECRET_KEY fails fast with RuntimeError."""
        class ProdNoSecret(ProductionConfig):
            SECRET_KEY = None
            MAIL_BACKEND = "console"

        with self.assertRaises(RuntimeError) as ctx:
            create_app(ProdNoSecret)
        self.assertIn("SECRET_KEY must be explicitly configured", str(ctx.exception))

    def test_production_fails_with_insecure_default_secret_key(self):
        """ProductionConfig with known weak or default SECRET_KEY fails fast with RuntimeError."""
        class ProdWeakSecret(ProductionConfig):
            SECRET_KEY = "dev-secret-key-change-in-production"
            MAIL_BACKEND = "console"

        with self.assertRaises(RuntimeError) as ctx:
            create_app(ProdWeakSecret)
        self.assertIn("known insecure default", str(ctx.exception))

    def test_production_fails_with_short_secret_key(self):
        """ProductionConfig with SECRET_KEY under 16 characters fails fast with RuntimeError."""
        class ProdShortSecret(ProductionConfig):
            SECRET_KEY = "short_key_123"
            MAIL_BACKEND = "console"

        with self.assertRaises(RuntimeError) as ctx:
            create_app(ProdShortSecret)
        self.assertIn("too short for production", str(ctx.exception))

    def test_production_fails_with_insecure_cookie_setting(self):
        """Production mode fails fast if SESSION_COOKIE_SECURE is explicitly set to False."""
        class ProdInsecureCookie(ProductionConfig):
            SECRET_KEY = "strong-production-key-for-cookie-test-12345"
            SESSION_COOKIE_SECURE = False
            MAIL_BACKEND = "console"

        with self.assertRaises(RuntimeError) as ctx:
            create_app(ProdInsecureCookie)
        self.assertIn("SESSION_COOKIE_SECURE must be set to True", str(ctx.exception))

    def test_production_smtp_fails_fast_when_credentials_missing(self):
        """Production mode with MAIL_BACKEND=smtp fails fast if required SMTP credentials are missing."""
        class ProdMissingSmtp(ProductionConfig):
            SECRET_KEY = "strong-production-key-for-smtp-test-12345"
            SESSION_COOKIE_SECURE = True
            MAIL_BACKEND = "smtp"
            MAIL_SERVER = "smtp.example.com"
            MAIL_USERNAME = None  # Missing username
            MAIL_PASSWORD = None
            MAIL_DEFAULT_SENDER = "noreply@docusense.ai"

        with self.assertRaises(RuntimeError) as ctx:
            create_app(ProdMissingSmtp)
        self.assertIn("Production SMTP configuration requires valid", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()

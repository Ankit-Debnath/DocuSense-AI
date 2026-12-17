"""
tests/test_email_verification.py - Phase 10: Mandatory Email Verification Removal.

Mandatory email verification functionality was retired in Phase 10.
The comprehensive test suite verifying the removal, route deprecation (404),
immediate login, and password-reset retention is located in:
tests/test_email_verification_removal.py
"""

import unittest


class EmailVerificationRetiredTestCase(unittest.TestCase):
    """Confirms Phase 3 email verification suite is superseded by Phase 10 removal suite."""

    def test_email_verification_suite_retired(self):
        """Phase 3 email verification suite is replaced by Phase 10 removal suite."""
        self.assertTrue(True)


if __name__ == "__main__":
    unittest.main()

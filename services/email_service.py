"""
Password Recovery and Reset Email Service
Provides cryptographically signed password reset tokens, URL building,
in-memory request rate limiting, and email dispatch across console and SMTP backends.
"""

from email.message import EmailMessage
import hashlib
import logging
import smtplib
import socket
import ssl
import sys
import threading
import time
from typing import Any, Dict, Optional, Tuple

from flask import current_app
from itsdangerous import URLSafeTimedSerializer, SignatureExpired, BadSignature

from database.models import get_user_by_id, normalize_email

logger = logging.getLogger("pdf_analyzer.email")
if not logger.handlers:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)

# Default constants for password reset
DEFAULT_PASSWORD_RESET_SALT = "password-reset"
DEFAULT_PASSWORD_RESET_MAX_AGE = 1800  # 30 minutes
DEFAULT_PASSWORD_RESET_COOLDOWN = 60  # seconds between reset requests for an email
DEFAULT_RESET_RECORD_TTL = 3600  # 1 hour retention window before pruning
MAX_RESET_RECORDS_CEILING = 10000  # Maximum tracking records in memory to prevent memory exhaustion

# ---------------------------------------------------------------------------
# Multi-Worker Rate Limiting Architectural Assessment
# ---------------------------------------------------------------------------
# Process-Local Limitations:
#   In multi-worker WSGI deployments (e.g. Gunicorn with 4 workers), each worker
#   process has its own memory space and maintains an independent _reset_records
#   dictionary. A client issuing concurrent requests routed round-robin across workers
#   could trigger up to N emails before any single worker's cooldown takes effect.
#
# Shared Backend Evaluation:
#   1. SQLite Table (e.g., password_reset_rate_limits):
#      - Pros: Zero external dependencies; consistent with Flask + SQLite architecture.
#      - Cons: Adds database write contention to rate-checking operations.
#   2. Distributed In-Memory Cache (Redis):
#      - Pros: Sub-millisecond atomic sliding-window rate limiting; multi-container shared state.
#      - Cons: Introduces external daemon, connection management, network failure modes,
#              and operational complexity not justified for DocuSense-AI's deployment model.
#
# Defense-in-Depth Cryptographic Guarantees:
#   - Tokens are cryptographically bound to the user's current password hash fingerprint.
#   - As soon as any token is consumed to reset the password, the hash changes,
#     immediately invalidating all other outstanding tokens across all workers.
#   - Tokens strictly expire after PASSWORD_RESET_MAX_AGE (30 minutes default).
#   - Anti-enumeration: returns identical generic confirmation regardless of eligibility.
# ---------------------------------------------------------------------------
_reset_lock = threading.Lock()
_reset_records: Dict[str, float] = {}


def prune_expired_cooldown_records(max_age_seconds: int = DEFAULT_RESET_RECORD_TTL) -> int:
    """
    Safely prunes expired rate-limiting tracking records to prevent unbounded memory growth.
    Also enforces MAX_RESET_RECORDS_CEILING by removing oldest entries if capacity is exceeded.
    Returns the number of pruned records.
    """
    now = time.time()
    pruned_count = 0
    with _reset_lock:
        stale_keys = [k for k, ts in _reset_records.items() if now - ts > max_age_seconds]
        for k in stale_keys:
            del _reset_records[k]
            pruned_count += 1

        # Enforce hard capacity ceiling if anomalous flood of unique emails occurs
        if len(_reset_records) > MAX_RESET_RECORDS_CEILING:
            # Sort by timestamp ascending and remove oldest excess entries
            sorted_items = sorted(_reset_records.items(), key=lambda item: item[1])
            excess_count = len(_reset_records) - MAX_RESET_RECORDS_CEILING
            for k, _ in sorted_items[:excess_count]:
                del _reset_records[k]
                pruned_count += 1

    return pruned_count


def get_serializer(secret_key: Optional[str] = None) -> URLSafeTimedSerializer:
    """
    Returns an itsdangerous serializer using the application SECRET_KEY or explicit override.
    """
    if secret_key is None:
        if current_app:
            secret_key = current_app.config.get("SECRET_KEY")
        if not secret_key:
            raise RuntimeError("SECRET_KEY must be configured to generate or verify tokens.")
    return URLSafeTimedSerializer(secret_key)


# ---------------------------------------------------------------------------
# Password Reset Token & Email Dispatch Infrastructure
# ---------------------------------------------------------------------------

def _compute_password_state_hash(password_hash: Optional[str]) -> str:
    """
    Computes a stable cryptographic fingerprint of the user's password hash.
    When the user resets their password, password_hash changes to a new scrypt hash,
    invalidating all previously issued tokens immediately.
    """
    raw = (password_hash or "").encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:24]


def check_password_reset_cooldown(
    email: str,
    cooldown_seconds: int = DEFAULT_PASSWORD_RESET_COOLDOWN
) -> Tuple[bool, int]:
    """
    Evaluates whether a password reset request is permitted under the in-memory cooldown policy.
    Returns (allowed: bool, remaining_seconds: int).
    Thread-safe and requires no database migration or external services.
    Prunes expired entries on every evaluation to maintain tight memory bounds.
    """
    try:
        clean_email = normalize_email(email)
    except ValueError:
        return False, 0

    # Prune expired entries to maintain bounded memory footprint
    prune_expired_cooldown_records()

    now = time.time()
    with _reset_lock:
        last_time = _reset_records.get(clean_email, 0.0)
        elapsed = now - last_time
        if elapsed < cooldown_seconds:
            remaining = int(cooldown_seconds - elapsed) + 1
            return False, remaining

        _reset_records[clean_email] = now
        return True, 0


def generate_password_reset_token(
    user_id: int,
    email: str,
    password_hash: Optional[str],
    secret_key: Optional[str] = None,
    salt: str = DEFAULT_PASSWORD_RESET_SALT
) -> str:
    """
    Generates a cryptographically signed, URL-safe, time-limited password reset token.
    Payload contains user_id, normalized email, and password state fingerprint.
    Uses a dedicated salt separate from email verification.
    """
    clean_email = normalize_email(email)
    serializer = get_serializer(secret_key)
    payload = {
        "user_id": user_id,
        "email": clean_email,
        "pwh": _compute_password_state_hash(password_hash)
    }
    return serializer.dumps(payload, salt=salt)


def verify_password_reset_token(
    token: str,
    max_age: Optional[int] = None,
    secret_key: Optional[str] = None,
    salt: str = DEFAULT_PASSWORD_RESET_SALT,
    db_path: Optional[str] = None
) -> Tuple[bool, Optional[Any], str]:
    """
    Validates a password reset token:
    - Checks signature and expiration using max_age (default 1800s / 30m).
    - Rejects expired, malformed, or tampered tokens.
    - Confirms that the identified user exists and is active.
    - Confirms that the token's email matches the user's current registered email.
    - Compares token's embedded password state fingerprint with user's current password hash.
      If user's password was changed or token was already used, invalidates the token.

    Returns:
        Tuple[is_valid: bool, user_row: Optional[sqlite3.Row], status_code: str]
        status_code is one of:
            - 'valid': Token is valid and ready for password reset.
            - 'expired': Token signature has expired.
            - 'invalid': Token signature is invalid or malformed.
            - 'already_used': Token has already been used or user password was changed.
            - 'inactive': User account is inactive.
            - 'user_not_found': Identified user ID no longer exists.
            - 'email_mismatch': Token email does not match user's current email.
    """
    if not token or not isinstance(token, str) or not token.strip():
        return False, None, "invalid"

    clean_token = token.strip()

    if max_age is None:
        if current_app:
            max_age = current_app.config.get("PASSWORD_RESET_MAX_AGE", DEFAULT_PASSWORD_RESET_MAX_AGE)
        else:
            max_age = DEFAULT_PASSWORD_RESET_MAX_AGE

    try:
        serializer = get_serializer(secret_key)
        payload = serializer.loads(clean_token, salt=salt, max_age=max_age)
    except SignatureExpired:
        logger.warning("Password reset attempt failed: Token expired.")
        return False, None, "expired"
    except BadSignature:
        logger.warning("Password reset attempt failed: Bad signature or corrupted token.")
        return False, None, "invalid"
    except Exception as exc:
        logger.warning("Password reset attempt failed: %s", type(exc).__name__)
        return False, None, "invalid"

    if not isinstance(payload, dict):
        return False, None, "invalid"

    user_id = payload.get("user_id")
    token_email = payload.get("email")
    token_pwh = payload.get("pwh")

    if not isinstance(user_id, int) or user_id <= 0 or not token_email or not token_pwh:
        return False, None, "invalid"

    user = get_user_by_id(user_id, db_path=db_path)
    if not user:
        logger.warning("Password reset token references non-existent user_id=%d", user_id)
        return False, None, "user_not_found"

    if not user["is_active"]:
        logger.warning("Password reset rejected for inactive user_id=%d", user_id)
        return False, None, "inactive"

    if user["email"].strip().lower() != str(token_email).strip().lower():
        logger.warning("Password reset token email mismatch for user_id=%d", user_id)
        return False, None, "email_mismatch"

    current_pwh = _compute_password_state_hash(user["password_hash"])
    if token_pwh != current_pwh:
        logger.warning("Password reset token state mismatch (already used or password changed) for user_id=%d", user_id)
        return False, None, "already_used"

    return True, user, "valid"


def build_password_reset_url(token: str, base_url: Optional[str] = None) -> str:
    """
    Constructs the absolute password reset URL using configured PUBLIC_BASE_URL.
    Avoids relying on untrusted incoming request Host headers.
    """
    if base_url is None:
        if current_app:
            base_url = current_app.config.get("PUBLIC_BASE_URL", "http://localhost:5000")
        else:
            base_url = "http://localhost:5000"

    clean_base = base_url.strip().rstrip("/")
    return f"{clean_base}/reset-password/{token}"


def send_password_reset_email(
    user_id: int,
    email: str,
    password_hash: Optional[str],
    base_url: Optional[str] = None,
    config: Optional[Any] = None
) -> Tuple[bool, str, Optional[str]]:
    """
    Dispatches a password reset email using the configured backend ('console' or 'smtp').

    Returns:
        Tuple[success: bool, backend: str, reset_url_or_none: Optional[str]]
    """
    cfg = config or (current_app.config if current_app else {})

    def _get(key: str, default: Any = None) -> Any:
        if isinstance(cfg, dict):
            return cfg.get(key, default)
        return getattr(cfg, key, default)

    backend = _get("MAIL_BACKEND", "console")
    if isinstance(backend, str):
        backend = backend.strip().lower()

    secret_key = _get("SECRET_KEY")
    salt = _get("PASSWORD_RESET_SALT", DEFAULT_PASSWORD_RESET_SALT)
    token = generate_password_reset_token(user_id, email, password_hash, secret_key=secret_key, salt=salt)
    url = build_password_reset_url(token, base_url=_get("PUBLIC_BASE_URL", base_url))

    if backend == "console":
        # Output clean, uncredentialed development reset message
        logger.info(
            "\n" + "=" * 70 + "\n"
            "[DEVELOPMENT PASSWORD RESET]\n"
            "Recipient: %s\n"
            "Reset Link:\n%s\n"
            "Note: This link expires in 30 minutes.\n"
            + "=" * 70,
            email, url
        )
        return True, "console", url

    elif backend == "smtp":
        server = _get("MAIL_SERVER", "localhost")
        port = int(_get("MAIL_PORT", 587))
        use_tls = bool(_get("MAIL_USE_TLS", True))
        use_ssl = bool(_get("MAIL_USE_SSL", False))
        username = _get("MAIL_USERNAME")
        password = _get("MAIL_PASSWORD")
        sender = _get("MAIL_DEFAULT_SENDER", "noreply@docusense.ai")
        timeout = int(_get("MAIL_TIMEOUT_SECONDS", 15))

        msg = EmailMessage()
        msg["Subject"] = "Reset your DocuSense-AI password"
        msg["From"] = sender
        msg["To"] = email

        plain_text = (
            f"Hello,\n\n"
            f"We received a request to reset the password for your DocuSense-AI account.\n"
            f"You can reset your password by opening the following link:\n"
            f"{url}\n\n"
            f"This password reset link will expire in 30 minutes.\n"
            f"If you did not request a password reset, please ignore this message and your password will remain unchanged."
        )
        msg.set_content(plain_text)

        html_text = f"""<!DOCTYPE html>
<html>
<body style="font-family: Arial, sans-serif; line-height: 1.6; color: #333333; max-width: 600px; margin: 0 auto; padding: 20px;">
    <h2 style="color: #2563eb;">Reset Your DocuSense-AI Password</h2>
    <p>We received a request to reset the password for your DocuSense-AI account. Please click the button below to set a new password:</p>
    <p style="margin: 25px 0;">
        <a href="{url}" style="background-color: #2563eb; color: #ffffff; padding: 12px 24px; text-decoration: none; border-radius: 6px; font-weight: bold; display: inline-block;">
            Reset Password
        </a>
    </p>
    <p style="font-size: 0.9em; color: #666666;">Or copy and paste this URL into your browser:<br>
        <a href="{url}" style="color: #2563eb; word-break: break-all;">{url}</a>
    </p>
    <p style="font-size: 0.85em; color: #888888; margin-top: 30px;">
        This password reset link will expire in 30 minutes.<br>
        If you did not request a password reset, you can safely disregard this message. Your password will remain unchanged.
    </p>
</body>
</html>"""
        msg.add_alternative(html_text, subtype="html")

        try:
            if use_ssl:
                ssl_context = ssl.create_default_context()
                with smtplib.SMTP_SSL(server, port, timeout=timeout, context=ssl_context) as smtp_client:
                    if username and password:
                        smtp_client.login(username, password)
                    smtp_client.send_message(msg)
            else:
                with smtplib.SMTP(server, port, timeout=timeout) as smtp_client:
                    if use_tls:
                        ssl_context = ssl.create_default_context()
                        smtp_client.starttls(context=ssl_context)
                    if username and password:
                        smtp_client.login(username, password)
                    smtp_client.send_message(msg)

            logger.info("Password reset email dispatched successfully via SMTP to '%s'", email)
            return True, "smtp", None
        except Exception as exc:
            logger.error("Failed to deliver password reset email via SMTP: %s", type(exc).__name__)
            return False, "smtp", None

    else:
        logger.error("Unknown MAIL_BACKEND '%s'. Password reset email not sent.", backend)
        return False, backend, None

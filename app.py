import os
import click
from flask import Flask, flash, redirect, url_for, request, jsonify, render_template, session, has_request_context
from werkzeug.exceptions import RequestEntityTooLarge
from flask_wtf.csrf import CSRFProtect, CSRFError
from config import (
    Config,
    ProductionConfig,
    DevelopmentConfig,
    is_production_mode,
    DEFAULT_INSTANCE_FOLDER,
    validate_secret_key,
    validate_cookie_security,
    validate_mail_config,
    resolve_session_cookie_secure,
    resolve_database_path,
    validate_database_path,
    resolve_upload_folder,
    validate_upload_folder,
)
from routes.pdf_routes import pdf_bp
from routes.health_routes import health_bp
from routes.auth_routes import auth_bp
from database.db import init_app as init_db_app
from database.user_adapter import User
from database.models import get_user_by_id
from observability import init_observability
from datetime import datetime, timezone, timedelta
import time
from flask import current_app
from flask_login import LoginManager
from flask_login.config import (
    COOKIE_NAME,
    COOKIE_DURATION,
    COOKIE_SECURE,
    COOKIE_HTTPONLY,
    COOKIE_SAMESITE,
)
from flask_login.signals import user_loaded_from_cookie
from flask_login.utils import encode_cookie, decode_cookie


class SecureLoginManager(LoginManager):
    """
    Enhanced LoginManager with cryptographic session-versioned remember-token protection:
    - Encodes {user_id}:{session_version} into remember-me cookies instead of bare user_id.
    - Decodes and strictly validates token session_version against current database session_version.
    - Rejects remember-me cookies issued before password changes, password resets, or session revocations.
    - Rejects malformed, tampered, deleted-user, and inactive-user tokens (fails closed).
    - Populates session['_session_version'] upon valid cookie authentication so subsequent requests
      remain strictly validated.
    - Preserves compatibility: session['_user_id'] stores str(user_id) for backward compatibility.
    """

    def _set_cookie(self, response):
        config = current_app.config
        cookie_name = config.get("REMEMBER_COOKIE_NAME", COOKIE_NAME)
        domain = config.get("REMEMBER_COOKIE_DOMAIN")
        path = config.get("REMEMBER_COOKIE_PATH", "/")

        secure = config.get("REMEMBER_COOKIE_SECURE", COOKIE_SECURE)
        httponly = config.get("REMEMBER_COOKIE_HTTPONLY", COOKIE_HTTPONLY)
        samesite = config.get("REMEMBER_COOKIE_SAMESITE", COOKIE_SAMESITE)

        if "_remember_seconds" in session:
            duration = timedelta(seconds=session["_remember_seconds"])
        else:
            duration = config.get("REMEMBER_COOKIE_DURATION", COOKIE_DURATION)

        user_id = session.get("_user_id")
        session_version = session.get("_session_version", 1)

        # Versioned payload: {user_id}:{session_version}
        payload = f"{user_id}:{session_version}"
        data = encode_cookie(payload)

        if isinstance(duration, int):
            duration = timedelta(seconds=duration)

        try:
            expires = datetime.now(timezone.utc) + duration
        except TypeError as e:
            raise Exception(
                "REMEMBER_COOKIE_DURATION must be a datetime.timedelta,"
                f" instead got: {duration}"
            ) from e

        response.set_cookie(
            cookie_name,
            value=data,
            expires=expires,
            domain=domain,
            path=path,
            secure=secure,
            httponly=httponly,
            samesite=samesite,
        )

    def _load_user_from_remember_cookie(self, cookie):
        token_payload = decode_cookie(cookie)
        if token_payload is None:
            return None

        # Format must be {user_id}:{session_version}
        if ":" not in token_payload:
            # Reject unversioned or legacy cookies to enforce strict session-version security
            return None

        parts = token_payload.split(":", 1)
        raw_uid, raw_ver = parts[0].strip(), parts[1].strip()

        if not raw_uid.isdigit() or not raw_ver.isdigit():
            return None

        user_id = int(raw_uid)
        token_version = int(raw_ver)

        try:
            user_row = get_user_by_id(user_id)
        except Exception:
            return None

        if not user_row or not user_row["is_active"]:
            return None

        row_version = user_row["session_version"] if "session_version" in user_row.keys() else 1
        if token_version != row_version:
            # Remember-me token session_version is stale! (Password changed or sessions revoked)
            return None

        # Authenticate user from valid remember-me token
        session["_user_id"] = str(user_id)
        session["_session_version"] = row_version
        session["_fresh"] = False
        session["_id"] = self._session_identifier_generator()
        # Treat remember-cookie restoration as non-fresh authentication.
        # Do not refresh or set auth_time on remember-me restoration.
        # Clear any stale auth_time so remember-me restoration cannot satisfy
        # recent-authentication requirements for sensitive operations.
        session.pop("auth_time", None)

        user = User.from_row(user_row)
        app = current_app._get_current_object()
        user_loaded_from_cookie.send(app, user=user)
        return user


csrf = CSRFProtect()
login_manager = SecureLoginManager()


@login_manager.user_loader
def load_user(user_id: str):
    """
    Flask-Login user loader callback.
    Loads user record by primary key ID and returns User adapter.
    Returns None if user does not exist, ID is malformed, account is inactive,
    or session_version does not match (global multi-device session revocation).
    """
    if not user_id or not str(user_id).isdigit():
        return None
    try:
        user_row = get_user_by_id(int(user_id))
    except Exception:
        return None
    if not user_row or not user_row["is_active"]:
        return None

    # Global session revocation validation:
    # If the user's password was changed or sessions revoked, session['_session_version']
    # will no longer match the database row's session_version.
    if has_request_context():
        sess_version = session.get("_session_version")
        row_version = user_row["session_version"] if "session_version" in user_row.keys() else 1
        if sess_version is not None and sess_version != row_version:
            return None

    return User.from_row(user_row)

def create_app(config_class=None):
    """
    Application factory that initializes and configures the Flask application.
    Validates secret key and security configuration before startup.
    When no explicit config_class is supplied:
      - Automatically loads ProductionConfig in production environments.
      - Automatically loads Config in development environments.
    Preserves explicit configuration overrides supplied by tests and custom callers.
    """
    if config_class is None:
        if is_production_mode():
            config_class = ProductionConfig
        else:
            config_class = Config

    app = Flask(__name__)
    app.config.from_object(config_class)

    # Dynamic environment variable overrides for runtime container configuration
    if os.environ.get("SECRET_KEY") and not app.config.get("SECRET_KEY"):
        app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY")
    if os.environ.get("MAIL_BACKEND"):
        app.config["MAIL_BACKEND"] = os.environ.get("MAIL_BACKEND").strip().lower()

    # In production mode, strictly ensure debug is disabled and cookies are secured
    if is_production_mode(app.config):
        app.config["DEBUG"] = False
        app.debug = False
    elif not app.config.get("TESTING") and app.config.get("TEMPLATES_AUTO_RELOAD") is None:
        # Ensure template edits reload during local development even when DEBUG=False
        app.config["TEMPLATES_AUTO_RELOAD"] = True

    # Dynamic session cookie security resolution:
    # If SESSION_COOKIE_SECURE environment variable is explicitly provided, it overrides config.
    # If base Config is used, dynamically evaluate secure cookie flag against current runtime environment.
    env_cookie_secure = os.environ.get("SESSION_COOKIE_SECURE")
    if env_cookie_secure is not None and env_cookie_secure.strip() != "":
        clean_secure = env_cookie_secure.strip().lower()
        if clean_secure in ("1", "true", "yes", "on"):
            app.config["SESSION_COOKIE_SECURE"] = True
        elif clean_secure in ("0", "false", "no", "off"):
            app.config["SESSION_COOKIE_SECURE"] = False
        else:
            raise ValueError(
                f"Invalid SESSION_COOKIE_SECURE environment variable value: '{env_cookie_secure}'. "
                "Expected 'true', 'false', '1', or '0'."
            )
    elif config_class is Config:
        app.config["SESSION_COOKIE_SECURE"] = resolve_session_cookie_secure(app.config)

    # In production, ensure remember cookie security matches or defaults to True
    if is_production_mode(app.config):
        if app.config.get("REMEMBER_COOKIE_SECURE") is None:
            app.config["REMEMBER_COOKIE_SECURE"] = True

    # Dynamic request ID trust resolution from environment variable
    env_trust_req_id = os.environ.get("TRUST_INCOMING_REQUEST_ID")
    if env_trust_req_id is not None and env_trust_req_id.strip() != "":
        app.config["TRUST_INCOMING_REQUEST_ID"] = env_trust_req_id.strip().lower() in ("1", "true", "yes", "on")

    # Dynamic storage path resolution and validation:
    is_standard_config = config_class in (Config, ProductionConfig, DevelopmentConfig)

    # 1. DATABASE_PATH
    if not is_standard_config and hasattr(config_class, "DATABASE_PATH") and "DATABASE_PATH" in config_class.__dict__:
        raw_db = getattr(config_class, "DATABASE_PATH")
        app.config["DATABASE_PATH"] = validate_database_path(raw_db)
    else:
        app.config["DATABASE_PATH"] = resolve_database_path(app.config)

    # 2. UPLOAD_FOLDER
    if not is_standard_config and hasattr(config_class, "UPLOAD_FOLDER") and "UPLOAD_FOLDER" in config_class.__dict__:
        raw_upload = getattr(config_class, "UPLOAD_FOLDER")
        app.config["UPLOAD_FOLDER"] = validate_upload_folder(raw_upload)
    else:
        app.config["UPLOAD_FOLDER"] = resolve_upload_folder(app.config)

    # Validate SECRET_KEY, session-cookie security, and mail configuration for production
    validate_secret_key(app.config)
    validate_cookie_security(app.config)
    validate_mail_config(app.config)

    # Ensure required runtime directories exist
    os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
    os.makedirs(os.path.dirname(app.config["DATABASE_PATH"]), exist_ok=True)
    os.makedirs(app.config.get("INSTANCE_FOLDER", DEFAULT_INSTANCE_FOLDER), exist_ok=True)

    # Initialize SQLite database and teardown handlers
    init_db_app(app)

    # Initialize request correlation, structured access logging, and error correlation
    init_observability(app)

    # Initialize CSRF protection globally
    csrf.init_app(app)

    # Configure and initialize Flask-Login
    login_manager.login_view = "auth.login"
    login_manager.login_message = "Please sign in to access this page."
    login_manager.login_message_category = "info"
    login_manager.session_protection = app.config.get("SESSION_PROTECTION", "strong")
    login_manager.init_app(app)

    # Register blueprints
    app.register_blueprint(pdf_bp)
    csrf.exempt(health_bp)
    app.register_blueprint(health_bp)
    app.register_blueprint(auth_bp)

    # Handle file uploads that exceed MAX_CONTENT_LENGTH (10 MB)
    @app.errorhandler(RequestEntityTooLarge)
    def handle_file_too_large(error):
        flash("File is too large! Maximum allowed file size is 10 MB.", "error")
        return redirect(url_for("pdf.index"))

    # User-friendly error handler for expired or missing CSRF security tokens
    @app.errorhandler(CSRFError)
    def handle_csrf_error(error):
        is_ajax_or_api = (
            request.is_json
            or request.path == "/explain-page"
            or request.path.startswith("/api/")
            or request.headers.get("X-Requested-With") == "XMLHttpRequest"
            or "application/json" in request.headers.get("Accept", "")
        )
        if is_ajax_or_api:
            return jsonify({
                "success": False,
                "error": f"CSRF validation failed: {error.description}. Please refresh the page.",
                "csrf_expired": True
            }), 400
        flash(f"Security validation failed: {error.description}. Please refresh and submit the form again.", "error")
        return render_template("index.html"), 400

    # Set standard HTTP security headers on all responses
    @app.after_request
    def set_security_headers(response):
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; "
            "script-src 'self'; "
            "style-src 'self' 'unsafe-inline'; "
            "font-src 'self'; "
            "img-src 'self' data:; "
            "connect-src 'self'; "
            "frame-ancestors 'none'; "
            "form-action 'self'; "
            "base-uri 'self'; "
            "object-src 'none'"
        )

        # Conditionally enable HSTS only when explicitly configured and served over HTTPS
        if app.config.get("ENABLE_HSTS", False) and request.is_secure:
            response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"

        return response

    # Configure optional trusted reverse proxy support (ProxyFix)
    use_proxy_fix = app.config.get("USE_PROXY_FIX")
    if use_proxy_fix is None:
        use_proxy_fix = os.environ.get("USE_PROXY_FIX", "").strip().lower() in ("1", "true", "yes", "on")

    if use_proxy_fix:
        raw_proxy_count = app.config.get("PROXY_COUNT")
        if raw_proxy_count is None:
            raw_proxy_count = os.environ.get("PROXY_COUNT", "1")
        try:
            proxy_count = int(str(raw_proxy_count).strip())
            if proxy_count <= 0:
                raise ValueError()
        except (ValueError, TypeError):
            raise ValueError(
                f"Invalid PROXY_COUNT: {raw_proxy_count!r}. "
                "PROXY_COUNT must be a positive integer representing the number of trusted upstream proxies."
            )
        from werkzeug.middleware.proxy_fix import ProxyFix
        app.wsgi_app = ProxyFix(app.wsgi_app, x_for=proxy_count, x_proto=proxy_count, x_host=proxy_count)

    # CLI maintenance command for bounded, durable pending file deletion retries
    @app.cli.command("cleanup-deletions")
    @click.option("--batch-size", default=50, type=int, help="Maximum number of files to process per run.")
    @click.option("--max-retries", default=10, type=int, help="Maximum retry attempts before marking as failed.")
    def cleanup_deletions_cmd(batch_size, max_retries):
        """Processes durable pending file deletion retries."""
        from database.models import retry_pending_file_deletions
        upload_folder = app.config.get("UPLOAD_FOLDER")
        db_path = app.config.get("DATABASE_PATH")
        stats = retry_pending_file_deletions(
            upload_folder=upload_folder,
            db_path=db_path,
            max_retries=max_retries,
            batch_size=batch_size
        )
        click.echo(
            f"Cleanup complete: attempted={stats.get('attempted', 0)}, "
            f"cleaned={stats.get('cleaned', 0)}, "
            f"failed={stats.get('failed', 0)}, "
            f"skipped_referenced={stats.get('skipped_referenced', 0)}"
        )

    return app


def is_debug_enabled() -> bool:
    """
    Determines whether debug mode should be enabled for the development server.
    Defaults to False if FLASK_DEBUG or DEBUG is unset.
    Only explicitly accepted truthy values ('1', 'true', 'yes', 'on') enable debug mode.
    """
    for var in ("FLASK_DEBUG", "DEBUG"):
        val = os.environ.get(var)
        if val is not None:
            return val.strip().lower() in ("1", "true", "yes", "on")
    return False


# Main app instance for running directly or via test clients / WSGI servers
app = create_app()

if __name__ == "__main__":
    debug = is_debug_enabled()
    port = int(os.environ.get("PORT", "5000"))
    host = os.environ.get("HOST", "127.0.0.1")
    app.run(host=host, port=port, debug=debug)

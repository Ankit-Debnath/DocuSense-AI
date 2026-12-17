"""
Authentication Routes Blueprint
Handles user registration, login, logout, password recovery,
profile management, and account deletion.
Features anti-enumeration protection, in-memory rate limiting, and zero credential leakage.
"""

import logging
import secrets
import sys
import time
from urllib.parse import urlparse, urljoin
from typing import Optional
from flask import Blueprint, render_template, request, redirect, url_for, flash, current_app, session
from flask_login import login_user, logout_user, current_user, login_required

from forms.auth_forms import (
    SignupForm,
    LoginForm,
    ForgotPasswordForm,
    ResetPasswordForm,
    ChangePasswordForm,
    SetInitialPasswordForm,
    ConfirmPasswordForm,
    DeleteAccountForm,
)
from database.models import (
    create_user,
    get_user_by_id,
    get_user_by_email,
    normalize_email,
    update_user_password,
    verify_user_password,
    delete_user_account,
)
from database.user_adapter import User
from services.email_service import (
    send_password_reset_email,
    verify_password_reset_token,
    check_password_reset_cooldown,
)
from services.rate_limiter import (
    check_rate_limit,
    rate_limit_response,
)

logger = logging.getLogger("pdf_analyzer.auth")
if not logger.handlers:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)

def is_recent_auth(max_age_seconds: int = 900) -> bool:
    """
    Validates whether the current session has a fresh, genuine, and unexpired authentication timestamp.
    Fails closed if:
    - Session was restored via Remember-Me (session['_fresh'] is False) without subsequent reauthentication.
    - Session has no auth_time recorded.
    - auth_time is malformed, non-numeric, negative (<= 0), or in the future (> now + 5s).
    - auth_time is older than max_age_seconds (default 900s / 15 minutes).
    """
    if not session.get("_fresh", False):
        return False

    raw_time = session.get("auth_time")
    if not isinstance(raw_time, (int, float)):
        return False

    now = time.time()
    if raw_time <= 0 or raw_time > now + 5:
        return False

    if (now - raw_time) > max_age_seconds:
        return False

    return True


auth_bp = Blueprint("auth", __name__)


@auth_bp.route("/signup", methods=["GET", "POST"])
def signup():
    """
    Renders user registration form on GET.
    Validates credentials, checks for account collisions, creates verified
    local user account, and redirects to login on POST.
    Never stores or logs plaintext passwords.
    Never assigns admin privileges or authenticates the user automatically.
    """
    if request.method == "GET" and current_user.is_authenticated:
        return redirect(url_for("pdf.index"))

    form = SignupForm()
    next_url = request.args.get("next") or request.form.get("next")

    if request.method == "POST":
        reqs, win = current_app.config.get("RATELIMIT_SIGNUP", (5, 3600))
        is_limited, retry_after = check_rate_limit("signup", reqs, win)
        if is_limited:
            return rate_limit_response(
                retry_after,
                message=f"Too many registration attempts. Please try again in {retry_after} seconds.",
                template="auth/signup.html",
                form=form,
                next=next_url
            )

    if form.validate_on_submit():
        raw_email = form.email.data
        try:
            clean_email = normalize_email(raw_email)
        except ValueError:
            flash("Please provide a valid email address.", "error")
            return render_template("auth/signup.html", form=form, next=next_url), 400

        # Duplicate account prevention check
        existing_user = get_user_by_email(clean_email)
        if existing_user is not None:
            flash(
                "An account with this email address already exists. Please sign in or use password recovery.",
                "error"
            )
            return render_template("auth/signup.html", form=form, next=next_url), 400

        # Create verified standard user account
        try:
            user_id = create_user(
                email=clean_email,
                password=form.password.data,
                is_verified=True,
                is_active=True,
                is_admin=False,
                auth_provider="local"
            )
            logger.info("New user registered successfully | ID: %d | Email: %s", user_id, clean_email)
        except ValueError as exc:
            # Handle race conditions or database uniqueness violations safely
            logger.warning("Registration collision for '%s': %s", clean_email, exc)
            flash(
                "An account with this email address already exists. Please sign in or use password recovery.",
                "error"
            )
            return render_template("auth/signup.html", form=form, next=next_url), 400

        flash("Your account has been created successfully. Please sign in.", "success")
        if (
            next_url
            and is_safe_redirect_url(next_url)
            and next_url != url_for("auth.login")
            and not next_url.startswith(url_for("auth.login") + "?")
            and next_url != url_for("auth.signup")
            and not next_url.startswith(url_for("auth.signup") + "?")
        ):
            return redirect(url_for("auth.login", next=next_url))
        return redirect(url_for("auth.login"))

    # If POST validation failed, return HTTP 400 with field errors
    if request.method == "POST":
        return render_template("auth/signup.html", form=form, next=next_url), 400

    return render_template("auth/signup.html", form=form, next=next_url)


@auth_bp.route("/forgot-password", methods=["GET", "POST"])
def forgot_password():
    """
    Renders password recovery request form on GET.
    Processes password recovery request on POST:
    - Normalizes email address.
    - Applies in-memory rate limiting to prevent email dispatch abuse.
    - Dispatches reset link only for active, eligible local user accounts.
    - Anti-enumeration: returns identical generic confirmation whether account exists or not.
    - Never discloses whether email is registered, verified, active, or inactive.
    - Never automatically authenticates the user.
    """
    if request.method == "GET" and current_user.is_authenticated:
        return redirect(url_for("pdf.index"))

    form = ForgotPasswordForm()

    if request.method == "POST":
        reqs, win = current_app.config.get("RATELIMIT_FORGOT_PASSWORD", (5, 3600))
        is_limited, retry_after = check_rate_limit("forgot_password", reqs, win)
        if is_limited:
            return rate_limit_response(
                retry_after,
                message=f"Too many password recovery requests. Please try again in {retry_after} seconds.",
                template="auth/forgot_password.html",
                form=form
            )

    if form.validate_on_submit():
        raw_email = form.email.data
        try:
            clean_email = normalize_email(raw_email)
        except ValueError:
            flash("Please provide a valid email address.", "error")
            return render_template("auth/forgot_password.html", form=form), 400

        # Anti-abuse rate limiting cooldown check
        allowed, remaining = check_password_reset_cooldown(clean_email)
        if allowed:
            user = get_user_by_email(clean_email)
            # Only dispatch recovery email for eligible accounts:
            # Must exist, be active, and have local password capability
            if user is not None and user["is_active"] and (user["auth_provider"] == "local" or user["password_hash"] is not None):
                try:
                    res_tuple = send_password_reset_email(
                        user_id=user["id"],
                        email=clean_email,
                        password_hash=user["password_hash"]
                    )
                    sent_ok = res_tuple[0] if isinstance(res_tuple, tuple) else bool(res_tuple)
                    if sent_ok:
                        logger.info("Password recovery email dispatched successfully for user_id=%d", user["id"])
                    else:
                        logger.warning("Password recovery email delivery failed for user_id=%d", user["id"])
                except Exception as e:
                    logger.error("Password recovery email dispatch error for user_id=%d: %s", user["id"], type(e).__name__)
            else:
                logger.info("Password recovery requested for non-existent or ineligible account: %s", clean_email)
        else:
            logger.warning("Password recovery request rate limited for '%s' (%d seconds remaining)", clean_email, remaining)

        # Anti-enumeration response: always display identical generic notification
        flash(
            "If an account exists for that email address, password recovery instructions have been sent.",
            "info"
        )
        return redirect(url_for("auth.login"))

    if request.method == "POST":
        return render_template("auth/forgot_password.html", form=form), 400

    return render_template("auth/forgot_password.html", form=form)


@auth_bp.route("/reset-password/<token>", methods=["GET", "POST"])
def reset_password(token: str):
    """
    Handles password reset via signed, time-limited token:
    - Validates token signature, expiration (30 min default), and password state fingerprint.
    - Rejects expired, tampered, malformed, or previously used tokens with HTTP 400.
    - Rejects inactive accounts.
    - Enforces password policy: min 12, max 128 characters, matching confirmation.
    - Hashes new password with Werkzeug scrypt; never stores plaintext passwords.
    - Immediately invalidates token upon password change (state fingerprint changes).
    - Invalidates existing active session on current client.
    - Preserves unverified status for unverified accounts without bypassing mandatory email verification.
    - Never automatically authenticates user; redirects to login with success message.
    """
    if request.method == "GET" and current_user.is_authenticated:
        return redirect(url_for("pdf.index"))

    is_valid, user, status = verify_password_reset_token(token)

    if not is_valid or user is None:
        logger.warning("Password reset rejected: status=%s", status)
        generic_err = "The password reset link is invalid, has expired, or has already been used. Please request a new reset link."
        flash(generic_err, "error")
        return render_template(
            "auth/reset_result.html",
            success=False,
            message=generic_err
        ), 400

    form = ResetPasswordForm()

    if form.validate_on_submit():
        # Re-verify token right before updating to guard against concurrent race conditions
        recheck_valid, recheck_user, recheck_status = verify_password_reset_token(token)
        if not recheck_valid or recheck_user is None:
            logger.warning("Password reset token re-check failed: status=%s", recheck_status)
            generic_err = "The password reset link is invalid, has expired, or has already been used. Please request a new reset link."
            flash(generic_err, "error")
            return render_template(
                "auth/reset_result.html",
                success=False,
                message=generic_err
            ), 400

        new_password = form.password.data
        update_user_password(user["id"], new_password)
        logger.info("Password successfully reset for user_id=%d", user["id"])

        # Invalidate current session state if present
        session.clear()

        flash("Your password has been reset successfully. You may now sign in with your new password.", "success")
        return redirect(url_for("auth.login"))

    if request.method == "POST":
        return render_template("auth/reset_password.html", form=form, token=token), 400

    return render_template("auth/reset_password.html", form=form, token=token)


def is_safe_redirect_url(target: Optional[str]) -> bool:
    """
    Validates redirect target to prevent open redirect vulnerabilities:
    - Rejects empty, whitespace-only, or non-string targets.
    - Rejects protocol-relative URLs (e.g. '//evil.com').
    - Rejects Windows UNC and backslash evasions (e.g. '\\evil.com', '/\\evil.com').
    - Rejects unsafe schemes (e.g. 'javascript:', 'data:', 'vbscript:').
    - Ensures the redirect target stays on the same scheme, host, and port as the current request.
    """
    if not target or not isinstance(target, str):
        return False

    target = target.strip()
    if not target:
        return False

    # Block protocol-relative URLs and backslash evasions
    if target.startswith("//") or target.startswith("\\\\") or "\\" in target:
        return False

    # Target must start with a leading slash
    if not target.startswith("/"):
        return False

    # Block backslash or encoded evasion attempts right after leading slash
    if target.startswith("/\\") or "%5c" in target.lower() or "%2f" in target.lower()[:3]:
        return False

    try:
        host_url = request.host_url
        ref_url = urlparse(host_url)
        test_url = urlparse(urljoin(host_url, target))
    except Exception:
        return False

    # Scheme must match http/https
    if test_url.scheme not in ("http", "https"):
        return False

    # Netloc (host + port) must match current application host
    if ref_url.netloc != test_url.netloc:
        return False

    return True


@auth_bp.route("/login", methods=["GET", "POST"])
def login():
    """
    Renders login form on GET and authenticates user credentials on POST.
    - Validates CSRF token and required input fields.
    - Normalizes email.
    - Generic rejection for unknown email or incorrect password.
    - Rejects inactive accounts.
    - Session fixation protection: wipes pre-authentication session state before login.
    - Flask-Login integration with optional remember-me cookie.
    - Safe redirect to validated local next URL.
    - Never stores or logs plaintext passwords or sensitive tokens.
    """
    if request.method == "GET" and current_user.is_authenticated:
        return redirect(url_for("pdf.index"))

    form = LoginForm()
    next_url = request.args.get("next") or request.form.get("next")

    if request.method == "POST":
        reqs, win = current_app.config.get("RATELIMIT_LOGIN", (10, 60))
        is_limited, retry_after = check_rate_limit("login", reqs, win)
        if is_limited:
            return rate_limit_response(
                retry_after,
                message=f"Too many login attempts. Please try again in {retry_after} seconds.",
                template="auth/login.html",
                form=form,
                next=next_url
            )

    if form.validate_on_submit():
        raw_email = form.email.data
        password = form.password.data
        remember = bool(form.remember_me.data)

        try:
            clean_email = normalize_email(raw_email)
        except ValueError:
            flash("Invalid email or password. Please check your credentials and try again.", "error")
            return render_template("auth/login.html", form=form, next=next_url), 401

        user_row = get_user_by_email(clean_email)

        # 1. Unknown account
        if user_row is None:
            flash("Invalid email or password. Please check your credentials and try again.", "error")
            return render_template("auth/login.html", form=form, next=next_url), 401

        # 2. Account without a usable local password
        if not user_row["password_hash"]:
            flash("Invalid email or password. Please check your credentials and try again.", "error")
            return render_template("auth/login.html", form=form, next=next_url), 401

        # 3. Cryptographic password verification
        if not verify_user_password(user_row, password):
            flash("Invalid email or password. Please check your credentials and try again.", "error")
            return render_template("auth/login.html", form=form, next=next_url), 401

        # 4. Inactive account
        if not user_row["is_active"]:
            logger.warning("Login rejected for inactive user_id=%d", user_row["id"])
            flash("This account is currently deactivated. Please contact support.", "error")
            return render_template("auth/login.html", form=form, next=next_url), 401

        # Authentication succeeded!
        # Session Fixation Protection: clear pre-authentication session state
        session.clear()

        # Establish authenticated session via Flask-Login
        user = User.from_row(user_row)
        login_user(user, remember=remember)
        session["_session_version"] = user.session_version
        session["auth_time"] = time.time()
        logger.info("User logged in successfully | ID: %d | Email: %s | Remember: %s", user.id, user.email, remember)

        flash("You have been signed in successfully.", "success")

        # Validate redirect target (prevent redirecting back to login or signup)
        if (
            next_url
            and is_safe_redirect_url(next_url)
            and next_url != url_for("auth.login")
            and not next_url.startswith(url_for("auth.login") + "?")
            and next_url != url_for("auth.signup")
            and not next_url.startswith(url_for("auth.signup") + "?")
        ):
            return redirect(next_url)
        return redirect(url_for("pdf.index"))

    if request.method == "POST":
        return render_template("auth/login.html", form=form, next=next_url), 400

    return render_template("auth/login.html", form=form, next=next_url)


@auth_bp.route("/logout", methods=["POST"])
def logout():
    """
    POST-only logout route with CSRF protection.
    Cleans up authenticated session and remember-me cookie.
    Preserves database user account and document records.
    Redirects to login page with notification.
    """
    logout_user()
    session.clear()
    flash("You have been signed out successfully.", "info")
    response = redirect(url_for("auth.login"))
    cookie_name = current_app.config.get("REMEMBER_COOKIE_NAME", "remember_token")
    domain = current_app.config.get("REMEMBER_COOKIE_DOMAIN")
    path = current_app.config.get("REMEMBER_COOKIE_PATH", "/")
    response.delete_cookie(cookie_name, domain=domain, path=path)
    return response


# =============================================================================
# User Profile and Password Management
# =============================================================================

@auth_bp.route("/account", methods=["GET"])
@login_required
def account():
    """
    Renders the account management dashboard for the authenticated user:
    - Displays email, account type, member since date.
    - Displays password status.
    - Never exposes password hashes or internal secrets.
    """
    user_row = get_user_by_id(current_user.id)
    if not user_row:
        logout_user()
        flash("User account not found.", "error")
        return redirect(url_for("auth.login"))

    has_password = bool(user_row["password_hash"])

    return render_template(
        "auth/account.html",
        user=user_row,
        has_password=has_password,
    )


@auth_bp.route("/account/profile", methods=["GET", "POST"])
@login_required
def profile():
    """
    User profile settings route:
    - Protects against unverified email changes and privilege escalation.
    - Protected fields (email, is_admin, is_active, user_id, auth_provider)
      cannot be modified via ordinary form submission.
    - Enforces CSRF on all POST requests.
    - Prevents cross-user modification.
    """
    if request.method == "POST":
        flash("Direct email or system attribute modification is not permitted.", "warning")
        return redirect(url_for("auth.account"))

    return redirect(url_for("auth.account"))


@auth_bp.route("/account/password", methods=["GET", "POST"])
@login_required
def change_password():
    """
    Authenticated password management:
    - For users with an existing password:
      Requires current password, new password (12-128 chars), and matching confirmation.
      Verifies current password with verify_user_password().
      Rejects password reuse (new password == current password).
    - For users setting initial password:
      Requires new password (12-128 chars) and matching confirmation.
    - Hashes with Werkzeug scrypt via update_user_password().
    - Never stores plaintext passwords.
    - Increments session_version in database, revoking all other active browser sessions globally.
    - Updates current session's session_version.
    - Does not modify is_verified status.
    - Automatically invalidates any outstanding password-reset tokens (since hash changes).
    """
    user_row = get_user_by_id(current_user.id)
    if not user_row:
        logout_user()
        return redirect(url_for("auth.login"))

    has_existing_password = bool(user_row["password_hash"])
    form = ChangePasswordForm() if has_existing_password else SetInitialPasswordForm()

    if form.validate_on_submit():
        if has_existing_password:
            current_pwd = form.current_password.data
            if not verify_user_password(user_row, current_pwd):
                flash("Incorrect current password.", "error")
                return render_template("auth/change_password.html", form=form, has_existing_password=has_existing_password), 400

            new_pwd = form.password.data
            if verify_user_password(user_row, new_pwd):
                flash("New password cannot be the same as your current password.", "error")
                return render_template("auth/change_password.html", form=form, has_existing_password=has_existing_password), 400
        else:
            new_pwd = form.password.data

        # Update password in database (hashes with scrypt and increments session_version)
        update_user_password(current_user.id, new_pwd)
        logger.info("Password successfully updated for user_id=%d", current_user.id)

        # Update current session version so current browser stays logged in while revoking others
        refreshed_user = get_user_by_id(current_user.id)
        session["_session_version"] = refreshed_user["session_version"]
        session["auth_time"] = time.time()
        session["_fresh"] = True

        flash("Your password has been updated successfully.", "success")
        return redirect(url_for("auth.account"))

    if request.method == "POST":
        return render_template("auth/change_password.html", form=form, has_existing_password=has_existing_password), 400

    return render_template("auth/change_password.html", form=form, has_existing_password=has_existing_password)


@auth_bp.route("/account/confirm-password", methods=["GET", "POST"])
@login_required
def reauth_confirm():
    """
    Prompts authenticated user to confirm password
    before sensitive account modifications (password change / deletion).
    On success, updates session["auth_time"] = time.time() and redirects to saved next URL.
    """
    user_row = get_user_by_id(current_user.id)
    if not user_row:
        logout_user()
        flash("User account not found.", "error")
        return redirect(url_for("auth.login"))

    if not user_row["password_hash"]:
        session["auth_time"] = time.time()
        session["_fresh"] = True
        next_url = session.pop("reauth_next", None) or url_for("auth.account")
        return redirect(next_url)

    form = ConfirmPasswordForm()
    next_url = session.get("reauth_next") or request.args.get("next") or url_for("auth.account")

    if form.validate_on_submit():
        if not verify_user_password(user_row, form.password.data):
            flash("Incorrect password. Please try again.", "error")
            return render_template("auth/reauth_confirm.html", form=form), 400

        session["auth_time"] = time.time()
        session["_fresh"] = True
        session.pop("reauth_next", None)
        return redirect(next_url)

    if request.method == "POST":
        return render_template("auth/reauth_confirm.html", form=form), 400

    return render_template("auth/reauth_confirm.html", form=form)


@auth_bp.route("/account/delete", methods=["GET", "POST"])
@login_required
def delete_account():
    """
    Handles permanent user account deletion and associated data cleanup:
    - GET renders the deletion confirmation page with severe warnings.
    - Requires re-entering current password and recent authentication (15m window).
    - Requires explicit confirmation phrase 'DELETE MY ACCOUNT'.
    - POST only: Permanently deletes user, owned documents, chunks, embeddings, and exclusive caches.
    - POST is protected by CSRF. GET never modifies or deletes any data.
    - Cleans up physical PDF files only when no remaining document record references them.
    - Wipes session, revokes remember-me cookies, and redirects to login with notification.
    """
    user_row = get_user_by_id(current_user.id)
    if not user_row:
        logout_user()
        session.clear()
        flash("User account not found.", "error")
        return redirect(url_for("auth.login"))

    has_password = bool(user_row["password_hash"])

    # Reauthentication check for GET request
    if request.method == "GET":
        if not is_recent_auth(900):
            session["reauth_next"] = url_for("auth.delete_account")
            flash("For security, please confirm your password before accessing account deletion.", "info")
            return redirect(url_for("auth.reauth_confirm"))

    form = DeleteAccountForm()

    if request.method == "POST":
        # 1. CSRF and Form validation
        if not form.validate_on_submit():
            return render_template(
                "auth/delete_account.html",
                form=form,
                has_password=has_password,
            ), 400

        # 2. Confirmation phrase verification
        phrase = (form.confirm_phrase.data or "").strip()
        if phrase != "DELETE MY ACCOUNT":
            flash("Confirmation phrase must be 'DELETE MY ACCOUNT'.", "error")
            return render_template(
                "auth/delete_account.html",
                form=form,
                has_password=has_password,
            ), 400

        # 3. Authentication & Reauthentication credential verification
        # Check 15m reauthentication window and freshness
        if not is_recent_auth(900):
            session["reauth_next"] = url_for("auth.delete_account")
            flash("Your authentication session has expired. Please confirm your password before proceeding.", "error")
            return redirect(url_for("auth.reauth_confirm"))

        current_pwd = form.password.data
        if not current_pwd or not verify_user_password(user_row, current_pwd):
            flash("Incorrect password. Account deletion aborted.", "error")
            return render_template(
                "auth/delete_account.html",
                form=form,
                has_password=has_password,
            ), 400

        # 4. Perform permanent database & filesystem deletion
        user_id = current_user.id
        upload_folder = current_app.config.get("UPLOAD_FOLDER")
        success = delete_user_account(user_id, upload_folder=upload_folder)

        if not success:
            logger.error("Failed to execute delete_user_account for user_id=%d", user_id)
            flash("A database error occurred while deleting your account. Please try again or contact support.", "error")
            return redirect(url_for("auth.delete_account"))

        # 5. Terminate session and invalidate client state
        logout_user()
        session.clear()
        logger.info("User account permanently deleted | ID: %d", user_id)
        flash("Your account and all associated documents and data have been permanently deleted.", "success")
        return redirect(url_for("auth.login"))

    return render_template(
        "auth/delete_account.html",
        form=form,
        has_password=has_password,
    )

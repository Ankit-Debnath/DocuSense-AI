"""
Application-Level Persistent Rate Limiter Module
Provides sliding-window rate limiting backed by SQLite for multi-worker safety:
- Multi-worker and multi-thread safe (backed by SQLite database in WAL mode).
- Does not rely solely on process-local memory.
- Respects upstream reverse proxy configurations (ProxyFix) when retrieving client IP.
- Enforces strict limits on sensitive actions: login, signup, password recovery,
  PDF uploads, summarization, Q&A, and page walkthroughs.
- Emits HTTP 429 Too Many Requests responses with standard Retry-After headers.
- Never logs sensitive request payloads, passwords, tokens, or document content.
"""

from functools import wraps
import logging
import os
import sys
import time
from typing import Any, Callable, Dict, Optional, Tuple
from flask import current_app, flash, jsonify, redirect, render_template, request, url_for
from flask_login import current_user

from database.db import get_db

logger = logging.getLogger("pdf_analyzer.rate_limiter")
if not logger.handlers:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


def get_client_ip() -> str:
    """
    Safely retrieves the client IP address.
    When ProxyFix middleware is active (USE_PROXY_FIX=true), request.remote_addr
    is automatically set to the real client IP validated from X-Forwarded-For.
    Falls back to '127.0.0.1' if remote_addr is unavailable.
    """
    if request and request.remote_addr:
        return str(request.remote_addr).strip()
    return "127.0.0.1"


def is_rate_limited(
    key: str,
    max_requests: int,
    window_seconds: int,
    db_path: Optional[str] = None
) -> Tuple[bool, int]:
    """
    Evaluates whether a request identified by key is rate-limited under a sliding-window policy.
    Backed by SQLite request_rate_limits table for multi-worker and multi-process concurrency safety.

    Parameters:
        key: Unique string identifier (e.g. 'login:ip:192.168.1.1' or 'upload:user:42').
        max_requests: Maximum allowed requests in the time window.
        window_seconds: Time window duration in seconds.
        db_path: Optional database path override (for tests).

    Returns:
        Tuple[is_limited: bool, retry_after_seconds: int]
        - If allowed: (False, 0)
        - If limited: (True, retry_after) where retry_after >= 1
    """
    if max_requests <= 0 or window_seconds <= 0:
        return False, 0

    now = time.time()
    cutoff = now - window_seconds
    conn = None

    try:
        conn = get_db(db_path)
        with conn:
            cursor = conn.cursor()

            # 1. Prune expired entries for this key
            cursor.execute(
                "DELETE FROM request_rate_limits WHERE key = ? AND timestamp < ?",
                (key, cutoff)
            )

            # 2. Query remaining active timestamps within the sliding window
            cursor.execute(
                "SELECT timestamp FROM request_rate_limits WHERE key = ? ORDER BY timestamp ASC",
                (key,)
            )
            rows = cursor.fetchall()
            current_count = len(rows)

            # 3. Check if count reaches or exceeds limit
            if current_count >= max_requests:
                oldest_timestamp = rows[0][0] if isinstance(rows[0], (tuple, list)) else rows[0]["timestamp"]
                elapsed = now - oldest_timestamp
                retry_after = max(1, int(window_seconds - elapsed) + 1)
                logger.warning(
                    "Rate limit exceeded for key='%s' | count=%d/%d | retry_after=%ds",
                    key, current_count, max_requests, retry_after
                )
                return True, retry_after

            # 4. Record new request timestamp
            cursor.execute(
                "INSERT INTO request_rate_limits (key, timestamp) VALUES (?, ?)",
                (key, now)
            )

        return False, 0

    except Exception as exc:
        logger.error("Rate limiter database error for key='%s': %s. Failing open.", key, exc)
        # Fail open on unexpected database errors to prevent locking out legitimate users
        return False, 0
    finally:
        if db_path is not None and conn is not None:
            conn.close()


def prune_old_rate_limits(
    db_path: Optional[str] = None,
    max_age_seconds: int = 86400
) -> int:
    """
    Prunes stale rate-limiting records across all keys to prevent unbounded table growth.
    Default max_age is 24 hours (86,400 seconds).
    Returns the number of deleted records.
    """
    cutoff = time.time() - max_age_seconds
    conn = None
    try:
        conn = get_db(db_path)
        with conn:
            cursor = conn.cursor()
            cursor.execute(
                "DELETE FROM request_rate_limits WHERE timestamp < ?",
                (cutoff,)
            )
            deleted = cursor.rowcount
        return max(0, deleted)
    except Exception as exc:
        logger.error("Failed to prune stale rate limits: %s", exc)
        return 0
    finally:
        if db_path is not None and conn is not None:
            conn.close()


def check_rate_limit(
    action: str,
    max_requests: int,
    window_seconds: int,
    identifier: Optional[str] = None,
    db_path: Optional[str] = None
) -> Tuple[bool, int]:
    """
    Convenience helper to check rate limits for a specific action.
    If identifier is omitted, automatically resolves key using current_user ID or client IP.
    """
    # Check if rate limiting is globally disabled
    if current_app:
        if not current_app.config.get("RATELIMIT_ENABLED", True):
            return False, 0

    if identifier:
        key = f"{action}:{identifier}"
    elif current_user and current_user.is_authenticated:
        key = f"{action}:user:{current_user.id}"
    else:
        key = f"{action}:ip:{get_client_ip()}"

    resolved_db_path = db_path
    if resolved_db_path is None and current_app:
        resolved_db_path = current_app.config.get("DATABASE_PATH")

    return is_rate_limited(key, max_requests, window_seconds, db_path=resolved_db_path)


def rate_limit_response(retry_after: int, message: Optional[str] = None, template: Optional[str] = None, **template_kwargs):
    """
    Constructs a compliant HTTP 429 response with Retry-After header.
    Returns JSON for API/AJAX requests or renders template/redirect for browser requests.
    """
    msg = message or f"Too many requests. Please wait {retry_after} seconds before trying again."
    is_json = (
        request.is_json
        or request.path.startswith("/api/")
        or request.path in ("/explain-page", "/save-key", "/csrf-token")
        or request.headers.get("X-Requested-With") == "XMLHttpRequest"
        or "application/json" in request.headers.get("Accept", "")
    )

    if is_json:
        resp = jsonify({
            "success": False,
            "error": msg,
            "retry_after": retry_after
        })
        resp.status_code = 429
        resp.headers["Retry-After"] = str(retry_after)
        return resp

    flash(msg, "error")
    from flask import make_response
    if template:
        try:
            rendered = render_template(template, **template_kwargs)
            resp = make_response(rendered, 429)
        except Exception:
            resp = make_response(f"<html><body><h1>429 Too Many Requests</h1><p>{msg}</p></body></html>", 429)
    else:
        try:
            rendered = render_template("index.html", **template_kwargs)
            resp = make_response(rendered, 429)
        except Exception:
            resp = make_response(f"<html><body><h1>429 Too Many Requests</h1><p>{msg}</p></body></html>", 429)

    resp.headers["Retry-After"] = str(retry_after)
    return resp

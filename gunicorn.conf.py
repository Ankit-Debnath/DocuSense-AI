"""
DocuSense-AI — Production Gunicorn Configuration (Linux / Render Deployment)

Designed for production deployments behind a reverse proxy (e.g. Render, Nginx, or Cloudflare).
Features:
  - Dynamic port binding via $PORT (required for Render, Cloud Run, Heroku).
  - Bounded concurrency with hybrid worker/thread model (gthread) optimized for IO-bound LLM API calls.
  - Safe defaults for Render Free tier (1 worker, 2 threads) to prevent out-of-memory (512MB RAM limit).
  - Configurable via WEB_CONCURRENCY, GUNICORN_WORKERS, and GUNICORN_THREADS.
  - Safe worker timeouts (120s) accommodating large PDF extraction and AI generation workloads.
  - Graceful worker termination (30s) allowing active transactions to flush.
  - preload_app = False to guarantee independent SQLite database handles across workers.
  - Worker recycling (max_requests) preventing memory fragmentation from heavy PDF parsing.
"""

import multiprocessing
import os

# Server socket binding
# Supports dynamic PORT environment variable (standard in Render, Heroku, Cloud Run, Railway)
port = os.environ.get("PORT", "8000")
bind = os.environ.get("GUNICORN_BIND", f"0.0.0.0:{port}")

# Worker process and thread architecture
# Uses 'gthread' (threaded workers) to handle slow clients, large file uploads, and external LLM API latency efficiently
worker_class = os.environ.get("GUNICORN_WORKER_CLASS", "gthread")

# Concurrency tuning:
# On Render Free tier (512MB RAM), default to 1 worker and 2 threads to prevent out-of-memory errors.
# Allows explicit override via WEB_CONCURRENCY / GUNICORN_WORKERS and GUNICORN_THREADS.
is_render = os.environ.get("RENDER", "").strip().lower() in ("true", "1")
default_workers = 1 if is_render else min(4, max(1, multiprocessing.cpu_count()))

workers = int(os.environ.get("WEB_CONCURRENCY", os.environ.get("GUNICORN_WORKERS", default_workers)))
threads = int(os.environ.get("GUNICORN_THREADS", "2"))

# Worker lifecycle and timeouts
# 120s timeout ensures large documents (e.g. 100 pages) can extract and summarize without premature worker kill
timeout = int(os.environ.get("GUNICORN_TIMEOUT", "120"))
graceful_timeout = int(os.environ.get("GUNICORN_GRACEFUL_TIMEOUT", "30"))
keepalive = int(os.environ.get("GUNICORN_KEEPALIVE", "5"))

# Worker recycling
# Periodically restarts workers after handling a fixed number of requests to prevent memory fragmentation
max_requests = int(os.environ.get("GUNICORN_MAX_REQUESTS", "1000"))
max_requests_jitter = int(os.environ.get("GUNICORN_MAX_REQUESTS_JITTER", "50"))

# CRITICAL FOR SQLITE ARCHITECTURE:
# preload_app must remain False so each worker process initializes its own clean SQLite connection pool
# and file descriptors upon forking, preventing SQLite database locked errors and file descriptor corruption.
preload_app = False

# Logging
accesslog = os.environ.get("GUNICORN_ACCESS_LOG", "-")  # stdout
errorlog = os.environ.get("GUNICORN_ERROR_LOG", "-")    # stderr
loglevel = os.environ.get("GUNICORN_LOG_LEVEL", "info")

# Process naming
proc_name = "docusense_ai"

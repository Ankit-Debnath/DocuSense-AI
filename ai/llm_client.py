"""
Gemini Client Module
Initializes the official google-genai client using configured environment variables.
Configures HTTP timeouts and avoids indefinite hangs.
Never hardcodes, logs, or exposes API keys.
"""

import logging
import os
from typing import Optional
from flask import current_app

logger = logging.getLogger("pdf_analyzer.llm_client")

try:
    from google import genai
except ImportError:
    genai = None  # Handled gracefully if SDK is still installing

# Default model offering lowest latency (~1-3s) for document summarization & QA
DEFAULT_FAST_MODEL = "gemini-3.5-flash-lite"
DEFAULT_EMBEDDING_MODEL = "gemini-embedding-001"
DEFAULT_TIMEOUT_SECONDS = 30


def _is_valid_key_value(val: Optional[str]) -> bool:
    """
    Checks if a string is a non-empty, non-placeholder API key.
    """
    if not val or not val.strip():
        return False
    clean = val.strip().strip("'\"")
    if clean.lower() in ("your_gemini_api_key_here", "your_key", "your_api_key_here", "your_api_key", "none", "null"):
        return False
    return True


def _get_from_env_file(key: str) -> Optional[str]:
    """
    Reads a single setting from the project's local .env file as a development fallback.
    Only called when the setting is not present in current_app.config or os.environ.
    Does not mutate os.environ.
    """
    env_path = os.path.join(os.path.abspath(os.path.dirname(os.path.dirname(__file__))), ".env")
    if not os.path.exists(env_path) or not os.path.isfile(env_path):
        return None
    try:
        with open(env_path, "r", encoding="utf-8") as f:
            for line in f:
                stripped = line.strip()
                if stripped.startswith(f"{key}="):
                    _, _, val = stripped.partition("=")
                    clean = val.strip().strip("'\"")
                    if clean:
                        return clean
    except Exception:
        pass
    return None


def get_api_key() -> Optional[str]:
    """
    Retrieves the Gemini API key following strict configuration precedence:
    1. Flask current_app.config["GEMINI_API_KEY"]
    2. os.environ["GEMINI_API_KEY"]
    3. .env file fallback (development only)
    4. None (if unset or placeholder)
    """
    # 1. Check Flask current_app config
    try:
        if current_app:
            key = current_app.config.get("GEMINI_API_KEY")
            if _is_valid_key_value(key):
                return str(key).strip().strip("'\"")
    except (RuntimeError, AttributeError):
        pass

    # 2. Check active os.environ
    key = os.environ.get("GEMINI_API_KEY")
    if _is_valid_key_value(key):
        return key.strip().strip("'\"")

    # 3. Check .env file fallback
    key = _get_from_env_file("GEMINI_API_KEY")
    if _is_valid_key_value(key):
        return key.strip().strip("'\"")

    return None


def get_model_name() -> str:
    """
    Retrieves the configured Gemini model name following strict configuration precedence:
    1. Flask current_app.config["GEMINI_MODEL"]
    2. os.environ["GEMINI_MODEL"]
    3. .env file fallback
    4. DEFAULT_FAST_MODEL ("gemini-3.5-flash-lite")
    """
    # 1. Check Flask current_app config
    try:
        if current_app:
            model = current_app.config.get("GEMINI_MODEL")
            if model and str(model).strip():
                return str(model).strip().strip("'\"")
    except (RuntimeError, AttributeError):
        pass

    # 2. Check active os.environ
    model = os.environ.get("GEMINI_MODEL")
    if model and model.strip():
        return model.strip().strip("'\"")

    # 3. Check .env file fallback
    model = _get_from_env_file("GEMINI_MODEL")
    if model and model.strip():
        return model.strip().strip("'\"")

    return DEFAULT_FAST_MODEL


def get_embedding_model_name() -> str:
    """
    Retrieves the configured Gemini embedding model name following strict configuration precedence:
    1. Flask current_app.config["EMBEDDING_MODEL"]
    2. os.environ["EMBEDDING_MODEL"]
    3. .env file fallback
    4. DEFAULT_EMBEDDING_MODEL ("gemini-embedding-001")
    """
    # 1. Check Flask current_app config
    try:
        if current_app:
            model = current_app.config.get("EMBEDDING_MODEL")
            if model and str(model).strip():
                return str(model).strip().strip("'\"")
    except (RuntimeError, AttributeError):
        pass

    # 2. Check active os.environ
    model = os.environ.get("EMBEDDING_MODEL")
    if model and model.strip():
        return model.strip().strip("'\"")

    # 3. Check .env file fallback
    model = _get_from_env_file("EMBEDDING_MODEL")
    if model and model.strip():
        return model.strip().strip("'\"")

    return DEFAULT_EMBEDDING_MODEL


def get_timeout_seconds() -> int:
    """
    Retrieves the configured client timeout in seconds following strict configuration precedence:
    1. Flask current_app.config["GEMINI_TIMEOUT_SECONDS"]
    2. os.environ["GEMINI_TIMEOUT_SECONDS"]
    3. .env file fallback
    4. DEFAULT_TIMEOUT_SECONDS (30)
    """
    # 1. Check Flask current_app config
    try:
        if current_app:
            val = current_app.config.get("GEMINI_TIMEOUT_SECONDS")
            if val is not None and str(val).strip().isdigit():
                return int(str(val).strip())
    except (RuntimeError, AttributeError):
        pass

    # 2. Check active os.environ
    val = os.environ.get("GEMINI_TIMEOUT_SECONDS")
    if val and val.strip().isdigit():
        return int(val.strip())

    # 3. Check .env file fallback
    val = _get_from_env_file("GEMINI_TIMEOUT_SECONDS")
    if val and val.strip().isdigit():
        return int(val.strip())

    return DEFAULT_TIMEOUT_SECONDS


def save_api_key(api_key: str) -> bool:
    """
    Saves the provided API key to the local .env file and active environment.
    Never exposes or logs the key.
    Refuses execution in production mode to prevent credential tampering.
    """
    try:
        from config import is_production_mode
        if is_production_mode(current_app.config if current_app else None):
            logger.warning("save_api_key called in production mode. File modification is forbidden.")
            return False
    except (ImportError, RuntimeError):
        pass

    clean_key = (api_key or "").strip()
    if not clean_key:
        return False

    env_path = os.path.join(os.path.abspath(os.path.dirname(os.path.dirname(__file__))), ".env")
    lines = []
    found = False
    try:
        if os.path.exists(env_path):
            with open(env_path, "r", encoding="utf-8") as f:
                lines = f.readlines()

        new_lines = []
        for line in lines:
            if line.strip().startswith("GEMINI_API_KEY="):
                new_lines.append(f"GEMINI_API_KEY={clean_key}\n")
                found = True
            else:
                new_lines.append(line)

        if not found:
            new_lines.append(f"\nGEMINI_API_KEY={clean_key}\n")

        with open(env_path, "w", encoding="utf-8") as f:
            f.writelines(new_lines)

        os.environ["GEMINI_API_KEY"] = clean_key
        try:
            if current_app:
                current_app.config["GEMINI_API_KEY"] = clean_key
        except RuntimeError:
            pass

        return True
    except (OSError, IOError) as exc:
        logger.warning("Failed to persist API key to .env: %s", exc)
        return False


def create_gemini_client(api_key: Optional[str] = None, timeout_seconds: Optional[int] = None):
    """
    Creates and returns an official Google GenAI Client instance configured with a bounded HTTP timeout.

    Args:
        api_key: Optional API key override.
        timeout_seconds: Timeout in seconds for API calls (default 30s).

    Raises:
        ValueError: If the API key is not configured.
        RuntimeError: If the google-genai package is not installed.
    """
    if genai is None:
        raise RuntimeError("The 'google-genai' package is not installed. Please install dependencies.")

    resolved_key = api_key or get_api_key()
    if not resolved_key:
        raise ValueError("Gemini API key is not configured. Please set GEMINI_API_KEY in your .env file.")

    timeout = timeout_seconds if timeout_seconds is not None else get_timeout_seconds()
    # google-genai HttpOptions.timeout is in milliseconds
    timeout_ms = int(timeout * 1000)

    try:
        return genai.Client(
            api_key=resolved_key,
            http_options={
                "timeout": timeout_ms,
                "retry_options": {"attempts": 1},
            },
        )
    except TypeError:
        # Fallback for environments or mocks not supporting http_options kwarg
        return genai.Client(api_key=resolved_key)

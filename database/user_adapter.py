"""
User Adapter for Flask-Login Integration.
Wraps SQLite database user rows into a Flask-Login compatible User object.
Provides attribute and dictionary-like access for seamless backward compatibility.
"""

from typing import Any, Optional, Dict
import sqlite3
from flask_login import UserMixin


class User(UserMixin):
    """
    User representation compatible with Flask-Login and existing SQLite schema.
    Provides attribute access (user.id, user.email, etc.) and dictionary-like access
    (user['id'], user['email']) for compatibility with existing model helpers.
    """

    def __init__(
        self,
        id: int,
        email: str,
        password_hash: Optional[str] = None,
        is_verified: bool = False,
        is_active: bool = True,
        is_admin: bool = False,
        auth_provider: str = "local",
        google_id: Optional[str] = None,
        session_version: int = 1,
        created_at: Optional[str] = None,
        updated_at: Optional[str] = None,
    ):
        self.id = int(id)
        self.email = str(email)
        self.password_hash = password_hash
        self._is_verified = bool(is_verified)
        self._is_active = bool(is_active)
        self.is_admin = bool(is_admin)
        self.auth_provider = str(auth_provider) if auth_provider else "local"
        self.google_id = google_id
        self.session_version = int(session_version) if session_version is not None else 1
        self.created_at = created_at
        self.updated_at = updated_at

    @property
    def is_active(self) -> bool:
        """Returns True if the user account is active."""
        return self._is_active

    @property
    def is_verified(self) -> bool:
        """Returns True if the user has verified their email address."""
        return self._is_verified

    @property
    def is_authenticated(self) -> bool:
        """Returns True for registered users (False for AnonymousUser)."""
        return True

    @property
    def is_anonymous(self) -> bool:
        """Returns False for registered users."""
        return False

    def get_id(self) -> str:
        """Returns the primary key string identifier for Flask-Login session storage."""
        return str(self.id)

    def __getitem__(self, key: str) -> Any:
        """Supports dictionary-like indexing for compatibility with sqlite3.Row consumers."""
        if hasattr(self, key):
            return getattr(self, key)
        raise KeyError(key)

    def get(self, key: str, default: Any = None) -> Any:
        """Supports dictionary-like .get() lookup."""
        return getattr(self, key, default)

    def keys(self):
        """Supports dictionary keys iteration."""
        return [
            "id", "email", "password_hash", "is_verified", "is_active",
            "is_admin", "auth_provider", "google_id", "session_version", "created_at", "updated_at"
        ]

    @classmethod
    def from_row(cls, row: Any) -> Optional["User"]:
        """
        Factory method to construct a User object from a sqlite3.Row or dict.
        Returns None if row is None.
        """
        if row is None:
            return None

        def _val(k: str, default: Any = None):
            try:
                return row[k]
            except (KeyError, IndexError, TypeError):
                if isinstance(row, dict):
                    return row.get(k, default)
                return getattr(row, k, default)

        return cls(
            id=_val("id"),
            email=_val("email"),
            password_hash=_val("password_hash"),
            is_verified=_val("is_verified", False),
            is_active=_val("is_active", True),
            is_admin=_val("is_admin", False),
            auth_provider=_val("auth_provider", "local"),
            google_id=_val("google_id"),
            session_version=_val("session_version", 1),
            created_at=_val("created_at"),
            updated_at=_val("updated_at"),
        )

    def __repr__(self) -> str:
        return f"<User id={self.id} email={self.email!r} active={self.is_active} verified={self.is_verified}>"

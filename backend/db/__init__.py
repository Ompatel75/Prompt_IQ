"""Unified backend database package (auth + documents/segments)."""

from .engine import (
    DEFAULT_DB_URL,
    DEFAULT_SQLITE_PATH,
    get_engine,
    get_session,
    init_db,
    resolve_db_url,
    resolve_sqlite_path,
)
from .models import (
    Base,
    Document,
    LoginAttempt,
    RefreshToken,
    RevokedAccessToken,
    SegmentRecord,
    User,
)
from .repository import load_document, save_processed_document

__all__ = [
    "Base",
    "DEFAULT_DB_URL",
    "DEFAULT_SQLITE_PATH",
    "Document",
    "LoginAttempt",
    "RefreshToken",
    "RevokedAccessToken",
    "SegmentRecord",
    "User",
    "get_engine",
    "get_session",
    "init_db",
    "load_document",
    "resolve_db_url",
    "resolve_sqlite_path",
    "save_processed_document",
]

"""Secure SQLite-backed JWT authentication package."""

from backend.auth.config import AuthSettings, get_auth_settings
from backend.auth.database import init_auth_db
from backend.auth.dependencies import (
    AuthenticatedContext,
    get_auth_context,
    get_current_user,
    get_optional_current_user,
)
from backend.auth.router import router

__all__ = [
    "AuthSettings",
    "AuthenticatedContext",
    "get_auth_context",
    "get_auth_settings",
    "get_current_user",
    "get_optional_current_user",
    "init_auth_db",
    "router",
]

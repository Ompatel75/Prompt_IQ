"""Authentication configuration loaded from environment variables."""

from __future__ import annotations

import logging
import os
import secrets
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

_DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "app.db"
_MIN_SECRET_LENGTH = 32


@dataclass(frozen=True)
class AuthSettings:
    """Centralized security settings for authentication and SQLite storage."""

    jwt_secret_key: str
    jwt_algorithm: str
    jwt_issuer: str
    access_token_expire_minutes: int
    refresh_token_expire_days: int
    sqlite_db_path: Path
    bcrypt_rounds: int
    max_failed_login_attempts: int
    account_lockout_minutes: int
    ip_rate_limit_max_attempts: int
    ip_rate_limit_window_minutes: int


_cached_settings: AuthSettings | None = None


def _resolve_secret_key() -> str:
    """Load JWT_SECRET_KEY from env, or generate a strong ephemeral key for local dev."""
    raw = os.getenv("JWT_SECRET_KEY", "").strip()
    if raw:
        if len(raw) < _MIN_SECRET_LENGTH:
            raise ValueError(
                f"JWT_SECRET_KEY must be at least {_MIN_SECRET_LENGTH} characters long."
            )
        return raw

    logger.warning(
        "JWT_SECRET_KEY is not set; generating an ephemeral random key for this process. "
        "Set JWT_SECRET_KEY in your .env file for persistent sessions across restarts."
    )
    return secrets.token_urlsafe(48)


def get_auth_settings() -> AuthSettings:
    """Return cached authentication settings."""
    global _cached_settings
    if _cached_settings is None:
        db_env = os.getenv("AUTH_DB_PATH", "").strip()
        if db_env:
            db_path = Path(db_env)
        else:
            url_env = os.getenv("DATABASE_URL", "").strip()
            if url_env.startswith("sqlite:///"):
                db_path = Path(url_env[len("sqlite:///") :])
            else:
                db_path = _DEFAULT_DB_PATH

        _cached_settings = AuthSettings(
            jwt_secret_key=_resolve_secret_key(),
            jwt_algorithm="HS256",
            jwt_issuer=os.getenv("JWT_ISSUER", "prompt-compandor-api"),
            access_token_expire_minutes=int(os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "30")),
            refresh_token_expire_days=int(os.getenv("REFRESH_TOKEN_EXPIRE_DAYS", "7")),
            sqlite_db_path=db_path,
            bcrypt_rounds=max(10, int(os.getenv("BCRYPT_ROUNDS", "12"))),
            max_failed_login_attempts=max(3, int(os.getenv("MAX_FAILED_LOGIN_ATTEMPTS", "5"))),
            account_lockout_minutes=max(1, int(os.getenv("ACCOUNT_LOCKOUT_MINUTES", "15"))),
            ip_rate_limit_max_attempts=max(5, int(os.getenv("IP_RATE_LIMIT_MAX_ATTEMPTS", "20"))),
            ip_rate_limit_window_minutes=max(1, int(os.getenv("IP_RATE_LIMIT_WINDOW_MINUTES", "15"))),
        )
    return _cached_settings


def reset_auth_settings_cache() -> None:
    """Reset cached settings (primarily useful for tests)."""
    global _cached_settings
    _cached_settings = None

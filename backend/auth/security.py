"""Password hashing, password policy, and JWT creation/verification helpers."""

from __future__ import annotations

import hashlib
import hmac
import re
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Literal

import bcrypt
import jwt

from backend.auth.config import get_auth_settings

TokenKind = Literal["access", "refresh"]

_MAX_BCRYPT_BYTES = 72
_UPPER_RE = re.compile(r"[A-Z]")
_LOWER_RE = re.compile(r"[a-z]")
_DIGIT_RE = re.compile(r"\d")
_SPECIAL_RE = re.compile(r"[^A-Za-z0-9\s]")

# Precomputed dummy hash used on unknown-email logins to reduce timing side channels.
_DUMMY_PASSWORD_HASH: str = bcrypt.hashpw(
    b"TimingDefense!Placeholder#2026",
    bcrypt.gensalt(rounds=12),
).decode("utf-8")


class InvalidTokenError(ValueError):
    """Raised when a JWT fails signature, claim, expiration, or type validation."""


def utc_now() -> datetime:
    """Return timezone-aware current UTC time."""
    return datetime.now(timezone.utc)


def utc_iso(dt: datetime | None = None) -> str:
    """Format a UTC datetime as an ISO-8601 string."""
    return (dt or utc_now()).astimezone(timezone.utc).isoformat()


def parse_iso(value: str) -> datetime:
    """Parse an ISO-8601 string into a timezone-aware UTC datetime."""
    dt = datetime.fromisoformat(value)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def validate_password_strength(password: str) -> None:
    """
    Enforce a baseline strong password policy.

    Requirements:
    - 8 to 72 UTF-8 bytes (bcrypt's hard input limit; prevents silent truncation)
    - At least one uppercase letter, lowercase letter, digit, and special character
    """
    if len(password) < 8:
        raise ValueError("Password must be at least 8 characters long.")
    if len(password.encode("utf-8")) > _MAX_BCRYPT_BYTES:
        raise ValueError("Password must not exceed 72 UTF-8 bytes.")
    if not _UPPER_RE.search(password):
        raise ValueError("Password must include at least one uppercase letter.")
    if not _LOWER_RE.search(password):
        raise ValueError("Password must include at least one lowercase letter.")
    if not _DIGIT_RE.search(password):
        raise ValueError("Password must include at least one digit.")
    if not _SPECIAL_RE.search(password):
        raise ValueError("Password must include at least one special character.")


def hash_password(password: str) -> str:
    """Hash a password with bcrypt using the configured cost factor."""
    password_bytes = password.encode("utf-8")
    if len(password_bytes) > _MAX_BCRYPT_BYTES:
        raise ValueError("Password must not exceed 72 UTF-8 bytes.")
    rounds = get_auth_settings().bcrypt_rounds
    salt = bcrypt.gensalt(rounds=rounds)
    return bcrypt.hashpw(password_bytes, salt).decode("utf-8")


def verify_password(plain_password: str, password_hash: str) -> bool:
    """Verify a plaintext password against a bcrypt hash safely."""
    password_bytes = plain_password.encode("utf-8")
    if len(password_bytes) > _MAX_BCRYPT_BYTES:
        return False
    try:
        return bcrypt.checkpw(password_bytes, password_hash.encode("utf-8"))
    except ValueError:
        return False


def dummy_verify_password(plain_password: str) -> None:
    """Perform a dummy bcrypt verification to keep response timing uniform."""
    verify_password(plain_password, _DUMMY_PASSWORD_HASH)


def hash_token_digest(token: str) -> str:
    """Hash an opaque or JWT refresh token with SHA-256 before storing in SQLite."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def constant_time_equals(a: str, b: str) -> bool:
    """Compare two secret strings in constant time."""
    return hmac.compare_digest(a.encode("utf-8"), b.encode("utf-8"))


def create_jwt_token(
    *,
    user_id: int,
    email: str,
    token_version: int,
    token_type: TokenKind,
) -> tuple[str, str, datetime]:
    """
    Create a signed JWT (`access` or `refresh`).

    Returns:
        (encoded_token, jti, expires_at_utc)
    """
    settings = get_auth_settings()
    now = utc_now()
    if token_type == "access":
        expires_at = now + timedelta(minutes=settings.access_token_expire_minutes)
    else:
        expires_at = now + timedelta(days=settings.refresh_token_expire_days)

    jti = str(uuid.uuid4())
    payload: Dict[str, Any] = {
        "sub": str(user_id),
        "email": email,
        "type": token_type,
        "ver": int(token_version),
        "jti": jti,
        "iss": settings.jwt_issuer,
        "iat": int(now.timestamp()),
        "nbf": int(now.timestamp()),
        "exp": int(expires_at.timestamp()),
    }
    encoded = jwt.encode(
        payload,
        settings.jwt_secret_key,
        algorithm=settings.jwt_algorithm,
    )
    return encoded, jti, expires_at


def decode_jwt_token(token: str, expected_type: TokenKind) -> Dict[str, Any]:
    """
    Strictly decode and validate a JWT against algorithm, issuer, expiration, and type.

    Raises:
        InvalidTokenError: For any invalid, expired, malformed, or wrong-type token.
    """
    settings = get_auth_settings()
    try:
        payload = jwt.decode(
            token,
            settings.jwt_secret_key,
            algorithms=[settings.jwt_algorithm],
            issuer=settings.jwt_issuer,
            options={"require": ["sub", "type", "ver", "jti", "iss", "iat", "exp"]},
        )
    except jwt.PyJWTError as exc:
        raise InvalidTokenError(f"Invalid or expired token: {exc}") from exc

    if payload.get("type") != expected_type:
        raise InvalidTokenError(
            f"Invalid token type: expected '{expected_type}'."
        )

    try:
        int(payload["sub"])
        int(payload["ver"])
    except (TypeError, ValueError) as exc:
        raise InvalidTokenError("Malformed token subject or version claim.") from exc

    return payload

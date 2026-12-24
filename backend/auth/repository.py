"""Parameterized SQLite repository for users, sessions, revocations, and lockouts."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Optional

from backend.auth.config import get_auth_settings
from backend.auth.database import get_db_connection
from backend.auth.security import hash_token_digest, parse_iso, utc_iso, utc_now


@dataclass(frozen=True)
class UserRecord:
    """Internal user record including security fields (never return directly in API)."""

    id: int
    email: str
    username: str
    password_hash: str
    is_active: bool
    token_version: int
    failed_login_attempts: int
    locked_until: Optional[str]
    created_at: str
    updated_at: str
    last_login_at: Optional[str]


class DuplicateUserError(ValueError):
    """Raised when registering with an already-taken email or username."""


def _row_to_user(row: sqlite3.Row) -> UserRecord:
    return UserRecord(
        id=int(row["id"]),
        email=str(row["email"]),
        username=str(row["username"]),
        password_hash=str(row["password_hash"]),
        is_active=bool(row["is_active"]),
        token_version=int(row["token_version"]),
        failed_login_attempts=int(row["failed_login_attempts"]),
        locked_until=row["locked_until"],
        created_at=str(row["created_at"]),
        updated_at=str(row["updated_at"]),
        last_login_at=row["last_login_at"],
    )


def create_user(email: str, username: str, password_hash: str) -> UserRecord:
    """Insert a new user record; raises DuplicateUserError on email/username collision."""
    now = utc_iso()
    with get_db_connection() as conn:
        try:
            conn.execute("BEGIN IMMEDIATE;")
            cursor = conn.execute(
                """
                INSERT INTO users (email, username, password_hash, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (email.strip().lower(), username.strip(), password_hash, now, now),
            )
            user_id = int(cursor.lastrowid)
            row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
            conn.execute("COMMIT;")
        except sqlite3.IntegrityError as exc:
            conn.execute("ROLLBACK;")
            raise DuplicateUserError("An account with this email or username already exists.") from exc
        except Exception:
            conn.execute("ROLLBACK;")
            raise
    assert row is not None
    return _row_to_user(row)


def get_user_by_email(email: str) -> Optional[UserRecord]:
    """Fetch a user by email (case-insensitive)."""
    with get_db_connection() as conn:
        row = conn.execute(
            "SELECT * FROM users WHERE email = ?",
            (email.strip().lower(),),
        ).fetchone()
    return _row_to_user(row) if row is not None else None


def get_user_by_id(user_id: int) -> Optional[UserRecord]:
    """Fetch a user by primary key."""
    with get_db_connection() as conn:
        row = conn.execute(
            "SELECT * FROM users WHERE id = ?",
            (int(user_id),),
        ).fetchone()
    return _row_to_user(row) if row is not None else None


def is_account_locked(user: UserRecord) -> bool:
    """Return True if the user's temporary brute-force lockout is still active."""
    if not user.locked_until:
        return False
    return parse_iso(user.locked_until) > utc_now()


def is_ip_rate_limited(ip_address: str) -> bool:
    """Check whether too many failed login attempts originated from `ip_address`."""
    settings = get_auth_settings()
    cutoff = utc_iso(utc_now() - timedelta(minutes=settings.ip_rate_limit_window_minutes))
    with get_db_connection() as conn:
        row = conn.execute(
            """
            SELECT COUNT(*) AS cnt
            FROM login_attempts
            WHERE ip_address = ? AND succeeded = 0 AND attempted_at >= ?
            """,
            (ip_address, cutoff),
        ).fetchone()
    return int(row["cnt"]) >= settings.ip_rate_limit_max_attempts if row else False


def record_login_attempt(ip_address: str, email: str, succeeded: bool) -> None:
    """Log a login attempt and prune stale entries."""
    now_dt = utc_now()
    now_iso = utc_iso(now_dt)
    prune_cutoff = utc_iso(now_dt - timedelta(days=1))
    with get_db_connection() as conn:
        conn.execute(
            """
            INSERT INTO login_attempts (ip_address, email, succeeded, attempted_at)
            VALUES (?, ?, ?, ?)
            """,
            (ip_address, email.strip().lower(), 1 if succeeded else 0, now_iso),
        )
        conn.execute(
            "DELETE FROM login_attempts WHERE attempted_at < ?",
            (prune_cutoff,),
        )


def register_failed_login(user_id: int) -> None:
    """Increment failed login counter and lock account if threshold is reached."""
    settings = get_auth_settings()
    now_dt = utc_now()
    now_iso = utc_iso(now_dt)
    with get_db_connection() as conn:
        conn.execute("BEGIN IMMEDIATE;")
        try:
            row = conn.execute(
                "SELECT failed_login_attempts FROM users WHERE id = ?",
                (user_id,),
            ).fetchone()
            if row is not None:
                attempts = int(row["failed_login_attempts"]) + 1
                locked_until: Optional[str] = None
                if attempts >= settings.max_failed_login_attempts:
                    locked_until = utc_iso(
                        now_dt + timedelta(minutes=settings.account_lockout_minutes)
                    )
                conn.execute(
                    """
                    UPDATE users
                    SET failed_login_attempts = ?, locked_until = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (attempts, locked_until, now_iso, user_id),
                )
            conn.execute("COMMIT;")
        except Exception:
            conn.execute("ROLLBACK;")
            raise


def register_successful_login(user_id: int) -> UserRecord:
    """Reset lockout counters and update last_login_at."""
    now_iso = utc_iso()
    with get_db_connection() as conn:
        conn.execute(
            """
            UPDATE users
            SET failed_login_attempts = 0, locked_until = NULL,
                last_login_at = ?, updated_at = ?
            WHERE id = ?
            """,
            (now_iso, now_iso, user_id),
        )
        row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
    assert row is not None
    return _row_to_user(row)


def store_refresh_token(
    user_id: int,
    jti: str,
    raw_token: str,
    expires_at: datetime,
) -> None:
    """Store a SHA-256 hash of a newly issued refresh token."""
    token_hash = hash_token_digest(raw_token)
    now_iso = utc_iso()
    with get_db_connection() as conn:
        conn.execute(
            """
            INSERT INTO refresh_tokens (user_id, jti, token_hash, expires_at, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (user_id, jti, token_hash, utc_iso(expires_at), now_iso),
        )
        # Opportunistically clean up expired tokens.
        conn.execute(
            "DELETE FROM refresh_tokens WHERE expires_at < ?",
            (now_iso,),
        )


def get_refresh_token_record(jti: str, raw_token: str) -> Optional[sqlite3.Row]:
    """Look up a refresh token record matching both `jti` and hashed token."""
    token_hash = hash_token_digest(raw_token)
    with get_db_connection() as conn:
        return conn.execute(
            "SELECT * FROM refresh_tokens WHERE jti = ? AND token_hash = ?",
            (jti, token_hash),
        ).fetchone()


def rotate_refresh_token(
    old_jti: str,
    old_raw_token: str,
    user_id: int,
    new_jti: str,
    new_raw_token: str,
    new_expires_at: datetime,
) -> None:
    """Atomically revoke the old refresh token and persist its replacement."""
    old_hash = hash_token_digest(old_raw_token)
    new_hash = hash_token_digest(new_raw_token)
    now_iso = utc_iso()
    with get_db_connection() as conn:
        conn.execute("BEGIN IMMEDIATE;")
        try:
            conn.execute(
                """
                UPDATE refresh_tokens
                SET revoked = 1, replaced_by_jti = ?
                WHERE jti = ? AND token_hash = ?
                """,
                (new_jti, old_jti, old_hash),
            )
            conn.execute(
                """
                INSERT INTO refresh_tokens (user_id, jti, token_hash, expires_at, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (user_id, new_jti, new_hash, utc_iso(new_expires_at), now_iso),
            )
            conn.execute("COMMIT;")
        except Exception:
            conn.execute("ROLLBACK;")
            raise


def revoke_refresh_token(raw_token: str, user_id: int) -> None:
    """Revoke a single refresh token if it belongs to `user_id`."""
    token_hash = hash_token_digest(raw_token)
    with get_db_connection() as conn:
        conn.execute(
            "UPDATE refresh_tokens SET revoked = 1 WHERE token_hash = ? AND user_id = ?",
            (token_hash, user_id),
        )


def revoke_all_user_sessions(user_id: int) -> None:
    """Revoke all refresh tokens and bump token_version to invalidate all access tokens."""
    now_iso = utc_iso()
    with get_db_connection() as conn:
        conn.execute("BEGIN IMMEDIATE;")
        try:
            conn.execute(
                "UPDATE refresh_tokens SET revoked = 1 WHERE user_id = ?",
                (user_id,),
            )
            conn.execute(
                """
                UPDATE users
                SET token_version = token_version + 1, updated_at = ?
                WHERE id = ?
                """,
                (now_iso, user_id),
            )
            conn.execute("COMMIT;")
        except Exception:
            conn.execute("ROLLBACK;")
            raise


def update_password_and_revoke_sessions(user_id: int, new_password_hash: str) -> None:
    """Update password hash, revoke all refresh tokens, and invalidate all access tokens."""
    now_iso = utc_iso()
    with get_db_connection() as conn:
        conn.execute("BEGIN IMMEDIATE;")
        try:
            conn.execute(
                """
                UPDATE users
                SET password_hash = ?,
                    token_version = token_version + 1,
                    failed_login_attempts = 0,
                    locked_until = NULL,
                    updated_at = ?
                WHERE id = ?
                """,
                (new_password_hash, now_iso, user_id),
            )
            conn.execute(
                "UPDATE refresh_tokens SET revoked = 1 WHERE user_id = ?",
                (user_id,),
            )
            conn.execute("COMMIT;")
        except Exception:
            conn.execute("ROLLBACK;")
            raise


def revoke_access_token(jti: str, expires_at: datetime) -> None:
    """Add an access token JTI to the SQLite revocation blacklist until it expires."""
    now_iso = utc_iso()
    with get_db_connection() as conn:
        conn.execute(
            """
            INSERT OR IGNORE INTO revoked_access_tokens (jti, expires_at, revoked_at)
            VALUES (?, ?, ?)
            """,
            (jti, utc_iso(expires_at), now_iso),
        )
        conn.execute(
            "DELETE FROM revoked_access_tokens WHERE expires_at < ?",
            (now_iso,),
        )


def is_access_token_revoked(jti: str) -> bool:
    """Return True if an access token JTI has been explicitly revoked."""
    with get_db_connection() as conn:
        row = conn.execute(
            "SELECT 1 FROM revoked_access_tokens WHERE jti = ?",
            (jti,),
        ).fetchone()
    return row is not None

"""FastAPI authentication dependencies for protecting endpoints."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from backend.auth.repository import UserRecord, get_user_by_id, is_access_token_revoked
from backend.auth.security import InvalidTokenError, decode_jwt_token

_bearer_scheme = HTTPBearer(auto_error=False)


@dataclass(frozen=True)
class AuthenticatedContext:
    """Authenticated user paired with the validated access token metadata."""

    user: UserRecord
    jti: str
    expires_at: datetime


def _unauthorized(detail: str) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail=detail,
        headers={"WWW-Authenticate": "Bearer"},
    )


def get_auth_context(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(_bearer_scheme),
) -> AuthenticatedContext:
    """Validate Bearer access token, check revocation and token_version, return user context."""
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise _unauthorized("Authentication credentials were not provided.")

    token = credentials.credentials
    try:
        payload = decode_jwt_token(token, expected_type="access")
    except InvalidTokenError as exc:
        raise _unauthorized(str(exc)) from exc

    jti = str(payload["jti"])
    if is_access_token_revoked(jti):
        raise _unauthorized("Access token has been revoked.")

    user_id = int(payload["sub"])
    user = get_user_by_id(user_id)
    if user is None or not user.is_active:
        raise _unauthorized("User account is inactive or does not exist.")

    # Reject tokens issued before logout-all or password change.
    if int(payload["ver"]) != user.token_version:
        raise _unauthorized("Session has been invalidated. Please log in again.")

    expires_at = datetime.fromtimestamp(int(payload["exp"]), tz=timezone.utc)
    return AuthenticatedContext(user=user, jti=jti, expires_at=expires_at)


def get_current_user(
    auth_ctx: AuthenticatedContext = Depends(get_auth_context),
) -> UserRecord:
    """Return the currently authenticated user record."""
    return auth_ctx.user


def get_optional_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(_bearer_scheme),
) -> Optional[UserRecord]:
    """Return the authenticated user if a valid Bearer token is provided, else None."""
    if credentials is None:
        return None
    try:
        return get_auth_context(credentials).user
    except HTTPException:
        return None

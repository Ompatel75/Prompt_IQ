"""FastAPI router for secure SQLite-backed JWT authentication."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, status

from backend.auth.config import get_auth_settings
from backend.auth.dependencies import (
    AuthenticatedContext,
    get_auth_context,
    get_current_user,
)
from backend.auth.repository import (
    DuplicateUserError,
    UserRecord,
    create_user,
    get_refresh_token_record,
    get_user_by_email,
    get_user_by_id,
    is_account_locked,
    is_ip_rate_limited,
    record_login_attempt,
    register_failed_login,
    register_successful_login,
    revoke_access_token,
    revoke_all_user_sessions,
    revoke_refresh_token,
    rotate_refresh_token,
    store_refresh_token,
    update_password_and_revoke_sessions,
)
from backend.auth.schemas import (
    ChangePasswordRequest,
    LoginRequest,
    LogoutRequest,
    MessageResponse,
    RefreshTokenRequest,
    RegisterRequest,
    TokenResponse,
    UserResponse,
)
from backend.auth.security import (
    InvalidTokenError,
    create_jwt_token,
    decode_jwt_token,
    dummy_verify_password,
    hash_password,
    parse_iso,
    utc_now,
    validate_password_strength,
    verify_password,
)

router = APIRouter(prefix="/auth", tags=["Auth"])


def _to_user_response(user: UserRecord) -> UserResponse:
    return UserResponse(
        id=user.id,
        email=user.email,
        username=user.username,
        is_active=user.is_active,
        created_at=user.created_at,
        last_login_at=user.last_login_at,
    )


def _issue_token_pair(user: UserRecord) -> TokenResponse:
    settings = get_auth_settings()
    access_token, _, _ = create_jwt_token(
        user_id=user.id,
        email=user.email,
        token_version=user.token_version,
        token_type="access",
    )
    refresh_token, refresh_jti, refresh_exp = create_jwt_token(
        user_id=user.id,
        email=user.email,
        token_version=user.token_version,
        token_type="refresh",
    )
    store_refresh_token(
        user_id=user.id,
        jti=refresh_jti,
        raw_token=refresh_token,
        expires_at=refresh_exp,
    )
    return TokenResponse(
        access_token=access_token,
        refresh_token=refresh_token,
        token_type="bearer",
        expires_in=settings.access_token_expire_minutes * 60,
        user=_to_user_response(user),
    )


def _client_ip(request: Request) -> str:
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


@router.post("/register", response_model=TokenResponse, status_code=status.HTTP_201_CREATED)
def register(payload: RegisterRequest) -> TokenResponse:
    """Register a new user account and return an initial access/refresh token pair."""
    try:
        validate_password_strength(payload.password)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    password_hash = hash_password(payload.password)
    try:
        user = create_user(
            email=payload.email,
            username=payload.username,
            password_hash=password_hash,
        )
    except DuplicateUserError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc

    return _issue_token_pair(user)


@router.post("/login", response_model=TokenResponse)
def login(payload: LoginRequest, request: Request) -> TokenResponse:
    """Authenticate with email + password using rate limiting, lockout, and timing defense."""
    ip = _client_ip(request)
    if is_ip_rate_limited(ip):
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Too many failed login attempts from this IP. Please try again later.",
        )

    user = get_user_by_email(payload.email)
    if user is None:
        dummy_verify_password(payload.password)
        record_login_attempt(ip, payload.email, succeeded=False)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if is_account_locked(user):
        record_login_attempt(ip, payload.email, succeeded=False)
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Account is temporarily locked due to repeated failed login attempts.",
        )

    if not user.is_active or not verify_password(payload.password, user.password_hash):
        register_failed_login(user.id)
        record_login_attempt(ip, payload.email, succeeded=False)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    updated_user = register_successful_login(user.id)
    record_login_attempt(ip, payload.email, succeeded=True)
    return _issue_token_pair(updated_user)


@router.post("/refresh", response_model=TokenResponse)
def refresh_tokens(payload: RefreshTokenRequest) -> TokenResponse:
    """
    Rotate a refresh token into a new access + refresh token pair.

    If a previously revoked refresh token is replayed, all sessions for that
    user are immediately revoked to contain potential token theft.
    """
    try:
        claims = decode_jwt_token(payload.refresh_token, expected_type="refresh")
    except InvalidTokenError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=str(exc),
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc

    old_jti = str(claims["jti"])
    user_id = int(claims["sub"])
    record = get_refresh_token_record(old_jti, payload.refresh_token)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Refresh token not recognized.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if int(record["revoked"]) == 1:
        # Refresh token reuse detected -> invalidate all active sessions.
        revoke_all_user_sessions(user_id)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Refresh token reuse detected. All sessions have been revoked.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if parse_iso(str(record["expires_at"])) <= utc_now():
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Refresh token has expired.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    user = get_user_by_id(user_id)
    if user is None or not user.is_active or int(claims["ver"]) != user.token_version:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Session is no longer valid. Please log in again.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    settings = get_auth_settings()
    new_access, _, _ = create_jwt_token(
        user_id=user.id,
        email=user.email,
        token_version=user.token_version,
        token_type="access",
    )
    new_refresh, new_refresh_jti, new_refresh_exp = create_jwt_token(
        user_id=user.id,
        email=user.email,
        token_version=user.token_version,
        token_type="refresh",
    )
    rotate_refresh_token(
        old_jti=old_jti,
        old_raw_token=payload.refresh_token,
        user_id=user.id,
        new_jti=new_refresh_jti,
        new_raw_token=new_refresh,
        new_expires_at=new_refresh_exp,
    )
    return TokenResponse(
        access_token=new_access,
        refresh_token=new_refresh,
        token_type="bearer",
        expires_in=settings.access_token_expire_minutes * 60,
        user=_to_user_response(user),
    )


@router.post("/logout", response_model=MessageResponse)
def logout(
    payload: LogoutRequest,
    auth_ctx: AuthenticatedContext = Depends(get_auth_context),
) -> MessageResponse:
    """Revoke the current access token and optional refresh token."""
    revoke_access_token(auth_ctx.jti, auth_ctx.expires_at)
    if payload.refresh_token:
        revoke_refresh_token(payload.refresh_token, auth_ctx.user.id)
    return MessageResponse(message="Logged out successfully.")


@router.post("/logout-all", response_model=MessageResponse)
def logout_all(
    current_user: UserRecord = Depends(get_current_user),
) -> MessageResponse:
    """Invalidate every active access and refresh token for the current user."""
    revoke_all_user_sessions(current_user.id)
    return MessageResponse(message="All sessions revoked successfully.")


@router.get("/me", response_model=UserResponse)
def read_current_user(
    current_user: UserRecord = Depends(get_current_user),
) -> UserResponse:
    """Return the authenticated user's profile."""
    return _to_user_response(current_user)


@router.post("/change-password", response_model=MessageResponse)
def change_password(
    payload: ChangePasswordRequest,
    current_user: UserRecord = Depends(get_current_user),
) -> MessageResponse:
    """Change password for the authenticated user and revoke all existing sessions."""
    if not verify_password(payload.current_password, current_user.password_hash):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Current password is incorrect.",
        )

    if payload.current_password == payload.new_password:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="New password must be different from the current password.",
        )

    try:
        validate_password_strength(payload.new_password)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    new_hash = hash_password(payload.new_password)
    update_password_and_revoke_sessions(current_user.id, new_hash)
    return MessageResponse(
        message="Password changed successfully. Please log in again."
    )

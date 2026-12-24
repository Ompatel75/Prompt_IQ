"""Pydantic schemas for authentication endpoints."""

from __future__ import annotations

import re
from typing import Optional

from pydantic import BaseModel, EmailStr, Field, field_validator

_USERNAME_RE = re.compile(r"^[A-Za-z0-9_.-]{3,32}$")


class RegisterRequest(BaseModel):
    """User registration payload."""

    email: EmailStr = Field(..., description="Unique valid email address.")
    username: str = Field(
        ...,
        min_length=3,
        max_length=32,
        description="Unique username (letters, numbers, _, ., -).",
    )
    password: str = Field(
        ...,
        min_length=8,
        max_length=72,
        description="Strong password (8-72 bytes; upper, lower, digit, special char).",
    )

    @field_validator("email")
    @classmethod
    def normalize_email(cls, value: EmailStr) -> str:
        return str(value).strip().lower()

    @field_validator("username")
    @classmethod
    def validate_username(cls, value: str) -> str:
        cleaned = value.strip()
        if not _USERNAME_RE.match(cleaned):
            raise ValueError(
                "Username must be 3-32 characters and contain only letters, digits, '_', '.', or '-'."
            )
        return cleaned


class LoginRequest(BaseModel):
    """User login payload."""

    email: EmailStr
    password: str = Field(..., min_length=1, max_length=72)

    @field_validator("email")
    @classmethod
    def normalize_email(cls, value: EmailStr) -> str:
        return str(value).strip().lower()


class RefreshTokenRequest(BaseModel):
    """Payload for rotating a refresh token."""

    refresh_token: str = Field(..., min_length=1)


class LogoutRequest(BaseModel):
    """Optional refresh token to revoke alongside the current access token."""

    refresh_token: Optional[str] = Field(default=None)


class ChangePasswordRequest(BaseModel):
    """Payload for changing the authenticated user's password."""

    current_password: str = Field(..., min_length=1, max_length=72)
    new_password: str = Field(..., min_length=8, max_length=72)


class UserResponse(BaseModel):
    """Safe public representation of a user (never exposes hashes)."""

    id: int
    email: str
    username: str
    is_active: bool
    created_at: str
    last_login_at: Optional[str] = None


class TokenResponse(BaseModel):
    """Response containing newly issued access and refresh tokens."""

    access_token: str
    refresh_token: str
    token_type: str = "bearer"
    expires_in: int
    user: UserResponse


class MessageResponse(BaseModel):
    """Generic status message response."""

    message: str

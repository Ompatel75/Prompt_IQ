"""Unified SQLAlchemy ORM models for backend auth, documents, compressions, and AI chats.

All 9 tables share one Declarative `Base`:
    Auth:         users, refresh_tokens, revoked_access_tokens, login_attempts
    Documents:    documents, segments
    Compressions: prompt_compressions
    AI Chats:     chat_conversations, chat_messages
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

from sqlalchemy import (
    JSON,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    LargeBinary,
    Text,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

# Emits JSONB on PostgreSQL and standard JSON on SQLite automatically.
JSON_TYPE = JSON().with_variant(JSONB(), "postgresql")
# Preserves case-insensitive uniqueness on SQLite (PostgreSQL uses standard TEXT).
NOCASE_TEXT = Text().with_variant(Text(collation="NOCASE"), "sqlite")


class Base(DeclarativeBase):
    """Unified Declarative Base for all backend database tables."""


# ---------------------------------------------------------------------------
# Auth tables (compatible with backend/auth/repository.py)
# ---------------------------------------------------------------------------

class User(Base):
    """Registered user account and brute-force lockout state."""

    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    email: Mapped[str] = mapped_column(NOCASE_TEXT, nullable=False, unique=True)
    username: Mapped[str] = mapped_column(NOCASE_TEXT, nullable=False, unique=True)
    password_hash: Mapped[str] = mapped_column(Text, nullable=False)
    is_active: Mapped[int] = mapped_column(Integer, nullable=False, server_default="1", default=1)
    token_version: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0", default=0)
    failed_login_attempts: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0", default=0)
    locked_until: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[str] = mapped_column(Text, nullable=False)
    updated_at: Mapped[str] = mapped_column(Text, nullable=False)
    last_login_at: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    refresh_tokens: Mapped[List["RefreshToken"]] = relationship(
        "RefreshToken",
        back_populates="user",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class RefreshToken(Base):
    """SHA-256 hashed rotating refresh token."""

    __tablename__ = "refresh_tokens"
    __table_args__ = (Index("idx_refresh_tokens_user_id", "user_id"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
    )
    jti: Mapped[str] = mapped_column(Text, nullable=False, unique=True)
    token_hash: Mapped[str] = mapped_column(Text, nullable=False, unique=True)
    expires_at: Mapped[str] = mapped_column(Text, nullable=False)
    revoked: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0", default=0)
    replaced_by_jti: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[str] = mapped_column(Text, nullable=False)

    user: Mapped["User"] = relationship("User", back_populates="refresh_tokens")


class RevokedAccessToken(Base):
    """Blacklist of explicitly revoked access token JTIs until expiry."""

    __tablename__ = "revoked_access_tokens"
    __table_args__ = (Index("idx_revoked_access_tokens_expires_at", "expires_at"),)

    jti: Mapped[str] = mapped_column(Text, primary_key=True)
    expires_at: Mapped[str] = mapped_column(Text, nullable=False)
    revoked_at: Mapped[str] = mapped_column(Text, nullable=False)


class LoginAttempt(Base):
    """IP-level login attempt audit log for brute-force rate limiting."""

    __tablename__ = "login_attempts"
    __table_args__ = (Index("idx_login_attempts_ip_time", "ip_address", "attempted_at"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    ip_address: Mapped[str] = mapped_column(Text, nullable=False)
    email: Mapped[str] = mapped_column(Text, nullable=False)
    succeeded: Mapped[int] = mapped_column(Integer, nullable=False)
    attempted_at: Mapped[str] = mapped_column(Text, nullable=False)


# ---------------------------------------------------------------------------
# Document / segment tables (from pdf_handler)
# ---------------------------------------------------------------------------

class Document(Base):
    """Represents a processed PDF, PPTX, or Markdown document."""

    __tablename__ = "documents"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    filename: Mapped[str] = mapped_column(Text, nullable=False)
    file_type: Mapped[str] = mapped_column(Text, nullable=False)
    original_tokens: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    compressed_tokens: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    segments: Mapped[List["SegmentRecord"]] = relationship(
        "SegmentRecord",
        back_populates="document",
        order_by="SegmentRecord.seg_order",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class SegmentRecord(Base):
    """
    ORM model for the `segments` table.

    Named `SegmentRecord` to avoid colliding with the `Segment` dataclass in
    `logic.pdf_handler.segment`.
    """

    __tablename__ = "segments"
    __table_args__ = (
        CheckConstraint(
            "type IN ('text', 'code', 'image', 'table')",
            name="ck_segments_type",
        ),
        Index("ix_segments_document_id", "document_id"),
        Index("ix_segments_type", "type"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    document_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
    )
    type: Mapped[str] = mapped_column(Text, nullable=False)
    seg_order: Mapped[int] = mapped_column(Integer, nullable=False)
    source: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    content: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    language: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    image_data: Mapped[Optional[bytes]] = mapped_column(LargeBinary, nullable=True)
    image_format: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    seg_metadata: Mapped[Optional[Dict[str, Any]]] = mapped_column(
        "metadata", JSON_TYPE, nullable=True
    )

    document: Mapped["Document"] = relationship("Document", back_populates="segments")


# ---------------------------------------------------------------------------
# Prompt compression history & AI chat history tables
# ---------------------------------------------------------------------------

class PromptCompression(Base):
    """Stores every prompt compression operation and its token statistics."""

    __tablename__ = "prompt_compressions"
    __table_args__ = (
        Index("ix_prompt_compressions_user_created", "user_id", "created_at"),
        Index("ix_prompt_compressions_created_at", "created_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[Optional[int]] = mapped_column(
        Integer,
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
    )
    original_text: Mapped[str] = mapped_column(Text, nullable=False)
    compressed_text: Mapped[str] = mapped_column(Text, nullable=False)
    original_tokens: Mapped[int] = mapped_column(Integer, nullable=False)
    compressed_tokens: Mapped[int] = mapped_column(Integer, nullable=False)
    tokens_saved: Mapped[int] = mapped_column(Integer, nullable=False)
    compression_ratio: Mapped[float] = mapped_column(Float, nullable=False)
    target_compression_ratio: Mapped[float] = mapped_column(Float, nullable=False)
    reduction_percentage: Mapped[float] = mapped_column(Float, nullable=False)
    processing_time_seconds: Mapped[float] = mapped_column(Float, nullable=False)
    source_endpoint: Mapped[str] = mapped_column(Text, nullable=False, server_default="/compress", default="/compress")
    preservation_options: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSON_TYPE, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )


class ChatConversation(Base):
    """A saved AI chat thread (may also represent a compress-only prompt session)."""

    __tablename__ = "chat_conversations"
    __table_args__ = (
        Index("ix_chat_conversations_user_updated", "user_id", "updated_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[Optional[int]] = mapped_column(
        Integer,
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
    )
    title: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    provider: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    model: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    system_prompt: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
    )

    messages: Mapped[List["ChatMessageRecord"]] = relationship(
        "ChatMessageRecord",
        back_populates="conversation",
        order_by="ChatMessageRecord.id",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class ChatMessageRecord(Base):
    """A single saved turn inside a ChatConversation."""

    __tablename__ = "chat_messages"
    __table_args__ = (
        CheckConstraint(
            "role IN ('user', 'assistant')",
            name="ck_chat_messages_role",
        ),
        Index("ix_chat_messages_conversation_id", "conversation_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    conversation_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("chat_conversations.id", ondelete="CASCADE"),
        nullable=False,
    )
    role: Mapped[str] = mapped_column(Text, nullable=False)
    original_content: Mapped[str] = mapped_column(Text, nullable=False)
    compressed_content: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    original_tokens: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    compressed_tokens: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    tokens_saved: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    compression_ratio: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    reduction_percentage: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    ai_called: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0", default=0)
    provider: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    model: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    usage: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSON_TYPE, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    conversation: Mapped["ChatConversation"] = relationship(
        "ChatConversation",
        back_populates="messages",
    )

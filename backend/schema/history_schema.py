"""Pydantic schemas for prompt compression history and AI chat history endpoints."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel


class CompressionHistoryItem(BaseModel):
    """Saved prompt compression record."""

    id: int
    user_id: Optional[int] = None
    original_text: str
    compressed_text: str
    original_tokens: int
    compressed_tokens: int
    tokens_saved: int
    compression_ratio: float
    target_compression_ratio: float
    reduction_percentage: float
    processing_time_seconds: float
    source_endpoint: str
    preservation_options: Optional[Dict[str, Any]] = None
    created_at: datetime


class ChatMessageHistoryItem(BaseModel):
    """Saved single turn inside an AI chat conversation."""

    id: int
    conversation_id: int
    role: str
    original_content: str
    compressed_content: Optional[str] = None
    original_tokens: Optional[int] = None
    compressed_tokens: Optional[int] = None
    tokens_saved: Optional[int] = None
    compression_ratio: Optional[float] = None
    reduction_percentage: Optional[float] = None
    ai_called: bool
    provider: Optional[str] = None
    model: Optional[str] = None
    usage: Optional[Dict[str, Any]] = None
    created_at: datetime


class ChatConversationSummary(BaseModel):
    """Summary of a saved AI chat conversation."""

    id: int
    user_id: Optional[int] = None
    title: Optional[str] = None
    provider: Optional[str] = None
    model: Optional[str] = None
    system_prompt: Optional[str] = None
    message_count: int
    created_at: datetime
    updated_at: datetime


class ChatConversationDetail(BaseModel):
    """Full saved AI chat conversation with ordered messages."""

    id: int
    user_id: Optional[int] = None
    title: Optional[str] = None
    provider: Optional[str] = None
    model: Optional[str] = None
    system_prompt: Optional[str] = None
    created_at: datetime
    updated_at: datetime
    messages: List[ChatMessageHistoryItem]


class DeleteHistoryResponse(BaseModel):
    """Confirmation payload after deleting a saved history entry."""

    deleted: bool
    id: int

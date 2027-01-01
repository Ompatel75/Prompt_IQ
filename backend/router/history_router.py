"""API endpoints for viewing and deleting saved prompt compressions and AI chats."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status

from backend.auth.dependencies import get_optional_current_user
from backend.auth.repository import UserRecord
from backend.db import (
    delete_chat_conversation,
    delete_prompt_compression,
    get_chat_conversation_with_messages,
    get_prompt_compression,
    get_session,
    list_chat_conversations,
    list_prompt_compressions,
)
from backend.schema.history_schema import (
    ChatConversationDetail,
    ChatConversationSummary,
    ChatMessageHistoryItem,
    CompressionHistoryItem,
    DeleteHistoryResponse,
)

router = APIRouter(prefix="/history", tags=["History"])


@router.get("/compressions", response_model=list[CompressionHistoryItem])
def get_compression_history(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    current_user: Optional[UserRecord] = Depends(get_optional_current_user),
) -> list[CompressionHistoryItem]:
    """List past compressed prompts (scoped to current user if authenticated)."""
    user_id = current_user.id if current_user is not None else None
    session = get_session()
    try:
        rows = list_prompt_compressions(session, user_id=user_id, limit=limit, offset=offset)
        return [
            CompressionHistoryItem(
                id=row.id,
                user_id=row.user_id,
                original_text=row.original_text,
                compressed_text=row.compressed_text,
                original_tokens=row.original_tokens,
                compressed_tokens=row.compressed_tokens,
                tokens_saved=row.tokens_saved,
                compression_ratio=row.compression_ratio,
                target_compression_ratio=row.target_compression_ratio,
                reduction_percentage=row.reduction_percentage,
                processing_time_seconds=row.processing_time_seconds,
                source_endpoint=row.source_endpoint,
                preservation_options=row.preservation_options,
                created_at=row.created_at,
            )
            for row in rows
        ]
    finally:
        session.close()


@router.get("/compressions/{compression_id}", response_model=CompressionHistoryItem)
def get_single_compression(
    compression_id: int,
    current_user: Optional[UserRecord] = Depends(get_optional_current_user),
) -> CompressionHistoryItem:
    """Fetch a single saved prompt compression record by ID."""
    user_id = current_user.id if current_user is not None else None
    session = get_session()
    try:
        row = get_prompt_compression(session, compression_id, user_id=user_id)
        if row is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Compression record {compression_id} not found.",
            )
        return CompressionHistoryItem(
            id=row.id,
            user_id=row.user_id,
            original_text=row.original_text,
            compressed_text=row.compressed_text,
            original_tokens=row.original_tokens,
            compressed_tokens=row.compressed_tokens,
            tokens_saved=row.tokens_saved,
            compression_ratio=row.compression_ratio,
            target_compression_ratio=row.target_compression_ratio,
            reduction_percentage=row.reduction_percentage,
            processing_time_seconds=row.processing_time_seconds,
            source_endpoint=row.source_endpoint,
            preservation_options=row.preservation_options,
            created_at=row.created_at,
        )
    finally:
        session.close()


@router.delete("/compressions/{compression_id}", response_model=DeleteHistoryResponse)
def remove_compression(
    compression_id: int,
    current_user: Optional[UserRecord] = Depends(get_optional_current_user),
) -> DeleteHistoryResponse:
    """Delete a saved prompt compression record by ID."""
    user_id = current_user.id if current_user is not None else None
    session = get_session()
    try:
        deleted = delete_prompt_compression(session, compression_id, user_id=user_id)
        if not deleted:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Compression record {compression_id} not found.",
            )
        return DeleteHistoryResponse(deleted=True, id=compression_id)
    finally:
        session.close()


@router.get("/chats", response_model=list[ChatConversationSummary])
def get_chat_history(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    current_user: Optional[UserRecord] = Depends(get_optional_current_user),
) -> list[ChatConversationSummary]:
    """List saved AI chat conversations with message counts."""
    user_id = current_user.id if current_user is not None else None
    session = get_session()
    try:
        rows = list_chat_conversations(session, user_id=user_id, limit=limit, offset=offset)
        return [
            ChatConversationSummary(
                id=convo.id,
                user_id=convo.user_id,
                title=convo.title,
                provider=convo.provider,
                model=convo.model,
                system_prompt=convo.system_prompt,
                message_count=count,
                created_at=convo.created_at,
                updated_at=convo.updated_at,
            )
            for convo, count in rows
        ]
    finally:
        session.close()


@router.get("/chats/{conversation_id}", response_model=ChatConversationDetail)
def get_single_chat(
    conversation_id: int,
    current_user: Optional[UserRecord] = Depends(get_optional_current_user),
) -> ChatConversationDetail:
    """Fetch a saved AI chat conversation and all its ordered messages."""
    user_id = current_user.id if current_user is not None else None
    session = get_session()
    try:
        found = get_chat_conversation_with_messages(
            session, conversation_id, user_id=user_id
        )
        if found is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Chat conversation {conversation_id} not found.",
            )
        convo, messages = found
        return ChatConversationDetail(
            id=convo.id,
            user_id=convo.user_id,
            title=convo.title,
            provider=convo.provider,
            model=convo.model,
            system_prompt=convo.system_prompt,
            created_at=convo.created_at,
            updated_at=convo.updated_at,
            messages=[
                ChatMessageHistoryItem(
                    id=msg.id,
                    conversation_id=msg.conversation_id,
                    role=msg.role,
                    original_content=msg.original_content,
                    compressed_content=msg.compressed_content,
                    original_tokens=msg.original_tokens,
                    compressed_tokens=msg.compressed_tokens,
                    tokens_saved=msg.tokens_saved,
                    compression_ratio=msg.compression_ratio,
                    reduction_percentage=msg.reduction_percentage,
                    ai_called=bool(msg.ai_called),
                    provider=msg.provider,
                    model=msg.model,
                    usage=msg.usage,
                    created_at=msg.created_at,
                )
                for msg in messages
            ],
        )
    finally:
        session.close()


@router.delete("/chats/{conversation_id}", response_model=DeleteHistoryResponse)
def remove_chat(
    conversation_id: int,
    current_user: Optional[UserRecord] = Depends(get_optional_current_user),
) -> DeleteHistoryResponse:
    """Delete a saved AI chat conversation and all its messages."""
    user_id = current_user.id if current_user is not None else None
    session = get_session()
    try:
        deleted = delete_chat_conversation(session, conversation_id, user_id=user_id)
        if not deleted:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Chat conversation {conversation_id} not found.",
            )
        return DeleteHistoryResponse(deleted=True, id=conversation_id)
    finally:
        session.close()

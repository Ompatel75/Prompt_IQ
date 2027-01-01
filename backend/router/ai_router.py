"""API endpoints for multi-provider AI chat and prompt forwarding with DB history."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, status

from backend.auth.dependencies import get_optional_current_user
from backend.auth.repository import UserRecord
from backend.db import (
    get_conversation_history_for_ai,
    get_or_create_conversation,
    get_session,
    init_db,
    save_chat_exchange,
    save_prompt_compression,
)
from backend.schema.ai_schema import (
    AIGenerateRequest,
    AIGenerateResponse,
    ChatRequest,
    ChatResponse,
    CompressAndGenerateRequest,
    CompressAndGenerateResponse,
    ProviderInfo,
)
from backend.services.ai_service import (
    dispatch_to_ai,
    list_supported_providers,
    resolve_provider_and_key,
)
from backend.services.compressor_service import get_compressor

router = APIRouter(prefix="/ai", tags=["AI"])


@router.get("/providers", response_model=list[ProviderInfo])
def get_providers() -> list[ProviderInfo]:
    """List supported AI providers (OpenAI, Gemini, Claude, Grok/xAI, Groq)."""
    return [ProviderInfo(**item) for item in list_supported_providers()]


@router.post("/chat", response_model=ChatResponse)
def chat_with_compressed_prompt(
    payload: ChatRequest,
    current_user: Optional[UserRecord] = Depends(get_optional_current_user),
) -> ChatResponse:
    """
    Compress the prompt first using `compression_ratio`, persist both the
    compression record and conversation turn to SQL, and optionally call an AI model.

    - If `conversation_id` is passed without `history`, prior saved turns are
      loaded automatically for multi-turn chat.
    - If no API key is provided, still compresses, saves, and returns the prompt
      without calling any external AI provider.
    """
    user_id = current_user.id if current_user is not None else None

    try:
        compressor = get_compressor()
        compressed = compressor.compress(
            text=payload.prompt,
            compression_ratio=payload.compression_ratio,
            preserve_code=payload.preserve_code,
            preserve_urls=payload.preserve_urls,
            protected_phrases=payload.protected_phrases or None,
        )
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    compressed_text = compressed["compressed_text"]
    tokens_saved = compressed["original_tokens"] - compressed["compressed_tokens"]

    resolved_provider, resolved_key = resolve_provider_and_key(
        provider=payload.provider,
        api_key=payload.api_key,
        allow_missing=True,
    )

    init_db()
    session = get_session()
    try:
        saved_comp = save_prompt_compression(
            session,
            original_text=compressed["original_text"],
            compressed_text=compressed_text,
            original_tokens=compressed["original_tokens"],
            compressed_tokens=compressed["compressed_tokens"],
            compression_ratio=compressed["compression_ratio"],
            target_compression_ratio=compressed["target_compression_ratio"],
            reduction_percentage=compressed["reduction_percentage"],
            processing_time_seconds=compressed["processing_time_seconds"],
            source_endpoint="/ai/chat",
            user_id=user_id,
            preservation_options={
                "preserve_code": payload.preserve_code,
                "preserve_urls": payload.preserve_urls,
                "protected_phrases": payload.protected_phrases,
            },
        )
        try:
            conversation = get_or_create_conversation(
                session,
                conversation_id=payload.conversation_id,
                user_id=user_id,
                title=payload.title,
                initial_prompt=payload.prompt,
                provider=resolved_provider,
                model=payload.model,
                system_prompt=payload.system_prompt,
            )
        except LookupError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)
            ) from exc

        if resolved_provider is None or resolved_key is None:
            save_chat_exchange(
                session,
                conversation=conversation,
                original_prompt=compressed["original_text"],
                compressed_prompt=compressed_text,
                original_tokens=compressed["original_tokens"],
                compressed_tokens=compressed["compressed_tokens"],
                tokens_saved=tokens_saved,
                compression_ratio=compressed["compression_ratio"],
                reduction_percentage=compressed["reduction_percentage"],
                ai_called=False,
            )
            return ChatResponse(
                compression_id=saved_comp.id,
                conversation_id=conversation.id,
                original_text=compressed["original_text"],
                compressed_text=compressed_text,
                original_tokens=compressed["original_tokens"],
                compressed_tokens=compressed["compressed_tokens"],
                tokens_saved=tokens_saved,
                compression_ratio=compressed["compression_ratio"],
                target_compression_ratio=compressed["target_compression_ratio"],
                reduction_percentage=compressed["reduction_percentage"],
                processing_time_seconds=compressed["processing_time_seconds"],
                ai_called=False,
                provider=None,
                model=None,
                response_text=None,
                usage=None,
                message="Prompt compressed and saved. Provide an api_key to send it to an AI model.",
            )

        effective_history = (
            payload.history
            if payload.history
            else get_conversation_history_for_ai(session, conversation.id, user_id=user_id)
        )
        effective_system = payload.system_prompt or conversation.system_prompt

        final_provider, resolved_model, response_text, usage = dispatch_to_ai(
            prompt=compressed_text,
            provider=resolved_provider,
            model=payload.model,
            system_prompt=effective_system,
            base_url=payload.base_url,
            api_key=resolved_key,
            temperature=payload.temperature,
            max_tokens=payload.max_tokens,
            history=effective_history,
        )

        save_chat_exchange(
            session,
            conversation=conversation,
            original_prompt=compressed["original_text"],
            compressed_prompt=compressed_text,
            original_tokens=compressed["original_tokens"],
            compressed_tokens=compressed["compressed_tokens"],
            tokens_saved=tokens_saved,
            compression_ratio=compressed["compression_ratio"],
            reduction_percentage=compressed["reduction_percentage"],
            ai_called=True,
            provider=final_provider,
            model=resolved_model,
            response_text=response_text,
            usage=usage,
        )
        return ChatResponse(
            compression_id=saved_comp.id,
            conversation_id=conversation.id,
            original_text=compressed["original_text"],
            compressed_text=compressed_text,
            original_tokens=compressed["original_tokens"],
            compressed_tokens=compressed["compressed_tokens"],
            tokens_saved=tokens_saved,
            compression_ratio=compressed["compression_ratio"],
            target_compression_ratio=compressed["target_compression_ratio"],
            reduction_percentage=compressed["reduction_percentage"],
            processing_time_seconds=compressed["processing_time_seconds"],
            ai_called=True,
            provider=final_provider,
            model=resolved_model,
            response_text=response_text,
            usage=usage,
            message=None,
        )
    finally:
        session.close()


@router.post("/generate", response_model=AIGenerateResponse)
def generate_from_prompt(
    payload: AIGenerateRequest,
    current_user: Optional[UserRecord] = Depends(get_optional_current_user),
) -> AIGenerateResponse:
    """Forward a prompt (such as a compressed prompt) to the selected AI provider and save chat."""
    user_id = current_user.id if current_user is not None else None
    init_db()
    session = get_session()
    try:
        try:
            conversation = get_or_create_conversation(
                session,
                conversation_id=payload.conversation_id,
                user_id=user_id,
                title=payload.title,
                initial_prompt=payload.prompt,
                provider=payload.provider,
                model=payload.model,
                system_prompt=payload.system_prompt,
            )
        except LookupError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)
            ) from exc

        effective_history = (
            payload.history
            if payload.history
            else get_conversation_history_for_ai(session, conversation.id, user_id=user_id)
        )
        resolved_provider, resolved_model, response_text, usage = dispatch_to_ai(
            prompt=payload.prompt,
            provider=payload.provider,
            model=payload.model,
            system_prompt=payload.system_prompt or conversation.system_prompt,
            base_url=payload.base_url,
            api_key=payload.api_key,
            temperature=payload.temperature,
            max_tokens=payload.max_tokens,
            history=effective_history,
        )
        save_chat_exchange(
            session,
            conversation=conversation,
            original_prompt=payload.prompt,
            compressed_prompt=payload.prompt,
            ai_called=True,
            provider=resolved_provider,
            model=resolved_model,
            response_text=response_text,
            usage=usage,
        )
        return AIGenerateResponse(
            conversation_id=conversation.id,
            provider=resolved_provider,
            model=resolved_model,
            prompt_sent=payload.prompt,
            response_text=response_text,
            usage=usage,
        )
    finally:
        session.close()


@router.post("/compress-and-generate", response_model=CompressAndGenerateResponse)
def compress_and_generate(
    payload: CompressAndGenerateRequest,
    current_user: Optional[UserRecord] = Depends(get_optional_current_user),
) -> CompressAndGenerateResponse:
    """Compress the prompt first, send it to the AI provider, and persist both records."""
    user_id = current_user.id if current_user is not None else None
    try:
        compressor = get_compressor()
        compressed = compressor.compress(
            text=payload.text,
            compression_ratio=payload.compression_ratio,
            preserve_code=payload.preserve_code,
            preserve_urls=payload.preserve_urls,
            protected_phrases=payload.protected_phrases or None,
        )
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    compressed_text = compressed["compressed_text"]
    tokens_saved = compressed["original_tokens"] - compressed["compressed_tokens"]

    init_db()
    session = get_session()
    try:
        saved_comp = save_prompt_compression(
            session,
            original_text=compressed["original_text"],
            compressed_text=compressed_text,
            original_tokens=compressed["original_tokens"],
            compressed_tokens=compressed["compressed_tokens"],
            compression_ratio=compressed["compression_ratio"],
            target_compression_ratio=compressed["target_compression_ratio"],
            reduction_percentage=compressed["reduction_percentage"],
            processing_time_seconds=compressed["processing_time_seconds"],
            source_endpoint="/ai/compress-and-generate",
            user_id=user_id,
            preservation_options={
                "preserve_code": payload.preserve_code,
                "preserve_urls": payload.preserve_urls,
                "protected_phrases": payload.protected_phrases,
            },
        )
        try:
            conversation = get_or_create_conversation(
                session,
                conversation_id=payload.conversation_id,
                user_id=user_id,
                title=payload.title,
                initial_prompt=payload.text,
                provider=payload.provider,
                model=payload.model,
                system_prompt=payload.system_prompt,
            )
        except LookupError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)
            ) from exc

        effective_history = (
            payload.history
            if payload.history
            else get_conversation_history_for_ai(session, conversation.id, user_id=user_id)
        )
        resolved_provider, resolved_model, response_text, usage = dispatch_to_ai(
            prompt=compressed_text,
            provider=payload.provider,
            model=payload.model,
            system_prompt=payload.system_prompt or conversation.system_prompt,
            base_url=payload.base_url,
            api_key=payload.api_key,
            temperature=payload.temperature,
            max_tokens=payload.max_tokens,
            history=effective_history,
        )
        save_chat_exchange(
            session,
            conversation=conversation,
            original_prompt=compressed["original_text"],
            compressed_prompt=compressed_text,
            original_tokens=compressed["original_tokens"],
            compressed_tokens=compressed["compressed_tokens"],
            tokens_saved=tokens_saved,
            compression_ratio=compressed["compression_ratio"],
            reduction_percentage=compressed["reduction_percentage"],
            ai_called=True,
            provider=resolved_provider,
            model=resolved_model,
            response_text=response_text,
            usage=usage,
        )
        return CompressAndGenerateResponse(
            compression_id=saved_comp.id,
            conversation_id=conversation.id,
            original_tokens=compressed["original_tokens"],
            compressed_tokens=compressed["compressed_tokens"],
            compression_ratio=compressed["compression_ratio"],
            reduction_percentage=compressed["reduction_percentage"],
            compressed_text=compressed_text,
            provider=resolved_provider,
            model=resolved_model,
            response_text=response_text,
            usage=usage,
        )
    finally:
        session.close()

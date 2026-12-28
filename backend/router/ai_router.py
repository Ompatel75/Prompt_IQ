"""API endpoints for multi-provider AI chat and prompt forwarding."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, status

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
def chat_with_compressed_prompt(payload: ChatRequest) -> ChatResponse:
    """
    Compress the prompt first using `compression_ratio`.

    - If an API key is provided (or `provider` matches a configured env key),
      sends the compressed prompt to the AI provider and returns its reply.
    - If no API key is provided, returns the compressed prompt and token stats
      without calling any AI provider.
    """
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

    if resolved_provider is None or resolved_key is None:
        return ChatResponse(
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
            message="Prompt compressed successfully. Provide an api_key to send it to an AI model.",
        )

    final_provider, resolved_model, response_text, usage = dispatch_to_ai(
        prompt=compressed_text,
        provider=resolved_provider,
        model=payload.model,
        system_prompt=payload.system_prompt,
        base_url=payload.base_url,
        api_key=resolved_key,
        temperature=payload.temperature,
        max_tokens=payload.max_tokens,
        history=payload.history,
    )
    return ChatResponse(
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


@router.post("/generate", response_model=AIGenerateResponse)
def generate_from_prompt(payload: AIGenerateRequest) -> AIGenerateResponse:
    """Forward a prompt (such as a compressed prompt) to the selected AI provider."""
    resolved_provider, resolved_model, response_text, usage = dispatch_to_ai(
        prompt=payload.prompt,
        provider=payload.provider,
        model=payload.model,
        system_prompt=payload.system_prompt,
        base_url=payload.base_url,
        api_key=payload.api_key,
        temperature=payload.temperature,
        max_tokens=payload.max_tokens,
        history=payload.history,
    )
    return AIGenerateResponse(
        provider=resolved_provider,
        model=resolved_model,
        prompt_sent=payload.prompt,
        response_text=response_text,
        usage=usage,
    )


@router.post("/compress-and-generate", response_model=CompressAndGenerateResponse)
def compress_and_generate(
    payload: CompressAndGenerateRequest,
) -> CompressAndGenerateResponse:
    """Compress the prompt first, then send the compressed prompt to the AI provider."""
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

    resolved_provider, resolved_model, response_text, usage = dispatch_to_ai(
        prompt=compressed_text,
        provider=payload.provider,
        model=payload.model,
        system_prompt=payload.system_prompt,
        base_url=payload.base_url,
        api_key=payload.api_key,
        temperature=payload.temperature,
        max_tokens=payload.max_tokens,
        history=payload.history,
    )
    return CompressAndGenerateResponse(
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

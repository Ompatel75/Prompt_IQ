"""API endpoints for forwarding compressed prompts to an external AI provider."""

from __future__ import annotations

from fastapi import APIRouter

from backend.schema.ai_schema import (
    AIGenerateRequest,
    AIGenerateResponse,
    CompressAndGenerateRequest,
    CompressAndGenerateResponse,
)
from backend.services.ai_service import dispatch_to_ai
from backend.services.compressor_service import get_compressor

router = APIRouter(prefix="/ai", tags=["AI"])


@router.post("/generate", response_model=AIGenerateResponse)
def generate_from_prompt(payload: AIGenerateRequest) -> AIGenerateResponse:
    """Forward a prompt (such as a compressed prompt) to the selected AI provider."""
    resolved_model, response_text, usage = dispatch_to_ai(
        prompt=payload.prompt,
        provider=payload.provider,
        model=payload.model,
        system_prompt=payload.system_prompt,
        base_url=payload.base_url,
        api_key=payload.api_key,
        temperature=payload.temperature,
        max_tokens=payload.max_tokens,
    )
    return AIGenerateResponse(
        provider=payload.provider,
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
    compressor = get_compressor()
    compressed = compressor.compress(
        text=payload.text,
        compression_ratio=payload.compression_ratio,
    )
    compressed_text = compressed["compressed_text"]

    resolved_model, response_text, usage = dispatch_to_ai(
        prompt=compressed_text,
        provider=payload.provider,
        model=payload.model,
        system_prompt=payload.system_prompt,
        base_url=payload.base_url,
        api_key=payload.api_key,
        temperature=payload.temperature,
        max_tokens=payload.max_tokens,
    )
    return CompressAndGenerateResponse(
        original_tokens=compressed["original_tokens"],
        compressed_tokens=compressed["compressed_tokens"],
        compression_ratio=compressed["compression_ratio"],
        reduction_percentage=compressed["reduction_percentage"],
        compressed_text=compressed_text,
        provider=payload.provider,
        model=resolved_model,
        response_text=response_text,
        usage=usage,
    )

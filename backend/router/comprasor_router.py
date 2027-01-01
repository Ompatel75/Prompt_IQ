"""API endpoints for prompt compression."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, status

from backend.auth.dependencies import get_optional_current_user
from backend.auth.repository import UserRecord
from backend.db import get_session, init_db, save_prompt_compression
from backend.schema.compressor_schema import CompressRequest, CompressResponse
from backend.services.compressor_service import get_compressor

router = APIRouter()


@router.get("/")
def root() -> dict[str, str]:
    """Root endpoint with API navigation info."""
    return {
        "message": "Prompt Compandor API is running.",
        "docs": "/docs",
        "health": "/health",
        "compress": "/compress (POST)",
        "files_compress": "/files/compress (POST)",
        "ai_providers": "/ai/providers (GET)",
        "ai_chat": "/ai/chat (POST)",
        "ai_generate": "/ai/generate (POST)",
        "ai_compress_and_generate": "/ai/compress-and-generate (POST)",
        "history_compressions": "/history/compressions (GET)",
        "history_chats": "/history/chats (GET)",
        "auth_register": "/auth/register (POST)",
        "auth_login": "/auth/login (POST)",
        "auth_refresh": "/auth/refresh (POST)",
        "auth_me": "/auth/me (GET)",
        "auth_logout": "/auth/logout (POST)",
        "auth_logout_all": "/auth/logout-all (POST)",
        "auth_change_password": "/auth/change-password (POST)",
    }


@router.get("/health")
def health_check() -> dict[str, str]:
    """Check service readiness and active model/device."""
    compressor = get_compressor()
    return {
        "status": "ok",
        "model": compressor.model_name,
        "device": compressor.device,
    }


@router.post("/compress", response_model=CompressResponse)
def compress_prompt(
    payload: CompressRequest,
    current_user: Optional[UserRecord] = Depends(get_optional_current_user),
) -> CompressResponse:
    """Compress the provided prompt text and save the result to history."""
    try:
        compressor = get_compressor()
        result = compressor.compress(
            text=payload.text,
            compression_ratio=payload.compression_ratio,
        )
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    init_db()
    session = get_session()
    try:
        saved = save_prompt_compression(
            session,
            original_text=result["original_text"],
            compressed_text=result["compressed_text"],
            original_tokens=result["original_tokens"],
            compressed_tokens=result["compressed_tokens"],
            compression_ratio=result["compression_ratio"],
            target_compression_ratio=result["target_compression_ratio"],
            reduction_percentage=result["reduction_percentage"],
            processing_time_seconds=result["processing_time_seconds"],
            source_endpoint="/compress",
            user_id=current_user.id if current_user is not None else None,
        )
        compression_id = saved.id
    finally:
        session.close()

    return CompressResponse(compression_id=compression_id, **result)

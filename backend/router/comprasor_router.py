"""API endpoints for prompt compression."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, status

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
def compress_prompt(payload: CompressRequest) -> CompressResponse:
    """Compress the provided prompt text to the requested token ratio."""
    try:
        compressor = get_compressor()
        result = compressor.compress(
            text=payload.text,
            compression_ratio=payload.compression_ratio,
        )
        return CompressResponse(**result)
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

"""Pydantic schemas for prompt compression endpoints."""

from __future__ import annotations

from pydantic import BaseModel, Field


class CompressRequest(BaseModel):
    """Request payload for prompt compression."""

    text: str = Field(..., description="The input prompt text to compress.")
    compression_ratio: float = Field(
        default=0.5,
        gt=0.0,
        le=1.0,
        description="Target fraction of tokens to retain in (0.0, 1.0].",
    )


class CompressResponse(BaseModel):
    """Response payload containing compressed text and token statistics."""

    original_text: str
    compressed_text: str
    original_tokens: int
    compressed_tokens: int
    compression_ratio: float
    target_compression_ratio: float
    reduction_percentage: float
    processing_time_seconds: float

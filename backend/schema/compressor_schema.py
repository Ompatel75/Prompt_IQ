"""Pydantic schemas for prompt compression endpoints."""

from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, Field, model_validator


class CompressRequest(BaseModel):
    """Request payload for prompt compression."""

    text: str = Field(..., min_length=1, description="The input prompt text to compress.")
    compression_ratio: float = Field(
        default=0.5,
        ge=0.1,
        le=0.9,
        description="Target fraction of tokens to retain in [0.1, 0.9].",
    )

    @model_validator(mode="before")
    @classmethod
    def accept_prompt_alias(cls, data: Any) -> Any:
        """Accept 'prompt' as an alias when 'text' is omitted to avoid avoidable 422 errors."""
        if isinstance(data, dict) and "text" not in data and "prompt" in data:
            return {**data, "text": data["prompt"]}
        return data


class CompressResponse(BaseModel):
    """Response payload containing compressed text and token statistics."""

    compression_id: Optional[int] = None
    original_text: str
    compressed_text: str
    original_tokens: int
    compressed_tokens: int
    compression_ratio: float
    target_compression_ratio: float
    reduction_percentage: float
    processing_time_seconds: float

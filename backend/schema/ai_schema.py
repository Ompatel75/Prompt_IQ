"""Pydantic schemas for AI generation endpoints."""

from __future__ import annotations

from typing import Any, Dict, Literal, Optional

from pydantic import BaseModel, Field


class AIGenerateRequest(BaseModel):
    """Send a prompt (e.g., already compressed) directly to an AI provider."""

    prompt: str = Field(..., min_length=1, description="Prompt text to send to the AI.")
    provider: Literal["openai", "gemini"] = Field(
        default="openai",
        description="AI provider: 'openai' (also works with OpenAI-compatible base_url) or 'gemini'.",
    )
    model: Optional[str] = Field(
        default=None,
        description="Model name. Defaults to gpt-4o-mini (openai) or gemini-2.5-flash (gemini).",
    )
    system_prompt: Optional[str] = Field(
        default=None,
        description="Optional system instruction.",
    )
    base_url: Optional[str] = Field(
        default=None,
        description="Optional custom base URL for OpenAI-compatible APIs (e.g. Groq, OpenRouter, Ollama).",
    )
    api_key: Optional[str] = Field(
        default=None,
        description="Optional API key. Falls back to OPENAI_API_KEY or GEMINI_API_KEY env var.",
    )
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(default=512, ge=1, le=8192)


class AIGenerateResponse(BaseModel):
    """Response from the external AI provider."""

    provider: str
    model: str
    prompt_sent: str
    response_text: str
    usage: Optional[Dict[str, Any]] = None


class CompressAndGenerateRequest(BaseModel):
    """Compress a prompt first, then send the compressed prompt to an AI provider."""

    text: str = Field(..., min_length=1, description="Original long prompt text.")
    compression_ratio: float = Field(
        default=0.5,
        gt=0.0,
        le=1.0,
        description="Target fraction of tokens to retain in (0.0, 1.0].",
    )
    provider: Literal["openai", "gemini"] = Field(default="openai")
    model: Optional[str] = Field(default=None)
    system_prompt: Optional[str] = Field(default=None)
    base_url: Optional[str] = Field(default=None)
    api_key: Optional[str] = Field(default=None)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(default=512, ge=1, le=8192)


class CompressAndGenerateResponse(BaseModel):
    """Combined compression metrics and AI response."""

    original_tokens: int
    compressed_tokens: int
    compression_ratio: float
    reduction_percentage: float
    compressed_text: str
    provider: str
    model: str
    response_text: str
    usage: Optional[Dict[str, Any]] = None
